# The MAP group finder

`utilities/group_finding.py`, driven by `utilities/run_group_scan.py`. It assigns every MAP, at every
epoch, one of **central / infalling / orbiting / absorbed**, causally — using only information
available at or before that epoch.

## 1. What it runs on

Abacus writes **maplogs**: an on-the-fly node stream per MAP (on-the-fly tracer), already in the shape
of a prepended binary merger tree. Node kinds are `NODE_FORMATION`, `NODE_MERGER`, `NODE_LIGHTCONE`,
`NODE_TIMESLICE`. `read_forest` → `forest_from_nodes` turns that stream into **tracks**: one row per
MAP between its formation and its absorption (or the end of the run), sampled on the timeslice grid.

Two structural facts the algorithm is built on, both verified rather than assumed (n800 col000 file 0):

* **Multiplicity is non-decreasing.** Only Formation, Merger and Accretion touch it, and nothing ever
  removes shadow particles, so a MAP categorically cannot be stripped. 0 of 16.6M consecutive
  within-track timeslice pairs decrease, and the last-epoch multiplicity equals `nanmax(mult)` exactly
  for all 79254 tracks. `final_mult` therefore reads the last node instead of scanning a history.
* **Mergers are binary** (`tracers.cpp:519`, `multiplicity = MAP1->m() + MAP2->m()`). A survivor can
  absorb up to 5 secondaries *between two consecutive epochs* (mean 1.050, 4.58% above one), but that
  is a chain of binary mergers and a time-resolution artifact of the epoch grid, not a non-binary
  merger. Each link has its own node, so each secondary is tested against the object as it stood at
  its own merger.

### No multiplicity cut

`min_mult` is applied on the multiplicity at a track's **last** node, which makes the retained set
*progenitor-selected* at every earlier epoch: at z=5, 95.6% of a `min_mult=100` sample has
multiplicity below 100 *at that epoch*. That is an acausal, redshift-dependent selection inside a
deliberately causal algorithm, so the finder now runs on **every MAP**. Any mass or abundance cut
belongs in analysis, applied per epoch on `mult[:, k]`, which is saved alongside the scan.

## 2. Radii

```
halo_radius(mult) = cbrt( 3 * mass_factor * mult / (4 * pi * so_delta * nbar) ),  nbar = NP / BoxSize^3
```

Comoving, mean-density based. **`mass_factor` and `so_delta` are exactly degenerate** — only the ratio
enters — so sweep `mass_factor` alone and read `so_delta` as a label for which overdensity the radius
is meant to represent.

## 3. The pair state machine

The finder is a per-pair machine, not a per-object one. A **pair** is a directed `(member, host)`
candidate relationship between two tracks, keyed on `(i, j)` and unique. Orientation is fixed by
`rank`: with `rank_by='epoch'` (default since 2026-11) the multiplicity **at that epoch** (ties ->
peak rank), so the heavier object now is the host now; a pair whose masses cross is flipped, keeping
its verdict (§4, rank flips). `rank_by='peak'` is the old time-invariant order by final multiplicity.

Pairs come in two **tiers**, and the whole merger design turns on the difference:

| tier | state | meaning |
|---|---|---|
| **watch** | `ST_FAR` | the tree proposed it (member within `search_factor * R_host`) but it asserts nothing, holds no measurement, and contributes nothing to any status. The tree re-proposes it every epoch the two stay close, so it may be discarded freely. |
| **claim** | `ST_INFALL`, `ST_ORBIT`, `ST_ORBIT_LOWER` | the member has come inside `track_factor * R_host`. The row asserts membership and carries measured history: frozen reference direction, swept angle, pericentre epoch, infall epoch. |

Per epoch, each pair with both ends alive is advanced (Diemer 2022 §2.4):

* **start tracking** — `ST_FAR → ST_INFALL` when `r < track_factor * R_host`. This freezes the
  reference direction. **It is a pure distance test with no velocity condition**, so "infalling" means
  *proximate*, not *approaching*: an object at 1.9 R receding is infalling, as is a fly-by that will
  never bind. Only `leave_factor` later separates those, and only causally.
* **first pericentre** — `ST_INFALL → ST_ORBIT` at the first outward sign change of the radial
  velocity (`vr_prev < 0`, `vr >= 0`) provided the angle swept since the reference direction is wide
  enough (`cos < phi_first`, default 45°). A flip that fails the angle test is held `pending`.
* **lower limits** — `ST_ORBIT_LOWER` with a reason: `LOWER_BORN_INSIDE` (the pair's first common
  epoch already has `r < R_host`), `LOWER_SWEPT` (swept past `phi_lower` with no clean flip),
  `LOWER_SWITCHES` (three flips inside `R_host`).
* **leaving** — `ST_INFALL → ST_FAR` when `r >= leave_factor * R_host` while receding with nothing
  pending. A fly-by is only distinguishable from an infaller after the fact.
* **settling window** — pericentre detection is skipped for `n_settle` epochs after either end
  absorbed a **major** secondary, because the merged centre of mass and velocity are not yet settled.
  *Known bias:* a pericentre inside the window is missed (`diag['n_suppressed_flips']`).

`ST_ORBIT` is terminal for the pair: once a pericentre is measured it is not re-tested.

## 4. Mergers

This is where the redesign lives. **A merger may only disturb what it actually changed.** A secondary
is **minor** when it brought less than `f_min` of the merged object's multiplicity, measured straight
off its own Merger node (`mult_sec / mult`, exact at the merger instant) rather than inferred from the
surrounding timeslices.

* **A survivor that absorbed only minor secondaries is not touched at all.** Its rows keep their
  state, pericentre, reference direction and `last_eval`; its watch rows are not even churned. Less
  than `f_min` of it arrived, nothing about its dynamics is new, and a verdict measured against it last
  epoch is still a verdict measured against it now. Its radius does grow, through `mult`, and the
  geometry tests see that. **This is what stops a trivial MAP from perturbing anything when it merges**
  — essential with no multiplicity cut, where every massive object eats a steady stream of them.
  Measured: 49.2% of all mergers are inert.
* **A survivor that absorbed a major secondary is re-examined**, because such a merger changes what
  the object dynamically is.
* **Rows whose member is a vanishing MINOR secondary are dropped**; rows whose member is a vanishing
  MAJOR secondary are re-keyed onto the survivor as *evidence* for the merged member (every major
  constituent must have orbited for a success, see below).
* **Rows whose host is a vanishing secondary are re-keyed onto the survivor.** The member is still
  there and what it was orbiting is now inside the survivor. Orientation cannot reverse here.
* **Rows between two constituents of one merged object are dropped** — the pair no longer denotes two
  objects.
* Of the rows a major merger does disturb, **only claim rows are reconciled**; watch rows are dropped
  and left to the tree, which re-proposes them in the same epoch.

Reconciled claim rows are grouped per `(merged member, merged host)` and resolved as:

| outcome | condition | result |
|---|---|---|
| **success** | every non-minor constituent of the member orbited some constituent of the host | orbiting, dated by the member's **main branch** (below) |
| **inherit** | `merge_rule` accepts the weaker evidence | copies the chosen old row |
| **restart** | otherwise | re-measures from k with a fresh reference direction, carrying the earliest old infall epoch |

**Success dating** uses only rows whose member is the merged member's main branch. If its row with the
host's main branch is orbiting, that row's pericentre and infall epochs are kept unchanged — a member
orbiting a host that absorbs something keeps its own pericentre even if it had an earlier one about the
absorbed object. Otherwise (the main branch orbited only absorbed pieces of the host) the pair takes the
main branch's earliest pericentre and earliest infall over those rows.

`merge_rule='member'` (default since 2026-11) inherits whenever every non-minor constituent of the
member was at least `ST_INFALL` (inside `track_factor * R_host`) toward some constituent of the host, and
takes the **primary's** own row (then the row already joining the two merged endpoints, then the higher
state, then the earlier pericentre). Distance is taken as evidence of boundedness. `merge_rule='orbit'`
inherits only on a minor merger on **both sides of the pair** and otherwise demands a measured
pericentre from every major constituent; it restarts far more pairs.

A restart does **not** generally report the member as central: the state machine promotes the row
straight back to `ST_INFALL` in the same epoch if it is still inside `track_factor * R_host`, restoring
the original infall epoch through `carry`/`rk`.

### Orientation flips

**Rank flips** (`rank_by='epoch'`, step 1b): every epoch, a claim row whose member now outweighs its
host is flipped — roles swapped, reference direction negated, state / pericentre / infall / swept angle /
previous v_r kept (the relative orbit is the same orbit seen from either end). Watch rows are dropped and
re-proposed the right way round. Counted in `diag['n_rank_flips']`.

**Merger flips.** If a merged member now outranks its host, the row is **flipped** — the old host becomes the member —
keeping the verdict, with the separation direction negated and no re-test. This is sound because the
reversal is a change of *identity*. Measured (with the old peak rank): the demoted host is itself already a
member of something 94.7% of the time and a sibling of the promoted object under a shared host 63.5%,
so a flip almost always reorders two satellites inside one hierarchy. Only 0.5% of verdict-carrying
reversals demote a true central, and of those not one is still central at z=0 (54% are absorbed).

**Acausality (fixed by `rank_by='epoch'`).** With the old peak rank, membership *orientation* was
decided with z=0 masses: in 37.9% of central-demoting flips the promoted object was then *lighter* than
the host it demoted (median ratio 1.08). The per-epoch rank removes this at the price of orientation
churn when two objects' masses cross; ties fall back to the peak rank so equal masses never churn.

## 5. Per-track status

From a track's own rows at epoch k, `host_rule` picks the host. `'closest'` (default) takes the claim
(infalling or orbiting) with the smallest r / R_host at that epoch (R_host from the host's own current
multiplicity; ties go to the heavier host), **regardless of class**, and the track's status is its state
with that host. `host` is therefore the *immediate* host: a MAP infalling into a subhalo that orbits a
bigger host is `infalling` (to the subhalo) even if its own pair with the bigger host is orbiting; the
hierarchy is recovered by following `host` (`top_host`). `'heaviest'` is the rule before 2026-11:
orbiting beats infalling, then the heaviest host (`load_scan` reports it for older runs). Within an
epoch every pair is ordered by one rank, so hosts outrank their members and host chains cannot loop. A track with no claim row is `central`; a track whose own track has ended is `absorbed`, hosted
by the object that absorbed it. `top_host` follows `host` transitively to the top of a hierarchy.

`ever_satellite` is a persistent flag that never resets: once orbiting **any** host (picked as `host` or
not), always flagged. At a merger,
`ever_rule='or'` gives the merged object the earliest flag among its non-minor constituents;
`'primary'` counts only the primary's.

## 6. Merged mass

`Trajectories.merged_mass` / `EpochScan.merged_mass`: the multiplicity a track gained **through
mergers** rather than accretion — the sum of `mult_sec` over the Merger nodes on its own main branch.

Only **direct** children are summed, so each particle's single arrival-by-collision is counted once: a
secondary's own earlier mergers are already inside the multiplicity it brings. The sum uses the
**pre-cut** parentage, which makes it exactly invariant to `min_mult` (verified: 0 of 79254 tracks
differ between `min_mult=1` and `min_mult=100`) and independent of every scan parameter. Accreted mass
is then `mult - merged_mass - (formation multiplicity)`.

*Caveat:* this is exact at the **merger** instants while `mult` is sampled at **timeslice** nodes, so
for a track absorbed shortly after its own last timeslice the two disagree. `merged_mass` exceeds the
final multiplicity for 44 of 401760 tracks (0.011%, max ratio 1.68), every one of them a track that was
itself absorbed in that interval. Compare `merged_mass` against `mult` at the same epoch.

## 7. Parameters

| parameter | default | what it does |
|---|---|---|
| `mass_factor` | 4.5 | radius normalisation; **degenerate with `so_delta`** |
| `so_delta` | 200.0 | overdensity label; only `mass_factor/so_delta` matters |
| `search_factor` | 3.0 | tree radius for proposing watch rows; must be `>= track_factor` |
| `track_factor` | 2.0 | **the membership radius**: inside this, a pair becomes a claim |
| `phi_first` | cos 45° | swept-angle gate for a clean first pericentre |
| `phi_lower` | -0.8 | swept-angle fallback to a lower limit |
| `leave_factor` | 3.0 | receding past this reverts a claim to a watch row (`None` disables) |
| `f_min` | 0.2 | minor/major merger split; gates inertness **and** the settling window |
| `n_settle` | 0 | epochs of suppressed pericentre detection after a **major** merger (disabled by default) |
| `n_recent` | 3 | window for the `recent_merger` output only; no effect on detection |
| `merge_rule` | `'member'` | evidence a merged pair needs to keep membership (`'orbit'`: old default) |
| `host_rule` | `'closest'` | host among several claims: smallest r / R_host (`'heaviest'`: old rule) |
| `rank_by` | `'epoch'` | member/host order by this epoch's multiplicity (`'peak'`: old rule) |
| `ever_rule` | `'or'` | how the persistent satellite flag crosses a merger |
| `host_velocity` | `'corrected'` | whether the host's `rel_vel` correction is applied |
| `prune_after` | `None` | drop long-idle watch rows; not needed at n800 scale |

## 8. Scale

Measured on one n800 file, dropping the cut: 5.07× tracks (79254 → 401760) and 5.55× unique pairs
(1.90M → 10.52M), i.e. **pairs per track is flat** (23.9 → 26.2). The added MAPs are small, carry tiny
radii and so propose almost nothing as hosts; they only join existing hosts' member lists, which is
linear in their number. Extrapolated to the full n800: ~84M pairs ever proposed, ~52M live at z=0,
~4.7 GB of pair table on top of ~13 GB of forest arrays, ~35-45 min per scan.

## 9. Open questions

The headline satellite fraction has **no external anchor**, so parameter sweeps give a sensitivity
ranking, not a winner. **HBT-HERONS is the tuning target**, not merely a validation check — in
particular for whether satellites are bound to their indirect parents as well as their direct hosts
(which is what makes transitive membership safe), for `merge_rule`, and for whether per-epoch rank
flips help or only churn.
