# Group-finding sweeps

Each file is a list of points for `utilities/run_group_scan.py --sweep`; a point names only the knobs
it overrides, everything else coming from the command line. Point names must be unique and an unknown
knob is a hard error (a typo must not cost a job's walltime). Expand without reading any maplog with
`--dry-run`.

The forest is read once per job (19 s on n800 with 32 workers) and scanned once per point (~7 min on
n800), so the per-point cost is the scan, not the read. **`--min-mult` cannot be swept**: it is applied
in `read_forest`, before the sweep loop, so it needs a separate job.

## `group_batch1.json` — what moves the satellite set (run 2026-11-11, job 9074611)

`mass_factor` x5, `n_settle` x4, `f_min` x4, `ever_rule` x1. Result, as the f_sat span at z = 0.25:

| knob | span | note |
|---|---|---|
| `mass_factor` | 0.0370 | exactly degenerate with `so_delta` (ratio only), so one knob |
| `n_settle` | 0.0226 | mostly moves the lower-limit share of orbiting, not f_sat |
| `f_min` | 0.0030 | lands on `ever_satellite`, not on `status` |
| `ever_rule` | 0.0000 | `max |f_sat(or) - f_sat(primary)|` over all 100 epochs is exactly 0 |

## `group_orbit.json` — the pericentre geometry (batch 2)

The knobs that decide what "orbit" means at all, untouched by batch 1: `track_factor` (where tracking
and the reference direction begin), `phi_first` (how far the separation must swing for a v_r flip to
count), `phi_lower` (the swept-angle lower limit) and `leave_factor` (where a receding infaller is
called a fly-by).

**`search_factor` >= `track_factor` is a hard requirement, not a preference.** Pairs only enter the
table when the per-epoch tree finds them within `search_factor * R_host`; a pair that is never
proposed can never start tracking, however generous `track_factor` is. The fiducial `search_factor`
is 3.0, so the `tf_3p0` and `tf_4p0` points raise it to 5.0 and must be compared against `sf_5p0`,
not against `fiducial`. `sf_5p0` is also the null test for the search radius itself: at fixed
`track_factor` it should reproduce `fiducial` exactly, and any difference means the fiducial search
radius was already binding.

`leave_off` (`leave_factor: null`) disables the fly-by reversion entirely — the other null test.
