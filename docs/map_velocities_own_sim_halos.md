# MAP velocities relative to halos from their own simulation

Goal: the `compare_velocity_distributions` plot (`utilities/match_maps_to_tng.py`), but with MAP velocities
measured against host halos from the **same** simulation (Rockstar + Consistent Trees there, HBT-HERONS on Aurora),
instead of against TNG300 halos.

## Why

`compare_velocity_distributions(frame='host')` assigns each MAP to a TNG halo (`map_tng_hod.match_maps_to_tng_halos`)
and plots `|v_MAP - v_halo|` with `v_halo = GroupVel / a` of the TNG halo. That velocity difference is taken
**across two simulations** (Abacus with TNG phases vs TNG hydro), so the bulk-flow mismatch between the codes is mixed
into the MAPs' host-relative velocities. A host from the MAP's own simulation removes it. `frame='disp'` avoids the
cross-simulation difference by using each catalog's own members, but needs >= 2 members per host.

## What is needed

1. **Match MAPs to own-sim halos** at one epoch. Reuse the logic of `match_maps_to_tng_halos` (smallest `dx / R_halo`,
   periodic, binding tie-break within `tie_tol`), with halo centres, radii and velocities from the Rockstar/CT catalog.
   Keep central/satellite definitions as in the HODs: the highest-multiplicity MAP of a halo is its central.
   For Rockstar, use host halos only (`pid == -1`, or `upid == -1` for hosts of hosts) as hosts; subhalos are not hosts.
2. **Velocities in the same convention.** MAP velocities come from the MapLog; check their units/convention against
   what `compare_velocity_distributions` already does for MAPs. Rockstar `vx, vy, vz` are physical peculiar km/s
   (halo core bulk velocity); positions are comoving Mpc/h. Check the box-frame origin (Abacus MAP positions are
   centred on 0, Rockstar catalogs usually run 0..L) before matching.
3. **Plot.** Either generalise `compare_velocity_distributions` to take a host catalog (positions, radii, velocities,
   masses) instead of a TNG basePath, or write a sibling function; keep the same panels, abundance selection and
   mass bins so the plot is directly comparable with the TNG version.

## Related work on Aurora (Dec 2026)

- HBT-HERONS is being run on `/flare/Abacus/ajohnson/TNG300_756_MAP_paper_HBT` (paper MAP parameters, abacus c89a9608;
  full particle time slices at TNG300 snapshots 17-84, last = z 0.19728). Catalogue:
  `/flare/Abacus/ajohnson/hbt/TNG300_756_MAP_paper_HBT/subcat_swiftsim/` (HBT snapshot k = TNG snap 17+k).
  HBT subhalos carry `PhysicalAverageVelocity` and `PhysicalMostBoundVelocity` (physical peculiar km/s); a host's
  velocity is its central subhalo's (`Rank == 0` within a `HostHaloId`). This gives the same plot on Aurora.
- Pipeline: `pbs/run_hbt_prep.pbs` (convert + FOF labels) then `pbs/run_hbt.pbs`. These MAPs are not bit-identical to
  `TNG300_756_MAP_paper` (extra outputs change the step sequence); compare HBT with this run's own MAPs.
