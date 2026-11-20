"""Time-resolved central / infalling / orbiting classification of every MAP in a simulation's maplogs
(``read_forest`` -> ``scan_epochs`` -> optional row-matched label files). Run on a COMPUTE node:

    python ~/MAP_analysis/utilities/run_group_scan.py SIM --out /flare/Abacus/ajohnson/group_scan/NAME [--min-mult 100] [--labels]

With ``--sweep SWEEP.json`` the forest is read ONCE and scanned once per point in the file, writing
``<out>/<point name>/``. The forest read is uncached and identical for every point, so a sweep that
re-ran this script per point would pay it N times:

    python run_group_scan.py SIM --out .../sweep_name --sweep sweep.json
    python run_group_scan.py SIM --out .../sweep_name --sweep sweep.json --dry-run   # expand only

SWEEP.json is a list of objects (or an object keyed by point name); each entry names only the knobs
it overrides, the rest coming from the command line. An unknown knob is a hard error. Example:

    [{"name": "fiducial"}, {"name": "mf_3p0", "mass_factor": 3.0}]

Always runs the sanity checks first (forest heads vs the dominant-branch reader on one file, the
timeslice-vs-merger ordering assumption) and writes ``summary.json`` + ``diag.npz`` to ``--out``.
Never writes under /flare/Abacus/AbacusAurora (the simulations).
"""
import argparse, json, sys, time
from glob import glob
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import group_finding as gf


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def check_forest(T, sim, min_mult, nfiles=2):
    """Heads of the forest must equal the dominant-branch reader's heads (every tree head survives to the final
    epoch), with identical positions; absorbed tracks must have no timeslice node at their merge epoch."""
    flist = sorted(glob(str(Path(sim) / "maplogs/*/maplog_z*_*.asdf")))
    res = {}
    for i in np.unique(np.linspace(0, len(flist) - 1, nfiles).astype(int)):
        mb = gf._main_branch_one_file(flist[i], min_mult, False)
        sel = np.flatnonzero((T.file_index == i) & (T.parent_track < 0) & (T.last_k == len(T.grid) - 1))
        same_rows = np.array_equal(np.sort(mb['head_row']), np.sort(T.head_row[sel]))
        ok_pos = False
        if same_rows:
            a = mb['pos'][np.argsort(mb['head_row'])]
            b = T.pos[sel[np.argsort(T.head_row[sel])]]
            ok_pos = bool(np.array_equal(a, b, equal_nan=True))
        res[int(i)] = dict(n_main_branch=int(len(mb['head_row'])), n_forest_heads=int(len(sel)),
                           same_head_rows=bool(same_rows), same_positions=ok_pos)
    ab = np.flatnonzero((T.parent_track >= 0) & (T.merge_k < len(T.grid)))
    res['absorbed_with_sample_at_merge_epoch'] = int((T.row[ab, T.merge_k[ab]] >= 0).sum())
    res['n_absorbed'] = int(len(ab))
    prim = T.parent_track[ab]
    res['primary_missing_at_merge_epoch'] = int((T.row[prim, T.merge_k[ab]] < 0).sum())
    return res


# Every scan_epochs knob that a sweep point may override, with the CLI type.  'phi_first_deg' is the
# only name that differs from scan_epochs': the CLI takes degrees, scan_epochs takes its cosine.
SIM_ROOT = Path('/flare/Abacus/AbacusAurora')   # never written to; see main()

SCAN_KNOBS = {
    'mass_factor': float, 'so_delta': float, 'search_factor': float, 'track_factor': float,
    'phi_first_deg': float, 'phi_lower': float, 'leave_factor': float,
    'host_velocity': str, 'f_min': float, 'n_settle': int, 'n_recent': int, 'ever_rule': str, 'merge_rule': str,
    'host_rule': str, 'rank_by': str, 'prune_after': int,
}


def scan_kwargs(point):
    """``point`` (a dict of SCAN_KNOBS values) as scan_epochs keyword arguments."""
    kw = {k: v for k, v in point.items() if k != 'phi_first_deg'}
    kw['phi_first'] = float(np.cos(np.radians(point['phi_first_deg'])))
    return kw


def load_sweep(path, base):
    """Parse a sweep file into [(name, point)], each point a full set of SCAN_KNOBS.

    The file is a JSON list of objects (or an object keyed by point name); each entry overrides
    ``base`` with the knobs it names. An unknown knob is an error -- a typo must not cost a whole
    job's walltime. An entry with no overrides is the fiducial point.
    """
    spec = json.loads(Path(path).read_text())
    if isinstance(spec, dict):
        spec = [dict(v, name=k) for k, v in spec.items()]
    points = []
    for i, entry in enumerate(spec):
        entry = dict(entry)
        name = entry.pop('name', None)
        bad = set(entry) - set(SCAN_KNOBS)
        if bad:
            raise SystemExit(f"sweep point {name or i}: unknown knob(s) {sorted(bad)}; "
                             f"known: {sorted(SCAN_KNOBS)}")
        point = dict(base)
        point.update({k: (None if v is None else SCAN_KNOBS[k](v)) for k, v in entry.items()})
        if name is None:
            name = '_'.join(f"{k}{entry[k]}" for k in sorted(entry)).replace('.', 'p') or 'fiducial'
        points.append((str(name), point))
    names = [n for n, _ in points]
    if len(set(names)) != len(names):
        raise SystemExit(f"sweep point names must be unique; got {names}")
    return points


def run_point(T, sim, name, point, out, chk, min_mult, workers, save_scan=False, labels=False):
    """One scan_epochs call on an already-read forest; writes summary.json + diag.npz under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    N, K = T.mult.shape
    log(f'scanning {name}: ' + json.dumps(point))
    t0 = time.time()
    sc = gf.scan_epochs(T, workers=workers, verbose=True, **scan_kwargs(point))
    log(f'scan {name} done in {time.time() - t0:.0f} s')
    count = lambda v: [int((sc.status[:, k] == v).sum()) for k in range(K)]

    summ = dict(sim=sim, point=name, n_tracks=int(N), n_epochs=int(K), redshift=T.redshift.tolist(),
                checks=chk, params=sc.params, min_mult=int(min_mult),
                n_central=count(0), n_infalling=count(1), n_orbiting=count(2), n_absorbed=count(3),
                n_ever_satellite=[int(sc.ever_satellite[:, k].sum()) for k in range(K)],
                n_lower_limit=[int(((sc.lower_reason[:, k] > 0) & (sc.status[:, k] == 2)).sum()) for k in range(K)],
                scan_seconds=time.time() - t0)
    (out / 'summary.json').write_text(json.dumps(summ, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    np.savez(out / 'diag.npz', redshift=T.redshift, **sc.diag)
    alive = lambda k: max(1, summ['n_central'][k] + summ['n_infalling'][k] + summ['n_orbiting'][k])
    fsat = [round(summ['n_orbiting'][k] / alive(k), 3) for k in (0, K // 2, K - 1)]
    log(f'{name}: satellite (orbiting) fraction of alive MAPs, first / middle / last epoch: {fsat}')
    if save_scan:
        np.savez(out / 'scan.npz', status=sc.status, host=sc.host, infall_epoch=sc.infall_epoch,
                 peri_epoch=sc.peri_epoch, lower_reason=sc.lower_reason, r_over_R=sc.r_over_R,
                 ever_satellite=sc.ever_satellite, ever_epoch=sc.ever_epoch, ever_host=sc.ever_host,
                 recent_merger=sc.recent_merger, rank=sc.rank, file_index=T.file_index,
                 host_ngen=sc.host_ngen, merged_mass=sc.merged_mass, mult=T.mult,
                 head_row=T.head_row, row=T.row, redshift=T.redshift)
        log(f'{name}: saved scan.npz')
    if labels:
        paths = gf.write_row_labels(T, sc, sim, out / 'rowlabels', min_mult=min_mult)
        log(f'{name}: wrote {len(paths)} row-label files under {out / "rowlabels"}')
    return fsat[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sim')
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-mult', type=int, default=100)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--host-velocity', default='corrected', choices=['raw', 'corrected'])
    ap.add_argument('--f-min', type=float, default=0.2)
    ap.add_argument('--n-settle', type=int, default=0,
                    help='epochs of suppressed pericentre detection after a MAJOR merger (0: disabled)')
    ap.add_argument('--n-recent', type=int, default=3,
                    help='window for the recent_merger output only; no effect on detection')
    ap.add_argument('--ever-rule', default='or', choices=['or', 'primary'])
    ap.add_argument('--merge-rule', default='member', choices=['orbit', 'member'],
                    help="what a merged pair needs to keep membership: 'orbit' requires every non-minor "
                         "constituent to have orbited, 'member' accepts infalling and takes the primary's state")
    ap.add_argument('--host-rule', default='closest', choices=['closest', 'heaviest'],
                    help="host among several claims: smallest r/R_host whatever the class, or orbiting-then-heaviest (old rule)")
    ap.add_argument('--rank-by', default='epoch', choices=['epoch', 'peak'],
                    help="order (member, host) by each epoch's multiplicity, or by peak multiplicity (old rule)")
    ap.add_argument('--prune-after', type=int, default=None)
    # Geometry knobs: scan_epochs' own defaults, previously not reachable from the command line.
    ap.add_argument('--mass-factor', type=float, default=4.5)
    ap.add_argument('--so-delta', type=float, default=200.0)
    ap.add_argument('--search-factor', type=float, default=3.0)
    ap.add_argument('--track-factor', type=float, default=2.0)
    ap.add_argument('--phi-first-deg', type=float, default=45.0, help='degrees; recorded as its cosine')
    ap.add_argument('--phi-lower', type=float, default=-0.8)
    ap.add_argument('--leave-factor', type=float, default=3.0)
    ap.add_argument('--sweep', default=None, metavar='SWEEP.json',
                    help='scan the forest once per point in SWEEP.json, into <out>/<point name>/')
    ap.add_argument('--dry-run', action='store_true',
                    help='expand the sweep points and exit without reading any maplog')
    ap.add_argument('--labels', action='store_true', help='write the row-matched <maplog>.rowlabels.npz files')
    ap.add_argument('--save-scan', action='store_true', help='also save the (N,K) scan arrays to scan.npz')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    # Compare resolved paths on both sides: /flare is a symlink to /lus/flare/projects here, so a
    # literal '/flare/Abacus/AbacusAurora' prefix test never matched a resolved --out.
    if any(out == r or out.is_relative_to(r)
           for r in {SIM_ROOT, Path(SIM_ROOT.expanduser().as_posix()).resolve()}):
        sys.exit(f"refusing to write under the simulation tree ({out})")

    base = {k: getattr(a, k) for k in SCAN_KNOBS}
    if a.sweep:
        points = load_sweep(a.sweep, base)
        # scan.npz is ~1.1 GB per point on n800 and the row labels are a per-point maplog-sized tree;
        # a sweep wants the small summary/diag outputs only. Re-run the chosen point without --sweep.
        if a.save_scan or a.labels:
            sys.exit("--save-scan/--labels are per-run outputs, too large for a sweep; "
                     "re-run the selected point on its own")
    else:
        points = [(None, base)]

    log(f'{len(points)} point(s): ' + json.dumps([n for n, _ in points]))
    for name, point in points:
        log(f'  {name or "(single run)"}: ' + json.dumps(point))
    if a.dry_run:
        log('dry run: no maplog read')
        return

    out.mkdir(parents=True, exist_ok=True)
    # The forest read is the unshared cost (no cache) and is identical for every point in a sweep,
    # so it is paid once here rather than per point. rel_vel is needed if ANY point corrects for it.
    need_rel = any(p['host_velocity'] == 'corrected' for _, p in points)
    log('reading forest', a.sim)
    T = gf.read_forest(a.sim, min_mult=a.min_mult, with_rel_vel=need_rel, nworkers=a.workers)
    N, K = T.mult.shape
    log(f'{N} tracks, {K} epochs (z {T.redshift[0]:.2f} -> {T.redshift[-1]:.2f}); absorbed {(T.parent_track >= 0).sum()}')
    chk = check_forest(T, a.sim, a.min_mult)
    log('checks:', json.dumps(chk))

    results = {}
    for name, point in points:
        dest = out if name is None else out / name
        results[name or 'single'] = run_point(T, a.sim, name or 'single', point, dest, chk,
                                              a.min_mult, a.workers, a.save_scan, a.labels)
    if a.sweep:
        (out / 'sweep.json').write_text(json.dumps(
            [dict(name=n, **p) for n, p in points], indent=1))
        log('final-epoch satellite fraction by point: ' + json.dumps(results))
    log('done')


if __name__ == '__main__':
    main()
