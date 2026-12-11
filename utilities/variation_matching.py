"""Match the MAPs of parameter-variation runs to those of a default run (same ICs, one MAP parameter changed).

Abundance matching each run separately selects different objects when a parameter changes the multiplicities, so
here each variation's MAPs are matched object-by-object to the default run's with the MAP-vs-MAP trajectory matcher
of ``map_by_map_comparison`` (run A = default, run B = variation; see that module's docstring for the method). A
sample can then be chosen once, in the default run, and followed into every variation through the matches.

Typical use from a notebook::

    import variation_matching as vm
    vmatch = vm.match_variations_to_default(default_dir, {'Aaccrete_m51': dir1, ...}, z_cmp=0.2,
                                            cache_dir='../analysis_data/variation_matches')
    r = vmatch['Aaccrete_m51']
    r['idx']                       # per default MAP: index of its match in the variation's arrays, or -1
    r['var_pos'][r['idx'][sel]]    # positions in the variation of default MAPs `sel` (all matched)

The default run's histories are read once and reused for every variation. Each variation's result is cached as
``<cache_dir>/<default>__<variation>_z<z_cmp>.npz`` together with the settings it was made with; a call with
different settings recomputes it (``force=True`` recomputes regardless).
"""
import json
from pathlib import Path

import numpy as np

from utilities import read_maplog_dir, InputFile
import map_by_map_comparison as mbm

_KEYS = ['pos', 'vel', 'mult', 'control', 'timestep', 'node_type', 'density', 'vel_disp']
DEFAULT_MATCH_KW = dict(n_bins=20, n_per_bin=4000, tier_by='rank', n_min_common=1, tier_rule='mutual')
_ARRAYS = ('idx', 'dist', 'out_def', 'out_var', 'def_rows', 'var_rows',
           'def_pos', 'def_mult', 'var_pos', 'var_mult', 'tier_def')


def _min_multiplicity(rdir):
    return int(InputFile(str(Path(rdir) / 'abacus.par'))['Map_MinMultiplicity'])


def _cache_path(cache_dir, default_dir, name, z_cmp):
    return Path(cache_dir) / f"{Path(default_dir).name}__{name}_z{z_cmp:g}.npz"


def _load(path, settings):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as d:
        if json.loads(str(d['settings'])) != settings:
            return None
        out = {k: d[k] for k in _ARRAYS}
        out.update(json.loads(str(d['meta'])))
    return out


def match_variations_to_default(default_dir, variations, z_cmp=0.2, n_lookback=5, minor_frac=0.1, match_kw=None,
                                cache_dir=None, force=False, nworkers=8, verbose=True):
    """Match every variation run's MAPs to the default run's, at the timeslice nearest ``z_cmp``.

    Parameters
    ----------
    default_dir : str or Path
        The default (reference) run directory: run A of every match.
    variations : dict {name: run directory}
        The variation runs, each matched to the default separately (run B).
    z_cmp : float
        Redshift of the comparison timeslice (the nearest MapLog timeslice of each run is used).
    n_lookback, minor_frac :
        History length and minor-merger fraction for ``map_by_map_comparison.prepare_run``. These runs log only
        a handful of MapLog epochs, so ``n_lookback`` larger than that number adds nothing.
    match_kw : dict, optional
        Keyword arguments for ``map_by_map_comparison.match`` (e.g. ``link_scale``, ``n_min_common``,
        ``n_per_bin``). Default ``DEFAULT_MATCH_KW``: tiers by rank (the same top-N of each run, since the
        variation shifts multiplicities), a single common epoch allowed (these runs log only ~6 epochs, and most
        MAPs have 1-2 since their last major merger), and mutually-best pairs (the 1x1 rule rejects most MAPs in
        crowded regions). On Aaccrete_m51 this matches 90% of the default's MAPs, >99% above mult 300.
    cache_dir : str or Path, optional
        Where to cache each variation's result (see the module docstring). None: no caching.
    force : bool
        Recompute even when a cached result with the same settings exists.

    Returns
    -------
    dict {name: result}. Each result is a dict with, over the default run's MAPs at that step (mult >= the smallest
    Map_MinMultiplicity of the runs, in maplog order):
        ``idx``      index into the variation's arrays of each default MAP's match, -1 if unmatched
        ``dist``     match distance (in units of the pair's halo radius by default), NaN if unmatched
        ``tier_def`` the matcher's tier in which each default MAP was matched (-1 if unmatched)
        ``out_def``  matcher outcome per default MAP (index into ``map_by_map_comparison.OUTCOME_NAMES``)
        ``def_pos``, ``def_mult``, ``def_rows`` (rows of the default maplog)
    and over the variation's MAPs: ``out_var``, ``var_pos``, ``var_mult``, ``var_rows``; plus ``name``, ``dir``,
    ``default_dir``, ``step_def``, ``step_var``, ``z_def``, ``z_var``, ``box`` and ``match_fraction`` (fraction of
    the default's MAPs matched).
    """
    match_kw = dict(DEFAULT_MATCH_KW) if match_kw is None else dict(match_kw)
    mult_min = min([_min_multiplicity(default_dir)] + [_min_multiplicity(d) for d in variations.values()])
    settings = dict(z_cmp=z_cmp, n_lookback=n_lookback, minor_frac=minor_frac, mult_min=mult_min,
                    match_kw={k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v) for k, v in match_kw.items()})

    results, todo = {}, {}
    for name, vdir in variations.items():
        path = _cache_path(cache_dir, default_dir, name, z_cmp) if cache_dir is not None else None
        cached = None if (force or path is None) else _load(path, settings)
        if cached is not None:
            if verbose:
                print(f"[cache hit] {name}: {cached['match_fraction']:.1%} of default MAPs matched")
            results[name] = cached
        else:
            todo[name] = (vdir, path)
    if not todo:
        return results

    ml_def = read_maplog_dir(default_dir, compute_pids=True, keys=_KEYS, nworkers=nworkers)
    header = ml_def['header']
    run_def = mbm.prepare_run(ml_def, default_dir, z_cmp, mult_min, n_lookback, minor_frac, nworkers,
                              tag='default', verbose=verbose)
    del ml_def

    for name, (vdir, path) in todo.items():
        if verbose:
            print(f"\n===== {name} ({vdir}) =====")
        ml = read_maplog_dir(vdir, compute_pids=True, keys=_KEYS, nworkers=nworkers)
        run_var = mbm.prepare_run(ml, vdir, z_cmp, mult_min, n_lookback, minor_frac, nworkers,
                                  tag=name, verbose=verbose)
        del ml
        ctx = mbm.combine_runs(run_def, run_var, header, z_cmp, mult_min, n_lookback, minor_frac,
                               names=('default', name), verbose=verbose)
        res = mbm.match(ctx, verbose=verbose, **match_kw)

        LA, LB = ctx['LA'], ctx['LB']
        idx = np.full(ctx['NA'], -1, np.int64)
        dist = np.full(ctx['NA'], np.nan, np.float32)
        idx[res['mp_ia']] = res['mp_ib']
        dist[res['mp_ia']] = res['mp_dist']
        out = dict(idx=idx, dist=dist, out_def=res['outA'], out_var=res['outB'], tier_def=res['tier_A'],
                   def_rows=LA['rows'], var_rows=LB['rows'],
                   def_pos=LA['pos'].astype(np.float32), def_mult=LA['mult'].astype(np.int64),
                   var_pos=LB['pos'].astype(np.float32), var_mult=LB['mult'].astype(np.int64))
        meta = dict(name=name, dir=str(vdir), default_dir=str(default_dir), step_def=int(LA['step']),
                    step_var=int(LB['step']), z_def=float(LA['z']), z_var=float(LB['z']), box=float(ctx['L']),
                    match_fraction=float((idx >= 0).mean()))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, settings=json.dumps(settings), meta=json.dumps(meta), **out)
        out.update(meta)
        results[name] = out
        del ctx, run_var, res
    return {name: results[name] for name in variations}


def match_summary(results, mult_bins=(20, 50, 100, 300, 1000, 1e4, np.inf)):
    """Fraction of the default's MAPs matched in each variation, overall and in bins of default multiplicity.
    Returns a pandas DataFrame, one row per variation."""
    import pandas as pd
    rows = {}
    for name, r in results.items():
        m, ok = r['def_mult'], r['idx'] >= 0
        row = {'matched (all)': ok.mean()}
        for lo, hi in zip(mult_bins[:-1], mult_bins[1:]):
            s = (m >= lo) & (m < hi)
            row[f'mult [{lo:g}, {hi:g})'] = ok[s].mean() if s.any() else np.nan
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient='index')
