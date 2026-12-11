"""MAP <-> TNG comparison: input distributions and (MAP vs TNG galaxy) analysis plots.

Meant to be imported from a notebook (``Matching.ipynb``).

* Distributions (below): ``plot_map_multiplicity_distribution``,
  ``plot_tng_stellar_mass_distribution``, ``plot_tng_subhalo_mass_distribution``
  (TNG catalog loaded once with ``load_tng_subhalo_masses``). These are for
  choosing the cuts of the hierarchical MAP -> TNG group -> subhalo matcher.
* Analysis plots (``make_HOD_plot``, ``halowise_map_galaxies``,
  ``compare_*``, ``plot_map_halo_mass_frac``) consume a MAP -> TNG halo match
  (``gm_dict`` = ``{group_id: rec}`` with ``rec.map_pids``). The old
  position-only halo matcher that produced it has been removed, so these need
  the hierarchical matcher (not yet written) before they run again.

Units: everything is in h units -- positions/BoxSize in Mpc/h, masses in
Msun/h (Abacus ``ParticleMassHMsun``; TNG catalog masses are 1e10 Msun/h).
"""

import os
import pickle
from glob import glob
import h5py
import matplotlib.pyplot as plt
from matplotlib import colormaps
import numpy as np
from astropy import units as u
import illustris_python as il
from scipy.spatial import cKDTree

# `abacus` is an editable meson-python install whose import *finder* rebuilds
# the C++ extension (build/cp313) on any `import abacus.*` -- even pure-Python
# submodules. This script is single-process/single-node (no MPI), but a run
# script may still launch several of these concurrently (e.g. one per test in
# a .pbs TEST list), and those separate processes rebuilding build/cp313 at the
# same time would corrupt it ("ninja: error: rebuilding 'build.ninja'"). The
# only abacus dependency in this code path is abacus.param.InputFile, which is
# pure Python (io + shlex), so load it straight from source and register it in
# sys.modules. Seeding the module cache makes Python resolve `from abacus.param
# import InputFile` from cache without ever consulting the meson-python finder
# -- both here and in utilities below, which imports it at module scope.
# No rebuild, no editable build needed at all.
import os
import sys
import types
import importlib.util
from pathlib import Path

if "abacus.param" not in sys.modules:
    _if_src = Path(os.environ.get("ABACUS_REPO", Path.home() / "abacus")) / "py/abacus/param/input_file.py"
    _spec = importlib.util.spec_from_file_location("abacus.param.input_file", _if_src)
    _ifmod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_ifmod)
    _abacus = sys.modules.setdefault("abacus", types.ModuleType("abacus"))
    if not hasattr(_abacus, "__path__"):
        _abacus.__path__ = []  # mark as a package so `abacus.param` is a valid child
    _param = types.ModuleType("abacus.param")
    _param.InputFile = _ifmod.InputFile
    _abacus.param = _param
    sys.modules["abacus.param"] = _param

# Centralized maplog reader: change reading behavior in one place (utilities)
# and it propagates here.
from utilities import (resolve_save, save_figure, read_maplog_dir, get_threshold, get_sci_not, get_xi, xi_poisson,
                       get_available_tng_snapshots, map_step_for_redshift,
                       _xi_plot_values, _ratio_suffix, read_gm_dict_for_maplog,
                       map_satellite_mask, rel_vel_healpix_to_vector)


# --------------------------------------------------------------------------- #
# Input distributions (MAP multiplicity, TNG stellar / subhalo mass), for
# choosing matching cuts. All number densities are per (Mpc/h)^3.
# --------------------------------------------------------------------------- #
def _log_edges(x, nbins, integer=False):
    """Log-spaced bin edges spanning the positive values of ``x``.

    With ``integer`` (MAP multiplicities) the edges are rounded to half-integers
    and deduplicated, so every bin holds a whole number of integer values and
    the low-multiplicity end doesn't show a comb from empty bins.
    """
    x = x[x > 0]
    lo, hi = x.min(), x.max()
    if integer:
        # endpoints round to lo and hi+1, so the edges e-0.5 enclose [lo, hi]
        return np.unique(np.round(np.logspace(np.log10(lo), np.log10(hi + 1), nbins + 1))) - 0.5
    return np.logspace(np.log10(lo), np.log10(hi * (1 + 1e-9)), nbins + 1)


def _plot_number_density(axes, samples, BoxSize, edges, abundances, color, label):
    """Draw dn/dlog10(x) (``axes[0]``) and n(>=x) (``axes[1]``) for ``samples``.

    ``samples`` is a list of ``(values, linestyle, sublabel)``; the first one is
    the reference sample whose abundance thresholds are marked (dotted lines)
    and returned as ``{abundance: threshold}``.
    """
    V = BoxSize ** 3
    dlog = np.log10(edges[1:] / edges[:-1])
    for values, ls, sub in samples:
        name = label if sub is None else f'{label} {sub}'.strip()
        counts, _ = np.histogram(values, bins=edges)
        centers = np.sqrt(edges[1:] * edges[:-1])
        ok = counts > 0
        axes[0].plot(centers[ok], counts[ok] / V / dlog[ok], ls=ls, color=color, label=name)
        xs = np.sort(values[values > 0])[::-1]
        axes[1].plot(xs, np.arange(1, xs.size + 1) / V, ls=ls, color=color, label=name)

    ref = samples[0][0]
    ref = ref[ref > 0]
    thresholds = {}
    for a, t in zip(np.atleast_1d(abundances),
                    get_threshold(ref, BoxSize * u.Mpc, guess=0, abundance=abundances)):
        thresholds[float(a)] = float(t)
        for ax in axes:
            ax.axvline(t, color=color, ls=':', lw=1)
        axes[1].axhline(a, color='0.5', ls=':', lw=1)
        # stack labels from overplotted calls instead of drawing them on top of each other
        axes[1].annotate(f'{t:.3g}', (t, a), color=color, fontsize=8,
                         xytext=(3, 3 + 10 * len(axes[1].texts)), textcoords='offset points')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_yscale('log')
    axes[0].set_ylabel(r'$dn/d\log_{10}x\ [h^3\,{\rm Mpc}^{-3}\,{\rm dex}^{-1}]$')
    axes[1].set_ylabel(r'$n(\geq x)\ [h^3\,{\rm Mpc}^{-3}]$')
    return thresholds


def _new_axes(axes, panel_size):
    if axes is not None:
        return axes[0].figure, axes
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_size[0], panel_size[1]),
                             constrained_layout=True)
    return fig, axes


# TNG subhalo mass types: load_tng_subhalo_masses key, and line style when
# overplotted on the MAP mass distribution
_TNG_MASS_KEYS = {'dm': 'mdm', 'stellar': 'mstar', 'total': 'mtot'}
_TNG_MASS_LS = {'dm': '--', 'stellar': '-.', 'total': (0, (5, 1, 1, 1, 1, 1))}


def plot_map_multiplicity_distribution(maplog, redshift=0.2, label='MAP',
                                       tng=None, tng_mass=('dm',),
                                       abundances=(5.01e-3,), nbins=40,
                                       axes=None, color='C0',
                                       tng_colors=('C3', 'C2', 'C1', 'C4'),
                                       panel_size=(5, 3.6)):
    """Distribution of MAP mass (``mult * ParticleMassHMsun``) at the timeslice nearest ``redshift``.

    Left: dn/dlog10(M); right: cumulative n(>=M), with the threshold for each of
    ``abundances`` marked (dotted). The bottom axis is mass [Msun/h], the top
    axis the multiplicity itself. Pass ``axes`` (from an earlier call) to
    overplot another maplog.

    ``tng`` overplots TNG subhalo mass distributions on the same mass axis: one
    ``load_tng_subhalo_masses`` dict or a list of them (one color each from
    ``tng_colors``). ``tng_mass`` picks which of their masses to draw, any of
    ``'dm'`` (dashed), ``'stellar'`` (dash-dot), ``'total'`` (dash-dot-dot); all
    valid subhalos, with each curve's own abundance threshold marked.

    ``maplog`` is a ``read_maplog_dir`` dict (``compute_pids`` not needed).
    Returns ``(fig, axes, info)``; ``info`` has ``mult`` (the selected MAPs),
    ``step``, ``redshift``, ``Mp``, ``thresholds`` ({abundance: mult}) and
    ``tng_thresholds`` ({curve label: {abundance: mass}}).
    """
    hdr = maplog['header']
    BoxSize = float(hdr['BoxSize'])
    Mp = float(hdr['ParticleMassHMsun'])
    step, z = map_step_for_redshift(maplog, redshift)
    mult = np.asarray(maplog['mult'][maplog['control'] == 4 * step + 3])

    first = axes is None
    fig, axes = _new_axes(axes, panel_size)
    # bin in multiplicity (half-integer edges), then convert edges and values to mass
    thresholds = _plot_number_density(axes, [(mult * Mp, '-', None)], BoxSize,
                                      _log_edges(mult, nbins, integer=True) * Mp,
                                      abundances, color, label)
    thresholds = {a: t / Mp for a, t in thresholds.items()}

    tng_thresholds = {}
    if tng is not None:
        runs = [tng] if isinstance(tng, dict) else list(tng)
        for subs, c in zip(runs, tng_colors):
            if abs(subs['redshift'] - z) > 0.01:
                print(f"WARNING: {subs['label']} is at z={subs['redshift']:.3f}, "
                      f"MAPs at z={z:.3f}")
            for mt in tng_mass:
                x = subs[_TNG_MASS_KEYS[mt]]
                name = f"{subs['label']} {mt}"
                tng_thresholds[name] = _plot_number_density(
                    axes, [(x, _TNG_MASS_LS[mt], None)], subs['BoxSize'],
                    _log_edges(x, nbins), abundances, c, name)

    if first:
        for ax in axes:
            ax.set_xlabel(r'$M\ [h^{-1}M_\odot]$  (MAP: ${\rm mult}\times m_p$)')
            top = ax.secondary_xaxis('top', functions=(lambda M: M / Mp, lambda m: m * Mp))
            top.set_xlabel('MAP multiplicity')
        title = f'MAP mass, step {step} (z = {z:.3f})'
        fig.suptitle(title + (' vs TNG subhalos' if tng is not None else ''))
    axes[1].legend(fontsize=8, loc='lower left')

    print(f'{label}: step {step} (z={z:.3f}), {mult.size} MAPs in '
          f'({BoxSize:g} Mpc/h)^3, m_p = {Mp:.3e} Msun/h')
    print(f'  mult min / median / max = {mult.min()} / {np.median(mult):g} / {mult.max()}')
    for a, t in thresholds.items():
        print(f'  n = {a:.2e} (Mpc/h)^-3  ->  mult >= {t:g}  (M >= {t * Mp:.3e} Msun/h)')
    for name, th in tng_thresholds.items():
        for a, t in th.items():
            print(f'  {name}: n = {a:.2e} (Mpc/h)^-3  ->  M >= {t:.3e} Msun/h')
    return fig, axes, dict(mult=mult, step=step, redshift=z, Mp=Mp,
                           thresholds=thresholds, tng_thresholds=tng_thresholds)


def _tng_dm_particle_mass(basePath, snapno):
    """TNG dark-matter particle mass [Msun/h], from the snapshot header MassTable.

    Without a local snapshot (e.g. TNG300-1, group catalogs only), it is the
    DM mass / DM particle count of the largest group.
    """
    dm = il.snapshot.partTypeNum('dm')
    files = sorted(glob(os.path.join(basePath, f'snapdir_{snapno:03d}', '*.hdf5')))
    if files:
        with h5py.File(files[0], 'r') as h:
            return float(h['Header'].attrs['MassTable'][dm]) * 1e10
    g = il.groupcat.loadHalos(basePath, snapno, fields=['GroupMassType', 'GroupLenType'])
    return float(g['GroupMassType'][0, dm] / g['GroupLenType'][0, dm]) * 1e10


def load_tng_subhalo_masses(basePath, snapno):
    """Masses, positions and central/satellite status of every valid TNG subhalo.

    Keeps only ``SubhaloFlag``-valid subhalos; dark-matter-only runs have no
    ``SubhaloFlag`` (it marks non-cosmological baryonic clumps), so there every
    subhalo is kept. A subhalo is a *central* if it is its group's
    ``GroupFirstSub``. Masses are in Msun/h, positions in Mpc/h. Returns a dict
    with ``mstar``, ``mdm``, ``mtot`` (``SubhaloMass``), ``pos``,
    ``is_central``, ``grnr`` (parent group index), ``index`` (original subhalo
    index, what ``subhalo_matching_to_dark`` indexes) and ``BoxSize`` [Mpc/h],
    ``redshift``, ``m_dm`` (DM particle mass), ``label`` (the TNG run name
    taken from ``basePath``), ``n_all`` (all subhalos, valid or not) and the
    ``basePath`` / ``snapno`` it was loaded from.
    """
    hdr = il.groupcat.loadHeader(basePath, snapno)
    fields = ['SubhaloMassType', 'SubhaloMass', 'SubhaloGrNr', 'SubhaloPos']
    try:
        subs = il.groupcat.loadSubhalos(basePath, snapno, fields=fields + ['SubhaloFlag'])
        flag = subs['SubhaloFlag'].astype(bool)
    except Exception as e:   # DMO run: illustris_python raises on a missing field
        if 'SubhaloFlag' not in str(e):
            raise
        subs = il.groupcat.loadSubhalos(basePath, snapno, fields=fields)
        flag = np.ones(subs['count'], dtype=bool)
    first_sub = il.groupcat.loadHalos(basePath, snapno, fields=['GroupFirstSub'])
    index = np.nonzero(flag)[0]
    grnr = subs['SubhaloGrNr'][flag]
    star, dm = il.snapshot.partTypeNum('star'), il.snapshot.partTypeNum('dm')
    run = [p for p in Path(basePath).parts if p.startswith('TNG')]
    return dict(
        mstar=subs['SubhaloMassType'][flag, star] * 1e10,
        mdm=subs['SubhaloMassType'][flag, dm] * 1e10,
        mtot=subs['SubhaloMass'][flag] * 1e10,
        pos=subs['SubhaloPos'][flag] / 1e3,
        is_central=first_sub[grnr] == index,
        grnr=grnr, index=index,
        BoxSize=hdr['BoxSize'] / 1e3, redshift=hdr['Redshift'],
        m_dm=_tng_dm_particle_mass(basePath, snapno),
        label=run[-1] if run else 'TNG', n_all=int(subs['count']),
        basePath=str(basePath), snapno=int(snapno))


def _tng_samples(x, subs, split):
    if not split:
        return [(x, '-', None)]
    return [(x, '-', 'all'), (x[subs['is_central']], '--', 'centrals'),
            (x[~subs['is_central']], '-.', 'satellites')]


def _print_tng_summary(subs, x, name, thresholds):
    cen = subs['is_central']
    print(f"{subs['label']} (z={subs['redshift']:.3f}): {x.size} valid subhalos "
          f"of {subs['n_all']}, {cen.sum()} centrals; m_DM = {subs['m_dm']:.3e} Msun/h")
    print(f'  {name} = 0 for {np.count_nonzero(x <= 0)} subhalos '
          f'({np.count_nonzero((x <= 0) & cen)} centrals) -- not shown on log axes')
    for a, t in thresholds.items():
        sel = x >= t
        print(f'  n = {a:.2e} (Mpc/h)^-3  ->  {name} >= {t:.3e} Msun/h  '
              f'({sel.sum()} subhalos, satellite fraction {np.mean(~cen[sel]):.3f})')


def plot_tng_stellar_mass_distribution(subs, label=None, abundances=(5.01e-3,),
                                       nbins=40, split=True, axes=None, color='C3',
                                       panel_size=(5, 3.6)):
    """Stellar-mass distribution of valid TNG subhalos (``load_tng_subhalo_masses``).

    Same layout as ``plot_map_multiplicity_distribution``; with ``split`` the
    centrals (dashed) and satellites (dash-dot) are drawn beside all subhalos.
    Subhalos with no stars are excluded from the plot (counted in the printout).
    Abundance thresholds are on all subhalos. Pass ``axes`` to overplot another
    TNG run. Returns ``(fig, axes, thresholds)``.
    """
    label = label or subs['label']
    x = subs['mstar']
    first = axes is None
    fig, axes = _new_axes(axes, panel_size)
    thresholds = _plot_number_density(axes, _tng_samples(x, subs, split), subs['BoxSize'],
                                      _log_edges(x, nbins), abundances, color, label)
    if first:
        for ax in axes:
            ax.set_xlabel(r'$M_\star\ [h^{-1}M_\odot]$')
        fig.suptitle(f"TNG subhalo stellar mass (z = {subs['redshift']:.3f})")
    axes[1].legend(fontsize=8, loc='lower left')
    _print_tng_summary(subs, x, 'M*', thresholds)
    return fig, axes, thresholds


def plot_tng_subhalo_mass_distribution(subs, mass_type='total', label=None,
                                       abundances=(5.01e-3,), nbins=40, split=True,
                                       axes=None, color='C3', panel_size=(5, 3.6)):
    """Subhalo mass distribution of valid TNG subhalos (``load_tng_subhalo_masses``).

    ``mass_type`` is ``'total'`` (``SubhaloMass``, all particle types) or
    ``'dm'`` (dark matter only -- the closer analogue of a MAP's multiplicity,
    since the Abacus run is DM-only). Otherwise the same as
    ``plot_tng_stellar_mass_distribution``. Returns ``(fig, axes, thresholds)``.
    """
    if mass_type not in ('total', 'dm'):
        raise ValueError(f"mass_type must be 'total' or 'dm', not {mass_type!r}")
    key = _TNG_MASS_KEYS[mass_type]
    label = label or subs['label']
    x = subs[key]
    first = axes is None
    fig, axes = _new_axes(axes, panel_size)
    thresholds = _plot_number_density(axes, _tng_samples(x, subs, split), subs['BoxSize'],
                                      _log_edges(x, nbins), abundances, color, label)
    if first:
        sym = r'M_{\rm sub}' if mass_type == 'total' else r'M_{\rm sub,DM}'
        for ax in axes:
            ax.set_xlabel(rf'${sym}\ [h^{{-1}}M_\odot]$')
        fig.suptitle(f"TNG subhalo {mass_type} mass (z = {subs['redshift']:.3f})")
    axes[1].legend(fontsize=8, loc='lower left')
    _print_tng_summary(subs, x, f'M_{mass_type}', thresholds)
    return fig, axes, thresholds


# --------------------------------------------------------------------------- #
# TNG hydro run vs its Dark twin: subhalo clustering and subhalo matching
# --------------------------------------------------------------------------- #
def load_subhalo_matching_to_dark(path, snapno, n_subhalos, method='SubLink'):
    """Dark-run subhalo index of every subhalo of a TNG hydro run (``subhalo_matching_to_dark.hdf5``).

    ``method`` is ``'SubLink'`` (best match hydro -> dark by shared DM particles;
    several hydro subhalos can share one dark match) or ``'LHaloTree'`` (kept
    only when the two are each other's best match, so one-to-one). ``-1`` means
    no match. The array is indexed by the hydro run's original subhalo index;
    ``n_subhalos`` (that run's total subhalo count, ``subs['n_all']``) is checked
    against its length so a catalog for another simulation is refused.
    """
    with h5py.File(path, 'r') as f:
        sim = f['Header'].attrs.get('Simulation', '?') if 'Header' in f else '?'
        grp = f'Snapshot_{snapno}'
        if grp not in f:
            raise ValueError(f'{path} (Simulation {sim!r}) has no {grp} group; TNG catalogs '
                             'hold Snapshot_N/SubhaloIndexDark_{LHaloTree,SubLink}')
        idx = f[grp][f'SubhaloIndexDark_{method}'][:]
    if idx.size != n_subhalos:
        raise ValueError(f'{path} (Simulation {sim!r}) has {idx.size} subhalos at snapshot '
                         f'{snapno} but the hydro run has {n_subhalos}: wrong simulation')
    return idx


def _abundance_cuts(subs, abundances, mass_type):
    """Mass thresholds giving each number density, and the boolean selection for each."""
    x = subs[_TNG_MASS_KEYS[mass_type]]
    th = get_threshold(x, subs['BoxSize'] * u.Mpc, guess=0, abundance=abundances)
    sels = [x >= t for t in th]
    for a, sel in zip(np.atleast_1d(abundances), sels):
        # get_threshold falls back to every object when the run has too few
        if sel.sum() < 0.99 * a * subs['BoxSize'] ** 3:
            print(f"WARNING: {subs['label']} has only {sel.sum()} subhalos with "
                  f"M_{mass_type} > 0, short of n = {a:.1e} "
                  f"({a * subs['BoxSize'] ** 3:.0f} objects); using all of them")
    return th, sels


def _xi_column(ax_top, ax_bot, samples, edges, BoxSize, nthreads, abundance):
    """One abundance column: r^2 xi(r) of each sample (top) and xi_0 / xi_1 (bottom).

    ``samples`` is ``[(pos, label, color), ...]``; the ratio panel divides the
    first sample by the second. Bins with no pairs are NaN (xi = -1 there is not
    a measurement). Returns ``[(xi, poisson), ...]`` per sample.
    """
    r = np.sqrt(edges[1:] * edges[:-1])
    out = []
    for pos, label, c in samples:
        twopt = get_xi(np.asarray(pos, dtype=float), edges, BoxSize * u.Mpc,
                       max_p=np.inf, nthreads=nthreads)
        xi = twopt.get_corr(return_sep=False)
        poisson = xi_poisson(twopt, xi)
        empty = twopt.D1D2.wcounts == 0
        xi, poisson = np.where(empty, np.nan, xi), np.where(empty, np.nan, poisson)
        out.append((xi, poisson))
        ax_top.plot(r, r**2 * xi, color=c, label=label)
        ax_top.fill_between(r, r**2 * (xi - poisson), r**2 * (xi + poisson),
                            color=c, alpha=0.3, lw=0)
    (x0, p0), (x1, p1) = out[0], out[1]
    ratio = x0 / x1
    err = np.abs(ratio) * np.hypot(p0 / x0, p1 / x1)
    c0 = samples[0][2]
    ax_bot.plot(r, ratio, color=c0)
    ax_bot.fill_between(r, ratio - err, ratio + err, color=c0, alpha=0.3, lw=0)
    ax_bot.axhline(1, color='k', lw=0.8)
    ax_bot.set_yscale('log')   # ratios can span decades at small r
    ax_top.set_title(rf'$n = {abundance:.1e}\ h^3{{\rm Mpc}}^{{-3}}$', fontsize=10)
    ax_top.legend(fontsize=7, loc='upper left')
    ax_bot.set_xlabel(r'$r\ [h^{-1}{\rm Mpc}]$')
    ax_bot.set_xscale('log')
    return out


def compare_tng_dark_correlation_functions(hydro, dark, abundances=np.logspace(-4, -1, 4),
                                           mass_type='total', rmin=0.1, rmax=30.0, nbins=20,
                                           nthreads=26, panel_size=(4, 3.2)):
    """Subhalo correlation functions of a TNG hydro run and its Dark twin at matched abundances.

    ``hydro`` / ``dark`` are ``load_tng_subhalo_masses`` dicts. For each
    abundance, the hydro sample is the subhalos above the hydro ``mass_type``
    mass (``'total'``, ``'dm'`` or ``'stellar'``) that gives that number
    density; the dark sample is cut on its own ``SubhaloMass`` to the same
    number density. One column per abundance: r^2 xi(r) with Poisson bands (top)
    and xi_hydro / xi_dark (bottom).

    Returns ``(fig, axes, results)``: ``results[abundance][run label]`` holds
    that sample's ``threshold``, ``n``, ``xi`` and ``poisson``; ``results['r']``
    the bin centres [Mpc/h].
    """
    abundances = np.atleast_1d(abundances)
    edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(edges[1:] * edges[:-1])
    runs = [(hydro, mass_type, 'C3'), (dark, 'total', 'k')]
    cuts = [_abundance_cuts(s, abundances, mt) for s, mt, _ in runs]

    fig, axes = plt.subplots(2, len(abundances), sharex=True, squeeze=False,
                             figsize=(panel_size[0] * len(abundances), panel_size[1] * 4 / 3),
                             gridspec_kw=dict(height_ratios=[3, 1]), constrained_layout=True)
    results = {'r': r}
    for j, a in enumerate(abundances):
        samples = [(subs['pos'][sels[j]],
                    f"{subs['label']}: $M_{{\\rm {mt}}}\\geq${th[j]:.2e}, N={sels[j].sum()}", c)
                   for (subs, mt, c), (th, sels) in zip(runs, cuts)]
        xis = _xi_column(axes[0, j], axes[1, j], samples, edges, hydro['BoxSize'], nthreads, a)
        res = {subs['label']: dict(threshold=th[j], n=int(sels[j].sum()), xi=xi, poisson=poisson)
               for (subs, _, _), (th, sels), (xi, poisson) in zip(runs, cuts, xis)}
        results[float(a)] = res
        h, d = res[hydro['label']], res[dark['label']]
        print(f"n = {a:.1e}: {hydro['label']} M_{mass_type} >= {h['threshold']:.3e} "
              f"(N={h['n']}), {dark['label']} M >= {d['threshold']:.3e} (N={d['n']})")
    axes[0, 0].set_ylabel(r'$r^2\xi(r)\ [h^{-2}{\rm Mpc}^2]$')
    axes[1, 0].set_ylabel(r'$\xi_{\rm hydro}/\xi_{\rm dark}$')
    fig.suptitle(f"Subhalo clustering, {hydro['label']} vs {dark['label']} "
                 f"(z = {hydro['redshift']:.3f})")
    return fig, axes, results


def plot_tng_dark_match_rate(hydro, dark, matching_path, snapno,
                             abundances=np.logspace(-4, -1, 4), mass_type='total',
                             methods=('SubLink', 'LHaloTree'), panel_size=(5.5, 3.8)):
    """Fraction of each hydro abundance-cut sample that has a match in the Dark run.

    Samples are cut as in ``compare_tng_dark_correlation_functions``. For each
    matching ``method`` (``load_subhalo_matching_to_dark``) two rates are drawn:
    solid, the fraction of the hydro sample with any dark match; dashed, the
    fraction whose dark match is also in the dark sample cut to the same
    abundance (the match survives the selection). ``matching_path`` must be the
    ``subhalo_matching_to_dark.hdf5`` of the *hydro* run.

    Returns ``(fig, ax, rates)`` with ``rates[method] = {'any': ..., 'in_dark_cut': ...}``
    (arrays over ``abundances``).
    """
    abundances = np.atleast_1d(abundances)
    hth, hsel = _abundance_cuts(hydro, abundances, mass_type)
    _, dsel = _abundance_cuts(dark, abundances, 'total')
    fig, ax = plt.subplots(figsize=panel_size, constrained_layout=True)
    rates = {}
    for m, c in zip(methods, ('C0', 'C1', 'C2')):
        idx = load_subhalo_matching_to_dark(matching_path, snapno, hydro['n_all'], m)
        r_any, r_cut = [], []
        for j in range(abundances.size):
            match = idx[hydro['index'][hsel[j]]]
            in_cut = np.zeros(dark['n_all'], dtype=bool)
            in_cut[dark['index'][dsel[j]]] = True
            ok = match >= 0
            r_any.append(ok.mean())
            r_cut.append((ok & in_cut[np.where(ok, match, 0)]).mean())
        rates[m] = dict(any=np.array(r_any), in_dark_cut=np.array(r_cut))
        ax.plot(abundances, r_any, 'o-', color=c, label=f'{m}: any match')
        ax.plot(abundances, r_cut, 's--', color=c, label=f'{m}: match in Dark cut')
    ax.set_xscale('log')
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r'abundance $n\ [h^3{\rm Mpc}^{-3}]$')
    ax.set_ylabel('match rate')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower left')
    ax.set_title(f"{hydro['label']} -> {dark['label']} subhalo matches, cut on M_{mass_type}",
                 fontsize=10)

    print(f"{'n':>9} {'M_' + mass_type + ' cut':>13} {'N':>8} " +
          ' '.join(f'{m + " any":>14} {m + " in cut":>16}' for m in methods))
    for j, a in enumerate(abundances):
        print(f'{a:9.1e} {hth[j]:13.3e} {hsel[j].sum():8d} ' +
              ' '.join(f"{rates[m]['any'][j]:14.3f} {rates[m]['in_dark_cut'][j]:16.3f}"
                       for m in methods))
    return fig, ax, rates


# --------------------------------------------------------------------------- #
# Hierarchical MAP -> TNG subhalo matching (rounds of increasing abundance)
# --------------------------------------------------------------------------- #
def load_tng_subhalo_radius(subs, field='SubhaloHalfmassRad', ptype=None):
    """Radius [Mpc/h] of each valid subhalo in ``subs`` (aligned with its arrays).

    ``field`` is any radius in the TNG subhalo catalog, e.g. ``SubhaloHalfmassRad``
    (default, R50 of all particles), ``SubhaloHalfmassRadType`` (needs ``ptype``,
    e.g. ``'dm'`` or ``'stars'``), ``SubhaloVmaxRad``, or in hydro runs
    ``SubhaloStellarPhotometricsRad``.
    """
    if 'basePath' not in subs:
        raise KeyError(f"'basePath' missing from the {subs.get('label', 'TNG')} subhalo dict: it "
                       "was loaded by an older load_tng_subhalo_masses; re-run that cell")
    rad = il.groupcat.loadSubhalos(subs['basePath'], subs['snapno'], fields=[field])
    if rad.ndim == 2:
        if ptype is None:
            raise ValueError(f'{field} is per particle type: pass ptype (e.g. "dm", "stars")')
        rad = rad[:, il.snapshot.partTypeNum(ptype)]
    return rad[subs['index']] / 1e3


def _periodic_dist(a, b, BoxSize):
    dx = np.abs(a - b)
    dx = np.minimum(dx, BoxSize - dx)
    return np.sqrt((dx * dx).sum(axis=-1))


def _nearest_scaled(qpos, tpos, tR, BoxSize, m=1, nbuckets=12, k=8, bucket_ratio=None):
    """For each query point, the ``m`` targets with the smallest periodic ``|dx| / R_target`` (exact).

    Targets are split into radius buckets, each with its own periodic KD-tree:
    ``nbuckets`` equal-count buckets, or, if ``bucket_ratio`` is given,
    buckets spanning at most that factor in radius (log-spaced; better when
    radii cover decades). In a bucket, the ``kk`` nearest targets give
    candidates; any target further than the last of them has
    ``|dx| / R >= d_last / R_max(bucket)``, so queries for which that bound is
    below the m-th best ratio found so far are re-queried with ``kk`` doubled
    until it isn't (or the bucket is exhausted). Returns ``(index into
    targets, ratio)``, each ``(nq, m)`` and sorted by ratio; missing entries
    (fewer than ``m`` targets) are ``-1`` / ``inf``.
    """
    nq = len(qpos)
    best = np.full((nq, m), np.inf)
    best_j = np.full((nq, m), -1, dtype=np.int64)
    if nq == 0 or len(tpos) == 0:
        return best_j, best
    order = np.argsort(tR)[::-1]           # largest radii first: small ratios found early
    if bucket_ratio is None:
        buckets = np.array_split(order, min(nbuckets, len(order)))
    else:
        lr = np.log(tR[order])
        b = np.floor((lr[0] - lr) / np.log(bucket_ratio)).astype(np.int64)
        buckets = np.split(order, np.nonzero(np.diff(b))[0] + 1)

    def merge(q, d, J):
        allr = np.hstack([best[q], d])
        allj = np.hstack([best_j[q], J])
        o = np.argsort(allr, axis=1, kind='stable')
        allr, allj = np.take_along_axis(allr, o, 1), np.take_along_axis(allj, o, 1)
        # drop repeats of a target already in the list (re-queries return the nearer ones again)
        dup = np.zeros(allj.shape, dtype=bool)
        dup[:, 1:] = (allj[:, 1:] == allj[:, :-1]) & (allj[:, 1:] >= 0)
        allr[dup], allj[dup] = np.inf, -1
        o = np.argsort(allr, axis=1, kind='stable')[:, :m]
        best[q], best_j[q] = np.take_along_axis(allr, o, 1), np.take_along_axis(allj, o, 1)

    for I in buckets:
        if I.size == 0:
            continue
        Rb, Rhi = tR[I], tR[I].max()
        tree = cKDTree(tpos[I], boxsize=BoxSize)
        q = np.arange(nq)
        kk = min(max(k, m), I.size)
        while q.size:
            d, j = tree.query(qpos[q], k=kk)
            if kk == 1:
                d, j = d[:, None], j[:, None]
            merge(q, d / Rb[j], I[j])
            if kk == I.size:
                break
            q = q[d[:, -1] / Rhi < best[q, -1]]
            kk = min(2 * kk, I.size)
    return best_j, best
    order = np.argsort(tR)[::-1]           # largest radii first: small ratios found early
    for I in np.array_split(order, min(nbuckets, len(order))):
        if I.size == 0:
            continue
        Rb, Rhi = tR[I], tR[I].max()
        tree = cKDTree(tpos[I], boxsize=BoxSize)
        kk = min(max(k, m), I.size)
        d, j = tree.query(qpos, k=kk)
        if kk == 1:
            d, j = d[:, None], j[:, None]
        allr = np.hstack([best, d / Rb[j]])
        allj = np.hstack([best_j, I[j]])
        o = np.argsort(allr, axis=1, kind='stable')[:, :m]
        best, best_j = np.take_along_axis(allr, o, 1), np.take_along_axis(allj, o, 1)
        if kk == I.size:
            continue
        unsure = np.nonzero(d[:, -1] / Rhi < best[:, -1])[0]
        if unsure.size == 0:
            continue
        lists = tree.query_ball_point(qpos[unsure], r=np.minimum(best[unsure, -1] * Rhi, BoxSize))
        lens = np.fromiter((len(l) for l in lists), dtype=np.int64, count=len(lists))
        if lens.sum() == 0:
            continue
        cc = np.concatenate([np.asarray(l, dtype=np.int64) for l in lists if l])
        qq = np.repeat(unsure, lens)
        rr = _periodic_dist(qpos[qq], tpos[I[cc]], BoxSize) / Rb[cc]
        # merge with the current best lists of these queries, drop duplicates, keep m smallest
        Q = np.concatenate([np.repeat(unsure, m), qq])
        J = np.concatenate([best_j[unsure].ravel(), I[cc]])
        Rr = np.concatenate([best[unsure].ravel(), rr])
        keep = J >= 0
        Q, J, Rr = Q[keep], J[keep], Rr[keep]
        _, u = np.unique(Q * np.int64(len(tpos) + 1) + J, return_index=True)
        Q, J, Rr = Q[u], J[u], Rr[u]
        o = np.lexsort((Rr, Q))
        Q, J, Rr = Q[o], J[o], Rr[o]
        start = np.searchsorted(Q, Q, side='left')
        rank = np.arange(Q.size) - start
        s = rank < m
        best[unsure], best_j[unsure] = np.inf, -1
        best[Q[s], rank[s]], best_j[Q[s], rank[s]] = Rr[s], J[s]
    return best_j, best


def match_maps_to_tng_subhalos(maplog, subs, redshift=None, abundances=None, n_rounds=20,
                               n_min=1e-4, radius_field='SubhaloHalfmassRad', radius_ptype=None,
                               n_choices=2, max_ratio=np.inf, nbuckets=12, k=8, verbose=True):
    """Hierarchical MAP -> TNG subhalo matching by ``|dx| / R_subhalo``, in rounds of increasing abundance.

    Round ``i`` has a number density ``n_i`` [h^3 Mpc^-3]: it takes the MAPs
    with multiplicity >= the cut that ``n_i * BoxSize^3`` MAPs pass and the
    subhalos with DM mass >= the cut that as many subhalos pass (ties at a cut
    are all included), minus everything already matched, so unmatched objects
    carry over to later rounds. ``abundances`` gives the ``n_i`` explicitly;
    by default they are ``n_rounds`` values log-spaced from ``n_min`` up to
    ``n_max``, the abundance of the smaller population (all MAPs or all
    eligible subhalos). Values above ``n_max`` are capped at it, so objects of
    the larger population beyond ``n_max`` are never in a pool. Within a round, each MAP's ``n_choices``
    closest subhalos are ranked once, against the round's starting pool, by the
    periodic distance over the *subhalo's* radius (``radius_field`` /
    ``radius_ptype``, see ``load_tng_subhalo_radius``). Then pass ``c = 1 ..
    n_choices``:

    1. every still-unmatched MAP whose c-th choice is still free claims it;
    2. a subhalo claimed by several MAPs takes the one whose mass
       ``mult * ParticleMassHMsun`` is closest to its DM mass (in log).

    A MAP never goes past its ``n_choices``-th choice (and skips a pass whose
    choice was taken meanwhile); still unmatched, it waits for the next round,
    where the subhalos matched so far are gone. ``n_choices=1``: losers of
    their first choice always wait. Each subhalo is matched to at most one
    MAP. ``max_ratio`` optionally refuses matches with ``|dx| / R`` above it
    (default: no limit). Subhalos with zero radius or zero DM mass are never
    matched. MAP positions (box centred on 0) are shifted by ``BoxSize / 2``
    into TNG's ``[0, BoxSize)`` frame.

    ``maplog`` is a ``read_maplog_dir`` dict, taken at the timeslice nearest
    ``redshift`` (default: the TNG snapshot's); ``subs`` is a
    ``load_tng_subhalo_masses`` dict. Returns a dict with, per MAP of that
    timeslice, ``map_mult``, ``map_mass``, ``map_pos`` (TNG frame),
    ``map_match`` (index into the ``subs`` arrays, -1 if unmatched),
    ``map_ratio``, ``map_round`` and ``map_choice`` (0 = closest subhalo,
    1 = second closest, ...); per subhalo ``sub_match`` (MAP index, -1)
    and ``sub_round``; ``rounds`` (per-round summary rows); and ``subs``,
    ``step``, ``redshift``, ``Mp``, ``BoxSize``, ``label``.
    """
    BoxSize = float(maplog['header']['BoxSize'])
    if not np.isclose(BoxSize, subs['BoxSize']):
        raise ValueError(f"MAP box {BoxSize} != {subs['label']} box {subs['BoxSize']} Mpc/h")
    Mp = float(maplog['header']['ParticleMassHMsun'])
    step, z = map_step_for_redshift(maplog, subs['redshift'] if redshift is None else redshift)
    sel = maplog['control'] == 4 * step + 3
    mult = np.asarray(maplog['mult'][sel])
    mmap = mult * Mp
    mpos = (np.asarray(maplog['pos'][sel], dtype=float) + 0.5 * BoxSize) % BoxSize

    msub = subs['mdm']
    spos = subs['pos'] % BoxSize
    R = load_tng_subhalo_radius(subs, radius_field, radius_ptype)
    eligible = (R > 0) & (msub > 0)
    rname = radius_field + (f'[{radius_ptype}]' if radius_ptype else '')

    map_match = np.full(mult.size, -1, dtype=np.int64)
    map_ratio = np.full(mult.size, np.nan)
    map_round = np.full(mult.size, -1, dtype=np.int64)
    map_choice = np.full(mult.size, -1, dtype=np.int64)
    sub_match = np.full(msub.size, -1, dtype=np.int64)
    sub_round = np.full(msub.size, -1, dtype=np.int64)
    rounds = []
    if verbose:
        print(f"{subs['label']}: {mult.size} MAPs (step {step}, z={z:.3f}) vs "
              f"{eligible.sum()} subhalos ({(~eligible).sum()} with zero {rname} or M_dm "
              f"excluded), radius {rname}")
        print(f"{'n':>8} {'mult >=':>8} {'M_dm >=':>10} {'MAP pool':>9} {'sub pool':>9} "
              f"{'matched':>8} {'MAPs left':>9}")
    V = BoxSize ** 3
    mult_desc = np.sort(mult)[::-1]
    msub_desc = np.sort(msub[eligible])[::-1]
    n_max = min(mult_desc.size, msub_desc.size) / V
    if abundances is None:
        abundances = np.logspace(np.log10(n_min), np.log10(n_max), n_rounds)
    abundances = np.minimum(np.sort(np.atleast_1d(abundances).astype(float)), n_max)
    if verbose and np.any(abundances >= n_max):
        print(f'  last round(s) capped at n_max = {n_max:.3e} h^3 Mpc^-3 '
              f'({min(mult_desc.size, msub_desc.size)} objects)')
    for i, n_i in enumerate(abundances):
        N = max(int(round(n_i * V)), 1)
        mcut, scut = mult_desc[N - 1], msub_desc[N - 1]
        mi = np.nonzero((mult >= mcut) & (map_match < 0))[0]
        si = np.nonzero((msub >= scut) & (sub_match < 0) & eligible)[0]
        nmatch = 0
        if mi.size and si.size:
            # each MAP's n_choices best subhalos, ranked once against the round's pool
            jc, rc = _nearest_scaled(mpos[mi], spos[si], R[si], BoxSize, n_choices, nbuckets, k)
            for c in range(n_choices):
                # pass c: unmatched MAPs try their c-th choice if it is still free
                cand = (map_match[mi] < 0) & (jc[:, c] >= 0) & (rc[:, c] <= max_ratio)
                cand[cand] = sub_match[si[jc[cand, c]]] < 0
                a = np.nonzero(cand)[0]
                if a.size == 0:
                    continue
                qi, sj, ratio = mi[a], si[jc[a, c]], rc[a, c]
                cost = np.abs(np.log(mmap[qi] / msub[sj]))
                o = np.lexsort((cost, sj))                    # per subhalo, best mass first
                _, first = np.unique(sj[o], return_index=True)
                win = o[first]
                map_match[qi[win]] = sj[win]
                map_ratio[qi[win]] = ratio[win]
                map_round[qi[win]] = i
                map_choice[qi[win]] = c
                sub_match[sj[win]] = qi[win]
                sub_round[sj[win]] = i
                nmatch += win.size
        left = int(np.count_nonzero((mult >= mcut) & (map_match < 0)))
        rounds.append(dict(abundance=float(n_i), mult_cut=float(mcut), mdm_cut=float(scut),
                           map_pool=int(mi.size), sub_pool=int(si.size), matched=nmatch,
                           maps_left=left))
        if verbose:
            print(f'{n_i:8.2e} {mcut:8.0f} {scut:10.3e} {mi.size:9d} {si.size:9d} '
                  f'{nmatch:8d} {left:9d}')
    if verbose:
        print(f'  matched {np.count_nonzero(map_match >= 0)}/{mult.size} MAPs, '
              f'{np.count_nonzero(sub_match >= 0)}/{eligible.sum()} subhalos; by choice: ' +
              ', '.join(f'#{c + 1}: {np.count_nonzero(map_choice == c)}' for c in range(n_choices)))
    return dict(map_mult=mult, map_mass=mmap, map_pos=mpos, map_match=map_match,
                map_ratio=map_ratio, map_round=map_round, map_choice=map_choice,
                sub_match=sub_match,
                sub_round=sub_round, rounds=rounds, subs=subs, step=step, redshift=z,
                Mp=Mp, BoxSize=BoxSize, label=subs['label'], radius=rname)


def plot_map_tng_match_rate(matches, nbins=30, colors=('C3', 'C2', 'C1', 'C4'),
                            panel_size=(5.5, 3.8)):
    """Match rates from ``match_maps_to_tng_subhalos``, one curve per result.

    ``matches`` is one result or a list of them (e.g. TNG300-3 and TNG300-2).
    Left: fraction of MAPs matched vs multiplicity (top axis: mass
    ``mult * m_p``); right: fraction of valid TNG subhalos matched vs DM mass.
    Returns ``(fig, axes)``.
    """
    matches = [matches] if isinstance(matches, dict) else list(matches)
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_size[0], panel_size[1]),
                             constrained_layout=True)
    for m, c in zip(matches, colors):
        mult, msub = m['map_mult'], m['subs']['mdm']
        for ax, x, matched, edges in (
                (axes[0], mult, m['map_match'] >= 0, _log_edges(mult, nbins, integer=True)),
                (axes[1], msub, m['sub_match'] >= 0, _log_edges(msub, nbins))):
            n, _ = np.histogram(x, bins=edges)
            nm, _ = np.histogram(x[matched], bins=edges)
            ok = n > 0
            centers = np.sqrt(edges[1:] * edges[:-1])
            ax.plot(centers[ok], nm[ok] / n[ok], 'o-', ms=3, color=c,
                    label=f"{m['label']} ({m['radius']})")
    Mp = matches[0]['Mp']
    top = axes[0].secondary_xaxis('top', functions=(lambda x: x * Mp, lambda M: M / Mp))
    top.set_xlabel(r'MAP mass $[h^{-1}M_\odot]$')
    axes[0].set_xlabel('MAP multiplicity')
    axes[0].set_ylabel('fraction of MAPs matched')
    axes[1].set_xlabel(r'TNG subhalo $M_{\rm DM}\ [h^{-1}M_\odot]$')
    axes[1].set_ylabel('fraction of subhalos matched')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='lower right')
    fig.suptitle(f"Hierarchical MAP -> TNG subhalo matching (z = {matches[0]['redshift']:.3f})")
    return fig, axes


def plot_matched_mass_ratio(matches, nbins=25, colors=('C3', 'C2', 'C1', 'C4'),
                            panel_size=(5.5, 3.8)):
    """Mass ratio of matched pairs, ``mult * m_p / M_DM(subhalo)``.

    ``matches`` is one ``match_maps_to_tng_subhalos`` result or a list of them.
    Left: median ratio (line) and 16-84th percentile band in bins of MAP
    multiplicity (top axis: MAP mass); right: distribution of log10 of the
    ratio over all matched pairs. Returns ``(fig, axes, stats)`` with
    ``stats[label]`` = ``(median, 16th, 84th percentile)`` of the ratio.
    """
    matches = [matches] if isinstance(matches, dict) else list(matches)
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_size[0], panel_size[1]),
                             constrained_layout=True)
    stats = {}
    for m, c in zip(matches, colors):
        mi = np.nonzero(m['map_match'] >= 0)[0]
        mult = m['map_mult'][mi]
        ratio = m['map_mass'][mi] / m['subs']['mdm'][m['map_match'][mi]]
        edges = _log_edges(mult, nbins, integer=True)
        b = np.digitize(mult, edges) - 1
        centers, med, lo, hi = [], [], [], []
        for k in range(edges.size - 1):
            rk = ratio[b == k]
            if rk.size >= 5:
                centers.append(np.sqrt(edges[k] * edges[k + 1]))
                p16, p50, p84 = np.percentile(rk, [16, 50, 84])
                lo.append(p16); med.append(p50); hi.append(p84)
        label = f"{m['label']} ({m['radius']})"
        axes[0].plot(centers, med, 'o-', ms=3, color=c, label=label)
        axes[0].fill_between(centers, lo, hi, color=c, alpha=0.25, lw=0)
        lr = np.log10(ratio)
        axes[1].hist(lr, bins=np.linspace(np.percentile(lr, 0.5), np.percentile(lr, 99.5), 60),
                     density=True, histtype='step', color=c, lw=1.5, label=label)
        stats[m['label']] = tuple(np.percentile(ratio, [50, 16, 84]))
        print(f"{m['label']}: {mi.size} matched pairs, mult*m_p / M_DM median "
              f"{stats[m['label']][0]:.3f} (16-84%: {stats[m['label']][1]:.3f}-"
              f"{stats[m['label']][2]:.3f})")
    Mp = matches[0]['Mp']
    top = axes[0].secondary_xaxis('top', functions=(lambda x: x * Mp, lambda M: M / Mp))
    top.set_xlabel(r'MAP mass $[h^{-1}M_\odot]$')
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].axhline(1, color='k', lw=0.8)
    axes[0].set_xlabel('MAP multiplicity')
    axes[0].set_ylabel(r'${\rm mult}\times m_p\,/\,M_{\rm DM,sub}$')
    axes[1].axvline(0, color='k', lw=0.8)
    axes[1].set_xlabel(r'$\log_{10}({\rm mult}\times m_p\,/\,M_{\rm DM,sub})$')
    axes[1].set_ylabel('PDF')
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Mass ratio of matched MAP / TNG subhalo pairs (z = {matches[0]['redshift']:.3f})")
    return fig, axes, stats


def _top_n(values, n, what):
    """Indices of the ``round(n)`` largest ``values`` (all of them, with a warning, if too few)."""
    N = int(round(n))
    if values.size < N:
        print(f'WARNING: only {values.size} {what}, short of {N}; using all of them')
        return np.arange(values.size)
    return np.argpartition(-values, N - 1)[:N]


def compare_matched_map_tng_correlation_functions(match, abundances=np.logspace(-4, -1.5, 4),
                                                  map_label='MAP', rmin=0.1, rmax=30.0,
                                                  nbins=20, nthreads=26, panel_size=(4, 3.2)):
    """Correlation functions of matched MAPs and matched TNG subhalos at matched abundances.

    ``match`` is a ``match_maps_to_tng_subhalos`` result. For each abundance
    ``n``, the MAP sample is the ``n * BoxSize^3`` matched MAPs with the highest
    multiplicity and the TNG sample the same number of matched subhalos with the
    highest DM mass (each cut on its own quantity, so a MAP and its matched
    subhalo need not both pass). Layout as in
    ``compare_tng_dark_correlation_functions``; the ratio is xi_MAP / xi_TNG.
    Returns ``(fig, axes, results)`` with ``results[n]`` holding each sample's
    cut value, size, ``xi`` and ``poisson``, and ``results['r']``.
    """
    abundances = np.atleast_1d(abundances)
    BoxSize, V = match['BoxSize'], match['BoxSize'] ** 3
    edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    mi = np.nonzero(match['map_match'] >= 0)[0]
    si = np.nonzero(match['sub_match'] >= 0)[0]
    msub, spos = match['subs']['mdm'], match['subs']['pos'] % BoxSize
    tng = match['label']

    fig, axes = plt.subplots(2, abundances.size, sharex=True, squeeze=False,
                             figsize=(panel_size[0] * abundances.size, panel_size[1] * 4 / 3),
                             gridspec_kw=dict(height_ratios=[3, 1]), constrained_layout=True)
    results = {'r': np.sqrt(edges[1:] * edges[:-1])}
    for j, a in enumerate(abundances):
        im = mi[_top_n(match['map_mult'][mi], a * V, 'matched MAPs')]
        it = si[_top_n(msub[si], a * V, f'matched {tng} subhalos')]
        mcut, scut = match['map_mult'][im].min(), msub[it].min()
        samples = [(match['map_pos'][im], f'{map_label}: mult$\\geq${mcut:.0f}, N={im.size}', 'C0'),
                   (spos[it], f'{tng}: $M_{{\\rm DM}}\\geq${scut:.2e}, N={it.size}', 'C3')]
        (xm, pm), (xt, pt) = _xi_column(axes[0, j], axes[1, j], samples, edges, BoxSize,
                                        nthreads, a)
        results[float(a)] = {map_label: dict(mult_cut=mcut, n=im.size, xi=xm, poisson=pm),
                             tng: dict(mdm_cut=scut, n=it.size, xi=xt, poisson=pt)}
        print(f'n = {a:.1e}: {map_label} mult >= {mcut:.0f} (M >= {mcut * match["Mp"]:.3e}, '
              f'N={im.size}); {tng} M_DM >= {scut:.3e} (N={it.size})')
    axes[0, 0].set_ylabel(r'$r^2\xi(r)\ [h^{-2}{\rm Mpc}^2]$')
    axes[1, 0].set_ylabel(r'$\xi_{\rm MAP}/\xi_{\rm TNG}$')
    fig.suptitle(f'Matched MAPs vs matched {tng} subhalos (z = {match["redshift"]:.3f}, '
                 f'radius {match["radius"]})')
    return fig, axes, results


def make_HOD_plot(gm_dict_dir, maplog, basePath, redshifts, str_identifier="",
                  abundances=(5.01e-3,), figsize=(12, 9), save=False, ztol=5e-3,
                  plot_ratios=False, save_columns=False):
    """Plot the HOD (``<N>(M_h)``) of MAPs vs TNG galaxies, one figure set per redshift.

    This is the new-data-model replacement for the old ``hm_dict``/``maps_tup``/
    ``map_dict`` interface, made redshift-aware to match ``match_maps_to_tng``:
    a single ``maplog`` (``read_maplog_dir(..., compute_pids=True)``, whose Log tree spans every
    requested redshift) and a single TNG ``basePath`` are reused for every
    redshift, and each entry in ``redshifts`` is independently resolved to its
    MAP timeslice step (``map_step_for_redshift``) and nearest TNG snapshot
    (``get_available_tng_snapshots``, within ``ztol``) -- exactly as
    ``match_maps_to_tng`` resolves them when producing the per-redshift
    ``gm_dict`` pickles this function reads back in.

    ``gm_dict_dir`` : str
        Directory of ``gm_dict_z<redshift:.3f>.pkl`` pickles as written by
        ``match_maps_to_tng`` (each a ``{group_id: MapGalaxyRec}`` dict, keyed
        by the *true* TNG group/FoF-halo id; ``rec.map_pids`` gives the MAPs
        matched to that halo).
    ``maplog`` : dict
        The dict returned by ``utilities.read_maplog_dir`` -- provides
        ``header['BoxSize']`` plus the per-MAP multiplicity (``mult``) of whichever
        timeslice each requested redshift resolves to, used to impose the
        abundance cut. (``hm_dict`` no longer exists; the per-MAP masses that
        used to live in ``maps_tup``/``map_dict`` are now just the maplog
        ``mult`` column.)
    ``redshifts`` : float or sequence of float
        Target redshift(s); each gets its own pair of figures.

    Galaxy selection is done by *abundance matching* rather than fixed mass cuts:
    for each entry in ``abundances`` (one panel-column each) the MAP multiplicity
    threshold and the TNG stellar-mass threshold are derived with
    ``get_threshold`` so both samples share the same number density -- the same
    convention used in ``plot_window`` and ``analysis.ipynb``.

    For each redshift, two figures are produced: one for the means (``<N_cen>``,
    ``<N_sat>``, ``<N_cen>+<N_sat>``) and one for the satellite second moment
    (``sat_sig``). If ``plot_ratios`` is True, each figure also gets a narrow
    ratio subplot (1/4 the height of the main panel) directly underneath
    showing MAP / TNG for every curve in the panel above it; otherwise each
    figure is just the single top panel.

    ``plot_ratios`` : bool
        If True, add the MAP/TNG ratio subplot described above beneath each
        panel. If False (default), only the main panel is drawn.

    ``save_columns`` : bool
        If True, also make a separate, standalone figure for every abundance
        (its main panel plus the ratio subplot, if any) and save it to
        ``../Images/HOD_{mean,sig}_z<z>_n<abundance>[<str_identifier>].png``.
        Independent of ``save``.

    Returns
    -------
    dict mapping each requested redshift (float) to its
    ``(centrals, satellites, centrals_tng, satellites_tng)`` for the last
    entry in ``abundances``.
    """
    redshifts = np.atleast_1d(redshifts).astype(float)

    if 'pid' not in maplog:
        raise KeyError("maplog has no 'pid'; read it with read_maplog_dir(..., compute_pids=True)")
    BoxSize   = maplog['header']['BoxSize'] * u.Mpc
    dm_type  = il.snapshot.partTypeNum('dm')
    star_type = il.snapshot.partTypeNum('star')

    tng_snapnos, tng_zs = get_available_tng_snapshots(basePath)

    def binned(centrals, satellites, bn, idcs):
        """Mean centrals/satellites and satellite second moment per mass bin."""
        cen_n   = np.zeros_like(bn)
        sat_n   = np.zeros_like(bn)
        sat_sig = np.zeros_like(bn)
        for i in range(len(bn)):
            msk = idcs == i
            if np.count_nonzero(msk) > 0:
                cen_n[i]   = np.mean(centrals[msk])
                sat_n[i]   = np.mean(satellites[msk])
                sat_sig[i] = np.mean(satellites[msk] * (satellites[msk] - 1)) ** 0.5
        sat_sig[sat_n != 0] /= sat_n[sat_n != 0]
        return cen_n, sat_n, sat_sig

    lw, ms = 2.5, 11.2
    Nplt = len(abundances)
    results = {}
    for z_req in redshifts:
        step, map_z = map_step_for_redshift(maplog, z_req)
        k = int(np.argmin(np.abs(tng_zs - z_req)))
        if abs(tng_zs[k] - z_req) > ztol:
            raise ValueError(
                "requested redshift {:.3f} has no TNG snapshot within {:g} "
                "(2 decimal places); available TNG redshifts are {}".format(
                    z_req, ztol, ', '.join('{:.2f}'.format(z) for z in tng_zs)))
        snapno = int(tng_snapnos[k])

        gm_dict_path = os.path.join(gm_dict_dir, 'gm_dict_z{:.3f}.pkl'.format(z_req))
        with open(gm_dict_path, "rb") as f:
            gm_dict = pickle.load(f)

        # ---- MAPs: build pid -> multiplicity for this redshift's timeslice ----
        # control = 4*step + node_type; node_type 3 -> timeslice nodes.
        timeslice = maplog['control'] == step * 4 + 3
        map_mult  = maplog['mult'][timeslice]
        pid2mult  = dict(zip(maplog['pid'][timeslice], map_mult))

        # ---- TNG halos (FoF groups): dm masses + subhalo bookkeeping ----
        # gm_dict is keyed by the true group id, so we load the *full* catalog and
        # leave unmatched halos at zero galaxies (they still anchor the <N> average).
        halo_masses = il.groupcat.loadHalos(basePath, snapno,
                                            fields=['GroupMassType'])[:, dm_type] * 1e10
        gfs = il.groupcat.loadHalos(basePath, snapno, fields=['GroupFirstSub'])
        gns = il.groupcat.loadHalos(basePath, snapno, fields=['GroupNsubs'])
        Nhalo = len(halo_masses)

        # full subhalo list (GroupFirstSub/GroupNsubs index into it, flagged ones included)
        sub_flag = il.groupcat.loadSubhalos(basePath, snapno, fields=['SubhaloFlag'])
        sub_mass = il.groupcat.loadSubhalos(basePath, snapno,
                                            fields=['SubhaloMassType'])[:, star_type]

        nrows_fig = 2 if plot_ratios else 1
        gridspec_kw = {'wspace': 0.05, 'hspace': 0.}
        if plot_ratios:
            gridspec_kw['height_ratios'] = [3, 1]
        fig_mean, ax_mean = plt.subplots(nrows_fig, Nplt, figsize=figsize, sharex=True, squeeze=False,
                                         gridspec_kw=gridspec_kw)#, layout='constrained)
        fig_sig, ax_sig = plt.subplots(nrows_fig, Nplt, figsize=figsize, sharex=True, squeeze=False,
                                       gridspec_kw=gridspec_kw)#, layout='constrained')
        fig_mean.suptitle('z={:.2f}'.format(map_z), y=1.0, va='bottom')   # above the subplot titles
        fig_sig.suptitle('z={:.2f}'.format(map_z), y=1.0, va='bottom')   # above the subplot titles

        # mass binning over all (positive-mass) halos in this redshift's catalog
        bins = np.logspace(np.log10(halo_masses[halo_masses > 0].min()),
                           np.log10(halo_masses.max()), 25)
        bn   = bins[:-1] + np.diff(bins) / 2.
        idcs = np.digitize(halo_masses, bins) - 1

        for nplt, abundance in enumerate(abundances):
            # abundance-matched thresholds (same guesses as plot_window)
            map_thresh = get_threshold(map_mult, BoxSize, guess=1e1, abundance=abundance)
            tng_thresh = get_threshold(sub_mass, BoxSize, guess=1e-3, abundance=abundance)
            tng_valid  = (sub_flag == 1) & (sub_mass >= tng_thresh)

            # ---- MAP centrals/satellites per halo (keyed by true group id) ----
            centrals   = np.zeros(Nhalo)
            satellites = np.zeros(Nhalo)
            for gid, rec in gm_dict.items():
                mult = np.array([pid2mult[mp] for mp in rec.map_pids])
                nmap = np.count_nonzero(mult >= map_thresh)
                if nmap >= 1:
                    centrals[gid]   = 1
                    satellites[gid] = nmap - 1

            # ---- TNG centrals/satellites per halo ----
            centrals_tng   = np.zeros(Nhalo)
            satellites_tng = np.zeros(Nhalo)
            for i in range(Nhalo):
                if gfs[i] > -1:
                    msk = tng_valid[gfs[i]:gfs[i] + gns[i]]
                    if len(msk) > 0:
                        centrals_tng[i]   = msk[0]
                        satellites_tng[i] = np.count_nonzero(msk[1:])

            cen_n,   sat_n,   sat_sig     = binned(centrals, satellites, bn, idcs)
            cen_tng, sat_tng, sat_tng_sig = binned(centrals_tng, satellites_tng, bn, idcs)
            tot_n, tot_tng = cen_n + sat_n, cen_tng + sat_tng

            man, exp = get_sci_not(abundance)
            n_title = r'$n={:.2f}\times 10^{{{:d}}}\;[h/\mathrm{{Mpc}}]^3$'.format(man, exp)

            def draw(am, asg, first, title):
                """Plot this abundance onto a means column ``am`` and a sigma column ``asg``
                (each a [main, ratio] axes list); ``first`` puts the y labels on."""
                # ==== means figure ====
                # ---- top panel: <N_cen>, <N_sat> and their sum ----
                am[0].plot(bn, cen_tng, '.-', lw=lw, ms=ms, c='indianred')
                am[0].plot(bn, sat_tng, '*-', lw=lw, ms=ms, c='indianred')
                am[0].plot(bn, tot_tng, 'r-', lw=lw, ms=ms, label='TNG')
                am[0].plot(bn, cen_n, '.-', lw=lw, ms=ms, c='tab:blue')
                am[0].plot(bn, sat_n, '*-', lw=lw, ms=ms, c='tab:blue')
                am[0].plot(bn, tot_n, 'b-', lw=lw, ms=ms, label='MAP')

                # ==== sigma figure ====
                # ---- top panel: satellite second moment ----
                asg[0].plot(bn, sat_tng_sig, '*-', lw=lw, ms=ms, c='indianred', label='TNG')
                asg[0].plot(bn, sat_sig, '.-', lw=lw, ms=ms, c='tab:blue', label='MAP')

                if plot_ratios:
                    # MAP / TNG ratios for every curve, used in the ratio subplots below
                    with np.errstate(divide='ignore', invalid='ignore'):
                        cen_ratio = cen_n / cen_tng
                        sat_ratio = sat_n / sat_tng
                        tot_ratio = tot_n / tot_tng
                        sig_ratio = sat_sig / sat_tng_sig

                    # ---- ratio subplot: MAP / TNG for cen, sat, and their sum ----
                    am[1].axhline(1.0, color='gray', ls=':', lw=1)
                    am[1].plot(bn, cen_ratio, '.--', ms=ms, lw=lw * 0.8, c='gray', label='cen')
                    am[1].plot(bn, sat_ratio, '*--', ms=ms, lw=lw * 0.8, c='gray', label='sat')
                    am[1].plot(bn, tot_ratio, '--', ms=ms, lw=lw * 0.8, c='gray', label='total')

                    # ---- ratio subplot: MAP / TNG for the satellite second moment ----
                    asg[1].axhline(1.0, color='gray', ls=':', lw=1)
                    asg[1].plot(bn, sig_ratio, '--', ms=ms, lw=lw * 0.8, c='k')

                # ---- format: means figure ----
                am[0].grid()
                am[0].set(xscale='log', yscale='log', ylim=[1e-2, 1e2], xlim=[1e11, 1e15],
                                    xticks=[1e12, 1e14])
                am[0].set_title(title, fontsize=14)
                am[0].legend(loc='upper left')
                if plot_ratios:
                    am[0].tick_params(labelbottom=False)
                    am[1].set(xlabel=r'$M_h \;\; [h^{-1}M_{\odot}]$', xscale='log')
                    am[1].grid()
                    am[1].set_ylim([0.85, 1.15])
                else:
                    am[0].set(xlabel=r'$M_h \;\; [h^{-1}M_{\odot}]$')
                if first:
                    am[0].set_ylabel(r'$\langle N\rangle$')
                    #am[1].set_ylabel('MAP / TNG')
                    #am[1].legend(loc='upper left', fontsize='small')
                else:
                    am[0].tick_params(labelleft=False)
                    if plot_ratios:
                        am[1].tick_params(labelleft=False)

                # ---- format: sigma figure ----
                asg[0].grid()
                asg[0].set(xscale='log', ylim=[-0.15, 3.75], xlim=[1e11, 1e15],
                                   xticks=[1e12, 1e14])
                asg[0].legend(loc='upper left')
                if plot_ratios:
                    asg[0].tick_params(labelbottom=False)
                    asg[1].set(xlabel=r'$M_h \;\; [h^{-1}M_{\odot}]$', xscale='log')
                    asg[1].grid()
                    asg[1].set_ylim([0.85, 1.15])
                else:
                    asg[0].set(xlabel=r'$M_h \;\; [h^{-1}M_{\odot}]$')
                if first:
                    asg[0].set_ylabel(r'$\langle N^2-N \rangle/\langle N\rangle$')
                    #asg[1].set_ylabel('MAP / TNG')
                else:
                    asg[0].tick_params(labelleft=False)
                    if plot_ratios:
                        asg[1].tick_params(labelleft=False)

            draw(ax_mean[:, nplt], ax_sig[:, nplt], nplt == 0, n_title)
            if save_columns:
                # standalone figures: one abundance each, same panels as its grid column
                col_kw = {k: v for k, v in gridspec_kw.items() if k != 'wspace'}
                col_size = (figsize[0] / Nplt + 1, figsize[1])
                fig_cm, ax_cm = plt.subplots(nrows_fig, 1, figsize=col_size, sharex=True, squeeze=False,
                                             gridspec_kw=col_kw)
                fig_cs, ax_cs = plt.subplots(nrows_fig, 1, figsize=col_size, sharex=True, squeeze=False,
                                             gridspec_kw=col_kw)
                draw(ax_cm[:, 0], ax_cs[:, 0], True, f'z={map_z:.2f}, ' + n_title)
                for kind, fig_c in (('mean', fig_cm), ('sig', fig_cs)):
                    fig_c.savefig(f"../Images/HOD_{kind}_z{map_z:.2f}_n{abundance:.2e}" + str_identifier + '.png',
                                  bbox_inches='tight', transparent=True)

        if save:
            fig_mean.savefig(f"../Images/HOD_mean_z{map_z:.2f}" + str_identifier + '.png',
                             bbox_inches='tight', transparent=True)
            fig_sig.savefig(f"../Images/HOD_sig_z{map_z:.2f}" + str_identifier + '.png',
                            bbox_inches='tight', transparent=True)

        results[float(z_req)] = (centrals, satellites, centrals_tng, satellites_tng)

    plt.show()

    return results


def halowise_map_galaxies(maplog, gm_dict, halo_masses, bin_edges, abundance=5.01e-3,
                          redshift=0.2):
    """Central / satellite MAP positions per parent-halo mass bin, for one maplog.

    New-data-model replacement for the ``gal_map_dict``/``map_dict``/``maps_tup``
    bookkeeping of the old ``halo_wise_corr``: the MAP <-> halo association comes
    from ``gm_dict`` (``{group_id: MapGalaxyRec}`` produced by
    ``make_map_tng_galaxy_dict_pos``) and the per-MAP multiplicity / position
    come from the timeslice nodes of ``maplog`` (``read_maplog_dir(...,
    compute_pids=True)``) at the step nearest ``redshift`` (a single maplog spans
    every step of the run); ``gm_dict`` must have been matched at that redshift.

    Following the original, a MAP threshold is abundance-matched on multiplicity
    (``get_threshold``); within each matched halo the surviving MAPs are split
    into one *central* (the highest-multiplicity MAP) and the remaining
    *satellites*. Halos are binned by ``halo_masses[group_id]`` into ``bin_edges``.

    Returns ``(cen, sat)``: two lists of length ``len(bin_edges) - 1``; ``cen[b]``
    / ``sat[b]`` are lists of ``(3,)`` central / satellite positions in mass bin
    ``b``.
    """
    if 'pid' not in maplog:
        raise KeyError("maplog has no 'pid'; read it with read_maplog_dir(..., compute_pids=True)")
    BoxSize   = maplog['header']['BoxSize'] * u.Mpc
    step, _   = map_step_for_redshift(maplog, redshift)
    timeslice = maplog['control'] == step * 4 + 3
    mult = maplog['mult'][timeslice]
    pos, pids = _map_pos_pids_for_step(maplog, step, maplog['header']['BoxSize'])

    map_thresh = get_threshold(mult, BoxSize, guess=1e1, abundance=abundance)
    pid2idx    = dict(zip(pids, range(len(pids))))
    nbins      = len(bin_edges) - 1
    hbin       = np.digitize(halo_masses, bin_edges) - 1

    cen = [[] for _ in range(nbins)]
    sat = [[] for _ in range(nbins)]
    for gid, rec in gm_dict.items():
        b = hbin[gid]
        if b < 0 or b >= nbins:
            continue
        idx = np.array([pid2idx[mp] for mp in rec.map_pids if mp in pid2idx])
        if idx.size == 0:
            continue
        m    = mult[idx]
        keep = m >= map_thresh
        if np.count_nonzero(keep) < 1:
            continue
        idx, m = idx[keep], m[keep]
        i_cen  = np.argmax(m)
        cen[b].append(pos[idx[i_cen]])
        sat_idx = idx[np.arange(idx.size) != i_cen]
        if sat_idx.size:
            sat[b].extend(pos[sat_idx])
    return cen, sat


def halowise_tng_galaxies(basePath, snapno, halo_masses, bin_edges, BoxSize,
                          abundance=5.01e-3):
    """Central / satellite TNG-galaxy positions per parent-halo mass bin.

    The TNG analog of ``halowise_map_galaxies``: subhalos are abundance-matched
    on stellar mass (``get_threshold``), the ``GroupFirstSub`` subhalo of each
    group is its central and the remaining valid subhalos are satellites
    (resolved via ``SubhaloGrNr``). Positions are returned in Mpc/h. Returns
    ``(cen, sat)`` with the same shape as ``halowise_map_galaxies``.
    """
    star_type = il.snapshot.partTypeNum('star')
    gfs      = il.groupcat.loadHalos(basePath, snapno, fields=['GroupFirstSub'])
    sub_flag = il.groupcat.loadSubhalos(basePath, snapno, fields=['SubhaloFlag'])
    sub_mass = il.groupcat.loadSubhalos(basePath, snapno,
                                        fields=['SubhaloMassType'])[:, star_type]
    sub_grnr = il.groupcat.loadSubhalos(basePath, snapno, fields=['SubhaloGrNr'])
    sub_pos  = il.groupcat.loadSubhalos(basePath, snapno, fields=['SubhaloPos']) / 1e3

    tng_thresh = get_threshold(sub_mass, BoxSize, guess=1e-3, abundance=abundance)
    valid      = (sub_flag == 1) & (sub_mass >= tng_thresh)

    # the GroupFirstSub of every group is that group's central subhalo
    is_central = np.zeros(len(sub_flag), dtype=bool)
    is_central[gfs[gfs > -1]] = True

    nbins    = len(bin_edges) - 1
    sub_bin  = np.digitize(halo_masses, bin_edges)[sub_grnr] - 1  # each subhalo's halo bin
    cen_mask = valid & is_central
    sat_mask = valid & ~is_central

    cen = [[] for _ in range(nbins)]
    sat = [[] for _ in range(nbins)]
    for b in range(nbins):
        cen[b] = list(sub_pos[cen_mask & (sub_bin == b)])
        sat[b] = list(sub_pos[sat_mask & (sub_bin == b)])
    return cen, sat


def compare_halowise_correlation_functions(gm_tuples,
                                            basePath='/flare/Abacus/ajohnson/TNG300/TNG300-2/output/',
                                            snapno=None, redshift=0.2, labels=None,
                                            plot_tng=False,
                                            rmin=2e-2, rmax=30.0, nbins=30,
                                            type_str='gg', mass_min=8e11, mass_nbins=6,
                                            abundance=5.01e-3, min_size=10,
                                            max_p=np.inf, nthreads=26,
                                            cmaps=('Blues_r', 'Greens_r', 'Purples_r', 'Oranges_r'),
                                            clo=0., chi=0.7, panel_size=(4, 3),
                                            save=False, str_identifier='',
                                            map_default=None, default_label=''):
    """Compare halo-wise MAP correlation functions, one figure per halo mass bin.

    New-data-model adaptation of ``halo_wise_corr`` (scratch.py) cast in the mould
    of ``compare_correlation_functions``. Parent halos (TNG FoF groups) are binned
    by mass and *each mass bin gets its own figure*. Within a figure the grid is
    ``nrows x 1``: one row per tuple (exactly as ``compare_correlation_functions``),
    each showing the ``centrals & satellites`` galaxy sample.

    Inputs take the ``(gm_dict, maplog)`` pair form of ``plot_map_halo_mass_frac``
    (the ``gt`` of analysis.ipynb): ``gm_tuples[row][i]`` is a pair where

    ``gm_dict`` : ``{group_id: MapGalaxyRec}``
        Produced by ``make_map_tng_galaxy_dict_pos`` (keyed by the true TNG group
        id); ``rec.map_pids`` are the pids of the MAPs matched to that halo.
    ``maplog`` : dict
        ``read_maplog_dir`` output, whose final-timeslice nodes supply the per-MAP
        multiplicity and position.

    Each pair's MAP galaxies in a mass bin are abundance-matched on multiplicity,
    split into a central (highest-multiplicity MAP per halo) and satellites, and
    correlated; curves are drawn as ``r^2 xi(r)`` with a Poisson band, shaded per
    row from ``cmaps`` just like ``compare_correlation_functions``.

    Unlike ``compare_correlation_functions`` there is no redshift axis: a single
    ``redshift`` is plotted. Each maplog (a single one spans every step of the run,
    and must be read with ``compute_pids=True``) is taken at the timeslice nearest
    ``redshift``, and the TNG snapshot is the one nearest ``redshift`` unless
    ``snapno`` is given; the ``gm_dict``s must have been matched at that redshift
    (``match_maps_to_tng``).

    Parameters
    ----------
    gm_tuples : sequence of tuple of (gm_dict, maplog)
        One tuple per row; each tuple is a set of ``(gm_dict, maplog)`` pairs to
        overplot in that row's subplots.
    basePath, snapno :
        TNG group-catalog base path and snapshot number (parent halos + optional
        TNG overlay). ``snapno=None`` resolves it from ``redshift``; either way it
        must correspond to the snapshot the ``gm_dict``s were built against.
    redshift : float
        Redshift at which the maplogs' timeslices are taken.
    plot_tng : bool
        If True, overplot the TNG-galaxy correlation function (red dashed) in
        every subplot.
    rmin, rmax, nbins :
        Log-spaced separation binning (Mpc/h).
    mass_min, mass_nbins : float, int
        Parent-halo mass binning runs log-spaced from ``mass_min`` to the maximum
        TNG group mass in ``mass_nbins`` bins; one figure per bin.
    abundance : float
        Target number density used by ``get_threshold`` for both the MAP
        multiplicity and TNG stellar-mass selections.
    min_size : int
        Minimum number of galaxies in a (bin, sample) before its correlation
        function is drawn.
    map_default : (gm_dict, maplog), optional
        Reference ``(gm_dict, maplog)`` pair drawn as a gray dashed curve in every
        subplot (the new-data-model analogue of the ``map_default`` argument of
        ``compare_correlation_functions``).
    default_label : str
        Legend label for the gray reference.

    Other parameters (``labels``, ``cmaps``, ``clo``, ``chi``, ``panel_size``,
    ``max_p``, ``nthreads``, ``type_str``, ``save``, ``str_identifier``) behave as
    in ``compare_correlation_functions``.

    Returns
    -------
    (figs, axes_list) : lists with one ``(fig, axes)`` entry per mass bin.
    """
    nrows = len(gm_tuples)

    if snapno is None:
        tng_snapnos, tng_zs = get_available_tng_snapshots(basePath)
        snapno = int(tng_snapnos[np.argmin(np.abs(tng_zs - redshift))])

    if labels is not None:
        assert len(labels) == nrows, "labels must have one tuple per gm tuple (row)"
        for row, (pairs, labs) in enumerate(zip(gm_tuples, labels)):
            assert len(labs) == len(pairs), \
                "labels[{}] must match the number of pairs in row {}".format(row, row)

    BoxSize = gm_tuples[0][0][1]['header']['BoxSize'] * u.Mpc
    dm_type = il.snapshot.partTypeNum('dm')

    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r       = r_edges[:-1] + np.diff(r_edges) / 2.0

    # parent-halo masses (shared across all maplogs: every gm_dict keys the same
    # TNG groups) define the mass bins, one figure each.
    halo_masses = il.groupcat.loadHalos(basePath, snapno,
                                        fields=['GroupMassType'])[:, dm_type] * 1e10
    bin_edges = np.logspace(np.log10(mass_min), np.log10(halo_masses.max()), mass_nbins + 1)

    def _compute_xi(positions):
        if len(positions) <= min_size:
            return None
        twopt   = get_xi(np.asarray(positions, dtype=float), r_edges, BoxSize,
                         max_p=max_p, nthreads=nthreads)
        xi      = twopt.get_corr(return_sep=False)
        poisson = np.sqrt(twopt.D1D2.wcounts) / twopt.R1R2.wcounts
        return xi, poisson

    def _plot_xi(ax, xi_poisson, color, style, label):
        if xi_poisson is None:
            return
        xi, poisson = xi_poisson
        ax.plot(r, r**2 * xi, style, lw=2, color=color, label=label)
        ax.fill_between(r, r**2 * (xi - poisson), r**2 * (xi + poisson),
                        color=color, alpha=0.3)

    # ---- precompute central/satellite positions per mass bin (once each) ----
    map_cs = [[halowise_map_galaxies(maplog, gm_dict, halo_masses,
                                     bin_edges, abundance=abundance, redshift=redshift)
               for (gm_dict, maplog) in pairs]
              for pairs in gm_tuples]

    default_cs = None
    if map_default is not None:
        gm_d, ml_d = map_default
        default_cs = halowise_map_galaxies(ml_d, gm_d, halo_masses,
                                           bin_edges, abundance=abundance, redshift=redshift)

    tng_cs = None
    if plot_tng:
        tng_cs = halowise_tng_galaxies(basePath, snapno, halo_masses, bin_edges,
                                       BoxSize, abundance=abundance)

    def _sample(cs, b):
        """centrals + satellites for bin b."""
        cen, sat = cs
        return cen[b] + sat[b]

    # ---- one figure per mass bin, plus a single figure with a single axes
    # collecting the sqrt(xi_MAP / xi_TNG) ratio curves across all mass bins ----
    figs = [None] * mass_nbins
    axes_list = [None] * mass_nbins

    # (label, xi_map, xi_tng) entries accumulated across every mass bin
    all_ratio_entries = []

    for b in range(mass_nbins):
        fig, axes = plt.subplots(nrows, 1, sharex=True, sharey=True, squeeze=False,
                                 figsize=(panel_size[0], panel_size[1] * nrows))
        fig.subplots_adjust(wspace=0, hspace=0)
        figs[b], axes_list[b] = fig, axes

        default_xi = _compute_xi(_sample(default_cs, b)) if map_default is not None else None
        tng_xi     = _compute_xi(_sample(tng_cs, b)) if plot_tng else None

        # curves to compare against TNG in the ratio figure: (label, xi_poisson)
        ratio_curves = []
        if default_xi is not None:
            ratio_curves.append((default_label, default_xi))

        for row, pairs in enumerate(gm_tuples):
            cmap  = colormaps[cmaps[row % len(cmaps)]]
            n_map = len(pairs)
            fracs = clo + (chi - clo) * np.linspace(0, 1, max(n_map, 1))
            ax = axes[row][0]

            _plot_xi(ax, default_xi, 'gray', '--', default_label)

            for m in range(n_map):
                label = str(labels[row][m]) if labels is not None else ''
                map_xi = _compute_xi(_sample(map_cs[row][m], b))
                _plot_xi(ax, map_xi, cmap(fracs[m]), '-', label)
                if map_xi is not None:
                    ratio_curves.append((label, map_xi))

            _plot_xi(ax, tng_xi, 'red', '--', 'TNG')

            ax.set(xscale='log')
            ax.grid()
            ax.legend(fontsize='small')

        fig.suptitle(r'$M_h \in [{:.2e}, {:.2e}]\;M_\odot$'.format(bin_edges[b], bin_edges[b + 1]))
        for ax in axes[-1, :]:
            ax.set_xlabel(r'$r\;\;[h^{-1}Mpc]$')
        for ax in axes[:, 0]:
            ax.set_ylabel(r'$r^2\xi_{%s}(r)$' % type_str)

        if save:
            fig.savefig('../Images/halo_xi_{:d}_'.format(b) + str_identifier
                        + '.png', bbox_inches='tight', transparent=True)

        # stash this bin's curves (with mass range baked into the label) for the
        # shared single-axes ratio figure built after the loop
        if tng_xi is not None and len(ratio_curves) > 0:
            xi_tng, _ = tng_xi
            bin_str = r'$M_h \in [{:.1e}, {:.1e}]$'.format(bin_edges[b], bin_edges[b + 1])
            for label, (xi_map, _) in ratio_curves:
                full_label = '{} ({})'.format(label, bin_str) if label else bin_str
                all_ratio_entries.append((full_label, xi_map, xi_tng))

    rfig = None
    if len(all_ratio_entries) > 0:
        rfig, rax = plt.subplots(figsize=panel_size)

        inferno = colormaps['inferno']
        rfracs  = np.linspace(0.05, 0.95, len(all_ratio_entries))
        for (label, xi_map, xi_tng), frac in zip(all_ratio_entries, rfracs):
            rax.plot(r, np.sqrt(xi_map / xi_tng), '-', lw=2,
                    color=inferno(frac), label=label)

        rax.axhline(1.0, color='gray', ls=':', lw=1)
        rax.set(xscale='log', ylim=(0.85, 1.15))
        rax.set_xlabel(r'$r\;\;[h^{-1}Mpc]$')
        rax.grid()
        rax.set_ylabel(r'$\sqrt{\dfrac{\xi_{gg,MAP}}{\xi_{gg,TNG}}}$',fontsize='small')
        #rax.text(0.03, 0.95, r'$\sqrt{\dfrac{\xi_{gg,MAP}}{\xi_{gg,TNG}}}$',
        #         transform=rax.transAxes, ha='left', va='top', fontsize='small')

        if save:
            rfig.savefig('../Images/halo_xi_err_' + str_identifier
                        + '.png', bbox_inches='tight', transparent=True)

    plt.show()
    return figs, axes_list, rfig


def _fit_ylabels(fig, axes, fill=0.85, max_iter=4):
    """Lay out ``fig`` (``tight_layout``) and scale it up, keeping its aspect ratio, until every
    y-label of ``axes`` spans at most ``fill`` of its own axes' height, so it neither runs past
    the axes nor meets the label of the panel above or below. The label sizes
    depend on the font and text, so they are measured from the renderer, not estimated; the
    margins don't scale with the figure, so it repeats a few times."""
    axes = [ax for ax in np.ravel(axes) if ax.get_ylabel()]
    fig.tight_layout()
    if not axes:
        return
    for _ in range(max_iter):
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
        except Exception:      # noqa: BLE001 - layout is cosmetic
            return
        need = max(ax.yaxis.label.get_window_extent(renderer).height
                   / ax.get_window_extent(renderer).height for ax in axes)
        if need <= fill * 1.01:
            return
        fig.set_size_inches(fig.get_size_inches() * need / fill)
        fig.tight_layout()


def compare_velocity_distributions(maplog, redshift=0.2, label='MAP',
                                   basePath='/flare/Abacus/ajohnson/TNG300/TNG300-2/output/',
                                   match=None, subs=None, halo_radius='Group_R_TopHat200', tie_tol=0.05,
                                   abundance=5.01e-3, nbins=60, ztol=5e-3, frame='box',
                                   mass='m200c', disp_mass_bins=(12, 12.5, 13, 13.5, 14, 15),
                                   disp_weight='none', disp_exclude_self=False,
                                   disp_tng_mass='mdm', disp_min_members=2,
                                   panel_size=(5, 3.5), figsize=None, save=False, str_identifier=''):
    """Histograms of MAP and TNG speeds |v| (centrals / satellites), or of host velocity dispersions.

    One abundance-matched sample of each, at one redshift, with the same
    selections and central/satellite definitions as the HODs
    (``map_tng_hod.compute_map_hod`` / ``compute_tng_hod``):

    - TNG galaxies: the top ``abundance V`` ``SubhaloFlag``-valid subhalos with
      stars, by stellar mass; a subhalo is central if it is its group's
      ``GroupFirstSub``, and its host is that FoF group. ``SubhaloVel`` is used as is.
    - MAPs: the top ``abundance V`` MAPs of the timeslice by multiplicity, split
      with the MAP -> TNG halo assignment ``match``
      (``map_tng_hod.match_maps_to_tng_halos``: smallest ``dx / R_halo``,
      binding tie-break): the highest-multiplicity MAP of each halo (among all
      MAPs) is its central, the others satellites; unassigned MAPs count as
      centrals (as in ``map_rsd_velocities``).

    Each plot overlays TNG (red), the MAPs' reported velocity (blue) and their
    reconstructed dark-matter velocity ``vel + rel_vel_vector`` (blue dashed),
    as probability densities; only magnitudes are shown (no components).

    ``frame``:

    - ``'box'``: peculiar velocities in the simulation box frame (km/s); one
      row, columns centrals / satellites, each the speed ``|v|``.
    - ``'host'``: the same, but relative to the host halo, ``|v - v_halo|`` with
      ``v_halo`` the TNG halo's ``GroupVel / a`` (for MAPs, the halo they were
      assigned to; unassigned MAPs are dropped). The MAP velocities are then
      measured against a TNG halo velocity, i.e. across the two simulations.
    - ``'disp'``: deviations from the host's mean velocity, using only velocities
      of the same catalog. For each host halo with at least ``disp_min_members``
      selected objects (centrals and satellites together), the mean velocity
      ``vbar`` of its members; then every member's squared 3D deviation
      ``|v_i - vbar|^2`` is binned (log bins), centrals and satellites
      separately. ``disp_weight='none'`` (default) takes the plain mean;
      ``'mass'`` weights by mass, ``vbar = sum_i m_i v_i / sum_i m_i`` (MAP
      multiplicity; TNG subhalo ``disp_tng_mass``: ``'mdm'``, ``'mtot'`` or
      ``'mstar'``), which gives the central most of the vote. With
      ``disp_exclude_self`` each object is compared with the mean of the
      *other* members (leave-one-out), so it doesn't pull the mean toward
      itself -- with 2-3 members per host that self-vote is large; a central is
      then compared with its satellites' mean. Rows: host-mass bins
      ``disp_mass_bins`` (log10 edges of the TNG halo ``mass``, e.g.
      ``'m200c'``); columns: centrals, satellites. Each histogram is the
      fraction of that sample's objects per bin. Halos are the same TNG halos
      for both samples, but each catalog uses its own members.

    ``match``: a precomputed ``match_maps_to_tng_halos`` result for this
    ``maplog`` (reused, e.g. from the HOD section); if None it is computed on
    the ``basePath`` snapshot nearest ``redshift`` (within ``ztol``) with
    ``halo_radius`` / ``tie_tol``. ``subs``: a ``load_tng_subhalo_masses`` dict
    of the same run/snapshot (loaded if None). The maplog needs
    ``rel_vel``/``rel_vel_healpix`` for the DM velocity; no pids/gm_dict needed.

    ``abundance``: one value or a sequence; one figure per abundance (the halo
    match and TNG catalog are shared, so extra abundances are cheap). Centrals
    and satellites are separate figures: for ``'box'``/``'host'`` one panel each,
    for ``'disp'`` a column of host-mass bins each. With ``save`` (True, or a
    string used as ``str_identifier``) every panel is saved as its own complete
    figure (axis labels, title, legend) in ``../Images/``:
    ``velocity_{frame}_{central|satellite}_z<z>_n<n>[_<id>].png`` for
    ``'box'``/``'host'``, ``velocity_disp_{central|satellite}_logM<lo>-<hi>_z<z>_n<n>[_<id>].png``
    for ``'disp'``.

    ``figsize``: (width, height) in inches of every figure drawn -- for ``'disp'``
    the whole column of mass bins (the panels saved one by one get its width and
    the height of one bin). Used as given. If None (default), each figure starts
    from ``panel_size`` (one panel; for ``'disp'`` ``nb`` panels stacked) and is
    scaled up, keeping its aspect ratio, until every y-label fits beside its
    panel.

    Returns ``(fig, axes, data)``; ``fig`` and ``axes`` are dicts keyed by
    population (``'central'``, ``'satellite'``; for ``'disp'`` each ``axes``
    entry is the column of mass-bin axes). For ``'box'``/``'host'``, ``data[sample][population]``
    is the ``(N, 3)`` velocity array in that frame, for samples ``'TNG'``, ``'MAP'``,
    ``'MAP (DM)'`` and populations ``'central'``, ``'satellite'``. For ``'disp'``,
    ``data[sample]`` is a dict with, per object, ``'halo'`` (TNG halo index),
    ``'logm'``, ``'dv2'`` [km^2/s^2] and ``'central'`` (bool). ``data['match']`` is the
    halo assignment used. For a sequence of abundances, each of ``fig``, ``axes``,
    ``data`` is instead a dict keyed by abundance.
    """
    save, str_identifier = resolve_save(save, str_identifier)
    # a given figsize is kept exactly; otherwise figures grow until their y-labels fit
    _layout = (lambda f, a: f.tight_layout()) if figsize is not None else _fit_ylabels
    if frame not in ('box', 'host', 'disp'):
        raise ValueError(f"frame must be 'box', 'host' or 'disp', not {frame!r}")
    if disp_weight not in ('none', 'mass'):
        raise ValueError(f"disp_weight must be 'none' or 'mass', not {disp_weight!r}")
    if disp_tng_mass not in ('mdm', 'mtot', 'mstar'):
        raise ValueError(f"disp_tng_mass must be 'mdm', 'mtot' or 'mstar', not {disp_tng_mass!r}")
    import map_tng_hod as mth          # imports this module, so not at the top

    # ---- MAP -> TNG halo assignment ----
    if match is None:
        snapnos, zs = get_available_tng_snapshots(basePath)
        k = np.argmin(np.abs(zs - redshift))
        if abs(zs[k] - redshift) > ztol:
            raise ValueError(f"requested redshift {redshift:.3f} has no TNG snapshot within {ztol:g}")
        halos = mth.load_tng_halos(basePath, int(snapnos[k]), radius=halo_radius)
        match = mth.match_maps_to_tng_halos(maplog, halos, redshift=redshift, tie_tol=tie_tol, verbose=False)
    halos = match['halos']
    if abs(match['redshift'] - halos['redshift']) > max(ztol, 5e-2):
        raise ValueError(f"MAP timeslice z={match['redshift']:.3f} vs TNG z={halos['redshift']:.3f}")
    if subs is None:
        subs = load_tng_subhalo_masses(halos['basePath'], halos['snapno'])
    elif subs['basePath'] != halos['basePath'] or subs['snapno'] != halos['snapno']:
        raise ValueError(f"subs ({subs['label']} snap {subs['snapno']}) and halos "
                         f"({halos['label']} snap {halos['snapno']}) are from different catalogs")
    redshift = match['redshift']

    scalar = np.ndim(abundance) == 0
    tng_vel_all = il.groupcat.loadSubhalos(subs['basePath'], subs['snapno'], fields=['SubhaloVel'])
    star = np.nonzero(subs['mstar'] > 0)[0]
    styles = [('TNG', dict(color='red', ls='-')), ('MAP', dict(color='tab:blue', ls='-')),
              ('MAP (DM)', dict(color='tab:blue', ls='--'))]
    names  = {'TNG': 'TNG', 'MAP': label, 'MAP (DM)': label + ' DM'}
    pops = ('central', 'satellite')
    hvel = halos['vel']
    with np.errstate(divide='ignore'):
        hlogm = np.log10(halos[mass])
    mbins = np.asarray(disp_mass_bins, dtype=float)

    def _deviation(host, vel, w, central):
        """Per object: squared 3D deviation of ``vel`` from its host's (weighted) mean velocity.

        ``w``: weights (ones for ``disp_weight='none'``). With ``disp_exclude_self`` the mean
        leaves the object itself out. Only hosts with >= ``disp_min_members`` objects (and
        positive total weight) are kept."""
        if disp_weight == 'none':
            w = np.ones_like(w)
        H = hvel.shape[0]
        n = np.bincount(host, minlength=H)
        W = np.bincount(host, weights=w, minlength=H)
        Sv = np.stack([np.bincount(host, weights=w * vel[:, k], minlength=H) for k in range(3)], 1)
        keep = (n[host] >= max(disp_min_members, 2 if disp_exclude_self else 1)) & (W[host] > 0)
        h, v, wi = host[keep], vel[keep], w[keep]
        with np.errstate(invalid='ignore', divide='ignore'):
            if disp_exclude_self:
                vbar = (Sv[h] - wi[:, None] * v) / (W[h] - wi)[:, None]
            else:
                vbar = Sv[h] / W[h][:, None]
        dv2 = np.sum((v - vbar) ** 2, axis=1)
        ok = np.isfinite(dv2)
        return dict(halo=h[ok], logm=hlogm[h[ok]], dv2=dv2[ok], central=np.asarray(central)[keep][ok])

    figs, axes_out, data_out = {}, {}, {}
    for n in np.atleast_1d(abundance):
        n = float(n)
        # ---- MAPs ----
        g       = _top_n(match['map_mult'], n * match['BoxSize'] ** 3, 'MAPs')
        m_host  = match['map_halo'][g]
        is_sat  = ~match['map_central'][g] & (m_host >= 0)
        vel_map = match['map_vel'][g]
        vel_dm  = mth.map_rsd_velocities(match, maplog, g, 'dm', 'dm')
        # ---- TNG ----
        t       = star[_top_n(subs['mstar'][star], n * subs['BoxSize'] ** 3,
                              f"{subs['label']} subhalos with stars")]
        tng_vel = tng_vel_all[subs['index'][t]]
        t_cen   = subs['is_central'][t]
        t_host  = subs['grnr'][t]

        if frame == 'disp':
            ok = m_host >= 0
            w_map = match['map_mult'][g][ok].astype(float)
            data = {'TNG': _deviation(t_host, tng_vel, subs[disp_tng_mass][t].astype(float), t_cen),
                    'MAP': _deviation(m_host[ok], vel_map[ok], w_map, ~is_sat[ok]),
                    'MAP (DM)': _deviation(m_host[ok], vel_dm[ok], w_map, ~is_sat[ok])}
            data['match'] = match
            nb = len(mbins) - 1
            xlab = (r'$|v - \bar v_{\rm others}|^2$ [km$^2$/s$^2$]' if disp_exclude_self
                    else r'$|v - \bar v_{\rm host}|^2$ [km$^2$/s$^2$]')
            mlab = lambda lo, hi: rf'$\log_{{10}} M_{{\rm {mass}}} \in [{lo:g},{hi:g}]$'

            def draw_disp(ax, lo, hi, pop):
                """One (host-mass bin, population) histogram of |dv|^2 onto ``ax`` (no axis labels)."""
                sel = {k: (data[k]['logm'] > lo) & (data[k]['logm'] <= hi)
                          & (data[k]['central'] == (pop == 'central')) for k, _ in styles}
                vals = np.concatenate([data[k]['dv2'][sel[k]] for k, _ in styles])
                vals = vals[vals > 0]
                # log bins: |dv|^2 spans orders of magnitude (centrals sit near the mean)
                if vals.size:
                    edges = np.logspace(np.log10(np.percentile(vals, 0.5)),
                                        np.log10(np.percentile(vals, 99.5)), nbins + 1)
                for key, style in styles:
                    x = data[key]['dv2'][sel[key]]
                    if x.size == 0 or not vals.size:
                        ax.plot([], [], lw=2, **style, label=f'{names[key]} (none)')
                        continue
                    ax.hist(x, bins=edges, weights=np.full(x.size, 1.0 / x.size), histtype='step',
                            lw=2, **style,
                            label=rf'{names[key]} (med $|\Delta v|$={np.sqrt(np.median(x)):.0f} km/s, N={x.size})')
                ax.set_xscale('log')
                ax.grid()
                ax.margins(x=0)
                ax.set_ylim(0, ax.get_ylim()[1] * 1.8)              # headroom for the legend
                ax.legend(fontsize='x-small', loc='upper left', handlelength=1.5)

            # one figure per population, each a column of host-mass bins
            fig, axes = {}, {}
            for pop in pops:
                f_p, ax_p = plt.subplots(nb, 1, squeeze=False,
                                         figsize=figsize or (panel_size[0], panel_size[1] * nb))
                for j in range(nb):
                    lo, hi = mbins[j], mbins[j + 1]
                    ax = ax_p[j, 0]
                    draw_disp(ax, lo, hi, pop)
                    # row's host-mass range on the y-label (the legend fills the panel top)
                    ax.set_ylabel(mlab(lo, hi) + '\n' + 'fraction of objects')
                    if j == nb - 1:
                        ax.set_xlabel(xlab)
                ax_p[0, 0].set_title(f'{pop}s')
                _layout(f_p, ax_p)
                fig[pop], axes[pop] = f_p, ax_p[:, 0]
            if save:
                # each panel as its own complete figure
                for j in range(nb):
                    lo, hi = mbins[j], mbins[j + 1]
                    for pop in pops:
                        fig_c, ax_c = plt.subplots(
                            figsize=(figsize[0], figsize[1] / nb) if figsize else panel_size)
                        draw_disp(ax_c, lo, hi, pop)
                        ax_c.set(xlabel=xlab, ylabel='fraction of objects')
                        ax_c.set_title(f'{pop}s, ' + mlab(lo, hi))
                        _layout(fig_c, ax_c)
                        save_figure(fig_c, f'velocity_disp_{pop}_logM{lo:g}-{hi:g}_z{redshift:.2f}_n{n:.2e}',
                                    str_identifier)
                        plt.close(fig_c)
            figs[n], axes_out[n], data_out[n] = fig, axes, data
            continue

        if frame == 'host':
            # relative to the TNG host halo; unassigned MAPs have no host and are dropped
            ok = m_host >= 0
            vel_map = np.where(ok[:, None], vel_map - hvel[np.maximum(m_host, 0)], np.nan)
            vel_dm  = np.where(ok[:, None], vel_dm - hvel[np.maximum(m_host, 0)], np.nan)
            tng_vel = tng_vel - hvel[t_host]
            keep = ok
        else:
            keep = np.ones(g.size, dtype=bool)

        data = {'TNG':      {'central': tng_vel[t_cen],    'satellite': tng_vel[~t_cen]},
                'MAP':      {'central': vel_map[~is_sat & keep],  'satellite': vel_map[is_sat]},
                'MAP (DM)': {'central': vel_dm[~is_sat & keep],   'satellite': vel_dm[is_sat]}}
        speeds = np.concatenate([np.linalg.norm(d, axis=1) for pops_ in data.values() for d in pops_.values()])
        data['match'] = match
        speed_edges = np.linspace(0, np.percentile(speeds, 99.5), nbins + 1)

        def draw(ax, pop):
            """Draw one population's speed histogram onto ``ax`` (complete: labels, title, legend)."""
            for key, style in styles:
                x = np.linalg.norm(data[key][pop], axis=1)
                ax.hist(x, bins=speed_edges, density=True, histtype='step', lw=2, **style,
                        label=rf'{names[key]} ($\langle|v|\rangle$={np.mean(x):.0f}, N={len(x)})')
            ax.grid()
            ax.set_ylim(0, ax.get_ylim()[1] * 1.6)              # headroom for the legend above the peaks
            ax.legend(fontsize='x-small', loc='upper right', handlelength=1.5)
            ax.set_ylabel('probability density [s/km]')
            ax.set_xlabel(r'$|v - v_{\rm host}|$ [km/s]' if frame == 'host' else r'$|v|$ [km/s]')
            ax.set_title(f"{pop}s")

        # one complete figure per population
        fig, axes = {}, {}
        for pop in pops:
            fig[pop], axes[pop] = plt.subplots(figsize=figsize or panel_size)
            draw(axes[pop], pop)
            _layout(fig[pop], axes[pop])
            if save:
                save_figure(fig[pop], f'velocity_{frame}_{pop}_z{redshift:.2f}_n{n:.2e}', str_identifier)
        figs[n], axes_out[n], data_out[n] = fig, axes, data
    plt.show()
    if scalar:
        return figs[n], axes_out[n], data_out[n]
    return figs, axes_out, data_out


def compare_central_satellite_correlation_functions(
        maplog_tuples, redshift=0.2, labels=None, row_names=None,
        basePath='/flare/Abacus/ajohnson/TNG300/TNG300-2/output/', snapno=None,
        gm_template='../Images/{sim}_tng/gm_dict_z{z:.3f}.pkl',
        abundance=1.01e-2, min_halo_mass=1e12,
        rmin=1e-1, rmax=40.0, nbins=12, type_str=r'cen,sat',
        max_p=np.inf, nthreads=26,
        cmaps=('Blues_r', 'Greens_r', 'Purples_r', 'Oranges_r'), clo=0., chi=0.7,
        panel_size=(5, 2.6), save=False, str_identifier='',
        map_default=None, default_label='', plot_ratio=False,
        xscale='log', ylim=None, yticks=None):
    """Compare MAP central-satellite cross-correlation functions across maplogs.

    Same interface as ``compare_correlation_functions`` (tuples of maplogs, one
    row per tuple, ``labels``/``row_names``, per-row colormap shading,
    ``map_default`` gray-dashed reference, ``plot_ratio``, ``ylim``/``yticks``),
    with a single ``redshift`` instead of a column per redshift and every curve a
    central x satellite cross-correlation ``r^2 xi_{cen,sat}(r)`` instead of an
    autocorrelation.

    For each maplog the MAPs are matched to TNG halos by its ``gm_dict`` (found
    from the maplog's own ``header['SimName']``, see ``read_gm_dict_for_maplog``;
    made beforehand with ``match_maps_to_tng`` at this ``redshift``). Considering
    only halos above ``min_halo_mass`` (dark-matter mass), MAPs are abundance-
    matched on multiplicity (``abundance``) and, within each matched halo, the
    highest-multiplicity MAP is its *central* and the rest *satellites*
    (``halowise_map_galaxies`` with one halo-mass bin ``[min_halo_mass, inf)``).
    The curve is the cross-correlation of all centrals with all satellites, with a
    Poisson band.

    Parameters
    ----------
    maplog_tuples : sequence of tuple of dict
        One tuple per row; ``read_maplog_dir(..., compute_pids=True)`` outputs (the
        pids connect MAPs to ``gm_dict``).
    redshift : float
        Resolves both the MAP timeslice and the TNG snapshot (unless ``snapno``).
    basePath, snapno :
        TNG group catalog supplying the parent-halo masses; must be the one the
        gm_dicts were matched against.
    gm_template : str
        Path template for the gm_dict, formatted with ``sim`` and ``z``.
    abundance, min_halo_mass : float
        MAP number-density cut and minimum parent-halo mass.
    map_default : dict, optional
        A maplog drawn as a gray dashed reference in every row; also the
        denominator when ``plot_ratio`` (which requires it). Its curve is computed once.
    plot_ratio : bool
        Plot each curve divided by ``map_default``'s (reference drawn at 1 with
        +/-10% dotted lines). Saved figure names get ``_ratio`` appended.
    labels, row_names, rmin, rmax, nbins, type_str, max_p, nthreads, cmaps, clo,
    chi, panel_size, save, str_identifier, xscale, ylim, yticks :
        As in ``compare_correlation_functions``. ``yticks`` defaults to automatic
        (three ticks symmetric about 1 in ratio mode, whose default y-range is
        (0.7, 1.3)). Saved to ``Images/compare_central_satellite_correlation_functions_n<abundance>_<str_identifier>[_ratio].png``.

    Returns
    -------
    (fig, axes, data) : ``data['curves'][row][m] = (xi, poisson)`` for each curve
        and ``data['default']`` for ``map_default`` (or None), so results can be re-plotted.
    """
    nrows = len(maplog_tuples)
    if plot_ratio and map_default is None:
        raise ValueError("plot_ratio=True requires map_default to provide the reference curve")
    if labels is not None:
        assert len(labels) == nrows, "labels must have one tuple per maplog tuple (row)"
        for row, (mls, labs) in enumerate(zip(maplog_tuples, labels)):
            assert len(labs) == len(mls), f"labels[{row}] must match the maplogs in row {row}"
    if row_names is not None:
        assert len(row_names) == nrows, "row_names must have one entry per maplog tuple (row)"

    if snapno is None:
        tng_snapnos, tng_zs = get_available_tng_snapshots(basePath)
        snapno = int(tng_snapnos[np.argmin(np.abs(tng_zs - redshift))])
    # gm_dict is keyed by the true TNG group id, so index the full halo catalog by gid
    dm_type     = il.snapshot.partTypeNum('dm')
    halo_masses = il.groupcat.loadHalos(basePath, snapno, fields=['GroupMassType'])[:, dm_type] * 1e10

    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r       = r_edges[:-1] + np.diff(r_edges) / 2.0

    def _xi(maplog):
        gm_dict  = read_gm_dict_for_maplog(maplog, redshift, gm_template)
        cen, sat = halowise_map_galaxies(maplog, gm_dict, halo_masses, [min_halo_mass, np.inf],
                                         abundance=abundance, redshift=redshift)
        twopt = get_xi(np.array(cen[0]), r_edges, maplog['header']['BoxSize'] * u.Mpc,
                       pos2=np.array(sat[0]), max_p=max_p, nthreads=nthreads)
        return twopt.get_corr(return_sep=False), np.sqrt(twopt.D1D2.wcounts) / twopt.R1R2.wcounts

    default = _xi(map_default) if map_default is not None else None   # computed once
    data    = [[_xi(m) for m in maplogs] for maplogs in maplog_tuples]

    fig, axes = plt.subplots(nrows, 1, sharex=True, sharey=True, squeeze=False,
                             figsize=(panel_size[0], panel_size[1] * nrows))
    fig.subplots_adjust(hspace=0)
    axes = axes[:, 0]
    ymax = 0.0
    for row, maplogs in enumerate(maplog_tuples):
        ax    = axes[row]
        cmap  = colormaps[cmaps[row % len(cmaps)]]
        fracs = clo + (chi - clo) * np.linspace(0, 1, max(len(maplogs), 1))
        if map_default is not None:
            if plot_ratio:
                ax.axhline(1.0, ls='--', lw=2, color='gray', label=default_label or '_nolegend_')
                ax.axhline(0.9, ls=':', lw=2.5, color='gray', alpha=0.8)
                ax.axhline(1.1, ls=':', lw=2.5, color='gray', alpha=0.8)
            else:
                y_d, yerr_d = _xi_plot_values(r, *default)
                ax.plot(r, y_d, '--', lw=2, color='gray', label=default_label or '_nolegend_')
                ax.fill_between(r, y_d - yerr_d, y_d + yerr_d, color='gray', alpha=0.3)
                ymax = max(ymax, np.nanmax(y_d + yerr_d))
        for m in range(len(maplogs)):
            xi, poisson = data[row][m]
            y, yerr = _xi_plot_values(r, xi, poisson, plot_ratio, default if plot_ratio else None)
            label = str(labels[row][m]) if labels is not None else '_nolegend_'
            ax.plot(r, y, '-', lw=2, color=cmap(fracs[m]), label=label)
            ax.fill_between(r, y - yerr, y + yerr, color=cmap(fracs[m]), alpha=0.3)
            if not plot_ratio:
                ymax = max(ymax, np.nanmax(y + yerr))
        ax.set(xscale=xscale)
        ax.grid()
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize='small')
        ylab = (r'$\xi_{%s}/\xi_{%s,\rm ref}$' % (type_str, type_str)) if plot_ratio \
               else r'$r^2\xi_{%s}$ [$h^{-2}Mpc^2$]' % type_str
        if row_names is not None:
            ylab = f'{row_names[row]}\n{ylab}'
        ax.set_ylabel(ylab, fontsize='small' if row_names is not None else None)
    # y is shared across all rows, so one limit set covers them
    if plot_ratio:
        axes[0].set_ylim(0.7, 1.3)
    else:
        axes[0].set_ylim(0, ymax * 1.05)
    if ylim is not None:
        axes[0].set_ylim(ylim)
    lo, hi = axes[0].get_ylim()
    if yticks is not None:
        axes[0].set_yticks(yticks)
    elif plot_ratio:
        d = 0.2 if (hi - lo) / 2 > 0.2 else 0.1 if (hi - lo) / 2 > 0.1 else 0.05
        axes[0].set_yticks([1 - d, 1.0, 1 + d])
    axes[0].set_title(f'z = {redshift:.2f}')
    axes[-1].set_xlabel(r'r [$h^{-1}Mpc$]')

    if save:
        fig.savefig('../Images/compare_central_satellite_correlation_functions_n{:.2e}_'.format(abundance)
                    + str_identifier + _ratio_suffix(plot_ratio) + '.png',
                    bbox_inches='tight', transparent=True)
    plt.show()
    return fig, axes, {'curves': data, 'default': default}


def _map_halo_mass_frac_curves(gm_dict, maplog, halo_masses, edges, Mp_val,
                               abundance=None, BoxSize=None, redshift=0.2):
    """Per-mass-bin central and total MAP-mass fractions for one (gm_dict, maplog).

    ``central`` is the largest MAP "mass" (``mult * Mp``) in a halo divided by the
    halo mass; ``total`` is the sum over all the halo's MAPs divided by the halo
    mass. Returns ``(cen_mean, cen_std, tot_mean, tot_std)``, each an array over
    the ``len(edges) - 1`` mass bins (NaN where a bin has no matched halo).
    """
    # pid -> multiplicity at the timeslice nearest `redshift` (control =
    # 4*step + 3 selects that step's timeslice nodes; needs compute_pids=True).
    if 'pid' not in maplog:
        raise KeyError("maplog has no 'pid'; read it with read_maplog_dir(..., compute_pids=True)")
    step, _   = map_step_for_redshift(maplog, redshift)
    timeslice = maplog['control'] == step * 4 + 3
    pid2mult  = dict(zip(maplog['pid'][timeslice], maplog['mult'][timeslice]))

    nbin = len(edges) - 1
    idcs = np.digitize(halo_masses, edges)

    # gather each in-range halo's MAP masses (Msun) keyed by its mass bin
    per_halo = []  # (bin_index, masses, halo_mass)
    for gid, rec in gm_dict.items():
        b = idcs[gid]
        if 0 < b <= nbin:
            masses = np.array([pid2mult[mp] for mp in rec.map_pids], float) * Mp_val
            per_halo.append((b - 1, masses, halo_masses[gid]))

    # optional abundance cut: a single MAP-mass threshold (cf. make_HOD_plot).
    # When abundance is None the original code's threshold was disabled (==0).
    thresh = 0.0
    if abundance is not None:
        if BoxSize is None:
            raise ValueError("abundance matching requires BoxSize")
        pooled = (np.concatenate([m for _, m, _ in per_halo])
                  if per_halo else np.array([0.]))
        thresh = get_threshold(pooled, BoxSize, guess=0., abundance=abundance)[0]

    centrals = [[] for _ in range(nbin)]
    totals   = [[] for _ in range(nbin)]
    for b, masses, mh in per_halo:
        masses = masses[masses > thresh]
        if len(masses) > 0:
            centrals[b].append(masses.max() / mh)  # central = largest MAP
            totals[b].append(masses.sum() / mh)    # total   = all MAPs

    cen_mean = np.array([np.mean(c) if c else np.nan for c in centrals])
    cen_std  = np.array([np.std(c)  if c else np.nan for c in centrals])
    tot_mean = np.array([np.mean(t) if t else np.nan for t in totals])
    tot_std  = np.array([np.std(t)  if t else np.nan for t in totals])
    return cen_mean, cen_std, tot_mean, tot_std


def plot_map_halo_mass_frac(gm_tuples, Mp, basePath="/flare/Abacus/ajohnson/TNG300/TNG300-2/output", snapno=None,
                            redshift=0.2, labels=None, default=None, default_label='',
                            mass_min=1e11, mass_max=1e15, nbins=30,
                            abundance=None, BoxSize=None,
                            cmaps=('Blues_r', 'Greens_r', 'Purples_r', 'Oranges_r'),
                            clo=0., chi=0.7, panel_size=(7, 14 / 6.),
                            save=False, str_identifier=''):
    """Compare central/total MAP "mass" relative to parent halo mass across runs.

    Output analogue of ``utilities.compare_map_fractions`` and
    ``compare_map_correlation_functions``: a column of subplots (one per tuple)
    sharing both axes, with the curves of each tuple drawn in shades of a
    single-color colormap chosen per tuple from ``cmaps`` (sampled on
    ``[clo, chi]`` to avoid the near-white end), and an optional gray reference
    overplotted in every subplot. Returns ``(fig, axes)``.

    Each curve is a ``(gm_dict, maplog)`` pair -- the new-data-model inputs of
    ``make_HOD_plot``:

    ``gm_dict`` : ``{group_id: MapGalaxyRec}``
        Produced by ``make_map_tng_galaxy_dict_pos`` (keyed by the true TNG group
        id); ``rec.map_pids`` are the pids of the MAPs matched to that halo. This
        is the ``gal_map_dict`` of the original inline code.
    ``maplog`` : dict
        ``read_maplog_dir(..., compute_pids=True)`` output; its ``mult`` column at
        the timeslice nearest ``redshift`` supplies the per-MAP multiplicity.

    For every halo-mass bin two quantities are plotted in the curve's color:
    the **central** fraction ``<M_central_MAP / M_h>`` (largest MAP) as a solid
    line and the **total** fraction ``<sum M_MAP / M_h>`` as a dashed line, each
    with a +/-1 std band.

    Parameters
    ----------
    gm_tuples : sequence of tuple of (gm_dict, maplog)
        One tuple per subplot row; each tuple is a set of ``(gm_dict, maplog)``
        pairs to overplot.
    basePath, snapno :
        TNG group-catalog base path and snapshot; the dm ``GroupMassType`` of the
        full halo catalog is loaded once and indexed by the gm_dict group ids.
        ``snapno=None`` resolves it (and the maplog timeslice) from ``redshift``.
    redshift : float
        Redshift of the MAP timeslice / TNG snapshot (the gm_dicts must have been
        matched at it).
    Mp : float or astropy.units.Quantity
        Particle mass in Msun; MAP "mass" is ``mult * Mp``.
    labels : sequence of tuple of str, optional
        Same shape as ``gm_tuples``; legend label of each pair's (solid) curve.
    default : (gm_dict, maplog), optional
        Reference pair drawn as gray solid (central) / gray dashed (total) in
        every subplot; computed once and reused (the baseline everything is
        compared against, like the old ``idx == 0`` curve).
    default_label : str
        Legend label for the gray reference.
    mass_min, mass_max, nbins : float, float, int
        Log-spaced halo-mass binning (Msun) for the x-axis.
    abundance : float, optional
        If given, impose a shared MAP-mass threshold matching this number density
        (requires ``BoxSize``); if None, no cut (matching the original code).
    BoxSize : astropy.units.Quantity, optional
        Box size, required only when ``abundance`` is set.
    cmaps, clo, chi, panel_size, save, str_identifier :
        Same roles as in ``compare_map_fractions``.

    Returns
    -------
    (fig, axes) : the Figure and the 1D ndarray of Axes.
    """
    if snapno is None:
        tng_snapnos, tng_zs = get_available_tng_snapshots(basePath)
        snapno = int(tng_snapnos[np.argmin(np.abs(tng_zs - redshift))])
    dm_type     = il.snapshot.partTypeNum('dm')
    halo_masses = il.groupcat.loadHalos(basePath, snapno,
                                        fields=['GroupMassType'])[:, dm_type] * 1e10
    Mp_val      = getattr(Mp, 'value', Mp)

    edges = np.logspace(np.log10(mass_min), np.log10(mass_max), nbins + 1)
    bn    = edges[:-1] + np.diff(edges) / 2.0

    nrows = len(gm_tuples)
    if labels is not None:
        assert len(labels) == nrows, "labels must have one tuple per gm tuple (row)"
        for row, (pairs, labs) in enumerate(zip(gm_tuples, labels)):
            assert len(labs) == len(pairs), \
                "labels[{}] must match the number of pairs in row {}".format(row, row)

    fig, axes = plt.subplots(nrows, 1, sharex=True, sharey=True, squeeze=False,
                             figsize=(panel_size[0], panel_size[1] * nrows))
    axes = axes[:, 0]
    fig.subplots_adjust(hspace=0)

    # gray reference, computed once and reused in every subplot
    default_curves = None
    if default is not None:
        gm_d, ml_d = default
        default_curves = _map_halo_mass_frac_curves(
            gm_d, ml_d, halo_masses, edges, Mp_val,
            abundance=abundance, BoxSize=BoxSize, redshift=redshift)

    for row, pairs in enumerate(gm_tuples):
        ax    = axes[row]
        cmap  = colormaps[cmaps[row % len(cmaps)]]
        n     = len(pairs)
        # one shade per pair, held constant; matches compare_map_fractions
        fracs = clo + (chi - clo) * np.linspace(0, 1, max(n, 1))

        if default_curves is not None:
            cen_m, cen_s, tot_m, tot_s = default_curves
            ax.plot(bn, cen_m, '-', lw=2, color='gray', label=default_label)
            ax.fill_between(bn, cen_m - cen_s, cen_m + cen_s, color='gray', alpha=0.15)
            ax.plot(bn, tot_m, '--', lw=2, color='gray')
            ax.fill_between(bn, tot_m - tot_s, tot_m + tot_s, color='gray', alpha=0.15)

        for m, (gm_dict, maplog) in enumerate(pairs):
            cen_m, cen_s, tot_m, tot_s = _map_halo_mass_frac_curves(
                gm_dict, maplog, halo_masses, edges, Mp_val,
                abundance=abundance, BoxSize=BoxSize, redshift=redshift)
            color = cmap(fracs[m])
            label = str(labels[row][m]) if labels is not None else ''
            ax.plot(bn, cen_m, '-', lw=2, color=color, label=label)
            ax.fill_between(bn, cen_m - cen_s, cen_m + cen_s, color=color, alpha=0.12)
            ax.plot(bn, tot_m, '--', lw=2, color=color)
            ax.fill_between(bn, tot_m - tot_s, tot_m + tot_s, color=color, alpha=0.12)

        ax.grid()
        ax.set(xscale='log', yscale='log',
               ylabel=r'$\langle M_{MAP}/M_h \rangle$')
        if labels is not None or default_curves is not None:
            ax.legend(fontsize='small')

    axes[0].set_title(r'MAP "mass" / parent halo mass')
    axes[-1].set_xlabel(r'$M_h\;\;[h^{-1}M_{\odot}]$')

    if save:
        ids = ''
        if abundance:
            ids += f'_n={abundance:.2e}'
        elif len(str_identifier)>0:
            ids += "_"+str_identifier
    
        fig.savefig(f'Images/map_halo_mass_frac' + ids + '.png',
                    bbox_inches='tight')
    plt.show()
    return fig, axes

