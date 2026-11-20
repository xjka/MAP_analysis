"""r_t: the radius of the local minimum of r^2 xi_gm(r), the MAP x dark-matter cross-correlation, that separates the
one-halo term from the two-halo term.

MAPs (one flat catalogue from ``population_stats.map_catalog``) are binned in their own multiplicity (log-spaced),
optionally split again inside each multiplicity bin by any per-MAP quantity (environment density, dispersion,
accretion rate, ...), and r^2 xi_gm is measured in every cell against a DM subsample (``population_stats.dm_subsample``).
The minimum is the local minimum of the (lightly smoothed) curve nearest ``r_init`` = 1 Mpc/h in log r, refined
with a parabola; errors on r_t come from a spatial jackknife of the whole measurement (see ``find_rt``)::

    import transition_radius as tr
    mult_edges = tr.mult_edges(cat, n=8)                 # or None: one bin holding every MAP
    res = tr.measure_rt(cat, dm_pos, mult_edges)
    tr.plot_xi_rt(res); tr.plot_rt(res)
    res['table']                                         # one row per (multiplicity bin, split) cell

``split=(values, n_or_edges)`` adds the second segmentation: an int gives quantile groups of ``values`` computed
separately inside each multiplicity bin (so each split compares like with like at fixed multiplicity), an array gives
fixed edges shared by every bin. ``split=None`` turns it off. ``mult_edges=None`` turns the multiplicity binning off.
"""
import numpy as np
import matplotlib.pyplot as plt
from pycorr import BoxSubsampler, TwoPointCorrelationFunction
from scipy.signal import savgol_filter

try:
    import pandas as pd
except ImportError:  # the table is then a list of dicts
    pd = None

MAP_FORMATION_MULT = 20
SPLIT_STYLES = ['-', '--', ':', '-.']


# ======================================================================================================
# binning
# ======================================================================================================

MASS_KINDS = ('own', 'subtree')


def bin_mass(cat, mass='own'):
    """(N,) the multiplicity the objects are binned on. 'own': each object's own multiplicity. 'subtree': the total
    multiplicity of the object's immediate group -- itself plus everything nested under it (its satellites, theirs,
    ...; ``population_stats`` ``subtree_mass``, built from the immediate-host links). For a central this is its group
    mass; for a satellite, itself + its own sub-satellites."""
    if mass == 'own':
        return cat['mass']
    if mass == 'subtree':
        if 'subtree_mass' not in cat:
            raise KeyError(f"{cat.get('name', '')}: no subtree_mass; rebuild the catalogue with the current "
                           "population_stats (map_catalog / hbt_catalog)")
        return cat['subtree_mass']
    raise ValueError(f'mass must be one of {MASS_KINDS}')


def mult_edges(cat, n=8, lo=MAP_FORMATION_MULT, hi=None, population='all', mass='own'):
    """``n`` log-spaced multiplicity bins [lo, hi) of the MAPs in ``cat`` (``hi=None``: just above the largest MAP of
    the population), on ``bin_mass(cat, mass)``. The top bins are sparse: ``measure_rt`` skips cells with fewer than
    ``min_n`` MAPs."""
    m = bin_mass(cat, mass)[_population_mask(cat, population)]
    hi = m.max() * (1 + 1e-9) if hi is None else hi
    return np.logspace(np.log10(lo), np.log10(hi), n + 1)


def _population_mask(cat, population):
    if population == 'all':
        return np.ones(len(cat['mass']), bool)
    if population == 'central':
        return cat['is_cen'].copy()
    if population == 'satellite':
        return ~cat['is_cen']
    raise ValueError("population must be 'all', 'central' or 'satellite'")


STATUS_INFALLING, STATUS_ORBITING = 1, 2   # group_finding scan statuses


def _sat_class_mask(cat, sat_class):
    """(N,) rows of satellite class ``sat_class`` (None: all rows)."""
    if sat_class is None:
        return np.ones(len(cat['mass']), bool)
    if sat_class in ('orbiting', 'infalling'):
        if 'status' not in cat:
            raise ValueError(f"{cat.get('name', '')}: sat_class={sat_class!r} needs MAP scan statuses")
        return cat['status'] == (STATUS_ORBITING if sat_class == 'orbiting' else STATUS_INFALLING)
    if sat_class in ('resolved', 'orphan'):
        if 'nbound' not in cat:
            raise ValueError(f"{cat.get('name', '')}: sat_class={sat_class!r} needs HBT Nbound")
        return (cat['nbound'] > 0) if sat_class == 'resolved' else (cat['nbound'] == 0)
    raise ValueError("sat_class must be None, 'orbiting', 'infalling', 'resolved' or 'orphan'")


def _split_edges(v, split):
    """Edges of the second segmentation for the values ``v`` of one multiplicity bin."""
    if np.ndim(split) == 0:
        e = np.nanquantile(v, np.linspace(0, 1, int(split) + 1))
        e[-1] = np.nextafter(e[-1], np.inf)   # [lo, hi): keep the largest value
        return e
    return np.asarray(split, float)


# ======================================================================================================
# the minimum
# ======================================================================================================

def smooth_curve(y, window=5):
    """Savitzky-Golay (quadratic) smoothing of a curve sampled on a uniform log-r grid; ``window`` <= 2: none."""
    y = np.asarray(y, float)
    if window is None or window <= 2 or len(y) < window:
        return y.copy()
    return savgol_filter(y, window | 1, 2, mode='interp')


def find_rt(r, y, r_init=1.0, rmin=0.1, rmax=10., window=5, mode='nearest'):
    """The local minimum of ``y(r)`` (r^2 xi) inside (rmin, rmax), on log-spaced ``r``.

    The curve is smoothed (``smooth_curve``, ``window`` bins) and its interior discrete local minima found;
    ``mode='nearest'`` takes the one closest to ``r_init`` in log r, ``mode='descent'`` walks downhill from the bin
    nearest ``r_init`` (and fails if that walk reaches an edge, e.g. when ``r_init`` sits on the inner flank of a
    one-halo bump). The bin is then refined by the vertex of a parabola in log r through it and its two neighbours
    on the smoothed curve. Returns ``(r_t, y_t, y_smooth)``; r_t, y_t are NaN when there is no interior minimum."""
    r, y = np.asarray(r, float), np.asarray(y, float)
    inr = (r >= rmin) & (r <= rmax) & np.isfinite(y)
    nan = (np.nan, np.nan, np.full_like(y, np.nan))
    if inr.sum() < 5:
        return nan
    x, ys = np.log10(r[inr]), smooth_curve(y[inr], window)
    ysm = np.full_like(y, np.nan)
    ysm[inr] = ys
    x0 = np.log10(r_init)
    if mode == 'descent':
        i = int(np.argmin(np.abs(x - x0)))
        while 0 < i < len(ys) - 1:
            j = i - 1 if ys[i - 1] < ys[i + 1] else i + 1
            if ys[j] >= ys[i]:
                break
            i = j
        if i in (0, len(ys) - 1):
            return np.nan, np.nan, ysm
    elif mode == 'nearest':
        mins = np.flatnonzero((ys[1:-1] < ys[:-2]) & (ys[1:-1] <= ys[2:])) + 1
        if not len(mins):
            return np.nan, np.nan, ysm
        i = int(mins[np.argmin(np.abs(x[mins] - x0))])
    else:
        raise ValueError("mode must be 'nearest' or 'descent'")
    a, b, c = np.polyfit(x[i - 1:i + 2], ys[i - 1:i + 2], 2)
    xt = np.clip(-b / (2 * a), x[i - 1], x[i + 1]) if a > 0 else x[i]
    return 10 ** xt, float(np.polyval([a, b, c], xt)), ysm


def _jackknife_rt(est, r, **kw):
    """r_t of every delete-one jackknife realization of ``est``; returns (mean, jackknife sigma, fraction found)."""
    n = est.nrealizations
    rts = np.array([find_rt(r, r ** 2 * est.realization(ii, correction=None).corr, **kw)[0] for ii in range(n)])
    ok = np.isfinite(rts)
    if ok.sum() < 3:
        return np.nan, np.nan, ok.mean()
    m = rts[ok].mean()
    return m, float(np.sqrt((ok.sum() - 1) / ok.sum() * np.sum((rts[ok] - m) ** 2))), ok.mean()


# ======================================================================================================
# measurement
# ======================================================================================================

def _xi_cross(p, dm_pos, r_edges, box, nthreads, dm_samples=None, subsampler=None):
    """xi(p x dm_pos) (DM or satellites), natural estimator with analytic randoms in the periodic box. With a ``subsampler``
    (pycorr ``BoxSubsampler``) the estimator carries the jackknife realizations."""
    p = np.mod(p, box)
    kw = {}
    if subsampler is not None:
        kw = dict(data_samples1=subsampler.label(p.T, position_type='xyz'), data_samples2=dm_samples)
    return TwoPointCorrelationFunction('s', r_edges, data_positions1=p, data_positions2=dm_pos, position_type='pos',
                                      estimator='natural', boxsize=box, engine='corrfunc', nthreads=nthreads,
                                      los='z', **kw)


def measure_rt(cat, dm_pos, mult_edges=None, split=None, split_label='split', population='all', min_mult=None,
               rmin=0.1, rmax=10., nbins=30, r_init=1.0, window=5, mode='nearest', min_n=500, n_jk=0,
               nthreads=32, partner='dm', min_n_sat=200, mass='own', sat_class=None):
    """r^2 xi and r_t in every (multiplicity bin, split) cell of the objects (MAPs or HBT subhaloes) of ``cat``.

    ``partner``: what the cell's objects are cross-correlated with. 'dm' (default): the DM particles ``dm_pos``
    (xi_gm). 'satellites': the satellites of the cell's hosts -- every satellite whose TOP host is one of the cell's
    centrals (catalogue ``row`` / ``top_row``), so the one-halo term is the hosts' own satellite profile and the
    two-halo term the satellites of other hosts in the same cell. Then ``population`` must be 'central', ``dm_pos``
    is ignored (pass None), multiplicity is the host's own, and cells whose hosts have fewer than ``min_n_sat``
    satellites in all are skipped. ``min_mult`` then cuts hosts and satellites alike.

    ``sat_class`` (partner='satellites' only): None = every satellite; 'orbiting' or 'infalling' = only MAP
    satellites with that scan status (``gf.STATUS_ORBITING`` / ``STATUS_INFALLING``); 'resolved' / 'orphan' for HBT
    (``Nbound > 0`` / ``== 0``).

    ``mass``: what the bins are in (``bin_mass``): 'own' multiplicity, or 'subtree', the object's total immediate
    group multiplicity (itself + everything nested under it); ``mult_median`` is then the median of that.
    ``min_mult`` always cuts on each object's OWN multiplicity.

    ``mult_edges``: multiplicity bin edges (e.g. ``mult_edges(cat, mass=...)``, same ``mass``); None = one bin holding every MAP of the
    population (with ``min_mult``, those at or above it). ``split``: None, or ``(values, n_or_edges)`` with ``values``
    (N,) aligned with the catalogue rows -- an int is that many quantile groups per multiplicity bin, an array is fixed
    edges (NaN values fall in no group). ``population``: 'all', 'central' or 'satellite'. r bins: ``nbins``
    log-spaced in [rmin, rmax] Mpc/h. ``r_init``, ``window``, ``mode``: see ``find_rt``. Cells with fewer than
    ``min_n`` MAPs are skipped.

    Errors: ``n_jk`` (a cube, e.g. 27 or 64) spatial jackknife sub-boxes, MAPs and DM both labelled; 0 (default) = none.
    The jackknife is much slower than the plain count (every sub-box pair is counted). The
    pair-count (Poisson) error is ~1e-3 of r^2 xi and far below the sample variance, so it is not used.

    Returns dict(r, r_edges, cells, table, ...): ``cells`` is a list of dicts (one per measured cell) holding the
    curve (``xi``, ``y`` = r^2 xi, ``y_err`` jackknife, ``y_smooth``) and r_t; ``table`` is the same without the
    arrays, as a DataFrame."""
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    box = float(cat['box'])
    m_own = cat['mass']
    m = bin_mass(cat, mass)
    if partner not in ('dm', 'satellites'):
        raise ValueError("partner must be 'dm' or 'satellites'")
    if partner == 'satellites' and population != 'central':
        raise ValueError("partner='satellites' measures hosts: population must be 'central'")
    sel = _population_mask(cat, population)
    if min_mult is not None:
        sel &= m_own >= min_mult
    if partner == 'satellites':
        sat = ~cat['is_cen'] & (m_own >= min_mult if min_mult is not None else True)
        sat &= _sat_class_mask(cat, sat_class)
        sat_top, sat_pos = cat['top_row'][sat], np.mod(cat['pos'][sat], box)
    if mult_edges is None:
        mult_edges = np.array([m[sel].min(), np.nextafter(m[sel].max(), np.inf)])
    mult_edges = np.asarray(mult_edges, float)
    if split is not None:
        split_vals = np.asarray(split[0], float)
        if len(split_vals) != len(m):
            raise ValueError('split values must have one entry per catalogue row')
    subsampler = dm_samples = None
    if partner == 'dm':
        dm_pos = np.mod(np.asarray(dm_pos, float), box)
    if n_jk:
        subsampler = BoxSubsampler(boxsize=box, boxcenter=box / 2, nsamples=n_jk)
        if partner == 'dm':
            dm_samples = subsampler.label(dm_pos.T, position_type='xyz')
    kw = dict(r_init=r_init, rmin=rmin, rmax=rmax, window=window, mode=mode)
    cells = []
    for i in range(len(mult_edges) - 1):
        in_m = sel & (m >= mult_edges[i]) & (m < mult_edges[i + 1])
        if split is None:
            groups = [(None, None, in_m)]
        else:
            se = _split_edges(split_vals[in_m], split[1])
            groups = [(se[j], se[j + 1], in_m & (split_vals >= se[j]) & (split_vals < se[j + 1]))
                      for j in range(len(se) - 1)]
        for j, (s_lo, s_hi, mask) in enumerate(groups):
            n = int(mask.sum())
            cell = dict(i_mult=i, i_split=j, mult_lo=mult_edges[i], mult_hi=mult_edges[i + 1], split_lo=s_lo,
                        split_hi=s_hi, n=n, mult_median=float(np.median(m[mask])) if n else np.nan)
            if n < min_n:
                print(f'mult [{mult_edges[i]:.3g}, {mult_edges[i + 1]:.3g})'
                      + (f' {split_label} [{s_lo:.3g}, {s_hi:.3g})' if split is not None else '')
                      + f': {n} objects < min_n={min_n}, skipped')
                continue
            if partner == 'dm':
                p2, s2 = dm_pos, dm_samples
            else:
                ms = np.isin(sat_top, cat['row'][mask])
                p2 = sat_pos[ms]
                s2 = subsampler.label(p2.T, position_type='xyz') if n_jk else None
                cell['n_sat'] = int(ms.sum())
                if ms.sum() < min_n_sat:
                    print(f'mult [{mult_edges[i]:.3g}, {mult_edges[i + 1]:.3g})'
                          + (f' {split_label} [{s_lo:.3g}, {s_hi:.3g})' if split is not None else '')
                          + f': {n} hosts with {ms.sum()} satellites < min_n_sat={min_n_sat}, skipped')
                    continue
            est = _xi_cross(cat['pos'][mask], p2, r_edges, box, nthreads, s2, subsampler)
            xi = est.corr
            y = r ** 2 * xi
            rt, yt, ysm = find_rt(r, y, **kw)
            cell.update(r_t=rt, y_t=yt)
            if n_jk:
                cell['r_t_err'], cell['f_found'] = _jackknife_rt(est, r, **kw)[1:]
                ye = r ** 2 * np.sqrt(np.diag(est.cov()))
            else:
                ye = np.full_like(y, np.nan)
            cell.update(xi=xi, y=y, y_err=ye, y_smooth=ysm)
            cells.append(cell)
    arrays = ('xi', 'y', 'y_err', 'y_smooth')
    rows = [{k: v for k, v in c.items() if k not in arrays} for c in cells]
    table = pd.DataFrame(rows) if pd is not None else rows
    return dict(r=r, r_edges=r_edges, cells=cells, table=table, mult_edges=mult_edges, split=split is not None,
                split_label=split_label, population=population, z=cat['z'], r_init=r_init, rmin=rmin, rmax=rmax,
                n_jk=n_jk, partner=partner, name=cat.get('name', ''), mass=mass, sat_class=sat_class)


# ======================================================================================================
# plots
# ======================================================================================================

def _mass_label(res):
    return ('immediate-group multiplicity (self + nested)' if res.get('mass') == 'subtree'
            else 'own multiplicity')


def _mult_label(lo, hi):
    return rf'$M\in[{lo:.0f},{hi:.0f})$'


def _xi_sym(res):
    return r'\xi_{\rm cs}' if res.get('partner') == 'satellites' else r'\xi_{gm}'


def _partner_text(res):
    if res.get('partner') == 'satellites':
        sc = res.get('sat_class')
        return f"hosts x their {sc + ' ' if sc else ''}satellites"
    return f"{res['population']} x DM"


def _split_text(c, res):
    return f"{res['split_label']} [{c['split_lo']:.3g}, {c['split_hi']:.3g})"


def plot_xi_rt(res, logy=True):
    """Left: r^2 xi_gm per cell (points with jackknife errors; line = the smoothed curve the minimum is found on;
    colour: multiplicity bin; line style: split), dots at r_t. Right: the smoothed curve divided by its value at r_t,
    so the location of the minimum can be compared across bins of very different amplitude."""
    nb = len(res['mult_edges']) - 1
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, max(nb, 1)))
    r = res['r']
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for c in res['cells']:
        col, ls = cols[c['i_mult']], SPLIT_STYLES[c['i_split'] % len(SPLIT_STYLES)]
        lab = (_mult_label(c['mult_lo'], c['mult_hi']) + f" ({c['n']}" + (f", {c['n_sat']} sat" if 'n_sat' in c else '')
               + ')') if c['i_split'] == 0 else None
        axs[0].errorbar(r, c['y'], c['y_err'], color=col, ls='none', marker='.', ms=3, lw=0.8)
        axs[0].plot(r, c['y_smooth'], color=col, ls=ls, lw=1.2, label=lab)
        if np.isfinite(c['r_t']):
            axs[0].plot(c['r_t'], c['y_t'], 'o', color=col, mec='k', ms=6, zorder=5)
            axs[1].plot(r, c['y_smooth'] / c['y_t'], color=col, ls=ls, lw=1.2)
            axs[1].axvline(c['r_t'], color=col, ls=ls, lw=0.6, alpha=0.7)
    if res['split']:
        n_s = max(c['i_split'] for c in res['cells']) + 1
        axs[1].legend(handles=[plt.Line2D([], [], color='k', ls=SPLIT_STYLES[j % len(SPLIT_STYLES)],
                                          label=f"{res['split_label']} group {j}") for j in range(n_s)], fontsize=8)
    xs = _xi_sym(res)
    axs[0].set(ylabel=rf'$r^2{xs}(r)$ [$h^{{-2}}$Mpc$^2$]', yscale='log' if logy else 'linear')
    axs[1].set(ylabel=rf'$r^2{xs}\,/\,r_t^2{xs}(r_t)$', ylim=(0.5, 3))
    axs[1].axhline(1, color='gray', ls=':')
    for ax in axs:
        ax.axvline(res['r_init'], color='gray', ls='--', lw=0.8)
        ax.set(xscale='log', xlabel=r'$r$ [$h^{-1}$Mpc]', xlim=(res['rmin'], res['rmax']))
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"z = {res['z']:.2f}, {res.get('name', '')} {_partner_text(res)}: dots = $r_t$ (grey dashed = $r_{{\\rm init}}$)")
    fig.tight_layout()
    return fig


def plot_rt(res, ax=None, x='median', ref_radius=None, label=None, color=None):
    """r_t vs multiplicity: one point per cell at the bin's median multiplicity (``x='median'``) or geometric centre
    (``'centre'``); horizontal bar = bin extent, vertical bar = jackknife sigma (when ``n_jk`` > 0). One series per
    split group. ``ref_radius``: optional callable mult -> radius [Mpc/h] (e.g. a multiple of ``gf.halo_radius``)
    drawn for scale. Pass ``ax`` (and ``label`` / ``color``) to overlay several results."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
    else:
        fig = ax.figure
    n_s = max((c['i_split'] for c in res['cells']), default=0) + 1
    scols = [color or 'k'] if n_s == 1 else plt.cm.plasma(np.linspace(0.05, 0.85, n_s))
    for j in range(n_s):
        cs = [c for c in res['cells'] if c['i_split'] == j]
        if not cs:
            continue
        xm = np.array([c['mult_median'] if x == 'median' else np.sqrt(c['mult_lo'] * c['mult_hi']) for c in cs])
        lo, hi = np.array([c['mult_lo'] for c in cs]), np.array([c['mult_hi'] for c in cs])
        rt = np.array([c['r_t'] for c in cs])
        yerr = np.array([c.get('r_t_err', np.nan) for c in cs])
        lab = label if n_s == 1 else (f'{label}: ' if label else '') + f"{res['split_label']} group {j}"
        ax.errorbar(xm, rt, yerr=yerr, xerr=[xm - lo, hi - xm], fmt='o', color=scols[j], capsize=2, label=lab,
                    ms=5, lw=1)
    if ref_radius is not None:
        mm = np.logspace(np.log10(res['mult_edges'][0]), np.log10(res['mult_edges'][-1]), 100)
        ax.plot(mm, ref_radius(mm), color='gray', ls=':', label='reference radius')
    ax.set(xscale='log', yscale='log', xlabel=_mass_label(res), ylabel=r'$r_t$ [$h^{-1}$Mpc]',
           title=f"z = {res['z']:.2f}")
    ax.grid(alpha=0.3, which='both')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_rt_rhost(results, r_host, mult_lo=MAP_FORMATION_MULT, mult_hi=None, r_host_label=r'$R_{\rm host}(M)$',
                  title=None):
    """Two panels for ``results`` = {label: ``measure_rt`` result}. Left: r_t vs multiplicity (``plot_rt``) with
    ``r_host`` (callable mult -> radius [Mpc/h], e.g. the group finder's ``gf.halo_radius``) as a grey dashed line.
    Right: r_t / r_host at each cell's median multiplicity (jackknife errors scaled the same way when present)."""
    fig, (ax_rt, ax_ratio) = plt.subplots(1, 2, figsize=(13, 4.5))
    for ci, (lab, res) in enumerate(results.items()):
        plot_rt(res, ax=ax_rt, label=lab, color=f'C{ci}')
        cs = res['cells']
        mm = np.array([c['mult_median'] for c in cs])
        rh = r_host(mm)
        err = np.array([c.get('r_t_err', np.nan) for c in cs]) / rh
        ax_ratio.errorbar(mm, np.array([c['r_t'] for c in cs]) / rh, yerr=err, fmt='o', color=f'C{ci}', capsize=2,
                          ms=5, label=lab)
    if mult_hi is None:
        mult_hi = max(res['mult_edges'][-1] for res in results.values())
    m = np.logspace(np.log10(mult_lo), np.log10(mult_hi), 100)
    ax_rt.plot(m, r_host(m), color='gray', ls='--', label=r_host_label)
    ax_rt.legend(fontsize=8)
    ax_ratio.axhline(1, color='gray', ls='--')
    zs = sorted({round(res['z'], 3) for res in results.values()})
    zt = f'z = {zs[0]:.2f}' if len(zs) == 1 else 'z = ' + ', '.join(f'{z:.2f}' for z in zs)
    ax_rt.set_title(zt)
    ax_ratio.set(xscale='log', yscale='log', xlabel=_mass_label(next(iter(results.values()))) + ' (bin median)',
                 ylabel=r'$r_t\,/\,$' + r_host_label, title=zt)
    ax_ratio.grid(alpha=0.3, which='both')
    ax_ratio.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
