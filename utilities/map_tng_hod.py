"""MAP -> TNG halo association and MAP vs TNG halo occupation distributions (HODs).

Meant to be imported from a notebook (``Paper.ipynb``) or a tuning script.

1. ``load_tng_halos(basePath, snapno, radius='Group_R_TopHat200')`` -- TNG FoF
   halos (positions, peculiar velocities, masses, a catalog radius). The
   catalogs have no R90; ``Group_R_TopHat200`` is the closest available radius
   (median R90 / R_TopHat200 = 0.93-1.15 in TNG300-2/-3).
2. ``match_maps_to_tng_halos(maplog, halos)`` -- each MAP goes to the halo with
   the smallest periodic ``|dx| / R_halo``; if the second-best halo is within
   ``tie_tol`` (5%) of the best ratio, the MAP goes to whichever of the two it
   is more bound to (smaller ``|dv| / v_esc``, ``v_esc^2 = 2 G M_DM / r``).
3. ``compute_tng_hod(halos, ...)`` -- TNG galaxy HOD (stellar-mass abundance cut).
   ``map_tng_hod(match, ...)`` -- MAP HOD (multiplicity abundance cut) on the
   same halos, the TNG HOD, their ratio, and the flattened ratio vector for a
   tuning loss; optionally the HOD figure and the ratio figure.

Units: positions/radii comoving Mpc/h, masses Msun/h, velocities peculiar km/s.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import illustris_python as il

from match_maps_to_tng import _nearest_scaled, load_tng_subhalo_masses, _top_n
from astropy import units as u
from utilities import (map_step_for_redshift, apply_zspace_poles, rel_vel_healpix_to_vector,
                       resolve_save, save_figure)

G_KPC = 4.30091727e-6          # G in kpc (km/s)^2 / Msun
_GROUP_RADII = ('Group_R_Crit200', 'Group_R_Mean200', 'Group_R_TopHat200', 'Group_R_Crit500')
_HALO_MASSES = {'m200c': 'Group_M_Crit200', 'm200m': 'Group_M_Mean200',
                'mtophat': 'Group_M_TopHat200', 'm500c': 'Group_M_Crit500', 'mfof': 'GroupMass'}


# --------------------------------------------------------------------------- #
# TNG halos
# --------------------------------------------------------------------------- #
def load_tng_halos(basePath, snapno, radius='Group_R_TopHat200'):
    """TNG FoF halos for MAP matching and HODs.

    ``radius`` picks ``R`` (Mpc/h, comoving), the match-metric radius, from the
    catalog: ``Group_R_TopHat200`` (default; closest to the R90 of the DM
    members), ``Group_R_Crit200``, ``Group_R_Mean200`` or ``Group_R_Crit500``.
    These are 0 for some small groups (no spherical-overdensity solution),
    which then can't be matched. Returns a dict with ``pos`` (Mpc/h), ``vel`` (peculiar km/s,
    ``GroupVel / a``), ``mdm`` (FoF DM mass), the masses ``m200c``, ``m200m``,
    ``mtophat``, ``m500c``, ``mfof`` (Msun/h), ``first_sub``, ``R``,
    ``radius``, ``BoxSize``, ``redshift``, ``a``, ``label``, ``basePath``,
    ``snapno``.
    """
    hdr = il.groupcat.loadHeader(basePath, snapno)
    a = hdr['Time']
    fields = ['GroupPos', 'GroupVel', 'GroupMassType', 'GroupFirstSub'] + list(_HALO_MASSES.values())
    if radius not in _GROUP_RADII:
        raise ValueError(f'radius must be one of {_GROUP_RADII}, not {radius!r}')
    grp = il.groupcat.loadHalos(basePath, snapno, fields=fields + [radius])
    R = grp[radius] / 1e3
    run = [p for p in Path(basePath).parts if p.startswith('TNG')]
    halos = dict(pos=grp['GroupPos'] / 1e3, vel=grp['GroupVel'] / a,
                 mdm=grp['GroupMassType'][:, il.snapshot.partTypeNum('dm')] * 1e10,
                 first_sub=grp['GroupFirstSub'], R=np.asarray(R, dtype=np.float64),
                 radius=radius, BoxSize=hdr['BoxSize'] / 1e3, redshift=hdr['Redshift'], a=a,
                 label=run[-1] if run else 'TNG', basePath=str(basePath), snapno=int(snapno))
    for k, f in _HALO_MASSES.items():
        halos[k] = grp[f] * 1e10
    return halos


# --------------------------------------------------------------------------- #
# MAP -> halo association
# --------------------------------------------------------------------------- #
def _boundness(mpos, mvel, hpos, hvel, mdm, BoxSize, a):
    """``|v_MAP - v_halo| / v_esc`` with ``v_esc^2 = 2 G M_DM / r`` (r physical; smaller = more bound)."""
    dx = mpos - hpos
    dx -= BoxSize * np.round(dx / BoxSize)
    r = a * 1e3 * np.linalg.norm(dx, axis=1)                    # physical kpc/h
    vesc = np.sqrt(2 * G_KPC * mdm / np.maximum(r, 1e-6))       # h cancels: km/s
    return np.linalg.norm(mvel - hvel, axis=1) / vesc


def match_maps_to_tng_halos(maplog, halos, redshift=None, tie_tol=0.05, max_ratio=np.inf,
                            bucket_ratio=1.25, k=8, verbose=True):
    """Assign every MAP of one timeslice to a TNG halo (many MAPs per halo allowed).

    Each MAP goes to the halo with the smallest periodic ``|dx| / R_halo``
    (``halos['R']``). If the second-smallest ratio is within
    ``tie_tol`` of the smallest (``r2 <= (1 + tie_tol) r1``), the MAP instead
    goes to whichever of the two it is more bound to: the smaller
    ``|v_MAP - v_halo| / v_esc``, with ``v_esc = sqrt(2 G M_DM / r)``, ``M_DM``
    the halo's FoF DM mass and ``r`` the MAP's physical distance from the halo
    centre. MAPs whose best ratio exceeds ``max_ratio`` are left unassigned
    (default: no limit). Halos with ``R <= 0`` are never used. MAP positions
    (box centred on 0) are shifted by ``BoxSize / 2`` into TNG's frame.

    ``maplog``: ``read_maplog_dir`` dict, taken at the timeslice nearest
    ``redshift`` (default: the TNG snapshot's); ``halos``: ``load_tng_halos``.
    Returns a dict with, per MAP, ``map_index`` (row in the ``maplog``
    arrays), ``map_mult``, ``map_pos``, ``map_vel``,
    ``map_halo`` (index into the halo arrays, -1 if unassigned), ``map_ratio``,
    ``map_tie`` (a binding tie-break was applied), ``map_second`` (it chose the
    second-closest halo), ``map_central`` (highest-multiplicity MAP of its
    halo); and ``halo_central`` (MAP index per halo, -1), ``halos``, ``step``,
    ``redshift``, ``Mp``, ``BoxSize``, ``tie_tol``.
    """
    BoxSize = float(maplog['header']['BoxSize'])
    if not np.isclose(BoxSize, halos['BoxSize']):
        raise ValueError(f"MAP box {BoxSize} != {halos['label']} box {halos['BoxSize']} Mpc/h")
    Mp = float(maplog['header']['ParticleMassHMsun'])
    step, z = map_step_for_redshift(maplog, halos['redshift'] if redshift is None else redshift)
    sel = maplog['control'] == 4 * step + 3
    mult = np.asarray(maplog['mult'][sel])
    mpos = (np.asarray(maplog['pos'][sel], dtype=float) + 0.5 * BoxSize) % BoxSize
    mvel = np.asarray(maplog['vel'][sel], dtype=float)

    ok = np.nonzero(halos['R'] > 0)[0]
    j, r = _nearest_scaled(mpos, halos['pos'][ok] % BoxSize, halos['R'][ok], BoxSize, 2, k=k,
                          bucket_ratio=bucket_ratio)
    j = np.where(j >= 0, ok[np.maximum(j, 0)], -1)
    tie = (j[:, 1] >= 0) & (r[:, 1] <= (1 + tie_tol) * r[:, 0])
    second = np.zeros(mult.size, dtype=bool)
    if tie.any():
        t = np.nonzero(tie)[0]
        b = [_boundness(mpos[t], mvel[t], halos['pos'][j[t, c]], halos['vel'][j[t, c]],
                        halos['mdm'][j[t, c]], BoxSize, halos['a']) for c in (0, 1)]
        second[t] = b[1] < b[0]
    pick = second.astype(np.int64)
    rows = np.arange(mult.size)
    map_halo, map_ratio = j[rows, pick], r[rows, pick]
    map_halo[map_ratio > max_ratio] = -1

    # central = most massive MAP of each halo
    halo_central = np.full(halos['R'].size, -1, dtype=np.int64)
    a = np.nonzero(map_halo >= 0)[0]
    o = a[np.lexsort((-mult[a], map_halo[a]))]
    h, first = np.unique(map_halo[o], return_index=True)
    halo_central[h] = o[first]
    central = np.zeros(mult.size, dtype=bool)
    central[o[first]] = True

    if verbose:
        n = mult.size
        print(f"{halos['label']} halos ({halos['radius']}), MAP step {step} (z={z:.3f}): "
              f"{n} MAPs -> {h.size} of {halos['R'].size} halos; "
              f"{np.count_nonzero(map_halo < 0)} unassigned")
        print(f'  ties within {tie_tol:.0%}: {tie.sum()} ({tie.mean():.1%}), '
              f'{second.sum()} sent to the second-closest halo; '
              f'median dx/R = {np.median(map_ratio):.2f}, '
              f'dx/R < 1 for {np.mean(map_ratio < 1):.1%}')
    return dict(map_index=np.nonzero(sel)[0],
                map_mult=mult, map_pos=mpos, map_vel=mvel, map_halo=map_halo, map_ratio=map_ratio,
                map_tie=tie, map_second=second, map_central=central, halo_central=halo_central,
                halos=halos, step=step, redshift=z, Mp=Mp, BoxSize=BoxSize, tie_tol=tie_tol)


# --------------------------------------------------------------------------- #
# HODs
# --------------------------------------------------------------------------- #
DEFAULT_HOD_EDGES = np.arange(10.5, 15.01, 0.25)     # log10 halo mass [Msun/h]


def _hod(hmass, host, central, edges):
    """Mean central / satellite / total counts per halo-mass bin.

    ``hmass``: every halo's mass; ``host``/``central``: host halo index and
    central flag of each selected galaxy.

    Also the second factorial moments ``sat_nn1`` = <N_sat(N_sat-1)> and
    ``tot_nn1`` = <N(N-1)> (N = centrals + satellites) per bin, averaged over
    all halos in the bin including empty ones; ``<c>_nn1 / <c>**2`` is 1 for
    Poisson-distributed counts (see ``plot_occupation_poisson``).
    """
    lm = np.log10(np.where(hmass > 0, hmass, np.nan))
    fin = np.isfinite(lm)
    nh = np.histogram(lm[fin], edges)[0]
    lg = lm[host]
    ok = np.isfinite(lg)
    ncen = np.histogram(lg[ok & central], edges)[0]
    nsat = np.histogram(lg[ok & ~central], edges)[0]
    # per-halo counts -> sum of N(N-1) over the halos of each bin
    def _nn1(sel):
        k = np.bincount(host[sel], minlength=len(hmass)).astype(float)
        return np.histogram(lm[fin], edges, weights=(k * (k - 1))[fin])[0]
    nn1_sat, nn1_tot = _nn1(ok & ~central), _nn1(ok)
    with np.errstate(invalid='ignore', divide='ignore'):
        cen, sat = ncen / nh, nsat / nh
        sat_nn1, tot_nn1 = nn1_sat / nh, nn1_tot / nh
    return dict(x=0.5 * (edges[1:] + edges[:-1]), edges=edges, n_halo=nh,
                cen=cen, sat=sat, tot=cen + sat, n_cen=ncen, n_sat=nsat, n_tot=ncen + nsat,
                sat_nn1=sat_nn1, tot_nn1=tot_nn1)


def compute_tng_hod(halos, abundances=(5.01e-3,), edges=DEFAULT_HOD_EDGES, mass='m200c', subs=None):
    """TNG galaxy HOD per abundance: the top ``n V`` valid subhalos by stellar mass.

    Galaxies are ``SubhaloFlag``-valid subhalos of the same run as ``halos``
    (``subs``: a ``load_tng_subhalo_masses`` dict, loaded if not given); a
    galaxy is central if it is its group's ``GroupFirstSub``. Only subhalos
    with stars are candidates (a warning says if there are fewer than
    ``n V``). ``mass`` picks
    the halo mass (``m200c``, ``m200m``, ``mtophat``, ``m500c``, ``mfof``,
    ``mdm``). Returns ``{abundance: hod}`` (see ``_hod``; plus ``mstar_cut``,
    and ``mass`` / ``halos_id`` so ``map_tng_hod`` can reject a stale reference).
    """
    if subs is None:
        subs = load_tng_subhalo_masses(halos['basePath'], halos['snapno'])
    V = halos['BoxSize'] ** 3
    out = {}
    star = np.nonzero(subs['mstar'] > 0)[0]
    for n in np.atleast_1d(abundances):
        g = star[_top_n(subs['mstar'][star], n * V, f"{subs['label']} subhalos with stars")]
        hod = _hod(halos[mass], subs['grnr'][g], subs['is_central'][g], edges)
        hod['mstar_cut'] = subs['mstar'][g].min()
        hod['mass'] = mass
        hod['halos_id'] = (halos['label'], halos['snapno'], halos['radius'])
        out[float(n)] = hod
    return out


def compute_map_hod(match, abundances=(5.01e-3,), edges=DEFAULT_HOD_EDGES, mass='m200c'):
    """MAP HOD per abundance: the top ``n V`` MAPs by multiplicity, on the halos they were matched to.

    A MAP is central if it is the highest-multiplicity MAP of its halo (among
    all MAPs, selected or not), so a halo has a central in the sample only if
    that MAP passes the cut -- as for TNG's ``GroupFirstSub``. Unassigned
    MAPs count toward the abundance but not the HOD. Returns
    ``{abundance: hod}`` (plus ``mult_cut``).
    """
    mult, host = match['map_mult'], match['map_halo']
    out = {}
    for n in np.atleast_1d(abundances):
        g = _top_n(mult, n * match['BoxSize'] ** 3, 'MAPs')
        g = g[host[g] >= 0]
        hod = _hod(match['halos'][mass], host[g], match['map_central'][g], edges)
        hod['mult_cut'] = mult[g].min()
        out[float(n)] = hod
    return out


def _abundance_title(n):
    return rf'$n = {n:.2e}\ h^3{{\rm Mpc}}^{{-3}}$'


def plot_hods(map_hod, tng_hod, ratio, mask=None, map_label='MAP', tng_label='TNG', mass='m200c',
              components=('tot', 'cen', 'sat'), panel_size=(4.5, 3.6), ratio_ylim=(0.9, 1.1), lw=2.5):
    """HOD figures (MAP solid vs TNG dashed) and ratio figures, one figure per abundance.

    Every figure is complete on its own (axis labels, the abundance as suptitle,
    the multiplicity / stellar-mass cuts as axes title); only the first
    abundance's figure carries the legend. ``mask[n][c]``: bins to show in the
    ratio figures (default: all). ``ratio_ylim``: ``(lo, hi)`` y-limits of the
    (linear) ratio figures, default (0.9, 1.1); ``None`` autoscales, and either end may be ``None``.
    HOD figures: MAP blue (total ``'b'``, centrals / satellites ``'tab:blue'``
    with ``'.'`` / ``'*'`` markers), TNG the same in red (``'r'``, ``'tab:red'``);
    ``lw`` is the line width of every curve.

    Returns ``(hod_figs, ratio_figs)``, each a list in abundance order.
    """
    abund = list(map_hod)
    colors = dict(tot='k', cen='C0', sat='C3')           # ratio figures
    hod_style = {'map': dict(tot=dict(color='b'), cen=dict(color='tab:blue', marker='.', ms=8),
                             sat=dict(color='tab:blue', marker='*', ms=8)),
                 'tng': dict(tot=dict(color='r'), cen=dict(color='tab:red', marker='.', ms=8),
                             sat=dict(color='tab:red', marker='*', ms=8))}
    names = dict(tot='total', cen='centrals', sat='satellites')
    xl = rf'$\log_{{10}}\,M_{{\rm {mass}}}\ [h^{{-1}}M_\odot]$'
    out = {'hod': [], 'ratio': []}
    for kind in ('hod', 'ratio'):
        for i, n in enumerate(abund):
            fig, ax = plt.subplots(figsize=panel_size, constrained_layout=True)
            m, t = map_hod[n], tng_hod[n]
            # totals drawn last, on top of the central / satellite curves
            for c in [c for c in components if c != 'tot'] + (['tot'] if 'tot' in components else []):
                if kind == 'hod':
                    # TNG first so the MAP curves are drawn on top
                    ax.plot(t['x'], t[c], '-', lw=lw, **hod_style['tng'][c], label=f'{tng_label} {names[c]}')
                    ax.plot(m['x'], m[c], '-', lw=lw, **hod_style['map'][c], label=f'{map_label} {names[c]}')
                else:
                    y = ratio[n][c] if mask is None else np.where(mask[n][c], ratio[n][c], np.nan)
                    ax.plot(m['x'], y, '-o', ms=3, lw=lw, color=colors[c], label=names[c])
            ax.grid(which='major', alpha=0.5)
            if kind == 'hod':
                ax.set_yscale('log')
                ax.set_ylim(1e-2, 1e2)
                ax.set_ylabel(r'$\langle N | M \rangle$')
            else:
                ax.axhline(1, color='gray', lw=0.8)
                if ratio_ylim is not None:
                    ax.set_ylim(*ratio_ylim)
                ax.set_ylabel(rf'$\langle N\rangle_{{\rm {map_label}}} / \langle N\rangle_{{\rm {tng_label}}}$')
            ax.set_xlabel(xl)
            ax.set_title(rf"mult $\geq$ {m['mult_cut']:.0f}, $M_\star \geq$ {t['mstar_cut']:.2e}",
                         fontsize=9)
            fig.suptitle(_abundance_title(n))
            if i == 0:
                ax.legend(fontsize=7, loc='upper left')
            out[kind].append(fig)
    return out['hod'], out['ratio']


_POISSON_TEXT = dict(
    sat=dict(sym=r'N_{\rm sat}', what='satellites',
             note='Poisson satellites present only alongside a selected central (prob. '
                  r'$p=\langle N_{\rm cen}\rangle$) give $1/p \geq 1$'),
    tot=dict(sym=r'N', what='all objects (central + satellites)',
             note=r'one central + Poisson($\lambda$) satellites gives $\lambda/(1+\lambda)$: '
                  r'$\to 0$ at low mass, $\to 1$ at high mass'))


def plot_occupation_poisson(map_hod, tng_hod, component='sat', map_label='MAP', tng_label='TNG',
                            mass='m200c', min_count=10, min_halos=5, panel_size=(4.5, 3.6)):
    """<N(N-1)>/<N>^2 per halo-mass bin for ``component`` 'sat' or 'tot', one figure per abundance.

    1 for Poisson counts, >1 super-Poisson, <1 sub-Poisson. For satellites alone
    the ratio is >=1 where halos don't always have a selected central (1/<N_cen>
    if satellites are Poisson given a central); for all objects the single
    deterministic central makes it sub-Poisson at low mass, rising to ~1 where
    satellites dominate. MAP blue, TNG red. Each catalog shows only bins with
    >= ``min_count`` of its own objects of that component and >= ``min_halos``
    halos. Error bars are just 1/sqrt(N) fractional, a rough guide to which
    bins are noise. Every figure is complete on its own (axis labels, the
    abundance as suptitle, the Poisson expectation as axes title); only the
    first abundance's figure carries the legend. Returns a list of figures in
    abundance order.
    """
    if component not in _POISSON_TEXT:
        raise ValueError(f"component must be 'sat' or 'tot', got {component!r}")
    txt = _POISSON_TEXT[component]
    figs = []
    for i, n in enumerate(map_hod):
        fig, ax = plt.subplots(figsize=panel_size, constrained_layout=True)
        for h, label, color in ((map_hod[n], map_label, 'C0'), (tng_hod[n], tng_label, 'C3')):
            if component + '_nn1' not in h:
                raise KeyError(f"{label} HOD has no {component}_nn1; recompute it with this "
                               f"version of map_tng_hod (a cached TNG HOD predates it)")
            cnt = h['n_' + component]
            use = (cnt >= max(min_count, 1)) & (h['n_halo'] >= min_halos)
            x = np.where(use, h['x'], np.nan)
            with np.errstate(invalid='ignore', divide='ignore'):
                r = h[component + '_nn1'] / h[component] ** 2
            ax.errorbar(x, r, yerr=r / np.sqrt(np.maximum(cnt, 1)), fmt='-o', ms=3,
                        color=color, capsize=2, label=label)
        ax.axhline(1, color='gray', lw=0.8)
        ax.grid(which='major', alpha=0.5)
        s = txt['sym']
        ax.set_ylabel(rf'$\langle {s}({s}-1)\rangle / \langle {s}\rangle^2$')
        ax.set_xlabel(rf'$\log_{{10}}\,M_{{\rm {mass}}}\ [h^{{-1}}M_\odot]$')
        ax.set_title(f"{txt['what']}:\n{txt['note']}", fontsize=7)
        fig.suptitle(_abundance_title(n))
        if i == 0:
            ax.legend(fontsize=7)
        figs.append(fig)
    return figs


def map_tng_hod(match, abundances=(5.01e-3,), edges=DEFAULT_HOD_EDGES, mass='m200c',
                tng_hod=None, subs=None, loss_components=('cen', 'sat'), min_halos=5,
                min_count=10, plot=True, map_label='MAP', ratio_ylim=(0.9, 1.1), lw=2.5,
                save=False, str_identifier=''):
    """MAP vs TNG HODs on the matched halos, their ratio and the ratio vector for a loss.

    ``match``: ``match_maps_to_tng_halos`` output. ``tng_hod``: a
    ``compute_tng_hod`` result for the same ``abundances`` / ``edges`` /
    ``mass`` (computed here if not given -- pass it in a tuning loop, since it
    doesn't change). The ratio is MAP / TNG per component (``tot``, ``cen``,
    ``sat``) and bin.

    ``ratio_vector`` concatenates, for each abundance then each of
    ``loss_components``, the ratio in the bins with >= ``min_count`` TNG
    galaxies of that component and >= ``min_halos`` halos (``mask``; the ratio
    figure shows only these bins). Those bins are set by TNG alone, so the
    vector's length and meaning are the same for every MAP run.
    ``ratio_labels`` gives ``(abundance, component, log10 M)`` per entry.
    A MAP HOD of 0 gives a ratio of 0.

    Returns a dict: ``x`` (log10 bin centres), ``map`` / ``tng`` / ``ratio``
    (``{abundance: {'cen','sat','tot': y}}``, plus ``n_halo``, cuts),
    ``mask`` (``{abundance: {component: bool per bin}}``), ``ratio_vector``,
    ``ratio_labels`` and, if ``plot``, ``figs``
    ``{'hod', 'ratio', 'sat_poisson', 'tot_poisson': [one figure per abundance]}`` -- the HOD and
    MAP/TNG ratio figures (``plot_hods``) and the Poisson checks for satellites and for all objects
    (``plot_occupation_poisson``); only each kind's first-abundance figure has a legend.
    ``ratio_ylim`` and ``lw`` (curve line width) are passed to ``plot_hods``.
    ``save`` (needs ``plot``): True, or a string used as ``str_identifier``;
    each figure goes to ``../Images/hod_<kind>_n<abundance>[_<str_identifier>].png``
    with kind ``hod``, ``ratio``, ``sat_poisson``, ``tot_poisson``.
    """
    save, str_identifier = resolve_save(save, str_identifier)
    abundances = [float(n) for n in np.atleast_1d(abundances)]
    if tng_hod is None:
        tng_hod = compute_tng_hod(match['halos'], abundances, edges, mass, subs)
    missing = [n for n in abundances if n not in tng_hod]
    if missing:
        raise KeyError(f'tng_hod lacks abundances {missing}')
    mh = compute_map_hod(match, abundances, edges, mass)
    ratio, mask, vec, labels = {}, {}, [], []
    for n in abundances:
        m, t = mh[n], tng_hod[n]
        if not np.array_equal(m['edges'], t['edges']):
            raise ValueError('tng_hod was computed with different edges')
        if t.get('mass', mass) != mass:
            raise ValueError(f"tng_hod was computed with mass={t['mass']!r}, not {mass!r}")
        hid = (match['halos']['label'], match['halos']['snapno'], match['halos']['radius'])
        if t.get('halos_id', hid) != hid:
            raise ValueError(f"tng_hod was computed on halos {t['halos_id']}, the match uses {hid}")
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio[n] = {c: m[c] / t[c] for c in ('cen', 'sat', 'tot')}
        mask[n] = {c: (t['n_' + c] >= max(min_count, 1)) & (t['n_halo'] >= min_halos)
                   for c in ('cen', 'sat', 'tot')}
        for c in loss_components:
            use = mask[n][c]
            vec.append(ratio[n][c][use])
            labels += [(n, c, x) for x in m['x'][use]]
    out = dict(x=mh[abundances[0]]['x'], map=mh, tng={n: tng_hod[n] for n in abundances},
               ratio=ratio, mask=mask, ratio_vector=np.concatenate(vec), ratio_labels=labels)
    if plot:
        hod_figs, ratio_figs = plot_hods(mh, out['tng'], ratio, mask, map_label, match['halos']['label'],
                                         mass, ratio_ylim=ratio_ylim, lw=lw)
        out['figs'] = dict(hod=hod_figs, ratio=ratio_figs)
        for comp in ('sat', 'tot'):
            out['figs'][comp + '_poisson'] = plot_occupation_poisson(
                mh, out['tng'], comp, map_label, match['halos']['label'], mass,
                min_count=min_count, min_halos=min_halos)
        if save:
            for kind, figs in out['figs'].items():
                for n, f in zip(abundances, figs):
                    save_figure(f, f'hod_{kind}_n{n:.2e}', str_identifier)
    return out


# --------------------------------------------------------------------------- #
# Diagnostic: where are the satellites? (dx / R_halo of MAP vs TNG satellites)
# --------------------------------------------------------------------------- #
def satellite_radius_check(match, abundances=(5.01e-3, 1e-2), mass='m200c', mmin=1e13,
                           rcut=1.0, edges=DEFAULT_HOD_EDGES, subs=None, min_count=10,
                           panel_size=(4.5, 3.6), save=False, str_identifier=''):
    """Compare how far satellites sit from their host centre, in units of the halo radius.

    MAP satellites are assigned by smallest ``dx / R``, so a massive halo can
    claim MAPs well outside ``R``; TNG satellites are FoF members of their
    group. For each abundance (top ``n V`` MAPs by multiplicity / TNG galaxies
    by stellar mass, as in the HOD), this shows:

    * top row: the ``dx / R_halo`` distribution of satellites in hosts with
      ``mass >= mmin`` (MAP solid, TNG dashed; raw counts -- both samples
      have ``n V`` objects), with ``rcut`` marked;
    * bottom row: the MAP / TNG satellite HOD ratio using all satellites and
      using only satellites within ``rcut`` R (bins with >= ``min_count`` TNG
      satellites).

    If the excess satellites are mostly beyond ``rcut``, the halo assignment
    is creating them; if the excess survives inside ``rcut``, the MAPs
    themselves carry it. ``R`` is the radius the match used (``halos['R']``).
    ``subs``: a ``load_tng_subhalo_masses`` dict for the halos' run/snapshot
    (loaded if not given). Returns ``(fig, stats)``; ``stats[n]`` holds the
    per-sample ``dxR`` arrays, satellite counts and fractions beyond ``rcut``,
    and the two ratio curves.
    """
    save, str_identifier = resolve_save(save, str_identifier)
    halos = match['halos']
    L = halos['BoxSize']
    if subs is None:
        subs = load_tng_subhalo_masses(halos['basePath'], halos['snapno'])
    R, hm = halos['R'], halos[mass]
    with np.errstate(invalid='ignore', divide='ignore'):
        dx = subs['pos'] - halos['pos'][subs['grnr']]
        dx -= L * np.round(dx / L)
        tng_dxR = np.linalg.norm(dx, axis=1) / np.where(R > 0, R, np.nan)[subs['grnr']]
    star = np.nonzero(subs['mstar'] > 0)[0]
    V = L ** 3
    mult, host = match['map_mult'], match['map_halo']

    fig, axes = plt.subplots(2, len(abundances), squeeze=False, constrained_layout=True,
                             figsize=(panel_size[0] * len(abundances), 2 * panel_size[1]))
    bins = np.logspace(-2, 1, 41)
    xc = 0.5 * (edges[1:] + edges[:-1])
    stats = {}
    for col, n in enumerate(abundances):
        g = star[_top_n(subs['mstar'][star], n * V, f"{subs['label']} subhalos with stars")]
        t_host, t_cen, t_r = subs['grnr'][g], subs['is_central'][g], tng_dxR[g]
        m = _top_n(mult, n * V, 'MAPs')
        m = m[host[m] >= 0]
        m_host, m_cen, m_r = host[m], match['map_central'][m], match['map_ratio'][m]

        t_sel = ~t_cen & (hm[t_host] >= mmin)
        m_sel = ~m_cen & (hm[m_host] >= mmin)
        ax = axes[0, col]
        ax.hist(m_r[m_sel], bins, histtype='step', color='C0', label=f'MAP ({m_sel.sum()})')
        ax.hist(t_r[t_sel], bins, histtype='step', ls='--', color='C3',
                label=f"{halos['label']} ({t_sel.sum()})")
        ax.axvline(rcut, color='gray', lw=0.8)
        ax.set_xscale('log')
        ax.set_xlabel(r'satellite $|\Delta x| / R_{\rm halo}$')
        ax.set_ylabel('satellites')
        ax.set_title(rf'$n = {n:.2e}$, hosts $M_{{\rm {mass}}} \geq$ {mmin:.0e}', fontsize=9)
        ax.legend(fontsize=7, loc='upper left')

        out = dict(map_dxR=m_r[m_sel], tng_dxR=t_r[t_sel],
                   map_n_sat=int(m_sel.sum()), tng_n_sat=int(t_sel.sum()),
                   map_frac_out=float(np.mean(m_r[m_sel] > rcut)) if m_sel.any() else np.nan,
                   tng_frac_out=float(np.mean(t_r[t_sel] > rcut)) if t_sel.any() else np.nan,
                   map_n_in=int(np.sum(m_r[m_sel] <= rcut)), tng_n_in=int(np.sum(t_r[t_sel] <= rcut)))
        ax = axes[1, col]
        for label, m_keep, t_keep, ls in (('all satellites', np.ones(m.size, bool), np.ones(g.size, bool), '-o'),
                                          (rf'within {rcut:g} R', m_cen | (m_r <= rcut),
                                           t_cen | (t_r <= rcut), '-s')):
            mh = _hod(hm, m_host[m_keep], m_cen[m_keep], edges)
            th = _hod(hm, t_host[t_keep], t_cen[t_keep], edges)
            with np.errstate(invalid='ignore', divide='ignore'):
                r = np.where(th['n_sat'] >= max(min_count, 1), mh['sat'] / th['sat'], np.nan)
            ax.plot(xc, r, ls, ms=3, label=label)
            out['ratio_all' if label == 'all satellites' else 'ratio_in'] = r
        ax.axhline(1, color='gray', lw=0.8)
        ax.set_yscale('log')
        ax.set_xlabel(rf'$\log_{{10}}\,M_{{\rm {mass}}}\ [h^{{-1}}M_\odot]$')
        ax.set_ylabel(r'$\langle N_{\rm sat}\rangle_{\rm MAP} / \langle N_{\rm sat}\rangle_{\rm TNG}$')
        ax.legend(fontsize=7, loc='upper left')
        stats[float(n)] = out
        print(f"n = {n:.2e}, hosts {mass} >= {mmin:.0e}: satellites MAP {out['map_n_sat']} "
              f"vs {halos['label']} {out['tng_n_sat']}; beyond {rcut:g} R: "
              f"MAP {out['map_frac_out']:.1%}, TNG {out['tng_frac_out']:.1%}; "
              f"within: MAP {out['map_n_in']} vs TNG {out['tng_n_in']}")
    if save:
        save_figure(fig, f'satellite_radius_check_mmin{mmin:.1e}_rcut{rcut:g}', str_identifier)
    return fig, stats


# --------------------------------------------------------------------------- #
# Radial distribution of MAPs vs TNG subhalos inside halos of given mass
# --------------------------------------------------------------------------- #
_TNG_OBJ_MASS = {'dm': 'mdm', 'total': 'mtot', 'stellar': 'mstar'}


def radial_profiles(match, mass_ranges=((12.2, 12.5), (13.2, 13.5), (14.0, 15.0)), abundance=None,
                    mass='m200c', tng_mass='dm', tng_min_mass='map', centrals=True, subs=None,
                    rbins=np.logspace(-2.5, 0.8, 23), panel_size=(4.2, 3.0), title=None,
                    save=False, str_identifier=''):
    """Radial distribution of objects in halos, MAP vs TNG, per host-mass range.

    Objects belong to a halo as in the HOD: MAPs by the ``match`` assignment,
    TNG subhalos by FoF membership (``SubhaloGrNr``). ``centrals=False``
    keeps satellites only (MAP: not the highest-multiplicity MAP of its halo;
    TNG: not ``GroupFirstSub``). A TNG central sits at the halo centre
    (``GroupPos`` is its potential minimum), so it only enters ``M_enc`` (as
    mass inside the first bin), while MAP centrals are offset from it.
    ``r`` is the periodic distance from the halo centre in units of the
    halo's ``R`` (``halos['R']``, the radius the match used). Hosts are the
    halos with ``log10 halos[mass]`` in each ``[lo, hi)`` of ``mass_ranges``.

    Samples:

    * ``abundance=None``: all MAPs, and the TNG subhalos with
      ``M_DM >= tng_min_mass`` (``'map'``: the smallest MAP mass,
      ``Map_MinMultiplicity``-ish, so both sides have the same mass floor;
      ``0``: every subhalo).
    * ``abundance=n``: the top ``n V`` MAPs by multiplicity and the top ``n V``
      TNG galaxies by stellar mass, as in the HOD.

    Rows: ``dN/dlog10(r/R)`` per host halo; enclosed object mass
    ``M_enc(<r)`` per host halo (MAP mass ``mult * ParticleMassHMsun``; TNG
    subhalo mass ``tng_mass``: ``'dm'``, ``'total'`` or ``'stellar'``); and
    MAP/TNG ratios of both. Returns ``(fig, prof)``; ``prof[(lo, hi)]`` has
    ``x`` (bin centres, r/R), ``n_halo``, ``map_dN``, ``tng_dN``,
    ``map_Menc``, ``tng_Menc`` (at the bin upper edges ``r_edge``) and the
    object counts.
    """
    save, str_identifier = resolve_save(save, str_identifier)
    halos = match['halos']
    L, R = halos['BoxSize'], halos['R']
    lm = np.log10(np.where(halos[mass] > 0, halos[mass], np.nan))
    if subs is None:
        subs = load_tng_subhalo_masses(halos['basePath'], halos['snapno'])
    mult, host, Mp = match['map_mult'], match['map_halo'], match['Mp']
    tmass = subs[_TNG_OBJ_MASS[tng_mass]]

    if abundance is None:
        m_sel = np.nonzero(host >= 0)[0]
        floor = mult.min() * Mp if tng_min_mass == 'map' else float(tng_min_mass)
        t_sel = np.nonzero(subs['mdm'] >= floor)[0]
        label = rf'no abundance cut (TNG $M_{{\rm DM}} \geq$ {floor:.2e})'
    else:
        V = L ** 3
        m_sel = _top_n(mult, abundance * V, 'MAPs')
        m_sel = m_sel[host[m_sel] >= 0]
        star = np.nonzero(subs['mstar'] > 0)[0]
        t_sel = star[_top_n(subs['mstar'][star], abundance * V, f"{subs['label']} subhalos with stars")]
        label = (rf'$n = {abundance:.2e}\ h^3{{\rm Mpc}}^{{-3}}$: mult $\geq$ {mult[m_sel].min():.0f}, '
                 rf"$M_\star \geq$ {subs['mstar'][t_sel].min():.2e}")

    def dist(pos, h):
        dx = pos - halos['pos'][h]
        dx -= L * np.round(dx / L)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.linalg.norm(dx, axis=1) / R[h]

    if not centrals:
        m_sel = m_sel[~match['map_central'][m_sel]]
        t_sel = t_sel[~subs['is_central'][t_sel]]
        label += ', satellites only'
    m_host, t_host = host[m_sel], subs['grnr'][t_sel]
    m_r = dist(match['map_pos'][m_sel], m_host)
    t_r = dist(subs['pos'][t_sel], t_host)
    m_w, t_w = mult[m_sel] * Mp, tmass[t_sel]

    x = np.sqrt(rbins[1:] * rbins[:-1])
    dlog = np.diff(np.log10(rbins))
    fig, axes = plt.subplots(3, len(mass_ranges), squeeze=False, sharex=True, constrained_layout=True,
                             figsize=(panel_size[0] * len(mass_ranges), 3 * panel_size[1]))
    prof = {}
    for col, (lo, hi) in enumerate(mass_ranges):
        inr = (lm >= lo) & (lm < hi)
        nh = int(inr.sum())
        mm, tt = inr[m_host], inr[t_host]
        p = dict(x=x, r_edge=rbins[1:], n_halo=nh, n_map=int(mm.sum()), n_tng=int(tt.sum()))
        for key, r, w, keep in (('map', m_r, m_w, mm), ('tng', t_r, t_w, tt)):
            # objects at r < rbins[0] (e.g. centrals at the centre) count toward M_enc
            cnt = np.histogram(r[keep], rbins)[0]
            msum = np.histogram(r[keep], rbins, weights=w[keep])[0]
            inner = w[keep][r[keep] < rbins[0]].sum()
            with np.errstate(invalid='ignore', divide='ignore'):
                p[f'{key}_dN'] = cnt / dlog / nh
                p[f'{key}_Menc'] = (inner + np.cumsum(msum)) / nh
        prof[(lo, hi)] = p

        a0, a1, a2 = axes[:, col]
        a0.plot(x, p['map_dN'], '-', color='C0', label=f"MAP ({p['n_map']})")
        a0.plot(x, p['tng_dN'], '--', color='C3', label=f"{halos['label']} ({p['n_tng']})")
        a1.plot(rbins[1:], p['map_Menc'], '-', color='C0', label='MAP')
        a1.plot(rbins[1:], p['tng_Menc'], '--', color='C3', label=f"{halos['label']} ({tng_mass})")
        with np.errstate(invalid='ignore', divide='ignore'):
            a2.plot(x, p['map_dN'] / p['tng_dN'], '-o', ms=3, color='C2', label=r'$dN/d\log r$')
            a2.plot(rbins[1:], p['map_Menc'] / p['tng_Menc'], '-s', ms=3, color='C1', label=r'$M_{\rm enc}$')
        a0.set_title(rf'$\log_{{10}} M_{{\rm {mass}}} \in [{lo:g}, {hi:g})$: {nh} halos', fontsize=9)
        a0.set_ylabel(r'$dN / d\log_{10}(r/R)$ per halo')
        a1.set_ylabel(r'$M_{\rm enc}(<r)$ per halo $[h^{-1}M_\odot]$')
        a2.set_ylabel('MAP / TNG')
        a2.axhline(1, color='gray', lw=0.8)
        a2.set_xlabel(rf"$r / R$  ({halos['radius']})")
        for a in (a0, a1, a2):
            a.set_xscale('log')
            a.set_yscale('log')
            a.axvline(1, color='gray', lw=0.6, ls=':')
            a.legend(fontsize=7, loc='upper left')
    fig.suptitle(title or label, fontsize=10)
    if save:
        tag = 'all' if abundance is None else f'n{abundance:.2e}'
        save_figure(fig, f'radial_profiles_{tag}', str_identifier)
    return fig, prof


# --------------------------------------------------------------------------- #
# RSD: redshift-space multipoles, MAP vs TNG (as in analysis.ipynb "projected")
# --------------------------------------------------------------------------- #
_VEL_MODES = ('map', 'dm', 'halo')


def map_rsd_velocities(match, maplog, idx, cen_vel='dm', sat_vel='map'):
    """Velocity [km/s] used for the RSD shift of the MAPs ``idx`` (indices into ``match``).

    Centrals (highest-multiplicity MAP of their halo, ``match['map_central']``)
    and satellites each use one of

    * ``'map'``: the MAP's own reported velocity;
    * ``'dm'``: the local dark-matter velocity estimate ``vel + rel_vel``
      (``rel_vel`` / ``rel_vel_healpix`` from the maplog, see
      ``rel_vel_healpix_to_vector``);
    * ``'halo'``: the assigned TNG halo's velocity (``GroupVel / a``; no
      motion within the halo, i.e. no fingers of god from these objects).

    ``cen_vel='dm', sat_vel='map'`` is the analysis.ipynb convention. MAPs
    not assigned to a halo count as centrals.
    """
    for v in (cen_vel, sat_vel):
        if v not in _VEL_MODES:
            raise ValueError(f'velocity mode must be one of {_VEL_MODES}, not {v!r}')
    rows = match['map_index'][idx]
    out = np.empty((idx.size, 3))
    sat = ~match['map_central'][idx] & (match['map_halo'][idx] >= 0)
    for mode, which in ((cen_vel, ~sat), (sat_vel, sat)):
        if not which.any():
            continue
        r, i = rows[which], idx[which]
        if mode == 'map':
            out[which] = match['map_vel'][i]
        elif mode == 'dm':
            out[which] = match['map_vel'][i] + rel_vel_healpix_to_vector(
                np.asarray(maplog['rel_vel_healpix'][r]), np.asarray(maplog['rel_vel'][r]))
        else:
            h = match['map_halo'][i]
            out[which] = np.where((h >= 0)[:, None], match['halos']['vel'][np.maximum(h, 0)],
                                  match['map_vel'][i])
    return out


def compare_rsd_multipoles(match, maplog, abundances=(5.01e-3,),
                           variants=(('dm', 'map'),), subs=None, ells=(0, 2, 4),
                           rmin=0.1, rmax=40.0, nbins=25, mu_nbins=20,
                           H0=67.74, Omega_M=0.3089, Omega_DE=0.6911, nthreads=26,
                           panel_size=(4.2, 3.0), xscale='log', save=False, str_identifier=''):
    """Redshift-space multipoles ``s^2 xi_l(s)`` of MAPs vs TNG galaxies.

    Same measurement as the "projected" cells of analysis.ipynb
    (``utilities.apply_zspace_poles``): line of sight along z, shift
    ``v_z (1+z) / H(z) * h`` [Mpc/h], ``(s, mu)`` pair counts (``nbins`` log
    ``s`` bins on ``[rmin, rmax]``, ``mu_nbins`` on ``[-1, 1]``) projected onto
    the Legendre multipoles ``ells``. Per abundance: the top ``n V`` MAPs by
    multiplicity vs the top ``n V`` TNG galaxies by stellar mass (TNG: own
    ``SubhaloVel``). Each ``(cen_vel, sat_vel)`` in ``variants`` is one MAP
    curve (see ``map_rsd_velocities``), with centrals/satellites from the
    ``match`` halo assignment. ``maplog`` is the dict ``match`` was made from
    (needs ``rel_vel``/``rel_vel_healpix`` for ``'dm'``). Cosmology defaults to
    TNG's Planck 2015.

    Rows: one per multipole; columns: abundances. Returns ``(fig, res)``;
    ``res[n]`` has ``s``, ``tng`` (``(len(ells), nbins)``), ``map``
    (``{(cen_vel, sat_vel): poles}``) and the satellite fractions.
    """
    save, str_identifier = resolve_save(save, str_identifier)
    halos = match['halos']
    L = halos['BoxSize']
    box = L * u.Mpc
    if subs is None:
        subs = load_tng_subhalo_masses(halos['basePath'], halos['snapno'])
    tvel = il.groupcat.loadSubhalos(halos['basePath'], halos['snapno'], fields=['SubhaloVel'])[subs['index']]
    smu = (np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1), np.linspace(-1, 1, mu_nbins + 1))
    kw = dict(ells=ells, H0=H0, Omega_M=Omega_M, Omega_DE=Omega_DE, nthreads=nthreads)
    V = L ** 3
    star = np.nonzero(subs['mstar'] > 0)[0]

    fig, axes = plt.subplots(len(ells), len(abundances), squeeze=False, sharex=True,
                             constrained_layout=True,
                             figsize=(panel_size[0] * len(abundances), panel_size[1] * len(ells)))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    res = {}
    for col, n in enumerate(abundances):
        t = star[_top_n(subs['mstar'][star], n * V, f"{subs['label']} subhalos with stars")]
        s, tp = apply_zspace_poles(subs['pos'][t], tvel[t], box, halos['redshift'], smu, **kw)
        m = _top_n(match['map_mult'], n * V, 'MAPs')
        msat = ~match['map_central'][m] & (match['map_halo'][m] >= 0)
        r = dict(s=s, tng=tp, map={}, map_sat_frac=float(msat.mean()),
                 tng_sat_frac=float(np.mean(~subs['is_central'][t])),
                 mult_cut=float(match['map_mult'][m].min()), mstar_cut=float(subs['mstar'][t].min()))
        for k, (cv, sv) in enumerate(variants):
            vel = map_rsd_velocities(match, maplog, m, cv, sv)
            _, mp = apply_zspace_poles(match['map_pos'][m], vel, box, match['redshift'], smu, **kw)
            r['map'][(cv, sv)] = mp
            for e, ell in enumerate(ells):
                axes[e, col].plot(s, s ** 2 * mp[e], '-', color=colors[k % len(colors)],
                                  label=f'MAP cen={cv}, sat={sv}')
        for e, ell in enumerate(ells):
            ax = axes[e, col]
            ax.plot(s, s ** 2 * tp[e], '--', color='k', label=f"{halos['label']}")
            ax.set_xscale(xscale)
            ax.axhline(0, color='gray', lw=0.6)
            ax.set_ylabel(rf'$s^2 \xi_{ell}(s)\ [h^{{-2}}{{\rm Mpc}}^2]$')
            if e == 0:
                ax.set_title(rf'$n = {n:.2e}$: mult $\geq$ {r["mult_cut"]:.0f}, '
                             rf'$M_\star \geq$ {r["mstar_cut"]:.2e}' + '\n'
                             + f"sat. frac. MAP {r['map_sat_frac']:.2f}, TNG {r['tng_sat_frac']:.2f}",
                             fontsize=9)
                ax.legend(fontsize=7, loc='best')
        axes[-1, col].set_xlabel(r'$s\ [h^{-1}{\rm Mpc}]$')
        res[float(n)] = r
    if save:
        save_figure(fig, 'rsd_multipoles', str_identifier)
    return fig, res


def compare_matched_velocities(match, sub_match, maplog, abundance=None, modes=('map', 'dm'),
                               vmax=1500.0, nbins=60, panel_size=(4.2, 3.2), save=False, str_identifier=''):
    """Velocities of MAPs vs the TNG subhalos they are matched to, centrals and satellites.

    ``match``: ``match_maps_to_tng_halos`` (gives each MAP's host halo and
    central/satellite status); ``sub_match``: ``match_maps_to_tng_subhalos``
    on the same maplog timeslice and the same TNG run (gives each MAP's
    one-to-one subhalo partner). ``maplog`` is the dict both were made from.
    Pairs: MAPs with a subhalo partner (the top ``abundance V`` MAPs by
    multiplicity only, if given). A MAP is a central/satellite by the halo
    assignment, as in the HOD and RSD sections.

    Each MAP velocity in ``modes`` (``'map'``: own; ``'dm'``: ``vel + rel_vel``;
    ``'halo'``: host halo's; see ``map_rsd_velocities``) is compared with the
    partner's ``SubhaloVel``. Rows: centrals, satellites. Columns:

    1. ``Delta v = v_MAP - v_TNG`` per Cartesian component (pooled);
    2. velocity relative to the host halo, per component (MAP: its assigned
       halo; TNG: its FoF group) -- the motion that makes fingers of god;
    3. ``v_z`` MAP (first mode) vs ``v_z`` of the partner.

    Prints, per class and mode, the rms of ``Delta v`` and of the host-relative
    velocities, and the correlation of MAP and TNG components. Returns
    ``(fig, stats)``.
    """
    save, str_identifier = resolve_save(save, str_identifier)
    halos = match['halos']
    if sub_match['step'] != match['step']:
        raise ValueError(f"sub_match is from step {sub_match['step']}, match from {match['step']}")
    if not np.array_equal(sub_match['map_mult'], match['map_mult']):
        raise ValueError('sub_match and match are not from the same MAP timeslice')
    subs = sub_match['subs']
    if subs['basePath'] != halos['basePath'] or subs['snapno'] != halos['snapno']:
        raise ValueError(f"subhalos ({subs['label']} snap {subs['snapno']}) and halos "
                         f"({halos['label']} snap {halos['snapno']}) are from different catalogs")
    tvel_all = il.groupcat.loadSubhalos(subs['basePath'], subs['snapno'], fields=['SubhaloVel'])[subs['index']]

    idx = np.nonzero(sub_match['map_match'] >= 0)[0]
    if abundance is not None:
        top = _top_n(match['map_mult'], abundance * match['BoxSize'] ** 3, 'MAPs')
        idx = np.intersect1d(idx, top)
    sj = sub_match['map_match'][idx]
    tvel = tvel_all[sj]
    host = match['map_halo'][idx]
    sat = ~match['map_central'][idx] & (host >= 0)
    t_hostvel = halos['vel'][subs['grnr'][sj]]
    m_hostvel = np.where((host >= 0)[:, None], halos['vel'][np.maximum(host, 0)], np.nan)

    fig, axes = plt.subplots(2, 3, squeeze=False, constrained_layout=True,
                             figsize=(3 * panel_size[0], 2 * panel_size[1]))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    bins = np.linspace(-vmax, vmax, nbins + 1)
    stats = {}
    for row, (cname, cl) in enumerate((('centrals', ~sat), ('satellites', sat))):
        i = idx[cl]
        rel_t = (tvel[cl] - t_hostvel[cl]).ravel()
        a0, a1, a2 = axes[row]
        a1.hist(rel_t, bins, histtype='step', ls='--', color='k', label=f"{subs['label']}")
        st = {'n': int(cl.sum()), 'rms_rel_tng': float(np.sqrt(np.nanmean(rel_t ** 2)))}
        for k, mode in enumerate(modes):
            v = map_rsd_velocities(match, maplog, i, mode, mode)
            dv = (v - tvel[cl]).ravel()
            rel_m = (v - m_hostvel[cl]).ravel()
            c = colors[k % len(colors)]
            a0.hist(dv, bins, histtype='step', color=c, label=f'MAP {mode}')
            a1.hist(rel_m, bins, histtype='step', color=c, label=f'MAP {mode}')
            r = float(np.corrcoef(v.ravel(), tvel[cl].ravel())[0, 1]) if cl.sum() > 1 else np.nan
            st[mode] = dict(rms_dv=float(np.sqrt(np.mean(dv ** 2))), median_abs_dv=float(np.median(np.abs(dv))),
                            corr=r, rms_rel=float(np.sqrt(np.nanmean(rel_m ** 2))))
            if k == 0:
                a2.hist2d(tvel[cl][:, 2], v[:, 2], bins=[bins, bins], cmap='Blues', cmin=1)
                a2.plot([-vmax, vmax], [-vmax, vmax], color='gray', lw=0.8)
                a2.set_xlabel(rf"$v_z$ {subs['label']} [km/s]")
                a2.set_ylabel(f'$v_z$ MAP ({mode}) [km/s]')
        stats[cname] = st
        for a, xl in ((a0, r'$v_{\rm MAP} - v_{\rm TNG}$ [km/s] (x, y, z)'),
                      (a1, r'$v - v_{\rm host\ halo}$ [km/s] (x, y, z)')):
            a.set_yscale('log')
            a.set_xlabel(xl)
            a.legend(fontsize=7, loc='upper right')
        a0.set_title(f'{cname}: {st["n"]} matched pairs', fontsize=9)
        print(f"{cname} ({st['n']} pairs): rms(v - v_host) {subs['label']} {st['rms_rel_tng']:.0f} km/s")
        for mode in modes:
            s = st[mode]
            print(f"  MAP {mode:4s}: rms(v_MAP - v_TNG) {s['rms_dv']:.0f}, median |dv| {s['median_abs_dv']:.0f}, "
                  f"corr {s['corr']:.3f}, rms(v - v_host) {s['rms_rel']:.0f} km/s")
    title = 'all matched pairs' if abundance is None else f'top $n = {abundance:.2e}$ MAPs'
    fig.suptitle(f"MAP vs matched {subs['label']} subhalo velocities, {title}", fontsize=10)
    if save:
        save_figure(fig, 'matched_velocities_' + ('all' if abundance is None else f'n{abundance:.2e}'),
                    str_identifier)
    return fig, stats


def history_for_match(match, maplog, prop):
    """Per-MAP values of a ``MapHistoryProperty`` for the MAPs of ``match``.

    ``prop`` (``read_map_history_property(..., step=match['step'])``) holds one
    value per timeslice node of its step, in ``read_maplog_dir`` row order; this
    returns them in ``match`` order (``match['map_index']`` rows). Checks the
    step and the multiplicities so a property from another run/step is caught.
    """
    if int(prop.step) != int(match['step']):
        raise ValueError(f"property is for step {prop.step}, match for step {match['step']}; "
                         f"rebuild it with read_map_history_property(..., step={match['step']})")
    rows = np.flatnonzero(np.asarray(maplog['control']) == 4 * int(match['step']) + 3)
    if rows.size != len(prop.mult) or not np.array_equal(
            np.asarray(maplog['mult'])[rows].astype(np.int64), np.asarray(prop.mult, np.int64)):
        raise ValueError(f"property '{prop.name}' does not line up with this maplog's step-"
                         f"{match['step']} MAPs ({len(prop.mult)} vs {rows.size})")
    lut = np.full(len(maplog['control']), -1, np.int64)
    lut[rows] = np.arange(rows.size)
    j = lut[match['map_index']]
    assert np.all(j >= 0)
    vals = prop.values
    return {k: np.asarray(v)[j] for k, v in vals.items()} if isinstance(vals, dict) else np.asarray(vals)[j]


def _dv_vs_x(match, sub_match, maplog, xs, abundance=None, modes=('map', 'dm'), nbins=14, min_count=20,
             vmax=None, nvbins=60, panel_size=(3.8, 3.2), what='x', save=False, str_identifier='',
             save_name='velocity_offset'):
    """Shared core of ``velocity_offset_vs_history`` / ``velocity_offset_vs_mult``.

    ``xs``: ``{xlabel: x}`` with ``x`` one positive value per MAP of ``match``
    (match order), binned in log10. Rows: centrals, satellites; columns: each
    (x, mode). Each panel: 2D histogram (log colour) of the 3D
    ``|v_MAP - v_TNG|`` vs x, with the binned median (solid) and 16/84th
    percentiles (dashed) over bins holding >= ``min_count`` pairs.
    
    ``save``: True, or a string used as ``str_identifier``; the figure goes to
    ``../Images/<save_name>_<n or all>[_<str_identifier>].png`` (the
    ``velocity_offset_vs_*`` wrappers pass these through ``**kw``).
    """
    save, str_identifier = resolve_save(save, str_identifier)
    halos, subs = match['halos'], sub_match['subs']
    if sub_match['step'] != match['step'] or not np.array_equal(sub_match['map_mult'], match['map_mult']):
        raise ValueError('sub_match and match are not from the same MAP timeslice')
    tvel_all = il.groupcat.loadSubhalos(subs['basePath'], subs['snapno'], fields=['SubhaloVel'])[subs['index']]

    idx = np.nonzero(sub_match['map_match'] >= 0)[0]
    if abundance is not None:
        idx = np.intersect1d(idx, _top_n(match['map_mult'], abundance * match['BoxSize'] ** 3, 'MAPs'))
    tvel = tvel_all[sub_match['map_match'][idx]]
    host = match['map_halo'][idx]
    sat = ~match['map_central'][idx] & (host >= 0)
    dv = {m: np.linalg.norm(map_rsd_velocities(match, maplog, idx, m, m) - tvel, axis=1) for m in modes}
    if vmax is None:
        vmax = float(np.percentile(np.concatenate(list(dv.values())), 99.5))
    vbins = np.linspace(0, vmax, nvbins + 1)

    cols = [(lab, m) for lab in xs for m in modes]
    fig, axes = plt.subplots(2, len(cols), squeeze=False, constrained_layout=True,
                             figsize=(len(cols) * panel_size[0], 2 * panel_size[1]))
    stats = {}
    for row, (cname, cl) in enumerate((('centrals', ~sat), ('satellites', sat))):
        stats[cname] = {}
        for col, (lab, m) in enumerate(cols):
            ax = axes[row, col]
            x = np.asarray(xs[lab], dtype=float)[idx]
            ok = cl & np.isfinite(x) & (x > 0)
            st = stats[cname].setdefault(lab, {})
            if not ok.any():
                ax.set_title(f'{cname}: no pairs', fontsize=9)
                continue
            lx, d = np.log10(x[ok]), dv[m][ok]
            edges = np.linspace(lx.min(), np.quantile(lx, 0.999), nbins + 1)
            ax.hist2d(x[ok], d, bins=[10 ** np.linspace(edges[0], edges[-1], 4 * nbins + 1), vbins],
                      cmap='Blues', norm='log', cmin=1)
            b = np.clip(np.digitize(lx, edges) - 1, 0, nbins - 1)
            xc = 10 ** (0.5 * (edges[1:] + edges[:-1]))
            cnt = np.bincount(b, minlength=nbins)
            q = np.array([np.percentile(d[b == i], (16, 50, 84)) if cnt[i] else (np.nan,) * 3
                          for i in range(nbins)])
            g = cnt >= min_count
            ax.plot(xc[g], q[g, 1], 'k-o', ms=3, lw=1.5, label='median')
            ax.plot(xc[g], q[g, 0], 'k--', lw=1, label='16/84%')
            ax.plot(xc[g], q[g, 2], 'k--', lw=1)
            ax.set_xscale('log')
            ax.set_ylim(0, vmax)
            ax.set_xlabel(lab)
            ax.set_ylabel(rf"$|v_{{\rm MAP}} - v_{{\rm TNG}}|$ ({m}) [km/s]")
            ax.set_title(f'{cname}, MAP {m} ({int(ok.sum())} pairs)', fontsize=9)
            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc='upper right')
            st[m] = {'x': xc, 'count': cnt, 'dv_p16_50_84': q}
    title = 'all matched pairs' if abundance is None else f'top $n = {abundance:.2e}$ MAPs'
    fig.suptitle(f"MAP - matched {subs['label']} subhalo velocity difference vs {what}, {title}", fontsize=10)
    if save:
        save_figure(fig, f"{save_name}_{'all' if abundance is None else f'n{abundance:.2e}'}", str_identifier)
    return fig, stats


def velocity_offset_vs_history(match, sub_match, maplog, props, abundance=None, modes=('map', 'dm'), **kw):
    """Delta v = |v_MAP - v_TNG| of matched pairs vs MAP history properties.

    Pairs and the central/satellite split are as in ``compare_matched_velocities``.
    ``props``: ``{label: MapHistoryProperty}`` of redshifts built at
    ``match['step']`` (e.g. main-branch formation and half-mass redshift),
    plotted against ``1 + z``. Rows: centrals, satellites; columns: each
    (property, mode), the mode being the MAP velocity used (``'map'``, ``'dm'``,
    ``'halo'``; see ``map_rsd_velocities``). See ``_dv_vs_x`` for the panels and
    keywords. Returns ``(fig, stats)``; ``stats[class][xlabel][mode]`` holds the
    bin centres (``x`` = 1 + z), counts and percentiles.
    """
    xs = {f'1 + {lab}': 1 + history_for_match(match, maplog, p) for lab, p in props.items()}
    return _dv_vs_x(match, sub_match, maplog, xs, abundance, modes, what='MAP history',
                    save_name='velocity_offset_vs_history', **kw)


def velocity_offset_vs_mult(match, sub_match, maplog, abundance=None, modes=('map', 'dm'), **kw):
    """Delta v = |v_MAP - v_TNG| of matched pairs vs MAP multiplicity (log bins).

    As ``velocity_offset_vs_history``, with the MAP's multiplicity at this
    timeslice on the x axis. Returns ``(fig, stats)``.
    """
    xs = {'MAP multiplicity': match['map_mult']}
    return _dv_vs_x(match, sub_match, maplog, xs, abundance, modes, what='MAP multiplicity',
                    save_name='velocity_offset_vs_mult', **kw)


def velocity_offset_vs_property(match, sub_match, maplog, props, abundance=None, modes=('map', 'dm'), **kw):
    """Delta v = |v_MAP - v_TNG| of matched pairs vs any MAP history property, as is.

    Like ``velocity_offset_vs_history`` but the x axis is each property's value
    itself (log bins; only MAPs with a positive value are shown -- e.g. for
    ``mean_specific_accretion_rate_primary``, MAPs with net mass loss or no
    history are dropped). ``props``: ``{xlabel: MapHistoryProperty}`` built at
    ``match['step']``. Returns ``(fig, stats)``.
    """
    xs = {lab: history_for_match(match, maplog, p) for lab, p in props.items()}
    return _dv_vs_x(match, sub_match, maplog, xs, abundance, modes, what=', '.join(props),
                    save_name='velocity_offset_vs_property', **kw)


# --------------------------------------------------------------------------- #
# Correlation functions in bins of matched halo mass
# --------------------------------------------------------------------------- #
def _mass_ranges(halo_mass_bins):
    """``[(lo, hi), ...]`` in log10 Msun/h from bin edges ``[e0, e1, ...]`` or explicit pairs ``[(lo, hi), ...]``.

    Values above 100 are taken to be masses (Msun/h), not their logs, and converted.
    """
    a = np.asarray(halo_mass_bins, dtype=float)
    if a.ndim == 2 and a.shape[1] == 2:
        pairs = a
    elif a.ndim == 1 and a.size >= 2:
        pairs = np.stack([a[:-1], a[1:]], axis=1)
    else:
        raise ValueError('halo_mass_bins must be edges [e0, e1, ...] or ranges [(lo, hi), ...]')
    if np.all(pairs > 100):
        pairs = np.log10(pairs)
    if np.any(pairs[:, 1] <= pairs[:, 0]):
        raise ValueError(f'every halo mass range needs lo < hi, got {pairs.tolist()}')
    return [tuple(map(float, p)) for p in pairs]


_HALO_MASS_TEX = {'m200c': r'M_{\rm 200c}', 'm200m': r'M_{\rm 200m}', 'mtophat': r'M_{\rm TopHat200}',
                  'm500c': r'M_{\rm 500c}', 'mfof': r'M_{\rm FoF}', 'mdm': r'M_{\rm DM,FoF}'}


def compare_halo_mass_correlation_functions(
        maplog_tuples, halo_mass_bins, redshifts=0.2, labels=None, row_names=None,
        basePath='/flare/Abacus/ajohnson/TNG300/TNG300-2/output/', mass='m200c',
        halo_radius='Group_R_TopHat200', tie_tol=0.05, abundance=5.01e-3, sample='all',
        plot_ratio=1, jackknife=None, ratio_band='curve', ratio_panel=True, main_band=True,
        map_default=None, default_label='',
        rmin=0.1, rmax=30.0, nbins=20, min_count=20, max_p=1e7, nthreads=26, ztol=5e-2,
        cmaps=('Blues_r', 'Greens_r', 'Purples_r', 'Oranges_r'), clo=0., chi=0.7,
        panel_size=(6, 4.5), lw=3, ylim=None, legend_fontsize='small',
        save=False, str_identifier='', matches=None):
    """MAP vs TNG correlation functions restricted to objects in halos of a given mass, one figure per mass range.

    The same comparison as ``utilities.compare_correlation_functions`` (rows = maplog
    tuples, columns = redshifts, each MAP run in shades of its row's colormap, TNG in
    red dashed, optionally ``map_default`` in gray dashed), except that both samples
    are cut to the objects whose host halo falls in one mass range:

    - TNG: the top ``abundance * V`` subhalos by stellar mass (``SubhaloFlag``-valid,
      with stars), each belonging to its FoF group (``SubhaloGrNr``);
    - MAPs: the top ``abundance * V`` MAPs by multiplicity at the timeslice nearest the
      TNG snapshot, each assigned to a TNG halo by ``match_maps_to_tng_halos``
      (closest in ``|dx| / R_halo``; see there). Unassigned MAPs fall in no range.

    The abundance cut is made over the whole box first, as in ``map_tng_hod``, so both
    samples are the full galaxy samples of ``compare_correlation_functions``, split by
    host mass. The halos are those of ``basePath`` (default the TNG300-2 hydro run) --
    the same catalog that hosts the TNG galaxies, so the two are binned on the same
    halo masses. ``mass`` picks which (``'m200c'``, ``'m200m'``, ``'mtophat'``,
    ``'m500c'``, ``'mfof'``, ``'mdm'``).

    Each xi is the auto-correlation of the objects in that mass range only, so it
    measures their clustering among themselves (the 1-halo term from pairs in the same
    halo plus the 2-halo term between halos of that mass); it is not a cross-correlation
    with the full sample.

    Parameters
    ----------
    maplog_tuples : sequence of tuple of dict
        One tuple per row of ``read_maplog_dir`` dicts (need ``pos``, ``vel``, ``mult``,
        ``control``, and a box the size of the TNG run).
    halo_mass_bins : array-like
        The halo mass ranges, one figure each: bin edges ``[e0, e1, ..., eN]`` (N
        figures, ``[e_i, e_{i+1})``) or explicit, possibly overlapping, ranges
        ``[(lo, hi), ...]``. In log10 Msun/h (e.g. ``[12, 12.5, 13, 14, 15.5]``);
        values above 100 are read as masses and logged.
    redshifts : float or sequence of float
        One column each; each resolves to the nearest TNG snapshot with a group catalog
        (warning beyond ``ztol``), and each maplog to its timeslice nearest that snapshot.
    labels, row_names : as in ``compare_correlation_functions``.
    basePath : str
        TNG run whose halos and galaxies are used.
    mass, halo_radius, tie_tol :
        Halo mass definition for the binning; the match radius and tie tolerance passed
        to ``load_tng_halos`` / ``match_maps_to_tng_halos``.
    abundance : float
        Number density [h^3 Mpc^-3] of both samples before the mass cut.
    sample : {'all', 'cen', 'sat'}
        All objects in the range, only centrals, or only satellites. A MAP is the central
        of its halo if it has the highest multiplicity of all MAPs assigned to it; a TNG
        galaxy if it is its group's ``GroupFirstSub``. With ``'cen'`` there is at most one
        object per halo, so there is no 1-halo term.
    plot_ratio : {0, 1, 2}
        0: ``r^2 xi``. 1 (default): ``xi / xi_TNG`` of the same range and column. 2: its
        square root (the bias ratio).
    jackknife, ratio_band :
        As in ``compare_correlation_functions``: error bands are drawn only with
        ``jackknife`` (e.g. ``(4, 4, 4)``), and ratios are taken cube by cube. Matched
        MAP positions are already in TNG's frame, so the cubes line up without a shift.
    ratio_panel : bool
        As in ``compare_correlation_functions``. With ``plot_ratio`` (default True): every row
        keeps its ``r^2 xi`` panel and gets the ratio to TNG in a panel a third as tall
        underneath, with dotted lines at +/-10%; ``ylim`` then sets the ratio panels and the
        ``r^2 xi`` panels scale automatically. False: the ratio replaces the ``r^2 xi`` panel.
    main_band : {True, False, 'diff'}
        As in ``compare_correlation_functions``: error bands in the ``r^2 xi`` panels (with
        ``jackknife``). True: each curve's own jackknife error. False: none. ``'diff'``: around
        every curve but TNG (drawn bare), ``r^2 sigma(xi - xi_TNG)`` taken cube by cube, so the
        curves differ significantly where TNG lies outside the band. Requires ``plot_ratio``.
        The ratio's bands are always drawn.
    map_default : dict, optional
        Reference maplog drawn gray dashed in every row, with ``default_label``.
    rmin, rmax, nbins :
        Log-spaced separation bins [Mpc/h].
    min_count : int
        A sample with fewer objects than this in a range is not drawn (nor, for TNG, used
        as a ratio reference: that panel then shows only a note).
    max_p, nthreads : passed to ``get_xi``.
    cmaps, clo, chi, panel_size, lw, legend_fontsize : as in ``compare_correlation_functions``; the
        legend of each row is inside its left-most panel, and the TNG curve is labelled with the run
        name (e.g. ``TNG300-2``).
    ylim : (lo, hi), optional
        y-limits of the ratio panels (of every panel with ``plot_ratio=0``). Default: (0.5, 1.5)
        for ``plot_ratio=1``, (0.7, 1.3) for 2, automatic for 0; the ratio ticks are then three
        symmetric about 1, inside the limits. The sub-samples are small, so ratios scatter more
        than in the full-sample comparison.
    save, str_identifier :
        Save each figure to ``../Images/compare_halo_mass_xi_<lo>_<hi>_n<abundance>
        [_ratio|_sqrt_ratio][_<str_identifier>].png``.
    matches : dict, optional
        The ``data['matches']`` of an earlier call with the same maplogs, redshifts,
        ``basePath`` and match settings: skips re-matching (the slow part) when only the
        mass ranges, sample, abundance or plot settings change.

    Returns
    -------
    (figs, data) : ``figs`` one Figure per mass range, in order; ``data`` a dict with
    ``mass_ranges``, ``r``, ``redshifts`` (TNG snapshot redshift per column), ``matches``
    (keyed ``(row, i, col)`` and ``('default', col)``), ``xi`` (``xi[b][key]`` =
    ``(xi, err, jk)`` or None, keys as for ``matches`` plus ``('tng', col)``) and
    ``counts`` (same keys: number of objects in the range), and per figure ``axes`` (the
    ``(nrows, ncols)`` ``r^2 xi`` panels, or the ratio panels without ``ratio_panel``) and
    ``ratio_axes`` (the ratio panels below them, or None).
    """
    save, str_identifier = resolve_save(save, str_identifier)
    from matplotlib import colormaps
    from utilities import (get_xi, _xi_result, _xi_plot_values, _draw_xi_band, _xi_diff_err,
                           _xi_axes_grid, _ratio_suffix, get_available_tng_snapshots, get_sci_not)

    if sample not in ('all', 'cen', 'sat'):
        raise ValueError(f"sample must be 'all', 'cen' or 'sat', got {sample!r}")
    if main_band not in (True, False, 'diff'):
        raise ValueError(f"main_band must be True, False or 'diff', got {main_band!r}")
    if main_band == 'diff' and not plot_ratio:
        raise ValueError("main_band='diff' needs a reference curve to difference against: set plot_ratio")
    if mass not in _HALO_MASS_TEX:
        raise ValueError(f'mass must be one of {sorted(_HALO_MASS_TEX)}, got {mass!r}')
    ranges = _mass_ranges(halo_mass_bins)
    redshifts = np.atleast_1d(redshifts).astype(float)
    nrows, ncols = len(maplog_tuples), len(redshifts)
    if labels is not None:
        assert len(labels) == nrows and all(len(l) == len(m) for l, m in zip(labels, maplog_tuples)), \
            'labels must have the shape of maplog_tuples'
    if row_names is not None:
        assert len(row_names) == nrows, 'row_names must have one entry per row'
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    matches = {} if matches is None else dict(matches)

    # TNG snapshot per column
    sn_all, z_all = get_available_tng_snapshots(basePath)
    col_sn, col_z = [], []
    for z in redshifts:
        k = int(np.argmin(np.abs(z_all - z)))
        if abs(z_all[k] - z) > ztol:
            print(f'WARNING: no {basePath} snapshot within {ztol:g} of z={z:.3f}; using z={z_all[k]:.3f}')
        col_sn.append(int(sn_all[k]))
        col_z.append(float(z_all[k]))

    # per column: TNG galaxies and halos; per (maplog, column): the matched MAPs.
    # Each sample is kept as (positions, log10 host mass, central flag).
    samples = {}
    for col, sn in enumerate(col_sn):
        halos = load_tng_halos(basePath, sn, radius=halo_radius)
        lmass = np.log10(np.where(halos[mass] > 0, halos[mass], np.nan))
        subs = load_tng_subhalo_masses(basePath, sn)
        V = halos['BoxSize'] ** 3
        star = np.nonzero(subs['mstar'] > 0)[0]
        g = star[_top_n(subs['mstar'][star], abundance * V, f"{subs['label']} subhalos with stars")]
        samples[('tng', col)] = (subs['pos'][g] % halos['BoxSize'], lmass[subs['grnr'][g]],
                                 subs['is_central'][g])
        entries = [((row, i, col), ml) for row, mls in enumerate(maplog_tuples) for i, ml in enumerate(mls)]
        if map_default is not None:
            entries.append((('default', col), map_default))
        for key, ml in entries:
            if key not in matches:
                matches[key] = match_maps_to_tng_halos(ml, halos, redshift=col_z[col], tie_tol=tie_tol)
            mt = matches[key]
            if abs(mt['redshift'] - col_z[col]) > ztol:
                print(f"WARNING: {key}: MAP timeslice z={mt['redshift']:.3f} vs TNG z={col_z[col]:.3f}")
            g = _top_n(mt['map_mult'], abundance * mt['BoxSize'] ** 3, 'MAPs')
            host = mt['map_halo'][g]
            lm = np.where(host >= 0, lmass[np.maximum(host, 0)], np.nan)
            samples[key] = (mt['map_pos'][g], lm, mt['map_central'][g])
    BoxSize = float(halos['BoxSize'])

    # xi per mass range and sample
    xi, counts = [], []
    for lo, hi in ranges:
        xb, cb = {}, {}
        for key, (pos, lm, cen) in samples.items():
            sel = (lm >= lo) & (lm < hi)                       # NaN (unassigned) is never in range
            if sample == 'cen':
                sel &= cen
            elif sample == 'sat':
                sel &= ~cen
            cb[key] = int(sel.sum())
            if cb[key] < min_count:
                xb[key] = None
                continue
            tp = get_xi(pos[sel], r_edges, BoxSize * u.Mpc, max_p=max_p, nthreads=nthreads,
                        jackknife=jackknife)
            xb[key] = _xi_result(tp, BoxSize)
        xi.append(xb)
        counts.append(cb)

    # one figure per mass range. With plot_ratio and ratio_panel, each row is an r^2 xi panel
    # with the ratio to TNG below it, as in compare_correlation_functions; otherwise one panel
    # per row (r^2 xi, or the ratio in place of it).
    split = bool(plot_ratio) and ratio_panel
    main_ratio = plot_ratio if not split else False      # what the top panels show
    if ylim is None and plot_ratio:
        ylim = (0.7, 1.3) if plot_ratio == 2 else (0.5, 1.5)
    run = [p for p in Path(basePath).parts if p.startswith('TNG')]
    tng_label = run[-1] if run else 'TNG'
    which = {'all': '', 'cen': 'centrals, ', 'sat': 'satellites, '}[sample]
    man, exp = get_sci_not(abundance)
    ratio_ylabel = {1: r'$\xi_{gg}/\xi_{gg,\rm TNG}$', 2: r'$\sqrt{\xi_{gg}/\xi_{gg,\rm TNG}}$'}
    figs, fig_axes, fig_raxes = [], [], []
    for b, (lo, hi) in enumerate(ranges):
        fig, axes, raxes = _xi_axes_grid(nrows, ncols, panel_size, split)
        data_ymax = np.zeros(nrows)

        def _draw_curve(ax, rax, res, ref, is_ref, row, label, color, **style):
            """One curve in the top panel (r^2 xi, or the ratio without ratio_panel) and, with
            ratio_panel, its ratio to ``ref`` below. ``is_ref``: the TNG reference, drawn as a
            line at 1 wherever a ratio is shown. ``ref`` None with plot_ratio: no ratio drawn."""
            xi_c, err_c, jk_c = res
            if main_ratio:
                if is_ref:
                    ax.axhline(1.0, lw=lw, color=color, label=label, **style)
                elif ref is not None:
                    y, yerr = _xi_plot_values(r, xi_c, err_c, main_ratio, ref, jk=jk_c)
                    ax.plot(r, y, lw=lw, color=color, label=label, **style)
                    if jackknife is not None:
                        _draw_xi_band(ax, r, y, yerr, color, main_ratio, ratio_band)
            else:
                y, yerr = _xi_plot_values(r, xi_c, err_c)
                ax.plot(r, y, lw=lw, color=color, label=label, **style)
                band = jackknife is not None and bool(main_band)
                if band and main_band == 'diff':
                    # sigma(curve - TNG), around the non-reference curves only; none without TNG
                    band = not is_ref and ref is not None
                    if band:
                        yerr = r**2 * _xi_diff_err(xi_c, err_c, jk_c, ref)
                if band:
                    _draw_xi_band(ax, r, y, yerr, color)
                data_ymax[row] = max(data_ymax[row], np.nanmax(y + (yerr if band else 0)))
            if rax is None or ref is None:
                return
            if is_ref:
                rax.axhline(1.0, lw=lw, color=color, **style)
                return
            y, yerr = _xi_plot_values(r, xi_c, err_c, plot_ratio, ref, jk=jk_c)
            rax.plot(r, y, lw=lw, color=color, **style)
            if jackknife is not None:
                _draw_xi_band(rax, r, y, yerr, color, plot_ratio, ratio_band)

        mass_text = (r'$\log_{10} \frac{M_h}{h^{-1}\mathrm{M}_{\odot}} = '
                     f'[{lo:g},\\,{hi:g}]$')
        for row, mls in enumerate(maplog_tuples):
            cmap = colormaps[cmaps[row % len(cmaps)]]
            fracs = clo + (chi - clo) * np.linspace(0, 1, max(len(mls), 1))
            for col in range(ncols):
                ax = axes[row, col]
                rax = raxes[row, col] if split else None
                ref = xi[b][('tng', col)] if plot_ratio else None
                if plot_ratio and ref is None:
                    ax_note = rax if split else ax
                    ax_note.text(0.5, 0.5, f"< {min_count} {tng_label} galaxies\nin this range",
                                 transform=ax_note.transAxes, ha='center', va='center', fontsize='small')
                curves = []
                if map_default is not None:
                    curves.append((('default', col), default_label or 'default', dict(color='gray', ls='--')))
                curves += [((row, i, col), str(labels[row][i]) if labels is not None else f'MAP {i}',
                            dict(color=cmap(fracs[i]), ls='-')) for i in range(len(mls))]
                curves.append((('tng', col), tng_label, dict(color='red', ls='--')))
                for key, lab, style in curves:
                    res = xi[b][key]
                    if res is None:
                        continue
                    st = {k: v for k, v in style.items() if k != 'color'}
                    _draw_curve(ax, rax, res, ref, key == ('tng', col), row, lab, style['color'], **st)
                if main_ratio and ref is not None:
                    for v in (0.9, 1.1):
                        ax.axhline(v, ls=':', lw=2, color='gray', alpha=0.8)
                if split:
                    for v in (0.9, 1.1):          # +/-10% of the plotted ratio
                        rax.axhline(v, ls=':', lw=2, color='gray', alpha=0.8)
                    rax.grid(True)
                # the halo mass range, top right
                ax.text(0.99, 0.98, mass_text, transform=ax.transAxes, ha='right', va='top')
                ax.text(0.97, 0.04, f"$N_{{\\rm TNG}}$={counts[b][('tng', col)]}", transform=ax.transAxes,
                        fontsize='x-small', ha='right', va='bottom')
                ax.set_xscale('log')
                ax.grid(True)
                if row == 0:
                    ax.set_title(f'z = {col_z[col]:.2f}')
            # y-limits per row: r^2 xi from the tallest curve across the row's columns; the
            # ratio (below, or in place of it) from ylim, with ticks symmetric about 1
            if not main_ratio and data_ymax[row] > 0:
                axes[row, 0].set_ylim(0, data_ymax[row] * 1.05)
            rat = (raxes if split else axes)[row, 0] if plot_ratio else None
            tgt = rat if rat is not None else axes[row, 0]
            if ylim is not None:
                tgt.set_ylim(ylim)
            if rat is not None:
                ylo, yhi = rat.get_ylim()
                hw = (yhi - ylo) / 2
                d = 0.2 if hw > 0.2 else 0.1 if hw > 0.1 else 0.05
                rat.set_yticks([1 - d, 1.0, 1 + d])
            main_lbl = ratio_ylabel[int(plot_ratio)] if main_ratio else r'$r^2\xi_{gg}(r)$'
            if row_names is not None:
                main_lbl = f'{row_names[row]}\n{main_lbl}'
            axes[row, 0].set_ylabel(main_lbl)
            if split:
                raxes[row, 0].set_ylabel(ratio_ylabel[int(plot_ratio)], fontsize='small')
        for ax in (raxes if split else axes)[-1, :]:
            ax.set_xlabel(r'$r\;\;[h^{-1}\mathrm{Mpc}]$')
        if split:
            for ax in axes.flat:          # the top panels keep their own x-axis
                ax.tick_params(labelbottom=True)
        # one legend per row, inside its left-most panel (the same curves recur in every column)
        for row in range(nrows):
            h, l = axes[row, 0].get_legend_handles_labels()
            if h:
                axes[row, 0].legend(h, l, loc='upper left', fontsize=legend_fontsize)
        title = f'{which}$n = {man:.2f}\\times 10^{{{exp:d}}}\\;h^{{3}}\\,{{\\rm Mpc}}^{{-3}}$'
        x = 0.5 * (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1)
        try:
            top = fig.get_tightbbox(fig.canvas.get_renderer()).y1
            fig.suptitle(title, x=x, y=(top + 0.08) / fig.get_figheight(), va='bottom')
        except Exception:      # noqa: BLE001 - layout is cosmetic
            fig.suptitle(title, x=x)
        if save:
            ids = '_' + str_identifier if str_identifier else ''
            fig.savefig(f'../Images/compare_halo_mass_xi_{lo:.2f}_{hi:.2f}_n{abundance:.2e}'
                        f'{_ratio_suffix(plot_ratio)}{ids}.png', bbox_inches='tight', transparent=True)
        figs.append(fig)
        fig_axes.append(axes)
        fig_raxes.append(raxes)
    plt.show()
    data = dict(mass_ranges=ranges, r=r, redshifts=np.array(col_z), matches=matches, xi=xi, counts=counts,
                axes=fig_axes, ratio_axes=fig_raxes)
    return figs, data


# --------------------------------------------------------------------------- #
# Object rank vs host halo mass: MAP / TNG ratio
# --------------------------------------------------------------------------- #
def rank_ratio_vs_halo_mass(samples, ref, xedges, yedges, abundances=(1e-3, 1e-2), mode='probability',
                            min_count=10, min_col=20, ratio_range=2.0, n_min=None, title='', save=False,
                            str_identifier=''):
    """Ratio of each sample's abundance-rank distribution to a reference sample's, per host-halo-mass column.

    ``samples`` is analysis.ipynb's ``shm_samples``: label -> dict with ``lh`` (host log10 M_halo), ``ln`` (log10
    n(>M), the object's abundance rank), ``cen`` (central flag) and ``keep`` (the rank-floor mask). Every sample
    must be matched to the SAME halo catalog; ``ref`` names the reference (the TNG galaxies).

    ``mode``:
      * ``'probability'``: P_s(rank | M_halo) / P_ref(rank | M_halo), each column normalised to 1 within its own
        sample. Shows where in rank the sample puts its objects in a given halo, at fixed total.
      * ``'occupation'``: the raw count ratio, which (the halos being the same) is the ratio of mean occupations
        <N(rank) | M_halo>. This is what the clustering responds to: it also carries any difference in how many
        objects each halo hosts.

    Figure: rows centrals / satellites. Columns: one heat map per non-reference sample, log2 ratio on a diverging
    scale clipped at ``ratio_range`` (cells with fewer than ``min_count`` objects in either sample, or columns with
    fewer than ``min_col``, blank); and a last column with, for each abundance cut n, the ratio of the fraction
    (probability mode) or count (occupation mode) of objects ranked above the cut, n(>M) <= n, per halo-mass
    column, with 1-sigma binomial (probability) or Poisson (occupation) errors. Small offsets there are the
    occupation differences an abundance-cut clustering measurement inherits.

    Returns the figure and a dict: per sample and row the ratio grid (``grid``), and per cut the column ratio and
    its error (``cut``).
    """
    from matplotlib.colors import TwoSlopeNorm
    if mode not in ('probability', 'occupation'):
        raise ValueError(f"mode must be 'probability' or 'occupation', not {mode!r}")
    others = [k for k in samples if k != ref]
    if not others:
        raise ValueError('need at least one sample besides the reference')
    rows = (('centrals', True), ('satellites', False))
    x = 0.5 * (xedges[1:] + xedges[:-1])
    lim = np.log2(ratio_range)
    cut_colors = ('#f47230', '#00b894', '#7b3fbf', '#257de0')
    line_styles = ('-', '--', ':', '-.')

    def counts(s, sel):
        H, _, _ = np.histogram2d(s['lh'][sel], s['ln'][sel], (xedges, yedges))
        return H

    fig, axes = plt.subplots(2, len(others) + 1, figsize=(4.6 * (len(others) + 1) + 0.6, 7.4), sharex=True,
                             squeeze=False, constrained_layout=True)
    out = {}
    s0 = samples[ref]
    for r, (rname, iscen) in enumerate(rows):
        sel0 = (s0['cen'] == iscen) & s0['keep']
        H0 = counts(s0, sel0)
        tot0 = H0.sum(axis=1, keepdims=True)
        for c, label in enumerate(others):
            s = samples[label]
            sel = (s['cen'] == iscen) & s['keep']
            H = counts(s, sel)
            tot = H.sum(axis=1, keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                if mode == 'probability':
                    ratio = (H / np.maximum(tot, 1)) / (H0 / np.maximum(tot0, 1))
                else:
                    ratio = H / H0
            ok = (H >= min_count) & (H0 >= min_count) & (tot >= min_col) & (tot0 >= min_col)
            with np.errstate(divide='ignore', invalid='ignore'):
                lr = np.where(ok, np.log2(ratio), np.nan)
            ax = axes[r, c]
            im = ax.pcolormesh(xedges, yedges, lr.T, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim),
                               rasterized=True)
            for k, n in enumerate(abundances):
                ax.axhline(np.log10(n), color=cut_colors[k % 4], lw=1.2)
            if n_min is not None:
                ax.axhline(np.log10(n_min), color='0.4', lw=1, ls='-.')
            ax.set_title(f'{label} / {ref}, {rname}', fontsize=10)
            ax.set_ylim(yedges[-1], yedges[0])         # rarest (most massive) objects at the top
            out.setdefault(label, {})[rname] = dict(grid=np.where(ok, ratio, np.nan))

            # the last column: objects ranked above each cut, per halo-mass column
            axc = axes[r, -1]
            i0 = np.digitize(s0['lh'][sel0], xedges) - 1
            i1 = np.digitize(s['lh'][sel], xedges) - 1
            nb = xedges.size - 1
            N0 = np.bincount(i0[(i0 >= 0) & (i0 < nb)], minlength=nb)[:nb].astype(float)
            N1 = np.bincount(i1[(i1 >= 0) & (i1 < nb)], minlength=nb)[:nb].astype(float)
            for k, n in enumerate(abundances):
                a0 = sel0.copy(); a0[sel0] = s0['ln'][sel0] <= np.log10(n)
                a1 = sel.copy(); a1[sel] = s['ln'][sel] <= np.log10(n)
                j0 = np.digitize(s0['lh'][a0], xedges) - 1
                j1 = np.digitize(s['lh'][a1], xedges) - 1
                k0 = np.bincount(j0[(j0 >= 0) & (j0 < nb)], minlength=nb)[:nb].astype(float)
                k1 = np.bincount(j1[(j1 >= 0) & (j1 < nb)], minlength=nb)[:nb].astype(float)
                good = (k0 >= min_count) & (k1 >= min_count) & (N0 >= min_col) & (N1 >= min_col)
                with np.errstate(divide='ignore', invalid='ignore'):
                    if mode == 'probability':
                        f0, f1 = k0 / N0, k1 / N1
                        rr = f1 / f0
                        err = rr * np.sqrt((1 - f1) / k1 + (1 - f0) / k0)
                    else:
                        rr = k1 / k0
                        err = rr * np.sqrt(1 / k1 + 1 / k0)
                rr, err = np.where(good, rr, np.nan), np.where(good, err, np.nan)
                axc.errorbar(x, rr, err, color=cut_colors[k % 4], ls=line_styles[c % 4], marker='o', ms=3,
                             capsize=2, lw=1.3, label=f'{label}, $n = 10^{{{np.log10(n):.0f}}}$')
                out[label][rname].setdefault('cut', {})[n] = dict(x=x, ratio=rr, err=err)
            axc.axhline(1, color='0.3', lw=0.8)
            axc.set_title(f'above each cut, {rname}', fontsize=10)
            axc.set_ylabel('fraction ratio' if mode == 'probability' else 'occupation ratio')
    for r in range(2):
        axes[r, 0].set_ylabel(r'$\log_{10} n(>M)$ [$(h/{\rm Mpc})^3$]')
    for ax in axes[1]:
        ax.set_xlabel(r'$\log_{10} M_{\rm 200c}$ host [$M_\odot/h$]')
    axes[0, -1].legend(fontsize=7, loc='best')
    ticks = np.log2([1 / ratio_range, 1 / np.sqrt(ratio_range), 1, np.sqrt(ratio_range), ratio_range])
    cb = fig.colorbar(im, ax=axes[:, :-1], shrink=0.8, ticks=ticks,
                      label=('P(rank | halo mass) ratio' if mode == 'probability'
                             else r'$\langle N({\rm rank}) | M_{\rm halo}\rangle$ ratio'))
    cb.ax.set_yticklabels([f'{2 ** t:.3g}' for t in ticks])
    fig.suptitle(f'Abundance rank vs host halo mass: sample / {ref} ({mode})' + title)
    save, str_identifier = resolve_save(save, str_identifier)
    if save:
        save_figure(fig, f'rank_ratio_vs_halo_mass_{mode}', str_identifier)
    plt.show()
    return fig, out


def _turn_on_model(lm, lmmin, sigma, fmax):
    """Central occupation <N_cen | M> = fmax/2 [1 + erf((log M - log M_min) / sigma)]."""
    from scipy.special import erf
    return 0.5 * fmax * (1 + erf((lm - lmmin) / sigma))


def central_turn_on(samples, ref, halo_lm, xedges, abundances=(1e-3, 1e-2), min_halos=20, title='', save=False,
                    str_identifier=''):
    """Fit the central occupation's turn-on, <N_cen(>cut) | M_halo>, for each sample and abundance cut.

    ``samples``: analysis.ipynb's ``shm_samples`` (``lh``, ``ln``, ``cen`` per object), all matched to the halos whose
    log10 masses are ``halo_lm`` (every halo, so that empty halos count: ``lmh`` in the notebook). For each cut n, a
    halo's central counts if its abundance rank n(>M) <= n; the rank floor is not applied (it would only remove
    objects below every cut <= the floor anyway).

    Per halo-mass bin, <N_cen> = (centrals above the cut) / (halos), with binomial error sqrt(f (1 - f) / N) (f
    shrunk to (k + 0.5) / (N + 1) for the error only, so empty and full bins keep a finite weight). Fitted by
    weighted least squares to fmax/2 [1 + erf((log M - log M_min) / sigma)]: log M_min is where the occupation
    reaches half of fmax, sigma its width in dex, fmax the high-mass plateau (below 1 where the most massive halos'
    centrals miss the cut or are not the halo's highest-ranked object). Bins with fewer than ``min_halos`` halos
    are left out.

    Figure: one column per cut; top the occupations (points, binomial errors) and fits (lines), bottom each
    sample's occupation divided by the reference fit. Printed: the fit parameters with 1-sigma errors and each
    sample minus the reference. Returns the figure and {label: {cut: dict(lmmin, sigma, fmax, err, x, f, ferr)}}.
    """
    from scipy.optimize import curve_fit
    x = 0.5 * (xedges[1:] + xedges[:-1])
    nb = xedges.size - 1
    ih = np.digitize(halo_lm[np.isfinite(halo_lm)], xedges) - 1
    Nh = np.bincount(ih[(ih >= 0) & (ih < nb)], minlength=nb)[:nb].astype(float)
    colors = ['k', '#257de0', '#f47230', '#00b894']
    fig, axes = plt.subplots(2, len(abundances), figsize=(5.2 * len(abundances), 6.8), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=(2, 1)), constrained_layout=True)
    out = {}
    xf = np.linspace(xedges[0], xedges[-1], 400)
    for j, n in enumerate(abundances):
        for c, (label, s) in enumerate(samples.items()):
            sel = s['cen'] & (s['ln'] <= np.log10(n))
            ik = np.digitize(s['lh'][sel], xedges) - 1
            k = np.bincount(ik[(ik >= 0) & (ik < nb)], minlength=nb)[:nb].astype(float)
            good = Nh >= min_halos
            with np.errstate(divide='ignore', invalid='ignore'):
                f = np.where(good, k / Nh, np.nan)
                fs = (k + 0.5) / (Nh + 1)
                ferr = np.where(good, np.sqrt(fs * (1 - fs) / Nh), np.nan)
            g = good & np.isfinite(f)
            p0 = (x[g][np.argmin(np.abs(f[g] - 0.5 * np.nanmax(f[g])))], 0.2, min(np.nanmax(f[g]), 1.0))
            try:
                p, cov = curve_fit(_turn_on_model, x[g], f[g], p0=p0, sigma=ferr[g], absolute_sigma=True,
                                   bounds=((xedges[0], 1e-3, 1e-3), (xedges[-1], 3.0, 1.0)), maxfev=20000)
                err = np.sqrt(np.diag(cov))
            except RuntimeError as e:
                print(f'{label}, n = {n:g}: fit failed ({e})')
                p, err = np.full(3, np.nan), np.full(3, np.nan)
            out.setdefault(label, {})[n] = dict(lmmin=p[0], sigma=p[1], fmax=p[2], err=err, x=x, f=f, ferr=ferr)
            col = colors[c % 4]
            axes[0, j].errorbar(x, f, ferr, color=col, ls='none', marker='o', ms=3, capsize=2)
            axes[0, j].plot(xf, _turn_on_model(xf, *p), color=col, lw=1.5,
                            label=f'{label}: $\\log M_{{\\min}}$ = {p[0]:.3f}, $\\sigma$ = {p[1]:.3f}')
        pr = [out[ref][n][q] for q in ('lmmin', 'sigma', 'fmax')]
        fref = _turn_on_model(x, *pr)
        for c, label in enumerate(samples):
            d = out[label][n]
            with np.errstate(divide='ignore', invalid='ignore'):
                ok = fref > 0.02 * pr[2]                # below that the ratio is all noise
                axes[1, j].errorbar(x[ok], (d['f'] / fref)[ok], (d['ferr'] / fref)[ok], color=colors[c % 4],
                                    ls='none', marker='o', ms=3, capsize=2)
            fr = _turn_on_model(xf, *pr)
            with np.errstate(divide='ignore', invalid='ignore'):
                line = np.where(fr > 0.02 * pr[2], _turn_on_model(xf, d['lmmin'], d['sigma'], d['fmax']) / fr, np.nan)
            axes[1, j].plot(xf, line, color=colors[c % 4], lw=1.3)
        axes[0, j].set_title(f'centrals above $n = 10^{{{np.log10(n):.0f}}}$', fontsize=11)
        axes[0, j].legend(fontsize=7, loc='upper left')
        axes[1, j].axhline(1, color='0.3', lw=0.8)
        axes[1, j].set_ylim(0.5, 1.5)
        axes[1, j].set_xlabel(r'$\log_{10} M_{\rm 200c}$ host [$M_\odot/h$]')
    axes[0, 0].set_ylabel(r'$\langle N_{\rm cen} | M_{\rm halo} \rangle$')
    axes[1, 0].set_ylabel(f'/ {ref} fit')
    fig.suptitle('Central occupation turn-on: fmax/2 [1 + erf((log M - log M_min) / sigma)]' + title)
    save, str_identifier = resolve_save(save, str_identifier)
    if save:
        save_figure(fig, 'central_turn_on', str_identifier)
    plt.show()

    print(f"{'sample':30s} {'n':>6s} {'log M_min':>16s} {'sigma':>14s} {'fmax':>14s}   "
          f"{'dlog M_min':>16s} {'dsigma':>14s}  (minus {ref})")
    for n in abundances:
        r = out[ref][n]
        for label, dd in out.items():
            d = dd[n]
            e, er = d['err'], r['err']
            diff = '' if label == ref else (
                f"   {d['lmmin'] - r['lmmin']:+.3f} +- {np.hypot(e[0], er[0]):.3f}"
                f" {d['sigma'] - r['sigma']:+.3f} +- {np.hypot(e[1], er[1]):.3f}")
            print(f"{label:30s} {n:6.0e} {d['lmmin']:8.3f} +- {e[0]:.3f} {d['sigma']:7.3f} +- {e[1]:.3f} "
                  f"{d['fmax']:7.3f} +- {e[2]:.3f}{diff}")
    return fig, out


# --------------------------------------------------------------------------- #
# Shared / unique decomposition of abundance-cut samples
# --------------------------------------------------------------------------- #
def _jk_xi(pos1, pos2, edges, BoxSize, jackknife, nthreads):
    """``get_xi`` with jackknife sub-cubes: ``dict(xi, reals={cube label: leave-one-out xi})``. Positions in [0, L)."""
    from utilities import get_xi
    tp = get_xi(np.asarray(pos1, dtype=float), edges, BoxSize * u.Mpc,
                pos2=[] if pos2 is None else np.asarray(pos2, dtype=float),
                max_p=np.inf, nthreads=nthreads, jackknife=jackknife)
    xi = np.asarray(tp.get_corr(return_sep=False, return_cov=False))
    reals = {int(i): np.asarray(tp.realization(i).get_corr(return_sep=False, return_cov=False))
             for i in np.asarray(tp.realizations)}
    return dict(xi=xi, reals=reals)


def _jk_combine(fn, *terms):
    """Value and jackknife error of ``fn(xi_1, xi_2, ...)``, evaluated cube by cube over the cubes all terms share."""
    val = fn(*[t['xi'] for t in terms])
    labels = sorted(set.intersection(*[set(t['reals']) for t in terms]))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.array([fn(*[t['reals'][i] for t in terms]) for i in labels])
    n = len(labels)
    err = np.sqrt((n - 1) / n * np.nansum((r - np.nanmean(r, 0)) ** 2, 0)) if n > 1 else np.full_like(val, np.nan)
    return val, err


def shared_unique_decomposition(sub_match, abundances=(1e-3, 1e-2), r_edges=None, jackknife=64, nthreads=32,
                                map_label='MAP', sigma_sys=0.02, budget_ylim=(-0.3, 0.3), ratio_ylim=(0.6, 1.4), title='',
                                save=False, str_identifier=''):
    """Split abundance-cut MAP and TNG samples into the objects both select and those only one selects, and
    decompose each sample's xi into those parts.

    ``sub_match``: a ``match_maps_to_tng_subhalos`` result -- the one-to-one MAP <-> TNG subhalo counterparts
    (by position and DM mass, so independent of either selection). For each abundance n, with N = n L^3:
    S_MAP = the N highest-multiplicity MAPs, S_TNG = the N highest-stellar-mass subhalos (``mstar`` > 0). A MAP in
    S_MAP whose counterpart is in S_TNG is *shared*; C_MAP / C_TNG are the shared objects as MAPs / as subhalos (the
    same objects, at each run's own positions); U_MAP = S_MAP - C_MAP and U_TNG = S_TNG - C_TNG are the unique ones.
    Both samples have N objects, so N_C, N_U and f = N_C / N are the same for both.

    The natural-estimator pair counts add exactly, so for A = MAP, TNG

        xi_A = w_CC xi(C_A) + w_CU xi(C_A x U_A) + w_UU xi(U_A),
        w_CC = N_C (N_C - 1) / N (N - 1),  w_CU = 2 N_C N_U / N (N - 1),  w_UU = N_U (N_U - 1) / N (N - 1)

    (~ f^2, 2 f (1 - f), (1 - f)^2), and, since the weights are shared, the difference splits term by term:
    (xi_MAP - xi_TNG) / xi_TNG = sum_X w_X (xi_X,MAP - xi_X,TNG) / xi_TNG.

    The direct test of "different objects, same clustering": xi(U_MAP x C_TNG) / xi(U_TNG x C_TNG), each unique set
    cross-correlated with the *same* shared set, so only the unique objects differ between numerator and
    denominator. 1 within the errors: the objects the selections disagree on trace the density field alike at these
    scales, whatever properties they differ in.

    Errors: ``jackknife`` sub-cubes (all positions are in TNG's [0, L) frame, so cube i is the same region for every
    set), ratios and budget terms taken cube by cube. ``sigma_sys`` is drawn as a grey band (the tuning loss's
    tolerance). ``r_edges``: default the tuning loss's (0.08-8 Mpc/h, 19 log bins). ``budget_ylim`` / ``ratio_ylim``:
    y ranges of the middle / bottom rows (None: matplotlib's).

    Figure, one column per abundance: (top) r^2 w_X xi_X for each term and the total, MAP solid, TNG dashed;
    (middle) the fractional difference budget; (bottom) the unique-set cross ratio, and xi(C_MAP)/xi(C_TNG) (the
    shared objects' placement in the two runs). Printed: f and where the unique objects come from (counterpart
    below the other selection's cut, or no counterpart), and chi^2 of the unique-set cross ratio against 1.
    Returns ``(fig, out)``, ``out[n]`` with the index sets, counts, weights and every xi with its jackknife cubes.
    """
    subs = sub_match['subs']
    L = float(sub_match['BoxSize'])
    V = L ** 3
    edges = np.logspace(np.log10(0.08), np.log10(8.0), 20) if r_edges is None else np.asarray(r_edges, float)
    r = np.sqrt(edges[1:] * edges[:-1])
    mpos = sub_match['map_pos'] % L
    spos = subs['pos'] % L
    partner = sub_match['map_match']                 # MAP -> subhalo index, -1
    sub_partner = sub_match['sub_match']             # subhalo -> MAP index, -1
    gT = np.nonzero(subs['mstar'] > 0)[0]
    tng = subs['label']
    terms = ('CC', 'CU', 'UU')
    tcol = dict(CC='#257de0', CU='#00b894', UU='#f47230')
    tlab = dict(CC=r'$w_{CC}\,\xi(C)$', CU=r'$w_{CU}\,\xi(C\times U)$', UU=r'$w_{UU}\,\xi(U)$')

    fig, axes = plt.subplots(3, len(abundances), figsize=(5.4 * len(abundances), 10.5), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=(2, 1.3, 1.3)), constrained_layout=True)
    out = {}
    for j, n in enumerate(abundances):
        N = int(round(n * V))
        iM = _top_n(sub_match['map_mult'], N, 'MAPs')
        iT = gT[_top_n(subs['mstar'][gT], N, f'{tng} subhalos with M* > 0')]
        inM = np.zeros(sub_match['map_mult'].size, bool)
        inM[iM] = True
        inT = np.zeros(subs['mstar'].size, bool)
        inT[iT] = True
        p = partner[iM]
        shared = (p >= 0) & inT[np.maximum(p, 0)]
        CM, CT = iM[shared], p[shared]
        UM = iM[~shared]
        UT = iT[~np.isin(iT, CT)]
        NC, NU = CM.size, UM.size
        f = NC / N
        w = dict(CC=NC * (NC - 1) / (N * (N - 1)), CU=2 * NC * NU / (N * (N - 1)), UU=NU * (NU - 1) / (N * (N - 1)))

        # where the unique objects come from
        pU = partner[UM]
        qU = sub_partner[UT]
        src = dict(
            shared_cen=int(subs['is_central'][CT].sum()), shared_sat=int((~subs['is_central'][CT]).sum()),
            UMAP_none=int((pU < 0).sum()),
            UMAP_below_cen=int(((pU >= 0) & subs['is_central'][np.maximum(pU, 0)]).sum()),
            UMAP_below_sat=int(((pU >= 0) & ~subs['is_central'][np.maximum(pU, 0)]).sum()),
            UTNG_none_cen=int(((qU < 0) & subs['is_central'][UT]).sum()),
            UTNG_none_sat=int(((qU < 0) & ~subs['is_central'][UT]).sum()),
            UTNG_below_cen=int(((qU >= 0) & subs['is_central'][UT]).sum()),
            UTNG_below_sat=int(((qU >= 0) & ~subs['is_central'][UT]).sum()))

        P = dict(CM=mpos[CM], UM=mpos[UM], CT=spos[CT], UT=spos[UT])
        jk = lambda a, b=None: _jk_xi(a, b, edges, L, jackknife, nthreads)
        xi = dict(MAP=jk(mpos[iM]), TNG=jk(spos[iT]),
                  CC_MAP=jk(P['CM']), CU_MAP=jk(P['CM'], P['UM']), UU_MAP=jk(P['UM']),
                  CC_TNG=jk(P['CT']), CU_TNG=jk(P['CT'], P['UT']), UU_TNG=jk(P['UT']),
                  UMAP_x_CTNG=jk(P['UM'], P['CT']))
        recon = {A: sum(w[t] * xi[f'{t}_{A}']['xi'] for t in terms) for A in ('MAP', 'TNG')}
        resid = max(np.nanmax(np.abs(recon[A] - xi[A]['xi']) / np.maximum(np.abs(xi[A]['xi']), 1e-12))
                    for A in ('MAP', 'TNG'))

        ax0, ax1, ax2 = axes[:, j]
        for A, ls in (('MAP', '-'), ('TNG', '--')):
            ax0.plot(r, r ** 2 * xi[A]['xi'], color='k', ls=ls, lw=2, label=f'{map_label if A == "MAP" else tng}: total')
            for t in terms:
                ax0.plot(r, r ** 2 * w[t] * xi[f'{t}_{A}']['xi'], color=tcol[t], ls=ls,
                         label=tlab[t] if A == 'MAP' else None)
        ax0.set_title(f'$n = {n:.0e}$: N = {N}, f = {f:.3f}', fontsize=11)
        ax0.legend(fontsize=7, loc='upper right')

        # fractional difference budget (xi_MAP - xi_TNG) / xi_TNG
        ax1.axhspan(-sigma_sys, sigma_sys, color='0.85', lw=0)
        v, e = _jk_combine(lambda a, b: a / b - 1, xi['MAP'], xi['TNG'])
        ax1.plot(r, v, color='k', lw=2, label='total')
        ax1.fill_between(r, v - e, v + e, color='k', alpha=0.2, lw=0)
        budget = {}
        for t in terms:
            bv, be = _jk_combine(lambda a, b, c, wt=w[t]: wt * (a - b) / c, xi[f'{t}_MAP'], xi[f'{t}_TNG'], xi['TNG'])
            budget[t] = (bv, be)
            ax1.plot(r, bv, color=tcol[t], label=t)
            ax1.fill_between(r, bv - be, bv + be, color=tcol[t], alpha=0.2, lw=0)
        ax1.axhline(0, color='0.3', lw=0.8)
        ax1.legend(fontsize=7, ncol=4, loc='lower left')
        if budget_ylim is not None:
            ax1.set_ylim(*budget_ylim)

        # the direct test: unique sets against the same shared set
        ax2.axhspan(1 - sigma_sys, 1 + sigma_sys, color='0.85', lw=0)
        tv, te = _jk_combine(lambda a, b: a / b, xi['UMAP_x_CTNG'], xi['CU_TNG'])
        cv, ce = _jk_combine(lambda a, b: a / b, xi['CC_MAP'], xi['CC_TNG'])
        ax2.errorbar(r, tv, te, color='#f47230', marker='o', ms=3, capsize=2,
                     label=r'$\xi(U_{\rm MAP}\times C_{\rm TNG})\,/\,\xi(U_{\rm TNG}\times C_{\rm TNG})$')
        ax2.plot(r, cv, color='#257de0', label=r'$\xi(C_{\rm MAP})\,/\,\xi(C_{\rm TNG})$')
        ax2.fill_between(r, cv - ce, cv + ce, color='#257de0', alpha=0.2, lw=0)
        ax2.axhline(1, color='0.3', lw=0.8)
        ax2.legend(fontsize=7, loc='upper left')
        if ratio_ylim is not None:
            ax2.set_ylim(*ratio_ylim)
        ax2.set_xlabel(r'$r\ [h^{-1}{\rm Mpc}]$')
        ax2.set_xscale('log')
        g = np.isfinite(tv) & np.isfinite(te) & (te > 0)
        chi2 = float(np.sum(((tv[g] - 1) / te[g]) ** 2))
        chi2_sys = float(np.sum(((tv[g] - 1) ** 2 / (te[g] ** 2 + sigma_sys ** 2))))

        out[n] = dict(N=N, f=f, NC=NC, NU=NU, w=w, sources=src, recon_resid=resid, r=r, edges=edges, xi=xi,
                      budget=budget, unique_cross_ratio=(tv, te), shared_ratio=(cv, ce), chi2=chi2,
                      chi2_sys=chi2_sys, dof=int(g.sum()), idx=dict(S_MAP=iM, S_TNG=iT, C_MAP=CM, C_TNG=CT,
                                                                    U_MAP=UM, U_TNG=UT))
    axes[0, 0].set_ylabel(r'$r^2\,w_X\,\xi_X\ [h^{-2}{\rm Mpc}^2]$')
    axes[1, 0].set_ylabel(r'$(\xi_{\rm MAP} - \xi_{\rm TNG})\,/\,\xi_{\rm TNG}$')
    axes[2, 0].set_ylabel('ratio')
    fig.suptitle(f'Shared / unique decomposition: {map_label} multiplicity vs {tng} stellar mass\n'
                 f'z = {sub_match["redshift"]:.3f}; MAP solid, {tng} dashed; grey band $\\pm${sigma_sys:g}' + title)
    save, str_identifier = resolve_save(save, str_identifier)
    if save:
        save_figure(fig, 'shared_unique_decomposition', str_identifier)
    plt.show()

    for n, d in out.items():
        s = d['sources']
        print(f"n = {n:.0e}: N = {d['N']}, shared f = {d['f']:.3f} (N_C = {d['NC']}: {s['shared_cen']} TNG centrals, "
              f"{s['shared_sat']} satellites), unique N_U = {d['NU']} per sample; "
              f"weights CC/CU/UU = {d['w']['CC']:.3f}/{d['w']['CU']:.3f}/{d['w']['UU']:.3f}; "
              f"decomposition residual {d['recon_resid']:.1e}")
        print(f"   U_MAP: {s['UMAP_none']} no {tng} counterpart, counterpart below the M* cut: "
              f"{s['UMAP_below_cen']} centrals, {s['UMAP_below_sat']} satellites")
        print(f"   U_{tng}: no MAP counterpart: {s['UTNG_none_cen']} centrals, {s['UTNG_none_sat']} satellites; "
              f"counterpart below the multiplicity cut: {s['UTNG_below_cen']} centrals, {s['UTNG_below_sat']} "
              f"satellites")
        print(f"   xi(U_MAP x C_TNG) / xi(U_TNG x C_TNG) vs 1: chi2 = {d['chi2']:.1f} (jackknife only), "
              f"{d['chi2_sys']:.1f} (with sigma_sys = {sigma_sys:g}) for {d['dof']} bins")
    return fig, out


# --------------------------------------------------------------------------- #
# Secondary (assembly-bias) dependence of the central's mass at fixed halo mass
# --------------------------------------------------------------------------- #
def central_log_mass_per_halo(match=None, subs=None, n_halos=None):
    """Per-halo log10 mass of the central object, NaN where there is none.

    ``match`` (``match_maps_to_tng_halos``): the halo's highest-multiplicity MAP, multiplicity x particle mass.
    ``subs`` (``load_tng_subhalo_masses``) and ``n_halos``: the halo's GroupFirstSub stellar mass (NaN if 0 or
    flagged out).
    """
    if match is not None:
        hc = match['halo_central']
        out = np.full(hc.size, np.nan)
        ok = hc >= 0
        out[ok] = np.log10(match['map_mult'][hc[ok]] * match['Mp'])
        return out
    out = np.full(int(n_halos), np.nan)
    c = subs['is_central'] & (subs['mstar'] > 0)
    out[subs['grnr'][c]] = np.log10(subs['mstar'][c])
    return out


def tng_vmax_over_v200(basePath, snapno):
    """Per halo, log10(Vmax / V200c) of its GroupFirstSub: the concentration proxy (Prada et al. 2012), with
    V200c = sqrt(G M200c / R200c) in physical units. NaN without a first subhalo or an R200c.

    Dark-matter-only runs only: in a TNG hydro run ``SubhaloVmax`` includes the central black hole, and for group
    and cluster centrals it peaks at 1-4 kpc at 5000-15000 km/s (TNG300-3, snap 84), so it says nothing about the
    halo. Use ``tng_dm_halfmass_concentration`` there."""
    hdr = il.groupcat.loadHeader(basePath, snapno)
    grp = il.groupcat.loadHalos(basePath, snapno, fields=['GroupFirstSub', 'Group_M_Crit200', 'Group_R_Crit200'])
    vmax = il.groupcat.loadSubhalos(basePath, snapno, fields=['SubhaloVmax'])
    fs = grp['GroupFirstSub']
    M, R = grp['Group_M_Crit200'] * 1e10, grp['Group_R_Crit200'] * hdr['Time']     # Msun/h, physical kpc/h
    out = np.full(fs.size, np.nan)
    ok = (fs >= 0) & (M > 0) & (R > 0)
    v200 = np.sqrt(G_KPC * M[ok] / R[ok])
    with np.errstate(divide='ignore'):
        out[ok] = np.log10(vmax[fs[ok]] / v200)
    out[~np.isfinite(out)] = np.nan
    return out


def tng_dm_halfmass_concentration(basePath, snapno):
    """Per halo, log10(R200c / r_half,DM) of its GroupFirstSub (r_half,DM: ``SubhaloHalfmassRadType`` of the dark
    matter): a concentration proxy that uses only the dark matter, so it is usable in hydro runs. Larger = more
    concentrated. Checked on TNG300-3 (snap 84): the hydro value tracks the dark-run counterpart's with correlation
    0.56-0.74 for log M200c = 11.5-13.5 and no offset (< 0.015 dex), falling to 0.3 above 1e14. NaN without a first
    subhalo, an R200c or a DM half-mass radius."""
    dm = il.snapshot.partTypeNum('dm')
    grp = il.groupcat.loadHalos(basePath, snapno, fields=['GroupFirstSub', 'Group_R_Crit200'])
    rh = il.groupcat.loadSubhalos(basePath, snapno, fields=['SubhaloHalfmassRadType'])[:, dm]
    fs, R = grp['GroupFirstSub'], grp['Group_R_Crit200']
    out = np.full(fs.size, np.nan)
    ok = (fs >= 0) & (R > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        out[ok] = np.log10(R[ok] / rh[fs[ok]])
    out[~np.isfinite(out)] = np.nan
    return out


def tng_dark_secondaries(basePath, snapno, dark_basePath, matching_path=None, method='SubLink'):
    """Baryon-free secondary properties of each hydro halo, from its central's dark-run counterpart.

    Hydro halo -> its GroupFirstSub -> the dark subhalo (``subhalo_matching_to_dark.hdf5``, ``method``; default
    ``<dark run>/postprocessing/``) -> kept only if that dark subhalo is itself the first subhalo of its dark
    group. Then ``log_vmax_v200`` (dark Vmax over the dark group's V200c, as ``tng_vmax_over_v200``),
    ``log_r200_rhalf`` (as ``tng_dm_halfmass_concentration``, on the dark run) and
    ``snap_half`` (half-mass formation snapshot of the dark subhalo, ``utilities.tng_half_mass_snap``, NaN where
    censored). Returns a dict of per-hydro-halo arrays plus ``n_matched``.
    """
    from match_maps_to_tng import load_subhalo_matching_to_dark
    from utilities import tng_half_mass_snap
    fs = il.groupcat.loadHalos(basePath, snapno, fields=['GroupFirstSub'])
    n_sub = il.groupcat.loadHeader(basePath, snapno)['Nsubgroups_Total']
    mp = matching_path or str(Path(dark_basePath).parent / 'postprocessing' / 'subhalo_matching_to_dark.hdf5')
    dark_of = load_subhalo_matching_to_dark(mp, snapno, n_sub, method=method)
    dgrp = il.groupcat.loadHalos(dark_basePath, snapno, fields=['GroupFirstSub'])
    dgrnr = il.groupcat.loadSubhalos(dark_basePath, snapno, fields=['SubhaloGrNr'])
    dlv = tng_vmax_over_v200(dark_basePath, snapno)
    dlc = tng_dm_halfmass_concentration(dark_basePath, snapno)
    form = tng_half_mass_snap(dark_basePath, snapno)
    d = np.where(fs >= 0, dark_of[np.maximum(fs, 0)], -1)
    ok = d >= 0
    ok[ok] = dgrp[dgrnr[d[ok]]] == d[ok]                          # dark counterpart is a dark central
    lv = np.full(fs.size, np.nan)
    lc = np.full(fs.size, np.nan)
    sh = np.full(fs.size, np.nan)
    lv[ok] = dlv[dgrnr[d[ok]]]
    lc[ok] = dlc[dgrnr[d[ok]]]
    s = form['snap_half'][d[ok]].astype(float)
    s[form['censored'][d[ok]]] = np.nan
    sh[ok] = s
    print(f'{np.count_nonzero(ok)} of {fs.size} hydro halos have a central dark counterpart ({method})')
    return dict(log_vmax_v200=lv, log_r200_rhalf=lc, snap_half=sh, n_matched=int(ok.sum()))


def _partial_spearman(y, x, m):
    """Spearman correlation of y and x with m partialled out: (r_yx - r_ym r_xm) / sqrt((1 - r_ym^2)(1 - r_xm^2))."""
    from scipy.stats import rankdata
    R = np.corrcoef(np.vstack([rankdata(y), rankdata(x), rankdata(m)]))
    ryx, rym, rxm = R[0, 1], R[0, 2], R[1, 2]
    return (ryx - rym * rxm) / np.sqrt((1 - rym ** 2) * (1 - rxm ** 2))


def central_secondary_correlation(halo_lm, centrals, secondaries, xedges, ref, min_halos=100, n_boot=200, seed=0,
                                  title='', save=False, str_identifier=''):
    """Do two central-object masses depend on a secondary halo property in the same way at fixed halo mass?

    ``halo_lm``: log10 halo mass per halo. ``centrals``: {label: per-halo log10 mass of the central object, NaN if
    none} (``central_log_mass_per_halo``). ``secondaries``: {name: (per-halo values, axis label)}, e.g.
    log Vmax/V200c or a formation snapshot. For each secondary, only halos with a finite value in every array are
    used, so every sample is measured on the same halos.

    In each halo-mass bin: the partial Spearman correlation rho(log M_central, secondary | log M_halo), i.e. rank
    correlation with the residual halo-mass trend inside the bin removed. If the two selections tracked the
    secondary property alike, rho would agree in every bin. Errors: ``n_boot`` bootstrap resamplings of the bin's
    halos, the same resampling for every sample, so the difference rho - rho_ref has its own (paired) error.
    Bins with fewer than ``min_halos`` halos are skipped.

    Figure: one column per secondary; top rho per sample, bottom rho - rho_ref. Printed per sample and secondary:
    the inverse-variance-weighted mean difference and its significance, and chi^2 of the differences against 0.
    Returns ``(fig, out)``, ``out[name][label]`` = dict(x, rho, err, drho, derr).
    """
    rng = np.random.default_rng(seed)
    x = 0.5 * (xedges[1:] + xedges[:-1])
    labels = list(centrals)
    colors = ['k', '#257de0', '#f47230', '#00b894']
    fig, axes = plt.subplots(2, len(secondaries), figsize=(5.2 * len(secondaries), 6.8), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=(2, 1.2)), constrained_layout=True)
    out = {}
    for j, (name, (sec, xlabel)) in enumerate(secondaries.items()):
        good = np.isfinite(halo_lm) & np.isfinite(sec)
        for lab in labels:
            good &= np.isfinite(centrals[lab])
        ib = np.digitize(halo_lm, xedges) - 1
        res = {lab: dict(x=x, rho=np.full(x.size, np.nan), err=np.full(x.size, np.nan),
                         drho=np.full(x.size, np.nan), derr=np.full(x.size, np.nan), n=np.zeros(x.size, int))
               for lab in labels}
        for k in range(x.size):
            h = np.nonzero(good & (ib == k))[0]
            if h.size < min_halos:
                continue
            rho = {lab: _partial_spearman(centrals[lab][h], sec[h], halo_lm[h]) for lab in labels}
            boot = {lab: np.empty(n_boot) for lab in labels}
            for b in range(n_boot):
                hb = h[rng.integers(0, h.size, h.size)]
                for lab in labels:
                    boot[lab][b] = _partial_spearman(centrals[lab][hb], sec[hb], halo_lm[hb])
            for lab in labels:
                res[lab]['rho'][k], res[lab]['err'][k], res[lab]['n'][k] = rho[lab], np.std(boot[lab]), h.size
                res[lab]['drho'][k] = rho[lab] - rho[ref]
                res[lab]['derr'][k] = np.std(boot[lab] - boot[ref])
        out[name] = res
        for c, lab in enumerate(labels):
            col = colors[c % 4]
            d = res[lab]
            axes[0, j].errorbar(x, d['rho'], d['err'], color=col, marker='o', ms=3, capsize=2, label=lab)
            if lab != ref:
                axes[1, j].errorbar(x, d['drho'], d['derr'], color=col, marker='o', ms=3, capsize=2)
        axes[0, j].axhline(0, color='0.3', lw=0.8)
        axes[1, j].axhline(0, color='0.3', lw=0.8)
        axes[0, j].set_title(f'secondary: {xlabel}', fontsize=11)
        axes[0, j].legend(fontsize=8)
        axes[1, j].set_xlabel(r'$\log_{10} M_{\rm 200c}$ host [$M_\odot/h$]')
    axes[0, 0].set_ylabel(r'$\rho_S(\log M_{\rm cen},\ X \mid M_{\rm halo})$')
    axes[1, 0].set_ylabel(f'$-$ {ref}')
    fig.suptitle('Central mass vs secondary halo property at fixed halo mass (partial Spearman, paired bootstrap)'
                 + title)
    save, str_identifier = resolve_save(save, str_identifier)
    if save:
        save_figure(fig, 'central_secondary_correlation', str_identifier)
    plt.show()

    for name, res in out.items():
        for lab in labels:
            if lab == ref:
                continue
            d = res[lab]
            g = np.isfinite(d['drho']) & (d['derr'] > 0)
            if not g.any():
                print(f'{name}, {lab}: no bins')
                continue
            wgt = 1 / d['derr'][g] ** 2
            mean = np.sum(wgt * d['drho'][g]) / wgt.sum()
            err = 1 / np.sqrt(wgt.sum())
            chi2 = np.sum((d['drho'][g] / d['derr'][g]) ** 2)
            print(f"{name}: {lab} - {ref}: weighted mean drho = {mean:+.4f} +- {err:.4f} ({mean / err:+.1f} sigma); "
                  f"chi2 vs 0 = {chi2:.1f} for {g.sum()} bins; rho_ref range {np.nanmin(res[ref]['rho']):+.3f} to "
                  f"{np.nanmax(res[ref]['rho']):+.3f}")
    return fig, out
