"""Object-by-object matching of MAPs (a ``run_group_scan.py --save-scan`` run) to HBT-HERONS subhaloes of the same
simulation, using the trajectory matcher of ``map_by_map_comparison`` unchanged.

``prepare`` builds a context in the format ``map_by_map_comparison.match`` expects, with run A = MAPs and run B = HBT::

    import map_hbt_matching as mhm, map_by_map_comparison as mbm
    ctx = mhm.prepare(scan_dir, hbt_dir, z=0., n_lookback=8)      # ~2-3 min: reads n_lookback + 1 HBT snapshots
    res = mbm.match(ctx)                                          # tiers, size-scaled RMS trajectory distance, 1x1
    mhm.plot_match_rate(ctx, res); mhm.plot_mass_relation(ctx, res); mhm.confusion(ctx, res)

What makes the two finders matchable on the same footing:

* Epochs. The HBT snapshots are the MAP timeslice epochs (same index, |dz| < 1e-6, checked in ``prepare``), so a
  history column j is epoch k - j for both finders and ``traj_features`` compares the same times.
* Frames. HBT positions are shifted by +BoxSize/2 relative to the MAP frame (``abacus_to_hbt.py``); ``prepare``
  undoes this, and both runs are stored in the centred MAP frame ([-L/2, L/2)) like the MapLog positions.
* Histories. A MAP history is its scan track (``pos.npy`` / ``scan.npz``): the survivor of a merger keeps its track,
  so the history does not stop at mergers (``minor_frac`` does not apply). An HBT history is its ``TrackId``, which is
  persistent and, at every snapshot, the row index after sorting; a track born later is absent (epoch -1) earlier.
  HBT position = ``ComovingMostBoundPosition``; for an orphan that is its tracer particle.
* Size. The linking scale is ``halo_radius`` of the LARGER object's mass at each epoch. HBT mass is ``LastMaxMass`` in
  particles by default (``hbt_mass='peak'``), which like a MAP multiplicity never decreases, so stripping does not
  shrink the radius of a satellite; ``'bound'`` uses ``Nbound`` and so can never match an orphan (mass 0).
* Matching uses positions only. Velocities (MAP: ``vel.npy`` from the forest, physical peculiar km/s; HBT:
  ``PhysicalMostBoundVelocity``, the same convention via the swiftsim snapshots) are carried for the residuals
  ``mp_dv``; without ``vel.npy`` the MAP velocities are NaN.
"""
import glob
import json
import time
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import group_finding as gf

HBT_PARTICLE_MASS = 0.1737   # 1e10 Msun/h, n800
MAP_CLASSES = ['central', 'infalling', 'orbiting']
HBT_CLASSES = ['central', 'satellite', 'orphan satellite', 'orphan central', 'orphan in no FOF group']


def _hbt_files(hbt_dir, snap):
    fs = sorted(glob.glob(f'{hbt_dir}/{snap:03d}/SubSnap_{snap:03d}.*.hdf5'))
    if not fs:
        raise FileNotFoundError(f'no SubSnap files for snapshot {snap} in {hbt_dir}')
    return fs


def _read_hbt(hbt_dir, snap, fields):
    parts = []
    for f in _hbt_files(hbt_dir, snap):
        with h5py.File(f) as h:
            parts.append(h['Subhalos'].fields(list(fields))[:])
    s = np.concatenate(parts)
    o = np.argsort(s['TrackId'])
    s = s[o]
    if not np.array_equal(s['TrackId'], np.arange(len(s))):
        raise RuntimeError(f'snapshot {snap}: TrackId is not 0..N-1 after sorting')
    return s


def _scale_factor(hbt_dir, snap):
    with h5py.File(_hbt_files(hbt_dir, snap)[0]) as h:
        return float(h['Cosmology/ScaleFactor'][0])


def hbt_class(rank, host, nbound):
    """Index into HBT_CLASSES."""
    orphan = nbound == 0
    c = np.where(rank == 0, 0, 1)
    c = np.where(orphan & (rank > 0), 2, c)
    c = np.where(orphan & (rank == 0), 3, c)
    return np.where(orphan & (host < 0), 4, c)


def prepare(scan_dir, hbt_dir, z=0., k=None, n_lookback=8, orphans=True, hbt_mass='peak', min_mult=None,
            particle_mass=HBT_PARTICLE_MASS, verbose=True):
    """Context for ``map_by_map_comparison.match``: run A = every MAP alive at epoch ``k`` (or the epoch nearest
    ``z``), run B = every HBT subhalo at the same snapshot (``orphans=False`` drops ``Nbound == 0``), each with a
    history over the current epoch and ``n_lookback`` earlier ones. ``min_mult`` cuts both runs on their own current
    mass (MAP mult, HBT mass per ``hbt_mass``) -- leave it None to match everything. Extra per-object arrays:
    LA['cls'] (index into MAP_CLASSES), LA['row'] (scan track index), LA['top'] (scan index of its top host);
    LB['cls'] (HBT_CLASSES), LB['track'], LB['nbound'], LB['peak'], LB['host'], LB['rank']."""
    t0 = time.time()
    scan_dir = Path(scan_dir)
    d = np.load(scan_dir / 'scan.npz')
    meta = json.loads((scan_dir / 'pos_meta.json').read_text())
    L, NP = float(meta['BoxSize']), float(meta['NP'])
    zs = d['redshift']
    K = len(zs)
    if k is None:
        k = int(np.argmin(np.abs(zs - z)))
    k %= K
    if k - n_lookback < 0:
        raise ValueError(f'n_lookback={n_lookback} reaches before epoch 0 from k={k}')
    ks = k - np.arange(n_lookback + 1)                           # history column j = epoch k - j
    zh = np.array([1. / _scale_factor(hbt_dir, s) - 1. for s in ks])
    if np.abs(zh - zs[ks]).max() > 1e-4:
        raise RuntimeError(f'HBT snapshot redshifts {zh} do not match the MAP epochs {zs[ks]}')

    # ---- MAPs
    S = d['status'][:, ks]
    alive_h = (S >= gf.STATUS_CENTRAL) & (S <= gf.STATUS_ORBITING)
    multh = d['mult'][:, ks]
    selA = alive_h[:, 0] & (True if min_mult is None else multh[:, 0] >= min_mult)
    rowA = np.flatnonzero(selA)

    class _S:
        pass
    sc = _S()
    sc.host, sc.status = d['host'][:, k:k + 1], d['status'][:, k:k + 1]
    top = gf.top_host(sc, 0)
    pos_all = np.load(scan_dir / 'pos.npy', mmap_mode='r')
    posA_h = np.asarray(pos_all[:, ks[-1]:k + 1])[rowA][:, ::-1]  # (NA, nl+1, 3), column 0 = epoch k
    epA = np.where(alive_h[rowA], ks[None, :], -1).astype(np.int16)
    mA_h = np.where(alive_h[rowA], multh[rowA], 0.).astype(np.float32)
    posA_h = np.where(alive_h[rowA][..., None], posA_h, np.nan).astype(np.float32)
    if (scan_dir / 'vel.npy').exists():          # write with population_stats.cache_map_positions(fields=('vel',))
        velA_h = np.asarray(np.load(scan_dir / 'vel.npy', mmap_mode='r')[:, ks[-1]:k + 1])[rowA][:, ::-1]
        velA_h = np.where(alive_h[rowA][..., None], velA_h, np.nan).astype(np.float32)
    else:
        velA_h = np.full(posA_h.shape, np.nan, np.float32)
        if verbose:
            print('no vel.npy in the scan directory: MAP velocities are NaN')
    LA = dict(tag='MAP', z=float(zs[k]), step=k, pos=posA_h[:, 0].astype(np.float64),
              vel=velA_h[:, 0].astype(np.float64), mult=mA_h[:, 0].astype(np.float64),
              dens=np.full(len(rowA), np.nan), sigv=np.full(len(rowA), np.nan),
              cls=S[rowA, 0].astype(np.int8), row=rowA, top=top[rowA])
    HA = dict(pos=posA_h, vel=velA_h, mult=mA_h, epoch=epA,
              kind=np.where(epA >= 0, 3, -1).astype(np.int8), truncated=np.zeros(len(rowA), bool),
              n_minor=np.zeros(len(rowA), np.int16))
    del S, multh, alive_h
    if verbose:
        print(f'MAPs: epoch {k} (z = {zs[k]:.4f}), {len(rowA)} alive ({time.time() - t0:.0f} s)')

    # ---- HBT
    cur = _read_hbt(hbt_dir, ks[0], ('TrackId', 'Rank', 'HostHaloId', 'Nbound', 'LastMaxMass',
                                     'ComovingMostBoundPosition', 'PhysicalMostBoundVelocity'))
    peak = cur['LastMaxMass'] / particle_mass
    massB = peak if hbt_mass == 'peak' else cur['Nbound'].astype(np.float64)
    if hbt_mass not in ('peak', 'bound'):
        raise ValueError("hbt_mass must be 'peak' or 'bound'")
    selB = np.ones(len(cur), bool)
    if not orphans:
        selB &= cur['Nbound'] > 0
    if min_mult is not None:
        selB &= massB >= min_mult
    trB = np.flatnonzero(selB)
    NB_ = len(trB)
    posB_h = np.full((NB_, n_lookback + 1, 3), np.nan, np.float32)
    velB_h = np.full((NB_, n_lookback + 1, 3), np.nan, np.float32)
    mB_h = np.zeros((NB_, n_lookback + 1), np.float32)
    epB = np.full((NB_, n_lookback + 1), -1, np.int16)
    for j, s in enumerate(ks):
        h = cur if j == 0 else _read_hbt(hbt_dir, s, ('TrackId', 'Nbound', 'LastMaxMass', 'ComovingMostBoundPosition',
                                                       'PhysicalMostBoundVelocity'))
        there = trB < len(h)
        t = trB[there]
        p = h['ComovingMostBoundPosition'][t] - L / 2                 # undo the HBT +L/2 shift
        posB_h[there, j] = p - L * np.round(p / L)                    # centred frame, like the MAP positions
        velB_h[there, j] = h['PhysicalMostBoundVelocity'][t]
        mB_h[there, j] = (h['LastMaxMass'][t] / particle_mass) if hbt_mass == 'peak' else h['Nbound'][t]
        epB[there, j] = s
        if verbose:
            print(f'  HBT snapshot {s}: {there.sum()} of {NB_} tracks exist ({time.time() - t0:.0f} s)')
    c = cur[trB]
    LB = dict(tag='HBT', z=float(zh[0]), step=k, pos=posB_h[:, 0].astype(np.float64),
              vel=velB_h[:, 0].astype(np.float64), mult=mB_h[:, 0].astype(np.float64),
              dens=np.full(NB_, np.nan), sigv=np.full(NB_, np.nan),
              cls=hbt_class(c['Rank'], c['HostHaloId'], c['Nbound']).astype(np.int8), track=trB,
              nbound=c['Nbound'].astype(np.float64), peak=peak[trB], host=c['HostHaloId'], rank=c['Rank'])
    HB = dict(pos=posB_h, vel=velB_h, mult=mB_h, epoch=epB, kind=np.where(epB >= 0, 3, -1).astype(np.int8),
              truncated=np.zeros(NB_, bool), n_minor=np.zeros(NB_, np.int16))

    pA = (LA['pos'] + L / 2) % L;  pA[pA >= L] = 0.
    pB = (LB['pos'] + L / 2) % L;  pB[pB >= L] = 0.
    if verbose:
        mb = [20, 30, 50, 100, 300, 1000, 1e4, np.inf]
        ca, cb = np.histogram(LA['mult'], mb)[0], np.histogram(LB['mult'], mb)[0]
        print(f'\n{"mass [particles]":>16s} {"MAP":>9s} {"HBT":>9s}   (HBT mass: {hbt_mass})')
        for lo, hi, a, b in zip(mb[:-1], mb[1:], ca, cb):
            print(f'{f"[{lo:g}, {hi:g})":>16s} {a:9d} {b:9d}')
        print(f'{"total":>16s} {len(rowA):9d} {NB_:9d}')
        print('MAP: ' + ', '.join(f'{n} {np.sum(LA["cls"] == i)}' for i, n in enumerate(MAP_CLASSES)))
        print('HBT: ' + ', '.join(f'{n} {np.sum(LB["cls"] == i)}' for i, n in enumerate(HBT_CLASSES)))
        print(f'prepared in {time.time() - t0:.0f} s')
    return dict(L=L, cpd=0, mult_min=20., z_cmp=float(zs[k]), n_lookback=n_lookback, minor_frac=None, NP=NP,
                NA=len(rowA), NB=NB_, LA=LA, LB=LB, HA=HA, HB=HB, pA=pA, pB=pB, ippd=int(round(NP ** (1 / 3))),
                names=('MAP', 'HBT'), hbt_mass=hbt_mass, k=k, scan_dir=str(scan_dir), hbt_dir=str(hbt_dir))


# ----------------------------------------------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------------------------------------------

def confusion(ctx, res, normalize=None):
    """MAP class x HBT class counts of the matched pairs (pandas DataFrame), with the unmatched of each class in the
    last row / column. ``normalize='row'`` gives fractions per MAP class, ``'col'`` per HBT class."""
    import pandas as pd
    a, b = ctx['LA']['cls'][res['mp_ia']], ctx['LB']['cls'][res['mp_ib']]
    m = np.zeros((len(MAP_CLASSES) + 1, len(HBT_CLASSES) + 1), np.int64)
    np.add.at(m, (a, b), 1)
    m[-1, :-1] = np.bincount(ctx['LB']['cls'][res['outB'] > 0], minlength=len(HBT_CLASSES))
    m[:-1, -1] = np.bincount(ctx['LA']['cls'][res['outA'] > 0], minlength=len(MAP_CLASSES))
    df = pd.DataFrame(m, index=[f'MAP {c}' for c in MAP_CLASSES] + ['HBT unmatched'],
                      columns=[f'HBT {c}' for c in HBT_CLASSES] + ['MAP unmatched'])
    if normalize == 'row':
        df = df.div(df.sum(1), axis=0)
    elif normalize == 'col':
        df = df.div(df.sum(0), axis=1)
    return df


def _frac_in_bins(x, ok, bins):
    n = np.histogram(x, bins)[0]
    m = np.histogram(x[ok], bins)[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, m / n, np.nan), n


def plot_match_rate(ctx, res, nbins=30, min_count=50):
    """Matched fraction vs each object's own current mass, per class: MAPs (left, mult) and HBT (right, the matching
    mass; orphans have only a peak mass). Bins with fewer than ``min_count`` objects are not drawn."""
    LA, LB = ctx['LA'], ctx['LB']
    hi = max(LA['mult'].max(), LB['mult'].max())
    bins = np.logspace(np.log10(20), np.log10(hi * 1.01), nbins + 1)
    x = np.sqrt(bins[1:] * bins[:-1])
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, X, out, names, tag in ((axs[0], LA, res['outA'], MAP_CLASSES, 'MAP'),
                                   (axs[1], LB, res['outB'], HBT_CLASSES, 'HBT')):
        f, n = _frac_in_bins(X['mult'], out == 0, bins)
        ax.plot(x[n >= min_count], f[n >= min_count], 'k', lw=2, label=f'all: {np.mean(out == 0):.1%} of {len(out)}')
        for i, nm in enumerate(names):
            m = X['cls'] == i
            if not m.any():
                continue
            f, n = _frac_in_bins(X['mult'][m], out[m] == 0, bins)
            ax.plot(x[n >= min_count], f[n >= min_count], color=f'C{i}',
                    label=f'{nm}: {np.mean(out[m] == 0):.1%} of {m.sum()}')
        ax.set_xscale('log')
        ax.set_xlabel(f'{tag} mass [particles]' + (f" ({ctx['hbt_mass']})" if tag == 'HBT' else ' (multiplicity)'))
        ax.set_title(f'{tag}: fraction matched')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axs[0].set_ylabel('matched fraction')
    axs[0].set_ylim(0, 1.02)
    fig.suptitle(f'MAP <-> HBT matching at z = {ctx["z_cmp"]:.2f}')
    fig.tight_layout()
    return fig


def plot_mass_relation(ctx, res, nbins=60):
    """Matched pairs: HBT mass vs MAP multiplicity, with the median and 16-84% band per MAP bin and the 1:1 line.
    Left: HBT peak mass (``LastMaxMass``); right: HBT bound mass ``Nbound`` (orphans, Nbound = 0, left out and
    counted in the title). One row for HBT centrals, one for HBT satellites (incl. orphans)."""
    LA, LB = ctx['LA'], ctx['LB']
    ma, pk, nb = LA['mult'][res['mp_ia']], LB['peak'][res['mp_ib']], LB['nbound'][res['mp_ib']]
    cb = LB['cls'][res['mp_ib']]
    lo, hi = 20, max(ma.max(), pk.max()) * 1.05
    bins = np.logspace(np.log10(lo) - 0.05, np.log10(hi), nbins + 1)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    for r, (rlab, sel) in enumerate((('HBT centrals', cb == 0), ('HBT satellites (incl. orphans)', cb > 0))):
        for c, (clab, y) in enumerate((('HBT LastMaxMass', pk), ('HBT Nbound', nb))):
            ax = axs[r, c]
            ok = sel & (y > 0)
            if ok.sum() > 1:
                h = ax.hist2d(ma[ok], y[ok], bins=[bins, bins], norm=LogNorm(), cmap='viridis')
                xm = np.sqrt(bins[1:] * bins[:-1])
                idx = np.digitize(ma[ok], bins) - 1
                q = np.full((len(xm), 3), np.nan)
                for i in range(len(xm)):
                    v = y[ok][idx == i]
                    if len(v) >= 20:
                        q[i] = np.percentile(v, [16, 50, 84])
                ax.plot(xm, q[:, 1], 'r-', lw=1.5, label='median')
                ax.plot(xm, q[:, 0], 'r:', lw=1)
                ax.plot(xm, q[:, 2], 'r:', lw=1)
            ax.plot([lo, hi], [lo, hi], 'w--', lw=1, label='1:1')
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_facecolor('0.15')
            t = f'{rlab}: {ok.sum()} pairs'
            if c == 1:
                t += f' ({np.sum(sel & (y == 0))} orphans not shown)'
            ax.set_title(t, fontsize=9)
            ax.set_ylabel(f'{clab} [particles]')
            if r == 1:
                ax.set_xlabel('MAP multiplicity')
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle(f'matched MAP <-> HBT pairs at z = {ctx["z_cmp"]:.2f}')
    fig.tight_layout()
    return fig


def _pair_classes(ctx, res):
    """[(label, mask over matched pairs, colour)]: all, and the main MAP-class x HBT-class combinations."""
    a, b = ctx['LA']['cls'][res['mp_ia']], ctx['LB']['cls'][res['mp_ib']]
    return [('all matched', np.ones(len(a), bool), 'k'),
            ('MAP central - HBT central', (a == 0) & (b == 0), 'C0'),
            ('MAP infalling - HBT central', (a == 1) & (b == 0), 'C1'),
            ('MAP sat (infall/orbit) - HBT satellite', (a > 0) & (b == 1), 'C2'),
            ('MAP sat (infall/orbit) - HBT orphan', (a > 0) & (b >= 2), 'C3'),
            ('MAP central - HBT sat/orphan', (a == 0) & (b >= 1), 'C4')]


def plot_separations(ctx, res, nbins=60, min_pairs=20, mass_factor=4.5, so_delta=200.):
    """Histograms of the matched pairs' separation at the current epoch (HBT - MAP), per pair class: |dx| [kpc/h],
    |dx| / R_pair (halo radius of the larger mass, as in the matching), |dv| [km/s] and |dv| / V_pair with
    V_pair = sqrt(G M / R) of that same mass and radius (physical, so R is converted with a = 1/(1+z)). Densities in
    log bins (dN/dlog10 x normalised to each class), with each class's median marked. Velocities need ``vel.npy``.
    Returns ``(fig, data)``, data[label] = dict(dx, dxn, dv, dvn) arrays."""
    LA, LB = ctx['LA'], ctx['LB']
    ia, ib = res['mp_ia'], res['mp_ib']
    dx = np.linalg.norm(res['mp_dx'], axis=1) * 1e3                                   # kpc/h
    dv = np.linalg.norm(res['mp_dv'], axis=1)                                         # km/s
    m = np.maximum(LA['mult'][ia], LB['mult'][ib])
    hdr = dict(NP=ctx['NP'], BoxSize=ctx['L'])
    R = gf.halo_radius(m, ctx['z_cmp'], hdr, mass_factor=mass_factor, so_delta=so_delta)   # comoving Mpc/h
    G = 4.30091e-9                                                       # Mpc (km/s)^2 / Msun
    mp = HBT_PARTICLE_MASS * 1e10                                        # Msun/h per particle
    V = np.sqrt(G * mass_factor * m * mp / (R / (1 + ctx['z_cmp'])))    # km/s; h cancels
    q = dict(dx=dx, dxn=dx / (R * 1e3), dv=dv, dvn=dv / V)
    labels = {'dx': r'$|\Delta x|$ [$h^{-1}$kpc]', 'dxn': r'$|\Delta x| / R_{\rm pair}$',
              'dv': r'$|\Delta v|$ [km/s]', 'dvn': r'$|\Delta v| / V_{\rm pair}$'}
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
    data = {}
    for lab, sel, col in _pair_classes(ctx, res):
        data[lab] = {k: v[sel] for k, v in q.items()}
        if sel.sum() < min_pairs:
            continue
        for ax, (key, v) in zip(axs, q.items()):
            v = v[sel]
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            pos = v[v > 0]
            allv = q[key][np.isfinite(q[key]) & (q[key] > 0)]
            bins = np.logspace(*np.log10(np.percentile(allv, [0.05, 99.95])), nbins + 1)
            h, _ = np.histogram(pos, bins)
            ax.stairs(h / len(v) / np.diff(np.log10(bins)), bins, color=col, lw=2 if col == 'k' else 1.3,
                      label=f'{lab}: {len(v)}' + (f' ({np.mean(v == 0):.1%} at 0)' if np.any(v == 0) else ''))
            ax.axvline(np.median(v), color=col, ls=':', lw=1)
    for ax, key in zip(axs, q):
        ax.set_xscale('log')
        ax.set_xlabel(labels[key])
        ax.grid(alpha=0.3)
    axs[0].set_ylabel(r'$dN / d\log_{10} x$ / N (per class)')
    axs[0].legend(fontsize=7)
    if not np.isfinite(dv).any():
        for ax in axs[2:]:
            ax.text(0.5, 0.5, 'no MAP velocities\n(write vel.npy)', ha='center', transform=ax.transAxes)
    fig.suptitle(f'matched MAP <-> HBT pairs at z = {ctx["z_cmp"]:.2f}: separation at the current epoch '
                 '(dotted: medians)')
    fig.tight_layout()
    return fig, data
