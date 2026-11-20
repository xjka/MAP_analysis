"""Central / satellite population statistics for MAP group-finder runs, compared with HBT-HERONS.

Both finders are reduced to the same flat catalogue at one epoch (``map_catalog`` / ``hbt_catalog``): one row per
object with position, mass in PARTICLES, a central/satellite flag, the position of its TOP-LEVEL host (a central is
its own top host) and the host mass used for binning, ``top_mass``: by default the TOTAL mass of the group (central +
all its satellites; ``host_mass='group'``), else the central's own mass (``host_mass='central'``). Both are also
stored (``group_mass``, ``top_own_mass``). Every plot takes a list of catalogues and host-mass bin edges, so any
number of bins works::

    import population_stats as ps
    run = '/flare/Abacus/ajohnson/group_scan/AbacusAurora_rockV2_c000_ph390_n800_nocut2'
    hbt = '/flare/Abacus/ajohnson/hbt/AbacusAurora_rockV2_c000_ph390_n800/subcat_swiftsim'
    cats = [ps.map_catalog(run, z=0.), ps.hbt_catalog(hbt, z=0.)]
    edges = ps.host_edges(cats, n=4)    # log-spaced [min, max) group-mass bins; or any explicit array
    ps.plot_mass_functions(cats, edges)
    ps.plot_xi(cats)                                      # all centrals / satellites
    ps.plot_xi(cats, edges)                               # one colour per top-host bin
    ps.plot_radial(cats, edges)                           # scaled=True: r / R(top-host mass)

Mass conventions. A MAP's multiplicity never decreases (MAPs cannot be stripped), so a MAP satellite carries its
PEAK mass. The HBT catalogue therefore defaults to ``mass='peak'`` (``LastMaxMass`` / particle mass), the
like-for-like choice; ``mass='bound'`` uses the current ``Nbound``. Group masses sum the same definition, so a
MAP group mass (and the HBT default) adds up satellites' PEAK masses and overstates the group's current mass.

Satellite definitions. MAP: status orbiting, plus infalling unless ``infalling='drop'`` (infallers are already
grouped under their host by ``group_finding.top_host``). HBT: ``Rank > 0``, i.e. every non-central subhalo of a FOF
group, which includes objects that have not yet reached pericentre -- so ``infalling='satellite'`` is the closer
match. HBT orphans (``Nbound == 0``, tracked by their most-bound particle only) are KEPT by default: MAPs are never
disrupted, only merged, so an orphan is the closer analogue of a MAP satellite (``orphans=False`` drops them). With
``mass='bound'`` an orphan's mass is 0, so it then falls below any ``min_mult`` > 0.
"""
import glob
import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from astropy import units as u

import group_finding as gf
from utilities import get_xi

STYLES = ['-', '--', ':', '-.']


# ======================================================================================================
# catalogues
# ======================================================================================================

def _periodic_delta(a, b, box):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return d - box * np.round(d / box)


def _group_mass(top, mass, member):
    """(N,) total mass of each object's group: the sum of ``mass`` over every ``member`` sharing its top host
    (central included), broadcast back to every object."""
    tot = np.bincount(top, weights=np.where(member, mass, 0.).astype(np.float64), minlength=len(top))
    return tot[top]


def _subtree_mass(parent, mass, member, max_depth=64):
    """(N,) mass of each object plus everything nested under it (satellites, their satellites, ...), counting only
    ``member`` objects. ``parent``: (N,) immediate host row, with parent[i] == i for centrals / roots."""
    w = np.where(member, mass, 0.).astype(np.float64)
    S = w.copy()
    cur = parent.copy()
    act = cur != np.arange(len(cur))
    for _ in range(max_depth):
        if not act.any():
            return S
        S += np.bincount(cur[act], weights=w[act], minlength=len(S))
        nxt = parent[cur]
        act &= nxt != cur
        cur = nxt
    raise RuntimeError('host chain deeper than max_depth (cycle?)')


def _finish(name, z, box, NP, pos, mass, is_cen, top, member, keep, host_mass, extra=None, parent=None):
    """``top``: (N,) index of each object's top host; ``member``: objects that count toward a group's mass (the
    population before any ``min_mult`` cut); ``keep``: rows of the returned catalogue. ``parent``: (N,) immediate
    host row (centrals: themselves); adds the immediate-host fields ``ih_row``, ``ih_pos``, ``ih_vel``, ``r_ih``,
    ``ih_own_mass`` (the host's own mass), ``ih_mass`` (host + everything nested under it; for a central this is the
    group mass) and ``subtree_mass`` (the same for each object itself)."""
    own = mass[top].astype(np.float64)
    grp = _group_mass(top, mass, member)
    if host_mass not in ('group', 'central'):
        raise ValueError("host_mass must be 'group' or 'central'")
    cat = dict(name=name, z=float(z), box=float(box), NP=int(NP), host_mass=host_mass,
               pos=np.mod(pos[keep], box).astype(np.float64), mass=mass[keep].astype(np.float64),
               is_cen=is_cen[keep], top_pos=np.mod(pos[top][keep], box).astype(np.float64),
               top_mass=(grp if host_mass == 'group' else own)[keep],
               top_own_mass=own[keep], group_mass=grp[keep])
    cat['pos'][cat['pos'] >= box] = 0.
    cat['top_pos'][cat['top_pos'] >= box] = 0.
    cat['r_top'] = np.linalg.norm(_periodic_delta(cat['pos'], cat['top_pos'], box), axis=1)
    if extra:
        cat.update({k: v[keep] for k, v in extra.items()})
    if parent is not None:
        sub = _subtree_mass(parent, mass, member)
        cat.update(ih_row=parent[keep], ih_pos=np.mod(pos[parent][keep], box).astype(np.float64),
                   ih_own_mass=mass[parent][keep].astype(np.float64), ih_mass=sub[parent][keep],
                   subtree_mass=sub[keep])
        cat['ih_pos'][cat['ih_pos'] >= box] = 0.
        cat['r_ih'] = np.linalg.norm(_periodic_delta(cat['pos'], cat['ih_pos'], box), axis=1)
        if extra and 'vel' in extra:
            cat['ih_vel'] = extra['vel'][parent][keep]
    n_c, n_s = cat['is_cen'].sum(), (~cat['is_cen']).sum()
    print(f'{name} z={z:.3f}: {n_c} centrals, {n_s} satellites (f_sat {n_s / max(1, n_c + n_s):.3f})')
    return cat


def map_catalog(run_dir, k=None, z=None, min_mult=1, infalling='satellite', lower_limits='include', host_mass='group',
                name='MAP', velocities=True):
    """Flat catalogue of a ``run_group_scan.py --save-scan`` run at epoch ``k`` (or the epoch nearest ``z``).

    Needs ``pos.npy`` / ``pos_meta.json`` in ``run_dir`` (the forest positions, same track order as ``scan.npz``;
    write them with ``cache_map_positions``). ``min_mult`` cuts on each object's OWN multiplicity at that epoch,
    after the top hosts are found, so a satellite's top host is never lost to the cut. ``infalling``: 'satellite'
    or 'drop'. ``lower_limits``: 'include' or 'exclude' lower-limit orbiters (see ``gf.scan_masks``).
    ``host_mass``: what ``top_mass`` (the binning mass) is -- 'group' (default), the summed multiplicity of every
    member of the top host's group (central + its satellites, before the ``min_mult`` cut; satellites contribute
    their PEAK multiplicity, the only one a MAP has), or 'central', the central's own multiplicity.
    ``velocities``: also load ``vel`` / ``top_vel`` (physical peculiar km/s) from ``vel.npy`` when it exists (write it
    with ``cache_map_positions(fields=('vel',))``)."""
    run_dir = Path(run_dir)
    d = np.load(run_dir / 'scan.npz')
    meta = json.loads((run_dir / 'pos_meta.json').read_text())
    zs = d['redshift']
    if k is None:
        k = int(np.argmin(np.abs(zs - (0. if z is None else z))))
    k = k % len(zs)
    pos = np.asarray(np.load(run_dir / 'pos.npy', mmap_mode='r')[:, k])
    mult = d['mult'][:, k]

    class _S:  # the two fields top_host / scan_masks need
        pass
    sc = _S()
    sc.host, sc.status, sc.lower_reason = d['host'][:, k:k + 1], d['status'][:, k:k + 1], d['lower_reason'][:, k:k + 1]
    m = gf.scan_masks(sc, 0, lower_limits=lower_limits)
    top = gf.top_host(sc, 0)
    bad = m['exists'] & ~m['central'] & ~(sc.status[top, 0] == gf.STATUS_CENTRAL)
    if bad.any():
        raise RuntimeError(f'{bad.sum()} satellites whose top host is not a central at k={k}')
    if infalling == 'satellite':
        keep = m['exists']
    elif infalling == 'drop':
        keep = m['central'] | m['orbiting']
    else:
        raise ValueError("infalling must be 'satellite' or 'drop'")
    member = keep.copy()
    keep &= mult >= min_mult
    extra = dict(status=d['status'][:, k], track=np.arange(len(mult)), row=np.arange(len(mult)), top_row=top)
    if velocities and (run_dir / 'vel.npy').exists():
        vel = np.asarray(np.load(run_dir / 'vel.npy', mmap_mode='r')[:, k]).astype(np.float64)
        extra.update(vel=vel, top_vel=vel[top])
    parent = np.arange(len(mult))
    hk = sc.host[:, 0]
    isat = m['exists'] & ~m['central']
    parent[isat] = hk[isat]
    if (parent[isat] < 0).any():
        raise RuntimeError(f'{(parent[isat] < 0).sum()} satellites without an immediate host at k={k}')
    cat = _finish(name, zs[k], meta['BoxSize'], meta['NP'], pos, np.nan_to_num(mult), m['central'], top, member, keep,
                  host_mass, extra=extra, parent=parent)
    cat['census'] = dict(input_central=int(m['central'].sum()), input_satellite=int((m['exists'] & ~m['central']).sum()),
                         input_note='alive MAPs (not absorbed) before cuts; satellite = orbiting + infalling')
    cat['run_dir'], cat['k'] = str(run_dir), int(k)
    return cat


def hbt_catalog(hbt_dir, snap=None, z=None, mass='peak', min_mult=1, orphans=True, host_mass='group', box=None,
                NP=None, name='HBT'):
    """Flat catalogue of an HBT-HERONS ``SubSnap`` at snapshot ``snap`` (or nearest ``z``, from snapshotlist.txt /
    ``../snapshots.txt`` entries like ``99 z0.000``). Centrals are ``Rank == 0`` (including field subhalos with
    ``HostHaloId == -1``); a satellite's top host is the ``Rank == 0`` subhalo of its FOF group. Positions are
    ``ComovingMostBoundPosition``. ``mass``: 'peak' (``LastMaxMass``) or 'bound' (``Nbound``), in particles.
    ``host_mass``: 'group' (default), the sum of ``mass`` over every kept subhalo of the FOF group (orphans included
    when ``orphans=True``), or 'central', the Rank-0 subhalo's own ``mass``."""
    hbt_dir = Path(hbt_dir)
    if snap is None:
        zmap = {}
        for line in (hbt_dir.parent / 'snapshots.txt').read_text().split('\n'):
            if line.strip():
                i, tag = line.split()
                zmap[int(i)] = float(tag.lstrip('z'))
        snap = min(zmap, key=lambda i: abs(zmap[i] - (0. if z is None else z)))
        z = zmap[snap]
    files = sorted(glob.glob(str(hbt_dir / f'{snap:03d}' / f'SubSnap_{snap:03d}.*.hdf5')))
    if not files:
        raise FileNotFoundError(f'no SubSnap files for snapshot {snap} under {hbt_dir}')
    cols = ['Nbound', 'Mbound', 'HostHaloId', 'Rank', 'LastMaxMass', 'ComovingMostBoundPosition', 'TrackId',
            'PhysicalMostBoundVelocity', 'NestedParentTrackId']
    a = {c: [] for c in cols}
    for f in files:
        with h5py.File(f, 'r') as h:
            s = h['Subhalos']
            for c in cols:
                a[c].append(s.fields(c)[:])
            om = float(h['Cosmology/OmegaM0'][0])
    a = {c: np.concatenate(v) for c, v in a.items()}
    nb = a['Nbound']
    ok = nb > 0
    pmass = np.median(a['Mbound'][ok] / nb[ok])
    if mass == 'peak':
        M = a['LastMaxMass'] / pmass
    elif mass == 'bound':
        M = nb.astype(np.float64)
    else:
        raise ValueError("mass must be 'peak' or 'bound'")
    host, rank = a['HostHaloId'], a['Rank']
    is_cen = rank == 0
    top = np.arange(len(host))
    cen = np.flatnonzero(is_cen & (host >= 0))
    lut = np.full(host.max() + 1, -1, np.int64)
    lut[host[cen]] = cen
    sat = ~is_cen
    top[sat] = lut[host[sat]]
    if (top < 0).any():
        raise RuntimeError(f'{(top < 0).sum()} HBT satellites without a Rank-0 subhalo in their FOF group')
    pos = a['ComovingMostBoundPosition'].astype(np.float64)
    if box is None:
        box = float(np.ceil(pos.max()))
    # abacus_to_hbt.py writes particles shifted by +box/2 (Abacus [-L/2, L/2) -> HBT [0, L)); undo it so HBT and MAP
    # positions share one frame (both are wrapped to [0, L) in _finish). Within-catalogue statistics don't care.
    pos = pos - box / 2.
    if NP is None:   # particle count from the particle mass: NP = Omega_m rho_crit V / m_p, rounded to a cube
        NP = int(round((om * 2.775366e11 * box ** 3 / (pmass * 1e10)) ** (1 / 3))) ** 3
    member = orphans | ok
    keep = (M >= min_mult) & member
    # immediate host: the nested parent subhalo (TrackId -> row); satellites without one fall back to the top host
    tlut = np.full(a['TrackId'].max() + 1, -1, np.int64)
    tlut[a['TrackId']] = np.arange(len(M))
    npt = a['NestedParentTrackId']
    parent = top.copy()
    hasp = sat & (npt >= 0)
    parent[hasp] = np.where(tlut[npt[hasp]] >= 0, tlut[npt[hasp]], top[hasp])
    n_fb = int((sat & ~hasp).sum())
    if n_fb:
        print(f'{name}: {n_fb} satellites without a nested parent; immediate host = top host')
    cat = _finish(f'{name} ({mass})' if mass != 'peak' else name, z, box, NP, pos, M, is_cen, top, member, keep,
                  host_mass, extra=dict(nbound=nb, track=a['TrackId'], row=np.arange(len(M)), top_row=top,
                                        vel=a['PhysicalMostBoundVelocity'].astype(np.float64),
                                        top_vel=a['PhysicalMostBoundVelocity'][top].astype(np.float64)),
                  parent=parent)
    cat['snap'] = int(snap)
    cat['hbt_dir'] = str(hbt_dir)
    cat['census'] = dict(input_central=int(is_cen.sum()), input_satellite=int(sat.sum()),
                         orphan_central=int((is_cen & ~ok).sum()), orphan_satellite=int((sat & ~ok).sum()),
                         input_note='all subhalos in the SubSnap files before cuts; orphan = Nbound == 0')
    return cat


def census(cats):
    """Table of object counts per catalogue: input (before cuts), orphans (HBT), and what the plots use."""
    import pandas as pd
    rows = {}
    for c in cats:
        n = c['census']
        rows[c['name']] = {
            'centrals (input)': n['input_central'], 'satellites (input)': n['input_satellite'],
            'total (input)': n['input_central'] + n['input_satellite'],
            'orphan centrals': n.get('orphan_central', 0), 'orphan satellites': n.get('orphan_satellite', 0),
            'centrals (used)': int(c['is_cen'].sum()), 'satellites (used)': int((~c['is_cen']).sum()),
            'total (used)': len(c['mass']), 'f_sat (used)': round(float((~c['is_cen']).mean()), 3)}
    return pd.DataFrame(rows).T.astype({k: int for k in next(iter(rows.values())) if k != "f_sat (used)"})


def cache_map_positions(run_dir, nworkers=32, fields=('pos',)):
    """Write ``<field>.npy`` (N, K, 3) for each of ``fields`` ('pos', 'vel' [km/s]) and ``pos_meta.json`` into a scan
    run directory by re-reading the forest with the run's own ``min_mult``; checks the track order matches
    ``scan.npz``. Files that already exist are not rewritten. ~1 min, ~20 GB peak on n800 no-cut."""
    run_dir = Path(run_dir)
    todo = [f for f in fields if not (run_dir / f'{f}.npy').exists()]
    if not todo and (run_dir / 'pos_meta.json').exists():
        return
    s = json.loads((run_dir / 'summary.json').read_text())
    T = gf.read_forest(s['sim'], min_mult=s['min_mult'], nworkers=nworkers)
    d = np.load(run_dir / 'scan.npz')
    if not (np.array_equal(T.head_row, d['head_row']) and np.array_equal(T.file_index, d['file_index'])):
        raise RuntimeError('forest track order does not match scan.npz')
    for f in todo:
        np.save(run_dir / f'{f}.npy', getattr(T, f))
    (run_dir / 'pos_meta.json').write_text(json.dumps(dict(BoxSize=float(T.header['BoxSize']), NP=int(T.header['NP']))))


# ======================================================================================================
# binning helpers
# ======================================================================================================

def host_edges(cats, n=4, lo=1e3, hi=None, match='mass'):
    """Host-mass bins on each catalogue's ``top_mass`` (group or central mass, see ``host_mass``): ``n`` log-spaced
    edges [particles] from ``lo`` to ``hi`` (default: the largest host in any catalogue), returned as one (identical) edge array per catalogue. Each bin is a fixed
    [min, max) cut on the top host's multiplicity, so the number of hosts per bin differs between catalogues.

    ``match='abundance'`` is an alternative that instead moves the other catalogues' edges to the same cumulative
    central number density n(>M) as the first's (equal host counts per bin; not the default)."""
    if hi is None:
        hi = max(c['top_mass'][c['is_cen']].max() for c in cats) * 1.0001
    e0 = np.logspace(np.log10(lo), np.log10(hi), n + 1)
    if match == 'mass':
        return [e0] * len(cats)
    if match != 'abundance':
        raise ValueError("match must be 'mass' or 'abundance'")
    ref = np.sort(cats[0]['top_mass'][cats[0]['is_cen']])[::-1]
    out = [e0]
    for c in cats[1:]:
        m = np.sort(c['top_mass'][c['is_cen']])[::-1]
        cnt = np.array([(ref >= e).sum() for e in e0])        # n(>edge) in the first catalogue
        e = np.where(cnt > 0, m[np.clip(cnt - 1, 0, len(m) - 1)], m[0] * 1.0001)
        e[-1] = max(e[-1], m[0] * 1.0001)
        out.append(e)
    return out


def _edges_for(edges, ci):
    """Per-catalogue edges from a single array or a list of arrays (``host_edges`` output)."""
    if edges is None:
        return None
    if isinstance(edges, (list, tuple)) and np.ndim(edges[0]) == 1:
        return np.asarray(edges[ci])
    return np.asarray(edges)


def _bin_label(lo, hi, kind='group'):
    f = lambda x: f'{x:.0e}'.replace('e+0', 'e').replace('e+', 'e')
    sub = 'grp' if kind == 'group' else 'cen'
    return rf'$M_{{\rm {sub}}}\in[{f(lo)},{f(hi)})$'


def _bin_colors(n):
    return plt.cm.viridis(np.linspace(0.05, 0.9, max(n, 1)))


def _populations(cat, edges, ci=0):
    """[(label, colour, central mask, satellite mask)]: 'all' if ``edges`` is None, else one per top-host bin
    (centrals whose own mass, satellites whose top host's mass, lies in catalogue ``ci``'s bin). Labels always
    quote the FIRST catalogue's edges, so matched bins share a label across catalogues."""
    if edges is None:
        return [('all', 'k', cat['is_cen'], ~cat['is_cen'])]
    e, lab_e = _edges_for(edges, ci), _edges_for(edges, 0)
    cols = _bin_colors(len(e) - 1)
    out = []
    for i, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        inb = (cat['top_mass'] >= lo) & (cat['top_mass'] < hi)
        out.append((_bin_label(lab_e[i], lab_e[i + 1], cat['host_mass']), cols[i], cat['is_cen'] & inb, ~cat['is_cen'] & inb))
    return out


def _style_legend(ax, cats):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color='gray', ls=STYLES[i % len(STYLES)], label=c['name']) for i, c in enumerate(cats)]


def _ratio(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b > 0, a / b, np.nan)   # xi = -1 in both (no pairs) is not agreement


# ======================================================================================================
# 1. mass functions
# ======================================================================================================

def mass_function(mass, box, bins):
    """dn/dlog10 M [(Mpc/h)^-3] and its Poisson error on ``bins``."""
    n, _ = np.histogram(mass, bins)
    w = np.diff(np.log10(bins)) * box ** 3
    return n / w, np.sqrt(n) / w


def plot_mass_functions(cats, edges=None, nbins=40, mmin=None, per_host=False):
    """Centrals (left) and satellites (right) dn/dlog10 M; satellites are also split by top-host mass ``edges``
    (black: all satellites, per-volume mode only). Centrals' panel marks the bin edges. Bottom row: each catalogue / the first.
    ``per_host=True`` divides each satellite bin by its number of hosts (conditional mass function per central;
    units then 1/dlog10 M). Returns ``(fig, data)``."""
    allm = np.concatenate([c['mass'] for c in cats])
    lo = mmin or allm[allm > 0].min()
    bins = np.logspace(np.log10(lo), np.log10(allm.max() * 1.0001), nbins + 1)
    mid = np.sqrt(bins[1:] * bins[:-1])
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True, height_ratios=[3, 1])
    data, ref = {}, {}
    for ci, c in enumerate(cats):
        ls = STYLES[ci % len(STYLES)]
        data[c['name']] = {}
        curves = [(0, 'centrals', 'k', c['is_cen'], 1.)]
        if not per_host:   # all satellites has no single host count to divide by: per volume only
            curves.append((1, 'satellites', 'k', ~c['is_cen'], 1.))
        if edges is not None:
            for lab, col, mc, ms in _populations(c, edges, ci):
                nh = mc.sum() if per_host else 1.
                curves.append((1, lab, col, ms, max(nh, 1) / c['box'] ** 3 if per_host else 1.))
        for col_i, lab, color, m, norm in curves:
            phi, err = mass_function(c['mass'][m], c['box'], bins)
            phi, err = phi / norm, err / norm
            data[c['name']][(col_i, lab)] = (mid, phi, err)
            ax = axs[0, col_i]
            ax.plot(mid, phi, ls=ls, color=color, label=lab if ci == 0 else None)
            if ci == 0:
                ax.fill_between(mid, phi - err, phi + err, color=color, alpha=0.15, lw=0)
                ref[(col_i, lab)] = phi
            else:
                axs[1, col_i].plot(mid, _ratio(phi, ref[(col_i, lab)]), ls=ls, color=color)
    if edges is not None and all(c['host_mass'] == 'central' for c in cats):   # x axis is the central's own mass
        for ci in range(len(cats)):
            for e in _edges_for(edges, ci):
                axs[0, 0].axvline(e, color='gray', lw=0.6, ls=STYLES[ci % len(STYLES)])
    for ax in axs[0]:
        ax.set_yscale('log')
        ax.set_ylabel(r'$dn/d\log_{10}M$ [($h^{-1}$Mpc)$^{-3}$]' if not per_host else r'$dN/d\log_{10}M$ per host')
    axs[0, 0].set_ylabel(r'$dn/d\log_{10}M$ [($h^{-1}$Mpc)$^{-3}$]')
    axs[0, 0].set_title('centrals')
    axs[0, 1].set_title('satellites' + (' (per host)' if per_host else ''))
    axs[0, 1].legend(fontsize=8)
    axs[0, 0].legend(handles=_style_legend(ax, cats), fontsize=8)
    for ax in axs[1]:
        ax.axhline(1, color='gray', ls=':')
        ax.set_ylim(0, 2)
        ax.set_xlabel('M [particles]')
        ax.set_ylabel(f'/ {cats[0]["name"]}')
    for ax in axs.flat:
        ax.set_xscale('log')
        ax.grid(alpha=0.3)
    fig.suptitle(f'z = {cats[0]["z"]:.2f} mass functions')
    fig.tight_layout()
    return fig, data


# ======================================================================================================
# 2. correlation functions
# ======================================================================================================

def _xi(p1, p2, r_edges, box, nthreads):
    if len(p1) < 2 or (p2 is not None and len(p2) < 2):
        return np.full(len(r_edges) - 1, np.nan), np.full(len(r_edges) - 1, np.nan)
    tp = get_xi(p1, r_edges, box * u.Mpc, pos2=[] if p2 is None else p2, nthreads=nthreads)
    return tp.get_corr(return_sep=False), np.sqrt(tp.D1D2.wcounts) / tp.R1R2.wcounts


def plot_xi(cats, edges=None, rmin=0.05, rmax=30., nbins=25, min_mult=None, r2=False, logy=None, nthreads=32):
    """Three panels: centrals auto, centrals x satellites, satellites auto, xi(r) (``r2=True``: r^2 xi). With
    ``edges``, one colour per top-host bin: centrals in the bin, satellites whose top host is in the bin -- so the
    cross term is dominated by satellites around their own hosts at small r. Line style per catalogue; bottom row is
    each catalogue / the first. ``min_mult`` cuts on each object's own mass. Returns ``(fig, data)``.
    ``logy``: log y axis (default: always for xi; for r^2 xi only when split into ``edges``, whose bins span decades
    so a linear axis is set by the most massive bin). Non-positive r^2 xi is not drawn on a log axis."""
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.5), sharex=True, height_ratios=[3, 1])
    data, ref = {}, {}
    titles = ['centrals auto', 'centrals x satellites', 'satellites auto']
    for ci, c in enumerate(cats):
        ls = STYLES[ci % len(STYLES)]
        cut = np.ones(len(c['mass']), bool) if min_mult is None else c['mass'] >= min_mult
        data[c['name']] = {}
        for lab, col, mc, ms in _populations(c, edges, ci):
            pc, psat = c['pos'][mc & cut], c['pos'][ms & cut]
            res = [_xi(pc, None, r_edges, c['box'], nthreads), _xi(pc, psat, r_edges, c['box'], nthreads),
                   _xi(psat, None, r_edges, c['box'], nthreads)]
            data[c['name']][lab] = dict(r=r, n_cen=len(pc), n_sat=len(psat), cc=res[0], cs=res[1], ss=res[2])
            print(f'{c["name"]} {lab}: {len(pc)} centrals, {len(psat)} satellites')
            for j, (xi, err) in enumerate(res):
                y, e = (r ** 2 * xi, r ** 2 * err) if r2 else (xi, err)
                axs[0, j].plot(r, y, ls=ls, color=col,
                               label=(f'{lab}' if ci == 0 and j == 0 else None))
                if ci == 0:
                    axs[0, j].fill_between(r, y - e, y + e, color=col, alpha=0.15, lw=0)
                    ref[(lab, j)] = xi
                else:
                    axs[1, j].plot(r, _ratio(xi, ref[(lab, j)]), ls=ls, color=col)
    for j, ax in enumerate(axs[0]):
        ax.set_title(titles[j])
        if logy if logy is not None else (not r2 or edges is not None):
            ax.set_yscale('log')
        ax.set_ylabel(r'$r^2\xi(r)$' if r2 else r'$\xi(r)$')
    if edges is not None:
        axs[0, 0].legend(fontsize=7)
    axs[0, 2].legend(handles=_style_legend(axs[0, 2], cats), fontsize=8)
    for ax in axs[1]:
        ax.axhline(1, color='gray', ls=':')
        ax.set_ylim(0, 2)
        ax.set_xlabel(r'$r$ [$h^{-1}$Mpc]')
        ax.set_ylabel(f'/ {cats[0]["name"]}')
    for ax in axs.flat:
        ax.set_xscale('log')
        ax.grid(alpha=0.3)
    fig.suptitle(f'z = {cats[0]["z"]:.2f} correlation functions' + (f', M >= {min_mult}' if min_mult else ''))
    fig.tight_layout()
    return fig, data


def dm_subsample(cats, n=10_000_000, seed=0, dm_dir=None, chunk=8_388_608):
    """A uniform random subsample of ~``n`` (default 1e7, usually converged for xi) DM particles from the HBT input
    snapshot of the catalogues' epoch
    (``dm_dir`` to override), in the catalogue frame (the +box/2 shift of the files undone, wrapped to [0, box)).
    Reads every file once in chunks (~10-20 s for 512M particles); nothing is written. (N, 3) float64."""
    sd = _dm_snapshot_dir(cats, dm_dir)
    files = _snapshot_files(sd)
    rng = np.random.default_rng(seed)
    with h5py.File(files[0], 'r') as h:
        box = float(np.atleast_1d(h['Header'].attrs['BoxSize'])[0])
        ntot = int(np.sum(h['Header'].attrs['NumPart_Total']))
    frac = min(1., n / ntot)
    out = []
    for f in files:
        with h5py.File(f, 'r') as h:
            d = h['PartType1/Coordinates']
            for lo in range(0, d.shape[0], chunk):
                x = d[lo:lo + chunk]
                out.append(x[rng.random(len(x)) < frac].astype(np.float64))
    p = np.mod(np.concatenate(out) - box / 2., box)
    p[p >= box] = 0.
    return p


def plot_xi_dm(cats, dm_pos, edges=None, rmin=0.05, rmax=30., nbins=25, min_mult=None, r2=True, logy=None,
               dm_auto=None, nthreads=32):
    """Cross-correlation of centrals (left) and satellites (right) with the dark matter (``dm_pos``, e.g.
    ``dm_subsample(cats)``), for all objects or, with ``edges``, one colour per host-mass bin (centrals in the bin,
    satellites whose top host is in the bin). Gray dotted: the DM auto-correlation, the reference for bias
    (b(r) ~ xi_hm / xi_mm on large scales). Line style per catalogue; bottom row: each catalogue / the first.
    ``min_mult`` cuts on each object's own mass. ``r2``/``logy`` as in ``plot_xi`` (log axis by default when
    binned). Returns ``(fig, data)``; data['DM'] holds the DM auto-correlation -- the slowest part with 1e7
    particles -- so pass it back as ``dm_auto=data['DM']`` to the next call with the same ``dm_pos`` and r bins."""
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    box = cats[0]['box']
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.8), sharex=True, height_ratios=[3, 1])
    if dm_auto is not None:
        if not (dm_auto['n'] == len(dm_pos) and np.allclose(dm_auto['r'], r)):
            raise ValueError('dm_auto was computed for a different DM sample or r binning')
        xmm, emm = dm_auto['mm']
    else:
        xmm, emm = _xi(dm_pos, None, r_edges, box, nthreads)
    data, ref = {'DM': dict(r=r, n=len(dm_pos), mm=(xmm, emm))}, {}
    for j in range(2):
        axs[0, j].plot(r, r ** 2 * xmm if r2 else xmm, color='gray', ls=':', lw=1.5,
                       label=f'DM auto ({len(dm_pos):.2g} particles)' if j == 1 else None)
    for ci, c in enumerate(cats):
        ls = STYLES[ci % len(STYLES)]
        cut = np.ones(len(c['mass']), bool) if min_mult is None else c['mass'] >= min_mult
        data[c['name']] = {}
        for lab, col, mc, ms in _populations(c, edges, ci):
            pc, psat = c['pos'][mc & cut], c['pos'][ms & cut]
            res = [_xi(pc, dm_pos, r_edges, box, nthreads), _xi(psat, dm_pos, r_edges, box, nthreads)]
            data[c['name']][lab] = dict(r=r, n_cen=len(pc), n_sat=len(psat), cm=res[0], sm=res[1])
            print(f'{c["name"]} {lab}: {len(pc)} centrals, {len(psat)} satellites')
            for j, (xi, err) in enumerate(res):
                y, e = (r ** 2 * xi, r ** 2 * err) if r2 else (xi, err)
                axs[0, j].plot(r, y, ls=ls, color=col, label=lab if ci == 0 and j == 0 else None)
                if ci == 0:
                    axs[0, j].fill_between(r, y - e, y + e, color=col, alpha=0.15, lw=0)
                    ref[(lab, j)] = xi
                else:
                    axs[1, j].plot(r, _ratio(xi, ref[(lab, j)]), ls=ls, color=col)
    for j, (ax, t) in enumerate(zip(axs[0], ['centrals x DM', 'satellites x DM'])):
        ax.set_title(t)
        if logy if logy is not None else (not r2 or edges is not None):
            ax.set_yscale('log')
        ax.set_ylabel(r'$r^2\xi_{\times m}(r)$' if r2 else r'$\xi_{\times m}(r)$')
    axs[0, 0].legend(fontsize=7)
    axs[0, 1].legend(handles=_style_legend(axs[0, 1], cats) + axs[0, 1].get_legend_handles_labels()[0], fontsize=8)
    for ax in axs[1]:
        ax.axhline(1, color='gray', ls=':')
        ax.set_ylim(0, 2)
        ax.set_xlabel(r'$r$ [$h^{-1}$Mpc]')
        ax.set_ylabel(f'/ {cats[0]["name"]}')
    for ax in axs.flat:
        ax.set_xscale('log')
        ax.grid(alpha=0.3)
    fig.suptitle(f'z = {cats[0]["z"]:.2f} cross-correlation with dark matter' + (f', M >= {min_mult}' if min_mult else ''))
    fig.tight_layout()
    return fig, data


# ======================================================================================================
# 3. radial distribution of satellites
# ======================================================================================================

def plot_radial(cats, edges, nbins=25, rmin=None, rmax=None, scaled=False, min_mult=None, mass_factor=4.5,
                so_delta=200.):
    """Satellite profiles around their top host, stacked per top-host mass bin and divided by the number of
    centrals in the bin: number density n(r) (left) and multiplicity density rho(r) = sum of satellite mass per
    shell volume (right). ``scaled=True``: r / R(M_cen), with R = ``gf.halo_radius`` of the CENTRAL's own mass
    (the finder's radius, calibrated on central multiplicity; same function for both catalogues), whatever the
    binning mass. ``min_mult`` cuts satellites on their own mass (the host count is
    unaffected). Bottom row: each catalogue / the first. Returns ``(fig, data)``."""
    def x_of(c):
        if not scaled:
            return c['r_top']
        hdr = dict(NP=cats[0]['NP'], BoxSize=cats[0]['box'])   # same simulation
        return c['r_top'] / gf.halo_radius(c['top_own_mass'], c['z'], hdr, mass_factor, so_delta)
    xs = [x_of(c)[~c['is_cen']] for c in cats]
    pos_x = np.concatenate([x[x > 0] for x in xs])
    rmin = rmin or (0.02 if scaled else np.percentile(pos_x, 0.5))
    rmax = rmax or (5. if scaled else pos_x.max())
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    vol = 4. / 3. * np.pi * np.diff(r_edges ** 3)
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True, height_ratios=[3, 1])
    data, ref = {}, {}
    for ci, (c, x) in enumerate(zip(cats, xs)):
        ls = STYLES[ci % len(STYLES)]
        msat = c['mass'][~c['is_cen']]
        data[c['name']] = {}
        for lab, col, mc, ms in _populations(c, edges, ci):
            nh = max(mc.sum(), 1)
            sel = ms[~c['is_cen']]
            if min_mult is not None:
                sel &= msat >= min_mult
            cnt, _ = np.histogram(x[sel], r_edges)
            mas, _ = np.histogram(x[sel], r_edges, weights=msat[sel])
            n_r, rho_r = cnt / vol / nh, mas / vol / nh
            data[c['name']][lab] = dict(r=r, n=n_r, rho=rho_r, n_hosts=mc.sum(), n_sat=sel.sum())
            for j, (y, raw) in enumerate(((n_r, cnt), (rho_r, cnt))):
                axs[0, j].plot(r, y, ls=ls, color=col, label=lab if ci == 0 else None)
                if ci == 0:
                    e = y / np.sqrt(np.maximum(raw, 1))
                    axs[0, j].fill_between(r, y - e, y + e, color=col, alpha=0.15, lw=0)
                    ref[(lab, j)] = y
                else:
                    axs[1, j].plot(r, _ratio(y, ref[(lab, j)]), ls=ls, color=col)
    xl = r'$r/R(M_{\rm cen})$' if scaled else r'$r$ [$h^{-1}$Mpc]'
    vu = '' if scaled else r' [($h^{-1}$Mpc)$^{-3}$]'
    axs[0, 0].set_ylabel(r'$n_{\rm sat}(r)$ per host' + vu)
    axs[0, 1].set_ylabel(r'$\rho_{\rm mult}(r)$ per host [particles' + ('' if scaled else r' ($h^{-1}$Mpc)$^{-3}$') + ']')
    axs[0, 0].set_title('satellite number density')
    axs[0, 1].set_title('satellite multiplicity density')
    axs[0, 0].legend(fontsize=7)
    axs[0, 1].legend(handles=_style_legend(axs[0, 1], cats), fontsize=8)
    for ax in axs[0]:
        ax.set_yscale('log')
    for ax in axs[1]:
        ax.axhline(1, color='gray', ls=':')
        ax.set_ylim(0, 2)
        ax.set_xlabel(xl)
        ax.set_ylabel(f'/ {cats[0]["name"]}')
    for ax in axs.flat:
        ax.set_xscale('log')
        ax.grid(alpha=0.3)
    fig.suptitle(f'z = {cats[0]["z"]:.2f} satellite radial profiles around top hosts' + (f', M_sat >= {min_mult}' if min_mult else ''))
    fig.tight_layout()
    return fig, data


# ======================================================================================================
# 3b. satellites by class: radial profiles and phase space
# ======================================================================================================

OMEGA_M = 0.315192            # AbacusSummit c000 (HBT Cosmology header); flat LCDM assumed below
RHO_CRIT0 = 2.775366e11       # h^2 Msun / Mpc^3
G_MPC = 4.30091e-9            # Mpc (km/s)^2 / Msun


FRAMES = ('top', 'immediate')


def _check_frame(cat, frame):
    if frame not in FRAMES:
        raise ValueError(f'frame must be one of {FRAMES}')
    if frame == 'immediate' and 'ih_row' not in cat:
        raise KeyError(f"{cat['name']}: no immediate-host fields; re-run the load cell")


def _radius_mass(cat, radius_mass, frame='top'):
    """The mass setting R: 'central' = the host's own mass, 'group' = host + everything under it. Top frame: the
    central's own mass / the group mass. Immediate frame: the immediate host's own mass / its subtree mass."""
    _check_frame(cat, frame)
    if radius_mass not in ('central', 'group'):
        raise ValueError("radius_mass must be 'central' or 'group'")
    if frame == 'top':
        return cat['top_own_mass'] if radius_mass == 'central' else cat['group_mass']
    return cat['ih_own_mass'] if radius_mass == 'central' else cat['ih_mass']


def host_radius(cat, radius_mass='central', mass_factor=4.5, so_delta=200., frame='top'):
    """(N,) comoving radius [Mpc/h] of each object's host (``frame``: 'top' host or 'immediate' host):
    ``gf.halo_radius`` of the host's own mass (``radius_mass='central'``, the finder's radius) or of the host plus
    everything nested under it (``'group'``; for the top host, the group mass the bins use). ``mass_factor``
    multiplies whichever mass is chosen; 4.5 is calibrated on CENTRAL multiplicity, so it overestimates R with
    'group' (which already includes satellites)."""
    hdr = dict(NP=cat['NP'], BoxSize=cat['box'])
    return gf.halo_radius(_radius_mass(cat, radius_mass, frame), cat['z'], hdr, mass_factor, so_delta)


def _rlabel(radius_mass, frame='top'):
    if frame == 'immediate':
        return r'$r / R(M_{\rm %s})$' % ('host' if radius_mass == 'central' else 'host+subs')
    return r'$r / R(M_{\rm %s})$' % ('cen' if radius_mass == 'central' else 'grp')


def _host_populations(cat, edges, frame='top', ci=0):
    """``_populations`` in either frame. 'immediate': satellites are binned on their immediate host's subtree mass
    (``ih_mass``), and the 'hosts' of a bin are ALL objects (centrals and satellites) whose own subtree mass lies in
    it -- every object can host, so the per-host normalisation counts potential hosts, not only those with
    satellites."""
    _check_frame(cat, frame)
    if frame == 'top':
        return _populations(cat, edges, ci)
    e, lab_e = _edges_for(edges, ci), _edges_for(edges, 0)
    cols = _bin_colors(len(e) - 1)
    f = lambda x: f'{x:.0e}'.replace('e+0', 'e').replace('e+', 'e')
    out = []
    for i, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        hosts = (cat['subtree_mass'] >= lo) & (cat['subtree_mass'] < hi)
        sats = ~cat['is_cen'] & (cat['ih_mass'] >= lo) & (cat['ih_mass'] < hi)
        out.append((rf'$M_{{\rm host+subs}}\in[{f(lab_e[i])},{f(lab_e[i + 1])})$', cols[i], hosts, sats))
    return out


def satellite_classes(cat):
    """[(label, colour, mask over the catalogue rows)] of the satellite classes: MAP infalling / orbiting (from
    ``status``), HBT resolved (``Nbound > 0``) / orphan."""
    sat = ~cat['is_cen']
    if 'status' in cat:
        return [('infalling', 'C1', sat & (cat['status'] == gf.STATUS_INFALLING)),
                ('orbiting', 'C0', sat & (cat['status'] == gf.STATUS_ORBITING))]
    if 'nbound' in cat:
        return [('resolved', 'C2', sat & (cat['nbound'] > 0)), ('orphan', 'C3', sat & (cat['nbound'] == 0))]
    return [('satellite', 'k', sat)]


def map_vr_history(cat, n_avg=8, omega_m=OMEGA_M, rows=None, frame='top', same_state=True, window_tdyn=None):
    """Radial velocity of MAPs about their CURRENT host (``frame``: 'top' or 'immediate'; the host at the catalogue
    epoch k, followed back along its own track), averaged over up to ``n_avg`` epochs k, k-1, ..., k-n_avg+1 (current
    epoch included). Walking back from k, the average STOPS at the first epoch where
      - the MAP or that host has no finite position / velocity (a track not yet formed), or
      - (``same_state``) the MAP was not a member of that host in a state compatible with its state at k: its host
        then (immediate frame:
        ``scan.npz['host']``; top frame: the top host then) is not the current host, or its status differs from its
        status at k (see below).
    ``same_state=True`` / 'member' (default): a MAP orbiting now may be followed back through its INFALLING phase
    about the same host (before its first pericentre), still within the window; a MAP infalling now only through
    infalling epochs. 'strict': the status then must equal the status now (an orbiting MAP stops at its first
    pericentre). So every averaged epoch compares the same pair. ``same_state=False``: only the existence test
    (and epochs are skipped, not stopped at). v_r = (v - v_host) . r_hat + H(z_j) a_j r_j, physical km/s, as in ``phase_space``.
    ``window_tdyn``: instead of ``n_avg`` epochs, a TIME average over [t_k - window_tdyn * t_dyn(z_k), t_k] (as in
    ``map_entry_vr``: v linear in cosmic time between epochs, trapezoid, window start interpolated, so unequal epoch
    spacing is weighted correctly); the same stopping rules truncate the window (also without ``same_state``, a gap in
    either track stops it), and an object with only epoch k gets its instantaneous value. ``n_avg`` is then unused.
    ``rows``: catalogue rows to compute (default all). Returns ``(vr_mean, n_steps, vt_mean, cover)`` over the
    catalogue rows (vt = tangential peculiar speed |dv - (dv . r_hat) r_hat|, averaged over the same epochs; cover =
    covered fraction of the time window, NaN without ``window_tdyn``)
    (NaN / 0 outside ``rows`` or with no valid epoch). Reads ``pos.npy`` / ``vel.npy`` from ``cat['run_dir']``."""
    if 'run_dir' not in cat:
        raise KeyError(f"{cat['name']}: not a MAP catalogue (no run_dir); histories exist only for MAPs")
    run_dir, k, box = Path(cat['run_dir']), cat['k'], cat['box']
    zs = np.load(run_dir / 'scan.npz')['redshift'].astype(np.float64)
    if window_tdyn:
        prm = json.loads((run_dir / 'summary.json').read_text())['params']
        t_ep = cosmic_time(1. / (1. + zs), omega_m)
        W = window_tdyn * t_dyn(zs[k], prm['so_delta'], omega_m)
        t_lo = t_ep[k] - W
        below = np.flatnonzero(t_ep[:k + 1] <= t_lo)
        k0 = int(below[-1]) if below.size else 0
    else:
        k0 = max(0, k - n_avg + 1)
    if rows is None:
        rows = np.arange(len(cat['mass']))
    rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
    _check_frame(cat, frame)
    me, host = cat['row'][rows], cat['top_row' if frame == 'top' else 'ih_row'][rows]
    need, inv = np.unique(np.r_[me, host], return_inverse=True)
    if same_state not in (True, False, 'member', 'strict'):
        raise ValueError("same_state must be True / 'member', 'strict' or False")
    if same_state:
        d = np.load(run_dir / 'scan.npz')
        H_all, S_all = d['host'][:, k0:k + 1], d['status'][:, k0:k + 1]
        st_now = S_all[me, -1]
    pm, vm = (np.load(run_dir / f'{f}.npy', mmap_mode='r') for f in ('pos', 'vel'))
    P = np.asarray(pm[need, k0:k + 1], np.float64)          # (n_need, n_ep, 3); sorted fancy index on the mmap
    Vv = np.asarray(vm[need, k0:k + 1], np.float64)
    i_me, i_h = inv[:len(me)], inv[len(me):]
    tot = np.zeros(len(rows))
    tot_t = np.zeros(len(rows))
    cnt = np.zeros(len(rows), np.int64)
    alive = np.ones(len(rows), bool)                         # still walking back (same_state: no break yet)
    if window_tdyn:
        VR = np.full((len(rows), k + 1 - k0), np.nan)
        VT = np.full((len(rows), k + 1 - k0), np.nan)
    for j, kk in reversed(list(enumerate(range(k0, k + 1)))):
        if same_state:
            if frame == 'immediate':
                h_then = H_all[me, j]
            else:
                sc_ = type('S', (), {})()
                sc_.host = H_all[:, j:j + 1]
                h_then = gf.top_host(sc_, 0)[me]
            s_then = S_all[me, j]
            if same_state == 'strict':
                ok_state = s_then == st_now
            else:   # 'member': orbiting now -> infalling or orbiting then; infalling now -> infalling then
                ok_state = (s_then == st_now) | ((st_now == gf.STATUS_ORBITING) & (s_then == gf.STATUS_INFALLING))
            alive &= (h_then == host) & ok_state
        z = zs[kk]
        a = 1. / (1. + z)
        Hz = 100. * np.sqrt(omega_m * (1 + z) ** 3 + 1 - omega_m)
        d = _periodic_delta(P[i_me, j], P[i_h, j], box)
        dv = Vv[i_me, j] - Vv[i_h, j]
        r = np.linalg.norm(d, axis=1)
        ok = np.isfinite(r) & np.isfinite(dv).all(1) & (r > 0)
        if same_state or window_tdyn:
            alive &= ok
            ok = alive
        with np.errstate(invalid='ignore', divide='ignore'):
            vrad = (dv * d).sum(1) / r
            vr = vrad + Hz * a * r
            vt = np.linalg.norm(dv - vrad[:, None] * d / r[:, None], axis=1)
        tot[ok] += vr[ok]
        tot_t[ok] += vt[ok]
        cnt[ok] += 1
        if window_tdyn:
            VR[ok, j], VT[ok, j] = vr[ok], vt[ok]
    cover = None
    if window_tdyn:                                          # trapezoid in cosmic time over the contiguous run
        tw = t_ep[k0:k + 1]
        iv, it, cov = np.zeros(len(rows)), np.zeros(len(rows)), np.zeros(len(rows))
        for j in range(len(tw) - 1):
            use = np.isfinite(VR[:, j]) & np.isfinite(VR[:, j + 1]) & (tw[j + 1] > t_lo)
            if not use.any():
                continue
            u0 = max(tw[j], t_lo)
            f0 = (u0 - tw[j]) / (tw[j + 1] - tw[j])
            for acc, X in ((iv, VR), (it, VT)):
                x0 = X[use, j] + f0 * (X[use, j + 1] - X[use, j])
                acc[use] += 0.5 * (x0 + X[use, j + 1]) * (tw[j + 1] - u0)
            cov[use] += tw[j + 1] - u0
        has = cov > 0
        tot = np.where(has, iv / np.where(has, cov, 1.), VR[:, -1])     # instantaneous where only epoch k
        tot_t = np.where(has, it / np.where(has, cov, 1.), VT[:, -1])
        cover = cov / W
    out_v = np.full(len(cat['mass']), np.nan)
    out_t = np.full(len(cat['mass']), np.nan)
    out_n = np.zeros(len(cat['mass']), np.int64)
    out_c = np.full(len(cat['mass']), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        if window_tdyn:
            out_v[rows] = np.where(cnt > 0, tot, np.nan)
            out_t[rows] = np.where(cnt > 0, tot_t, np.nan)
            out_c[rows] = np.where(cnt > 0, cover, np.nan)
        else:
            out_v[rows] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
            out_t[rows] = np.where(cnt > 0, tot_t / np.maximum(cnt, 1), np.nan)
    out_n[rows] = cnt
    return out_v, out_n, out_t, out_c


def map_entry_epoch(cat, mode='infall', frame='immediate', rows=None, chunk=200_000):
    """(N,) epoch index at which each MAP entered its CURRENT host (-1: none / not computed), and the epochs' scale
    factors ``a`` (K,).

    mode:
      'infall'  the scan's own ``infall_epoch`` for the (MAP, host) pair at epoch k: the first epoch the member came
                inside ``track_factor`` * R_host (2 R), carried through mergers / restarts as the scan does. Only
                defined about the scan's host, i.e. ``frame='immediate'``.
      'search'  the first epoch of the member's latest UNBROKEN stay inside ``search_factor`` * R_host (3 R; when the
                scan first proposed the pair), walking back from k along both tracks with R_host from the host's
                multiplicity at each epoch. ``search_factor``, ``mass_factor``, ``so_delta`` are the scan's own
                (summary.json). Reads pos.npy for the rows' and hosts' full histories (chunked)."""
    if 'run_dir' not in cat:
        raise KeyError(f"{cat['name']}: not a MAP catalogue (no run_dir)")
    _check_frame(cat, frame)
    run_dir, k, box = Path(cat['run_dir']), cat['k'], cat['box']
    d = np.load(run_dir / 'scan.npz')
    zs = d['redshift']
    a = 1. / (1. + zs)
    if rows is None:
        rows = np.flatnonzero(~cat['is_cen'])
    rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
    out = np.full(len(cat['mass']), -1, np.int64)
    if mode == 'infall':
        if frame != 'immediate':
            raise ValueError("mode='infall' is the scan's pair with the immediate host; use frame='immediate'")
        out[rows] = d['infall_epoch'][cat['row'][rows], k]
        return out, a
    if mode != 'search':
        raise ValueError("mode must be 'infall' or 'search'")
    prm = json.loads((run_dir / 'summary.json').read_text())['params']
    hdr = dict(NP=cat['NP'], BoxSize=box)
    mult = d['mult']
    pm = np.load(run_dir / 'pos.npy', mmap_mode='r')
    hcol = 'top_row' if frame == 'top' else 'ih_row'
    for s0 in range(0, len(rows), chunk):
        rr = rows[s0:s0 + chunk]
        me, host = cat['row'][rr], cat[hcol][rr]
        need, inv = np.unique(np.r_[me, host], return_inverse=True)
        P = np.asarray(pm[need, :k + 1])                                   # (n, k+1, 3) float32
        i_me, i_h = inv[:len(me)], inv[len(me):]
        first = np.full(len(rr), -1, np.int64)
        alive = np.ones(len(rr), bool)
        for j in range(k, -1, -1):
            dd = _periodic_delta(P[i_me, j], P[i_h, j], box)
            r = np.linalg.norm(dd, axis=1)
            Rs = prm['search_factor'] * gf.halo_radius(np.nan_to_num(mult[host, j]).astype(np.float64), zs[j], hdr,
                                                       prm['mass_factor'], prm['so_delta'])
            alive &= np.isfinite(r) & (r < Rs)
            first[alive] = j
            if not alive.any():
                break
        out[rr] = first
    return out, a


HUBBLE_TIME = 9.7779222      # 1 / (100 km/s/Mpc) in Gyr  (times below are in Gyr/h)
KMS_MPC_GYR = 977.79222       # 1 Mpc / (km/s) in Gyr


def cosmic_time(a, omega_m=OMEGA_M):
    """Age of a flat LCDM universe at scale factor ``a`` [Gyr/h]."""
    ol = 1. - omega_m
    return 2. / (3. * np.sqrt(ol)) * np.arcsinh(np.sqrt(ol / omega_m) * np.asarray(a, np.float64) ** 1.5) * HUBBLE_TIME


def t_dyn(z, so_delta=200., omega_m=OMEGA_M):
    """Dynamical time 2 R / V of a halo of ``so_delta`` x the MEAN density at z [Gyr/h]. Mass independent, and
    independent of ``mass_factor`` (R and V both come from mass_factor x M): 3.5 Gyr/h at z = 0, 0.24 at z = 5."""
    rho = omega_m * RHO_CRIT0 * (1. + np.asarray(z, np.float64)) ** 3          # physical h^2 Msun / Mpc^3
    return 2. / np.sqrt(G_MPC * 4. * np.pi / 3. * so_delta * rho) * KMS_MPC_GYR


def map_entry_vr(cat, entry, frame='immediate', window_tdyn=0.5, omega_m=OMEGA_M, chunk=200_000):
    """Time-averaged radial velocity of each satellite about its CURRENT host over the window
    [t_e - window_tdyn * t_dyn(z_e), t_e] ending at its entry epoch e (``entry``, from ``map_entry_epoch``), i.e. on
    the way in, up to the moment it was first identified as joining. Normalised by the host's circular velocity AT
    ENTRY, V_e = sqrt(G mf M_e m_p / (a_e R_e)), with M_e the host's own multiplicity at e and R_e = halo_radius(M_e)
    -- the scan's own R_host (mass_factor / so_delta from summary.json).

    v_r = (v - v_host) . r_hat + H(z) a r at each epoch (Hubble flow included), the same pair of tracks throughout.
    The mean is a TIME average, (1 / T) * integral v_r dt, with v_r linear in cosmic time between epochs (trapezoid),
    so the unequal epoch spacing (5x denser in time at z < 0.5) is weighted correctly and the window start is
    interpolated inside an interval. The window is truncated where either track has no position / velocity (the
    integral stops at the first gap walking back from e); a satellite with no usable interval before e gets its
    instantaneous v_r at e. Returns dict(vr=<v_r> km/s, V=V_e, y=<v_r>/V_e, cover=covered fraction of the window
    (0: instantaneous), window=window length [Gyr/h]) over all catalogue rows (NaN where entry < 0)."""
    if 'run_dir' not in cat:
        raise KeyError(f"{cat['name']}: not a MAP catalogue (no run_dir)")
    _check_frame(cat, frame)
    run_dir, k, box = Path(cat['run_dir']), cat['k'], cat['box']
    d = np.load(run_dir / 'scan.npz')
    zs = d['redshift'][:k + 1].astype(np.float64)
    a = 1. / (1. + zs)
    t = cosmic_time(a, omega_m)
    Hz = 100. * np.sqrt(omega_m * (1 + zs) ** 3 + 1 - omega_m)
    prm = json.loads((run_dir / 'summary.json').read_text())['params']
    hdr = dict(NP=cat['NP'], BoxSize=box)
    mp = omega_m * RHO_CRIT0 * box ** 3 / cat['NP']
    mult = d['mult']
    pm, vm = (np.load(run_dir / f'{f}.npy', mmap_mode='r') for f in ('pos', 'vel'))
    hcol = 'top_row' if frame == 'top' else 'ih_row'
    n = len(cat['mass'])
    out = {nm: np.full(n, np.nan) for nm in ('vr', 'V', 'y', 'cover', 'window')}
    rows = np.flatnonzero(np.asarray(entry) >= 0)
    for s0 in range(0, len(rows), chunk):
        rr = rows[s0:s0 + chunk]
        e = np.asarray(entry)[rr].astype(np.int64)
        me, host = cat['row'][rr], cat[hcol][rr]
        need, inv = np.unique(np.r_[me, host], return_inverse=True)
        P = np.asarray(pm[need, :k + 1], np.float64)
        Vv = np.asarray(vm[need, :k + 1], np.float64)
        i_me, i_h = inv[:len(me)], inv[len(me):]
        dd = _periodic_delta(P[i_me], P[i_h], box)                                  # (n, k+1, 3)
        r = np.linalg.norm(dd, axis=2)
        dv = Vv[i_me] - Vv[i_h]
        with np.errstate(invalid='ignore', divide='ignore'):
            vr = (dv * dd).sum(2) / r + Hz * a * r                                  # (n, k+1)
        fin = np.isfinite(vr) & (r > 0)
        del P, Vv, dd, dv
        # contiguous usable epochs ending at e
        jj = np.arange(k + 1)
        contig = np.zeros_like(fin)
        broken = np.zeros(len(rr), bool)
        for j in range(k, -1, -1):
            inw = j <= e
            contig[:, j] = fin[:, j] & inw & ~broken
            broken |= inw & ~fin[:, j]
        W = window_tdyn * t_dyn(zs[e], prm['so_delta'], omega_m)
        t_e, t_lo = t[e], t[e] - W
        integ, cover = np.zeros(len(rr)), np.zeros(len(rr))
        for j in range(k):                                                          # segment [t_j, t_j+1]
            use = contig[:, j] & contig[:, j + 1] & (j + 1 <= e) & (t[j + 1] > t_lo)
            if not use.any():
                continue
            u0 = np.maximum(t[j], t_lo[use])
            u1 = t[j + 1]
            f0 = (u0 - t[j]) / (t[j + 1] - t[j])
            v0 = vr[use, j] + f0 * (vr[use, j + 1] - vr[use, j])
            integ[use] += 0.5 * (v0 + vr[use, j + 1]) * (u1 - u0)
            cover[use] += u1 - u0
        ve = vr[np.arange(len(rr)), e]
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(cover > 0, integ / np.where(cover > 0, cover, 1.), ve)
        Me = np.nan_to_num(mult[host, e]).astype(np.float64)
        Re = gf.halo_radius(Me, zs[e], hdr, prm['mass_factor'], prm['so_delta'])
        with np.errstate(invalid='ignore', divide='ignore'):
            Ve = np.sqrt(G_MPC * prm['mass_factor'] * Me * mp / (a[e] * Re))
        out['vr'][rr], out['V'][rr], out['cover'][rr], out['window'][rr] = mean, Ve, cover / W, W
        out['y'][rr] = mean / Ve
    return out


def print_cover(cover, groups, edges=(0., 1e-9, 0.25, 0.5, 0.75, 0.999, 1.001)):
    """Fraction of each group [(label, mask)] by covered fraction of the averaging window (0 = instantaneous only)."""
    labs = ['inst.'] + [f'{(lo if lo > 1e-6 else 0):.2g}-{hi:.2g}' for lo, hi in zip(edges[1:-2], edges[2:-1])] + ['full']
    print('covered fraction of the averaging window, fraction of each group:')
    print(f'{"":>22s} ' + ' '.join(f'{l:>9s}' for l in labs) + f' {"N":>9s}')
    for lab, mk in groups:
        c = cover[mk & np.isfinite(cover)]
        h = np.histogram(c, edges)[0]
        print(f'{lab:>22s} ' + ' '.join(f'{x / max(len(c), 1):9.3f}' for x in h) + f' {len(c):9d}')


def print_step_counts(n_steps, n_avg, groups):
    """Table of the fraction of MAPs with each number of epochs (0..n_avg) in their v_r average, per group
    [(label, mask)]; fractions are of each group's total."""
    print(f'epochs in the v_r average (of {n_avg}), fraction of each group:')
    print(f'{"":>22s} ' + ' '.join(f'{i:>6d}' for i in range(n_avg + 1)) + f' {"N":>9s}')
    for lab, mk in groups:
        h = np.bincount(n_steps[mk], minlength=n_avg + 1)[:n_avg + 1]
        n = max(mk.sum(), 1)
        print(f'{lab:>22s} ' + ' '.join(f'{x / n:6.3f}' for x in h) + f' {mk.sum():9d}')


def phase_space(cat, mass_factor=4.5, so_delta=200., omega_m=OMEGA_M, radius_mass='central', frame='top'):
    """Phase-space coordinates of every object relative to its host (``frame``: 'top' host or 'immediate' host;
    centrals give 0 / NaN):
    x = r / R (R = ``host_radius``: of the central's own mass, or the group mass with ``radius_mass='group'``;
    comoving), v_r / V and v_t / V, where
    v_r = (v - v_host) . r_hat + H(z) a r is the physical radial velocity INCLUDING the Hubble flow, v_t the
    tangential peculiar speed, and V = sqrt(G M_R / (a R)) the circular velocity at R of the mass that R encloses
    (``mass_factor`` x M particles). Needs ``vel`` / ``top_vel`` in the catalogue. Returns dict(x, vr, vt, V)."""
    if 'vel' not in cat:
        raise KeyError(f"{cat['name']}: no velocities (MAP: write vel.npy with cache_map_positions(fields=('vel',)) "
                       "and re-run the load cell)")
    z, box = cat['z'], cat['box']
    a = 1. / (1. + z)
    hdr = dict(NP=cat['NP'], BoxSize=box)
    R = host_radius(cat, radius_mass, mass_factor, so_delta, frame)                       # comoving Mpc/h
    hp, hv = ('top_pos', 'top_vel') if frame == 'top' else ('ih_pos', 'ih_vel')
    d = _periodic_delta(cat['pos'], cat[hp], box)
    r = np.linalg.norm(d, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        rhat = d / r[:, None]
        dv = cat['vel'] - cat[hv]
        Hz = 100. * np.sqrt(omega_m * (1 + z) ** 3 + 1 - omega_m)                          # km/s / (Mpc/h)
        vrad = (dv * rhat).sum(1)
        vr = vrad + Hz * a * r
        vt = np.linalg.norm(dv - vrad[:, None] * rhat, axis=1)
        mp = omega_m * RHO_CRIT0 * box ** 3 / cat['NP']                                    # Msun/h per particle
        V = np.sqrt(G_MPC * mass_factor * _radius_mass(cat, radius_mass, frame) * mp / (a * R))
        return dict(x=r / R, vr=vr / V, vt=vt / V, V=V)


def plot_radial_classes(cats, edges, nbins=20, rmin=0.02, rmax=5., min_mult=None, mass_factor=4.5, so_delta=200.,
                        radius_mass='central'):
    """Satellite number-density profiles n(r / R) per host (R: ``host_radius`` with ``radius_mass``), one panel per top-host (group-mass) bin, split by
    satellite class (MAP infalling / orbiting; HBT resolved / orphan; see ``satellite_classes``), line style per
    catalogue. Bottom row: each class's share of the catalogue's satellites at that radius. ``min_mult`` cuts the
    satellites on their own mass. Returns ``(fig, data)``."""
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    vol = 4. / 3. * np.pi * np.diff(r_edges ** 3)
    nb = len(_edges_for(edges, 0)) - 1
    fig, axs = plt.subplots(2, nb, figsize=(4.2 * nb, 7), sharex=True, sharey='row', height_ratios=[3, 1.3],
                            squeeze=False)
    hdr = dict(NP=cats[0]['NP'], BoxSize=cats[0]['box'])
    data, titles = {}, [[] for _ in range(nb)]
    for ci, c in enumerate(cats):
        ls = STYLES[ci % len(STYLES)]
        x = c['r_top'] / host_radius(c, radius_mass, mass_factor, so_delta)
        cut = np.ones(len(x), bool) if min_mult is None else c['mass'] >= min_mult
        data[c['name']] = {}
        for b, (lab, _, mc, ms) in enumerate(_populations(c, edges, ci)):
            nh = max(mc.sum(), 1)
            tot = np.histogram(x[ms & cut], r_edges)[0]
            for clab, col, mk in satellite_classes(c):
                sel = ms & cut & mk
                cnt = np.histogram(x[sel], r_edges)[0]
                n_r = cnt / vol / nh
                data[c['name']][(lab, clab)] = dict(r=r, n=n_r, n_hosts=int(mc.sum()), n_sat=int(sel.sum()))
                axs[0, b].plot(r, n_r, ls=ls, color=col, label=f'{c["name"]} {clab}: {sel.sum()}')
                if ci == 0:
                    e = n_r / np.sqrt(np.maximum(cnt, 1))
                    axs[0, b].fill_between(r, n_r - e, n_r + e, color=col, alpha=0.15, lw=0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    axs[1, b].plot(r, np.where(tot > 0, cnt / tot, np.nan), ls=ls, color=col)
            if ci == 0:
                titles[b].append(lab)
            titles[b].append(f'{c["name"]}: {mc.sum()} hosts')
    for b in range(nb):
        axs[0, b].set_title('\n'.join([titles[b][0], ', '.join(titles[b][1:])]), fontsize=9)
        axs[0, b].legend(fontsize=7)
        axs[1, b].set_xlabel(_rlabel(radius_mass))
        axs[1, b].set_ylim(0, 1)
        for ax in axs[:, b]:
            ax.set_xscale('log')
            ax.grid(alpha=0.3)
            ax.axvline(1, color='gray', ls=':', lw=0.8)
        axs[0, b].set_yscale('log')
    axs[0, 0].set_ylabel(r'$n_{\rm sat}(r)$ per host [$R^{-3}$]')
    axs[1, 0].set_ylabel('share of satellites')
    fig.suptitle(f'z = {cats[0]["z"]:.2f} satellite profiles by class' + (f', M_sat >= {min_mult}' if min_mult else '')
                 + '  (' + ', '.join(f'{c["name"]} {STYLES[i % len(STYLES)]!r}' for i, c in enumerate(cats)) + ')')
    fig.tight_layout()
    return fig, data


def plot_phase_space(cat, edges, xmax=3., vmax=3., nbins=60, min_mult=None, mass_factor=4.5, so_delta=200.,
                     omega_m=OMEGA_M, classes=None, radius_mass='central', n_avg=None, frame='top', same_state=True,
                     vnorm='circular', xaxis='r', r_range=None, reuse=None, vr_mode='now', window_tdyn=0.5,
                     avg='tdyn'):
    """2D histograms of satellite phase space, r / R vs v_r / V (R, V from ``radius_mass``: 'central' or 'group') (``phase_space``; Hubble flow included), one
    row per satellite class (``satellite_classes`` or ``classes``) and one column per top-host (group-mass) bin, for
    one catalogue. Colour = satellites per host per cell (log), one colour scale per column so the classes compare
    directly. Dashed: v_r = 0; dotted: r = R. ``n_avg``: for MAPs, v_r is the mean over the last ``n_avg`` epochs
    (``map_vr_history``; fewer where the history is shorter or, with ``same_state``, where walking back reaches an
    epoch at which the satellite was not in its current state about its current host; the distribution of the
    number used is printed),
    still divided by the CURRENT V(R); r stays the current one. ``avg``: with ``n_avg`` > 1, 'tdyn' (default)
    time-averages over the last ``window_tdyn`` x t_dyn(z) instead of ``n_avg`` epochs (``n_avg`` > 1 is then only the
    switch; the covered fraction of the window is printed); 'steps': a plain mean of the last ``n_avg`` epochs. ``frame='immediate'``: positions and velocities
    relative to each satellite's IMMEDIATE host, columns binned on that host's subtree mass (``_host_populations``)
    and R, V from that host (``radius_mass``: its own mass or its subtree mass). ``vnorm``: divide v_r by the host's
    circular velocity V(R) ('circular') or by the satellite's own tangential speed v_t = sqrt(|dv|^2 - v_r,pec^2)
    ('tangential'; Hubble flow is radial so it does not enter v_t; with ``n_avg``, <v_r> / <v_t> over the same
    epochs). The plotted y is ``ps_['y']``. ``xaxis``: 'r' (r / R), or the scale factor at which the satellite
    entered its current host -- 'a_infall' (first inside 2 R, the scan's infall epoch) or 'a_search' (start of its
    latest unbroken stay inside 3 R); see ``map_entry_epoch``. x is then on the epoch grid (``xmax`` ignored) and the
    entry epoch is in ``ps_['entry_epoch']``. ``r_range=(lo, hi)``: only satellites with lo <= r / R < hi (current
    r, R as set by ``frame`` / ``radius_mass``; stored as ``ps_['r_over_R']``). ``reuse``: the phase-space dict a
    previous call with the SAME settings returned -- skips recomputing velocities, histories and entry epochs (e.g.
    when looping over ``r_range``). ``vr_mode='entry'`` (needs an entry ``xaxis``): y is instead the TIME-averaged
    v_r over the ``window_tdyn`` x t_dyn before the entry epoch, divided by the host's V at entry
    (``map_entry_vr``; ``n_avg`` / ``same_state`` / ``vnorm`` are then ignored, and the covered fraction of the
    window is printed). Returns ``(fig, phase-space dict)``."""
    if vnorm not in ('circular', 'tangential'):
        raise ValueError("vnorm must be 'circular' or 'tangential'")
    classes = classes or satellite_classes(cat)
    if reuse is not None:
        return _plot_phase_hist(cat, edges, reuse, classes, frame, min_mult, vmax, nbins, r_range)
    ps_ = phase_space(cat, mass_factor, so_delta, omega_m, radius_mass, frame)
    ps_['r_over_R'] = ps_['x'].copy()
    vr_phys, vt_phys = ps_['vr'] * ps_['V'], ps_['vt'] * ps_['V']
    avg_lab = ''
    if n_avg and n_avg > 1 and vr_mode == 'now':
        if 'run_dir' in cat:
            sat = ~cat['is_cen']
            if avg not in ('tdyn', 'steps'):
                raise ValueError("avg must be 'tdyn' or 'steps'")
            wt = window_tdyn if avg == 'tdyn' else None
            vr_phys, nst, vt_phys, cov = map_vr_history(cat, n_avg, omega_m, rows=np.flatnonzero(sat), frame=frame,
                                                        same_state=same_state, window_tdyn=wt)
            ps_['vr_now'], ps_['vt_now'], ps_['n_steps'] = ps_['vr'], ps_['vt'], nst
            ps_['vr'], ps_['vt'] = vr_phys / ps_['V'], vt_phys / ps_['V']
            grp = [('all satellites', sat)] + [(lab, mk) for lab, _, mk in classes]
            if wt:
                ps_['cover'] = cov
                print_cover(cov, grp)
                avg_lab = r'_t'
            else:
                print_step_counts(nst, n_avg, grp)
                avg_lab = f'_{{{n_avg}}}'
        else:
            print(f'{cat["name"]}: no MAP history; instantaneous v_r')
    br = (lambda q: rf'\langle {q}\rangle{avg_lab}') if avg_lab else (lambda q: q)
    with np.errstate(invalid='ignore', divide='ignore'):
        if vnorm == 'circular':
            ps_['y'] = vr_phys / ps_['V']
            vr_lab = rf'${br("v_r")} / V(R)$'
        else:
            ps_['y'] = vr_phys / vt_phys
            vr_lab = rf'${br("v_r")} / {br("v_t")}$'
    xb = np.linspace(0, xmax, nbins + 1)
    xlab, xline = _rlabel(radius_mass, frame), 1.
    if xaxis != 'r':
        if xaxis not in ('a_infall', 'a_search'):
            raise ValueError("xaxis must be 'r', 'a_infall' or 'a_search'")
        ent, a_ep = map_entry_epoch(cat, xaxis.split('_')[1], frame)
        ps_['entry_epoch'] = ent
        ps_['x'] = np.where(ent >= 0, a_ep[np.maximum(ent, 0)], np.nan)
        a_ep = a_ep[:cat['k'] + 1]
        xb = np.r_[a_ep[0] - (a_ep[1] - a_ep[0]) / 2, (a_ep[1:] + a_ep[:-1]) / 2, a_ep[-1] + (a_ep[-1] - a_ep[-2]) / 2]
        xlab = (r'$a$ at first entry inside $2R$ (infall epoch)' if xaxis == 'a_infall'
                else r'$a$ at entry inside $3R$ (latest unbroken stay)')
        xline = None
        sat = ~cat['is_cen']
        print(f'{cat["name"]}: satellites without an entry epoch: {int((sat & (ent < 0)).sum())} of {int(sat.sum())}')
        if vr_mode == 'entry':
            ev = map_entry_vr(cat, np.where(sat, ent, -1), frame, window_tdyn, omega_m)
            ps_['y'], ps_['entry_vr'] = ev['y'], ev
            print_cover(ev['cover'], [('all satellites', sat)] + [(lab, mk) for lab, _, mk in classes])
            vr_lab = (rf'$\langle v_r\rangle_t / V_{{\rm entry}}$, {window_tdyn:g} $t_{{\rm dyn}}$ before entry')
    if vr_mode not in ('now', 'entry'):
        raise ValueError("vr_mode must be 'now' or 'entry'")
    if vr_mode == 'entry' and xaxis == 'r':
        raise ValueError("vr_mode='entry' needs xaxis='a_search' or 'a_infall'")
    ps_['_plot'] = dict(xb=xb, xlab=xlab, xline=xline, vr_lab=vr_lab,
                        title=f'{cat["name"]} z = {cat["z"]:.2f} satellite phase space about the {frame} host '
                              f'(v_r incl. Hubble flow' + ((f', time-averaged over {window_tdyn:g} t_dyn' if 'cover' in ps_ else f', mean of last {n_avg} epochs')
                                 if 'n_steps' in ps_ and vr_mode == 'now' else '')
                              + (f'; time-averaged over {window_tdyn:g} t_dyn up to entry' if vr_mode == 'entry' else '')
                              + ')' + (f', M_sat >= {min_mult}' if min_mult else ''),
                        rlab=_rlabel(radius_mass, frame))
    return _plot_phase_hist(cat, edges, ps_, classes, frame, min_mult, vmax, nbins, r_range)


def _plot_phase_hist(cat, edges, ps_, classes, frame, min_mult, vmax, nbins, r_range):
    """The drawing half of ``plot_phase_space``: 2D histograms of ps_['x'] vs ps_['y'] per class and host bin."""
    P = ps_['_plot']
    xb, xlab, xline, vr_lab = P['xb'], P['xlab'], P['xline'], P['vr_lab']
    pops = _host_populations(cat, edges, frame)
    cut = np.ones(len(cat['mass']), bool) if min_mult is None else cat['mass'] >= min_mult
    if r_range is not None:
        cut = cut & (ps_['r_over_R'] >= r_range[0]) & (ps_['r_over_R'] < r_range[1])
    vb = np.linspace(-vmax, vmax, nbins + 1)
    fig, axs = plt.subplots(len(classes), len(pops), figsize=(4.6 * len(pops), 3.6 * len(classes)), sharex=True,
                            sharey=True, squeeze=False, layout='constrained')
    for b, (lab, _, mc, ms) in enumerate(pops):
        nh = max(mc.sum(), 1)
        hs = [np.histogram2d(ps_['x'][ms & mk & cut], ps_['y'][ms & mk & cut], [xb, vb])[0] / nh
              for _, _, mk in classes]
        pos = np.concatenate([h[h > 0] for h in hs] + [np.array([1e-12])])
        norm = LogNorm(vmin=max(pos[pos > 1e-12].min() if (pos > 1e-12).any() else 1e-6, 1e-12),
                       vmax=pos.max() if pos.max() > 1e-12 else 1.)
        for i, ((clab, _, mk), h) in enumerate(zip(classes, hs)):
            ax = axs[i, b]
            im = ax.pcolormesh(xb, vb, np.where(h > 0, h, np.nan).T, norm=norm, cmap='viridis')
            ax.axhline(0, color='w', ls='--', lw=0.8)
            if xline is not None:
                ax.axvline(xline, color='w', ls=':', lw=0.8)
            ax.set_facecolor('0.12')
            ax.set_title(f'{clab}, {lab}\n{int((ms & mk & cut).sum())} sats, {mc.sum()} hosts', fontsize=8)
            if b == 0:
                ax.set_ylabel(vr_lab)
            if i == len(classes) - 1:
                ax.set_xlabel(xlab)
        fig.colorbar(im, ax=axs[:, b], location='right', shrink=0.9, aspect=30, pad=0.01,
                     label='satellites / host / cell' if b == len(pops) - 1 else None)
    fig.suptitle(P['title'] + ('' if r_range is None else
                              f"\n{P['rlab']} in [{r_range[0]:.3g}, {r_range[1]:.3g})"))
    return fig, ps_


def _split_classes(cat, only=None, split_x=None, x=None):
    """``satellite_classes`` restricted to labels in ``only``, each optionally split at r/R = ``split_x`` into
    (label, colour, mask, outer) with outer None (no split), False (r/R <= split_x) or True (r/R > split_x)."""
    out = []
    for lab, col, mk in satellite_classes(cat):
        if only is not None and lab not in only:
            continue
        if split_x is None:
            out.append((lab, col, mk, None))
        else:
            out += [(f'{lab} r/R<={split_x:g}', col, mk & (x <= split_x), False),
                    (f'{lab} r/R>{split_x:g}', col, mk & (x > split_x), True)]
    return out


def _class_line(outer):
    return dict(lw=2.4, alpha=1.) if outer in (None, True) else dict(lw=1.1, alpha=0.6)


def plot_sat_mult(cats, edges, split_x=1., only=None, radius_mass='group', mass_factor=4.5, so_delta=200.,
                  nbins=30, mmin=None, mmax=None):
    """Multiplicity distribution of satellites in each top-host (group-mass) bin, per satellite class
    (``satellite_classes``; restrict with ``only``, e.g. ``('orbiting', 'orphan')``), split at r / R = ``split_x``
    (R: ``host_radius`` with ``radius_mass``). Thick: r/R > split_x; thin: inside. Line style per catalogue.
    Top row: dN/dlog10 M per host; bottom row: the same normalised to unit area (shape only). HBT masses are the
    catalogue's ``mass`` (``LastMaxMass`` with mass='peak', so orphans keep their peak). Returns ``(fig, data)``
    with per-curve counts and median multiplicity."""
    allm = np.concatenate([c['mass'][~c['is_cen']] for c in cats])
    allm = allm[allm > 0]
    mmin, mmax = mmin or allm.min(), mmax or allm.max()
    m_edges = np.logspace(np.log10(mmin), np.log10(mmax * 1.0001), nbins + 1)
    m = np.sqrt(m_edges[1:] * m_edges[:-1])
    dlog = np.diff(np.log10(m_edges))
    nb = len(_edges_for(edges, 0)) - 1
    fig, axs = plt.subplots(2, nb, figsize=(4.2 * nb, 7), sharex=True, sharey='row', height_ratios=[3, 1.6],
                            squeeze=False)
    data, titles = {}, [[] for _ in range(nb)]
    for ci, c in enumerate(cats):
        ls = STYLES[ci % len(STYLES)]
        x = c['r_top'] / host_radius(c, radius_mass, mass_factor, so_delta)
        data[c['name']] = {}
        for b, (lab, _, mc, ms) in enumerate(_populations(c, edges, ci)):
            nh = max(mc.sum(), 1)
            for clab, col, mk, outer in _split_classes(c, only, split_x, x):
                sel = ms & mk
                cnt = np.histogram(c['mass'][sel], m_edges)[0]
                med = float(np.median(c['mass'][sel])) if sel.any() else np.nan
                data[c['name']][(lab, clab)] = dict(m=m, counts=cnt, n_hosts=int(mc.sum()), n_sat=int(sel.sum()),
                                                     median=med)
                kw = dict(ls=ls, color=col, **_class_line(outer))
                axs[0, b].plot(m, cnt / dlog / nh, label=f'{c["name"]} {clab}: {sel.sum()} (med {med:.0f})', **kw)
                if cnt.sum():
                    axs[1, b].plot(m, cnt / dlog / cnt.sum(), **kw)
            if ci == 0:
                titles[b].append(lab)
            titles[b].append(f'{c["name"]}: {mc.sum()} hosts')
    for b in range(nb):
        axs[0, b].set_title('\n'.join([titles[b][0], ', '.join(titles[b][1:])]), fontsize=9)
        axs[0, b].legend(fontsize=6.5)
        axs[1, b].set_xlabel(r'satellite multiplicity $M$ [particles]')
        for ax in axs[:, b]:
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.grid(alpha=0.3)
    axs[0, 0].set_ylabel(r'$dN/d\log_{10}M$ per host')
    axs[1, 0].set_ylabel('normalised')
    fig.suptitle(f'z = {cats[0]["z"]:.2f} satellite multiplicity by class, split at {_rlabel(radius_mass)} = {split_x:g}'
                 + '  (' + ', '.join(f'{c["name"]} {STYLES[i % len(STYLES)]!r}' for i, c in enumerate(cats)) + ')')
    fig.tight_layout()
    return fig, data


def plot_xi_classes(cats, mult_range=None, only=None, split_x=None, radius_mass='group', mass_factor=4.5,
                    so_delta=200., rmin=0.05, rmax=30., nbins=25, r2=True, nthreads=32):
    """Clustering of satellite classes (MAP infalling / orbiting, HBT resolved / orphan; ``only`` restricts, e.g.
    ``('orphan',)``), optionally split at r/R = ``split_x`` (thick: outside). Panels: class auto xi, class x ALL
    centrals of the same catalogue, and that cross over the centrals' auto xi (relative bias of the class, at large
    r). Centrals auto in black on the first panel. ``mult_range=(lo, hi)`` cuts every object (centrals included) on
    its own mass, [lo, hi). Line style per catalogue. Returns ``(fig, data)``."""
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])
    y = (lambda v: r ** 2 * v) if r2 else (lambda v: v)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    data = {}
    for ci, c in enumerate(cats):
        ls = STYLES[ci % len(STYLES)]
        cut = np.ones(len(c['mass']), bool)
        if mult_range is not None:
            cut = (c['mass'] >= mult_range[0]) & (c['mass'] < mult_range[1])
        x = c['r_top'] / host_radius(c, radius_mass, mass_factor, so_delta) if split_x is not None else None
        pc = c['pos'][c['is_cen'] & cut]
        xi_cc, e_cc = _xi(pc, None, r_edges, c['box'], nthreads)
        data[c['name']] = {'centrals': dict(r=r, n=len(pc), auto=xi_cc)}
        axs[0].plot(r, y(xi_cc), ls=ls, color='k', lw=2, label=f'{c["name"]} centrals: {len(pc)}')
        print(f'{c["name"]}: {len(pc)} centrals', flush=True)
        for clab, col, mk, outer in _split_classes(c, only, split_x, x):
            ps_ = c['pos'][mk & cut]
            auto = _xi(ps_, None, r_edges, c['box'], nthreads)[0]
            cross = _xi(ps_, pc, r_edges, c['box'], nthreads)[0]
            data[c['name']][clab] = dict(r=r, n=len(ps_), auto=auto, cross=cross)
            print(f'{c["name"]} {clab}: {len(ps_)}', flush=True)
            kw = dict(ls=ls, color=col, **_class_line(outer))
            axs[0].plot(r, y(auto), label=f'{c["name"]} {clab}: {len(ps_)}', **kw)
            axs[1].plot(r, y(cross), **kw)
            axs[2].plot(r, _ratio(cross, xi_cc), **kw)
    lab = r'$r^2\xi(r)$' if r2 else r'$\xi(r)$'
    for ax, t, yl in zip(axs, ['satellite-class auto', 'class x all centrals', 'cross / centrals auto'],
                         [lab, lab, r'$\xi_{\rm cs}/\xi_{\rm cc}$']):
        ax.set_title(t)
        ax.set_ylabel(yl)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$r$ [$h^{-1}$Mpc]')
        ax.grid(alpha=0.3)
    axs[2].axhline(1, color='gray', ls=':')
    axs[0].legend(fontsize=7)
    fig.suptitle(f'z = {cats[0]["z"]:.2f} clustering of satellite classes'
                 + (f', M in [{mult_range[0]}, {mult_range[1]})' if mult_range else ''))
    fig.tight_layout()
    return fig, data


# ======================================================================================================
# dark-matter particles around a point (HBT input snapshots, slab-ordered in x; nothing is cached)
# ======================================================================================================

DM_BLOCK = 65536
DM_X_MARGIN = 2.5   # Mpc/h: how far x can stray inside a block beyond its two boundary samples (measured <= 1.2)


def _snapshot_files(snap_dir):
    files = sorted(glob.glob(str(Path(snap_dir) / '*.hdf5')))
    if not files:
        raise FileNotFoundError(f'no snapshot files in {snap_dir}')
    return files


def _hit_blocks(d, n, x0, half, box, block=DM_BLOCK, margin=DM_X_MARGIN):
    """Boolean per ``block``-row block of one file: may it hold particles with |x - x0| <= half (periodic)? Abacus
    writes particles in x slabs, so x at the block boundaries (one cheap strided read, nothing cached) bounds the
    block's x to within ``margin``; blocks whose boundaries jump by > box/2 straddle the periodic edge and are
    always read."""
    idx = np.arange(0, n, block)
    xs = d[idx, 0].astype(np.float64)
    xe = np.r_[xs[1:], d[n - 1, 0]]
    lo, hi = np.minimum(xs, xe) - margin, np.maximum(xs, xe) + margin
    hit = (hi - lo) > box / 2
    for sh in (-box, 0., box):
        hit |= (lo <= x0 + half + sh) & (hi >= x0 - half + sh)
    return hit


def _runs(mask):
    """[(start, stop)] of the True runs of a boolean array."""
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.flatnonzero(np.diff(m))
    return list(zip(d[::2], d[1::2]))


def read_dm_window(snap_dir, centre, half, shift=None, block=DM_BLOCK, margin=DM_X_MARGIN):
    """Positions of every DM particle within ``half`` [Mpc/h] (per axis, periodic) of ``centre``, RELATIVE to it,
    from an HBT input snapshot (``snapshot_NNN/snap_NNN.*.hdf5``). Nothing is cached: each call samples x at block
    boundaries and reads only the blocks that can overlap the window (a few % of the snapshot), then keeps the
    particles inside the cube.

    ``centre`` is in the catalogue frame (MAP / ``hbt_catalog``); the files are shifted by +box/2 (see
    ``abacus_to_hbt.py``), which ``shift`` (default box/2) undoes. Returns (N, 3) float64."""
    files = _snapshot_files(snap_dir)
    out = []
    for f in files:
        with h5py.File(f, 'r') as h:
            box = float(np.atleast_1d(h['Header'].attrs['BoxSize'])[0])
            sh = box / 2. if shift is None else shift
            c = np.mod(np.asarray(centre, np.float64) + sh, box)       # centre in the file frame
            d = h['PartType1/Coordinates']
            n = d.shape[0]
            for b0, b1 in _runs(_hit_blocks(d, n, c[0], half, box, block, margin)):
                dp = _periodic_delta(d[b0 * block:min(n, b1 * block)].astype(np.float64), c, box)
                out.append(dp[np.all(np.abs(dp) <= half, axis=1)])
    return np.concatenate(out) if out else np.empty((0, 3))


def knn_density(pos, k=32, nbar=None, r_floor='auto'):
    """k-th-nearest-neighbour density of every point, in particles per (Mpc/h)^3 (``nbar`` given: in units of the
    mean, i.e. 1 + delta). rho_i = k / (4/3 pi r_k^3), r_k excluding the point itself. Uses only the points given,
    so points within ~r_k of the sample's edge are somewhat underestimated.

    ``r_floor``: lower limit on r_k, so every point gets a finite density. Abacus particle positions are quantized
    (1/64 Mpc/h in the n800 timeslices), so in halo cores more than k particles can share one position (r_k = 0).
    'auto' = half the smallest nonzero separation in the sample (only applied where needed); None = no floor."""
    from scipy.spatial import cKDTree
    if len(pos) <= k:
        return np.full(len(pos), np.nan)
    r, _ = cKDTree(pos).query(pos, k=k + 1, workers=-1)
    rk = r[:, -1]
    if r_floor == 'auto':
        nz = r[:, 1:][r[:, 1:] > 0]
        r_floor = 0.5 * nz.min() if nz.size else None
    if r_floor is not None:
        rk = np.maximum(rk, r_floor)
    rho = k / (4. / 3. * np.pi * rk ** 3)
    return rho / nbar if nbar else rho


# ======================================================================================================
# 4. look at one group
# ======================================================================================================

def _dm_snapshot_dir(cats, dm_dir):
    """The HBT input snapshot matching the catalogues' epoch: ``dm_dir`` if it is a ``snapshot_NNN`` directory,
    else ``<dm_dir or HBT root/snapshots>/snapshot_<HBT snap>``; its header redshift must match the catalogues'."""
    hb = next((c for c in cats if 'snap' in c), None)
    if dm_dir is not None and Path(dm_dir).name.startswith('snapshot_'):
        sd = Path(dm_dir)
    else:
        if hb is None:
            raise ValueError('pass dm_dir=.../snapshots/snapshot_NNN (no HBT catalogue to take the snapshot from)')
        root = Path(dm_dir) if dm_dir is not None else Path(hb['hbt_dir']).parent / 'snapshots'
        sd = root / f'snapshot_{hb["snap"]:03d}'
    with h5py.File(_snapshot_files(sd)[0], 'r') as h:
        zs = float(h['Header'].attrs['Redshift'])
    if abs(zs - cats[0]['z']) > 2e-3:
        raise ValueError(f'{sd} is at z={zs:.4f}, the catalogues at z={cats[0]["z"]:.4f}')
    return sd


def plot_group_window(cats, mass_range, box=1.0, pick=0, seed=None, min_mult=None, mass_factor=4.5, so_delta=200.,
                      dm=True, dm_dir=None, knn_k=32, dm_size=1.5, dm_vlim=None, dm_jitter=True, cmap='plasma',
                      markers=('o', '+', 's', 'x'), colors=None):
    """Pick a random central of catalogue ``pick`` (default the MAPs) whose host mass ``top_mass`` (the group mass
    by default) lies in ``mass_range`` = (lo, hi) [particles], and plot every object of every catalogue inside a
    cube of side ``box`` [Mpc/h] centred on it, in the three 2D projections (x-y, x-z, y-z; coordinates relative to
    the centre, periodic).

    Members of the picked group (same top host) get their catalogue's marker (MAP open 'o', HBT '+'), area ~
    mass^(2/3), thick for the central, faded for HBT orphans (``Nbound == 0``); every object NOT in the group is a
    small '.' in the catalogue colour. The dashed circle is ``gf.halo_radius`` of the picked central's
    OWN mass (the finder's radius). ``min_mult`` hides objects below that mass. ``seed`` makes the pick
    reproducible (same seed and catalogues, same pick). Other catalogues' group is the group of their object nearest
    the pick within R (central or not).

    ``dm=True``: every dark-matter particle in the cube (read with ``read_dm_window`` from the HBT input snapshot of
    the same epoch, ``dm_dir`` to override) is drawn as a tiny point on a black background, coloured by its 3D
    k-nearest-neighbour density (``knn_k``; computed from the particles in the cube only) in units of the mean,
    log scale, ``cmap``; densest drawn last. ``dm_vlim`` = (lo, hi) fixes the colour range of 1 + delta.
    ``dm_jitter``: Abacus positions are quantized (the smallest nonzero separation, 1/64 Mpc/h here), which draws
    as a lattice of stacked points; with jitter each particle is DRAWN at a uniform random offset within its own
    quantization cell (display only -- densities use the stored positions).

    Returns ``(fig, info)``: ``info['row']`` is the picked central's row in its source arrays (MAP: the track index
    into scan.npz / pos.npy), plus counts per catalogue, the matched group of each other one, and ``n_dm``."""
    from matplotlib.colors import to_rgba, LogNorm
    from matplotlib.markers import MarkerStyle
    from matplotlib.lines import Line2D
    if colors is None:
        colors = ('cyan', 'lime', 'white', 'magenta') if dm else ('C0', 'C3', 'C2', 'C4')
    src = cats[pick]
    lo, hi = mass_range
    cand = np.flatnonzero(src['is_cen'] & (src['top_mass'] >= lo) & (src['top_mass'] < hi))
    if not cand.size:
        raise ValueError(f'no {src["name"]} central with host mass in [{lo:g}, {hi:g})')
    rng = np.random.default_rng(seed)
    i0 = rng.choice(cand)
    c0 = src['pos'][i0]
    half = box / 2.
    proj = [(0, 1), (0, 2), (1, 2)]
    names = 'xyz'
    fig, axs = plt.subplots(1, 3, figsize=(17 if dm else 16, 5.6))
    info = dict(name=src['name'], row=int(src['row'][i0]), pos=c0, mass=float(src['mass'][i0]),
                group_mass=float(src['group_mass'][i0]), n_candidates=int(cand.size), counts={})
    hdr = dict(NP=cats[0]['NP'], BoxSize=cats[0]['box'])
    R = float(gf.halo_radius(src['top_own_mass'][i0], src['z'], hdr, mass_factor, so_delta))
    info['R'] = R

    if dm:
        sd = _dm_snapshot_dir(cats, dm_dir)
        p = read_dm_window(sd, c0, half)
        nbar = cats[0]['NP'] / cats[0]['box'] ** 3
        rho = knn_density(p, k=knn_k, nbar=nbar)
        o = np.argsort(np.nan_to_num(rho, nan=0.))
        p, rho = p[o], rho[o]
        q = 0.
        if dm_jitter and len(p) > 1:
            from scipy.spatial import cKDTree
            r1 = cKDTree(p).query(p, k=2)[0][:, 1]
            q = float(r1[r1 > 0].min()) if (r1 > 0).any() else 0.
            p = p + np.random.default_rng(0).uniform(-q / 2, q / 2, p.shape)
        info.update(n_dm=len(p), dm_snapshot=str(sd), dm_quantum=q)
        ok = np.isfinite(rho) & (rho > 0)
        vlo, vhi = dm_vlim if dm_vlim else ((np.percentile(rho[ok], [1, 99.9])) if ok.any() else (1., 10.))
        norm = LogNorm(vmin=max(vlo, 1e-3), vmax=max(vhi, vlo * 1.01))
        for ax, (a, b) in zip(axs, proj):
            ax.set_facecolor('black')
            sc_ = ax.scatter(p[ok, a], p[ok, b], c=rho[ok], s=dm_size, cmap=cmap, norm=norm, linewidths=0,
                             rasterized=True, zorder=0)
        fig.subplots_adjust(left=0.05, right=0.9, bottom=0.2, wspace=0.28)
        cb = fig.colorbar(sc_, cax=fig.add_axes([0.915, 0.27, 0.011, 0.6]))
        cb.set_label(rf'DM density $1+\delta$ ({knn_k}-NN, 3D)')

    mmax = max(1., *(c['mass'].max() for c in cats))
    for ci, c in enumerate(cats):
        d = _periodic_delta(c['pos'], c0, c['box'])
        w = np.all(np.abs(d) <= half, axis=1)
        if min_mult is not None:
            w &= c['mass'] >= min_mult
        d, m = d[w], c['mass'][w]
        cen = c['is_cen'][w]
        # the picked group in this catalogue: same top host as the picked central (own catalogue), or, for the
        # others, the group of the object nearest the pick inside R -- a central or a satellite (e.g. HBT has put
        # this halo into a bigger FOF group), so the match is the whole group it belongs to
        if ci == pick:
            gtop = src['top_row'][i0]
        else:
            gtop = None
            if len(m):
                dist = np.linalg.norm(d, axis=1)
                j = int(np.argmin(dist))
                if dist[j] < R:
                    gtop = c['top_row'][w][j]
                    info[f'{c["name"]}_match'] = dict(sep=float(dist[j]), is_central=bool(cen[j]), mass=float(m[j]),
                                                      group_mass=float(c['group_mass'][w][j]))
        member = (c['top_row'][w] == gtop) if gtop is not None else np.zeros(len(m), bool)
        orphan = (c['nbound'][w] == 0) if 'nbound' in c else np.zeros(len(m), bool)
        col, faded, pale = (to_rgba(colors[ci % len(colors)], a) for a in (1.0, 0.45, 0.5))
        mk = markers[ci % len(markers)]
        filled = MarkerStyle(mk).is_filled()
        size = 8 + 400 * (m / mmax) ** (2. / 3.)
        info['counts'][c['name']] = dict(in_window=int(w.sum()), group_members=int(member.sum()),
                                         centrals=int(cen.sum()), orphans=int(orphan.sum()))
        for ax, (a, b) in zip(axs, proj):
            if (~member).any():   # not in the picked group: small dots
                ax.scatter(d[~member, a], d[~member, b], s=10, marker='.', color=[pale], linewidths=0, zorder=2)
            for sel, ec, lw in ((member & ~cen & ~orphan, col, 1.0), (member & ~cen & orphan, faded, 0.8),
                                (member & cen, col, 2.4)):
                if sel.any():
                    kw = dict(facecolors='none', edgecolors=[ec]) if filled else dict(color=[ec])
                    ax.scatter(d[sel, a], d[sel, b], s=size[sel], marker=mk, linewidths=lw, zorder=3, **kw)
    for ax, (a, b) in zip(axs, proj):
        ax.add_patch(plt.Circle((0, 0), R, fill=False, ls='--', color='white' if dm else 'k', lw=0.8, zorder=4))
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect('equal')
        ax.set_xlabel(f'$\\Delta {names[a]}$ [$h^{{-1}}$Mpc]')
        ax.set_ylabel(f'$\\Delta {names[b]}$ [$h^{{-1}}$Mpc]')
        ax.grid(alpha=0.12 if dm else 0.2, color='white' if dm else 'k')
    handles = []
    for ci, c in enumerate(cats):
        n = info['counts'][c['name']]
        handles.append(Line2D([], [], ls='none', marker=markers[ci % len(markers)], mfc='none',
                              mec=colors[ci % len(colors)], color=colors[ci % len(colors)], ms=9,
                              label=f'{c["name"]}: {n["in_window"]} in window, {n["group_members"]} in group'))
    handles.append(Line2D([], [], ls='none', marker='.', color='gray', ms=8, label='. : not in the picked group'))
    handles.append(Line2D([], [], ls='none', marker='o', mfc='none', mec='k', mew=2.4, ms=9, label='thick: central'))
    if any('nbound' in c for c in cats):
        handles.append(Line2D([], [], ls='none', marker='+', color='gray', alpha=0.6, ms=9, label='faded: HBT orphan'))
    handles.append(Line2D([], [], ls='--', color='k', lw=0.8, label=f'R(M_cen) = {R:.3f} (white on black)'))
    if dm:
        handles.append(Line2D([], [], ls='none', marker='.', color=plt.get_cmap(cmap)(0.7), ms=6,
                              label=f'DM particles: {info["n_dm"]}' + (f' (drawn dithered within the {info["dm_quantum"]:.4f} '
                                    'position quantum)' if info.get('dm_quantum') else '')))
    fig.legend(handles=handles, fontsize=8, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f'{src["name"]} central row {info["row"]} at z = {src["z"]:.2f}: own mass {info["mass"]:.0f}, '
                 f'group mass {info["group_mass"]:.0f} particles ({cand.size} candidates in [{lo:g}, {hi:g})); '
                 f'{box:g} $h^{{-1}}$Mpc box at ({c0[0]:.2f}, {c0[1]:.2f}, {c0[2]:.2f})', fontsize=10)
    if not dm:
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig, info


# ======================================================================================================
# 6. MAPs split by their accretion history
# ======================================================================================================

MAP_FORMATION_MULT = 20.   # a MAP forms at this multiplicity (the minimum first-seen mult in the n800 scan)

ACCRETION_MEASURES = {
    'rate': r'$\Delta\ln M / \Delta\ln a$ over the window',
    'recent_frac': r'fraction of $M$ gained in the window',
    'age': r'$\ln(a / a_{\rm first})$ (time since first seen)',
    'mean_rate': r'$\ln(M / M_{\rm form}) / \ln(a / a_{\rm first})$ (mean rate since first seen)',
    'merged_frac': r'fraction of $M$ gained by mergers (final epoch only)',
}


def map_accretion(run_dir, k, measure='rate', window_dlna=0.2, m_form=MAP_FORMATION_MULT):
    """(N,) causal accretion measure of every track at epoch ``k`` from the scan's multiplicity history (NaN for tracks
    not alive at k), plus a dict of what was used. Multiplicity counts accretion AND mergers; only 'merged_frac' can
    separate them, and only at the last epoch (``merged_mass`` sums every merger of the track's whole life).

    measure:
      'rate'        d ln M / d ln a between epoch k and the epoch ``window_dlna`` earlier in ln a. A track first seen
                    inside the window is measured from (``m_form``, its first epoch), so a MAP that formed and never
                    grew has rate 0.
      'recent_frac' 1 - M(start of window) / M(k): the share of the current mass that arrived in the window.
      'age'         ln a(k) - ln a(first epoch alive). At fixed M an older MAP has accreted more slowly on average.
      'mean_rate'   ln(M / m_form) / ln(a / a_first): mean growth rate since formation.
      'merged_frac' merged_mass / M at the last epoch.
    The window is in ln a, not in epochs, because epochs are ~5x denser in time at z < 0.5 than at z > 3."""
    run_dir = Path(run_dir)
    d = np.load(run_dir / 'scan.npz')
    zs = d['redshift']
    K = len(zs)
    k = k % K
    lna = -np.log1p(zs)
    S = d['status']
    alive = (S >= gf.STATUS_CENTRAL) & (S <= gf.STATUS_ORBITING)
    del S
    a_k = alive[:, k]
    first = np.argmax(alive, axis=1)
    M = d['mult']
    m_k = M[:, k].astype(np.float64)
    out = np.full(len(m_k), np.nan)
    info = dict(measure=measure, k=k, z=float(zs[k]), label=ACCRETION_MEASURES[measure])
    if measure in ('rate', 'recent_frac'):
        j = int(np.argmin(np.abs(lna - (lna[k] - window_dlna))))
        j = min(j, k - 1)
        if j < 0:
            raise ValueError(f'no epoch before k={k}')
        born_in = first > j
        m_ref = np.where(born_in, m_form, M[:, j]).astype(np.float64)
        lna_ref = np.where(born_in, lna[first], lna[j])
        if measure == 'rate':
            with np.errstate(divide='ignore', invalid='ignore'):
                v = np.log(m_k / m_ref) / (lna[k] - lna_ref)
            # first seen AT k: no time baseline -- growth from m_form happened before the first epoch
            v = np.where(first == k, np.nan, v)
        else:
            v = 1. - m_ref / m_k
        out[a_k] = v[a_k]
        info.update(window_epoch=j, z_window=float(zs[j]), window_dlna=float(lna[k] - lna[j]),
                    born_in_window=int((born_in & a_k).sum()))
        info['label'] += f' (z = {zs[j]:.2f} to {zs[k]:.2f})'
    elif measure in ('age', 'mean_rate'):
        age = lna[k] - lna[first]
        if measure == 'age':
            v = age
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                v = np.where(age > 0, np.log(m_k / m_form) / age, np.nan)
        out[a_k] = v[a_k]
    elif measure == 'merged_frac':
        if k != K - 1:
            raise ValueError("'merged_frac' is only causal at the last epoch (merged_mass covers the whole life)")
        out[a_k] = d['merged_mass'][a_k] / m_k[a_k]
    else:
        raise ValueError(f'measure must be one of {list(ACCRETION_MEASURES)}')
    return out, info


def accretion_groups(values, n_split=4, edges=None, zero_bin=True):
    """[(label, mask)] splitting ``values`` (NaN = excluded). ``edges``: explicit [lo, hi) cuts. Otherwise
    ``n_split`` equal-number quantile groups, with exact zeros (MAPs that did not grow at all; multiplicity is an
    integer, so these are common at low M) as their own group first when ``zero_bin``."""
    ok = np.isfinite(values)
    out = []
    if edges is not None:
        e = np.asarray(edges, float)
        for lo, hi in zip(e[:-1], e[1:]):
            out.append((f'[{lo:.3g}, {hi:.3g})', ok & (values >= lo) & (values < hi)))
        return out, e
    pos = ok
    if zero_bin:
        z = ok & (values == 0)
        if z.any():
            out.append(('= 0 (no growth)', z))
        pos = ok & (values != 0)
    e = np.unique(np.quantile(values[pos], np.linspace(0, 1, n_split + 1))) if pos.any() else np.array([])
    for i, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        last = i == len(e) - 2
        m = pos & (values >= lo) & ((values <= hi) if last else (values < hi))
        out.append((f'[{lo:.3g}, {hi:.3g}' + (']' if last else ')'), m))
    return out, e


def plot_xi_accretion(cat, mult_range=(20, 50), measure='rate', window_dlna=0.2, n_split=4, edges=None,
                      zero_bin=True, population='all', rmin=0.05, rmax=30., nbins=25, r2=True, cross_all=False,
                      m_form=MAP_FORMATION_MULT, nthreads=32, values=None, min_n=1000):
    """Clustering of MAPs split by their accretion history, at fixed multiplicity.

    ``cat``: a ``map_catalog`` (gives the epoch, positions, central/satellite flags and the scan directory).
    MAPs with own multiplicity in ``mult_range`` = [lo, hi) and in ``population`` ('all', 'central', 'satellite')
    are split by ``map_accretion(measure, window_dlna)`` into ``n_split`` quantile groups (plus a no-growth group,
    ``zero_bin``) or by explicit ``edges``. Left: the measure's distribution with the cuts. Right: xi(r) of each group
    (auto, or with ``cross_all`` its cross-correlation with every MAP in the mass range, which is less noisy for
    small groups), with the whole range in black; bottom: each group / the whole range, ~ the relative bias^2
    (auto) or bias (cross). Legends give N, the satellite fraction and the median M of each group, because at fixed
    M a low accretion rate also selects satellites (they stop growing at infall). ``values``: precomputed
    ``map_accretion`` output to skip the reload. Groups with fewer than ``min_n`` MAPs are reported (printed, and in
    the histogram) but their xi is not measured; use ``cross_all=True`` or a wider range to see them. Returns
    ``(fig, data)``."""
    if values is None:
        values, info = map_accretion(cat['run_dir'], cat['k'], measure, window_dlna, m_form)
    else:
        info = dict(measure=measure, label=ACCRETION_MEASURES[measure])
    v = values[cat['row']]
    lo, hi = mult_range
    sel = (cat['mass'] >= lo) & (cat['mass'] < hi)
    if population == 'central':
        sel &= cat['is_cen']
    elif population == 'satellite':
        sel &= ~cat['is_cen']
    elif population != 'all':
        raise ValueError("population must be 'all', 'central' or 'satellite'")
    vs = np.where(sel, v, np.nan)
    groups, e = accretion_groups(vs, n_split, edges, zero_bin)
    r_edges = np.logspace(np.log10(rmin), np.log10(rmax), nbins + 1)
    r = np.sqrt(r_edges[1:] * r_edges[:-1])

    fig = plt.figure(figsize=(15, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], height_ratios=[3, 1])
    axh, ax, axr = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    cols = plt.cm.plasma(np.linspace(0.05, 0.85, max(len(groups), 1)))
    pall = cat['pos'][sel]
    xi_all, err_all = _xi(pall, None, r_edges, cat['box'], nthreads)
    y = r ** 2 * xi_all if r2 else xi_all
    ax.plot(r, y, color='k', lw=2, label=f'all in range: N={sel.sum()}, f_sat={np.mean(~cat["is_cen"][sel]):.2f}')
    data = dict(r=r, all=dict(xi=xi_all, n=int(sel.sum())), groups={}, info=info, edges=e)
    finite = vs[np.isfinite(vs)]
    xlo, xhi = (np.quantile(finite, [0., 0.995]) if finite.size else (0., 1.))
    xhi = xhi if xhi > xlo else xlo + 1.
    if finite.size:   # display clipped at the 99.5th percentile (long tail); the groups themselves are not
        axh.hist(np.clip(finite, xlo, xhi), bins=np.linspace(xlo, xhi, 81), color='0.6', histtype='stepfilled')
        axh.set_xlim(xlo, xhi)
    for (lab, m), col in zip(groups, cols):
        n = int(m.sum())
        g0, g1 = np.nanmin(vs[m]) if n else np.nan, np.nanmax(vs[m]) if n else np.nan
        if g1 > g0:
            axh.axvspan(max(g0, xlo), min(g1, xhi), color=col, alpha=0.25, lw=0)
        elif n:
            axh.axvline(g0, color=col, lw=3)
        if n < max(min_n, 2):
            print(f'{lab}: {n} MAPs -- fewer than min_n={min_n}, xi not measured')
            ax.plot([], [], color=col, ls=':', label=f'{lab}: N={n} < min_n, not shown')
            continue
        p = cat['pos'][m]
        xi, err = _xi(pall, p, r_edges, cat['box'], nthreads) if cross_all else _xi(p, None, r_edges, cat['box'], nthreads)
        fs, mmed = float(np.mean(~cat['is_cen'][m])), float(np.median(cat['mass'][m]))
        data['groups'][lab] = dict(xi=xi, err=err, n=n, f_sat=fs, median_mult=mmed)
        y, ey = (r ** 2 * xi, r ** 2 * err) if r2 else (xi, err)
        ax.plot(r, y, color=col, label=f'{lab}: N={n}, f_sat={fs:.2f}, med M={mmed:.0f}')
        ax.fill_between(r, y - ey, y + ey, color=col, alpha=0.15, lw=0)
        axr.plot(r, _ratio(xi, xi_all), color=col)
        print(f'{lab}: {n} MAPs, f_sat {fs:.3f}, median M {mmed:.0f}')
    axh.set_xlabel(info['label'] + ' (clipped at 99.5%)', fontsize=9)
    axh.set_ylabel('MAPs')
    axh.set_yscale('log')
    axh.set_title(f'M in [{lo:g}, {hi:g}), {population}')
    kind = 'x all in range' if cross_all else 'auto'
    ax.set_title(f'{kind}')
    ax.set_ylabel(r'$r^2\xi(r)$' if r2 else r'$\xi(r)$')
    if not r2:
        ax.set_yscale('log')
    ax.legend(fontsize=7)
    axr.axhline(1, color='gray', ls=':')
    axr.set_ylim(0, 3)
    axr.set_ylabel('/ all in range')
    axr.set_xlabel(r'$r$ [$h^{-1}$Mpc]')
    for a_ in (ax, axr):
        a_.set_xscale('log')
        a_.grid(alpha=0.3)
    ax.tick_params(labelbottom=False)
    fig.suptitle(f'{cat["name"]} z = {cat["z"]:.2f}: clustering split by {measure}')
    fig.tight_layout()
    return fig, data
