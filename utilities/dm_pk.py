"""Dark-matter power spectra of AbacusAurora and TNG, compared against FLAMINGO.

Three layers:

1. ``compute_dm_pk(kind, path, z)`` measures one sim's DM P(k) at one redshift
   (``kind`` = ``'abacus'`` or ``'tng'``) and caches it under ``DM_PK_CACHE_DIR``.
   With ``compute=False`` it only reads that cache and raises on a miss. That
   makes it safe on a login node: the measurement reads up to ~1e9 particles per
   file. ``load_flamingo_pk(run, z)`` reads FLAMINGO's own P(k) text files over
   hdfstream (a few kB each) and caches them locally.
2. The CLI below fills those caches. Run it on a compute node for Abacus/TNG
   (see pbs/run_dm_pk.pbs). FLAMINGO needs network access to COSMA, so fetch it
   from a login node with ``--flamingo``.
3. ``compare_dm_power_spectra(redshifts, ...)`` reads only the caches and plots
   P(k), plus the ratio to a reference, with one column per redshift.

Every P(k) is returned as a dict in h-units: ``k`` [h/Mpc], ``pk``
[(Mpc/h)^3, shot noise removed], ``shot``, ``nmodes``, ``redshift``,
``boxsize`` [Mpc/h], ``knyq`` (inf for FLAMINGO's tabulated spectra), ``label``.

Abacus timeslice outputs interleave MAP rows with DM particle rows. The DM rows
are the *complete* particle set: after dropping MAPs, the full 'all' output has
exactly NP DM rows and the full subP8 exactly NP/8 (checked for D3A and
TNG300-3-Aurora). So a MAP's member particles are still output as DM rows, and
each MAP row is an extra on top of them. By default MAPs are excluded
(``map_weight='drop'``), which gives the full DM field. ``'mult'`` (weight each MAP
by ``mult``) and ``'one'`` add MAP rows on top of those particles, double-counting
their mass; they're only for deliberately up-weighting MAPs. The cache records
``mass_check`` = sum(w)/(frac*NP). With 'drop' it is below 1 only because MAP
rows inflate the row count used to set the keep probability: 0.9755 for subP8,
so frac=0.05 samples ~4.88% of the DM. That's harmless for P(k), since the shot
noise uses the actual painted count.

``frac`` is a fraction of each sim's DM particles: of NP for Abacus (whichever of
the 'all' / 'subP8' outputs exists at that redshift), of all PartType1 for TNG.

    # compute node: 5% of each sim's particles at z=0.2
    python utilities/dm_pk.py --abacus /flare/Abacus/ajohnson/AbacusAurora_FLAMINGO_D3A_N2500 \\
        /flare/Abacus/ajohnson/AbacusAurora_TNG300-3_wn640_z99PLT \\
        --tng /flare/Abacus/ajohnson/TNG300/TNG300-2/output/ --redshifts 0.2 --frac 0.05
    # login node (network)
    python utilities/dm_pk.py --flamingo L1_m8/L1_m8_DMO L1_m8/L1_m8 --redshifts 0 0.5 1
"""
import argparse
import multiprocessing
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from glob import glob
from pathlib import Path

import numpy as np

DM_PK_CACHE_DIR = '/flare/Abacus/ajohnson/dm_pk_cache'
FLAMINGO_PK_CACHE_DIR = '/flare/Abacus/ajohnson/FLAMINGO/cache/pk'
TNG300_2_BASEPATH = '/flare/Abacus/ajohnson/TNG300/TNG300-2/output/'
ABACUS_FLAMINGO_D3A = '/flare/Abacus/ajohnson/AbacusAurora_FLAMINGO_D3A_N2500'
ABACUS_TNG300_3 = '/flare/Abacus/ajohnson/AbacusAurora_TNG300-3_wn640_z99PLT'
DEFAULT_ABACUS_DIRS = {r'Abacus FLAMINGO-D3A 2500$^3$': ABACUS_FLAMINGO_D3A,
                       r'Abacus TNG300-3 640$^3$': ABACUS_TNG300_3}

DEFAULT_FLAMINGO_RUNS = {'FLAMINGO L1_m8 DMO': 'L1_m8/L1_m8_DMO',
                         'FLAMINGO L1_m8 hydro': 'L1_m8/L1_m8'}
FLAMINGO_H_FALLBACK = 0.681   # FLAMINGO D3A, used only if the run's .yml has no 'h:'


# ----------------------------------------------------------------------------
# P(k) measurement
# ----------------------------------------------------------------------------

def measure_pk(pos, boxsize, w=None, nmesh=1024, nbins=60, nthread=None):
    """TSC + interlaced + compensated monopole P(k) via abacusutils ``calc_power``.

    ``pos`` in Mpc/h (any periodic origin; the TSC paste wraps). Log k bins from
    the fundamental to Nyquist; empty bins are dropped. Shot noise
    L^3 sum(w^2)/(sum w)^2 is subtracted and returned as ``shot``.
    """
    from abacusnbody.analysis.power_spectrum import calc_power

    pos = np.ascontiguousarray(pos, dtype=np.float32)
    n = len(pos)
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        # abacusutils bug: get_field (power_spectrum.py:856) turns the pasted
        # mesh into an overdensity with normalize_field(tot_weight=len(pos)),
        # i.e. delta = field * nmesh^3/N - 1. The mesh actually sums to sum(w),
        # so with wbar = sum(w)/N this gives delta = wbar*(1 + delta_true) - 1:
        # every mode with k > 0 is scaled by wbar, and P(k) by wbar^2. Rescaling
        # the weights to mean 1 (sum(w) = N) makes the two normalizations agree.
        # (With map_weight='drop' there are no weights and this never runs.)
        w = (w * (n / w.sum())).astype(np.float32)
        shot = boxsize**3 * float(np.sum(w.astype(np.float64)**2)) / n**2
    else:
        shot = boxsize**3 / n

    kf, knyq = 2 * np.pi / boxsize, np.pi * nmesh / boxsize
    kbins = np.geomspace(kf, knyq, nbins + 1)
    kw = {} if nthread is None else {'nthread': nthread}
    t = calc_power(pos, boxsize, kbins=kbins, k_max=knyq, nmesh=nmesh, w=w, **kw)

    nmodes = np.asarray(t['N_mode']).ravel()
    keep = nmodes > 0
    return dict(k=np.asarray(t['k_avg']).ravel()[keep],
                pk=np.asarray(t['power']).ravel()[keep] - shot,
                shot=shot, nmodes=nmodes[keep], boxsize=float(boxsize), knyq=knyq,
                npart=n)


# ----------------------------------------------------------------------------
# Abacus reader
# ----------------------------------------------------------------------------

def abacus_redshifts(sdir):
    """Redshifts with a ``subsamples/z*`` directory, mapped to the sampler there
    ('all' if full-particle files exist, else 'subP8')."""
    out = {}
    for d in glob(str(Path(sdir) / 'subsamples' / 'z*')):
        m = re.fullmatch(r'z(\d+\.\d+)', Path(d).name)
        if not m:
            continue
        if glob(str(Path(d) / '*' / 'particles_all_*.asdf')):
            out[float(m.group(1))] = 'all'
        elif glob(str(Path(d) / '*' / 'particles_subP8_*.asdf')):
            out[float(m.group(1))] = 'subP8'
    return dict(sorted(out.items()))


def _abacus_header(f):
    import asdf
    with asdf.open(f, lazy_load=True, memmap=False) as af:
        h = af['header']
        return {k: h[k] for k in ('BoxSize', 'NP', 'Redshift', 'TimesliceSubsampleLayout') if k in h}


def _abacus_nrows(files):
    """Total rows across timeslice files, from the array shapes (no decompression)."""
    import asdf
    import abacusnbody.data.read_abacus  # noqa: F401  registers the blsc compression
    n = 0
    for f in files:
        with asdf.open(f, lazy_load=True, memmap=False) as af:
            n += af['data']['timeslice_subsample'].shape[0]
    return n


def _read_abacus_file(args, frac, map_weight, seed):
    """Random fraction ``frac`` of one timeslice file's rows -> (pos, w, nrows, nmap)."""
    import asdf
    import abacusnbody.data.read_abacus  # noqa: F401  registers the blsc compression
    from abacusnbody.data.output_particle import unpack_output_particle

    ifile, fn = args
    with asdf.open(fn, lazy_load=True, memmap=False) as af:
        raw = np.asarray(af['data']['timeslice_subsample'])
    nrows = len(raw)
    if frac < 1:
        rng = np.random.default_rng([seed, ifile])
        raw = raw[rng.random(nrows, dtype=np.float32) < frac]
    cols = unpack_output_particle(raw, fields=('pos', 'is_map', 'mult'))
    del raw
    is_map = cols['is_map']
    pos = cols['pos']
    if map_weight == 'drop':
        pos, w = pos[~is_map], None
    elif map_weight == 'one':
        w = None
    elif map_weight == 'mult':
        w = np.where(is_map, cols['mult'], 1).astype(np.float32)
    else:
        raise ValueError(f"map_weight must be 'mult', 'one' or 'drop', not {map_weight!r}")
    return pos, w, nrows, int(is_map.sum())


def read_abacus_pos(sdir, z, frac=0.01, map_weight='drop', seed=0, nworkers=4, ztol=5e-3):
    """Positions (Mpc/h) and weights of a random fraction of an Abacus timeslice.

    ``frac`` is the fraction of *all* the simulation's particles (NP) to use,
    whichever output is on disk: the 'all' files where they exist, else 'subP8'
    (~12.8% of NP). Each file's rows are kept with probability
    frac * NP / (rows in the output), which must be <= 1; e.g. frac=0.05 from
    subP8 keeps ~39% of its rows. ``frac='all'`` keeps every row of the output (the
    full subP8 is ~12.8% of NP). Rows are kept independently (Bernoulli) before
    unpacking, so memory scales with the rows kept plus one raw file per worker
    (~24 GB for a 1e9-row 'all' file).
    """
    avail = abacus_redshifts(sdir)
    if not avail:
        raise FileNotFoundError(f'no subsamples/z*/ particle outputs under {sdir}')
    zs = np.array(list(avail))
    zf = float(zs[np.argmin(np.abs(zs - z))])
    if abs(zf - z) > ztol:
        raise ValueError(f'{sdir}: no output within {ztol} of z={z}; available: {list(avail)}')
    sampler = avail[zf]
    files = sorted(glob(str(Path(sdir) / 'subsamples' / f'z{zf:.3f}' / '*' / f'particles_{sampler}_*.asdf')))
    hdr = _abacus_header(files[0])
    nrows_total = _abacus_nrows(files)
    if frac == 'all':                     # every row of the output, e.g. the full subP8
        frac = nrows_total / hdr['NP']
    keep = frac * hdr['NP'] / nrows_total
    if keep > 1 + 1e-9:
        raise ValueError(f'{sdir} z={zf}: frac={frac} of NP needs {keep:.2f}x the {sampler} rows '
                         f'({nrows_total / hdr["NP"]:.4f} of NP); lower frac')

    worker = partial(_read_abacus_file, frac=min(keep, 1.0), map_weight=map_weight, seed=seed)
    # forkserver: see read_maplog_dir in utilities.py -- a fork()ed worker inherits
    # blosc2's thread-pool state without its threads and can hang on first decompress.
    with ProcessPoolExecutor(max_workers=nworkers,
                             mp_context=multiprocessing.get_context('forkserver')) as ex:
        res = list(ex.map(worker, enumerate(files)))

    pos = np.concatenate([r[0] for r in res])
    w = None if res[0][1] is None else np.concatenate([r[1] for r in res])
    nrows = sum(r[2] for r in res)
    sumw = float(w.sum()) if w is not None else float(len(pos))
    out = dict(pos=pos, w=w, boxsize=float(hdr['BoxSize']), redshift=zf, sampler=sampler,
               frac=frac, keep=keep, nrows=nrows, nmap=sum(r[3] for r in res), NP=int(hdr['NP']))
    out['mass_check'] = sumw / (frac * hdr['NP'])
    return out


# ----------------------------------------------------------------------------
# TNG reader
# ----------------------------------------------------------------------------

def tng_dm_redshifts(basePath):
    """{redshift: snapno} for every ``snapdir_NNN`` with particle files."""
    import h5py
    out = {}
    for d in sorted(glob(str(Path(basePath) / 'snapdir_*'))):
        sn = int(Path(d).name.split('_')[-1])
        f0 = Path(d) / f'snap_{sn:03d}.0.hdf5'
        if f0.is_file():
            with h5py.File(f0, 'r') as f:
                out[float(f['Header'].attrs['Redshift'])] = sn
    return dict(sorted(out.items()))


def _read_tng_file(args, frac, seed):
    import h5py
    ifile, fn = args
    with h5py.File(fn, 'r') as f:
        if 'PartType1' not in f:
            return np.empty((0, 3), np.float32)
        ds = f['PartType1/Coordinates']
        keep = np.random.default_rng([seed, ifile]).random(ds.shape[0]) < frac
        return (ds[:][keep] / 1e3).astype(np.float32)        # kpc/h -> Mpc/h


def read_tng_dm_pos(basePath, z, max_p=1e8, frac=None, seed=0, nworkers=8, ztol=5e-3):
    """Random DM (PartType1) positions in Mpc/h from the TNG snapshot nearest z:
    a fraction ``frac`` of all DM particles if given, else ~``max_p`` of them.

    Each particle is kept independently, so there are no duplicates. (The
    older ``get_particle_pos_tng`` samples with replacement; duplicate pairs add
    small-scale power.)"""
    import h5py
    avail = tng_dm_redshifts(basePath)
    zs = np.array(list(avail))
    zf = float(zs[np.argmin(np.abs(zs - z))])
    if abs(zf - z) > ztol:
        raise ValueError(f'{basePath}: no snapshot within {ztol} of z={z}; available: '
                         + ', '.join(f'{x:.3f}' for x in zs))
    sn = avail[zf]
    files = sorted(glob(str(Path(basePath) / f'snapdir_{sn:03d}' / f'snap_{sn:03d}.*.hdf5')))
    with h5py.File(files[0], 'r') as f:
        hdr = f['Header'].attrs
        ntot = int(hdr['NumPart_Total'][1]) + (int(hdr['NumPart_Total_HighWord'][1]) << 32)
        boxsize = float(hdr['BoxSize']) / 1e3
    frac = min(1.0, max_p / ntot) if frac is None else frac
    worker = partial(_read_tng_file, frac=frac, seed=seed)
    with ProcessPoolExecutor(max_workers=nworkers,
                             mp_context=multiprocessing.get_context('forkserver')) as ex:
        pos = np.concatenate(list(ex.map(worker, enumerate(files))))
    return dict(pos=pos, w=None, boxsize=boxsize, redshift=zf, snapno=sn, frac=frac, ntot=ntot)


# ----------------------------------------------------------------------------
# Cached measurement
# ----------------------------------------------------------------------------

def _pk_cache_path(kind, path, z, nmesh, tag, cache_dir):
    name = Path(str(path).rstrip('/')).name
    if kind == 'tng':        # .../TNG300-2/output -> TNG300-2
        name = Path(str(path).rstrip('/')).parent.name
    return Path(cache_dir) / f'{kind}_{name}_z{z:.3f}_nmesh{nmesh}_{tag}.npz'


def _load_npz(p):
    d = np.load(p, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    for k in out:
        if out[k].ndim == 0:
            out[k] = out[k].item()
    return out


def compute_dm_pk(kind, path, z, nmesh=1024, nbins=60, frac=None, max_p=1e8,
                  map_weight='drop', seed=0, nworkers=None, nthread=None,
                  compute=True, force=False, ztol=5e-3, label=None,
                  cache_dir=DM_PK_CACHE_DIR):
    """Cached DM P(k) of one sim at the output nearest ``z``.

    kind : 'abacus' (``path`` = sim directory) or 'tng' (``path`` = TNG ``output/`` basePath).
    frac : fraction of the sim's DM particles to use (Abacus: of NP, from whichever
        output exists; default 0.01; 'all' = every row of that output, e.g. the full
        subP8. TNG: of all PartType1, 'all' = 1; default: use ``max_p``).
    max_p : TNG target particle count, used when ``frac`` is None.
    compute : if False, only read the cache; raise FileNotFoundError on a miss.
    force : recompute even if cached.
    """
    if kind == 'abacus':
        avail = abacus_redshifts(path)
        zs = np.array(list(avail))
    elif kind == 'tng':
        avail = tng_dm_redshifts(path)
        zs = np.array(list(avail))
    else:
        raise ValueError(f"kind must be 'abacus' or 'tng', not {kind!r}")
    if len(zs) == 0:
        raise FileNotFoundError(f'no particle outputs under {path}')
    zf = float(zs[np.argmin(np.abs(zs - z))])
    if abs(zf - z) > ztol:
        raise ValueError(f'{path}: no output within {ztol} of z={z}; available: '
                         + ', '.join(f'{x:.3f}' for x in zs))

    if kind == 'abacus':
        frac = 0.01 if frac is None else frac
        tag = f'{avail[zf]}-fNP{frac if frac == "all" else format(frac, "g")}-w{map_weight}-s{seed}'
    else:
        frac = 1.0 if frac == 'all' else frac
        tag = (f'f{frac:g}' if frac is not None else f'p{max_p:.0e}') + f'-s{seed}'
    cpath = _pk_cache_path(kind, path, zf, nmesh, tag, cache_dir)

    if cpath.is_file() and not force:
        out = _load_npz(cpath)
    elif not compute:
        raise FileNotFoundError(f'{cpath} not cached; run utilities/dm_pk.py on a compute node')
    else:
        t0 = time.time()
        if kind == 'abacus':
            d = read_abacus_pos(path, zf, frac=frac, map_weight=map_weight, seed=seed,
                                nworkers=nworkers or 4, ztol=ztol)
            extra = dict(sampler=d['sampler'], frac=d['frac'], keep=d['keep'], nrows=d['nrows'],
                         nmap=d['nmap'], mass_check=d['mass_check'], map_weight=map_weight)
        else:
            d = read_tng_dm_pos(path, zf, max_p=max_p, frac=frac, seed=seed, nworkers=nworkers or 8,
                                ztol=ztol)
            extra = dict(snapno=d['snapno'], frac=d['frac'], ntot=d['ntot'])
        t_read = time.time() - t0
        out = measure_pk(d['pos'], d['boxsize'], w=d['w'], nmesh=nmesh, nbins=nbins, nthread=nthread)
        out.update(extra, redshift=d['redshift'], nmesh=nmesh, kind=kind, path=str(path),
                   t_read=t_read, t_total=time.time() - t0)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cpath, **out)
        print(f'{cpath.name}: {out["npart"]:.3g} particles, read {t_read:.0f}s, '
              f'total {out["t_total"]:.0f}s'
              + (f', mass_check={out["mass_check"]:.4f}' if kind == 'abacus' else ''), flush=True)

    out['label'] = label or Path(str(path).rstrip('/')).name
    return out


# ----------------------------------------------------------------------------
# FLAMINGO
# ----------------------------------------------------------------------------

def _flamingo_remote(root_dir, run):
    if root_dir is None:
        import hdfstream
        root_dir = hdfstream.open('cosma', '/')
    return root_dir, f'FLAMINGO/{run}'


def _flamingo_text(root_dir, remote_path):
    # binary mode: text mode needs a server-sent encoding, which .yml files lack
    with root_dir[remote_path].open(mode='rb') as fh:
        s = fh.read()
    return s.decode() if isinstance(s, bytes) else s


def flamingo_pk_index(run, root_dir=None, cache_dir=FLAMINGO_PK_CACHE_DIR, fetch=True):
    """(redshifts, meta) for a FLAMINGO run's P(k) outputs, cached locally.

    Reads ``output_list_ps.txt`` (one redshift per P(k) output, in output order)
    and, from the run's .yml, ``h``, ``Omega_cdm``, ``Omega_b`` and whether it is
    a hydro run (``meta`` keys: h, Omega_cdm, Omega_b, hydro)."""
    d = Path(cache_dir) / run.replace('/', '__')
    p = d / 'index.npz'
    if p.is_file():
        x = np.load(p)
        if 'Omega_cdm' in x.files:          # older indexes lack the cosmology: refetch
            return x['z'], dict(h=float(x['h']), Omega_cdm=float(x['Omega_cdm']),
                                Omega_b=float(x['Omega_b']), hydro=bool(x['hydro']))
    if not fetch:
        raise FileNotFoundError(f'{p} not cached (or predates the cosmology fields); '
                                'fetch it from a node with network access')
    root_dir, base = _flamingo_remote(root_dir, run)
    z = np.loadtxt(_flamingo_text(root_dir, f'{base}/output_list_ps.txt').splitlines(), comments='#')
    yml = [n for n in root_dir[base].keys() if n.endswith('.yml') and n.startswith('flamingo_')]
    if len(yml) != 1:
        raise RuntimeError(f'FLAMINGO {run}: expected one flamingo_*.yml, found {yml}')
    text = _flamingo_text(root_dir, f'{base}/{yml[0]}')

    def param(name):
        m = re.search(rf'^\s*{name}:\s*([0-9.eE+-]+)', text, re.M)
        if not m:
            raise RuntimeError(f'FLAMINGO {run}: no {name} in {yml[0]}')
        return float(m.group(1))

    meta = dict(h=param('h'), Omega_cdm=param('Omega_cdm'), Omega_b=param('Omega_b'),
                hydro='_hydro_' in yml[0])
    d.mkdir(parents=True, exist_ok=True)
    np.savez(p, z=z, **meta)
    return z, meta


def load_flamingo_pk(run, z, component='cdm', root_dir=None, ztol=0.02, label=None,
                     cache_dir=FLAMINGO_PK_CACHE_DIR, fetch=True):
    """FLAMINGO's shot-noise-subtracted P(k) at the output nearest ``z``, in h-units.

    run : e.g. 'L1_m8/L1_m8_DMO' or 'L1_m8/L1_m8' (path under FLAMINGO/ on hdfstream).
    component : 'cdm' (compare against DM particles), 'matter', ...
    fetch : if False, never touch the network (raise on a cache miss).
    The raw text is cached under ``cache_dir/<run>/``; k [1/Mpc] and P [Mpc^3]
    are converted with the run's h.

    Hydro 'cdm' normalization: FLAMINGO's cdm spectrum is normalized to the same
    mean density in the hydro and DMO runs, but in the hydro run the CDM carries
    only Omega_cdm while the DMO run's DM particles carry Omega_cdm + Omega_b. So the
    raw hydro/DMO ratio sits at (Omega_cdm/(Omega_cdm+Omega_b))^2 = 0.706 on all
    scales (measured: 0.708). For a hydro run with component='cdm', P is multiplied
    by ((Omega_cdm+Omega_b)/Omega_cdm)^2, so it is the CDM's own clustering on the
    DMO run's normalization (``cdm_rescale`` records the factor).
    """
    zs, meta = flamingo_pk_index(run, root_dir=root_dir, cache_dir=cache_dir, fetch=fetch)
    h = meta['h']
    i = int(np.argmin(np.abs(zs - z)))
    if abs(zs[i] - z) > ztol:
        raise ValueError(f'FLAMINGO {run}: no P(k) output within {ztol} of z={z}')
    fname = f'power_{component}_{i:04d}.txt'
    p = Path(cache_dir) / run.replace('/', '__') / fname
    if not p.is_file():
        if not fetch:
            raise FileNotFoundError(f'{p} not cached; fetch it from a node with network access')
        root_dir, base = _flamingo_remote(root_dir, run)
        p.write_text(_flamingo_text(root_dir, f'{base}/power_spectra/{fname}'))
    a = np.loadtxt(p, comments='#')
    if abs(a[0, 0] - zs[i]) > 1e-3:
        raise RuntimeError(f'{p}: file redshift {a[0, 0]} != output_list_ps.txt {zs[i]}')
    rescale = 1.0
    if meta['hydro'] and component == 'cdm':
        rescale = ((meta['Omega_cdm'] + meta['Omega_b']) / meta['Omega_cdm'])**2
    return dict(k=a[:, 1] / h, pk=a[:, 2] * h**3 * rescale, shot=float(a[0, 3]) * h**3 * rescale,
                nmodes=None, redshift=float(a[0, 0]), boxsize=np.nan, knyq=np.inf,
                h=h, run=run, component=component, cdm_rescale=rescale,
                label=label or f'FLAMINGO {run}')


# ----------------------------------------------------------------------------
# Comparison plot
# ----------------------------------------------------------------------------

def compare_dm_power_spectra(redshifts, abacus_dirs=None, tng_basePath=TNG300_2_BASEPATH,
                             tng_label='TNG300-2 (hydro)', flamingo_runs=None,
                             reference='FLAMINGO L1_m8 DMO', component='cdm',
                             kmax_frac_nyquist=0.5, kmax=20.0, ratio_ylim=(0.9, 1.1), ztol=0.02,
                             nmesh=1024, abacus_kw=None, tng_kw=None,
                             panel_size=(4.5, 3.5), save=False, str_identifier=''):
    """P(k) (top) and P/P_reference (bottom), one column per redshift.

    Reads caches only: Abacus/TNG must have been measured (``compute_dm_pk``, via
    the CLI) and FLAMINGO fetched (``load_flamingo_pk``). A miss raises and names
    the missing entry. Each source uses its output nearest the column's redshift,
    within ``ztol``. Every curve is cut at ``kmax`` [h/Mpc] (also the x-axis limit), and
    measured spectra additionally at ``kmax_frac_nyquist`` x k_Nyquist, whichever is lower.

    abacus_dirs : {label: sim_dir}; default ``DEFAULT_ABACUS_DIRS`` (D3A 2500^3 and TNG300-3 640^3).
    tng_basePath : None to omit TNG.
    flamingo_runs : {label: run}; default ``DEFAULT_FLAMINGO_RUNS`` (L1_m8 DMO and hydro).
    reference : label of the ratio denominator, or None to drop the ratio row.
    abacus_kw, tng_kw : extra kwargs to ``compute_dm_pk`` (must match the cached run,
        e.g. frac / max_p / map_weight / seed).
    """
    import matplotlib.pyplot as plt

    redshifts = np.atleast_1d(redshifts).astype(float)
    if abacus_dirs is None:
        abacus_dirs = DEFAULT_ABACUS_DIRS
    if flamingo_runs is None:
        flamingo_runs = DEFAULT_FLAMINGO_RUNS
    abacus_kw, tng_kw = abacus_kw or {}, tng_kw or {}

    nrow = 1 if reference is None else 2
    fig, axes = plt.subplots(nrow, len(redshifts), sharex=True, sharey='row', squeeze=False,
                             figsize=(panel_size[0] * len(redshifts), panel_size[1] * (1 + 0.6 * (nrow - 1))),
                             gridspec_kw={'height_ratios': [1, 0.6][:nrow], 'hspace': 0, 'wspace': 0})
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    missing = []

    for col, z in enumerate(redshifts):
        curves = []
        for lab, run in flamingo_runs.items():
            try:
                curves.append(load_flamingo_pk(run, z, component=component, ztol=ztol, label=lab, fetch=False))
            except ValueError as e:      # no output near this z: leave it out of the panel
                print(f'skip: {e}')
            except FileNotFoundError as e:
                missing.append(f'{lab} z={z:g}: {e}')
        for lab, sdir in abacus_dirs.items():
            try:
                curves.append(compute_dm_pk('abacus', sdir, z, nmesh=nmesh, compute=False, ztol=ztol,
                                            label=lab, **abacus_kw))
            except ValueError as e:      # no output near this z: leave it out of the panel
                print(f'skip: {e}')
            except FileNotFoundError as e:
                missing.append(f'{lab} z={z:g}: {e}')
        if tng_basePath is not None:
            try:
                curves.append(compute_dm_pk('tng', tng_basePath, z, nmesh=nmesh, compute=False, ztol=ztol,
                                            label=tng_label, **tng_kw))
            except ValueError as e:      # no output near this z: leave it out of the panel
                print(f'skip: {e}')
            except FileNotFoundError as e:
                missing.append(f'{tng_label} z={z:g}: {e}')

        ref = next((c for c in curves if c['label'] == reference), None)
        if reference is not None and ref is None:
            missing.append(f'reference {reference!r} z={z:g}')
        ax = axes[0, col]
        for i, c in enumerate(curves):
            kcut = min(kmax, kmax_frac_nyquist * c['knyq'])
            m = (c['k'] <= kcut) & (c['pk'] > 0)
            style = dict(color=colors[i % len(colors)], lw=1.5,
                         ls='-' if c['label'].startswith('FLAMINGO') else '--')
            ax.loglog(c['k'][m], c['pk'][m], label=f"{c['label']} (z={c['redshift']:.2f})", **style)
            if ref is not None:
                mr = m & (c['k'] >= ref['k'][0]) & (c['k'] <= ref['k'][-1])
                pref = np.exp(np.interp(np.log(c['k'][mr]), np.log(ref['k']), np.log(np.clip(ref['pk'], 1e-30, None))))
                axes[1, col].semilogx(c['k'][mr], c['pk'][mr] / pref, **style)
        ax.set_title(f'z = {z:g}')
        ax.legend(fontsize=7, loc='lower left')
        if ref is not None:
            axes[1, col].axhspan(0.99, 1.01, color='0.85', zorder=0)
            axes[1, col].axhline(1, color='0.4', lw=0.8)
            axes[1, col].set_ylim(*ratio_ylim)
            axes[1, col].set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')
        else:
            ax.set_xlabel(r'$k\ [h\,{\rm Mpc}^{-1}]$')

    axes[0, 0].set_ylabel(r'$P_{\rm %s}(k)\ [(h^{-1}{\rm Mpc})^3]$' % component)
    if nrow == 2:
        axes[1, 0].set_ylabel(f'P / P[{reference}]', fontsize=9)
    axes[0, 0].set_xlim(right=kmax)          # sharex: applies to every panel
    if missing:
        raise FileNotFoundError('missing cached spectra:\n  ' + '\n  '.join(missing))
    if save:
        Path('Images').mkdir(exist_ok=True)
        fig.savefig(f'Images/dm_pk_comparison{str_identifier}.pdf', bbox_inches='tight')
    return fig, axes


# ----------------------------------------------------------------------------
# Run the measurements (notebook on a compute node, or the CLI)
# ----------------------------------------------------------------------------

def _on_login_node():
    import socket
    return '-uan-' in socket.gethostname()          # Aurora login nodes: aurora-uan-NNNN


def run_dm_pk(redshifts, abacus_dirs=None, tng_basePath=TNG300_2_BASEPATH, flamingo_runs=None,
              abacus_kw=None, tng_kw=None, component='cdm', nmesh=1024, nbins=60,
              nworkers=None, nthread=None, force=False, ztol=0.02, allow_login_node=False):
    """Measure (and cache) every Abacus/TNG P(k), and fetch FLAMINGO's, for ``redshifts``.

    This is what ``compare_dm_power_spectra`` then reads. Cached entries are skipped
    unless ``force``. Arguments mirror ``compare_dm_power_spectra``; ``abacus_kw`` /
    ``tng_kw`` go to ``compute_dm_pk`` (e.g. ``dict(frac=0.05)``) and must match
    there. Refuses to run on a login node (it reads ~1e9 particles per sim) unless
    ``allow_login_node``. FLAMINGO needs network access to COSMA: if a node has
    none, that fetch is reported and skipped, and the Abacus/TNG work still runs.

    Returns a list of one summary dict per (source, redshift).
    """
    if _on_login_node() and not allow_login_node:
        raise RuntimeError('run_dm_pk reads ~1e9 particles per sim; run it on a compute node '
                           '(or pass allow_login_node=True)')
    redshifts = np.atleast_1d(redshifts).astype(float)
    abacus_dirs = DEFAULT_ABACUS_DIRS if abacus_dirs is None else abacus_dirs
    flamingo_runs = DEFAULT_FLAMINGO_RUNS if flamingo_runs is None else flamingo_runs
    abacus_kw, tng_kw = abacus_kw or {}, tng_kw or {}
    summary = []

    for lab, run in flamingo_runs.items():
        for z in redshifts:
            try:
                d = load_flamingo_pk(run, z, component=component, ztol=ztol, label=lab)
                summary.append(dict(source=lab, z_req=z, z=d['redshift'], status='ok'))
            except Exception as e:      # typically no network on this node
                print(f'FLAMINGO {run} z={z:g}: not fetched ({type(e).__name__}: {e})', flush=True)
                summary.append(dict(source=lab, z_req=z, status=f'failed: {e}'))

    jobs = [('abacus', lab, p, abacus_kw) for lab, p in abacus_dirs.items()]
    if tng_basePath is not None:
        jobs.append(('tng', 'TNG300-2 (hydro)', tng_basePath, tng_kw))
    for kind, lab, path, kw in jobs:
        for z in redshifts:
            t0 = time.time()
            try:
                d = compute_dm_pk(kind, path, z, nmesh=nmesh, nbins=nbins, nworkers=nworkers,
                                  nthread=nthread, force=force, ztol=ztol, label=lab, **kw)
            except ValueError as e:      # no output near this z: skip, keep going
                print(f'skip {lab} z={z:g}: {e}', flush=True)
                summary.append(dict(source=lab, z_req=z, status=f'skipped: {e}'))
                continue
            summary.append(dict(source=lab, z_req=z, z=d['redshift'], status='ok',
                                npart=d['npart'], seconds=round(time.time() - t0, 1),
                                mass_check=d.get('mass_check')))
            print(f'{lab} z={d["redshift"]:.3f}: {d["npart"]:.3g} particles '
                  f'({time.time() - t0:.0f}s; 0s means it was cached)', flush=True)
    return summary


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--redshifts', type=float, nargs='+', required=True)
    ap.add_argument('--abacus', nargs='*', default=[], help='Abacus sim directories')
    ap.add_argument('--tng', nargs='*', default=[], help='TNG output/ basePaths')
    ap.add_argument('--flamingo', nargs='*', default=[], help="FLAMINGO runs, e.g. L1_m8/L1_m8_DMO (needs network)")
    ap.add_argument('--component', default='cdm')
    ap.add_argument('--nmesh', type=int, default=1024)
    ap.add_argument('--nbins', type=int, default=60)
    ap.add_argument('--frac', type=lambda x: x if x == 'all' else float(x), default=None,
                    help='fraction of each sim\'s DM particles (Abacus: of NP, default 0.01, "all" = every row of the '
                         'output, e.g. full subP8; TNG: default --max-p)')
    ap.add_argument('--max-p', type=float, default=1e8, help='TNG particle count when --frac is not given')
    ap.add_argument('--map-weight', default='drop', choices=['drop', 'mult', 'one'], help='MAPs: drop (default), weight by mult, or count as one')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=None, help='file-reading processes')
    ap.add_argument('--nthread', type=int, default=None, help='numba threads for the mesh/FFT')
    ap.add_argument('--ztol', type=float, default=0.02)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    for run in a.flamingo:
        for z in a.redshifts:
            d = load_flamingo_pk(run, z, component=a.component, ztol=a.ztol)
            print(f'FLAMINGO {run} {a.component} z={d["redshift"]:.3f}: {len(d["k"])} k bins (h={d["h"]})', flush=True)
    for kind, paths in (('abacus', a.abacus), ('tng', a.tng)):
        for path in paths:
            for z in a.redshifts:
                try:
                    compute_dm_pk(kind, path, z, nmesh=a.nmesh, nbins=a.nbins, frac=a.frac, max_p=a.max_p,
                                  map_weight=a.map_weight, seed=a.seed, nworkers=a.nworkers,
                                  nthread=a.nthread, force=a.force, ztol=a.ztol)
                except ValueError as e:      # no output near this z: skip, keep going
                    print(f'skip: {e}', flush=True)


if __name__ == '__main__':
    main()
