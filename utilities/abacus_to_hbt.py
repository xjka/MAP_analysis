#!/usr/bin/env python3
"""Rewrite Abacus Aurora timeslice particle files as HDF5 snapshots for HBT-HERONS.

HBT-HERONS has no Abacus reader, so we write a format one of its readers takes. Both supported
readers take the particles AND their FOF membership from the snapshot files themselves (one FOF id
per particle); particle order is irrelevant because HBT sorts by group itself. So the snapshots stay
in Abacus read order, and FOF labels are just one more column.

--format swiftsim (DEFAULT). SWIFT layout read by src/io/swiftsim_io: PartType1/{Coordinates,
    Velocities, ParticleIDs, Masses, FOFGroupIDs}, each with an `a-scale exponent` attribute, plus
    the Header / Cosmology / Units / PhysicalConstants/CGS / Parameters metadata the reader requires.
    Units are DECLARED in the file (Units group) and HBT adopts them, so hbt.conf carries none.
    Ungrouped particles get FOF id SWIFT_NULL_GROUP (2^31-1, SWIFT's own default, declared in
    Parameters/FOF:group_id_default): the reader's group loader requires the null id to sort AFTER
    every real group id, so -1 is not allowed here. Masses are a constant, stored as an HDF5
    fill-value dataset with no chunks ever written (no disk cost; reads return the fill value).
--format apostle. EAGLE layout read by src/io/apostle_io: PartType1/{Coordinates, Velocity,
    ParticleIDs, GroupNumber}, negative = in no group. DO NOT USE for HBT at commit c728ee07: that
    reader never sets Particle_t::HostId (ParticleHost_t shadows it, apostle_io.h:33-36, and the
    `p = *p_in` copy at apostle_io.cpp:491 slices it off), so ConstrainToSingleHost strips every
    satellite outside FOF group 0 each snapshot. Kept only so old outputs remain describable.

--migrate-to-swift converts snapshots ALREADY written in the apostle layout to the swiftsim layout
in place, without re-reading the Abacus particles: datasets are renamed (Velocity -> Velocities,
GroupNumber -> FOFGroupIDs with -1 rewritten to SWIFT_NULL_GROUP in place), Masses and the metadata
are added, and the stored velocity convention (v_peculiar / sqrt(a)) is DECLARED via
`a-scale exponent` = 0.5 rather than rewritten. Each step is idempotent, so a killed migration is
simply rerun. The sim is read only for each epoch's header (H(z), softening).

  OUT/snapshots/snapshot_NNN/snap_NNN.<i>.hdf5     SnapshotPath = OUT/snapshots
  OUT/subcat_<format>/                             SubhaloPath (HBT's catalogues, written by HBT)
  OUT/subcat_<format>/snapshotlist.txt             snapshot names for the swiftsim reader, whose
                                                   default naming is 4-digit (snap_0099); this list
                                                   points it at our 3-digit snapshot_NNN/snap_NNN
  OUT/hbt.conf, OUT/snapshots.txt                  config and id -> epoch table

The sim directory is only ever READ. Everything is written under OUT (the script refuses an OUT
that is inside, or contains, the sim, and any OUT under /flare/Abacus/AbacusAurora).

Abacus timeslice files (`subsamples/z*/col*/particles_all_*.asdf`, layout output_particle_24b)
hold the dark matter AND the MAPs (`is_map`); only the dark matter (is_map == False) is written.
They carry no FOF groups. FOF labels come from --labels-dir: per epoch an int64 .npy file
`labels_<epoch>.npy` aligned to this script's read order (DM rows only, input files in sorted
order, rows in file order), -1 = in no group. They can be given at conversion time, or added
afterwards in place with --add-labels (appends the GroupNumber column to the snapshots already
written; nothing is reordered or rewritten). HBT needs the GroupNumber column to run.

Units: comoving Mpc/h, km/s, 1e10 Msun/h. Abacus stores physical peculiar velocities. swiftsim
writes them unchanged with `a-scale exponent` 0 (HBT computes v * a^exp); apostle writes them
divided by sqrt(a), because the apostle reader multiplies by sqrt(a). Snapshot id = index of the
epoch in decreasing-z order (id 0 = earliest).

Parallelism (one node): epochs are independent, so a pool of --workers processes each converts
one whole epoch (read its files, write). Inside an epoch the output files are written by
--threads threads (HDF5/numpy release the GIL). Peak memory per epoch is estimated at NP * 64 bytes
(NP * 56 without labels, ~33 GB for 512M particles): the default --workers divides the available
RAM (physical or cgroup limit) by that, capped at the core count and at 16. If a worker is killed
(usually out of memory) the pool is rebuilt with half the workers and only the unfinished epochs
are retried. Workers start with `spawn` (clean interpreters; --mp-context to change). Output is written to *.tmp directories and renamed on completion, so a killed job
leaves no half-written snapshot and `--skip-existing` makes resubmission cheap. Across nodes,
shard with --rank/--nranks (epochs[rank::nranks]).

    python abacus_to_hbt.py SIM OUT --epochs all [--labels-dir DIR] [--workers 16] [--threads 4]
    python abacus_to_hbt.py SIM OUT --epochs all --add-labels --labels-dir DIR   # labels afterwards
    python abacus_to_hbt.py SIM OUT --epochs all --migrate-to-swift              # apostle -> swiftsim
"""
import argparse
import faulthandler
import multiprocessing as mp
import os
import re
import resource
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from glob import glob
from pathlib import Path

import numpy as np

MASS_UNIT_HMSUN = 1e10        # internal mass unit (HBT default MassInMsunh)
NTYPES = 6
DM = 1                        # PartType1
NULL_GROUP = -1               # apostle GroupNumber of a particle in no group (HBT: any negative)
MAX_GROUP_NUMBER = 1 << 30    # HBT asserts HostId <= 1<<30 (its NullGroupId)
SWIFT_NULL_GROUP = 2**31 - 1  # swiftsim FOFGroupIDs of a particle in no group: SWIFT's default
                              #   FOF:group_id_default. Must exceed every real id (the reader sorts
                              #   by id and asserts the null id comes last), so not -1.
FORMATS = ("swiftsim", "apostle")
# CGS constants declared in PhysicalConstants/CGS. HBT derives its units from them and from the Units
# group, so they only need to be self-consistent with the Units we declare (SWIFT's own values).
PARSEC_CGS = 3.08567758149e18
SOLAR_MASS_CGS = 1.98841e33
KM_CGS = 1.0e5
# Nothing is ever written under these, whatever OUT is (the parent dir is group-writable)
PROTECTED_ROOTS = ("/flare/Abacus/AbacusAurora",)
# Peak bytes per particle in one epoch's worker: pos+vel+id (32) + the concatenation copy and one
# decoded file while reading (~24); labels add ~8. A conservative estimate, not a measurement.
BYTES_PER_PARTICLE_LABELED = 64
BYTES_PER_PARTICLE_PLAIN = 56
DEFAULT_MAX_WORKERS = 16      # raise with --workers once you have seen the real memory use
SUBCHUNK = 4_000_000          # particles converted/written at a time inside one output file


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------
# reading Abacus
# ----------------------------------------------------------------------------------------
def list_epochs(sim):
    """Epoch directory names (z0.000, ...) in DECREASING z, i.e. increasing time."""
    eps = [p.name for p in (Path(sim) / "subsamples").iterdir() if re.fullmatch(r"z\d+\.\d+", p.name)]
    return sorted(eps, key=lambda e: -float(e[1:]))


def epoch_files(sim, epoch):
    files = sorted(glob(str(Path(sim) / "subsamples" / epoch / "col*" / "particles_all_*.asdf")))
    if not files:
        raise FileNotFoundError(f"no particles_all_* files for {epoch} under {sim}")
    return files


def read_header(f):
    """The ASDF header of one file without decoding any particles (cheap)."""
    import asdf
    asdf.get_config().validate_on_read = False
    with asdf.open(f, lazy_load=True) as af:
        return dict(af["header"])


def _read_dm_one_file(f):
    """DM rows of one file: (pos float32 (n,3) [-L/2, L/2), vel float32 (n,3), id int64 (n,), header)."""
    import asdf
    from abacusnbody.data.read_abacus import read_asdf
    asdf.get_config().validate_on_read = False
    t = read_asdf(f, load=["pos", "vel", "pid", "is_map"])
    dm = ~np.asarray(t["is_map"])
    pid = np.asarray(t["pid"])[dm].astype(np.int64)
    # pid is the lattice triple (i, j, k) of the particle's initial position: unique and constant
    ids = pid[:, 0] + (pid[:, 1] << 16) + (pid[:, 2] << 32)
    return (np.asarray(t["pos"])[dm].astype(np.float32), np.asarray(t["vel"])[dm].astype(np.float32),
            ids, dict(t.meta))


def read_epoch(sim, epoch):
    """All DM particles of an epoch in sorted-file/row order, plus the header. Files are decoded
    one at a time and each array is concatenated and its parts freed before the next, to keep the
    peak near one extra array's worth."""
    P, V, I, hdr = [], [], [], None
    for f in epoch_files(sim, epoch):
        p, v, i, h = _read_dm_one_file(f)
        P.append(p); V.append(v); I.append(i)
        hdr = hdr or h
    out = []
    for parts in (P, V, I):
        out.append(np.concatenate(parts))
        parts.clear()
    return out[0], out[1], out[2], hdr


# ----------------------------------------------------------------------------------------
# writing Apostle-style HDF5
# ----------------------------------------------------------------------------------------
def _split(n, nfiles):
    """Contiguous [start, stop) chunks of n items over nfiles files."""
    edges = (np.arange(nfiles + 1) * n) // nfiles
    return list(zip(edges[:-1], edges[1:]))


def _fresh(path):
    """An empty directory at `path`, removing any stale one."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


def group_numbers(labels, null=NULL_GROUP):
    """FOF labels -> int32 group ids: negative labels become `null` (NULL_GROUP for apostle,
    SWIFT_NULL_GROUP for swiftsim); labels HBT cannot hold (>= 2^30) are renumbered densely
    (0..G-1, order of first sorted label)."""
    labels = np.asarray(labels)
    if len(labels) and int(labels.max()) >= MAX_GROUP_NUMBER:
        out = np.full(len(labels), null, np.int32)
        g = labels >= 0
        out[g] = np.unique(labels[g], return_inverse=True)[1].astype(np.int32)
        return out
    return np.where(labels >= 0, labels, null).astype(np.int32)


def softenings(hdr):
    """(comoving, max physical) softening in Mpc/h, as HBT wants them. Abacus softening is proper
    (`ProperSoftening`) up to a comoving cap (`SofteningMax`); -1 = no physical cap."""
    soft = float(hdr.get("SofteningLength", 0.0))
    if int(hdr.get("ProperSoftening", 0)) and "SofteningMax" in hdr:
        return float(hdr["SofteningMax"]), soft
    return soft, -1.0


def _fixed_str(x):
    """A FIXED-length HDF5 string. HBT reads string attributes into a fixed char buffer
    (hdf_wrapper.h:136-150), and HDF5 cannot convert a variable-length string (h5py's default for
    str) to fixed, so every string attribute must be written this way."""
    return np.bytes_(str(x))


def write_swift_metadata(f, nfiles, n_this, n_total, epoch_hdr):
    """Write (or overwrite) every Header / Cosmology / Units / PhysicalConstants / Parameters entry
    the swiftsim reader reads (swiftsim_io.cpp:125-205). `epoch_hdr` is the Abacus header of THIS
    epoch. Idempotent."""
    h0 = float(epoch_hdr["H0"]) / 100.0
    a_scale = float(epoch_hdr["ScaleFactor"])
    omega_m = float(epoch_hdr["Omega_M"])
    omega_l = float(epoch_hdr["Omega_DE"]) if "Omega_DE" in epoch_hdr else 1.0 - omega_m
    box = float(epoch_hdr["BoxSize"])
    if n_total >= 2**32:
        raise ValueError("more than 2^32 particles: NumPart_Total_HighWord not implemented")
    hd = f.require_group("Header")
    hd.attrs["NumPartTypes"] = np.int32(NTYPES)
    hd.attrs["NumFilesPerSnapshot"] = np.int32(nfiles)
    hd.attrs["BoxSize"] = np.full(3, box)                      # SWIFT: a 3-vector, must be cubic
    nt = np.zeros(NTYPES, np.int64); nt[DM] = n_this
    hd.attrs["NumPart_ThisFile"] = nt
    tot = np.zeros(NTYPES, np.uint32); tot[DM] = n_total
    hd.attrs["NumPart_Total"] = tot
    hd.attrs["NumPart_Total_HighWord"] = np.zeros(NTYPES, np.uint32)
    hd.attrs["Scale-factor"] = a_scale
    hd.attrs["Redshift"] = float(epoch_hdr["Redshift"])
    co = f.require_group("Cosmology")
    co.attrs["Scale-factor"] = a_scale
    co.attrs["Omega_m"] = omega_m
    co.attrs["Omega_lambda"] = omega_l
    co.attrs["h"] = h0
    # H(z) in internal units (1/U_t, U_t = (Mpc/h)/(km/s)) is 100 E(z). Abacus's HubbleNow is
    # H(z)/H0 for its own cosmology (incl. the neutrino/smooth component), so use it rather than
    # recomputing E(z) from Omega_m/Omega_lambda.
    co.attrs["H [internal units]"] = 100.0 * float(epoch_hdr["HubbleNow"])
    # internal units: length Mpc/h, mass 1e10 Msun/h, velocity km/s. HBT derives
    # LengthInMpch = U_L/Mpc*h = 1, MassInMsunh = U_M/Msun*h = 1e10, VelInKmS = U_L/U_t/km = 1.
    u_l = 1.0e6 * PARSEC_CGS / h0
    u = f.require_group("Units")
    u.attrs["Unit length in cgs (U_L)"] = u_l
    u.attrs["Unit mass in cgs (U_M)"] = MASS_UNIT_HMSUN * SOLAR_MASS_CGS / h0
    u.attrs["Unit time in cgs (U_t)"] = u_l / KM_CGS
    c = f.require_group("PhysicalConstants").require_group("CGS")
    c.attrs["parsec"] = PARSEC_CGS
    c.attrs["solar_mass"] = SOLAR_MASS_CGS
    soft_c, soft_p = softenings(epoch_hdr)
    pa = f.require_group("Parameters")
    pa.attrs["FOF:group_id_default"] = _fixed_str(SWIFT_NULL_GROUP)
    pa.attrs["Gravity:comoving_DM_softening"] = _fixed_str(repr(soft_c))
    # SWIFT has no "uncapped" value; a cap far above the comoving softening is equivalent.
    pa.attrs["Gravity:max_physical_DM_softening"] = _fixed_str(repr(soft_p if soft_p > 0 else 1e3 * soft_c))


def _swift_aexp(ds, aexp):
    ds.attrs["a-scale exponent"] = np.float64(aexp)


def create_swift_masses(g, m, mass):
    """Constant per-particle mass as a fill-value dataset: chunked, no chunk ever written, so it
    occupies no disk and every read returns `mass`."""
    if "Masses" in g:
        del g["Masses"]
    kw = dict(chunks=(min(m, 1 << 20),)) if m > 0 else {}
    d = g.create_dataset("Masses", shape=(m,), dtype="f4", fillvalue=np.float32(mass), **kw)
    _swift_aexp(d, 0.0)


def snapshot_file_name(snapid, i):
    return f"snap_{snapid:03d}.{i}.hdf5"


def snapshot_dir(out, snapid):
    return Path(out) / "snapshots" / f"snapshot_{snapid:03d}"


def write_snapshot(out, snapid, pos, vel, ids, hdr, nfiles, labels=None, threads=4, fmt="swiftsim"):
    """Write PartType1 contiguously over `nfiles` files, by `threads` threads, in layout `fmt`
    (see module doc). Positions go to [0, L) (input is Abacus's [-L/2, L/2)). `labels`: raw FOF
    labels aligned to the particles (-1 = none); without them the FOF column is omitted."""
    import h5py
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt}")
    swift = fmt == "swiftsim"
    box = float(hdr["BoxSize"])
    a_scale = float(hdr["ScaleFactor"])
    n = len(ids)
    omega_m = float(hdr["Omega_M"])
    omega_l = float(hdr["Omega_DE"]) if "Omega_DE" in hdr else 1.0 - omega_m
    mass = float(hdr["ParticleMassHMsun"]) / MASS_UNIT_HMSUN
    gn = group_numbers(labels, SWIFT_NULL_GROUP if swift else NULL_GROUP) if labels is not None else None
    if gn is not None and len(gn) != n:
        raise ValueError(f"{len(gn)} labels for {n} particles")
    final = snapshot_dir(out, snapid)
    tmp = _fresh(final.with_name(final.name + ".tmp"))
    if n >= 2**32:
        raise ValueError("more than 2^32 particles: NumPart_Total_HighWord not implemented")
    total = np.zeros(NTYPES, np.uint32)
    total[DM] = n

    def one(i, a, b):
        with h5py.File(tmp / snapshot_file_name(snapid, i), "w") as f:
            if swift:
                return _one_swift(f, i, a, b)
            h = f.create_group("Header")
            h.attrs["NumFilesPerSnapshot"] = np.int32(nfiles)
            h.attrs["BoxSize"] = box
            h.attrs["Time"] = a_scale
            h.attrs["Redshift"] = float(hdr["Redshift"])
            h.attrs["Omega0"] = omega_m
            h.attrs["OmegaLambda"] = omega_l
            h.attrs["HubbleParam"] = float(hdr["H0"]) / 100.0
            mt = np.zeros(NTYPES); mt[DM] = mass
            h.attrs["MassTable"] = mt
            nt = np.zeros(NTYPES, np.int32); nt[DM] = b - a
            h.attrs["NumPart_ThisFile"] = nt
            h.attrs["NumPart_Total"] = total
            h.attrs["NumPart_Total_HighWord"] = np.zeros(NTYPES, np.uint32)
            g = f.create_group("PartType1")
            m = int(b - a)
            d_x = g.create_dataset("Coordinates", shape=(m, 3), dtype="f4")
            d_v = g.create_dataset("Velocity", shape=(m, 3), dtype="f4")
            d_i = g.create_dataset("ParticleIDs", shape=(m,), dtype="i8")
            d_g = g.create_dataset("GroupNumber", shape=(m,), dtype="i4") if gn is not None else None
            sqrt_a = np.float32(np.sqrt(a_scale))
            for s0 in range(0, m, SUBCHUNK):       # bounded temporaries, whatever the file size
                s1, lo, hi = min(s0 + SUBCHUNK, m), a + s0, a + min(s0 + SUBCHUNK, m)
                x = np.mod(pos[lo:hi].astype(np.float64) + box / 2, box).astype(np.float32)
                x[x >= box] = 0.0                   # float32 rounding can land exactly on box
                d_x[s0:s1] = x
                d_v[s0:s1] = (vel[lo:hi] / sqrt_a).astype(np.float32)
                d_i[s0:s1] = ids[lo:hi]
                if d_g is not None:
                    d_g[s0:s1] = gn[lo:hi]

    def _one_swift(f, i, a, b):
        m = int(b - a)
        write_swift_metadata(f, nfiles, m, n, hdr)
        g = f.create_group("PartType1")
        d_x = g.create_dataset("Coordinates", shape=(m, 3), dtype="f4"); _swift_aexp(d_x, 1.0)
        d_v = g.create_dataset("Velocities", shape=(m, 3), dtype="f4"); _swift_aexp(d_v, 0.0)
        d_i = g.create_dataset("ParticleIDs", shape=(m,), dtype="i8"); _swift_aexp(d_i, 0.0)
        create_swift_masses(g, m, mass)
        d_g = None
        if gn is not None:
            d_g = g.create_dataset("FOFGroupIDs", shape=(m,), dtype="i4"); _swift_aexp(d_g, 0.0)
        for s0 in range(0, m, SUBCHUNK):
            s1, lo, hi = min(s0 + SUBCHUNK, m), a + s0, a + min(s0 + SUBCHUNK, m)
            x = np.mod(pos[lo:hi].astype(np.float64) + box / 2, box).astype(np.float32)
            x[x >= box] = 0.0
            d_x[s0:s1] = x
            d_v[s0:s1] = vel[lo:hi].astype(np.float32)        # physical peculiar, a-scale exponent 0
            d_i[s0:s1] = ids[lo:hi]
            if d_g is not None:
                d_g[s0:s1] = gn[lo:hi]

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for fut in [ex.submit(one, i, a, b) for i, (a, b) in enumerate(_split(n, nfiles))]:
            fut.result()
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)


def _snapshot_files(out, snapid):
    d = snapshot_dir(out, snapid)
    files = sorted(d.glob(f"snap_{snapid:03d}.*.hdf5"), key=lambda p: int(p.name.split(".")[-2]))
    if not files:
        raise FileNotFoundError(f"no snapshot files in {d}")
    return files


def add_labels(out, snapid, labels, threads=4):
    """Append (or replace) the GroupNumber column in a snapshot already written by this script.
    `labels` must be aligned to the snapshot's particle order (= this script's read order).
    Only touches our own output, in place; nothing is reordered. Returns #particles labelled."""
    import h5py
    files = _snapshot_files(out, snapid)
    counts = []
    for f in files:
        with h5py.File(f, "r") as h:
            counts.append(int(h["Header"].attrs["NumPart_ThisFile"][DM]))
    swift = is_swift(out, snapid)
    gn = group_numbers(labels, SWIFT_NULL_GROUP if swift else NULL_GROUP)
    if len(gn) != sum(counts):
        raise ValueError(f"{len(gn)} labels for {sum(counts)} particles in snapshot {snapid}")
    edges = np.concatenate([[0], np.cumsum(counts)])
    name = "FOFGroupIDs" if swift else "GroupNumber"

    def one(i):
        with h5py.File(files[i], "r+") as h:
            g = h["PartType1"]
            if name in g:
                del g[name]
            d = g.create_dataset(name, data=gn[edges[i]:edges[i + 1]])
            if swift:
                _swift_aexp(d, 0.0)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for fut in [ex.submit(one, i) for i in range(len(files))]:
            fut.result()
    return len(gn)


def has_labels(out, snapid):
    """True if every file of the snapshot already has a FOF column (either layout)."""
    import h5py
    try:
        for f in _snapshot_files(out, snapid):
            with h5py.File(f, "r") as h:
                g = h["PartType1"]
                if "GroupNumber" not in g and "FOFGroupIDs" not in g:
                    return False
        return True
    except (FileNotFoundError, OSError, KeyError):
        return False


def is_swift(out, snapid):
    """True if the snapshot is (already) in the swiftsim layout: complete, i.e. migrated or written
    as swiftsim, every file carrying Velocities, Masses and the FOF null-id parameter."""
    import h5py
    try:
        for f in _snapshot_files(out, snapid):
            with h5py.File(f, "r") as h:
                g = h["PartType1"]
                if ("Velocities" not in g or "Masses" not in g or "GroupNumber" in g
                        or "FOF:group_id_default" not in h.get("Parameters", {}).attrs):
                    return False
        return True
    except (FileNotFoundError, OSError, KeyError):
        return False


def migrate_to_swift(out, snapid, epoch_hdr, threads=4):
    """Convert one apostle-layout snapshot written by this script to the swiftsim layout IN PLACE
    (see module doc). Every step is idempotent: a killed migration is rerun from the start. The
    -1 -> SWIFT_NULL_GROUP rewrite is done on the existing int32 dataset (same size, no dead space)
    BEFORE the rename, and the mapping is idempotent, so a kill between the two is harmless.
    Returns the number of particles."""
    import h5py
    files = _snapshot_files(out, snapid)
    counts = []
    for f in files:
        with h5py.File(f, "r") as h:
            counts.append(int(h["PartType1/ParticleIDs"].shape[0]))
    n_total = sum(counts)
    mass = float(epoch_hdr["ParticleMassHMsun"]) / MASS_UNIT_HMSUN

    def one(i):
        with h5py.File(files[i], "r+") as h:
            g = h["PartType1"]
            if "Velocity" in g:
                g.move("Velocity", "Velocities")
            # stored values are v_peculiar / sqrt(a) (apostle convention): declare, don't rewrite
            if "a-scale exponent" not in g["Velocities"].attrs:
                _swift_aexp(g["Velocities"], 0.5)
            if "GroupNumber" in g:
                d = g["GroupNumber"]
                for s0 in range(0, d.shape[0], SUBCHUNK):
                    s1 = min(s0 + SUBCHUNK, d.shape[0])
                    v = d[s0:s1]
                    neg = v < 0
                    if neg.any():
                        v[neg] = SWIFT_NULL_GROUP
                        d[s0:s1] = v
                g.move("GroupNumber", "FOFGroupIDs")
            if "FOFGroupIDs" in g:
                _swift_aexp(g["FOFGroupIDs"], 0.0)
            _swift_aexp(g["Coordinates"], 1.0)
            _swift_aexp(g["ParticleIDs"], 0.0)
            if "Masses" not in g:
                create_swift_masses(g, counts[i], mass)
            write_swift_metadata(h, len(files), counts[i], n_total, epoch_hdr)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for fut in [ex.submit(one, i) for i in range(len(files))]:
            fut.result()
    return n_total


# ----------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------
def subcat_dir(out, fmt):
    """HBT's output directory for a format. Separate per format so a new run never mixes its
    snapshot directories with an older catalogue (e.g. the broken apostle one in OUT/subcat)."""
    return Path(out) / f"subcat_{fmt}"


def write_config(out, hdr, epochs, fmt="swiftsim", min_part=20):
    """hbt.conf (+ snapshotlist.txt for swiftsim). `epochs`: every epoch name, in snapshot-id order.

    apostle: units and softening come from here, not from the files.
    swiftsim: units, box and softening are read from each snapshot and OVERRIDE anything here
    (swiftsim_io.cpp:665-688); the compulsory BoxSize/Softening* lines are still required by the
    parser and are written consistently. ParticlesSplit 0: the swiftsim default (1) expects
    hydro particle-split tables. The snapshot names come from SubhaloPath/snapshotlist.txt
    (config_parser.cpp:219-243) because the reader's default naming is 4-digit (snap_0099).
    Abacus softening is proper (`ProperSoftening`) up to a comoving cap (`SofteningMax`), which is
    HBT's SofteningHalo (comoving) with MaxPhysicalSofteningHalo (physical)."""
    out = Path(out)
    soft_comoving, soft_physical = softenings(hdr)
    sub = subcat_dir(out, fmt)
    sub.mkdir(parents=True, exist_ok=True)
    common = f"""# HBT-HERONS configuration for {out.name} (written by abacus_to_hbt.py, --format {fmt})
[Compulsary Params]
SnapshotPath {out}/snapshots
HaloPath {out}/snapshots
SubhaloPath {sub}
SnapshotFileBase snap
MaxSnapshotIndex {len(epochs) - 1}
BoxSize {float(hdr['BoxSize'])}
SofteningHalo {soft_comoving}
MaxPhysicalSofteningHalo {soft_physical}
"""
    if fmt == "swiftsim":
        body = """
[Reader]
SnapshotFormat swiftsim
GroupFileFormat swiftsim_particle_index
ParticlesSplit 0
"""
        (sub / "snapshotlist.txt").write_text(
            "".join(f"snapshot_{i:03d}/{snapshot_file_name(i, 0).rsplit('.', 2)[0]}\n"
                    for i in range(len(epochs))))
    else:
        body = f"""
[Reader]
SnapshotFormat apostle
GroupFileFormat apostle_particle_index

[Units]
MassInMsunh {MASS_UNIT_HMSUN:g}
LengthInMpch 1
VelInKmS 1
"""
    (out / "hbt.conf").write_text(common + body + f"""
MinNumPartOfSub {min_part}
""")


def _epoch_done(out, snapid, nfiles, with_labels, fmt):
    last = snapshot_dir(out, snapid) / snapshot_file_name(snapid, nfiles - 1)
    return (last.exists() and (has_labels(out, snapid) or not with_labels)
            and (is_swift(out, snapid) or fmt != "swiftsim"))


def process_epoch(job):
    """One epoch end to end (runs in a worker process). Returns a summary dict."""
    t0 = time.time()
    sim, out, epoch, snapid, labels_dir, nfiles, threads, check, blosc_threads, mode, fmt = job
    faulthandler.enable()          # a hard crash (segfault) prints the Python stack to stderr
    try:
        if mode == "migrate":
            n = migrate_to_swift(out, snapid, read_header(epoch_files(sim, epoch)[0]), threads)
            return dict(epoch=epoch, id=snapid, ok=True, n=n, t_read=0.0, t_total=time.time() - t0)
        if mode == "add_labels":
            labels = np.asarray(np.load(Path(labels_dir) / f"labels_{epoch}.npy", mmap_mode="r"))
            n = add_labels(out, snapid, labels, threads)
            return dict(epoch=epoch, id=snapid, ok=True, n=n, t_read=0.0, t_total=time.time() - t0)
        try:
            import blosc2
            blosc2.set_nthreads(blosc_threads)
        except ImportError:
            pass
        pos, vel, ids, hdr = read_epoch(sim, epoch)
        t1 = time.time()
        if check:
            assert len(ids) == int(hdr["NP"]), f"{epoch}: {len(ids)} DM rows but NP={hdr['NP']}"
            assert np.unique(ids).size == len(ids), f"{epoch}: duplicate particle ids"
        labels = None
        if labels_dir:
            labels = np.asarray(np.load(Path(labels_dir) / f"labels_{epoch}.npy", mmap_mode="r"))
        write_snapshot(out, snapid, pos, vel, ids, hdr, nfiles, labels, threads, fmt)
        return dict(epoch=epoch, id=snapid, ok=True, n=len(ids), t_read=t1 - t0, t_total=time.time() - t0,
                    peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    except Exception:
        return dict(epoch=epoch, id=snapid, ok=False, err=traceback.format_exc(), t_total=time.time() - t0)


def available_ram():
    """Bytes of RAM this process may use: the smaller of physical RAM and any cgroup limit."""
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        ram = 256 * 2**30
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(p).read_text().strip()
            if v.isdigit():
                ram = min(ram, int(v))
        except OSError:
            pass
    return ram


def default_workers(n_todo, np_particles, labeled):
    cores = os.cpu_count() or 1
    per = np_particles * (BYTES_PER_PARTICLE_LABELED if labeled else BYTES_PER_PARTICLE_PLAIN)
    return int(max(1, min(n_todo, cores, DEFAULT_MAX_WORKERS, 0.8 * available_ram() // max(per, 1))))


def run_pool(jobs, nworkers, mp_context):
    """Run process_epoch over jobs; if a worker dies abruptly (usually the OOM killer) the pool is
    rebuilt with half the workers and only the unfinished epochs are retried. Returns the list of
    failed-epoch result dicts."""
    failures, pending = [], list(jobs)
    total, done_n = len(jobs), 0
    while pending:
        ex = ProcessPoolExecutor(max_workers=min(nworkers, len(pending)), mp_context=mp.get_context(mp_context))
        futs = {ex.submit(process_epoch, j): j for j in pending}
        broken = False
        try:
            for fut in as_completed(futs):
                try:
                    r = fut.result()
                except BrokenProcessPool:
                    broken = True
                    break
                pending.remove(futs[fut])
                done_n += 1
                if r["ok"]:
                    pk = f", peak {r['peak_gb']:.1f} GB" if "peak_gb" in r else ""
                    log(f"[{done_n}/{total}] {r['epoch']} id {r['id']}: {r['n']} DM particles "
                        f"(read {r['t_read']:.0f}s, total {r['t_total']:.0f}s{pk})")
                else:
                    failures.append(r)
                    log(f"[{done_n}/{total}] FAILED {r['epoch']} id {r['id']}:\n{r['err']}")
        finally:
            if broken:   # keep whatever finished before the pool broke
                for fut, j in futs.items():
                    if j in pending and fut.done() and not fut.cancelled() and fut.exception() is None:
                        r = fut.result()
                        pending.remove(j)
                        done_n += 1
                        (log(f"[{done_n}/{total}] {r['epoch']} id {r['id']}: done") if r["ok"]
                         else failures.append(r))
            ex.shutdown(wait=False, cancel_futures=True)
        if broken:
            for j in pending:   # a killed worker can leave a half-written *.tmp directory; ours only
                shutil.rmtree(snapshot_dir(j[1], j[3]).with_name(snapshot_dir(j[1], j[3]).name + ".tmp"),
                              ignore_errors=True)
            if nworkers <= 1:
                # one worker runs the queue in order, so the first pending epoch is the one that died
                bad = pending.pop(0)
                log(f"a single worker was killed converting {bad[2]}; skipping it (out of memory? check "
                    f"`free -g` / the job's memory limit) and continuing with {len(pending)} more")
                failures.append(dict(epoch=bad[2], id=bad[3], ok=False, err="worker killed even when running alone"))
            else:
                nworkers = max(1, nworkers // 2)
                log(f"a worker process was killed (most likely out of memory); retrying "
                    f"{len(pending)} epoch(s) with {nworkers} worker(s)")
    return failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim", help="Abacus sim directory (has subsamples/z*/); only ever read")
    ap.add_argument("out", help="output root for HBT (use /flare/Abacus/ajohnson/..., not $HOME)")
    ap.add_argument("--epochs", nargs="+", default=["all"], help="epoch dir names (z0.000 ...) or 'all'")
    ap.add_argument("--labels-dir", help="directory of labels_<epoch>.npy FOF labels (see module doc)")
    ap.add_argument("--add-labels", action="store_true",
                    help="only append the GroupNumber column (from --labels-dir) to snapshots already "
                         "written by this script; does not read the Abacus particle files")
    ap.add_argument("--format", default="swiftsim", choices=FORMATS,
                    help="snapshot layout / HBT reader (default swiftsim; apostle is broken in HBT, "
                         "see module doc)")
    ap.add_argument("--migrate-to-swift", action="store_true",
                    help="convert snapshots already written in the apostle layout to swiftsim IN PLACE "
                         "(no Abacus particle read; idempotent)")
    ap.add_argument("--nfiles-out", type=int, default=8, help="output files per snapshot")
    ap.add_argument("--workers", type=int, default=0,
                    help="epochs converted concurrently (processes); 0 = from cores and RAM")
    ap.add_argument("--threads", type=int, default=4, help="writer threads per epoch")
    ap.add_argument("--mp-context", default="spawn", choices=["spawn", "forkserver", "fork"],
                    help="how worker processes start; spawn gives each a clean interpreter (default)")
    ap.add_argument("--blosc-threads", type=int, default=1, help="blosc2 decompression threads per worker")
    ap.add_argument("--rank", type=int, default=0, help="shard epochs over nodes: epochs[rank::nranks]")
    ap.add_argument("--nranks", type=int, default=1)
    ap.add_argument("--check", action="store_true", help="assert DM count == NP and ids unique (slow)")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args(argv)

    all_eps = list_epochs(a.sim)
    wanted = all_eps if a.epochs == ["all"] else a.epochs
    for e in wanted:
        if e not in all_eps:
            sys.exit(f"unknown epoch {e}; have {all_eps[0]} ... {all_eps[-1]}")
    if a.add_labels and not a.labels_dir:
        sys.exit("--add-labels needs --labels-dir")
    if a.migrate_to_swift and (a.add_labels or a.format != "swiftsim"):
        sys.exit("--migrate-to-swift is its own action (format swiftsim); not with --add-labels")
    mode = "migrate" if a.migrate_to_swift else "add_labels" if a.add_labels else "convert"
    out = Path(a.out)
    sim_r, out_r = Path(a.sim).resolve(), out.resolve()
    for root in PROTECTED_ROOTS:
        root_r = Path(root).resolve()
        if out_r == root_r or root_r in out_r.parents:
            sys.exit(f"refusing: output {out_r} is under the protected tree {root_r}; "
                     f"write somewhere else (e.g. /flare/Abacus/ajohnson/...)")
    if out_r == sim_r or sim_r in out_r.parents or out_r in sim_r.parents:
        sys.exit(f"refusing: output {out_r} and sim {sim_r} must be separate directories "
                 f"(the sim is only ever read)")
    out.mkdir(parents=True, exist_ok=True)
    with_labels = bool(a.labels_dir)
    todo = []
    for e in wanted[a.rank::a.nranks]:
        snapid = all_eps.index(e)
        if mode == "migrate":
            done = is_swift(out, snapid)
        elif mode == "add_labels":
            done = has_labels(out, snapid)
        else:
            done = _epoch_done(out, snapid, a.nfiles_out, with_labels, a.format)
        if a.skip_existing and done:
            log(f"skip {e} (id {snapid})")
        else:
            todo.append((e, snapid))

    hdr = read_header(epoch_files(a.sim, all_eps[0])[0])
    nworkers = a.workers or default_workers(len(todo), int(hdr["NP"]), with_labels)
    log(f"{len(todo)} epochs to {mode} ({a.format}) on {os.cpu_count()} cores with "
        f"{nworkers} worker processes x {a.threads} writer threads (NP={hdr['NP']})")

    failures = []
    if todo:
        jobs = [(a.sim, str(out), e, sid, a.labels_dir, a.nfiles_out, a.threads, a.check, a.blosc_threads,
                 mode, a.format) for e, sid in todo]
        failures = run_pool(jobs, nworkers, a.mp_context)

    if a.rank == 0:
        write_config(out, hdr, all_eps, a.format)
        with open(out / "snapshots.txt", "w") as f:
            for i, e in enumerate(all_eps):
                f.write(f"{i} {e}\n")
    if failures:
        log(f"{len(failures)} epoch(s) failed: {[f['epoch'] for f in failures]}; rerun with --skip-existing")
        sys.exit(1)
    log("done")


if __name__ == "__main__":
    main()
