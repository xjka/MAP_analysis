#!/usr/bin/env python
"""Optimize MAP parameters to match a reference correlation function or HOD.

Usage
-----
    python optimize_maps.py --config tuning.toml [--max-evals N] [--dry-run]
                            [--prime-file F] [--prime-only]
                            [--import-history OLD.json ...]
                            [--hostfiles F1 F2 ... [--run-minutes M]]

With ``--hostfiles`` the runs go in parallel, one per node slice, each
through AbacusAurora's job/onesim.sh (see ``optimize_parallel``); points left
unfinished at the end of a job are resumed by the next. Without it, one run
at a time in this process, as before.

Everything that defines a tuning campaign -- the par2 to run, where outputs go,
the parameters being tuned (``[[params]]``), the loss definition, the
reference dataset -- comes from the TOML config passed with ``--config``
(see ``load_config`` and the example ``tuning.toml`` files next to the PBS
scripts). Nothing is hard-coded per campaign.

Goal
----
Tune MAP parameters so the Abacus MAP two-point correlation function matches
a reference dataset's (TNG, FLAMINGO, or an Abacus fiducial MAP catalog; see
``target_dataset``) -- ``[loss] kind = "xi"``, the default -- or so the MAP
halo occupation distribution matches TNG's (``kind = "hod"``: MAPs are
assigned to the TNG halos of ``[target] tng_basepath`` and their HOD is
compared with TNG's galaxy HOD on the same halos; the tuning run must use the
TNG ICs/box, e.g. the TNG300-3 white-noise par2; see ``_hod_loss``). Each "function evaluation" is a *full Abacus run*, so it
is extremely expensive (hours, multiple nodes). The design is built around:

1. **Resumability / caching.** Every evaluated point and its loss are
   persisted to a JSON history on disk. The optimizer state is
   *reconstructed from that history* on every invocation (ask/tell), so the
   search survives PBS-job boundaries. No evaluation is ever repeated.

2. **One history per parameter spec.** The history lives in
   ``<output_dir>/spec_<hash>/``, where the hash is of the ``[[params]]``
   list (names, bounds, log flags). Changing the spec -- adding/dropping a
   parameter or moving a bound -- therefore starts a fresh history (and a
   fresh run-directory tree) automatically, instead of mixing points from
   different search spaces in one GP. Older points can be carried over
   deliberately with ``--import-history`` (only points whose parameter names
   match the spec exactly and that lie inside its bounds are taken).

3. **One loss definition per number.** Each history record is tagged with
   the ``loss_config()`` it was computed under (binning, redshifts,
   abundance, target dataset + source, LOSS_VERSION). Records computed under
   a different loss_config are *stale*: ignored by the optimizer and
   recomputed from their on-disk maplogs at startup (``History.refresh_stale``).

4. **Sample efficiency.** Bayesian optimization (GP surrogate, skopt) -- the
   standard tool for "few, expensive, noisy" black boxes. Merger criteria
   are thresholds, so the loss surface is locally staircase-like; a surrogate
   tolerates that where raw finite differences would not.

5. **Runs that form no MAPs** (formation criterion too strict) are recorded
   as unscored ``status: "no_maps"`` points and shown to the optimizer at the
   history's current worst real loss (``History.penalty_loss``) rather than
   being retried forever or poisoning the GP with an arbitrary huge number.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# utilities.py lives in ../utilities (MAP_analysis repo layout).
UTILITIES_DIR = Path(__file__).resolve().parents[1] / "utilities"
if str(UTILITIES_DIR) not in sys.path:
    sys.path.insert(0, str(UTILITIES_DIR))

# utilities centralizes maplog reading + correlation functions. Reuse them so
# the loss is computed exactly the way the analysis notebooks visualize these
# curves.
from utilities import (  # noqa: E402
    read_maplog_dir,
    get_map_xi,
    get_threshold,
    get_xi,
    load_tng_subhalos,
    get_available_tng_snapshots,
    map_step_for_redshift,
    load_flamingo_halos,
    _xi_result,
    _paired_jk_reals,
    FLAMINGO_CACHE_DIR,
)
import illustris_python as il  # noqa: E402
from astropy import units as u  # noqa: E402
from skopt import Optimizer  # noqa: E402
from skopt.space import Real  # noqa: E402


# Bump whenever compute_loss()'s *formula* changes (weighting, residual form,
# error model, ...) -- anything loss_config() can't see from the settings
# alone. Every history record computed under an older version is then
# recomputed.
LOSS_VERSION = 3   # 3: chi^2 with the run's own jackknife errors (2: unweighted r^2 residual; 1: Poisson-normalized)
# Version of the [loss] error = "ratio_jackknife" loss (chi^2 of xi_map/xi_ref - 1 with the paired-jackknife
# error of the ratio). Separate number so configs on the default error model keep their histories current.
RATIO_LOSS_VERSION = 4
# Same, for the HOD loss (kind = "hod"; see _hod_loss).
HOD_LOSS_VERSION = 1   # 1: sum of squared (log or linear) MAP/TNG HOD ratio residuals

HISTORY_NAME = "optimize_maps_history.json"
SPEC_NAME = "param_spec.json"


# --------------------------------------------------------------------------- #
# 1. Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ParamSpec:
    """One tunable Abacus parameter.

    ``log=True`` means the optimizer searches in log10 space, which is the
    right choice for positive scale-like quantities (so a factor-of-2 step is
    the same "distance" everywhere). ``low``/``high`` are hard bounds in
    *native* units.
    """
    name: str
    low: float
    high: float
    log: bool = True

    def __post_init__(self):
        if not self.low < self.high:
            raise ValueError(f"param {self.name}: need low < high, got {self.low}, {self.high}")
        if self.log and self.low <= 0:
            raise ValueError(f"param {self.name}: log=true needs low > 0, got {self.low}")

    def to_search(self, value: float) -> float:
        return float(np.log10(value)) if self.log else float(value)

    def from_search(self, s: float) -> float:
        return float(10.0 ** s) if self.log else float(s)

    @property
    def search_bounds(self) -> tuple[float, float]:
        return (self.to_search(self.low), self.to_search(self.high))

    def as_dict(self) -> dict:
        return {"name": self.name, "low": float(self.low),
                "high": float(self.high), "log": bool(self.log)}


def spec_id(params: list[ParamSpec]) -> str:
    """Short stable hash of a parameter spec (order-independent: records store
    params by name, so reordering [[params]] doesn't change the search space)."""
    canon = json.dumps(sorted((p.as_dict() for p in params), key=lambda d: d["name"]),
                       sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:10]


@dataclass
class TuningConfig:
    """Everything that defines one tuning campaign. Built by ``load_config``."""
    config_path: Path
    par2: Path
    output_dir: Path
    params: list[ParamSpec]
    prime_dirs: list[str] = field(default_factory=list)
    # [loss]
    kind: str = "xi"                       # "xi" (correlation function) | "hod"
    target_dataset: str = "abacus_fiducial"
    compare_redshifts: tuple[float, ...] = (4.0, 1.0, 0.2)
    abundance: float | tuple[float, ...] = 5.01e-3   # one value or a list (xi loss sums over them)
    r_spacing: str = "linear"
    r_min: float = 2e-2
    r_max: float = 20.0
    n_r_bins: int = 20
    jackknife: int = 64                    # jackknife sub-cubes for the xi loss errors (a cube: 27, 64, 125, ...)
    # xi loss error model: "map_jackknife" (LOSS_VERSION: residual / the run's jackknife error) or
    # "ratio_jackknife" (RATIO_LOSS_VERSION: (xi_map/xi_ref - 1) / its jackknife error, taken cube by cube
    # over the cubes both share -- only meaningful when run and reference share phases and box)
    error: str = "map_jackknife"
    # ratio_jackknife only: a fractional model/tolerance error added in quadrature to sigma_R in every bin,
    # sigma_eff = sqrt(sigma_R^2 + sigma_sys^2). Caps any bin's weight at 1/sigma_sys^2 (e.g. 0.02: a 2%
    # mismatch in xi counts as 1 sigma), for targets the MAP model may not match exactly (hydro galaxies).
    # 0 = the pure chi^2.
    sigma_sys: float = 0.0
    # [loss], kind = "hod" only (see _hod_loss). The TNG run is [target] tng_basepath.
    hod_abundances: tuple[float, ...] = (1e-3, 5.01e-3, 1e-2)   # [h/Mpc]^3
    hod_log_mass_min: float = 10.5         # log10 halo-mass bin edges [Msun/h]
    hod_log_mass_max: float = 15.0
    hod_dlog_mass: float = 0.25
    hod_mass: str = "m200c"                # m200c | m200m | mtophat | m500c | mfof | mdm
    halo_radius: str = "Group_R_TopHat200"
    tie_tol: float = 0.05
    hod_components: tuple[str, ...] = ("cen", "sat")
    hod_min_count: int = 10                # TNG galaxies of that component per bin
    hod_min_halos: int = 5
    hod_residual: str = "log"              # "log": ln(max(ratio, floor)); "linear": ratio - 1
    hod_ratio_floor: float = 0.1
    # [target]
    tng_basepath: str = f"/flare/Abacus/{os.environ.get('USER', '')}/TNG300/TNG300-2/output"
    flamingo_snapshots: dict[float, int] = field(
        default_factory=lambda: {5.0: 10, 2.0: 38, 1.0: 58, 0.2: 74})
    abacus_fiducial_dir: str = "/flare/Abacus/AbacusAurora/AbacusAurora_emulatormax_c000_ph310"
    # [optimizer]
    n_initial: int = 8
    seed: int = 0
    max_attempts: int = 3
    loss_hang_dump_s: float = 600.0
    # [abacus_overrides]: extra par2 overrides applied to every tuning run
    # (on top of the tuned params). LogVerbosity=4 writes per-rank STDLOG
    # output, needed to diagnose crashes. To catch a HeartbeatTimeoutError
    # hang with a live backtrace, add exec_prefix = "<path>/gdb_wrap.sh" here
    # (stalls all ranks at MPI_Init until attached -- only while watching).
    abacus_overrides: dict = field(default_factory=lambda: {"LogVerbosity": 4})

    def __post_init__(self):
        if not self.params:
            raise ValueError("config needs at least one [[params]] entry")
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate [[params]] names: {names}")
        if self.kind not in ("xi", "hod"):
            raise ValueError(f"unknown loss.kind {self.kind!r}; expected 'xi' or 'hod'")
        if self.hod_residual not in ("log", "linear"):
            raise ValueError(f"unknown loss.hod_residual {self.hod_residual!r}")
        if not set(self.hod_components) <= {"cen", "sat", "tot"}:
            raise ValueError(f"loss.hod_components must be from cen/sat/tot: {self.hod_components}")
        self.hod_edges = np.arange(self.hod_log_mass_min,
                                   self.hod_log_mass_max + 0.5 * self.hod_dlog_mass,
                                   self.hod_dlog_mass)
        if self.target_dataset not in ("flamingo", "tng", "abacus_fiducial"):
            raise ValueError(f"unknown loss.target_dataset {self.target_dataset!r}; "
                             f"expected 'flamingo', 'tng', or 'abacus_fiducial'")
        if self.r_spacing == "log":
            self.r_edges = np.logspace(np.log10(self.r_min), np.log10(self.r_max), self.n_r_bins)
        elif self.r_spacing == "linear":
            self.r_edges = np.linspace(self.r_min, self.r_max, self.n_r_bins)
        else:
            raise ValueError(f"unknown loss.r_spacing {self.r_spacing!r}; expected 'log' or 'linear'")
        if round(self.jackknife ** (1 / 3)) ** 3 != self.jackknife:
            raise ValueError(f"loss.jackknife = {self.jackknife} is not a cube (27, 64, 125, ...)")
        if self.error not in ("map_jackknife", "ratio_jackknife"):
            raise ValueError(f"unknown loss.error {self.error!r}; expected 'map_jackknife' or 'ratio_jackknife'")
        if self.error == "ratio_jackknife" and self.target_dataset == "flamingo":
            raise ValueError("loss.error = 'ratio_jackknife' needs a target on the run's phases (tng or abacus_fiducial)")
        if self.sigma_sys < 0 or (self.sigma_sys > 0 and self.error != "ratio_jackknife"):
            raise ValueError(f"loss.sigma_sys = {self.sigma_sys}: must be >= 0, and > 0 only with error = 'ratio_jackknife'")
        self.r_cent = self.r_edges[:-1] + np.diff(self.r_edges) / 2.0

    @property
    def abundances(self) -> tuple[float, ...]:
        """``abundance`` as a tuple (the xi loss sums over every entry)."""
        return tuple(float(a) for a in np.atleast_1d(self.abundance))

    @property
    def spec_id(self) -> str:
        return spec_id(self.params)

    @property
    def spec_dir(self) -> Path:
        """History + run directories for this exact parameter spec."""
        return self.output_dir / f"spec_{self.spec_id}"

    @property
    def history_path(self) -> Path:
        return self.spec_dir / HISTORY_NAME

    def target_cache_path(self) -> Path:
        # The target depends only on the loss settings, not the param spec,
        # so it's shared by every spec_* under output_dir.
        return self.output_dir / f"{self.target_dataset}_target.npz"


_SECTIONS = {
    "loss": {"kind", "target_dataset", "compare_redshifts", "abundance",
             "r_spacing", "r_min", "r_max", "n_r_bins", "jackknife", "error", "sigma_sys",
             "hod_abundances", "hod_log_mass_min", "hod_log_mass_max", "hod_dlog_mass",
             "hod_mass", "halo_radius", "tie_tol", "hod_components", "hod_min_count",
             "hod_min_halos", "hod_residual", "hod_ratio_floor"},
    "target": {"tng_basepath", "flamingo_snapshots", "abacus_fiducial_dir"},
    "optimizer": {"n_initial", "seed", "max_attempts", "loss_hang_dump_s"},
}
_TOP_LEVEL = {"par2", "output_dir", "prime_dirs", "params", "abacus_overrides", *_SECTIONS}


def load_config(path) -> TuningConfig:
    """Read a tuning TOML config. Unknown keys are an error (catches typos).

    Required: ``par2``, ``output_dir``, and at least one ``[[params]]`` table
    (name, low, high, optional log -- default true). Relative ``par2`` and
    ``prime_dirs`` paths are resolved against the config file's directory.
    ``[loss]``, ``[target]``, ``[optimizer]`` and ``[abacus_overrides]`` are
    optional; see TuningConfig for their defaults.
    """
    path = Path(path).resolve()
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - _TOP_LEVEL
    if unknown:
        raise ValueError(f"{path}: unknown top-level key(s) {sorted(unknown)}")
    for req in ("par2", "output_dir", "params"):
        if req not in raw:
            raise ValueError(f"{path}: missing required key {req!r}")

    def resolve(p: str) -> Path:
        p = Path(os.path.expandvars(os.path.expanduser(p)))
        return p if p.is_absolute() else (path.parent / p)

    kw: dict = {}
    for sec, allowed in _SECTIONS.items():
        tbl = raw.get(sec, {})
        bad = set(tbl) - allowed
        if bad:
            raise ValueError(f"{path}: unknown key(s) in [{sec}]: {sorted(bad)}")
        kw.update(tbl)
    if "compare_redshifts" in kw:
        kw["compare_redshifts"] = tuple(float(z) for z in kw["compare_redshifts"])
    if isinstance(kw.get("abundance"), list):
        kw["abundance"] = tuple(float(a) for a in kw["abundance"])
    if "hod_abundances" in kw:
        kw["hod_abundances"] = tuple(float(n) for n in kw["hod_abundances"])
    if "hod_components" in kw:
        kw["hod_components"] = tuple(kw["hod_components"])
    if "flamingo_snapshots" in kw:      # TOML keys are strings
        kw["flamingo_snapshots"] = {float(z): int(s) for z, s in kw["flamingo_snapshots"].items()}

    params = []
    for p in raw["params"]:
        bad = set(p) - {"name", "low", "high", "log"}
        if bad:
            raise ValueError(f"{path}: unknown key(s) in [[params]]: {sorted(bad)}")
        params.append(ParamSpec(p["name"], float(p["low"]), float(p["high"]),
                                bool(p.get("log", True))))

    cfg = TuningConfig(
        config_path=path,
        par2=resolve(raw["par2"]),
        output_dir=resolve(raw["output_dir"]),
        params=params,
        prime_dirs=[str(resolve(d)) for d in raw.get("prime_dirs", [])],
        **kw,
    )
    if "abacus_overrides" in raw:
        cfg.abacus_overrides = dict(raw["abacus_overrides"])
    if not cfg.par2.is_file():
        raise FileNotFoundError(f"{path}: par2 {cfg.par2} not found")
    return cfg


# The active configuration. Set once by configure(); every function below
# reads its settings from here.
CFG: TuningConfig | None = None


def configure(cfg: TuningConfig) -> TuningConfig:
    global CFG
    CFG = cfg
    return cfg


def vector_to_params(x) -> dict[str, float]:
    """Optimizer search-space vector -> {param_name: native_value}."""
    return {spec.name: spec.from_search(xi) for spec, xi in zip(CFG.params, x)}


def params_to_vector(params: dict[str, float]):
    """{param_name: native_value} -> optimizer search-space vector."""
    return [spec.to_search(params[spec.name]) for spec in CFG.params]


def _nthreads() -> int:
    return int(os.environ.get("OMP_NUM_THREADS", 26))


# --------------------------------------------------------------------------- #
# 2. The expensive part: run Abacus with overridden parameters
# --------------------------------------------------------------------------- #
def run_abacus(params: dict[str, float], sim_name: str | None = None,
               dry_run: bool = False) -> Path:
    """Run one Abacus simulation of CFG.par2 with ``params`` overridden;
    return its run dir.

    Each evaluation gets a *distinct* SimName so its outputs (maplogs, state,
    logs) never clobber another point's -- essential for caching and for
    keeping the history auditable. Returns the run's WorkingDirectory (holds
    abacus.par, write/state, log/, and maplogs/ as read by read_maplog_dir).
    """
    if sim_name is None:
        sim_name = _sim_name_for(params)

    # The par2 has `SimName = "$SIMNAME$"`, and `$VAR$` tokens are substituted
    # from os.environ at par2 *parse* time (gen_param.shellreplace), which runs
    # before any `params=` override is applied -- so a SimName override can't
    # prevent the "Variable 'SIMNAME' is not defined" crash. Set the env var to
    # our per-point name; it drives the whole OutputDirectory/WorkingDirectory
    # tree via @SimName@.
    os.environ["SIMNAME"] = sim_name

    # Import here so --help / dry-run don't require the build to be importable.
    from abacus.sim import abacus

    run_params = dict(params)
    run_params.update(CFG.abacus_overrides)
    sim = abacus.Simulation(par2file=str(CFG.par2), params=run_params)
    workdir = Path(sim.param["WorkingDirectory"])

    if dry_run:
        print(f"[dry-run] would run {sim_name} with {params}")
        return workdir

    # clean=True: fresh run (IC is preserved by _clean unless erase_ic). The
    # JSON cache already prevents re-running an evaluated point, so we always
    # start clean here rather than trying to resume a half-finished run.
    try:
        ret = sim.run(clean=True)
        print(f"[run_abacus] {sim_name}: sim.run returned {ret} at {time.strftime('%H:%M:%S')}")
        if ret != 0:
            raise RuntimeError(f"Abacus run {sim_name} failed with code {ret}")
    except Exception as e:
        # Let evaluate() find the run dir to preserve before its next retry's
        # clean=True would otherwise wipe it out.
        e.workdir = workdir
        raise
    return workdir


def _output_root() -> Path:
    """$ABACUS_OUTPUT_ROOT (the par2's OutputDirectory base), which every
    history sim_name is relative to."""
    return Path(os.environ.get("ABACUS_OUTPUT_ROOT",
                               f"/flare/Abacus/{os.environ.get('USER', '')}"))


def _rundir_for(sim_name: str) -> Path:
    """Run dir of a history record (an absolute sim_name is used as-is)."""
    return _output_root() / sim_name


def _sim_name_for(params: dict[str, float], base: str = "MapTune") -> str:
    """Deterministic, filesystem-safe SimName from the parameter values.

    The prefix is CFG.spec_dir relative to $ABACUS_OUTPUT_ROOT (the par2's
    OutputDirectory is "$ABACUS_OUTPUT_ROOT/" + @SimName@), so each spec's
    runs sit beside its history. The decimal-point/minus-sign substitution
    keeps the leaf filesystem-safe while leaving the "/" separators intact.
    """
    out_root = _output_root()
    try:
        prefix = CFG.spec_dir.resolve().relative_to(out_root.resolve())
    except ValueError:
        raise RuntimeError(
            f"output_dir ({CFG.output_dir}) must be under ABACUS_OUTPUT_ROOT "
            f"({out_root}) so run directories can be nested beside the history")
    parts = [base]
    for spec in CFG.params:
        parts.append(f"{spec.name.replace('Map_', '')}_{params[spec.name]:.5g}")
    leaf = "_".join(parts).replace(".", "p").replace("-", "m")
    return f"{prefix}/{leaf}"


# --------------------------------------------------------------------------- #
# 3. The loss: discrepancy between Abacus and the reference correlation function
# --------------------------------------------------------------------------- #
def _target_source() -> str:
    """The on-disk source of the active target dataset's reference curves."""
    if CFG.kind == "hod":
        return CFG.tng_basepath
    return {"tng": CFG.tng_basepath,
            "flamingo": str(FLAMINGO_CACHE_DIR),
            "abacus_fiducial": CFG.abacus_fiducial_dir}[CFG.target_dataset]


def loss_config() -> dict:
    """Every hyper-parameter that defines what compute_loss() returns.

    Stored on each history record and in the target cache; a mismatch with
    the current value means the stored loss/target is stale. The bin edges
    themselves are stored (not r_spacing/r_min/r_max/n_r_bins), so any change
    to the binning is caught. The ``kind = "xi"`` dict is unchanged from before
    the HOD loss existed (plus ``jackknife`` since LOSS_VERSION 3).
    """
    if CFG.kind == "hod":
        return {
            "kind": "hod",
            "hod_loss_version": HOD_LOSS_VERSION,
            "target_source": _target_source(),
            "compare_redshifts": [float(z) for z in CFG.compare_redshifts],
            "hod_abundances": [float(n) for n in CFG.hod_abundances],
            "hod_edges": [float(f"{m:.10g}") for m in CFG.hod_edges],
            "hod_mass": CFG.hod_mass,
            "halo_radius": CFG.halo_radius,
            "tie_tol": float(CFG.tie_tol),
            "hod_components": list(CFG.hod_components),
            "hod_min_count": int(CFG.hod_min_count),
            "hod_min_halos": int(CFG.hod_min_halos),
            "hod_residual": CFG.hod_residual,
            "hod_ratio_floor": float(CFG.hod_ratio_floor),
        }
    cfg = {
        "loss_version": LOSS_VERSION,
        "target_dataset": CFG.target_dataset,
        "target_source": _target_source(),
        "compare_redshifts": [float(z) for z in CFG.compare_redshifts],
        # a single abundance is stored as before, so existing histories stay current
        "abundance": (float(CFG.abundances[0]) if len(CFG.abundances) == 1
                      else [float(a) for a in CFG.abundances]),
        "r_edges": [float(f"{r:.10g}") for r in CFG.r_edges],
        "jackknife": int(CFG.jackknife),
    }
    if CFG.error != "map_jackknife":   # the default error model keeps the v3 dict (and its histories)
        cfg.update(loss_version=RATIO_LOSS_VERSION, error=CFG.error)
    if CFG.sigma_sys > 0:              # absent at 0, so sigma_sys-free histories stay current
        cfg["sigma_sys"] = float(CFG.sigma_sys)
    return cfg


def _tng_xi_at(z: float, n: float, ztol: float = 5e-2):
    """TNG galaxy correlation function (abundance-matched) at redshift ``z``.

    Mirrors the TNG branch of utilities.compare_correlation_functions:
    subhalos thresholded on stellar mass to the target abundance, correlated
    with get_xi. Returns (xi, poisson) on r_cent.
    """
    star_type = il.snapshot.partTypeNum("star")
    snapnos, zs = get_available_tng_snapshots(CFG.tng_basepath)
    k = int(np.argmin(np.abs(zs - z)))
    if abs(zs[k] - z) > ztol:
        raise ValueError(f"no TNG snapshot within {ztol} of z={z}; available: {zs}")
    sn = int(snapnos[k])

    boxsize = il.groupcat.loadHeader(CFG.tng_basepath, sn)["BoxSize"] / 1e3 * u.Mpc
    subs = load_tng_subhalos(CFG.tng_basepath, sn)
    m = subs["SubhaloMassType"][:, star_type]
    thresh = get_threshold(m, boxsize, guess=1e-3, abundance=n)
    msk = m >= thresh
    if CFG.error == "ratio_jackknife":   # TNG frame [0, L): the cube labels get_map_xi uses
        twopt = get_xi(subs["SubhaloPos"][msk], CFG.r_edges, boxsize, max_p=np.inf,
                       nthreads=_nthreads(), jackknife=CFG.jackknife)
        return _xi_result(twopt, boxsize.value)
    twopt = get_xi(subs["SubhaloPos"][msk], CFG.r_edges, boxsize,
                   max_p=np.inf, nthreads=_nthreads())
    xi = twopt.get_corr(return_sep=False)
    poisson = np.sqrt(twopt.D1D2.wcounts) / twopt.R1R2.wcounts
    return np.asarray(xi), np.asarray(poisson)


def _flamingo_xi_at(z: float, n: float, ztol: float = 5e-2):
    """FLAMINGO halo correlation function (abundance-matched) at redshift ``z``.

    SOAP halos thresholded on stellar mass to the target abundance. A
    snapshot not yet cached under FLAMINGO_CACHE_DIR needs
    load_flamingo_halos(..., root_dir=hdfstream.open('cosma', '/')) once.
    """
    zs = np.array(sorted(CFG.flamingo_snapshots))
    k = int(np.argmin(np.abs(zs - z)))
    if abs(zs[k] - z) > ztol:
        raise ValueError(f"no FLAMINGO snapshot within {ztol} of z={z}; available: {zs} "
                         f"(add it to [target] flamingo_snapshots)")
    step = CFG.flamingo_snapshots[float(zs[k])]

    flam = load_flamingo_halos(step, cache_dir=FLAMINGO_CACHE_DIR)
    boxsize = flam["boxsize"] * u.Mpc
    thresh = get_threshold(flam["mass"], boxsize, guess=1e-3, abundance=n)
    msk = flam["mass"] >= thresh
    twopt = get_xi(flam["pos"][msk], CFG.r_edges, boxsize,
                   max_p=np.inf, nthreads=_nthreads())
    xi = twopt.get_corr(return_sep=False)
    poisson = np.sqrt(twopt.D1D2.wcounts) / twopt.R1R2.wcounts
    return np.asarray(xi), np.asarray(poisson)


_fiducial_maplog_cache: dict | None = None

# get_map_xi only touches pos/mult/control (+ header); timestep is added
# internally by read_maplog_dir. Read nothing else, and only the
# compare_redshifts epochs.
_XI_KEYS = ["pos", "mult", "control"]


# The HOD loss also needs velocities (binding tie-break of the halo assignment).
_HOD_KEYS = ["pos", "vel", "mult", "control"]


def _read_xi_maplog(path, nworkers=None):
    """Read the maplog columns the active loss needs, at compare_redshifts only."""
    kw = {} if nworkers is None else {"nworkers": nworkers}
    keys = _HOD_KEYS if CFG.kind == "hod" else _XI_KEYS
    return read_maplog_dir(str(path), keys=keys,
                           redshifts=CFG.compare_redshifts, progress=True, **kw)


def _fiducial_maplog() -> dict:
    """Lazily read + cache abacus_fiducial_dir's maplog (read once, reused for
    every redshift -- it's ~175GB on disk)."""
    global _fiducial_maplog_cache
    if _fiducial_maplog_cache is None:
        _fiducial_maplog_cache = _read_xi_maplog(CFG.abacus_fiducial_dir, nworkers=_nthreads())
    return _fiducial_maplog_cache


def _abacus_fiducial_xi_at(z: float, n: float, ztol: float = 5e-2):
    """Fiducial Abacus MAP correlation function at redshift ``z``.

    Compares MAP to MAP (same object definition, same code), isolating the
    effect of resolution (particle mass) on the tuned parameters rather than
    also picking up a cross-code/cross-catalog difference. Reuses get_map_xi
    exactly as compute_loss() does for the tuning run itself.
    """
    maplog = _fiducial_maplog()
    ts, zm = map_step_for_redshift(maplog, z)
    if abs(zm - z) > ztol:
        raise ValueError(
            f"no {CFG.abacus_fiducial_dir} MAP timeslice within {ztol} of z={z} "
            f"(nearest available: z={zm}); check its MapLogRedshifts/FinalRedshift "
            f"and adjust loss.compare_redshifts")
    if CFG.error == "ratio_jackknife":
        return get_map_xi(maplog, ts, CFG.r_edges, abundance=n, max_p=np.inf,
                          nthreads=_nthreads(), jackknife=CFG.jackknife)
    xi, poisson = get_map_xi(maplog, ts, CFG.r_edges, abundance=n,
                             max_p=np.inf, nthreads=_nthreads())
    return np.asarray(xi), np.asarray(poisson)


def _reference_xi_at(z: float, n: float, ztol: float = 5e-2):
    return {"flamingo": _flamingo_xi_at,
            "tng": _tng_xi_at,
            "abacus_fiducial": _abacus_fiducial_xi_at}[CFG.target_dataset](z, n, ztol=ztol)


# --------------------------------------------------------------------------- #
# 3a. HOD loss (kind = "hod")
# --------------------------------------------------------------------------- #
_hod_target_cache: tuple[str, dict] | None = None


def _map_tng_hod():
    """Import utilities/map_tng_hod, keeping the real ``abacus.param``.

    map_tng_hod imports match_maps_to_tng, which installs a stub
    ``abacus.param`` (no ``gen_param``) unless the real one is already loaded;
    run_abacus then fails on ``from abacus.sim import abacus``. Loading the
    real module first makes the stub step aside.
    """
    import abacus.param.gen_param  # noqa: F401
    import map_tng_hod
    return map_tng_hod


def _hod_reference(ztol: float = 5e-2) -> dict:
    """``{z: {"halos", "tng_hod", "snapno", "z_tng"}}`` for each compare redshift.

    TNG halos (FoF catalog of [target] tng_basepath, nearest snapshot to each
    z) and TNG's galaxy HOD on them (map_tng_hod.compute_tng_hod). Built in
    this process (group catalogs only: seconds) and kept in memory, since every
    evaluation matches MAPs to the same halos; not cached to disk.
    """
    global _hod_target_cache
    key = json.dumps(loss_config(), sort_keys=True)
    if _hod_target_cache is not None and _hod_target_cache[0] == key:
        return _hod_target_cache[1]
    mth = _map_tng_hod()
    load_tng_halos, compute_tng_hod = mth.load_tng_halos, mth.compute_tng_hod

    snapnos, zs = get_available_tng_snapshots(CFG.tng_basepath)
    target = {}
    for z in CFG.compare_redshifts:
        k = int(np.argmin(np.abs(zs - z)))
        if abs(zs[k] - z) > ztol:
            raise ValueError(f"no TNG group catalog within {ztol} of z={z} under "
                             f"{CFG.tng_basepath}; available: {zs}")
        halos = load_tng_halos(CFG.tng_basepath, int(snapnos[k]), radius=CFG.halo_radius)
        tng_hod = compute_tng_hod(halos, CFG.hod_abundances, CFG.hod_edges, CFG.hod_mass)
        target[float(z)] = {"halos": halos, "tng_hod": tng_hod,
                            "snapno": int(snapnos[k]), "z_tng": float(zs[k])}
        print(f"[hod] reference {halos['label']} snap {snapnos[k]} (z={zs[k]:.3f}): "
              f"{halos['R'].size} halos; M* cuts "
              + ", ".join(f"{n:.2e}: {h['mstar_cut']:.3e}" for n, h in tng_hod.items()))
    _hod_target_cache = (key, target)
    return target


def _hod_loss(maplog: dict, target: dict, rundir: Path | None = None,
              ztol: float = 5e-2) -> float:
    """HOD loss: squared residuals of the MAP / TNG HOD ratios, summed over z.

    At each compare redshift, every MAP of the nearest timeslice is assigned
    to a TNG halo (map_tng_hod.match_maps_to_tng_halos: smallest dx/R_halo,
    binding tie-break within tie_tol), and map_tng_hod.map_tng_hod gives the
    ratio vector: MAP/TNG HOD for each of hod_abundances x hod_components, in
    the mass bins with >= hod_min_count TNG galaxies and >= hod_min_halos
    halos (fixed by TNG, so the same entries for every run). Then

        L = sum_{z, entries} res^2,   res = ln(max(ratio, hod_ratio_floor))  ("log")
                                      res = ratio - 1                        ("linear")

    The log residual treats over- and under-occupation symmetrically; the
    floor bounds the penalty of a bin with no MAPs. If ``rundir`` is given,
    the per-z ratio vectors are saved to ``<rundir>/hod_loss.npz``.
    """
    mth = _map_tng_hod()
    match_maps_to_tng_halos, map_tng_hod = mth.match_maps_to_tng_halos, mth.map_tng_hod

    loss, save = 0.0, {}
    for i, (z, ref) in enumerate(target.items()):
        t0 = time.perf_counter()
        match = match_maps_to_tng_halos(maplog, ref["halos"], redshift=z,
                                        tie_tol=CFG.tie_tol, verbose=False)
        if abs(match["redshift"] - ref["z_tng"]) > ztol:
            raise ValueError(f"MAP timeslice z={match['redshift']:.3f} is not within {ztol} "
                             f"of TNG z={ref['z_tng']:.3f}; add it to MapLogRedshifts")
        hod = map_tng_hod(match, CFG.hod_abundances, CFG.hod_edges, CFG.hod_mass,
                          tng_hod=ref["tng_hod"], loss_components=CFG.hod_components,
                          min_halos=CFG.hod_min_halos, min_count=CFG.hod_min_count,
                          plot=False)
        r = hod["ratio_vector"]
        if CFG.hod_residual == "log":
            res = np.log(np.maximum(r, CFG.hod_ratio_floor))
        else:
            res = r - 1.0
        lz = float(np.sum(res ** 2))
        loss += lz
        print(f"[hod] z={z}: {r.size} ratios, loss {lz:.4g}, median |ratio-1| "
              f"{np.median(np.abs(r - 1)):.3f} ({time.perf_counter() - t0:.1f} s)")
        save[f"z_{i}"] = z
        save[f"ratio_{i}"] = r
        save[f"labels_{i}"] = np.asarray(hod["ratio_labels"], dtype=object).astype(str)
        for n in CFG.hod_abundances:
            for c in ("cen", "sat"):
                save[f"map_{c}_{i}_{n:.3e}"] = hod["map"][n][c]
                save[f"tng_{c}_{i}_{n:.3e}"] = hod["tng"][n][c]
    if rundir is not None:
        try:
            np.savez(Path(rundir) / "hod_loss.npz", x=CFG.hod_edges, loss=loss,
                     loss_config=np.asarray(json.dumps(loss_config(), sort_keys=True)), **save)
        except OSError as e:
            print(f"[hod] could not save {rundir}/hod_loss.npz: {e}")
    return loss


def reference_target(cache_path: Path | None = None) -> dict:
    """Compute (once) and cache the reference target curves at compare_redshifts.

    Cached per target dataset under output_dir and reused only if the
    loss_config() it was built under matches the current one. Keyed by
    ``(z, abundance)``. For ``kind = "hod"`` it is the in-memory
    ``_hod_reference()`` instead.
    """
    if CFG.kind == "hod":
        return _hod_reference()
    if cache_path is None:
        cache_path = CFG.target_cache_path()
    cfg = json.dumps(loss_config(), sort_keys=True)
    pairs = [(i, float(z), j, n) for i, z in enumerate(CFG.compare_redshifts)
             for j, n in enumerate(CFG.abundances)]
    if cache_path.exists():
        d = np.load(cache_path)
        jk_keys = ("jkreals", "jklabels", "jkbox") if CFG.error == "ratio_jackknife" else ()
        if ("loss_config" in d.files and str(d["loss_config"]) == cfg
                and all(f"{k}_{i}_{j}" in d.files for i, _, j, _ in pairs for k in ("xi", "err", *jk_keys))):
            if jk_keys:
                return {(z, n): (d[f"xi_{i}_{j}"], d[f"err_{i}_{j}"],
                                 dict(reals=d[f"jkreals_{i}_{j}"], labels=d[f"jklabels_{i}_{j}"],
                                      box=float(d[f"jkbox_{i}_{j}"])))
                        for i, z, j, n in pairs}
            return {(z, n): (d[f"xi_{i}_{j}"], d[f"err_{i}_{j}"]) for i, z, j, n in pairs}
        print(f"[reference_target] {cache_path} was built under a different "
              f"loss_config (or layout); rebuilding")
    target = {}
    save = {"redshifts": np.asarray(CFG.compare_redshifts),
            "abundances": np.asarray(CFG.abundances),
            "r_edges": np.asarray(CFG.r_edges),   # bins the xi_/err_ arrays live on
            "loss_config": np.asarray(cfg)}
    for i, z, j, n in pairs:
        res = _reference_xi_at(z, n)
        xi, err = np.asarray(res[0]), np.asarray(res[1])
        target[(z, n)] = (xi, err)
        save[f"xi_{i}_{j}"], save[f"err_{i}_{j}"] = xi, err
        if CFG.error == "ratio_jackknife":   # leave-one-out curves, to pair with the run's cube by cube
            jk = res[2]
            target[(z, n)] = (xi, err, jk)
            save[f"jkreals_{i}_{j}"], save[f"jklabels_{i}_{j}"] = jk["reals"], jk["labels"]
            save[f"jkbox_{i}_{j}"] = np.asarray(jk["box"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **save)
    # The fiducial maplog is huge and only needed to build the target: release
    # it so it doesn't sit in this process while the tuning sims run.
    global _fiducial_maplog_cache
    _fiducial_maplog_cache = None
    gc.collect()
    return target


class NoMapsFormed(RuntimeError):
    """The run completed but wrote no maplog files because no MAP ever formed.

    Abacus creates maplogs/<col>/ up front, but ASDF_Output::Aggregate_and_Write
    skips creating a file when it has no input buffers -- so a parameter point
    whose formation criterion is too strict for any pair to pass (e.g.
    Map_Aform=0.05; job 9044600) leaves an empty maplogs/col*/ tree. That's a
    deterministic property of the parameters, not a flaky run: evaluate()
    records it as a penalty point instead of retrying.
    """


def _final_forest_usage(rundir) -> int | None:
    """IncomingMapForestUsage (MPI-summed MAP node count) from the run's final
    state file, or None if it can't be found."""
    for state in sorted((Path(rundir) / "log" / "last").glob("step*.state")):
        for line in state.read_text().splitlines():
            key, _, val = line.partition("=")
            if key.strip() == "IncomingMapForestUsage":
                return int(val.strip())
    return None


def _check_maps_formed(rundir) -> None:
    """Raise NoMapsFormed if the run positively formed no MAPs.

    An empty maplogs/ alone is ambiguous -- zero-MAP output and a lost write
    look identical on disk -- so also require the final state to report zero
    MAP forest usage. Anything else (no maplogs/ dir, missing state, nonzero
    usage) falls through to read_maplog_dir's FileNotFoundError and
    evaluate()'s normal retry path.
    """
    mdir = Path(rundir) / "maplogs"
    if not mdir.is_dir() or any(mdir.glob("*/maplog_z*_*.asdf")):
        return
    usage = _final_forest_usage(rundir)
    if usage == 0:
        raise NoMapsFormed(f"{mdir} holds no maplog files and the final state "
                           f"reports IncomingMapForestUsage=0: no MAPs formed")
    print(f"[check] {mdir} holds no maplog files but IncomingMapForestUsage="
          f"{usage}; treating as lost output, not a no-MAP point")


def _check_timeslices(maplog: dict, ztol: float = 5e-2) -> None:
    """Raise NoMapsFormed if a compare redshift has no MAP timeslice.

    A timeslice is only written if some MAP exists at that epoch, so a
    parameter point that forms almost nothing (e.g. Map_bform_ips=0.015 with
    Map_FormationCut: 4 MAPs, all at z=0.2; job 9140126) has no z=1 slice.
    map_step_for_redshift would then silently hand back the nearest *other*
    slice and the loss would compare z=0.2 MAPs to the z=1 target (or, for
    the HOD loss, abort). Treat it like zero MAPs: a deterministic penalty
    point, not retried.
    """
    zs = np.unique(np.asarray(maplog.get("redshift", []), dtype=float))
    missing = [z for z in CFG.compare_redshifts
               if zs.size == 0 or np.min(np.abs(zs - z)) > ztol]
    if missing:
        raise NoMapsFormed(f"no MAP timeslice within {ztol} of z={missing} "
                           f"(slices present: {np.round(zs, 3).tolist()}); "
                           f"{len(maplog.get('mult', []))} MAPs in total")


def compute_loss(rundir: Path | None = None, maplog: dict | None = None,
                 target: dict | None = None) -> float:
    """Loss = chi^2 between Abacus and reference xi over (z, r) with the run's
    jackknife errors (``kind = "xi"``), or the HOD-ratio loss (``kind = "hod"``,
    see _hod_loss).

    Pass either a ``rundir`` (the maplog is read from it) or an already-loaded
    ``maplog`` dict. Raises NoMapsFormed if ``rundir`` positively formed no MAPs.

    For each comparison redshift and abundance (``[loss] abundance``: one
    value or a list), select the maplog timeslice nearest that z,
    abundance-match on MAP multiplicity (get_map_xi), and compare to the
    cached reference target:

        L = sum_{z,n,r} ( r^2 (xi_map - xi_ref) / (r^2 sigma_jk) )^2
          = sum_{z,n,r} ( (xi_map - xi_ref) / sigma_jk )^2

    i.e. the v2 residual r^2 (xi_map - xi_ref) inversely weighted by the MAP
    jackknife error (``[loss] jackknife`` sub-cubes, get_map_xi). The reference
    (TNG) error is ignored. v2 was unweighted, which gave the large-r bins --
    the ones a small box's realization dominates -- the most weight. Unlike
    v1's Poisson errors the jackknife includes sample variance within the box
    (not modes on the box scale). sigma_jk comes from each run itself; it is
    roughly constant over the parameter space. Bins with a non-finite or zero
    error are skipped.

    With ``[loss] error = "ratio_jackknife"`` (RATIO_LOSS_VERSION) the residual is
    instead the ratio:

        L = sum_{z,n,r} ( (xi_map / xi_ref - 1) / sigma_R )^2

    with sigma_R the jackknife error of the ratio taken cube by cube, R_k =
    xi_map,k / xi_ref,k over the sub-cubes both share. When run and reference
    share phases and box, cosmic variance is common to both and cancels in R_k,
    so sigma_R is far smaller than either curve's own error, most of all on
    large scales. Needs reference jackknife realizations (stored in the target
    cache under this config). ``[loss] sigma_sys`` adds a fractional tolerance
    in quadrature, sigma_R -> sqrt(sigma_R^2 + sigma_sys^2), capping each bin's
    weight at 1/sigma_sys^2 (for targets the MAP model may not match exactly).

    CAVEAT: merger criteria are hard thresholds, so the loss is expected to
    be locally piecewise-flat with steps -- why the optimizer is a GP
    surrogate rather than a gradient method.

    TODO: decide whether to weight redshifts or add an abundance/HOD penalty
    term. Bump LOSS_VERSION if you do.
    """
    if target is None:
        target = reference_target()
    if CFG.kind == "xi" and CFG.error == "ratio_jackknife" and any(len(v) < 3 for v in target.values()):
        raise ValueError("loss.error = 'ratio_jackknife' needs a target with jackknife realizations "
                         "(reference_target() under this config)")
    if maplog is None:
        _check_maps_formed(rundir)
        t0 = time.perf_counter()
        print(f"[compute_loss] reading maplog {rundir} ...")
        maplog = _read_xi_maplog(rundir)
        print(f"[compute_loss] maplog read in {time.perf_counter() - t0:.1f} s")
    _check_timeslices(maplog)
    if CFG.kind == "hod":
        return _hod_loss(maplog, target, rundir)

    loss = 0.0
    for (z, n), ref in target.items():
        xi_ref = np.asarray(ref[0])
        ts, _zm = map_step_for_redshift(maplog, z)
        t0 = time.perf_counter()
        xi_map, err_jk, jk_map = get_map_xi(maplog, ts, CFG.r_edges, abundance=n, max_p=np.inf,
                                            nthreads=_nthreads(), jackknife=CFG.jackknife)
        xi_map, err_jk = np.asarray(xi_map), np.asarray(err_jk)
        with np.errstate(divide="ignore", invalid="ignore"):
            if CFG.error == "ratio_jackknife":
                reals, reals_ref = _paired_jk_reals(jk_map, ref[2], "the ratio loss")
                if reals is None:
                    raise ValueError(f"z={z}, n={n:g}: run and reference jackknife realizations can't be "
                                     f"paired (box {jk_map['box']:g} vs {ref[2]['box']:g} Mpc/h, or too few shared cubes)")
                rk = reals / reals_ref
                m = len(rk)
                err_jk = np.sqrt((m - 1) / m * ((rk - rk.mean(0)) ** 2).sum(0) + CFG.sigma_sys ** 2)
                resid2 = ((xi_map / xi_ref - 1) / err_jk) ** 2
            else:
                resid2 = ((xi_map - xi_ref) / err_jk) ** 2
        good = np.isfinite(resid2) & (err_jk > 0)
        lz = float(np.sum(resid2[good]))
        loss += lz
        print(f"[compute_loss] z={z}, n={n:.2e}: loss {lz:.4g} "
              f"(get_map_xi {time.perf_counter() - t0:.1f} s)")
    return loss


# --------------------------------------------------------------------------- #
# 3b. Priming: seed the search from existing runs
# --------------------------------------------------------------------------- #
def params_from_maplog(maplog: dict) -> dict[str, float]:
    """Extract the [[params]] values from a loaded maplog.

    read_maplog_dir normalizes both the new (Map_*) and old
    (a_merge/b_merge/...) parameter names into Map_* keys, so primed runs
    with legacy parameter names still resolve here.
    """
    out = {}
    for spec in CFG.params:
        if spec.name not in maplog:
            raise KeyError(f"{spec.name} not found in maplog params; this primed run "
                           f"does not record it. Can't fold it into the search.")
        out[spec.name] = float(getattr(maplog[spec.name], "value", maplog[spec.name]))
    return out


def prime_from_dirs(dirs, history: "History", target: dict) -> None:
    """Fold each existing run directory into the history as a (params, loss).

    Skips runs already in the history, runs outside the spec's bounds, and
    runs that error out (e.g. missing maplogs) with a warning, so one bad
    directory can't abort the whole priming pass.
    """
    for d in dirs:
        d = str(d).strip()
        if not d or d.startswith("#"):
            continue
        try:
            maplog = _read_xi_maplog(d)
            params = params_from_maplog(maplog)
        except Exception as e:                       # noqa: BLE001 - report & skip
            print(f"[prime] SKIP {d}: {e}")
            continue
        if not in_bounds(params):
            print(f"[prime] SKIP {d}: {params} is outside the [[params]] bounds")
            continue
        if history.lookup(params) is not None:
            print(f"[prime] already have {params}; skipping {d}")
            continue
        loss = compute_loss(maplog=maplog, target=target)
        # sim_name convention: run dir relative to ABACUS_OUTPUT_ROOT. A dir
        # outside that root keeps its absolute path, which _rundir_for also
        # resolves (pathlib drops the root for an absolute right operand).
        rundir = Path(d).resolve()
        try:
            sim_name = str(rundir.relative_to(_output_root().resolve()))
        except ValueError:
            sim_name = str(rundir)
        history.add(params, loss, sim_name=sim_name)
        print(f"[prime] {d} -> {params} loss={loss:.6g}")


# --------------------------------------------------------------------------- #
# 4. Persistent evaluation history (cache + resumability)
# --------------------------------------------------------------------------- #
def in_bounds(params: dict[str, float], tol: float = 1e-9) -> bool:
    """True if ``params`` has exactly the [[params]] names, each within bounds."""
    if set(params) != {s.name for s in CFG.params}:
        return False
    return all(s.low - tol <= params[s.name] <= s.high + tol for s in CFG.params)


class History:
    """JSON-backed list of {params, loss, sim_name, loss_config[, status]}.

    Doubles as the cache (never re-run an evaluated point) and as the
    optimizer state (the optimizer is rebuilt by telling it the whole history
    each run). One History per parameter spec: see TuningConfig.spec_dir.

    Records whose ``loss_config`` differs from the current loss_config() are
    *stale*: kept on disk but ignored by lookup/as_XY/best until
    refresh_stale() recomputes them, so two loss definitions never mix in the
    GP's training data.

    A record may instead carry ``loss: null`` plus ``status: "no_maps"`` (see
    NoMapsFormed): the run completed but produced nothing to score. That
    doesn't depend on the loss definition, so such records are never stale.
    The optimizer sees them at ``penalty_loss()`` -- the worst current real
    loss -- computed fresh each time rather than frozen into the JSON, so it
    tracks loss-definition changes and never dwarfs the real losses enough to
    flatten the GP surrogate.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records: list[dict] = []
        if self.path.exists():
            self.records = json.loads(self.path.read_text())

    @staticmethod
    def _key(params: dict[str, float]) -> tuple:
        # Relative rounding so tiny numeric jitter (e.g. 10**log10(x)) maps to
        # the same key; keyed by name so it doesn't depend on [[params]] order.
        return tuple(sorted((k, float(f"{float(v):.10g}")) for k, v in params.items()))

    @staticmethod
    def is_scored(r: dict) -> bool:
        return r["loss"] is not None and math.isfinite(r["loss"])

    @staticmethod
    def is_current(r: dict) -> bool:
        return r.get("status") == "no_maps" or r.get("loss_config") == loss_config()

    def current(self) -> list[dict]:
        return [r for r in self.records if self.is_current(r)]

    def penalty_loss(self) -> float | None:
        """Loss reported for unscored (no-MAP) points: the worst current real
        loss, or None if there isn't one yet."""
        losses = [r["loss"] for r in self.current() if self.is_scored(r)]
        return max(losses) if losses else None

    def _effective_loss(self, r: dict) -> float | None:
        return r["loss"] if self.is_scored(r) else self.penalty_loss()

    def lookup(self, params: dict[str, float]):
        """Effective loss for ``params`` if already evaluated, else None.

        An unscored record is still a cache hit (returns the penalty, or NaN
        if no real loss exists yet to derive one from) -- it must never
        trigger a re-run.
        """
        key = self._key(params)
        for r in self.current():
            if self._key(r["params"]) == key:
                eff = self._effective_loss(r)
                return float("nan") if eff is None else eff
        return None

    def save(self, path: Path | None = None):
        # Atomic write: a walltime kill mid-write can't corrupt the history.
        dest = Path(path) if path is not None else self.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(self.records, indent=2))
        os.replace(tmp, dest)

    def add(self, params: dict[str, float], loss: float | None, sim_name: str,
            status: str | None = None, save: bool = True):
        # A stale record for the same point (its run dir was missing, so it
        # couldn't be refreshed) is superseded by this fresh evaluation.
        key = self._key(params)
        self.records = [r for r in self.records
                        if self.is_current(r) or self._key(r["params"]) != key]
        rec = {"params": params, "loss": loss, "sim_name": sim_name,
               "loss_config": loss_config()}
        if status is not None:
            rec["status"] = status
        self.records.append(rec)
        if save:
            self.save()

    def refresh_stale(self, target: dict, force: bool = False,
                      out_path: Path | None = None) -> None:
        """Recompute the loss of every stale record (every scored record if
        ``force``) from its on-disk maplog under the current loss_config(),
        then save (to ``out_path`` if given).

        A record whose run dir is missing or unreadable stays stale --
        excluded from the optimizer -- rather than keeping a loss under the
        old definition.
        """
        todo = [r for r in self.records
                if r.get("status") != "no_maps" and (force or not self.is_current(r))]
        if not todo:
            return
        cfg = loss_config()
        print(f"[history] recomputing {len(todo)}/{len(self.records)} losses under "
              f"loss_config={cfg}")
        n_ok = 0
        for r in todo:
            rundir = _rundir_for(r["sim_name"])
            old = r["loss"]
            try:
                new = compute_loss(maplog=_read_xi_maplog(rundir), target=target)
            except Exception as e:                   # noqa: BLE001 - report & skip
                print(f"[history] STALE {rundir}: {type(e).__name__}: {e}; "
                      f"excluded from the optimizer until it can be recomputed")
                continue
            r["loss"], r["loss_config"] = new, cfg
            n_ok += 1
            print(f"[history] {r['sim_name']}: {old} -> {new:.6g}")
        self.save(out_path)
        print(f"[history] recomputed {n_ok}/{len(todo)}; "
              f"{len(self.records) - len(self.current())} record(s) remain stale")

    def as_XY(self):
        """Return (X_search_vectors, Y_losses) for telling the optimizer.

        Unscored records get ``penalty_loss()``, or are left out while no
        real loss exists to derive it from.
        """
        penalty = self.penalty_loss()
        X, Y = [], []
        for r in self.current():
            y = r["loss"] if self.is_scored(r) else penalty
            if y is None:
                continue
            X.append(params_to_vector(r["params"]))
            Y.append(y)
        return X, Y

    def best(self):
        recs = [r for r in self.current() if self.is_scored(r)]
        return min(recs, key=lambda r: r["loss"]) if recs else None


def open_history() -> History:
    """The active spec's History. Creates spec_dir (with a param_spec.json
    describing it) on first use, and reports when the spec is new so a
    PARAM_SPEC change is visible in the job log."""
    spec_dir = CFG.spec_dir
    spec_file = spec_dir / SPEC_NAME
    desc = {"spec_id": CFG.spec_id, "params": [p.as_dict() for p in CFG.params],
            "par2": str(CFG.par2), "config": str(CFG.config_path)}
    if not spec_file.exists():
        others = sorted(p for p in CFG.output_dir.glob("spec_*") if p != spec_dir)
        print(f"[history] new parameter spec {CFG.spec_id}: starting a fresh history "
              f"in {spec_dir}")
        for o in others:
            h = o / HISTORY_NAME
            n = len(json.loads(h.read_text())) if h.exists() else 0
            print(f"[history]   (other spec under {CFG.output_dir}: {o.name}, {n} records; "
                  f"carry points over with --import-history {h})")
        legacy = CFG.output_dir / HISTORY_NAME
        if legacy.exists():
            print(f"[history]   (pre-spec history {legacy} exists; carry its points over "
                  f"with --import-history {legacy})")
        spec_dir.mkdir(parents=True, exist_ok=True)
        spec_file.write_text(json.dumps(desc, indent=2) + "\n")
    hist = History(CFG.history_path)
    print(f"[history] spec {CFG.spec_id} ({', '.join(p.name for p in CFG.params)}): "
          f"{len(hist.records)} record(s) in {CFG.history_path}")
    return hist


def import_history(src: Path, history: History) -> None:
    """Copy records from another history JSON into ``history``.

    Only records whose parameter names exactly match [[params]] and that lie
    inside its bounds are taken; points already present are skipped. Each
    record keeps its sim_name (so its run dir is still found) and its
    loss_config (so refresh_stale recomputes it if the loss definition
    differs). Idempotent, so safe to leave on the command line.
    """
    src = Path(src)
    recs = json.loads(src.read_text())
    have = {History._key(r["params"]) for r in history.records}
    n_new = n_dup = n_out = 0
    for r in recs:
        if not in_bounds(r["params"]):
            n_out += 1
            continue
        if History._key(r["params"]) in have:
            n_dup += 1
            continue
        history.records.append(dict(r, imported_from=str(src)))
        have.add(History._key(r["params"]))
        n_new += 1
    if n_new:
        history.save()
    print(f"[import] {src}: imported {n_new}, already present {n_dup}, "
          f"skipped {n_out} (different parameter names or outside bounds)")


# --------------------------------------------------------------------------- #
# 4b. The cached objective
# --------------------------------------------------------------------------- #
def _preserve_failed_rundir(workdir: Path, sim_name: str, attempt: int) -> Path | None:
    """Move a failed attempt's run dir aside so the next retry's ``clean=True``
    doesn't wipe it -- keeps every attempt's logs/core dump/status.log/maplogs
    for post-mortem. Returns the preserved path (or None if there was nothing
    to move), so a later success can clean these up again.

    The other dirs ``Simulation._clean`` wipes are all subdirectories of (or
    equal to) ``WorkingDirectory`` in these par2s, so moving just this one
    directory captures everything.
    """
    if not workdir.exists():
        return None
    dest = workdir.parent / f"{workdir.name}_failed_attempt{attempt}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(workdir), str(dest))
    print(f"[evaluate] {sim_name}: preserved failed attempt {attempt} at {dest}")
    return dest


def evaluate(params: dict[str, float], history: History, dry_run: bool = False) -> float:
    """Cached objective: return loss for ``params``, running Abacus if needed.

    A run (or the maplog read afterward) is retried up to
    ``optimizer.max_attempts`` times on failure before giving up. The
    failures seen so far -- a SIGSEGV inside the GPU driver, a
    HeartbeatTimeout hang, a corrupted maplog multiplicity -- look like
    transient GPU/driver flakiness rather than a problem with this parameter
    point, so a failed attempt is NOT recorded as a placeholder loss (that
    would poison the GP with a fake data point). If every attempt fails, the
    last exception propagates and kills the job.

    The one exception is NoMapsFormed: the run completed fine but the
    parameters were too strict for any MAP to form. That's deterministic, so
    it is NOT retried; it's recorded as an unscored ``status: "no_maps"``
    point that the optimizer sees at the history's penalty loss.

    Each failed attempt's run dir is preserved (``_preserve_failed_rundir``)
    and deleted again once a later attempt succeeds.
    """
    cached = history.lookup(params)
    if cached is not None:
        print(f"[cache hit] {params} -> {cached}")
        return cached

    sim_name = _sim_name_for(params)
    print(f"[evaluate] {sim_name}: {params}")

    max_attempts = CFG.max_attempts
    rundir = None
    preserved_dirs: list[Path] = []
    status = None
    for attempt in range(1, max_attempts + 1):
        try:
            rundir = run_abacus(params, sim_name=sim_name, dry_run=dry_run)
            if dry_run:
                loss = 0.0
            else:
                # compute_loss normally takes ~10 s; job 9040160 sat silently
                # in (most likely) here for ~4 h until walltime. If it
                # overruns, dump every thread's Python stack (repeating) so a
                # hang is diagnosable from the PBS log. Doesn't abort.
                faulthandler.dump_traceback_later(CFG.loss_hang_dump_s, repeat=True)
                try:
                    loss = compute_loss(rundir)
                finally:
                    faulthandler.cancel_dump_traceback_later()
            break
        except NoMapsFormed as e:
            print(f"[evaluate] {sim_name}: {e}; recording as a penalty point (no retry)")
            loss, status = None, "no_maps"
            break
        except Exception as e:                       # noqa: BLE001 - retry, then re-raise
            print(f"[evaluate] {sim_name} attempt {attempt}/{max_attempts} failed: "
                  f"{type(e).__name__}: {e}")
            # run_abacus tags its exceptions with the run dir even when it
            # failed before returning; compute_loss failures leave `rundir`
            # set from the successful run_abacus call above.
            failed_dir = getattr(e, "workdir", None) or rundir
            if failed_dir is not None:
                preserved = _preserve_failed_rundir(Path(failed_dir), sim_name, attempt)
                if preserved is not None:
                    preserved_dirs.append(preserved)
            if attempt == max_attempts:
                raise

    # Succeeded (possibly after retries): earlier failure dirs aren't needed.
    for d in preserved_dirs:
        shutil.rmtree(d, ignore_errors=True)
        print(f"[evaluate] {sim_name}: deleted preserved failure dir {d} (later attempt succeeded)")

    history.add(params, loss, sim_name, status=status)
    if status is None:
        print(f"[evaluate] {sim_name} -> loss={loss:.6g}")
        return loss
    eff = history.lookup(params)
    print(f"[evaluate] {sim_name} -> {status}; penalty loss={eff:.6g}")
    return eff


# --------------------------------------------------------------------------- #
# 5. The optimizer (ask/tell, rebuilt from history every invocation)
# --------------------------------------------------------------------------- #
def ask_next(history: History, call_index: int = 0, pending=()):
    """Pick the next parameter point to evaluate (Bayesian-opt ask step).

    ``pending`` are param dicts of points already launched but not yet scored
    (parallel mode). They are told to the optimizer at the best loss so far
    ("constant liar", min): the surrogate then treats them as known, so the
    next suggestion moves away from them instead of repeating them. During
    the initial design they advance the Sobol index the same way.

    Rebuilds a GP surrogate from the entire current history (including primed
    and imported points) and returns its suggestion. For the first
    ``optimizer.n_initial`` points skopt returns a space-filling Sobol design
    instead, so the surrogate has something to fit.

    ``call_index`` (the loop iteration within this job) is folded into the
    seed -- see the comment below on why a single fixed seed across calls is
    not safe once the initial design is exhausted.
    """
    X, Y = history.as_XY()
    if pending:
        lie = min(Y) if Y else 0.0
        X = X + [params_to_vector(p) for p in pending]
        Y = Y + [lie] * len(pending)
    bounds = [spec.search_bounds for spec in CFG.params]
    # Every history point is in bounds (the history is per-spec and imports
    # are bounds-checked); clip only to absorb float round-off at the edges,
    # which skopt's Real space would otherwise reject.
    X = [[min(max(xi, lo), hi) for xi, (lo, hi) in zip(x, bounds)] for x in X]

    # initial_point_generator="sobol" is load-bearing, not cosmetic. The
    # default ("random") leaves skopt's _initial_samples=None, so during the
    # initial-design phase ask() draws live from self.rng. Because we rebuild
    # a fresh Optimizer every invocation, a fixed seed would make that first
    # draw identical every time -- once it's evaluated and cached, every later
    # call re-asks the same point and gets a permanent cache hit. A
    # deterministic Sobol design is an indexed sequence instead, so telling N
    # points advances the index to N and ask() returns a *new* point.
    #
    # Past the initial design we must also vary random_state by call_index:
    # skopt's duplicate-point fallback (Optimizer.ask(), "using random point
    # ...") draws from the same self.rng, seeded fresh on every rebuild. A
    # fixed seed there means the same "random" substitute every call -> cached
    # -> same duplicate proposed again -> forever (job 8735262 burned all 333
    # max-evals on this dead loop after only 5 new evals).
    opt = Optimizer(
        dimensions=[Real(lo, hi) for lo, hi in bounds],
        base_estimator="GP",
        acq_func="EI",                     # expected improvement
        n_initial_points=CFG.n_initial,
        initial_point_generator="sobol",
        random_state=CFG.seed + call_index,
    )
    if X:
        opt.tell(X, Y)                     # reconstruct state from history
    return opt.ask()


# --------------------------------------------------------------------------- #
# 6. Driver
# --------------------------------------------------------------------------- #
def _prepare_history(dry_run: bool, prime_dirs, import_paths) -> History:
    """Open the spec's history and fold in imports, stale-loss refreshes and
    primed run dirs (all idempotent across jobs)."""
    history = open_history()
    for src in import_paths:
        import_history(src, history)

    target = None if dry_run else reference_target()  # compute & cache once up front
    if not dry_run:
        # Loss settings changed since some records were computed? Recompute
        # them from their maplogs (~1 s each).
        history.refresh_stale(target)

    dirs = CFG.prime_dirs if prime_dirs is None else prime_dirs
    if dirs and not dry_run:
        prime_from_dirs(dirs, history, target)
    return history


def optimize(max_evals: int = 1, dry_run: bool = False, prime_dirs=None,
             import_paths=()):
    """Run up to ``max_evals`` new Abacus evaluations, then stop.

    Designed to be called once per PBS job: it appends however many runs fit
    in the walltime and persists everything, so the next job resumes
    seamlessly. ``prime_dirs`` (default: the config's prime_dirs) and
    ``import_paths`` are folded in first; both are idempotent across jobs.
    """
    history = _prepare_history(dry_run, prime_dirs, import_paths)
    for i in range(max_evals):
        x = ask_next(history, call_index=i)
        params = vector_to_params(x)
        evaluate(params, history, dry_run=dry_run)
        best = history.best()
        if best is None:
            print(f"[optimize] {len(history.current())} evals; no scored point yet")
        else:
            print(f"[optimize] {len(history.current())} evals; "
                  f"best loss={best['loss']:.6g} at {best['params']}")
    return history.best()


# --------------------------------------------------------------------------- #
# 7. Parallel driver: several sims at once, one per node slice (onesim.sh)
# --------------------------------------------------------------------------- #
PENDING_NAME = "pending.json"
COMPLETION_MARKER = "Simulation completed successfully"   # abacus.state_dirs


class Pending:
    """Points launched but not yet scored, persisted in spec_dir/pending.json.

    A point stays here from its launch until it is scored or given up on, so
    a job that ends with sims unfinished (halted after a checkpoint, or
    killed at walltime) leaves them for the next job, which resumes them
    first: onesim.sh runs ``abacus.run`` without ``--clean``, so a sim with a
    checkpoint continues from it, and one without starts over. Only the
    driver process writes this file.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.records: list[dict] = (json.loads(self.path.read_text())
                                    if self.path.exists() else [])

    def save(self):
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.records, indent=2))
        os.replace(tmp, self.path)

    def keys(self) -> set:
        return {History._key(r["params"]) for r in self.records}

    def add(self, params: dict[str, float], sim_name: str):
        self.records.append({"params": params, "sim_name": sim_name,
                             "launched": time.strftime("%Y-%m-%dT%H:%M:%S"),
                             "job": os.environ.get("PBS_JOBID", "")})
        self.save()

    def drop(self, sim_name: str):
        self.records = [r for r in self.records if r["sim_name"] != sim_name]
        self.save()


@dataclass
class _Slot:
    hostfile: Path
    proc: subprocess.Popen | None = None
    rec: dict | None = None
    t0: float = 0.0
    resumed: bool = False


def _halt_time() -> float | None:
    """$ABACUS_JOB_HALT_TIME (epoch seconds), set by the PBS script, or None."""
    v = os.environ.get("ABACUS_JOB_HALT_TIME", "")
    return float(v) if v.isdigit() else None


def _finished(rundir: Path) -> bool:
    try:
        with open(rundir / "status.log", errors="replace") as f:
            return any(COMPLETION_MARKER in line for line in f)
    except OSError:
        return False


def _score(rundir: Path) -> tuple[float | None, str | None]:
    """(loss, None) for a finished run, or (None, "no_maps") if it formed no
    MAPs. Other errors propagate."""
    faulthandler.dump_traceback_later(CFG.loss_hang_dump_s, repeat=True)
    try:
        return compute_loss(rundir), None
    except NoMapsFormed as e:
        print(f"[parallel] {rundir.name}: {e}; recording as a penalty point")
        return None, "no_maps"
    finally:
        faulthandler.cancel_dump_traceback_later()


def _launch(slot: _Slot, rec: dict, onesim: Path, logdir: Path) -> None:
    """Start ``onesim.sh <par2> <hostfile> KEY=VAL...`` for ``rec`` on ``slot``.

    SIMNAME is set in the child's environment only (the par2's SimName is
    "$SIMNAME$"), so concurrent sims never see each other's name. The tuned
    params come first and [abacus_overrides] after, as in run_abacus.
    """
    over = dict(rec["params"])
    over.update(CFG.abacus_overrides)
    args = [str(onesim), str(CFG.par2), str(slot.hostfile)]
    args += [f"{k}={v!r}" for k, v in over.items()]
    log = logdir / (Path(rec["sim_name"]).name + ".log")
    with open(log, "a") as fh:
        fh.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} job "
                 f"{os.environ.get('PBS_JOBID', '')} on {slot.hostfile}\n")
        fh.flush()
        slot.proc = subprocess.Popen(args, env=dict(os.environ, SIMNAME=rec["sim_name"]),
                                     stdin=subprocess.DEVNULL, stdout=fh,
                                     stderr=subprocess.STDOUT)
    slot.rec, slot.t0 = rec, time.time()
    print(f"[parallel] launched {rec['sim_name']} on {slot.hostfile.name} "
          f"(pid {slot.proc.pid}, log {log})")


def optimize_parallel(hostfiles, max_evals: int, onesim: Path, run_minutes: float,
                      prime_dirs=None, import_paths=(), poll_s: float = 30.0,
                      stagger_s: float = 10.0):
    """Keep one sim running on every node slice in ``hostfiles``.

    Unfinished points from earlier jobs (pending.json) are resumed first;
    then each free slice gets a new point from ask_next, which treats every
    pending point as already known (constant liar). A slice is refilled as
    soon as its sim finishes and is scored, so slices never wait on each
    other.

    No sim is started unless it is expected to finish before
    $ABACUS_JOB_HALT_TIME: the expected run time is ``run_minutes``, raised
    to 1.1x the longest fresh run seen in this job. A sim that still runs
    into the halt time ends after its next checkpoint (ExitAfterCheckpoint)
    or is killed at walltime; either way it stays pending for the next job.

    onesim.sh relaunches a crashed sim itself (from its last checkpoint), so
    there is no retry here: a sim onesim gives up on has its run dir moved
    aside (``_failed_<jobid>``) and is dropped, unscored.
    """
    history = _prepare_history(False, prime_dirs, import_paths)
    pending = Pending(CFG.spec_dir / PENDING_NAME)
    for r in list(pending.records):
        if history.lookup(r["params"]) is not None:
            print(f"[parallel] {r['sim_name']} is already scored; dropping it from pending")
            pending.drop(r["sim_name"])
    resume = list(pending.records)
    logdir = CFG.spec_dir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    slots = [_Slot(Path(h).resolve()) for h in hostfiles]
    halt = _halt_time()
    est_s = run_minutes * 60.0
    n_new = n_ask = 0
    stalled = False                          # the optimizer ran out of new points
    jobid = (os.environ.get("PBS_JOBID", "") or "nojob").split(".")[0]
    print(f"[parallel] {len(slots)} slice(s); {len(resume)} pending point(s) to resume; "
          f"up to {max_evals} new; halt time "
          f"{time.strftime('%H:%M:%S', time.localtime(halt)) if halt else 'none'}")

    def time_ok() -> bool:
        return halt is None or halt - time.time() >= est_s

    def propose() -> dict | None:
        nonlocal n_ask
        busy = pending.keys()
        for _ in range(20):
            x = ask_next(history, call_index=n_ask,
                         pending=[r["params"] for r in pending.records])
            n_ask += 1
            params = vector_to_params(x)
            if history.lookup(params) is None and History._key(params) not in busy:
                return {"params": params, "sim_name": _sim_name_for(params)}
        print("[parallel] optimizer kept proposing evaluated/pending points; not launching")
        return None

    def reap(slot: _Slot) -> None:
        nonlocal est_s
        rc, rec, dt = slot.proc.returncode, slot.rec, time.time() - slot.t0
        name = rec["sim_name"]
        rundir = _rundir_for(name)
        slot.proc = slot.rec = None
        if rc == 0 and _finished(rundir):
            if not slot.resumed:
                est_s = max(est_s, 1.1 * dt)
            try:
                loss, status = _score(rundir)
            except Exception as e:                   # noqa: BLE001 - give up on this point
                print(f"[parallel] {name}: loss failed ({type(e).__name__}: {e}); "
                      f"leaving it pending for the next job")
                return
            history.add(rec["params"], loss, name, status=status)
            pending.drop(name)
            shown = f"loss={loss:.6g}" if status is None else status
            print(f"[parallel] {name} -> {shown} ({dt / 60:.1f} min)")
            best = history.best()
            if best is not None:
                print(f"[parallel] {len(history.current())} evals; best loss="
                      f"{best['loss']:.6g} at {best['params']}")
        elif rc in (0, 3):
            print(f"[parallel] {name}: stopped unfinished at the halt time (rc={rc}); "
                  f"stays pending for the next job")
        else:
            print(f"[parallel] {name}: onesim.sh gave up (rc={rc}) after {dt / 60:.1f} min; "
                  f"dropping it")
            if rundir.exists():
                dest = rundir.parent / f"{rundir.name}_failed_{jobid}"
                shutil.rmtree(dest, ignore_errors=True)
                shutil.move(str(rundir), str(dest))
                print(f"[parallel] {name}: run dir preserved at {dest}")
            pending.drop(name)

    while True:
        for slot in slots:
            if slot.proc is not None and slot.proc.poll() is not None:
                reap(slot)
        for slot in slots:
            if slot.proc is not None or not time_ok():
                continue
            if resume:
                rec, slot.resumed = resume.pop(0), True
            elif n_new < max_evals and not stalled:
                rec = propose()
                if rec is None:
                    stalled = True
                    break
                pending.add(rec["params"], rec["sim_name"])
                n_new += 1
                slot.resumed = False
            else:
                break
            _launch(slot, rec, onesim, logdir)
            time.sleep(stagger_s)            # stagger PALS launches, as multisim.pbs does
        if all(s.proc is None for s in slots):
            if not time_ok():
                print("[parallel] not enough time left for another sim; done")
            elif not resume and (n_new >= max_evals or stalled):
                print(f"[parallel] no more points to run ({n_new} new this job); done")
            else:
                continue                     # a slot was just freed; refill now
            break
        time.sleep(poll_s)
    if pending.records:
        print(f"[parallel] {len(pending.records)} point(s) left pending for the next job: "
              f"{[r['sim_name'] for r in pending.records]}")
    return history.best()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True,
                   help="tuning TOML config (par2, output_dir, [[params]], [loss], ...)")
    p.add_argument("--max-evals", type=int, default=50,
                   help="number of new Abacus runs to do this invocation")
    p.add_argument("--dry-run", action="store_true",
                   help="exercise the loop without running Abacus or computing loss")
    p.add_argument("--prime-file", default=None,
                   help="file of existing run dirs (one per line) to seed the "
                        "search with, in addition to the config's prime_dirs")
    p.add_argument("--prime-only", action="store_true",
                   help="only fold in primed/imported runs (max-evals forced to 0)")
    p.add_argument("--import-history", action="append", default=[], metavar="JSON",
                   help="copy matching, in-bounds points from another history file "
                        "(e.g. an older spec's or a pre-spec history); repeatable")
    p.add_argument("--hostfiles", nargs="+", default=None, metavar="FILE",
                   help="parallel mode: one hostfile per node slice; one sim runs on "
                        "each slice at a time, launched through onesim.sh")
    p.add_argument("--onesim", default=str(Path.home() / "AbacusAurora/job/onesim.sh"),
                   help="onesim.sh to launch each sim with (parallel mode)")
    p.add_argument("--run-minutes", type=float, default=60.0,
                   help="expected minutes per sim (parallel mode); no sim is started "
                        "with less time than this left before $ABACUS_JOB_HALT_TIME. "
                        "Raised to 1.1x the longest run seen in the job")
    args = p.parse_args()

    cfg = configure(load_config(args.config))
    print(f"[config] {cfg.config_path}: par2={cfg.par2} output_dir={cfg.output_dir} "
          f"spec={cfg.spec_id}")

    prime_dirs = list(cfg.prime_dirs)
    if args.prime_file:
        prime_dirs += Path(args.prime_file).read_text().splitlines()

    if args.hostfiles and not (args.dry_run or args.prime_only):
        best = optimize_parallel(args.hostfiles, max_evals=args.max_evals,
                                 onesim=Path(args.onesim).resolve(), run_minutes=args.run_minutes,
                                 prime_dirs=prime_dirs, import_paths=args.import_history)
        print("Best so far:", best)
        return
    best = optimize(max_evals=0 if args.prime_only else args.max_evals,
                    dry_run=args.dry_run, prime_dirs=prime_dirs,
                    import_paths=args.import_history)
    print("Best so far:", best)


if __name__ == "__main__":
    main()
