"""Runs and history.asdf files for the accretion-rate-vs-Map_Aaccrete comparison (analysis.ipynb, last section).

The notebook cells import ``accretion_runs`` / ``history_file`` / ``mult_hist`` from here, so the command line below
builds exactly the files the cells read: each run's history.asdf and the multiplicity histograms of its maplog
timeslices (``mult_hist``). A run's own ``history.asdf`` is used when it has one; otherwise one is built into HIST_CACHE with
``python -m abacus.post.history`` (nothing is written into the run directories).

Stop and restart freely: each history is written to a per-process temporary file and renamed into place only when
complete, so a killed build leaves no partial file; finished runs are skipped on restart and leftover temporaries are
removed. Don't run two copies at once (they would build the same runs twice).

    python accretion_histories.py              # sequential (login node)
    python accretion_histories.py -j 16        # 16 at a time (compute node)
    python accretion_histories.py --list       # what would be built, nothing else
    python accretion_histories.py --no-mult    # histories only

The multiplicity histograms are read from the maplogs (~1 min per run, already parallel inside), one run at a time
after the histories, whatever -j says.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path

import numpy as np

ROOT = Path("/flare/Abacus/ajohnson")
HIST_CACHE = ROOT / "analysis_data" / "accretion_vs_A"
# label -> (run-directory globs under ROOT, color, marker). The text before " (" is the label's short form in the
# notebook's titles. The two M8 campaigns differ only in Map_FormationCut (same tuning.toml, seed and spec hash; the
# cut is set in the .par2), so they are separate groups. The cut-on group is pinned to its spec: the older Tuning_m8
# specs (spec_1e6a898ae2, spec_e889aebcbe: Map_FormationCut = 0, Map_Aaccrete 2-4) are left out.
GROUPS = {
    "205 Mpc/h, cut on (TNG300 res.)": (["Tuning_tng_lagr_xi/spec_*/MapTune_*", "Tuning_tng_lagr_hod/spec_*/MapTune_*"],
                                        "#257de0", "o"),
    "102.5 Mpc/h, cut on (8x mass res.)": (["Tuning_m8/spec_62771b47d0/MapTune_*"], "#f47230", "s"),
    "102.5 Mpc/h, cut off (8x mass res.)": (["Tuning_m8_nofc/spec_62771b47d0/MapTune_*"], "#00b894", "D"),
}
REFERENCE = ROOT / "TNG300_756_MAP_paper"
MULT_EDGES = np.logspace(1.25, 5.5, 86)     # MAP multiplicity bins, 0.05 dex (min multiplicity 20, cap 2^18 - 1)
ZREACH = 1.0          # runs that never got below this redshift are left out
QUIET_MIN = 30        # a run whose status.log changed in the last QUIET_MIN minutes may still be running: left out


def status_info(rdir):
    """(completed, last redshift in status.log, minutes since status.log changed)."""
    f = Path(rdir) / "status.log"
    text = f.read_text()
    zlast = None
    for line in text.splitlines():
        p = line.split()
        if len(p) > 1 and not line.startswith("#"):
            try:
                int(p[0]); zlast = float(p[1])
            except ValueError:
                pass
    return "completed successfully" in text, zlast, (time.time() - f.stat().st_mtime) / 60


def cache_name(rdir):
    return "__".join(Path(rdir).parts[-3:])          # campaign__spec__run: unique across campaigns


def history_file(rdir):
    """Where the run's history is (or will be): its own history.asdf, else the copy in HIST_CACHE."""
    own = Path(rdir) / "history.asdf"
    return own if own.exists() else HIST_CACHE / (cache_name(rdir) + ".history.asdf")


def accretion_runs(verbose=True):
    """[(group label, run dir)] of the comparison, plus ("reference", REFERENCE).

    The xi and hod campaigns share some runs (same directory name = same parameters); the copy that already has a
    history.asdf is kept, else the first found."""
    found = {}
    for label, (globs, _, _) in GROUPS.items():
        for g in globs:
            for d in sorted(glob(str(ROOT / g))):
                if (Path(d) / "status.log").exists():
                    found.setdefault((label, Path(d).name), []).append(d)
    runs = []
    for (label, _), ds in found.items():
        d = sorted(ds, key=lambda d: not (Path(d) / "history.asdf").exists())[0]
        done, zlast, age = status_info(d)
        if zlast is None or zlast > ZREACH:
            if verbose:
                print(f"left out (stopped at z = {zlast}): {d}")
            continue
        if not done and age < QUIET_MIN:
            if verbose:
                print(f"left out (status.log changed {age:.0f} min ago, may still be running): {d}")
            continue
        runs.append((label, d))
    runs.append(("reference", str(REFERENCE)))
    return runs


def rate_axes(n_top, n_rows, height):
    """Figure with n_top panels across the first row (one per group) and two per row below it.
    Returns (fig, top, axes): top a list, axes an (n_rows, 2) array with row 0 unused (None)."""
    import matplotlib.pyplot as plt                    # here, so the build script doesn't need matplotlib
    ncol = int(np.lcm(n_top, 2))
    fig = plt.figure(figsize=(max(11, 4.3 * n_top), height), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, ncol)
    top = [fig.add_subplot(gs[0, i * ncol // n_top:(i + 1) * ncol // n_top]) for i in range(n_top)]
    axes = np.empty((n_rows, 2), dtype=object)
    for row in range(1, n_rows):
        for j in range(2):
            axes[row, j] = fig.add_subplot(gs[row, j * ncol // 2:(j + 1) * ncol // 2])
    return fig, top, axes


def fcut_note(fcut):
    """Footnote text: each group's Map_FormationCut as read from its runs' parameters."""
    mixed = [lb.split(' (')[0] for lb, v in fcut.items() if len(v) > 1]
    return ("Map_FormationCut read from the runs: " + "; ".join(f"{lb.split(' (')[0]} = {v}" for lb, v in fcut.items())
            + (f" -- MIXED within {', '.join(mixed)}." if mixed else "."))


def mult_hist_file(rdir):
    return HIST_CACHE / (cache_name(rdir) + ".mult.npz")


def mult_hist(rdir, nworkers=16):
    """Multiplicity histograms of the run's maplog timeslices, cached as npz (built from the maplog if missing).

    Keys: ``z`` and ``step`` per timeslice; ``counts`` (n_timeslices, len(MULT_EDGES) - 1) of MAPs per MULT_EDGES bin;
    ``n_map`` and ``sum_mult`` per timeslice (all MAPs, so ``n_map - counts.sum(1)`` is what fell outside the bins);
    ``edges``; ``NP``, ``BoxSize`` and ``ParticleMassHMsun`` from the maplog header. Returns the loaded npz as a dict."""
    out = mult_hist_file(rdir)
    if not out.exists():
        from utilities import read_maplog_dir           # heavy import, only when a histogram has to be built
        m = read_maplog_dir(str(rdir), keys=['mult', 'control'], nworkers=nworkers)
        mult, ctrl = np.asarray(m['mult']), np.asarray(m['control'])
        counts, n_map, sum_mult = [], [], []
        for step in m['step']:
            x = mult[ctrl == 4 * int(step) + 3]
            counts.append(np.histogram(x, MULT_EDGES)[0])
            n_map.append(x.size)
            sum_mult.append(float(x.sum()))
        h = m['header']
        tmp = out.with_name(f"{out.name}.tmp{os.getpid()}.npz")
        np.savez(tmp, z=np.asarray(m['redshift'], float), step=np.asarray(m['step']), counts=np.array(counts),
                 n_map=np.array(n_map), sum_mult=np.array(sum_mult), edges=MULT_EDGES, NP=float(h['NP']),
                 BoxSize=float(h['BoxSize']), ParticleMassHMsun=float(h['ParticleMassHMsun']))
        tmp.rename(out)
    with np.load(out) as z:
        return {k: z[k] for k in z.files}


def build(rdir):
    """Build the run's history into HIST_CACHE unless it already exists. Returns a status string."""
    out = history_file(rdir)
    if out.exists():
        return "exists"
    tmp = out.with_name(f"{out.name}.tmp{os.getpid()}.asdf")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "abacus.post.history", str(rdir), "-o", str(tmp), "--no-pk"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"abacus.post.history failed for {rdir}:\n{r.stderr[-3000:]}")
    tmp.rename(out)
    return f"built in {(time.time() - t0) / 60:.1f} min"


def _writer_alive(tmp):
    """Whether the process that is writing temporary file ``tmp`` (``<name>.tmp<pid>.<ext>``) is still running."""
    try:
        pid = int(tmp.name.rsplit(".tmp", 1)[1].split(".")[0])
        os.kill(pid, 0)
        return True
    except (ValueError, IndexError, ProcessLookupError):
        return False
    except PermissionError:                           # exists, someone else's
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-j", "--jobs", type=int, default=1, help="builds at a time [1]")
    ap.add_argument("--list", action="store_true", help="only list the runs and whether their history exists")
    ap.add_argument("--no-mult", action="store_true", help="skip the multiplicity histograms (mult_hist)")
    args = ap.parse_args()

    HIST_CACHE.mkdir(parents=True, exist_ok=True)
    for tmp in [*HIST_CACHE.glob("*.tmp*.asdf"), *HIST_CACHE.glob("*.tmp*.npz")]:
        if not _writer_alive(tmp):                    # left by a killed build (not one still running)
            tmp.unlink(missing_ok=True)
    runs = accretion_runs()
    size = {label: sum(lb == label for lb, _ in runs) for label, _ in runs}
    todo = [d for lb, d in sorted(runs, key=lambda r: size[r[0]]) if not history_file(d).exists()]  # small groups first
    print(f"{len(runs)} runs, {len(runs) - len(todo)} with a history, {len(todo)} to build; cache: {HIST_CACHE}",
          flush=True)
    todo_mult = [] if args.no_mult else [d for _, d in runs if not mult_hist_file(d).exists()]
    print(f"{len(todo_mult)} multiplicity histograms to build", flush=True)
    if args.list:
        for label, d in runs:
            print(f"  [{'x' if history_file(d).exists() else ' '}{'m' if mult_hist_file(d).exists() else ' '}] "
                  f"{label:28s} {d}")
        return

    failed = []

    def one(i_d):
        i, d = i_d
        try:
            msg = build(d)
        except Exception as e:                        # keep going; report at the end
            failed.append(d)
            msg = f"FAILED: {e}"
        print(f"[{i + 1}/{len(todo)}] {Path(d).relative_to(ROOT)}: {msg}", flush=True)

    with ThreadPoolExecutor(max(1, args.jobs)) as ex:
        list(ex.map(one, enumerate(todo)))
    print(f"done: {len(todo) - len(failed)} built, {len(failed)} failed", flush=True)
    for i, d in enumerate(todo_mult):
        t0 = time.time()
        try:
            mult_hist(d)
            msg = f"multiplicity histograms in {(time.time() - t0) / 60:.1f} min"
        except Exception as e:                        # keep going; report at the end
            failed.append(d)
            msg = f"multiplicity FAILED: {e}"
        print(f"[mult {i + 1}/{len(todo_mult)}] {Path(d).relative_to(ROOT) if Path(d).is_relative_to(ROOT) else d}: {msg}",
              flush=True)
    for d in failed:
        print(f"  failed: {d}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
