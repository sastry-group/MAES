# viz/tcns_density.py
"""
Steps to reach regret R_K <= eps (default 0.01) vs number of agents M (y) and connections per agent d (x).

Communication graph: d-regular circulant (--graph regular --graph-d d in ergodic_sim_comms.py): every
agent shares its observations with exactly d others, so d is also the minimum number of connections.
d = M - 1 is the complete graph (= full communication). Odd d needs an even M.

  run : one sim folder per (M, d, map, start):  <ROOT>/d<d>/<size><map>-<start>_M<M>_q3
  plot: heat map, cell = K at which the mean regret (over maps, starts, seeds) stays <= eps
        (last passage, as in tcns_sim_compare); grey "> T" = not reached within the run.
        Cells with d = M - 1 (complete graph) are outlined. Also writes the table as .csv.

Usage (from MAES/):
  python -m viz.tcns_density run --dry-run
  nohup python -m viz.tcns_density run > tcns_density.log 2>&1 &
  python -m viz.tcns_density plot --out results/TCNS_density/compare
  python -m viz.tcns_density plot --out results/TCNS_density/compare --mode early --eps 0.01
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from viz.tcns_sim_compare import IEEE_RC, k_eps, load_all

# ---- sweep: edit here ----------------------------------------------------------------------------
ROOT = "results/TCNS_density"
SIZE, MAPS = "10x10", ["v1"]
STARTS = ["coloc", "corners"]
AGENTS = [2, 4, 6, 8, 10]                 # y axis; even, so every d from 1 to M - 1 is possible
DEGREES = [1, 3, 5, 7, 9]                 # x axis; d > M - 1 is skipped for small teams
T, SEEDS = 10_000_000, 3
MODES = ["early", "early_async"]          # plot one of them with --mode
SIM = "test/ergodic_sim_comms.py"


# def degrees(M):
#     return [d for d in range(1, M) if d % 2 == 0 or M % 2 == 0]
def degrees(M):
    return [d for d in DEGREES if d <= M - 1]


def jobs():
    from run_tcns_maps import COMMON, starts_for          # same sim settings and start cells
    out = []
    for v in MAPS:
        path = f"configs/simple{SIZE}_static_{v}.json"
        with open(path) as fh:
            st = starts_for(json.load(fh))
        for sname in STARTS:
            for M in AGENTS:
                for d in degrees(M):
                    args = ["--config", path, "--agents", str(M), "--starts", st[sname], "--steps", str(T),
                            "--seeds", str(SEEDS)] + COMMON + \
                           ["--comm", "graph", "--graph", "regular", "--graph-d", str(d), "--modes"] + MODES
                    out.append((f"{ROOT}/d{d}/{SIZE}{v}-{sname}_M{M}_q3", args))
    return sorted(out, key=lambda j: (int(j[0].split("_M")[1].split("_")[0]), j[0]))   # small M first


def run(a):
    js = jobs()
    print(f"{len(js)} folders, {len(js) * len(MODES) * SEEDS} runs", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    for i, (out, args) in enumerate(js, 1):
        cmd = [sys.executable, SIM] + args + ["--workers", str(a.workers), "--out", out]
        if a.dry_run:
            print(" ".join(cmd))
            continue
        print(f"\n[{i}/{len(js)}] {out}  ({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode:
            print(f"FAILED ({r.returncode}): {out}", flush=True)
    if not a.dry_run:
        print(f"\nall done in {(time.time() - t0) / 3600:.1f} h", flush=True)


# ---- plot ----------------------------------------------------------------------------------------
def _fmt(k):
    e = int(np.floor(np.log10(k)))
    return rf"${k / 10 ** e:.1f}{{\times}}10^{{{e}}}$"


def plot(a):
    Ks = {}                                                   # (M, d) -> (K_eps or nan, K_max)
    for name in sorted(os.listdir(a.root)):
        if not name.startswith("d") or not name[1:].isdigit():
            continue
        d = int(name[1:])
        for (mp, M), by_q in load_all(os.path.join(a.root, name), avg_maps=True, modes={a.mode}).items():
            run = by_q.get(3.0, {}).get(a.mode)
            if run is not None:
                Ks[(M, d)] = (k_eps(run["K"], run["regret"].mean(0), a.eps), run["K"][-1])
    if not Ks:
        raise SystemExit(f"no {a.mode} runs under {a.root}/d*/")
    Ms = sorted({M for M, _ in Ks})
    ds = sorted({d for _, d in Ks})
    Z = np.full((len(Ms), len(ds)), np.nan)
    for (M, d), (k, _) in Ks.items():
        Z[Ms.index(M), ds.index(d)] = k
    good = Z[np.isfinite(Z)]

    with plt.rc_context(IEEE_RC):
        fig, ax = plt.subplots(figsize=(3.5, 0.32 * len(Ms) + 1.2), facecolor="white")
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                       norm=LogNorm(good.min(), good.max()) if len(good) else None)
        for (M, d), (k, kmax) in Ks.items():
            i, j = Ms.index(M), ds.index(d)
            if np.isfinite(k):
                rgb = im.cmap(im.norm(k))[:3]
                dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.5
                ax.text(j, i, _fmt(k), ha="center", va="center", fontsize=5,
                        color="white" if dark else "#2b2b29")
            else:                                             # not reached within the run
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color="#d9d8d3", zorder=1))
                ax.text(j, i, f">{_fmt(kmax)}", ha="center", va="center", fontsize=5, color="#52514e")
            if d == M - 1:                                    # complete graph = full communication
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#2b2b29", lw=0.9, zorder=3))
        ax.set_xticks(range(len(ds)), ds)
        ax.set_yticks(range(len(Ms)), Ms)
        # ax.set_xlabel(r"connections per agent $d$")
        ax.set_xlabel(r"neighbours per agent $d = |\mathcal{N}^c(m)|$")
        ax.set_ylabel(r"number of agents $M$")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        # cb.set_label(rf"steps $K$ until $R_K \leq {a.eps:g}$")
        cb.set_label(rf"$K_\varepsilon$ (steps per agent), $\varepsilon = {a.eps:g}$")
        cb.outline.set_visible(False)
        fig.tight_layout()
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, f"density_{a.mode}_eps{a.eps:g}.png")
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)

    with open(os.path.splitext(path)[0] + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["M", "d", "K_eps", "K_max"])
        for (M, d), (k, kmax) in sorted(Ks.items()):
            w.writerow([M, d, "" if not np.isfinite(k) else int(k), int(kmax)])
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="launch the sweep (resumes: finished runs are skipped)")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("plot", help="heat map from finished runs")
    p.add_argument("--root", default=ROOT)
    p.add_argument("--out", default=os.path.join(ROOT, "compare"))
    p.add_argument("--mode", default="early_async", help="early (sync) or early_async")
    p.add_argument("--eps", type=float, default=0.01, help="regret target (absolute)")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else plot(a)


if __name__ == "__main__":
    main()