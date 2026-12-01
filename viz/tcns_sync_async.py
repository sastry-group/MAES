# viz/tcns_sync_async.py
"""
Early under full communication (sync) vs early_async under each limited-communication graph,
all in one figure per (map or grid size, M, q). Same style as tcns_sim_compare (IEEE column, vertical):
  top   : regret vs K, seed mean, band = min-max over runs; zoom boxes as in tcns_sim_compare
  bottom: epochs per agent, one dot per line = mean over runs of the agents' average epoch count;
          line = min-max over every agent of every run (spread over agents, starts, maps, seeds)

<root> holds one folder per comm setting: full/ ring/ star/ radius1/ (each with <map>_M<M>_q<q>/ runs).
Only (map, M) that have limited-comm runs are plotted. --avg-maps pools map versions of one grid size.

Usage (from MAES/):
  python -m viz.tcns_sync_async results/TCNS_maps --out results/TCNS_maps/comm_compare --avg-maps
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from viz.tcns_sim_compare import (EPS_FRAC, IEEE_RC, INSET_BOX, PANEL_H, _inset_windows, load_all,
                                  per_agent_counts)

# comm folder -> (mode plotted, legend label, colour, dashed?)
LINES = {"full":    ("early",       "full (sync)",      "#eb6834", False),
         "ring":    ("early_async", "ring (async)",     "#2a78d6", True),
         "star":    ("early_async", "star (async)",     "#b5179e", True),
         "radius1": ("early_async", "radius 1 (async)", "#1baf7a", True)}


def plot_comm(name, lines, path):
    """lines: {label: (data, colour, dashed?)}, data as in tcns_sim_compare.load_all."""
    D_u = next(iter(lines.values()))[0]["D_u"]
    runs = {lab: d for lab, (d, _, _) in lines.items()}             # for the zoom-box helper
    with plt.rc_context(IEEE_RC):
        fig, ax = plt.subplots(2, 1, figsize=(3.5, sum(PANEL_H) + 1.3), facecolor="white",
                               gridspec_kw={"height_ratios": PANEL_H})
        a = ax[0]

        def draw(axx, small):
            for lab, (d, c, dash) in lines.items():
                C = d["regret"]
                axx.plot(d["K"], C.mean(0), color=c, lw=1.0 if small else 1.4, ls="--" if dash else "-",
                         label=lab, zorder=2)
                if len(C) > 1:
                    axx.fill_between(d["K"], C.min(0), C.max(0), color=c, alpha=0.15, lw=0, zorder=1)
            axx.axhline(D_u, color="#52514e", lw=0.8, ls="--")
            for f in EPS_FRAC:
                axx.axhline(f * D_u, color="#9a9994", lw=0.6, ls=":")
            axx.set_xscale("log"); axx.set_yscale("log")

        draw(a, False)
        tr = a.get_yaxis_transform()                     # x in axes units, y in data units
        lab = dict(transform=tr, color="#52514e", fontsize=6.5, va="bottom", zorder=20,
                   bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
        a.text(0.75, D_u * 1.05, r"uniform coverage $\mathcal{D}_u$", **lab)
        for f in EPS_FRAC:
            a.text(0.47, f * D_u * 1.05, rf"$\varepsilon = {f:g}\,\mathcal{{D}}_u$", **lab)
        a.set_xlabel(r"time step $K$ (per agent)")
        a.set_ylabel(r"$R_K = \frac{1}{K}{\sum}_{k=1}^{K}\|\hat\rho_k-\rho^*\|_1$")
        a.legend(frameon=False, loc="upper right", handlelength=2.2)
        for nm, k0, k1, y0, y1 in _inset_windows(runs, D_u):
            axin = a.inset_axes(INSET_BOX[nm])
            draw(axin, True)
            axin.set_xlim(k0, k1); axin.set_ylim(y0, y1)
            axin.tick_params(labelsize=5.5, length=2, which="both")
            axin.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axin.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axin.set_facecolor("white")
            a.indicate_inset_zoom(axin, edgecolor="#52514e", lw=0.6)

        # epochs per agent: dot = mean over runs of the agents' average; line = min-max over all agents
        b = ax[1]
        allv = []
        for i, (lab_, (d, c, dash)) in enumerate(lines.items()):
            per_run = [per_agent_counts(e) for e in d["epochs"]]
            avg = np.array([np.mean(v) for v in per_run], float)
            every = np.concatenate([np.asarray(v, float) for v in per_run])
            b.vlines(i, every.min(), every.max(), color=c, lw=0.8, zorder=2)
            b.scatter(i, avg.mean(), s=18, color=c, edgecolor="white", linewidth=0.4, zorder=3)
            b.text(i, every.max() * 1.35, f"{avg.mean():.0f}", ha="center", va="bottom", fontsize=6.5,
                   color="#52514e")
            allv += [every.min(), every.max()]
        b.set_yscale("log")
        b.set_ylim(min(allv) / 3, max(allv) * 6)
        b.set_xticks(range(len(lines)), list(lines), rotation=25)
        b.set_xlim(-0.6, len(lines) - 0.4)
        b.set_ylabel("Number of epochs")
        for x in ax:
            for sp in ("top", "right"):
                x.spines[sp].set_visible(False)
            x.grid(True, which="major", color="#e6e5e0", lw=0.4)
        b.grid(False, axis="x")
        # fig.suptitle(name, fontsize=7.5)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder holding full/ ring/ star/ radius1/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=float, nargs="+", default=[3.0])
    ap.add_argument("--avg-maps", action="store_true", help="pool map versions of one grid size")
    ap.add_argument("--sizes", nargs="+", help="grid sizes to plot, e.g. 5x5 10x10 (default: all)")
    ap.add_argument("--agents", type=int, nargs="+", help="numbers of agents, e.g. 3 6 (default: all)")
    a = ap.parse_args()
    comms = [c for c in LINES if os.path.isdir(os.path.join(a.root, c))]
    dirs = sorted((int(n[1:]), n) for n in os.listdir(a.root) if n.startswith("d") and n[1:].isdigit())
    if not comms and dirs:                        # k-regular sweep (tcns_density): one curve per d
        data = {n: load_all(os.path.join(a.root, n), avg_maps=a.avg_maps, modes={"early_async"},
                            sizes=a.sizes, Ms=a.agents) for _, n in dirs}
        os.makedirs(a.out, exist_ok=True)
        for mp, M in sorted({k for v in data.values() for k in v}):
            for q in a.q:
                runs = [(d, data[n].get((mp, M), {}).get(q, {}).get("early_async")) for d, n in dirs]
                runs = [(d, r) for d, r in runs if r is not None]
                if len(runs) < 2:
                    continue
                cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(runs)))
                lines = {f"d = {d}" + (" (full)" if d >= M - 1 else ""): (r, matplotlib.colors.to_hex(c), d < M - 1)
                         for (d, r), c in zip(runs, cols)}
                path = os.path.join(a.out, f"{mp}_M{M}_q{q:g}_regular.png")
                plot_comm(f"{mp}, M = {M}, regular graphs", lines, path)
                print(f"saved {path}")
        return
    data = {c: load_all(os.path.join(a.root, c), avg_maps=a.avg_maps, modes={LINES[c][0]},
                        sizes=a.sizes, Ms=a.agents) for c in comms}
    keys = sorted({k for c in comms if c != "full" for k in data[c]})   # (map, M) with limited comm
    if not keys:
        raise SystemExit(f"no limited-comm runs under {a.root} ({', '.join(LINES)})")
    os.makedirs(a.out, exist_ok=True)
    for mp, M in keys:
        for q in a.q:
            lines = {}
            for c in comms:
                mode, lab, col, dash = LINES[c]
                runs = data[c].get((mp, M), {}).get(q, {})
                if mode in runs:
                    lines[lab] = (runs[mode], col, dash)
            if len(lines) < 2:
                continue
            path = os.path.join(a.out, f"{mp}_M{M}_q{q:g}_comm.png")
            plot_comm(f"{mp}, M = {M}, q = {q:g}", lines, path)
            print(f"saved {path}  ({', '.join(lines)})")


if __name__ == "__main__":
    main()