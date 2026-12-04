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

from viz.tcns_sim_compare import (draw_tv, draw_cover, bottom_legend, METRICS, ORACLE, IEEE_RC, INSET_BOX, PANEL_H, YLABEL, _inset_windows, agent0,
                                  load_all, per_agent_counts)

# comm folder -> (mode plotted, legend label, colour, dashed?)
LINES = {"full":    ("early",       "full (sync)",      "#eb6834", False),
         "ring":    ("early_async", "ring (async)",     "#2a78d6", True),
         "star":    ("early_async", "star (async)",     "#b5179e", True),
         "radius1": ("early_async", "radius 1 (async)", "#1baf7a", True)}
ORACLE_LABEL = "oracle (known density)"     # taken from full/, drawn dashed black, not in the epochs panel


def plot_comm(name, lines, path, metric="regret"):
    """lines: {label: (data, colour, dashed?)}, data as in tcns_sim_compare.load_all.
    metric: "regret", "err" (||rho_hat_K - rho*||_1), "trk" (||rho_hat_K - rho_bar_e||_1) or "tv"
    (TV between the team's position distribution and rho*)."""
    if metric != "regret":
        lines = {lab: (dict(d, regret=d[metric][np.isfinite(d[metric]).any(axis=1)]), c, dash)   # view;
                 for lab, (d, c, dash) in lines.items()}                  # runs without this metric dropped
        lines = {lab: v for lab, v in lines.items() if len(v[0]["regret"])}
        if not lines:
            print(f"  no '{metric}' in these runs; skipped {os.path.basename(path)}")
            return
    D_u = next(iter(lines.values()))[0]["D_u"]
    runs = {lab: d for lab, (d, _, _) in lines.items()}             # for the zoom-box helper
    with plt.rc_context(IEEE_RC):
        fig, ax = plt.subplots(2, 1, figsize=(3.5, sum(PANEL_H) + 1.3), facecolor="white",
                               gridspec_kw={"height_ratios": PANEL_H})
        a = ax[0]

        def draw(axx, small):
            for lab, (d, c, dash) in lines.items():
                C = d["regret"]
                orc = lab == ORACLE_LABEL
                axx.plot(d["K"], C.mean(0), color=c, lw=(0.9 if small else 1.2) if orc else (1.0 if small else 1.4),
                         ls="--" if dash else "-", label=lab, zorder=5 if orc else 2)
                if len(C) > 1 and not orc:
                    axx.fill_between(d["K"], C.min(0), C.max(0), color=c, alpha=0.15, lw=0, zorder=1)
            draw_tv(axx, not small, metric)
            draw_cover(axx, {lab: d for lab, (d, _, _) in lines.items()}, not small)
            axx.set_xscale("log"); axx.set_yscale("log")

        draw(a, False)
        a.set_xlabel(r"time step $K$ (per agent)")
        a.set_ylabel(YLABEL[metric])
        # a.set_ylabel(r"$R_K = \frac{1}{K}{\sum}_{k=1}^{K}\|\hat\rho_k-\rho^*\|_1$")
        for nm, k0, k1, y0, y1 in _inset_windows(runs, D_u, metric):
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
        lines = {k: v for k, v in lines.items() if k != ORACLE_LABEL}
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
        bot = bottom_legend(fig, a)
        fig.tight_layout(rect=(0, bot, 1, 1))
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)

def plot_belief_comm(name, lines, path):
    """Belief error at every refit of agent 0 (seed 0), one line per comm setting, held until the next
    refit: ||rho_bar_e - rho*||_1 (est_err), RMSE and MSLL of the GP. Same lines/colours as plot_comm."""
    keys = (("est_err", r"belief error $\|\bar\rho_e-\rho^*\|_1$", True), ("rmse", "RMSE", True),
            ("msll", "MSLL", None))
    with plt.rc_context(IEEE_RC):
        fig, ax = plt.subplots(3, 1, figsize=(3.5, 5.6), sharex=True, facecolor="white")
        for lab, (d, c, dash) in lines.items():
            if lab == ORACLE_LABEL:
                continue
            ep = agent0(d["epochs"][0])
            if not ep:
                continue
            x = np.r_[[max(r["k_start"], 1) for r in ep], ep[-1]["k_start"] + ep[-1]["steps"]]
            for a, (k, _, _) in zip(ax, keys):
                if k in ep[0]:
                    y = np.array([r[k] for r in ep], float)
                    a.step(x, np.r_[y, y[-1]], where="post", color=c, ls="--" if dash else "-", lw=1.2,
                           label=lab)
        for a, (k, yl, logy) in zip(ax, keys):
            a.set_ylabel(yl); a.set_xscale("log")
            if logy:
                a.set_yscale("log")
            elif logy is None and a.lines:
                ys = np.concatenate([l.get_ydata() for l in a.lines if len(l.get_ydata()) > 1] or [np.zeros(1)])
                if np.nanmax(np.abs(ys)) > 1:
                    a.set_yscale("symlog", linthresh=1.0)   # MSLL can be negative
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            a.grid(True, which="major", color="#e6e5e0", lw=0.4)
            if not a.lines:
                a.text(0.5, 0.5, f"no '{k}' in these runs", ha="center", va="center",
                       transform=a.transAxes, color="#52514e")
        ax[2].axhline(0, color="#52514e", lw=0.6, ls="--")
        ax[2].set_xlabel(r"time step $K$ (per agent)")
        ax[0].legend(frameon=False, loc="upper right", handlelength=2.2)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)


def plot_comm_all(name, lines, path):
    """<path>: regret (as before); <path>_err / _trk: ergodic-error versions; <path>_belief: belief error."""
    root, ext = os.path.splitext(path)
    plot_comm(name, lines, path)
    for metric in METRICS:
        plot_comm(name, lines, f"{root}_{metric}{ext}", metric=metric)
    plot_belief_comm(name, lines, f"{root}_belief{ext}")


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
    if dirs:                                      # k-regular sweep: d1/ d2/ ... folders, one curve per d
        data = {n: load_all(os.path.join(a.root, n), avg_maps=a.avg_maps, modes={"early_async"},
                            sizes=a.sizes, Ms=a.agents) for _, n in dirs}
        os.makedirs(a.out, exist_ok=True)
        for mp, M in sorted({k for v in data.values() for k in v}):
            for q in a.q:
                runs = [(d, data[n].get((mp, M), {}).get(q, {}).get("early_async")) for d, n in dirs]
                runs = [(d, r) for d, r in runs if r is not None]
                if len(runs) < 2:
                    continue
                cols = plt.cm.viridis(np.linspace(0.0, 0.7, len(runs)))
                lines = {f"d = {d}" + (" (full)" if d >= M - 1 else ""): (r, matplotlib.colors.to_hex(c), d < M - 1)
                         for (d, r), c in zip(runs, cols)}
                path = os.path.join(a.out, f"{mp}_M{M}_q{q:g}_regular.png")
                plot_comm_all(f"{mp}, M = {M}, regular graphs", lines, path)
                print(f"saved {path}")
        if not comms:
            return
    data = {c: load_all(os.path.join(a.root, c), avg_maps=a.avg_maps,
                        modes={LINES[c][0]} | ({ORACLE} if c == "full" else set()),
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
            orc = data.get("full", {}).get((mp, M), {}).get(q, {}).get(ORACLE)
            if orc is not None:
                lines[ORACLE_LABEL] = (orc, "#0b0b0b", True)
            path = os.path.join(a.out, f"{mp}_M{M}_q{q:g}_comm.png")
            plot_comm_all(f"{mp}, M = {M}, q = {q:g}", lines, path)
            print(f"saved {path}  ({', '.join(lines)})")


if __name__ == "__main__":
    main()