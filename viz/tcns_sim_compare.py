# viz/tcns_sim_compare.py
"""
Offline comparison of ergodic_sim.py sweeps (one folder per <map>_M<M>_q<q>).

Per (map, M, q), default q = 3 only (--q 3 10 for more):
  <map>_M<M>_q<q>_regret.png  regret vs K | total epochs per mode | total planning time per mode
  <map>_M<M>_belief.png       RMSE | MSLL | est_err ||rho_bar - rho*||_1, per epoch vs K
Plus summary.csv (one row per map, M, q, mode).

Regret: seed mean, band = min-max over seeds. Totals: seed mean. Belief: seed 0.
Colour = mode. Planning time = GP posterior + MH build + cap, summed over epochs.

Usage (from MAES/):
  python -m viz.tcns_sim_compare results/TCNS_sim_5x5_v --out results/TCNS_sim_5x5_v/compare
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"computed": "#2a78d6", "computed_async": "#7fb0ec", "early": "#eb6834", "early_async": "#0f8b8d",
          "early_sync": "#b5179e", "fixed100": "#7a3ec2",
          "fixed1000": "#1baf7a", "fixed10000": "#8a8a85"}
STYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
MAXA = 6        # per-agent marker shapes only up to this many agents; above it, one dot per mode
BG = "#fcfcfb"
FOLDER = re.compile(r"(?P<map>.+)_M(?P<M>\d+)_q(?P<q>[\d.]+)$")


def _style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="major", color="#e6e5e0", lw=0.6)


def _order(modes):
    return [m for m in COLORS if m in modes] + sorted(m for m in modes if m not in COLORS)


# ---------------------------------------------------------------- load
def comm_label(folder):
    """Communication setting of one run folder, read from its summary.json (older runs: full)."""
    try:
        with open(os.path.join(folder, "summary.json")) as fh:
            c = json.load(fh).get("comm", {"comm": "full"})
    except (OSError, ValueError):
        c = {"comm": "full"}
    if c.get("comm") == "graph":
        return f"comm: {c.get('graph')} graph"
    if c.get("comm") == "radius":
        r = c.get("comm_radius", 1)
        return f"comm: radius {r:g} cell{'s' if r != 1 else ''}"
    return "comm: full"


def load_folder(folder, modes=None):
    """{mode: dict(K, regret (S, nK), epochs [seed][epoch], D_u, wall_s [S])}"""
    out = {}
    for f in glob.glob(os.path.join(folder, "runs", "*.npz")):
        mode, seed = os.path.basename(f)[:-4].rsplit("_", 1)
        if modes and mode not in modes:
            continue
        z = np.load(f, allow_pickle=True)
        d = out.setdefault(mode, dict(seeds={}, D_u=float(z["D_u"])))
        d["seeds"][int(seed)] = (z["regret"], json.loads(str(z["epochs"])),
                                 float(z["wall_s"]) if "wall_s" in z.files else np.nan)
    for mode, d in out.items():
        K = np.load(os.path.join(folder, f"regret_{mode}.npz"))["K"]
        seeds = [d["seeds"][s] for s in sorted(d["seeds"])]
        n = min(len(r) for r, _, _ in seeds)
        d.update(K=K[:n], regret=np.array([r[:n] for r, _, _ in seeds]),
                 epochs=[e for _, e, _ in seeds], wall_s=np.array([w for _, _, w in seeds]),
                 comm=comm_label(folder))
    return out


START = re.compile(r"^(?P<base>.+)-(?P<start>[^-]+)$")      # e.g. 10x10v1-corners


SIZE = re.compile(r"^(?P<size>\d+x\d+)")                       # e.g. 10x10v1 -> 10x10

def load_all(root, per_start=False, avg_maps=False, modes=None, sizes=None, Ms=None):

    data = {}
    for folder in sorted(glob.glob(os.path.join(root, "*"))):
        m = FOLDER.match(os.path.basename(folder))
        if not (m and os.path.isdir(os.path.join(folder, "runs"))):
            continue
        if sizes and not any(m["map"].startswith(s + "v") or m["map"].startswith(s + "-")
                             for s in sizes):
            continue
        if Ms and int(m["M"]) not in Ms:
            continue
        mp, st = m["map"], None
        sm = START.match(mp)
        if sm and not per_start:
            mp, st = sm["base"], sm["start"]
        ver = mp
        if avg_maps:
            mp = SIZE.match(mp)["size"]
        tgt = data.setdefault((mp, int(m["M"])), {}).setdefault(float(m["q"]), {})
        for mode, d in load_folder(folder, modes).items():
            d["starts"] = [st] if st else []
            d["maps"] = [ver]
            d["D_us"] = [d["D_u"]] * len(d["regret"])
            if mode not in tgt:
                tgt[mode] = d
                continue
            t = tgt[mode]                        # pool this start's seeds into the same mode
            n = min(t["regret"].shape[1], d["regret"].shape[1])
            t.update(K=t["K"][:n], regret=np.vstack([t["regret"][:, :n], d["regret"][:, :n]]),
                     epochs=t["epochs"] + d["epochs"], wall_s=np.r_[t["wall_s"], d["wall_s"]],
                     starts=t["starts"] + d["starts"], maps=t["maps"] + d["maps"],
                     D_us=t["D_us"] + d["D_us"])
            t["D_u"] = float(np.mean(t["D_us"]))
    return data


# ---------------------------------------------------------------- per-epoch helpers
EPS_FRAC = (0.5, 0.1)


def k_eps(K, r, eps):
    """First K after which r stays <= eps (last passage, as in ergodic_sim.py); nan if never."""
    above = np.flatnonzero(r > eps)
    if not len(above):
        return float(K[0])
    return float(K[above[-1] + 1]) if above[-1] + 1 < len(K) else float("nan")


def agent0(ep):
    """Per-agent modes (early_sync / early_async) log one row per agent epoch: keep agent 0."""
    return [x for x in ep if x.get("agent", 0) == 0]


def n_epochs(ep):
    """Epochs per agent (sync modes log one row per team epoch)."""
    n_agents = len({x.get("agent", 0) for x in ep})
    return len(ep) / n_agents


def per_agent_plan(ep):
    """Planning time of each agent in one run. Sync modes: one shared refit per epoch, which every
    agent would compute itself, so each agent's time is the team epoch's plan_s summed."""
    ags = sorted({x.get("agent", 0) for x in ep})
    return [sum(x["plan_s"] for x in ep if x.get("agent", 0) == a) for a in ags]


def per_agent_counts(ep):
    """Number of epochs of each agent in one run (async logs one row per agent epoch)."""
    ags = sorted({x.get("agent", 0) for x in ep})
    return [sum(1 for x in ep if x.get("agent", 0) == a) for a in ags]


def switch_markers(ep, K, m, keep=200, agent=0):
    """(K, regret) of one agent's epoch switches (seed 0), placed on the mean curve; thinned log-spaced."""
    rows = [d for d in ep if d.get("agent", 0) == agent]
    starts = np.array([d["k_start"] for d in rows[1:]], dtype=float) + 1
    starts = starts[starts <= K[-1]]
    if len(starts) > keep:
        idx = np.unique(np.searchsorted(starts, np.logspace(0, np.log10(starts[-1]), keep)))
        starts = starts[idx[idx < len(starts)]]
    return starts, np.exp(np.interp(np.log(starts), np.log(K), np.log(m)))


def epoch_end(ep):
    return np.array([x["k_start"] + x["steps"] for x in ep])


def epoch_x(ep):
    return np.maximum([x["k_start"] for x in ep], 1)


def thin(n, keep=300):
    """Indices of about `keep` evenly spaced epochs (fixed100 has 1e5 epochs)."""
    if n <= keep:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, keep).round().astype(int))


# ---------------------------------------------------------------- plots
def _fmt_s(t):
    return f"{t * 1e3:.1f} ms" if t < 0.01 else f"{t * 1e3:.0f} ms" if t < 1 else f"{t:.1f} s"


IEEE_RC = {"font.family": "serif",
           "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIX Two Text", "DejaVu Serif"],
           "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
           "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
           "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4}
# ---- regret figure layout: edit here --------------------------------------------------------------
# Zoom boxes. Box = [x0, y0, width, height] in fractions of the regret panel (0,0 = bottom left).
INSET_BOX = {"mid": [0.12, 0.44, 0.30, 0.17],
             "end": [0.12, 0.10, 0.30, 0.17]}
INSETS = {"mid": None, "end": None}   # zoom window (Kmin, Kmax[, ymin, ymax]); None = automatic
SHOW_INSETS = ("mid", "end")          # which zoom boxes to draw (--insets)
PANEL_H = (2.6, 1.3)                  # panel heights [in]: regret, epochs (vertical layout, 3.5 in wide)
LAYOUT = "v"        # "v": regret above epochs (one IEEE column); "h": side by side (--layout)


def _closest_pair(runs, k0, k1):
    """The two modes whose mean curves are closest in [k0, k1]: early (or the first mode) and its
    nearest neighbour. Returns their names, or every mode if fewer than two have data there."""
    means = {}
    for m, d in runs.items():
        w = (d["K"] >= k0) & (d["K"] <= k1)
        if w.any():
            means[m] = np.log(d["regret"].mean(0)[w]).mean()
    if len(means) < 2:
        return list(means)
    ref = "early" if "early" in means else next(iter(means))
    other = min((m for m in means if m != ref), key=lambda m: abs(means[m] - means[ref]))
    return [ref, other]


def _inset_windows(runs, D_u):
    """[(name, k0, k1, y0, y1)] for the two zoom boxes. end: last decade of the run. mid: the decade
    after early (or the first mode) drops below uniform coverage. y fits the two closest curves."""
    K = next(iter(runs.values()))["K"]
    ref = runs.get("early", next(iter(runs.values())))
    below = np.flatnonzero(ref["regret"].mean(0) < D_u)
    kc = ref["K"][below[0]] if len(below) else 10 ** (np.log10(K[-1]) / 2)
    # auto = {"mid": (kc, min(10 * kc, K[-1] / 10)), "end": (K[-1] / 10, K[-1])}
    auto = {"mid": (kc / 10 * 2, 3 * kc *2, D_u / 1.5, D_u * 1.5),
            "end": (K[-1] / 3, K[-1])}      # end block: from K_final/3 to K_final
    out = []
    for name in ("mid", "end"):
        if name not in SHOW_INSETS:
            continue
        win = INSETS[name] or auto[name]
        k0, k1 = win[:2]
        if k1 <= k0:
            continue
        if len(win) == 4:                                 # y range given by the user
            out.append((name, k0, k1, win[2], win[3]))
            continue
        lo, hi = np.inf, 0.0
        for m in _closest_pair(runs, k0, k1):
            d = runs[m]
            w = (d["K"] >= k0) & (d["K"] <= k1)
            lo, hi = min(lo, d["regret"][:, w].min()), max(hi, d["regret"][:, w].max())
        
        if np.isfinite(lo):
            out.append((name, k0, k1, lo / 1.05, hi * 1.05))
    return out


def plot_regret(name, runs, path, M=1):
    """IEEE-style figure, two square panels: regret vs K (two zoom insets) and epochs per agent.
    Saved as .png (300 dpi) and .pdf.
    Regret: seed mean, band = min-max over runs (starts x seeds); markers = epoch switches (seed 0,
    agent 0). Epochs: one dot per mode = mean over runs of the agents' average epoch count;
    line = min-max over runs."""
    modes = _order(runs)
    D_u = next(iter(runs.values()))["D_u"]
    with plt.rc_context(IEEE_RC):
        if LAYOUT == "h":
            fig, ax = plt.subplots(1, 2, figsize=(7.16, 4.8), facecolor="white")
        else:
            fig, ax = plt.subplots(2, 1, figsize=(3.5, sum(PANEL_H) + 1.3), facecolor="white",
                                   gridspec_kw={"height_ratios": PANEL_H})
        a = ax[0]

        def draw(axx, small):
            for mode in modes:
                d, c = runs[mode], COLORS.get(mode, "#52514e")
                C = d["regret"]
                axx.plot(d["K"], C.mean(0), color=c, lw=1.0 if small else 1.4, label=mode, zorder=2)
                if len(C) > 1:
                    axx.fill_between(d["K"], C.min(0), C.max(0), color=c, alpha=0.18, lw=0, zorder=1)
            for i, mode in enumerate(modes):             # epoch switches, seed 0, agent 0
                d, c = runs[mode], COLORS.get(mode, "#52514e")
                ks, ys = switch_markers(d["epochs"][0], d["K"], d["regret"].mean(0), keep=40, agent=0)
                axx.scatter(ks, ys, s=6 if small else 9, color=c, edgecolor="white", linewidth=0.3,
                            zorder=4 + i)
            axx.axhline(D_u, color="#52514e", lw=0.8, ls="--")
            for f in EPS_FRAC:
                axx.axhline(f * D_u, color="#9a9994", lw=0.6, ls=":")
            axx.set_xscale("log"); axx.set_yscale("log")

        draw(a, False)
        tr = a.get_yaxis_transform()                     # x in axes units, y in data units
        lab = dict(transform=tr, color="#52514e", fontsize=6.5, va="bottom", zorder=20,
                   bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
        # a.text(0.47, D_u * 1.05, "uniform coverage", **lab)
        a.text(0.75, D_u * 1.05, r"uniform coverage $\mathcal{D}_u$", **lab)
        for f in EPS_FRAC:
            a.text(0.47, f * D_u * 1.05, rf"$\varepsilon = {f:g}\,\mathcal{{D}}_u$", **lab) ## 0.02 for the beggingin of the plot
        a.set_xlabel(r"time step $K$ (per agent)")
        a.set_ylabel(r"$R_K = \frac{1}{K}{\sum}_{k=1}^{K}\|\hat\rho_k-\rho^*\|_1$")
        a.legend(frameon=False, loc="upper right", handlelength=1.6)
        if LAYOUT == "h":
            a.set_box_aspect(1)
        for nm, k0, k1, y0, y1 in _inset_windows(runs, D_u):
            axin = a.inset_axes(INSET_BOX[nm])
            draw(axin, True)
            axin.set_xlim(k0, k1); axin.set_ylim(y0, y1)
            axin.tick_params(labelsize=5.5, length=2, which="both")
            axin.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axin.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axin.set_facecolor("white")
            a.indicate_inset_zoom(axin, edgecolor="#52514e", lw=0.6)

        # epochs per agent: average over agents, then mean over runs (starts x seeds)
        b = ax[1]
        allv = []
        for i, mode in enumerate(modes):
            c = COLORS.get(mode, "#52514e")
            v = np.array([np.mean(per_agent_counts(e)) for e in runs[mode]["epochs"]], float)
            b.vlines(i, v.min(), v.max(), color=c, lw=0.8, zorder=2)
            b.scatter(i, v.mean(), s=18, color=c, edgecolor="white", linewidth=0.4, zorder=3)
            b.text(i, v.max() * 1.35, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=6.5,
                   color="#52514e")
            allv += [v.min(), v.max()]
        b.set_yscale("log")
        b.set_ylim(min(allv) / 3, max(allv) * 6)
        b.set_xticks(range(len(modes)), modes, rotation=25)
        b.set_xlim(-0.6, len(modes) - 0.4)
        b.set_ylabel("Number of epochs")
        if LAYOUT == "h":
            b.set_box_aspect(1)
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


def plot_epochs(name, runs, path, M=1):
    """Adaptive modes only (fixed epochs are constant). Seed 0.
    left : epoch length n_e vs epoch number e (async: one marker shape per agent)
    right: desynchronization = (latest - earliest start of epoch e across agents) / mean length of epoch e"""
    modes = [m for m in _order(runs) if not m.startswith("fixed")]
    if not modes:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), facecolor=BG)
    for mode in modes:
        ep, c = runs[mode]["epochs"][0], COLORS.get(mode, "#52514e")
        ags = sorted({x.get("agent", 0) for x in ep})
        rows = {a: [x for x in ep if x.get("agent", 0) == a][:-1] for a in ags}  # drop last (cut at K)
        for j, a in enumerate(ags[:MAXA]):
            e = np.array([x["e"] for x in rows[a]])
            n = np.array([x["steps"] for x in rows[a]])
            ax[0].plot(e, n, color=c, lw=1, alpha=0.5 if len(ags) > 1 else 1.0, zorder=1,
                       label=mode if j == 0 else None)
            idx = thin(len(e), 25)
            ax[0].scatter(e[idx], n[idx], s=20, marker=MARKERS[j % len(MARKERS)],
                          color="white" if j else c, edgecolor=c if j else "white",
                          linewidth=1.1 if j else 0.6, zorder=2)
        if len(ags) > 1:                                    # async: spread of start times
            ne = min(len(r) for r in rows.values())
            starts = np.array([[r[i]["k_start"] for i in range(ne)] for r in rows.values()])
            lens = np.array([[r[i]["steps"] for i in range(ne)] for r in rows.values()])
            spread = (starts.max(0) - starts.min(0)) / lens.mean(0)
            ax[1].plot(np.arange(1, ne + 1), spread, color=c, lw=1.8, marker="o", ms=3, label=mode)
        else:                                               # sync: everyone switches together
            ax[1].axhline(0, color=c, lw=1.8, label=f"{mode} (all agents switch together)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("epoch e"); ax[0].set_ylabel("epoch length n_e [steps per agent]")
    ax[1].set_xlabel("epoch e")
    ax[1].set_ylabel("start-time spread across agents / epoch length")
    for a in ax:
        _style(a); a.legend(frameon=False, fontsize=8)
    if M > 1:
        ax[0].text(0.02, 0.98, "async: one shape per agent (as in the regret figure)", va="top",
                   transform=ax[0].transAxes, fontsize=7, color="#52514e")
    fig.suptitle(name + " — epoch lengths and desynchronization (seed 0)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_belief(name, by_q, path):
    keys = (("rmse", "RMSE (mu vs phi*)"), ("msll", "MSLL (> 0 = overconfident)"),
            ("est_err", "L1 (estimation)"))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), facecolor=BG)
    for j, q in enumerate(sorted(by_q)):
        for mode in _order(by_q[q]):
            ep, c = agent0(by_q[q][mode]["epochs"][0]), COLORS.get(mode, "#52514e")
            idx = thin(len(ep))
            x = np.r_[[ep[i]["k_start"] for i in idx], epoch_end(ep)[-1]]
            for a, (k, _) in zip(ax, keys):
                if k in ep[0]:
                    y = np.array([ep[i][k] for i in idx])
                    # the belief is held for the whole epoch -> step, not a line between refits
                    a.step(x, np.r_[y, y[-1]], where="post", color=c, lw=1.5, ls=STYLES[j],
                           label=mode if j == 0 else None)
                    a.plot(x[:-1], y, ls="none", marker="o", ms=3, color=c)   # refit times
    for a, (k, lab) in zip(ax, keys):
        a.set_xlabel("time step K (per agent)"); a.set_ylabel(lab); _style(a)       # linear axes
        if not a.lines:
            a.text(0.5, 0.5, f"no '{k}' in these runs\n(rerun with the patched ergodic_sim.py)",
                   ha="center", va="center", transform=a.transAxes, color="#52514e")
    ax[1].axhline(0, color="#52514e", lw=0.8, ls="--")
    ax[0].legend(frameon=False, fontsize=8)
    if len(by_q) > 1:
        ax[2].legend([plt.Line2D([], [], color="#52514e", ls=STYLES[j]) for j in range(len(by_q))],
                     [f"q = {q:g}" for q in sorted(by_q)], frameon=False, fontsize=8)
    # fig.suptitle(name, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder holding <map>_M<M>_q<q>/ subfolders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=float, nargs="+", default=[3.0], help="q values to plot")
    ap.add_argument("--inset-mid", dest="inset_mid", type=float, nargs="+",
                    metavar="KMIN KMAX [YMIN YMAX]",
                    help="zoom window of the upper box (default: the decade after early drops below "
                         "uniform coverage; y fit to the two closest curves)")
    ap.add_argument("--inset-end", dest="inset_end", type=float, nargs="+",
                    metavar="KMIN KMAX [YMIN YMAX]",
                    help="zoom window of the lower box (default: last decade of the run)")
    ap.add_argument("--insets", nargs="*", choices=["mid", "end"], default=["mid", "end"],
                    help="zoom boxes to draw; '--insets end' keeps only the end one, '--insets' none")
    ap.add_argument("--layout", choices=["v", "h"], default="v",
                    help="v: regret above epochs (one IEEE column); h: side by side (two columns)")
    ap.add_argument("--avg-maps", action="store_true",
                    help="one figure per grid size and M")
    ap.add_argument("--per-start", action="store_true",
                    help="one figure per starting point instead of averaging over starts")
    a = ap.parse_args()
    global LAYOUT, SHOW_INSETS
    for nm, w in (("mid", a.inset_mid), ("end", a.inset_end)):
        if w and len(w) not in (2, 4):
            ap.error(f"--inset-{nm} takes KMIN KMAX or KMIN KMAX YMIN YMAX")
        INSETS[nm] = tuple(w) if w else None
    SHOW_INSETS = tuple(a.insets)
    LAYOUT = a.layout
    data = {k: {q: v for q, v in by_q.items() if q in a.q}
            for k, by_q in load_all(a.root, a.per_start, a.avg_maps).items()}
    data = {k: v for k, v in data.items() if v}
    if not data:
        raise SystemExit(f"no <map>_M<M>_q<q>/runs folders under {a.root}")
    os.makedirs(a.out, exist_ok=True)

    rows = []
    for (mp, M), by_q in sorted(data.items()):
        first = next(iter(next(iter(by_q.values())).values()))
        cl, sts = first["comm"], set(first.get("starts", []))
        maps = sorted(set(first.get("maps", [])))
        avg = (["maps"] if len(maps) > 1 else []) + (["starting locations"] if len(sts) > 1 else [])
        name = f"{mp}, M = {M}, {cl}" + (", avg over " + " and ".join(avg) if avg else "")
        for q in sorted(by_q):
            plot_regret(f"{name}, q = {q:g}", by_q[q], os.path.join(a.out, f"{mp}_M{M}_q{q:g}_regret.png"), M=M)
            plot_epochs(f"{name},q = {q:g}", by_q[q], os.path.join(a.out, f"{mp}_M{M}_q{q:g}_epochs.png"), M=M)
        plot_belief(name, by_q, os.path.join(a.out, f"{mp}_M{M}_belief.png"))
        for q in sorted(by_q):
            for mode in _order(by_q[q]):
                d = by_q[q][mode]
                fin = d["regret"][:, -1]
                last = agent0(d["epochs"][0])[-1]
                rows.append(dict(
                    map=mp, M=M, q=q, mode=mode, seeds=len(fin),
                    regret_mean=fin.mean(), regret_min=fin.min(), regret_max=fin.max(),
                    D_u=d["D_u"], epochs=np.mean([n_epochs(e) for e in d["epochs"]]),
                    plan_s=np.mean([sum(x["plan_s"] for x in e) for e in d["epochs"]]),
                    run_s=np.mean([sum(x["run_s"] for x in e) for e in d["epochs"]]),
                    wall_s=np.nanmean(d["wall_s"]),
                    rmse_last=last.get("rmse", np.nan), msll_last=last.get("msll", np.nan),
                    est_err_last=last["est_err"],
                    **{f"K_eps{f:g}": k_eps(d["K"], d["regret"].mean(0), f * d["D_u"]) for f in EPS_FRAC}))
        print(f"plotted {name}")

    path = os.path.join(a.out, "summary.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{'map':>8} {'M':>2} {'q':>4} {'mode':>11} {'regret':>8} {'epochs':>8} {'plan_s':>8}")
    for r in rows:
        print(f"{r['map']:>8} {r['M']:>2} {r['q']:>4g} {r['mode']:>11} "
              f"{r['regret_mean']:8.4f} {r['epochs']:8.0f} {r['plan_s']:8.2f}")
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()