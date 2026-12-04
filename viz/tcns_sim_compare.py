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
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"computed": "#2a78d6", "computed_async": "#7fb0ec", "early": "#eb6834", "early_async": "#0f8b8d",
          "early_sync": "#b5179e", "fixed100": "#7a3ec2",
          "fixed1000": "#1baf7a", "fixed10000": "#8a8a85", "doubling": "#c9a227", "oracle": "#0b0b0b",
          "oracle_fmmc": "#8a8a85"}
def _col(mode):
    """<mode>_fmmc gets the colour of <mode>; drawn dashed (see _ls)."""
    return COLORS.get(mode, COLORS.get(mode[:-5] if mode.endswith("_fmmc") else mode, "#52514e"))


def _ls(mode):
    return "--" if mode.endswith("_fmmc") or mode == "oracle" else "-"


STYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
MAXA = 6        # per-agent marker shapes only up to this many agents; above it, one dot per mode
BG = "#fcfcfb"
ORACLE = "oracle"                     # known-density baseline: dashed black reference line, no epochs
FOLDER = re.compile(r"(?P<map>.+)_M(?P<M>\d+)_q(?P<q>[\d.]+)$")
YLABEL = {"regret": r"$R_K = \frac{1}{K}{\sum}_{k=1}^{K}\|\hat\rho_k-\rho^*\|_1$",
          "err": r"ergodic error $\|\hat\rho_K-\rho^*\|_1$",
          "trk": r"tracking error $\|\hat\rho_K-\bar\rho_e\|_1$",
          "tv": r"TV$(\pi_K,\rho^*)$, team position distribution"}
METRICS = ("err", "trk", "tv")          # extra figures next to the regret one
SKIP = {"computed_fmmc", "oracle_fmmc", "early_fmmc"}     # modes left out of every plot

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


def _ergodic_curves(K, reg, err, trk):
    """(err, trk) of one run at the checkpoints K.
    err = ||rho_hat_K - rho*||_1, trk = ||rho_hat_K - rho_bar_e||_1 (tracking / ergodic-mixing error).
    Runs saved before err was logged: err = average error over each checkpoint interval, d(K R_K)/dK;
    trk stays NaN there (the plots skip it)."""
    n = len(K)
    trk = np.full(n, np.nan) if trk is None else np.asarray(trk, float)[:n]
    if err is not None and np.isfinite(err).any():
        return np.asarray(err, float)[:n], trk
    Kf = np.asarray(K, float)
    return np.diff(Kf * reg, prepend=0.0) / np.diff(Kf, prepend=0.0), trk


def load_folder(folder, modes=None):
    """{mode: dict(K, regret (S, nK), err (S, nK), trk (S, nK), epochs [seed][epoch], D_u, wall_s [S])}"""
    out = {}
    for f in glob.glob(os.path.join(folder, "runs", "*.npz")):
        mode, seed = os.path.basename(f)[:-4].rsplit("_", 1)
        if (modes and mode not in modes) or mode in SKIP:
            continue
        z = np.load(f, allow_pickle=True)
        d = out.setdefault(mode, dict(seeds={}, raw={}, D_u=float(z["D_u"])))
        d["seeds"][int(seed)] = (z["regret"], json.loads(str(z["epochs"])),
                                 float(z["wall_s"]) if "wall_s" in z.files else np.nan)
        d["raw"][int(seed)] = (z["err"] if "err" in z.files else None,
                               z["trk"] if "trk" in z.files else None)
        d.setdefault("tv_raw", {})[int(seed)] = z["tv"] if "tv" in z.files else None
        d.setdefault("cover_raw", {})[int(seed)] = float(z["cover"]) if "cover" in z.files else np.nan
    for mode in list(out):
        rf = os.path.join(folder, f"regret_{mode}.npz")
        if not os.path.exists(rf):              # still running: regret_<mode>.npz is written at the end
            print(f"  {os.path.basename(folder)}: {mode} not finished (no regret_{mode}.npz); skipped")
            del out[mode]
    for mode, d in out.items():
        K = np.load(os.path.join(folder, f"regret_{mode}.npz"))["K"]
        order = sorted(d["seeds"])
        seeds = [d["seeds"][s] for s in order]
        n = min(len(r) for r, _, _ in seeds)
        ec = [_ergodic_curves(K[:n], d["seeds"][s][0][:n], *d["raw"][s]) for s in order]
        tv = [d["tv_raw"][s] for s in order]
        d.update(K=K[:n], regret=np.array([r[:n] for r, _, _ in seeds]),
                 err=np.array([c[0] for c in ec]), trk=np.array([c[1] for c in ec]),
                 tv=np.array([np.full(n, np.nan) if v is None else np.asarray(v, float)[:n] for v in tv]),
                 cover=np.array([d["cover_raw"][s] for s in order]),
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
                     err=np.vstack([t["err"][:, :n], d["err"][:, :n]]),
                     trk=np.vstack([t["trk"][:, :n], d["trk"][:, :n]]),
                     tv=np.vstack([t["tv"][:, :n], d["tv"][:, :n]]), cover=np.r_[t["cover"], d["cover"]],
                     epochs=t["epochs"] + d["epochs"], wall_s=np.r_[t["wall_s"], d["wall_s"]],
                     starts=t["starts"] + d["starts"], maps=t["maps"] + d["maps"],
                     D_us=t["D_us"] + d["D_us"])
            t["D_u"] = float(np.mean(t["D_us"]))
    return data


# ---------------------------------------------------------------- per-epoch helpers
EPS_FRAC = (0.5, 0.1)
# TV thresholds drawn on the regret / err / trk plots. TV = 1/2 L1, so the line sits at y = 2 * TV.
# TV = eps: about eps of the time in the wrong cells, i.e. each cell within about +-2*eps of its share.
TV_LINES = (0.25, 0.05, 0.01)


def draw_tv(axx, label, metric="regret"):
    """TV thresholds; on L1 metrics (regret, err, trk) the line sits at 2 TV, on the TV plot at TV."""
    f = 1.0 if metric == "tv" else 2.0
    for i, tv in enumerate(TV_LINES):
        axx.axhline(f * tv, color="#9a9994", lw=0.6, ls=":", zorder=0,
                    label="TV thresholds (±2·TV per cell)" if label and i == 0 else None)
        if label:
            axx.text(0.005, f * tv / 1.06, f"TV {tv:g}", transform=axx.get_yaxis_transform(),
                     color="#52514e", fontsize=6, va="top", zorder=20,
                     bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))


def draw_cover(axx, runs, label):
    """Vertical line at the median step at which every cell had been visited at least once."""
    c = np.concatenate([np.atleast_1d(d.get("cover", [])) for d in runs.values()]) if runs else np.array([])
    c = c[np.isfinite(c) & (c > 0)]
    if len(c):
        axx.axvline(np.median(c), color="#52514e", lw=0.7, ls="-.", zorder=0,
                    label="all cells visited once" if label else None)


def bottom_legend(fig, ax, n_rows_hint=None):
    """Legend of ax under the whole figure; returns the bottom margin (figure fraction) it needs."""
    h, l = ax.get_legend_handles_labels()
    if not h:
        return 0.0
    ncol = 2
    rows = -(-len(h) // ncol)
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, handlelength=1.8,
               fontsize=6, columnspacing=1.0)
    return (0.16 * rows + 0.08) / fig.get_figheight()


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
INSET_BOX = {"early": [0.14, 0.09, 0.26, 0.16],      # bottom left, under the curves
             "mid":   [0.46, 0.09, 0.26, 0.16],      # bottom middle
             "end":   [0.14, 0.30, 0.26, 0.16]}      # above "early" (off by default)
INSET_TV = {"early": 0.25, "mid": 0.05, "end": 0.01}   # each zoom box is centred where early crosses this TV line
INSETS = {"early": None, "mid": None, "end": None}    # zoom window (Kmin, Kmax[, ymin, ymax]); None = automatic
SHOW_INSETS = ("early", "mid")        # which zoom boxes to draw (--insets): any of "early", "mid", "end"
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


def _inset_windows(runs, D_u, metric="regret"):
    """[(name, k0, k1, y0, y1)] for the two zoom boxes, centred on where the curves cross the two TV
    lines: mid = TV_LINES[0] (0.05), end = TV_LINES[1] (0.01); half a decade either side, clipped to
    the run. Crossing of the reference curve (early, else the first learning mode); if it never reaches
    a line, that box shows the end of the run. y fits the two closest curves in the window."""
    K = next(iter(runs.values()))["K"]
    f = 1.0 if metric == "tv" else 2.0                    # TV line height in this metric's units

    learners = [m for m in runs if not m.startswith(ORACLE)]
    ref = "early" if "early" in runs else (learners[0] if learners else next(iter(runs)))

    def crossing(level):
        """first K at which the reference curve (early if present) is at or below the line"""
        d = runs[ref]
        hit = np.flatnonzero(np.nanmean(d["regret"], 0) <= level)
        return d["K"][hit[0]] if len(hit) else None

    auto = {}
    for name, tv in INSET_TV.items():
        kc = crossing(f * tv)
        auto[name] = ((max(kc / 10 ** 0.5, K[0]), min(kc * 10 ** 0.5, K[-1])) if kc is not None
                      else (K[-1] / 3, K[-1]))
    out = []
    for name in INSET_TV:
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


def plot_regret(name, runs, path, M=1,metric="regret"):
    """IEEE-style figure, two square panels: regret vs K (two zoom insets) and epochs per agent.
    Saved as .png (300 dpi) and .pdf.
    Regret: seed mean, band = min-max over runs (starts x seeds); markers = epoch switches (seed 0,
    agent 0). Epochs: one dot per mode = mean over runs of the agents' average epoch count;
    line = min-max over runs."""
    if metric != "regret":
        runs = {m: dict(d, regret=d[metric][np.isfinite(d[metric]).any(axis=1)])      # view; runs without
                for m, d in runs.items()}                                              # this metric dropped
        runs = {m: d for m, d in runs.items() if len(d["regret"])}
        if not runs:
            print(f"  no '{metric}' in these runs; skipped {os.path.basename(path)}")
            return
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
                d, c = runs[mode], _col(mode)
                C = d["regret"]
                orc = mode.startswith(ORACLE)
                axx.plot(d["K"], C.mean(0), color=c, lw=(0.9 if small else 1.2) if orc else (1.0 if small else 1.4),
                         ls=_ls(mode), label={"oracle": "oracle (known density)", "oracle_fmmc": "oracle, fastest mixing chain"}.get(
                             mode, mode.replace("_fmmc", " (FMMC)")),
                         zorder=5 if orc else 2)
                if len(C) > 1 and not orc:
                    axx.fill_between(d["K"], C.min(0), C.max(0), color=c, alpha=0.18, lw=0, zorder=1)
            for i, mode in enumerate(modes):             # epoch switches, seed 0, agent 0
                if mode.startswith(ORACLE):
                    continue
                d, c = runs[mode], _col(mode)
                ks, ys = switch_markers(d["epochs"][0], d["K"], d["regret"].mean(0), keep=40, agent=0)
                axx.scatter(ks, ys, s=6 if small else 9, color=c, edgecolor="white", linewidth=0.3,
                            zorder=4 + i)
            draw_tv(axx, not small, metric)
            draw_cover(axx, runs, not small)
            axx.set_xscale("log"); axx.set_yscale("log")

        draw(a, False)
        a.set_xlabel(r"time step $K$ (per agent)")
        a.set_ylabel(YLABEL[metric])
        if LAYOUT == "h":
            a.set_box_aspect(1)
        if metric == "tv":
            lo = min(np.nanmin(d["regret"].mean(0)) for m, d in runs.items() if not m.startswith(ORACLE)) \
                if any(not m.startswith(ORACLE) for m in runs) else 1e-3
            a.set_ylim(max(min(lo / 2, min(TV_LINES) / 3), 1e-4), 1.3)
        for nm, k0, k1, y0, y1 in _inset_windows(runs, D_u, metric):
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
        modes = [m for m in modes if not m.startswith(ORACLE)]
        for i, mode in enumerate(modes):
            c = _col(mode)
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
        bot = bottom_legend(fig, a)
        fig.tight_layout(rect=(0, bot, 1, 1))
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)


def plot_epochs(name, runs, path, M=1):
    """One column per adaptive mode (fixed and oracle modes skipped), seed 0 of the first run;
    each agent's last epoch (cut by the horizon) is dropped.
      top   : epoch length n_e of every agent at every epoch (one marker per agent)
      middle: variance of n_e across agents at each epoch (async / limited comm only)
      bottom: observations per step in each epoch: total held (own + received) and received from others"""
    def table(mode):
        df = pd.DataFrame(runs[mode]["epochs"][0]).rename(columns={"steps": "n_e"})
        if "agent" not in df:
            df["agent"] = -1
        return df[df.e < df.groupby("agent")["e"].transform("max")]          # drop the cut last epoch

    modes = [m for m in _order(runs) if not m.startswith(("fixed", "computed")) and not m.startswith(ORACLE)]
    tables = {m: table(m) for m in modes}
    skipped = [m for m in modes if tables[m].empty]
    modes = [m for m in modes if not tables[m].empty]
    if skipped:
        print(f"  epochs figure: no complete epoch before the horizon for {', '.join(skipped)}; left out")
    if not modes:
        return
    with plt.rc_context(IEEE_RC):
        fig, ax = plt.subplots(3, len(modes), figsize=(2.3 * len(modes) + 0.4, 5.4), sharex="col",
                               squeeze=False, facecolor="white")
        for j, mode in enumerate(modes):
            c = _col(mode)
            df = tables[mode]
            ags = sorted(df.agent.unique())
            top, mid, bot = ax[0, j], ax[1, j], ax[2, j]
            for i, (a, g) in enumerate(df.groupby("agent")):
                mk = MARKERS[i % len(MARKERS)]
                lab = "team (all agents switch together)" if a == -1 else f"agent {a}"
                top.scatter(g.e, g.n_e, s=7, marker=mk, color=c if i == 0 else "white", edgecolor=c,
                            linewidth=0.6, label=lab if len(ags) <= MAXA else None, zorder=3 - 0.1 * i)
                if "received" in g and g["received"].notna().any():
                    held = (g.n_e + g.received) / g.n_e
                    bot.plot(g.e, held, color=c, lw=0.9, alpha=0.9, marker=mk, ms=2.5,
                             label="total (own + received)" if i == 0 else None)
                    bot.plot(g.e, g.received / g.n_e, color=c, lw=0.9, ls="--", alpha=0.9,
                             label="received from others" if i == 0 else None)
            top.set_yscale("log")
            top.set_title(mode.replace("_fmmc", " (FMMC)"), fontsize=7.5)
            if len(ags) > 1:
                v = df.pivot_table(index="e", columns="agent", values="n_e").std(axis=1).dropna()
                v = v[v > 0]
                mid.scatter(v.index, v.values, s=7, color=c, zorder=3)
                mid.set_yscale("log")
                if len(v):
                    mid.text(0.03, 0.97, f"max std {v.max():.2g} steps (e = {v.idxmax()})",
                             transform=mid.transAxes, fontsize=5.5, va="top", color="#52514e")
            else:
                mid.text(0.5, 0.5, "one team clock:\nno spread across agents", ha="center", va="center",
                         transform=mid.transAxes, color="#52514e", fontsize=7)
                mid.set_yticks([])
            if not bot.lines:
                bot.axhline(M, color=c, lw=0.9)
                bot.text(0.5, 0.45, f"full communication:\n{M} observations per step", ha="center",
                         va="center", transform=bot.transAxes, color="#52514e", fontsize=7)
            bot.axhline(1, color="#9a9994", lw=0.6, ls=":")
            bot.set_ylim(0, M + 1.2)
            bot.set_xlabel("epoch $e$")
            for x in (top, mid, bot):
                for sp in ("top", "right"):
                    x.spines[sp].set_visible(False)
                x.grid(True, which="major", color="#e6e5e0", lw=0.4)
            if len(ags) > 1:
                top.legend(frameon=False, fontsize=6, markerscale=1.4, loc="upper left")

        ax[0, 0].set_ylabel("epoch length $n_e$")
        ax[1, 0].set_ylabel("std of $n_e$ across\nagents [steps]")
        ax[2, 0].set_ylabel("observations per step")
        g = "#52514e"
        fig.legend([plt.Line2D([], [], color=g, marker="o", ms=2.5, lw=0.9),
                    plt.Line2D([], [], color=g, ls="--", lw=0.9), plt.Line2D([], [], color=g, ls=":", lw=0.6)],
                   ["total held (own + received)", "received from others", "own (1 per step)"],
                   loc="lower center", ncol=3, frameon=False, fontsize=6.5)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
        plt.close(fig)


def plot_belief(name, by_q, path):
    keys = (("rmse", "RMSE (mu vs phi*)"), ("msll", "MSLL (> 0 = overconfident)"),
            ("est_err", "L1 (estimation)"))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), facecolor=BG)
    for j, q in enumerate(sorted(by_q)):
        for mode in [m for m in _order(by_q[q]) if not m.startswith(ORACLE)]:
            ep, c = agent0(by_q[q][mode]["epochs"][0]), _col(mode)
            idx = thin(len(ep))
            x = np.r_[[max(ep[i]["k_start"], 1) for i in idx], epoch_end(ep)[-1]]
            for a, (k, _) in zip(ax, keys):
                if k in ep[0]:
                    y = np.array([ep[i][k] for i in idx])
                    # the belief is held for the whole epoch -> step, not a line between refits
                    a.step(x, np.r_[y, y[-1]], where="post", color=c, lw=1.5, ls=STYLES[j],
                           label=mode if j == 0 else None)
                    a.plot(x[:-1], y, ls="none", marker="o", ms=3, color=c)   # refit times
    for a, (k, lab) in zip(ax, keys):
        a.set_xlabel("time step K (per agent)"); a.set_ylabel(lab); _style(a)
        a.set_xscale("log")
        if k == "msll":
            ys = np.concatenate([l.get_ydata() for l in a.lines if len(l.get_ydata()) > 1] or [np.zeros(1)])
            if np.nanmax(np.abs(ys)) > 1:
                a.set_yscale("symlog", linthresh=1.0)   # MSLL can be negative
        elif a.lines:
            a.set_yscale("log")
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
    ap.add_argument("--insets", nargs="*", choices=list(INSET_TV), default=["early", "mid"],
                    help="zoom boxes to draw, e.g. '--insets early mid end'; '--insets' alone: none")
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
            for metric in METRICS:
                plot_regret(f"{name}, q = {q:g}", by_q[q],
                            os.path.join(a.out, f"{mp}_M{M}_q{q:g}_{metric}.png"), M=M, metric=metric)   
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
                    cover_median=float(np.nanmedian(d["cover"])) if np.isfinite(d["cover"]).any() else np.nan,
                    **{f"K_TV{tv:g}_{m}": k_eps(d["K"], np.nanmean(d[m], 0) / (1 if m == "tv" else 2), tv)
                       if np.isfinite(d[m]).any() else np.nan
                       for tv in TV_LINES for m in ("regret", "err", "tv")}))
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