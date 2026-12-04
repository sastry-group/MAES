"""Multi-agent ergodic coverage simulator: GP-UCB belief + Metropolis-Hastings epochs.

Grid with no-fly zones, one "mountain" (values near +3) and one "valley" (near -3),
M agents running the degree-based MH chain targeting the epoch belief

    rho_bar_e = (1 - gamma) * softmax(eta * (mu_{e-1} + beta_e * sigma_{e-1})) + gamma / R,

with an exact full GP posterior computed from per-cell counts and sums.
Regret is the full-horizon time average (1/K) sum_k ||rho_hat_k - rho*||_1, where
rho_hat_k is the team-average visitation over steps 1..k.

Epoch-length modes
  fixed    : n_e = --fixed-len for every epoch (outside the theory)
  computed : n_e = ceil(2 M_e / rho_min + Gamma * ell / (2 rho_min^2)) from the
             actual min of rho_bar_e, the exact Gamma, and ell_e
  early    : same cap, but the epoch ends once every cell has M_e pooled visits
  early_async : each agent has its own epoch counter e^m and switches on its own as soon as
                the DATA IT HOLDS since its epoch start (its own observations plus those it
                received) reach (e^m)^alpha in every cell (or its cap is hit). With full
                communication every agent holds the same data, so all switch together and
                early_async is identical to early. Agents desynchronize only with --comm graph /
                radius, where they hold different data.
  computed_async : each agent switches on its own computed cap (only differs from computed
                   when agents have different data, i.e. with --comm graph / radius)
  early_sync  : legacy variant: each agent counts only its OWN visits; all agents switch
                together once every agent has M_e own visits in every cell
  doubling : MAC-DT doubling trick (--comm full only)
  oracle   : baseline with the density KNOWN: every agent runs the MH chain targeting rho* from
             step 1 (no GP, no epochs; one log row). Regret of the best chain from these starts.
  <mode>_fmmc : any mode above with the fastest mixing reversible chain (Boyd, Diaconis, Xiao 2004)
             instead of Metropolis-Hastings, e.g. oracle_fmmc, early_fmmc, early_async_fmmc. One SDP per
             epoch (needs cvxpy, ~10 s on 10x10): cheap for oracle_fmmc (one solve), ~15 min per run for
             early, too slow for fixed100 / doubling. Can sit in the same folder as the MH runs.

Saved per run (<out>/runs/<mode>_<seed>.npz): regret, err, trk at the checkpoints K, the epoch log,
D_u, wall_s (each epoch row also has lam2 = second eigenvalue lambda_r of that epoch's chain,
spectral gap = 1 - lam2, for every mode), and for modes run through the communication loop (--comm graph / radius, and the
*_async modes) also held (M, nK) = each agent's dataset size at K and recv (M, nK) = observations it
received from other agents through K. <out>/epochs.csv = one row per agent epoch.

Communication (--comm)
  full   : one shared GP (default; the modes above behave exactly as before)
  graph  : fixed graph G^c (--graph ring|line|star|two_cliques|lattice|complete|er|rgg).
           Agent m's GP holds its own observations and those of its graph neighbours;
           q^m = |N^c(m) u {m}|, M_e^m = (q^m)^theta_M e^alpha for the per-agent rules (--theta-m)
  radius : proximity. At every step an observation reaches every agent whose cell is within
           --comm-radius cells (Euclidean distance between cell centres) of the observer.
           Only the current observation is shared, never history. --comm-radius 1 = same cell
           or one of the 4 neighbouring cells.
  With graph / radius every agent has its own GP, so all modes run per agent:
    early    : sync; all agents switch when the POOLED team visits reach e^alpha in every cell
    computed : sync; all agents switch at the largest of the agents' caps
    fixed<L> : sync; all agents switch every L steps
    early_async / computed_async : each agent on its own clock, driven by the data it holds

Usage
  python ergodic_sim.py --steps 200000 --seeds 5 --modes computed early --out results
  python ergodic_sim.py --steps 100000000 --seeds 20 --workers 8 --out results_1e8

for st in "0,4;0,4;0,4" "4,4;4,4;4,4"; do
  python test/ergodic_sim.py --config configs/simple5x5_static_v0.json --agents 3 --starts "$st" \
    --sigma 0.5 --steps 100000 --seeds 1 --modes computed early \
    --out "results/v0_M3_${st//[,;]/}"
done
python test/ergodic_sim.py --config configs/simple10x10_static_v3.json --agents 1 --starts 9,0 \
  --sigma 0.5 --steps 1000000000  --seeds 1 --modes computed early --out results/v3_10x10_M1

for L in 1000 10000; do
  python test/ergodic_sim.py --config configs/simple10x10_static_v3.json --agents 1 --starts 9,0 \
    --sigma 0.5 --steps 1000000000 --seeds 1 --modes fixed --fixed-len $L --out results/v3_10x10_M1_fixed$L
done




Each run keeps only a running sum of the per-step error and records the regret at
about --checkpoints log-spaced values of K, so memory stays small at any horizon.
"""
import argparse
import csv
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve


# ---------------------------------------------------------------- environment
def build_grid(n, nofly):
    """Cells of an n x n grid minus no-fly cells; 4-neighbor adjacency."""
    nofly = set(map(tuple, nofly))
    cells = [(i, j) for i in range(n) for j in range(n) if (i, j) not in nofly]
    idx = {c: k for k, c in enumerate(cells)}
    nbrs = []
    for (i, j) in cells:
        nb = [idx[(i + di, j + dj)] for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if (i + di, j + dj) in idx]
        nbrs.append(nb)
    # connectivity check
    seen, stack = {0}, [0]
    while stack:
        for t in nbrs[stack.pop()]:
            if t not in seen:
                seen.add(t)
                stack.append(t)
    if len(seen) != len(cells):
        raise ValueError("no-fly zones disconnect the grid")
    return np.array(cells, float), nbrs


def mountain_valley(coords, mountain, valley, width=1.0, vmax=3.0):
    """Smooth field with one peak and one pit, rescaled to exactly [-vmax, vmax]."""
    d_m = ((coords - np.array(mountain, float)) ** 2).sum(1)
    d_v = ((coords - np.array(valley, float)) ** 2).sum(1)
    g = np.exp(-d_m / (2 * width ** 2)) - np.exp(-d_v / (2 * width ** 2))
    return vmax * (2 * (g - g.min()) / (g.max() - g.min()) - 1)

def field_from_json(path):
    """Grid + phi* from a MAES static config (same rules as env/grid.py):
    base 1.0, each ROI rect [r0:r1, c0:c1] adds its weight, obstacles = no-fly."""
    cfg = json.load(open(path))
    H, W = cfg["grid"]["height"], cfg["grid"]["width"]
    assert H == W, "build_grid assumes a square grid"
    phi = np.ones((H, W))
    for roi in cfg.get("rois", []):
        r0, c0, r1, c1 = roi["shape"]["rect"]
        phi[r0:r1, c0:c1] += roi.get("weight", 1.0)
    nofly = [tuple(c) for c in cfg.get("obstacles", {}).get("cells", [])]
    return H, nofly, phi


def se_kernel(coords, lengthscale, variance):
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    return variance * np.exp(-d2 / (2 * lengthscale ** 2))


def matern32_kernel(coords, lengthscale, variance):
    d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
    s = math.sqrt(3.0) * d / lengthscale
    return variance * (1.0 + s) * np.exp(-s)


# ---------------------------------------------------------------- GP (exact)
class CellGP:
    """Exact GP posterior from per-cell counts and sums (identical to the full-data GP)."""

    def __init__(self, K, sigma):
        self.K, self.s2 = K, sigma ** 2
        self.count = np.zeros(len(K))
        self.total = np.zeros(len(K))

    def observe(self, cells, ys):
        np.add.at(self.count, cells, 1)
        np.add.at(self.total, cells, ys)

    def posterior(self):
        V = np.flatnonzero(self.count)
        if V.size == 0:
            return np.zeros(len(self.K)), np.sqrt(np.diag(self.K))
        Kvv = self.K[np.ix_(V, V)] + np.diag(self.s2 / self.count[V])
        Ksv = self.K[:, V]
        c = cho_factor(Kvv, lower=True)
        mu = Ksv @ cho_solve(c, self.total[V] / self.count[V])
        var = np.diag(self.K) - np.einsum("ij,ji->i", Ksv, cho_solve(c, Ksv.T))
        return mu, np.sqrt(np.maximum(var, 0.0))


# ---------------------------------------------------------------- chain
def mh_kernel(pi, nbrs):
    """Degree-based Metropolis-Hastings kernel targeting pi."""
    R = len(pi)
    P = np.zeros((R, R))
    for r in range(R):
        for t in nbrs[r]:
            P[r, t] = min(1 / len(nbrs[r]), pi[t] / (pi[r] * len(nbrs[t])))
        P[r, r] = 1 - P[r].sum()
    return P


def fmmc_kernel(pi, nbrs):
    """Fastest mixing reversible chain with stationary pi on the grid graph (Boyd, Diaconis, Xiao 2004,
    Sec. 6): minimise the SLEM ||Pi^1/2 P Pi^-1/2 - q q^T||_2, q = sqrt(pi), as an SDP over the symmetric
    edge flows w_ij = pi_i P_ij >= 0 (self-loops take the rest). Needs cvxpy; ~10 s per solve on 10x10 (SCS)."""
    import cvxpy as cp
    import scipy.sparse as sp
    R = len(pi)
    edges = np.array(sorted({(min(i, j), max(i, j)) for i in range(R) for j in nbrs[i]}))
    I, J = edges[:, 0], edges[:, 1]
    m, ar = len(edges), np.arange(len(edges))
    s, q = 1 / np.sqrt(pi), np.sqrt(pi)
    B = sp.csr_matrix((np.ones(2 * m), (np.r_[I, J], np.r_[ar, ar])), shape=(R, m))     # node-edge incidence
    # vec(Pi^-1/2 W Pi^-1/2) = vec(I) + G w   (column-major)
    G = sp.csr_matrix((np.r_[s[I] * s[J], s[I] * s[J], -s[I] ** 2, -s[J] ** 2],
                       (np.r_[I + R * J, J + R * I, I + R * I, J + R * J], np.r_[ar, ar, ar, ar])),
                      shape=(R * R, m))
    w, t = cp.Variable(m, nonneg=True), cp.Variable()
    A = cp.reshape(np.eye(R).flatten(order="F") + G @ w, (R, R), order="F")
    C = (A + A.T) / 2 - np.outer(q, q)
    cp.Problem(cp.Minimize(t), [B @ w <= pi, C << t * np.eye(R), C >> -t * np.eye(R)]).solve(solver="SCS")
    wv = np.maximum(w.value, 0.0)
    P = np.zeros((R, R))
    P[I, J], P[J, I] = wv / pi[I], wv / pi[J]
    np.fill_diagonal(P, np.maximum(1 - P.sum(1), 0.0))
    return P / P.sum(1, keepdims=True)


KERNELS = {"mh": mh_kernel, "fmmc": fmmc_kernel}


def second_eig(P, pi):
    """lambda_r: second-largest eigenvalue of the (reversible) kernel P with stationary pi.
    Spectral gap gamma = 1 - lambda_r."""
    d = np.sqrt(pi)
    S = d[:, None] * P / d[None, :]
    return float(np.sort(np.linalg.eigvalsh((S + S.T) / 2))[-2])


def gamma_constant(P, pi, lam=None):
    """Gamma = (1 + max(0, lambda_r)) / (1 - max(0, lambda_r)), lambda_r second-largest eigenvalue."""
    m = max(0.0, second_eig(P, pi) if lam is None else lam)
    return (1 + m) / (1 - m)


def msll(mu, sd, f, eps=1e-12):
    """Mean standardized log loss vs the noise-free field (as viz/belief_errors.msll)."""
    var = np.maximum(sd ** 2, eps)
    nll = 0.5 * np.log(2 * np.pi * var) + (f - mu) ** 2 / (2 * var)
    bv = max(float(f.var()), eps)
    triv = 0.5 * np.log(2 * np.pi * bv) + (f - f.mean()) ** 2 / (2 * bv)
    return float((nll - triv).mean())


def softmax(x):
    z = np.exp(x - x.max())
    return z / z.sum()



# ---------------------------------------------------------------- compiled inner loop
@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _run_epoch(x, cum, f, sigma, visits, counts, totals, rho_star, rho_bar, cap, steps_left,
               k, cum_err, Kc, reg, err_k, trk_k, ci, early, Me, dbl, n0, nv, last):
    """Advance all agents through one epoch. Returns (k, steps taken, cum_err, ci)."""
    R = cum.shape[0]
    M = x.shape[0]
    ep = np.zeros(R)
    t = 0
    while t < cap and t < steps_left:
        for a in range(M):
            u = np.random.random()
            row = cum[x[a]]
            j = 0
            while j < R - 1 and row[j] < u:      # first j with cum[j] >= u
                j += 1
            x[a] = j
            counts[j] += 1.0
            totals[j] += f[j] + sigma * np.random.standard_normal()
            visits[j] += 1.0
            ep[j] += 1.0
        k += 1
        t += 1
        inv = 1.0 / (M * k)
        s = 0.0
        for r in range(R):
            s += abs(visits[r] * inv - rho_star[r])
        cum_err += s
        if ci < Kc.shape[0] and k == Kc[ci]:
            reg[ci] = cum_err / k
            err_k[ci] = s                          # ||rho_hat_k - rho*||_1 (instantaneous)
            s2 = 0.0
            for r in range(R):
                s2 += abs(visits[r] * inv - rho_bar[r])
            trk_k[ci] = s2                         # ||rho_hat_k - rho_bar_e||_1 (tracking)
            ci += 1
        if early:
            mn = ep[0]
            for r in range(1, R):
                if ep[r] < mn:
                    mn = ep[r]
            if mn >= Me:
                break
        if dbl: #MAC-DT
            hit = False
            for a in range(M):
                j = x[a]
                if last[j] != k:                   # several agents on one cell count once
                    last[j] = k
                    nv[j] += 1.0
                    if nv[j] >= max(2.0 * n0[j], 1.0):
                        hit = True
            if hit:
                break
    return k, t, cum_err, ci


@njit(cache=True)
def _run_agents(x, cum, f, sigma, visits, counts, totals, rho_star, rho_bar, own, t_ep, cap, Me,
                steps_left, k, cum_err, Kc, reg, err_k, trk_k, ci, sync, done):
    """Advance all agents until at least one agent's epoch ends.
    cum: (M,R,R) per-agent kernels; own: (M,R) own visits this epoch; t_ep/cap/Me: (M,).
    sync=True: everyone ends together once every agent met its target (or cap[0] is hit).
    Sets done[a] = True for agents whose epoch ended. Returns (k, steps taken, cum_err, ci)."""
    M, R = own.shape
    t = 0
    while t < steps_left:
        for a in range(M):
            u = np.random.random()
            row = cum[a, x[a]]
            j = 0
            while j < R - 1 and row[j] < u:
                j += 1
            x[a] = j
            counts[j] += 1.0
            totals[j] += f[j] + sigma * np.random.standard_normal()
            visits[j] += 1.0
            own[a, j] += 1.0
            t_ep[a] += 1
        k += 1
        t += 1
        inv = 1.0 / (M * k)
        s = 0.0
        for r in range(R):
            s += abs(visits[r] * inv - rho_star[r])
        cum_err += s
        if ci < Kc.shape[0] and k == Kc[ci]:
            reg[ci] = cum_err / k
            err_k[ci] = s
            s2 = 0.0
            for r in range(R):
                s2 += abs(visits[r] * inv - rho_bar[r])
            trk_k[ci] = s2                         # vs the agents' mean target
            ci += 1
        any_done = False
        n_ok = 0
        for a in range(M):
            mn = own[a, 0]
            for r in range(1, R):
                if own[a, r] < mn:
                    mn = own[a, r]
            ok = mn >= Me[a]
            if ok:
                n_ok += 1
            if not sync and (ok or t_ep[a] >= cap[a]):
                done[a] = True
                any_done = True
        if sync and (n_ok == M or t_ep[0] >= cap[0]):
            for a in range(M):
                done[a] = True
            any_done = True
        if any_done:
            break
    return k, t, cum_err, ci


def _agents_loop(cfg, mode, x, f, nbrs, gp, rho_star, eta, gam, visits, Kc, reg, err_k, trk_k):
    """early_sync / early_async: per-agent targets, epoch counters and kernels; shared GP."""
    R, M = len(f), cfg["agents"]
    steps, alpha, d1, d2 = cfg["steps"], cfg["alpha"], cfg["delta1"], cfg["delta2"]
    sync = mode == "early_sync"
    cum = np.zeros((M, R, R))
    rbar = np.zeros((M, R))
    own = np.zeros((M, R))
    t_ep = np.zeros(M, np.int64)
    cap = np.zeros(M, np.int64)
    Me = np.zeros(M)
    e = np.zeros(M, np.int64)
    k_start = np.zeros(M, np.int64)
    run_acc = np.zeros(M)
    info = [None] * M
    done = np.ones(M, np.bool_)                   # everyone plans at k = 0
    epochs, k, ci, cum_err = [], 0, 0, 0.0

    def plan(agents, k):
        t0 = time.perf_counter()
        mu, sd = gp.posterior()                   # shared data (full communication)
        for a in agents:
            e[a] += 1
            beta = math.sqrt(2 * math.log(R * math.pi ** 2 * e[a] ** 2 / (6 * d1)))
            rb = (1 - gam) * softmax(eta * (mu + beta * sd)) + gam / R
            P = KERNELS[cfg.get("chain", "mh")](rb, nbrs)
            rmin = rb.min()
            lam2 = second_eig(P, rb)
            G = gamma_constant(P, rb, lam2)
            dm = (6 * d2 / (math.pi ** 2 * e[a] ** 2)) ** (1 / M)
            ell = math.log(R / rmin / dm)
            cum[a], rbar[a] = np.cumsum(P, 1), rb
            Me[a] = e[a] ** alpha
            cap[a] = math.ceil(2 * Me[a] / rmin + G * ell / (2 * rmin ** 2))
            own[a] = 0.0
            t_ep[a] = 0
            k_start[a] = k
            run_acc[a] = 0.0
            info[a] = dict(agent=int(a), e=int(e[a]), k_start=int(k), cap=int(cap[a]), Me=float(Me[a]),
                           rho_min=float(rmin), Gamma=float(G), lam2=lam2, ell=float(ell),
                           est_err=float(np.abs(rb - rho_star).sum()),
                           rmse=float(np.sqrt(np.mean((mu - f) ** 2))), msll=msll(mu, sd, f))
        dt = (time.perf_counter() - t0) / len(agents)
        for a in agents:
            info[a]["plan_s"] = dt

    while k < steps:
        idx = np.flatnonzero(done)
        if idx.size:
            plan(idx, k)
            done[:] = False
        t0 = time.perf_counter()
        k, t, cum_err, ci = _run_agents(x, cum, f, cfg["sigma"], visits, gp.count, gp.total, rho_star,
                                         rbar.mean(0), own, t_ep, cap, Me, steps - k, k, cum_err,
                                         Kc, reg, err_k, trk_k, ci, sync, done)
        run_acc += time.perf_counter() - t0
        ended = np.flatnonzero(done) if k < steps else np.arange(M)
        for a in ended:
            epochs.append(dict(info[a], steps=int(t_ep[a]), min_visits=float(own[a].min()),
                               run_s=float(run_acc[a])))
    epochs.sort(key=lambda d: (d["k_start"], d["agent"]))
    return epochs


# ---------------------------------------------------------------- limited communication
COMM_GRAPHS = ("complete", "ring", "line", "star", "two_cliques", "lattice", "er", "rgg", "regular")


def comm_adjacency(kind, M, p=0.3, r=0.5, seed=0, d=2):
    """Undirected adjacency (no self-loops) of a fixed communication graph on M agents."""
    A = np.zeros((M, M), dtype=np.bool_)
    i = np.arange(M)
    if kind == "complete":
        A[:] = True
    elif kind == "ring":
        A[i, (i + 1) % M] = True
        A[(i + 1) % M, i] = True
    elif kind == "line":
        A[i[:-1], i[1:]] = True
    elif kind == "star":                          # agent 0 is the hub
        A[0, 1:] = True
    elif kind == "lattice":                       # near-square 2-D grid of agents, 4-neighbour
        nc = math.ceil(math.sqrt(M))
        for a in range(M):
            if (a + 1) % nc and a + 1 < M:
                A[a, a + 1] = True
            if a + nc < M:
                A[a, a + nc] = True
    elif kind == "two_cliques":                   # two cliques joined by one bridge edge
        h = M // 2
        A[:h, :h] = True
        A[h:, h:] = True
        A[h - 1, h] = True
    elif kind == "er":                            # Erdos-Renyi G(M, p); may be disconnected
        A = np.random.default_rng(seed).random((M, M)) < p
    elif kind == "rgg":                           # random geometric graph, unit square, radius r
        z = np.random.default_rng(seed).random((M, 2))
        A = np.linalg.norm(z[:, None] - z[None], axis=-1) <= r
    elif kind == "regular":                       # circulant: every agent has exactly d neighbours
        if d >= M - 1:
            A[:] = True
        else:
            for o in range(1, d // 2 + 1):        # d//2 nearest on each side of the ring
                A[i, (i + o) % M] = True
                A[(i + o) % M, i] = True
            if d % 2:                             # odd d: also the agent opposite on the ring
                if M % 2:
                    raise ValueError("--graph regular with odd --graph-d needs an even number of agents")
                A[i, (i + M // 2) % M] = True
    else:
        raise ValueError(f"unknown --graph {kind}")
    A = np.triu(A, 1)
    return A | A.T


@njit(cache=True)
def _run_comm(x, cum, f, sigma, visits, cnt, tot, rho_star, rho_bar, own, pooled, t_ep, cap, Me,
              Lfix, steps_left, k, cum_err, Kc, reg, err_k, trk_k, ci, rule, done, A, use_radius,
              r2, cr, cc, ys, recv, dat, held_k, recv_k):
    """Limited communication: cnt/tot (M,R) hold each agent's own GP data; dat (M,R) counts the
    observations each agent has received (own + neighbours') since its epoch started.
    held_k / recv_k (M, nK): at every checkpoint, the size of each agent's dataset (own + received,
    all epochs so far) and the cumulative number of observations it received from other agents.
    rule: 0 early_async, 1 early (sync, pooled), 2 computed (sync), 3 fixed, 4 computed_async,
    5 early_sync. Returns (k, steps taken, cum_err, ci); sets done[a] for agents that switch."""
    M, R = own.shape
    t = 0
    while t < steps_left:
        for a in range(M):
            u = np.random.random()
            row = cum[a, x[a]]
            j = 0
            while j < R - 1 and row[j] < u:
                j += 1
            x[a] = j
            ys[a] = f[j] + sigma * np.random.standard_normal()
            visits[j] += 1.0
            own[a, j] += 1.0
            pooled[j] += 1.0
            t_ep[a] += 1
        for a in range(M):                        # who hears agent a's new observation
            ja = x[a]
            for b in range(M):
                hear = b == a
                if not hear:
                    if use_radius:
                        jb = x[b]
                        dr = cr[ja] - cr[jb]
                        dc = cc[ja] - cc[jb]
                        hear = dr * dr + dc * dc <= r2
                    else:
                        hear = A[a, b]
                if hear:
                    cnt[b, ja] += 1.0
                    tot[b, ja] += ys[a]
                    dat[b, ja] += 1.0
                    if b != a:
                        recv[b] += 1.0
        k += 1
        t += 1
        inv = 1.0 / (M * k)
        s = 0.0
        for r in range(R):
            s += abs(visits[r] * inv - rho_star[r])
        cum_err += s
        if ci < Kc.shape[0] and k == Kc[ci]:
            reg[ci] = cum_err / k
            err_k[ci] = s
            s2 = 0.0
            for r in range(R):
                s2 += abs(visits[r] * inv - rho_bar[r])
            trk_k[ci] = s2
            for a in range(M):
                h = 0.0
                for r in range(R):
                    h += cnt[a, r]
                held_k[a, ci] = h                  # dataset size of agent a at step k
                recv_k[a, ci] = recv[a]            # received from others, steps 1..k
            ci += 1
        any_done = False
        if rule == 0 or rule == 4:                # per-agent clocks
            for a in range(M):
                fin = t_ep[a] >= cap[a]
                if rule == 0 and not fin:
                    fin = dat[a].min() >= Me[a]       # data agent a holds this epoch
                if fin:
                    done[a] = True
                    any_done = True
        else:                                     # one team clock
            if rule == 3:
                fin = t_ep[0] >= Lfix
            else:
                fin = t_ep[0] >= cap.max()
                if not fin and rule == 1:
                    fin = pooled.min() >= Me[0]
                if not fin and rule == 5:
                    fin = True
                    for a in range(M):
                        if own[a].min() < Me[a]:
                            fin = False
                            break
            if fin:
                for a in range(M):
                    done[a] = True
                any_done = True
        if any_done:
            break
    return k, t, cum_err, ci


RULES = {"early_async": 0, "early": 1, "computed": 2, "computed_async": 4, "early_sync": 5}


def _comm_loop(cfg, mode, x, f, coords, nbrs, Kmat, rho_star, eta, gam, visits, Kc, reg, err_k, trk_k,
               held_k, recv_k):
    """All modes under --comm graph / radius: every agent keeps its own GP data."""
    R, M = len(f), cfg["agents"]
    steps, alpha, d1, d2 = cfg["steps"], cfg["alpha"], cfg["delta1"], cfg["delta2"]
    rule = 3 if mode.startswith("fixed") else RULES[mode]
    Lfix = int(mode[5:]) if mode.startswith("fixed") and len(mode) > 5 else cfg["fixed_len"]
    per_agent = rule in (0, 4, 5)
    comm = cfg.get("comm", "full")
    if comm == "radius":
        A, use_radius = np.zeros((M, M), np.bool_), True
        q = np.full(M, np.nan)                   # neighbourhood changes every step
    else:
        kind = "complete" if comm == "full" else cfg["graph"]
        # A = comm_adjacency(kind, M, cfg["graph_p"], cfg["graph_r"], cfg["graph_seed"])
        A = comm_adjacency(kind, M, cfg["graph_p"], cfg["graph_r"], cfg["graph_seed"], cfg.get("graph_d", 2))
        use_radius = False
        q = A.sum(1) + 1.0
    q_theta = np.where(np.isfinite(q), q, 1.0) ** cfg["theta_m"]
    r2 = float(cfg["comm_radius"]) ** 2
    cr, cc = coords[:, 0].astype(float).copy(), coords[:, 1].astype(float).copy()
    cnt, tot = np.zeros((M, R)), np.zeros((M, R))
    gps = []
    for a in range(M):
        g = CellGP(Kmat, cfg["sigma"])
        g.count, g.total = cnt[a], tot[a]        # views: the compiled loop fills them in place
        gps.append(g)
    cum, rbar = np.zeros((M, R, R)), np.zeros((M, R))
    own, pooled, dat = np.zeros((M, R)), np.zeros(R), np.zeros((M, R))
    t_ep, cap = np.zeros(M, np.int64), np.zeros(M, np.int64)
    Me, e = np.zeros(M), np.zeros(M, np.int64)
    ys, recv, recv0 = np.zeros(M), np.zeros(M), np.zeros(M)
    run_acc = np.zeros(M)
    info = [None] * M
    done = np.ones(M, np.bool_)                   # everyone plans at k = 0
    epochs, k, ci, cum_err = [], 0, 0, 0.0

    def plan(agents, k):
        for a in agents:
            t0 = time.perf_counter()
            mu, sd = gps[a].posterior()           # agent a's own data only
            e[a] += 1
            beta = math.sqrt(2 * math.log(R * math.pi ** 2 * e[a] ** 2 / (6 * d1)))
            rb = (1 - gam) * softmax(eta * (mu + beta * sd)) + gam / R
            P = KERNELS[cfg.get("chain", "mh")](rb, nbrs)
            rmin = rb.min()
            Me[a] = (q_theta[a] if per_agent else 1.0) * e[a] ** alpha
            lam2 = second_eig(P, rb)                  # logged for every mode, fixed included
            if rule == 3:
                G, ell, cap[a] = float("nan"), float("nan"), Lfix
            else:
                G = gamma_constant(P, rb, lam2)
                dm = (6 * d2 / (math.pi ** 2 * e[a] ** 2)) ** (1 / M)
                ell = math.log(R / rmin / dm)
                cap[a] = math.ceil(2 * Me[a] / rmin + G * ell / (2 * rmin ** 2))
            cum[a], rbar[a] = np.cumsum(P, 1), rb
            own[a] = 0.0
            dat[a] = 0.0
            t_ep[a] = 0
            run_acc[a] = 0.0
            recv0[a] = recv[a]
            info[a] = dict(agent=int(a), e=int(e[a]), k_start=int(k), cap=int(cap[a]), Me=float(Me[a]),
                           q=float(q[a]), rho_min=float(rmin), Gamma=float(G), lam2=lam2, ell=float(ell),
                           est_err=float(np.abs(rb - rho_star).sum()),
                           rmse=float(np.sqrt(np.mean((mu - f) ** 2))), msll=msll(mu, sd, f),
                           data_frac=float(cnt[a].sum() / (M * k)) if k else float("nan"),
                           plan_s=time.perf_counter() - t0)
        if not per_agent:
            pooled[:] = 0.0

    while k < steps:
        idx = np.flatnonzero(done)
        if idx.size:
            plan(idx, k)
            done[:] = False
        t0 = time.perf_counter()
        k, t, cum_err, ci = _run_comm(x, cum, f, cfg["sigma"], visits, cnt, tot, rho_star, rbar.mean(0),
                                      own, pooled, t_ep, cap, Me, Lfix, steps - k, k, cum_err, Kc, reg,
                                      err_k, trk_k, ci, rule, done, A, use_radius, r2, cr, cc, ys, recv,
                                      dat, held_k, recv_k)
        run_acc += time.perf_counter() - t0
        ended = np.flatnonzero(done) if k < steps else np.arange(M)
        for a in ended:
            epochs.append(dict(info[a], steps=int(t_ep[a]), min_visits=float(dat[a].min()),
                               min_own=float(own[a].min()),
                               received=float(recv[a] - recv0[a]), run_s=float(run_acc[a])))
    epochs.sort(key=lambda d: (d["k_start"], d["agent"]))
    return epochs


# ---------------------------------------------------------------- run
def run(cfg, mode, seed):
    if mode.endswith("_fmmc"):                    # <mode>_fmmc: same rule, fastest mixing chain instead of MH
        cfg, mode = dict(cfg, chain="fmmc"), mode[:-len("_fmmc")]
    rng = np.random.default_rng(seed)
    _seed(seed)                                   # seeds the compiled loop's generator
    # coords, nbrs = build_grid(cfg["n"], cfg["nofly"])
    if cfg.get("config"):                                   # MAES map
        n, nofly, phi = field_from_json(cfg["config"])
        coords, nbrs = build_grid(n, nofly)
        f = np.array([phi[int(i), int(j)] for i, j in coords])
    else:                                                   # original mountain/valley
        coords, nbrs = build_grid(cfg["n"], cfg["nofly"])
        f = mountain_valley(coords, cfg["mountain"], cfg["valley"], cfg["width"])

    R = len(coords)
    # f = mountain_valley(coords, cfg["mountain"], cfg["valley"], cfg["width"])
    eta = math.log(cfg["q"]) / (f.max() - f.min())
    gam = cfg["gamma"]
    rho_star = (1 - gam) * softmax(eta * f) + gam / R
    kfun = matern32_kernel if cfg.get("kernel") == "matern32" else se_kernel
    gp = CellGP(kfun(coords, cfg["lengthscale"], cfg["kvar"]), cfg["sigma"])
    _w = CellGP(gp.K, cfg["sigma"]); _w.count[0] = 1.0; _w.posterior()   # warm-up: the first
    gamma_constant(mh_kernel(np.full(R, 1.0 / R), nbrs), np.full(R, 1.0 / R))  # Cholesky/eig call is slow
    fixed_len = int(mode[5:]) if mode.startswith("fixed") and len(mode) > 5 else cfg["fixed_len"]
    M, steps, alpha = cfg["agents"], cfg["steps"], cfg["alpha"]
    d1, d2 = cfg["delta1"], cfg["delta2"]

    # x = rng.integers(0, R, M).astype(np.int64)   # agent positions
    if cfg.get("starts"):                                   # same starts as MAP_STARTS
        idx = {tuple(map(int, c)): k for k, c in enumerate(coords)}
        st = [idx[tuple(map(int, s.split(",")))] for s in cfg["starts"].split(";")]
        x = np.array([st[a % len(st)] for a in range(M)], dtype=np.int64)
    else:
        x = rng.integers(0, R, M).astype(np.int64)          # original: random starts
    visits = np.zeros(R)                         # team visits, steps 1..k
    Kc = checkpoints(steps, cfg["checkpoints"])  # K values at which regret is recorded
    reg = np.empty(len(Kc))
    err_k = np.full(len(Kc), np.nan)
    trk_k = np.full(len(Kc), np.nan)
    # warm-up: compile / load the cached loop so epoch 1's run_s is not compile time
    _run_epoch(np.zeros(1, np.int64), np.ones((1, 1)), np.zeros(1), 0.0, np.zeros(1), np.zeros(1),
               np.zeros(1), np.zeros(1), np.zeros(1), 0, 0, 0, 0.0, Kc, np.zeros(len(Kc)),
               np.zeros(len(Kc)), np.zeros(len(Kc)), 0, False, 1.0, False, np.zeros(1), np.zeros(1),
               np.zeros(1, np.int64))
    if mode == "oracle":                          # density known: chain targets rho* from step 1, no GP
        P = KERNELS[cfg.get("chain", "mh")](rho_star, nbrs)
        k, t, _, _ = _run_epoch(x, np.cumsum(P, 1), f, cfg["sigma"], visits, gp.count, gp.total,
                                rho_star, rho_star, steps, steps, 0, 0.0, Kc, reg, err_k, trk_k, 0,
                                False, 1.0, False, np.zeros(R), np.zeros(R), np.full(R, -1, np.int64))
        epochs = [dict(e=1, k_start=0, steps=int(t), cap=int(steps), Me=float("nan"),
                       min_visits=float(visits.min()), rho_min=float(rho_star.min()),
                       Gamma=float("nan"), lam2=second_eig(P, rho_star), ell=float("nan"),
                       est_err=0.0, rmse=0.0,
                       msll=float("nan"), plan_s=0.0, run_s=0.0)]
        return dict(regret=reg, err=err_k, trk=trk_k), epochs, float(np.abs(1 / R - rho_star).sum())
    if mode == "doubling" and cfg.get("comm", "full") != "full":
        raise ValueError("--modes doubling is implemented for --comm full only")
    if cfg.get("comm", "full") != "full" or mode in ("computed_async", "early_async"):
        M_ = 1
        _run_comm(np.zeros(M_, np.int64), np.ones((M_, 1, 1)), np.zeros(1), 0.0, np.zeros(1),
                  np.zeros((M_, 1)), np.zeros((M_, 1)), np.zeros(1), np.zeros(1), np.zeros((M_, 1)),
                  np.zeros(1), np.zeros(M_, np.int64), np.ones(M_, np.int64), np.ones(M_), 1, 0, 0, 0.0,
                  Kc, np.zeros(len(Kc)), np.zeros(len(Kc)), np.zeros(len(Kc)), 0, 0,
                  np.zeros(M_, np.bool_), np.zeros((M_, M_), np.bool_), False, 1.0, np.zeros(1),
                  np.zeros(1), np.zeros(M_), np.zeros(M_), np.zeros((M_, 1)),
                  np.zeros((M_, len(Kc))), np.zeros((M_, len(Kc))))
        held_k = np.full((M, len(Kc)), np.nan)
        recv_k = np.full((M, len(Kc)), np.nan)
        epochs = _comm_loop(cfg, mode, x, f, coords, nbrs, gp.K, rho_star, eta, gam, visits, Kc,
                            reg, err_k, trk_k, held_k, recv_k)
        D_u = float(np.abs(1 / R - rho_star).sum())
        return dict(regret=reg, err=err_k, trk=trk_k, held=held_k, recv=recv_k), epochs, D_u
    if mode in ("early_sync", "early_async"):
        _run_agents(np.zeros(1, np.int64), np.ones((1, 1, 1)), np.zeros(1), 0.0, np.zeros(1),
                    np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1, 1)),
                    np.zeros(1, np.int64), np.ones(1, np.int64), np.ones(1), 0, 0, 0.0, Kc,
                    np.zeros(len(Kc)), np.zeros(len(Kc)), np.zeros(len(Kc)), 0, False,
                    np.zeros(1, np.bool_))
        epochs = _agents_loop(cfg, mode, x, f, nbrs, gp, rho_star, eta, gam, visits, Kc,
                              reg, err_k, trk_k)
        D_u = float(np.abs(1 / R - rho_star).sum())
        return dict(regret=reg, err=err_k, trk=trk_k), epochs, D_u
    ci, cum_err = 0, 0.0    
    nv, last = np.zeros(R), np.full(R, -1, np.int64)   # MAC-DT sample counts n_v(t) (doubling mode)                     # running sum of ||rho_hat_k - rho*||_1
    epochs = []
    k, e = 0, 0
    while k < steps:
        e += 1
        t0 = time.perf_counter()
        mu, sd = gp.posterior()
        beta = math.sqrt(2 * math.log(R * math.pi ** 2 * e * e / (6 * d1)))
        rho_bar = (1 - gam) * softmax(eta * (mu + beta * sd)) + gam / R
        P = KERNELS[cfg.get("chain", "mh")](rho_bar, nbrs)
        cum = np.cumsum(P, 1)
        rmin = rho_bar.min()
        Me = e ** alpha
        lam2 = second_eig(P, rho_bar)             # logged for every mode, fixed / doubling included
        if mode.startswith("fixed"):              # constant epoch length, no visitation guarantee
            G, ell = float("nan"), float("nan")
            cap = fixed_len
        elif mode == "doubling":                  # MAC-DT: no cap, the doubling trick ends the epoch
            G, ell = float("nan"), float("nan")
            cap = steps
        else:
            G = gamma_constant(P, rho_bar, lam2)
            dm = (6 * d2 / (math.pi ** 2 * e * e)) ** (1 / M)
            ell = math.log(R / rmin / dm)
            cap = math.ceil(2 * Me / rmin + G * ell / (2 * rmin ** 2))
        t1 = time.perf_counter()
        k0, before, n0 = k, gp.count.copy(), nv.copy() # k0, before = k, gp.count.copy()
        k, t, cum_err, ci = _run_epoch(x, cum, f, cfg["sigma"], visits, gp.count, gp.total, rho_star,
                                        rho_bar, int(cap), steps - k, k, cum_err, Kc, reg, err_k, trk_k,
                                                                                ci, mode == "early", float(Me), mode == "doubling", n0, nv, last)
        t2 = time.perf_counter()
        epochs.append(dict(e=e, k_start=k0, steps=t, cap=int(cap), Me=float(Me),
                           min_visits=float((gp.count - before).min()),
                           rho_min=float(rmin), Gamma=float(G), lam2=lam2, ell=float(ell),
                           est_err=float(np.abs(rho_bar - rho_star).sum()),
                           rmse=float(np.sqrt(np.mean((mu - f) ** 2))), msll=msll(mu, sd, f),
                           plan_s=t1 - t0, run_s=t2 - t1))
    D_u = float(np.abs(1 / R - rho_star).sum())
    return dict(regret=reg, err=err_k, trk=trk_k), epochs, D_u


def checkpoints(steps, n):
    """About n log-spaced integer step counts in [1, steps], always including steps."""
    return np.unique(np.r_[np.round(np.logspace(0, math.log10(steps), n)).astype(np.int64), steps])


def _task(args):
    cfg, mode, seed = args
    t0 = time.time()
    reg, ep, D_u = run(cfg, mode, seed)
    return mode, seed, reg, ep, D_u, time.time() - t0


def last_passage(Kc, regret, eps):
    """First checkpoint K after which regret stays <= eps through the end of the run (None if never).
    Resolution is the checkpoint spacing (about 0.4% of K with 5000 checkpoints over 8 decades)."""
    above = np.flatnonzero(regret > eps)
    if above.size == 0:
        return int(Kc[0])
    return int(Kc[above[-1] + 1]) if above[-1] + 1 < len(regret) else None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--nofly", type=str, default="[[1,3],[2,3],[3,1]]")
    ap.add_argument("--mountain", type=str, default="[0,0]")
    ap.add_argument("--valley", type=str, default="[4,4]")
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--agents", type=int, default=6)
    ap.add_argument("--q", type=float, default=3.0, help="target best/worst visit ratio")
    ap.add_argument("--gamma", type=float, default=0.0, help="uniform mixing weight")
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--lengthscale", type=float, default=1.5)
    ap.add_argument("--kvar", type=float, default=4.0)
    ap.add_argument("--kernel", choices=["se", "matern32"], default="se")
    ap.add_argument("--chain", choices=["mh", "fmmc"], default="mh",
                    help="kernel for modes without the _fmmc suffix (default mh; prefer the suffix)")
    ap.add_argument("--comm", choices=["full", "graph", "radius"], default="full",
                    help="full: one shared GP (default); graph: fixed graph (--graph); "
                         "radius: share each observation with agents within --comm-radius cells")
    ap.add_argument("--graph", choices=COMM_GRAPHS, default="ring")
    ap.add_argument("--graph-p", dest="graph_p", type=float, default=0.3, help="edge prob. for --graph er")
    ap.add_argument("--graph-r", dest="graph_r", type=float, default=0.5, help="radius for --graph rgg")
    ap.add_argument("--graph-seed", dest="graph_seed", type=int, default=0, help="for er / rgg")
    ap.add_argument("--graph-d", dest="graph_d", type=int, default=2,
                    help="neighbours per agent for --graph regular")
    ap.add_argument("--comm-radius", dest="comm_radius", type=float, default=1.0,
                    help="cells (Euclidean, cell centres); 1 = same cell or 4-neighbour")
    ap.add_argument("--theta-m", dest="theta_m", type=float, default=0.0,
                    help="M_e^m = (q^m)^theta_M e^alpha for per-agent rules under --comm graph")
    ap.add_argument("--delta1", type=float, default=0.05)
    ap.add_argument("--delta2", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=200000, help="time steps per agent")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--modes", nargs="+", default=["computed", "early"],
                    help="any of: computed, computed_async, early, early_sync, early_async, fixed, fixed<L>, "
                         "doubling (MAC-DT, --comm full only), oracle (known density, no learning); add the suffix "
                         "_fmmc to any of them for the fastest mixing chain, e.g. oracle_fmmc early_fmmc")
    ap.add_argument("--fixed-len", dest="fixed_len", type=int, default=1000,
                    help="epoch length (steps per agent) for --modes fixed")
    ap.add_argument("--eps", type=float, nargs="+", default=None,
                    help="error targets; default 0.1 * D_u and 0.5 * D_u")
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (one run each)")
    ap.add_argument("--checkpoints", type=int, default=5000, help="log-spaced K values stored per run")
    ap.add_argument("--config", type=str, default=None,
                    help="MAES static JSON; overrides --n/--nofly/--mountain/--valley")
    ap.add_argument("--starts", type=str, default=None,
                    help='start cells "r,c;r,c" (default: random)')   
    a = ap.parse_args()
    cfg = dict(vars(a))
    cfg["nofly"] = json.loads(a.nofly)
    cfg["mountain"] = json.loads(a.mountain)
    cfg["valley"] = json.loads(a.valley)
    os.makedirs(a.out, exist_ok=True)
    comm_info = dict(comm=a.comm)
    if a.comm == "graph":
        # A = comm_adjacency(a.graph, a.agents, a.graph_p, a.graph_r, a.graph_seed)
        A = comm_adjacency(a.graph, a.agents, a.graph_p, a.graph_r, a.graph_seed, a.graph_d)
        L = np.diag(A.sum(1)) - A.astype(float)
        comm_info.update(graph=a.graph, q=(A.sum(1) + 1).tolist(),
                         lam2=float(np.sort(np.linalg.eigvalsh(L))[1]) if a.agents > 1 else 0.0,
                         edges=[[int(i), int(j)] for i, j in zip(*np.nonzero(np.triu(A)))])
    elif a.comm == "radius":
        comm_info.update(comm_radius=a.comm_radius)
    print(f"[comm] {comm_info}", flush=True)

    # each finished run is saved under <out>/runs so an interrupted job resumes where it stopped
    run_dir = os.path.join(a.out, "runs")
    os.makedirs(run_dir, exist_ok=True)

    def run_path(mode, sd):
        return os.path.join(run_dir, f"{mode}_{sd}.npz")

    out = {}
    tasks = []
    for mode in a.modes:
        for sd in range(a.seeds):
            p = run_path(mode, sd)
            if os.path.exists(p):
                z = np.load(p, allow_pickle=True)
                curves = {c: (z[c] if c in z.files else np.full(len(z["regret"]), np.nan))
                          for c in ("regret", "err", "trk")}
                out[(mode, sd)] = (curves, json.loads(str(z["epochs"])))
                D_u = float(z["D_u"])
            else:
                tasks.append((cfg, mode, sd))
    if out:
        print(f"resuming: {len(out)} runs already saved, {len(tasks)} to go", flush=True)

    def record(mode, sd, curves, ep, D, dt):
        out[(mode, sd)] = (curves, ep)
        # np.savez(run_path(mode, sd), **curves, epochs=json.dumps(ep), D_u=D, wall_s=dt)
        np.savez_compressed(run_path(mode, sd), **curves, epochs=json.dumps(ep), D_u=D, wall_s=dt)
        print(f"{mode} seed {sd}: {len(ep)} epochs, final regret {curves['regret'][-1]:.4f} "
              f"({dt / 60:.1f} min; {len(out)}/{len(a.modes) * a.seeds} done, "
              f"{(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)

    t_start = time.time()
    if a.workers > 1 and tasks:
        with Pool(a.workers) as pool:
            for mode, sd, reg, ep, D_u, dt in pool.imap_unordered(_task, tasks):
                record(mode, sd, reg, ep, D_u, dt)
    else:
        for task in tasks:
            mode, sd, reg, ep, D_u, dt = _task(task)
            record(mode, sd, reg, ep, D_u, dt)
    Kc = checkpoints(a.steps, a.checkpoints)
    results = {m: (np.array([out[(m, sd)][0]["regret"] for sd in range(a.seeds)]),
                   [out[(m, sd)][1] for sd in range(a.seeds)]) for m in a.modes}
    eps_list = a.eps or [0.5 * D_u, 0.1 * D_u]

    summary = dict(D_u=D_u, eps=eps_list, comm=comm_info, modes={})
    for mode, (C, logs) in results.items():
        mean = C.mean(0)
        summary["modes"][mode] = dict(
            final_regret=float(mean[-1]),
            K_eps={f"{eps:.4g}": last_passage(Kc, mean, eps) for eps in eps_list},
            epochs_seed0=logs[0])
        np.savez(os.path.join(a.out, f"regret_{mode}.npz"), K=Kc, regret=C,
                 err=np.array([out[(mode, sd)][0]["err"] for sd in range(a.seeds)]),
                 trk=np.array([out[(mode, sd)][0]["trk"] for sd in range(a.seeds)]))
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    # per-agent, per-epoch CSV: n_e = steps, own data = steps, held = steps + received
    with open(os.path.join(a.out, "epochs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "seed", "agent", "e", "k_start", "n_e", "cap", "received", "held",
                    "nbhd", "min_visits", "lam2", "truncated"])
        for (mode, sd), (_, ep) in sorted(out.items()):
            last = {x.get("agent", -1): i for i, x in enumerate(ep)}      # last epoch is cut by the horizon
            for i, x in enumerate(ep):
                g = x.get("agent", -1)
                rec = x.get("received", (a.agents - 1) * x["steps"])
                w.writerow([mode, sd, g, x["e"], x["k_start"], x["steps"], x["cap"], rec,
                            x["steps"] + rec, x.get("q", float("nan")), x["min_visits"],
                            x.get("lam2", float("nan")), int(i == last[g])])
    print(json.dumps({m: {k: v for k, v in d.items() if k != "epochs_seed0"}
                      for m, d in summary["modes"].items()}, indent=2))
    print(f"D_u (uniform baseline) = {D_u:.4f}")
    plot(Kc, results, D_u, eps_list, os.path.join(a.out, "regret.png"))


def plot(Kc, results, D_u, eps_list, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import t as student_t
    colors = {"computed": "#2a78d6", "early": "#eb6834", "fixed": "#1baf7a",
              "fixed100": "#7a3ec2", "fixed1000": "#1baf7a", "fixed10000": "#8a8a85",
              "early_sync": "#b5179e", "early_async": "#0f8b8d", "computed_async": "#7fb0ec",
              "doubling": "#c9a227", "oracle": "#0b0b0b",
              "oracle_fmmc": "#8a8a85"}
    fig, ax = plt.subplots(figsize=(6.5, 4.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for mode, (C, logs) in results.items():
        S = C.shape[0]
        m = C.mean(0)
        c = colors.get(mode, "#1baf7a")
        label = f"fixed epochs ({logs[0][0]['cap']} steps)" if mode.startswith("fixed") else f"{mode} epochs"
        ax.plot(Kc, m, color=c, lw=2, label=label, zorder=2)
        ax.fill_between(Kc, C.min(0), C.max(0), color=c, alpha=0.18, lw=0, zorder=1)   # min-max over seeds
        # epoch switches (seed 0): K at which each new epoch begins, placed on the mean curve
        ep0 = [d for d in logs[0] if d.get("agent", 0) == 0]     # agent 0's epochs for per-agent modes
        starts = np.array([d["k_start"] for d in ep0[1:]], dtype=float) + 1
        starts = starts[starts <= Kc[-1]]
        if len(starts) == 0:
            continue
        if len(starts) > 200:                     # thin to about 200 log-spaced markers
            keep = np.unique(np.searchsorted(starts, np.logspace(0, math.log10(starts[-1]), 200)))
            starts = starts[keep[keep < len(starts)]]
        ys = np.exp(np.interp(np.log(starts), np.log(Kc), np.log(m)))
        ax.scatter(starts, ys, s=18, color=c, linewidth=0, zorder=3)
    ax.axhline(D_u, color="#52514e", lw=1, ls="--")
    ax.text(1.2, D_u * 1.08, "uniform coverage", color="#52514e", fontsize=8)
    for eps in eps_list:
        ax.axhline(eps, color="#9a9994", lw=0.8, ls=":")
        ax.text(1.2, eps * 1.08, f"ε = {eps:.3g}", color="#52514e", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time step K (per agent)", color="#0b0b0b")
    ax.set_ylabel("regret  (1/K) Σ ‖ρ̂ₖ − ρ*‖₁", color="#0b0b0b")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="major", color="#e6e5e0", lw=0.6)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print("saved", path)


if __name__ == "__main__":
    main()