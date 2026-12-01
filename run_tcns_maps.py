# run_tcns_maps.py
"""
Overnight sweep over map sizes for ergodic_sim_comms.py (run from MAES/).

  python run_tcns_maps.py --dry-run        # print the plan and the number of runs
  nohup python run_tcns_maps.py > tcns_maps.log 2>&1 &

Per map: 2 starts x 2 team sizes x 3 seeds.
  starts : coloc   = every agent on the map's own start cell ("start" rect in the JSON)
           corners = agents spread round-robin over the 4 corners (nearest free cell if blocked)
  part 1 : full communication (sync), every map
  part 2 : limited communication (ring, star, radius 1; sync + async), maps up to 20x20 only.
           50x50 is skipped there: every agent would hold its own R x R transition matrix
           (200 agents x 2500^2 cells = 10 GB).
Finished runs are skipped on a rerun (the sim resumes from <out>/runs/).
"""
import argparse
import json
import os
import subprocess
import sys
import time

SIM = "test/ergodic_sim_comms.py"
ROOT = "results/TCNS_maps_long"

# size: maps, team sizes, horizon T, fixed epoch lengths, seeds
PLAN = {
    # "5x5":   dict(maps=["v0", "rooms"],    M=[1, 3],    T=10_000_000, fixed=[100, 1000, 10000]),
    # "10x10": dict(maps=["v1", "v3", "v4"], M=[6, 10],   T=10_000_000, fixed=[1000, 10000]),
    # "20x20": dict(maps=["v2", "v3"],       M=[10, 20],  T=10_000_000, fixed=[1000, 10000]),
    "50x50": dict(maps=["v1", "v2", "v3"], M=[200], T=10_000_000,  fixed=[10000, 100000]),
}
SEEDS = 3
COMMS = [("ring", ["--comm", "graph", "--graph", "ring"]),
         ("star", ["--comm", "graph", "--graph", "star"]),
         ("radius1", ["--comm", "radius", "--comm-radius", "5"])]
COMMON = ["--q", "3", "--sigma", "0.5", "--lengthscale", "1.5", "--kvar", "4.0", "--kernel", "matern32"]


def free_cells(cfg):
    W, H = cfg["grid"]["width"], cfg["grid"]["height"]
    blocked = {tuple(c) for c in cfg.get("obstacles", {}).get("cells", [])}
    return [(r, c) for r in range(H) for c in range(W) if (r, c) not in blocked], H, W


def nearest_free(p, free):
    return min(free, key=lambda q: (abs(q[0] - p[0]) + abs(q[1] - p[1]), q))


def starts_for(cfg):
    free, H, W = free_cells(cfg)
    r0, c0 = cfg["start"]["rect"][:2]
    coloc = nearest_free((r0, c0), free)
    corners = [nearest_free(p, free) for p in [(0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)]]
    fmt = lambda pts: ";".join(f"{r},{c}" for r, c in pts)
    return {"coloc": fmt([coloc]), "corners": fmt(corners)}


def jobs():
    out = []
    for size, p in PLAN.items():
        modes_full = ["computed", "early"] + [f"fixed{L}" for L in p["fixed"]]
        modes_comm = ["computed", "computed_async", "early", "early_async"] + [f"fixed{L}" for L in p["fixed"]]
        for v in p["maps"]:
            path = f"configs/simple{size}_static_{v}.json"
            with open(path) as fh:
                st = starts_for(json.load(fh))
            for sname, s in st.items():
                for M in p["M"]:
                    tag = f"{size}{v}-{sname}_M{M}_q3"
                    base = ["--config", path, "--agents", str(M), "--starts", s, "--steps", str(p["T"]),
                            "--seeds", str(SEEDS)] + COMMON
                    out.append((1, f"{ROOT}/full/{tag}", base + ["--modes"] + modes_full))
                    if size != "50x50" and M > 1:
                        for cname, copt in COMMS:
                            out.append((2, f"{ROOT}/{cname}/{tag}", base + copt + ["--modes"] + modes_comm))
    return sorted(out, key=lambda j: j[0])          # all of part 1 first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", type=int, choices=[1, 2], help="run only part 1 (full) or 2 (comm)")
    a = ap.parse_args()
    js = [j for j in jobs() if a.part is None or j[0] == a.part]
    n_runs = sum((len(j[2]) - j[2].index("--modes") - 1) * SEEDS for j in js)
    print(f"{len(js)} folders, {n_runs} runs", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    for i, (part, out, args) in enumerate(js, 1):
        cmd = [sys.executable, SIM] + args + ["--workers", str(a.workers), "--out", out]
        if a.dry_run:
            print(" ".join(cmd))
            continue
        print(f"\n[{i}/{len(js)}] part {part}: {out}  ({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode:
            print(f"FAILED ({r.returncode}): {out}", flush=True)
    if not a.dry_run:
        print(f"\nall done in {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()