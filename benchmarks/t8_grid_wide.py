"""T8: widen the constant-rule grid beyond the 60 s catch-up wait that won the system_v3 grid (CONST3 sat on
the grid edge). Same protocol as benchmarks/t7_learn.py grid, FIT days only, configs/system_v3.yaml:
all rules on the same 300 FIT-a seeds (9,400,000+) paired with B; the 5 best FIT-a means re-scored on FIT-b
(9,500,000+, n 500); the lowest FIT-b mean is CONST3W. CONST3 itself is in the grid.
Rules (RepegExecutor hooks, constant): chase hold {0, 10 s} x catch-up wait {60, 90, 120, 180 s, until the end}
x deadline extension {10, 30, 60 s} (at most once, as before).

usage: python -I benchmarks/t8_grid_wide.py <workers>
"""
import itertools
import json
import os
import sys
import time

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t7_learn as L  # noqa: E402
from src.agents.scripted_l3 import RepegExecutor  # noqa: E402

assert L.CFG == "configs/system_v3.yaml"
CHASE = (0, 100)
WAIT = (600, 900, 1200, 1800, 3000)
EXTEND = (100, 300, 600)
RULES = list(itertools.product(CHASE, WAIT, EXTEND))
OUT = "results/t8_grid_wide.json"


class Rule(RepegExecutor):
    def __init__(self, env, window, chase, wait, extend):
        self.r = (chase, wait, extend)
        super().__init__(env, window=window)

    def _wait_before_topup(self, t, short, rem):
        return self.r[1]

    def _extend_wait(self, t, short, rem):
        return self.r[2]

    def _hold_before_repeg(self, t, short, rem):
        return self.r[0]


def seed_task(task):
    split, seed, rules = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    b, day = L._episode(w, w["base"], seed)
    out = []
    for r in rules:
        is_r, _ = L._episode(w, Rule(env, w["window"], *r), seed)
        out.append(is_r - b)
    return {"seed": seed, "day": day, "d": out}


def main(workers):
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists")
    t0 = time.time()
    with L._pool(workers) as pool:
        ra = pool.map(seed_task, [("fita", L.SEED["grid"] + i, RULES) for i in range(L.N["grid"])], chunksize=1)
        days = [r["day"] for r in ra]
        fita = [{"rule": list(rule), "mean": float(np.mean([r["d"][k] for r in ra])),
                 "se": L._cluster_se(np.array([r["d"][k] for r in ra]), days)} for k, rule in enumerate(RULES)]
        top = sorted(range(len(RULES)), key=lambda k: fita[k]["mean"])[:5]
        print("FIT-a top:", [(RULES[k], round(fita[k]["mean"], 3)) for k in top], flush=True)
        rb = pool.map(seed_task, [("fitb", L.SEED["fitb"] + i, [RULES[k] for k in top]) for i in range(L.N["fitb"])],
                      chunksize=1)
    days_b = [r["day"] for r in rb]
    fitb = [{"rule": list(RULES[k]), "mean": float(np.mean([r["d"][j] for r in rb])),
             "se": L._cluster_se(np.array([r["d"][j] for r in rb]), days_b)} for j, k in enumerate(top)]
    best = min(fitb, key=lambda x: x["mean"])
    with open(OUT, "w") as fo:
        json.dump({"rules": [list(r) for r in RULES], "fita": fita, "fitb": fitb, "best": best,
                   "seconds": time.time() - t0}, fo, indent=1)
    print("FIT-b:", [(x["rule"], round(x["mean"], 3), round(x["se"], 3)) for x in fitb])
    print("CONST3W =", best)


if __name__ == "__main__":
    main(int(sys.argv[1]))
