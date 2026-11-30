"""T3 (next-step proposal): where does the system's edge over TWAP come from? EXPLORATORY.
No new trading runs: re-creates each benchmark episode with env.reset(seed) only (same env and seeds as
benchmarks/impact_bench.py and benchmarks/system_bench.py), measures its conditions, and splits the
already-recorded paired difference B - A (system - TWAP) by them.

Conditions per episode:
  day_sigma   the day's volatility (market_impact.day_sigma on the whole day)
  win_vol     realised volatility inside the 5-min episode window (std of 1 s mid returns, bps)
  drift_adv   side * (mid at end - mid at start) in bps; > 0 = price ran away from us (adverse)
  size_mult   order quantity / touch size on the side we take, at the start
  side        buy / sell
Tune (43 days, n = 300) is primary; val (18 days, n = 500) is secondary. Terciles within each split.
Day-clustered bootstrap SE. Nothing here selects or changes a policy.
usage: python -I t3_regime.py <workers> <out.json>
"""
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.getcwd())
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

H, LB = 3000, 10
TUNE_DAYS = ("2025-06-01", "2025-07-15")
L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
_W, _A = {}, {}


def _env():
    if "env" in _W:
        return _W["env"]
    from src.data.split import load_split
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config("configs/system_v1.yaml")
    if _A["split"] == "val":
        d = load_split("val")
        dr = (d[0].isoformat(), d[-1].isoformat())
    else:
        dr = TUNE_DAYS
    _W["env"] = make_system_env(cfg, dr, H, LB, None, cache_days=1).unwrapped
    return _W["env"]


def one(seed):
    env = _env()
    env.impact_params = None
    env.reset(seed=seed)
    t = env._ticks
    s0 = env._episode_start
    s1 = min(s0 + H, len(t) - 1)
    mid = np.array([t[i].mid_price for i in range(s0, s1 + 1, 10)])     # ~1 s grid
    r = np.diff(np.log(mid)) * 1e4
    tk = t[s0]
    touch = float(tk.ask_sizes[0] if env.side > 0 else tk.bid_sizes[0])
    day = dt.datetime.fromtimestamp(tk.ts / 1000, dt.timezone.utc).date().isoformat()
    return {"seed": seed, "day": day, "side": int(env.side), "win_vol": float(r.std()),
            "drift_adv": float(env.side * (mid[-1] / mid[0] - 1) * 1e4),
            "size_mult": float(env.qty_total / touch) if touch > 0 else float("nan")}


def day_sig(day):
    from pathlib import Path
    from src.data.l2_numeric_format import read_day
    from src.envs.market_impact import day_sigma
    d = read_day(Path(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst"))
    return day, day_sigma(d["ts"], d["mid_price"])


def cluster_se(x, days, n=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: x[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n)]))


def run_split(split, rows, workers):
    _A["split"] = split
    _W.clear()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=40) as pool:
        feats = pool.map(one, [r["seed"] for r in rows], chunksize=4)
        days = sorted({f["day"] for f in feats})
        sig = dict(pool.map(day_sig, days))
    bad = sum(f["day"] != r["day"] for f, r in zip(feats, rows))
    for f in feats:
        f["day_sigma"] = sig[f["day"]]
    return feats, bad


def report(split, feats, diffs):
    days = np.array([f["day"] for f in feats])
    out = {}
    print(f"\n[{split}] n={len(feats)} on {len(set(days))} days (exploratory)")
    for label, d in diffs.items():
        print(f"  {label}: overall B-A {d.mean():+.3f} (day SE {cluster_se(d, days):.3f})")
        out[label] = {}
        for key in ("day_sigma", "win_vol", "drift_adv", "size_mult", "side"):
            v = np.array([f[key] for f in feats], dtype=float)
            if key == "side":
                groups = [("sell", v < 0), ("buy", v > 0)]
            else:
                q1, q2 = np.nanpercentile(v, [100 / 3, 200 / 3])
                groups = [(f"low (<{q1:.2f})", v <= q1), (f"mid", (v > q1) & (v <= q2)), (f"high (>{q2:.2f})", v > q2)]
            line, res = f"    {key:<9}", []
            for g, m in groups:
                se = cluster_se(d[m], days[m]) if len(set(days[m])) > 1 else float("nan")
                res.append({"group": g, "n": int(m.sum()), "days": len(set(days[m])), "mean": float(d[m].mean()), "se": se})
                line += f" | {g}: {d[m].mean():+.2f} ({se:.2f}) n={int(m.sum())}"
            out[label][key] = res
            print(line)
    return out


def main(workers, out):
    tune = json.load(open("results/impact_tune300.json"))["rows"]
    val = json.load(open("results/impact_val500.json"))["rows"]
    res = {}
    for split, rows in (("tune", tune), ("val", val)):
        feats, bad = run_split(split, rows, workers)
        print(f"[{split}] day mismatches vs recorded results: {bad}")
        diffs = {c: np.array([r[c]["B"]["is"] - r[c]["A"]["is"] for r in rows]) for c in ("I0", "I1")}
        res[split] = {"feats": feats, "groups": report(split, feats, diffs), "day_mismatch": bad}
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
