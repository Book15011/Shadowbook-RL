"""T1: TWAP vs the system under order latency (docs/REVIEW_PLAN.md, "T1 latency").
  A  TWAP (TWAPPolicy, bare env)
  B  neutral L2 (1.0, 0.5) + scripted re-peg L3
Both arms get the same latency. Configs fixed in advance: latency d in {0, 1, 2, 5} ticks (0 / 100 / 200 /
500 ms) x impact {off, I1 (results/impact_calib.json, all fills, depletion)}. Paired seeds, one env per
worker, settings switched before each reset.
Pass rule (val, fixed before any run): the edge survives latency if B - A < 0 by more than 2 day-clustered
SE at BOTH d = 1 and d = 2 with impact off. Everything else is reported as robustness.
usage: python -I latency_bench.py <split: tune|val> <n> <workers> <out.json>
"""
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

H, LB = 3000, 10
CALIB = "results/impact_calib.json"
SEED0 = {"val": 5_000_000, "tune": 8_200_000}
TUNE_DAYS = ("2025-06-01", "2025-07-15")
DELAYS = (0, 1, 2, 5)
_W, _A = {}, {}


def configs():
    c = json.load(open(CALIB))
    i1 = {"y": float(c["Y_main"]), "count": "all", "depletion_half_life_s": float(c["tau_r_s"])}
    out = {}
    for d in DELAYS:
        out[f"L{d}"] = {"latency": d, "impact": None}
        out[f"L{d}i"] = {"latency": d, "impact": i1}
    return out


def _setup():
    if _W:
        return _W
    from src.data.split import load_split
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config("configs/system_v1.yaml")
    if _A["split"] == "val":
        d = load_split("val")
        dr = (d[0].isoformat(), d[-1].isoformat())
    else:
        dr = TUNE_DAYS
    _W.update(fw=make_system_env(cfg, dr, H, LB, None, cache_days=1), cfgs=configs())
    return _W


def _stats(env, is_bps):
    q = env.qty_total
    f = env._episode_fills
    maker = sum(x["qty"] for x in f if x.get("is_maker")) / q
    forced = sum(x["qty"] for x in f if x.get("forced")) / q
    st = dict(env._latency_stats)
    return {"is": float(is_bps), "maker": maker, "forced": forced, "taker": 1.0 - maker - forced,
            "marketable_on_arrival": float(st.get("marketable_on_arrival_qty", 0.0)) / q,
            "replace_rejected": int(st.get("replace_rejected", 0)), "dropped": int(st.get("dropped_at_horizon", 0))}


def run_seed(seed):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    from src.envs.market_impact import parse_impact
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    out = {"seed": seed}
    for name, c in w["cfgs"].items():
        env.impact_params = parse_impact(c["impact"])
        env.latency_ticks = c["latency"]
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        res = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)
        a = _stats(env, res["is_result"].is_total_bps)
        out["day"] = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
        fw.reset(seed=seed)
        ex = fw.l3_model
        ex.reset()
        while True:
            _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
            if term or trunc:
                break
        b = _stats(env, info["implementation_shortfall"].is_total_bps)
        b.update(repeg=ex.n_repeg, topup=ex.n_topup)
        out[name] = {"A": a, "B": b}
    env.latency_ticks, env.impact_params = 0, None
    return out


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def main(split, n, workers, out):
    from scipy import stats
    _A["split"] = split
    t0 = time.time()
    seeds = [SEED0[split] + i for i in range(n)]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(run_seed, seeds, chunksize=1)
    cf = configs()
    json.dump({"rows": rows, "split": split, "configs": cf}, open(out, "w"))
    days = np.array([r["day"] for r in rows])
    print(f"[{split}] n={n} on {len(set(days))} days")
    g = lambda c, arm, f="is": np.array([r[c][arm][f] for r in rows])
    res = {}
    for c in cf:
        d = g(c, "B") - g(c, "A")
        cse = _cluster_se(d, days)
        res[c] = (d.mean(), cse)
        print(f"  {c:<4} A IS {g(c, 'A').mean():6.3f} maker {g(c, 'A', 'maker').mean():.2f} mktbl {g(c, 'A', 'marketable_on_arrival').mean():.3f} | "
              f"B IS {g(c, 'B').mean():6.3f} maker {g(c, 'B', 'maker').mean():.2f} mktbl {g(c, 'B', 'marketable_on_arrival').mean():.3f} "
              f"rej {g(c, 'B', 'replace_rejected').mean():.2f} repeg {g(c, 'B', 'repeg').mean():5.1f} | "
              f"B-A {d.mean():+.3f} (day SE {cse:.3f}, {d.mean() / cse:+.1f} SE) t p {stats.ttest_rel(g(c, 'B'), g(c, 'A')).pvalue:.1e}")
    ok = all(res[c][0] < -2 * res[c][1] for c in ("L1", "L2"))
    print(f"  PASS RULE (L1 and L2, impact off; decisive on val only): "
          f"{'EDGE SURVIVES LATENCY' if ok else 'EDGE DOES NOT SURVIVE'}")
    rec = {"val": "results/impact_val500.json", "tune": "results/impact_tune300.json"}[split]
    if os.path.exists(rec):
        old = {r["seed"]: r for r in json.load(open(rec))["rows"]}
        for arm in ("A", "B"):
            for c, oc in (("L0", "I0"), ("L0i", "I1")):
                m = sum(abs(r[c][arm]["is"] - old[r["seed"]][oc][arm]["is"]) > 1e-9 for r in rows if r["seed"] in old)
                print(f"  identity {c} vs recorded {oc}, arm {arm}: {m} mismatches (TWAP may differ since R-020)")
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
