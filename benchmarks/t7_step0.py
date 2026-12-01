"""T7 step 0: adopt W20 (configs/system_v2.yaml) as the system default (docs/REVIEW_PLAN.md, "T7").

identity: system_v2 through make_system_env reproduces the committed T6 val rows (results/t6_w20_val.json)
          for W20 and system_v1 reproduces B, on 20 val seeds, impact off and I1 (exact match).
latency:  W20 vs B under order latency, TUNE days only (seeds 8,700,000+, fresh; n = 300), latency
          d in {0, 1, 2} ticks (0 / 100 / 200 ms) x impact {off, I1}; both arms get the same latency.
          Pre-registered: W20 is kept as the default only if W20 - B < 0 by more than 2 day-clustered SE
          at d = 1 with impact off. Otherwise stop and ask. Everything else is reported.

usage: python -I benchmarks/t7_step0.py identity
       python -I benchmarks/t7_step0.py latency 300 <workers> results/t7_w20_latency_tune.json
"""
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

H, LB = 3000, 10
TUNE_DAYS = ("2025-06-01", "2025-07-15")
SEED0_LAT = 8_700_000
N_LAT = 300
DELAYS = (0, 1, 2)
OUT_LAT = "results/t7_w20_latency_tune.json"
_W, _A = {}, {}


def _impacts():
    from impact_bench import configs
    return {"off": None, "I1": configs()["I1"]}


def _env(split, cfg_name):
    from src.data.split import load_split
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config(cfg_name)
    if split == "val":
        v = load_split("val")
        dr = (v[0].isoformat(), v[-1].isoformat())
    else:
        dr = TUNE_DAYS
    return make_system_env(cfg, dr, H, LB, None, cache_days=1)


def _episode(fw, seed):
    fw.reset(seed=seed)
    ex = fw.l3_model
    ex.reset()
    while True:
        _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
        if term or trunc:
            break
    return float(info["implementation_shortfall"].is_total_bps), ex


def identity():
    from src.envs.market_impact import parse_impact
    rows = {r["seed"]: r for r in json.load(open("results/t6_w20_val.json"))["rows"]}
    mism = 0
    for cfg_name, arm in (("configs/system_v2.yaml", "W20"), ("configs/system_v1.yaml", "B")):
        fw = _env("val", cfg_name)
        env = fw.unwrapped
        for seed in range(5_600_000, 5_600_020):
            for iname, imp in _impacts().items():
                env.impact_params = parse_impact(imp)
                is_bps, ex = _episode(fw, seed)
                bad = abs(is_bps - rows[seed][iname][arm]["is"]) > 1e-9
                mism += bad
                if bad or seed < 5_600_002:
                    print(f"  {arm} seed {seed} {iname}: {is_bps:.6f} vs recorded {rows[seed][iname][arm]['is']:.6f} "
                          f"deferred {ex.n_deferred}")
        env.impact_params = None
    print(f"identity: {mism} mismatches over 2 arms x 20 seeds x 2 impact settings")
    assert mism == 0
    print("identity OK")


def _setup():
    if _W:
        return _W
    from src.agents.scripted_l3 import RepegExecutor
    from src.data.split import load_split
    from src.envs.env_config import load_env_config, window_ticks
    fw = _env("tune", "configs/system_v1.yaml")
    cfg2 = load_env_config("configs/system_v2.yaml")
    train = {d.isoformat() for d in load_split("train")}
    _W.update(fw=fw, B=fw.l3_model, allowed={d for d in train if TUNE_DAYS[0] <= d <= TUNE_DAYS[1]},
              W20=RepegExecutor(fw.unwrapped, window=window_ticks(cfg2),
                                topup_wait_ticks=int(cfg2["l3_topup_wait_ticks"])))
    return _W


def lat_seed(seed):
    from src.envs.market_impact import parse_impact
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    out = {"seed": seed}
    try:
        for d in DELAYS:
            for iname, imp in _impacts().items():
                env.impact_params = parse_impact(imp)
                env.latency_ticks = d
                r = {}
                for arm in ("B", "W20"):
                    fw.l3_model = w[arm]
                    is_bps, ex = _episode(fw, seed)
                    q = env.qty_total
                    f = env._episode_fills
                    r[arm] = {"is": is_bps, "maker": float(sum(x["qty"] for x in f if x.get("is_maker")) / q),
                              "forced": float(sum(x["qty"] for x in f if x.get("forced")) / q),
                              "topup": int(ex.n_topup), "deferred": int(ex.n_deferred), "repeg": int(ex.n_repeg)}
                if "day" not in out:
                    out["day"] = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000,
                                                           dt.timezone.utc).date().isoformat()
                    assert out["day"] in w["allowed"], f"{out['day']} is not a tune day"
                out[f"L{d}_{iname}"] = r
    finally:
        fw.l3_model = w["B"]
        env.latency_ticks, env.impact_params = 0, None
    return out


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def latency(n, workers, out):
    if n != N_LAT or out != OUT_LAT:
        raise SystemExit(f"pre-registered: n = {N_LAT}, output {OUT_LAT}")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: run once")
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(lat_seed, [SEED0_LAT + i for i in range(n)], chunksize=1)
    days = np.array([r["day"] for r in rows])
    summ = {}
    print(f"[W20 latency, tune] n={n} on {len(set(days))} days")
    for d in DELAYS:
        for iname in ("off", "I1"):
            k = f"L{d}_{iname}"
            g = lambda arm, f="is": np.array([r[k][arm][f] for r in rows])  # noqa: E731
            diff = g("W20") - g("B")
            se = _cluster_se(diff, days)
            summ[k] = {"B": float(g("B").mean()), "W20": float(g("W20").mean()), "d": float(diff.mean()), "se": se,
                       "maker_B": float(g("B", "maker").mean()), "maker_W20": float(g("W20", "maker").mean()),
                       "forced_W20": float(g("W20", "forced").mean())}
            print(f"  {d * 100:>3} ms {iname:<3}: B {summ[k]['B']:.3f}  W20 {summ[k]['W20']:.3f}  W20-B {diff.mean():+.3f} "
                  f"({diff.mean() / se:+.1f} SE)  maker {summ[k]['maker_B']:.2f} -> {summ[k]['maker_W20']:.2f}")
    keep = bool(summ["L1_off"]["d"] < -2 * summ["L1_off"]["se"])
    dec = {"keep_W20_default": keep}
    print("  DECISION:", json.dumps(dec))
    with open(out + ".tmp", "w") as fo:
        json.dump({"rows": rows, "summary": summ, "decision": dec}, fo)
    os.replace(out + ".tmp", out)
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    if sys.argv[1] == "identity":
        identity()
    elif sys.argv[1] == "latency":
        latency(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
