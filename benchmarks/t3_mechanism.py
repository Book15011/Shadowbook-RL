"""T3 follow-up (tune days only, impact off): WHY does the re-peg edge sit in favourable-drift episodes?
Replays the 300 tune benchmark seeds for A (TWAP) and B (neutral L2 + re-peg L3) and logs every fill with
the mid price at that step. Per episode and arm:
  maker_cost  qty-weighted side * (fill price - mid) / mid in bps over MAKER fills
              (> 0 = our resting order traded at a worse-than-mid price, i.e. it was "picked off")
  taker_cost  the same over taker + forced fills
  maker/taker/forced shares; IS
Grouped by the drift terciles from t3_regime (drift_adv > 0 = price moved against us).
usage: python -I t3_mechanism.py <workers> <t3.json> <out.json>
"""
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
_W = {}


def _setup():
    if _W:
        return _W
    from src.envs.env_config import load_env_config
    from src.envs.lob_execution_env import LOBExecutionEnv
    from src.train.train_l2_system import make_system_env
    log = []
    orig = LOBExecutionEnv.step

    def rec(self, action):
        mid = self._ticks[self._tick_idx].mid_price      # book the decision was made on
        n0 = len(self._episode_fills)
        out = orig(self, action)
        for f in self._episode_fills[n0:]:
            log.append((f["price"], f["qty"], bool(f.get("is_maker")), bool(f.get("forced")), mid))
        return out

    LOBExecutionEnv.step = rec
    cfg = load_env_config("configs/system_v1.yaml")
    fw = make_system_env(cfg, TUNE_DAYS, H, LB, None, cache_days=1)
    _W.update(fw=fw, log=log)
    return _W


def _summ(log, side, q, is_bps):
    p = np.array([x[0] for x in log])
    qty = np.array([x[1] for x in log])
    mk = np.array([x[2] for x in log])
    fc = np.array([x[3] for x in log])
    mid = np.array([x[4] for x in log])
    c = side * (p - mid) / mid * 1e4
    w = lambda m: float((c[m] * qty[m]).sum() / qty[m].sum()) if qty[m].sum() > 0 else 0.0
    return {"is": is_bps, "maker": float(qty[mk].sum() / q), "taker": float(qty[~mk & ~fc].sum() / q),
            "forced": float(qty[fc].sum() / q), "maker_cost": w(mk), "taker_cost": w(~mk)}


def run_seed(seed):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = _setup()
    fw, log = w["fw"], w["log"]
    env = fw.unwrapped
    env.impact_params = None
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    log.clear()
    res = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)
    a = _summ(list(log), env.side, env.qty_total, float(res["is_result"].is_total_bps))
    log.clear()
    fw.reset(seed=seed)
    fw.l3_model.reset()
    while True:
        *_, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
        if term or trunc:
            break
    b = _summ(list(log), env.side, env.qty_total, float(info["implementation_shortfall"].is_total_bps))
    return {"seed": seed, "A": a, "B": b}


def main(workers, t3, out):
    feats = {f["seed"]: f for f in json.load(open(t3))["tune"]["feats"]}
    seeds = sorted(feats)
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(run_seed, seeds, chunksize=1)
    rec = {r["seed"]: r for r in json.load(open("results/impact_tune300.json"))["rows"]}
    mism = sum(abs(r["A"]["is"] - rec[r["seed"]]["I0"]["A"]["is"]) > 1e-9 or
               abs(r["B"]["is"] - rec[r["seed"]]["I0"]["B"]["is"]) > 1e-9 for r in rows)
    print(f"[tune] n={len(rows)}; IS mismatches vs recorded benchmark: {mism}")
    drift = np.array([feats[r["seed"]]["drift_adv"] for r in rows])
    q1, q2 = np.percentile(drift, [100 / 3, 200 / 3])
    groups = [("favourable (price moved our way)", drift <= q1), ("flat", (drift > q1) & (drift <= q2)),
              ("adverse (price moved against us)", drift > q2)]
    g = lambda arm, k: np.array([r[arm][k] for r in rows])
    print(f"{'group':<34} {'arm':<4} {'IS':>6} {'maker':>6} {'taker':>6} {'forced':>6} {'maker cost':>10} {'taker cost':>10}")
    for name, m in groups:
        for arm in ("A", "B"):
            print(f"{name:<34} {arm:<4} {g(arm, 'is')[m].mean():6.2f} {g(arm, 'maker')[m].mean():6.2f} "
                  f"{g(arm, 'taker')[m].mean():6.2f} {g(arm, 'forced')[m].mean():6.3f} "
                  f"{g(arm, 'maker_cost')[m].mean():10.2f} {g(arm, 'taker_cost')[m].mean():10.2f}")
    json.dump({"rows": rows}, open(out, "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3])
