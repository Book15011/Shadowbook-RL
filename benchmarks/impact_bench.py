"""TWAP vs the system under our own market impact (docs/REVIEW_PLAN.md, "Market impact").
  A  TWAP (TWAPPolicy, bare env)
  B  neutral L2 (1.0, 0.5) + scripted re-peg L3
Configs fixed in advance (Y from calib.json, tau_r from calib.json):
  I0 off | I1 main: Y, all fills, depletion, no decay | I2 0.5Y | I3 2Y | I4 taker-only | I5 decay 120 s
Paired seeds; the same base env for every config (impact params switched before each reset).
Pass rule (val, I1): B - A < 0 by more than 2 day-clustered SE.
usage: python -I impact_bench.py <split: tune|val> <n> <workers> <out.json>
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
_W, _A = {}, {}


def configs():
    c = json.load(open(CALIB))
    y, tau = float(c["Y_main"]), float(c["tau_r_s"])
    return {
        "I0": None,
        "I1": {"y": y, "count": "all", "depletion_half_life_s": tau},
        "I2": {"y": 0.5 * y, "count": "all", "depletion_half_life_s": tau},
        "I3": {"y": 2.0 * y, "count": "all", "depletion_half_life_s": tau},
        "I4": {"y": y, "count": "taker", "depletion_half_life_s": tau},
        "I5": {"y": y, "count": "all", "depletion_half_life_s": tau, "decay_half_life_s": 120.0},
    }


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
    fw = make_system_env(cfg, dr, H, LB, None, cache_days=1)
    _W.update(fw=fw, cfgs=configs())
    return _W


def _stats(env, info):
    q = env.qty_total
    f = env._episode_fills
    maker = sum(x["qty"] for x in f if x.get("is_maker")) / q
    forced = sum(x["qty"] for x in f if x.get("forced")) / q
    m = env._impact
    last_ts = env._ticks[min(env._tick_idx, len(env._ticks) - 1)].ts
    shift = (m.shift_ticks(last_ts) * 0.1 / env.arrival_price * 1e4 * env.side) if m is not None else 0.0
    return {"is": float(info["implementation_shortfall"].is_total_bps), "maker": maker, "forced": forced,
            "taker": 1.0 - maker - forced, "shift_bps": float(shift),
            "max_shift_bps": float(env._impact.max_shift_ticks * 0.1 / env.arrival_price * 1e4) if env._impact else 0.0}


def run_seed(seed):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    from src.envs.market_impact import parse_impact
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    out = {"seed": seed}
    for name, imp in w["cfgs"].items():
        env.impact_params = parse_impact(imp)
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        res = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)
        # run_episode returns the terminal info's IS; recompute the rest from the env
        a = _stats(env, {"implementation_shortfall": res["is_result"]})
        day = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
        out["day"] = day
        obs, _ = fw.reset(seed=seed)
        ex = fw.l3_model
        ex.reset()
        while True:
            obs, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
            if term or trunc:
                break
        b = _stats(env, info)
        b.update(repeg=ex.n_repeg, topup=ex.n_topup)
        out[name] = {"A": a, "B": b}
    return out


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(ud, len(ud), replace=True)
        means.append(np.concatenate([by[u] for u in pick]).mean())
    return float(np.std(means))


def main(split, n, workers, out):
    from scipy import stats
    _A["split"] = split
    t0 = time.time()
    seeds = [SEED0[split] + i for i in range(n)]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25, initializer=_A.update,
                                     initargs=({"split": split},)) as pool:
        rows = pool.map(run_seed, seeds, chunksize=1)
    cf = configs()
    json.dump({"rows": rows, "split": split, "configs": cf}, open(out, "w"))
    days = np.array([r["day"] for r in rows])
    print(f"[{split}] n={n} on {len(set(days))} days; configs {json.dumps(cf)}")
    g = lambda c, arm, f="is": np.array([r[c][arm][f] for r in rows])
    for c in cf:
        line = f"  {c}: "
        for arm in ("A", "B"):
            line += (f"{arm} IS {g(c, arm).mean():.3f} (impact {(g(c, arm) - g('I0', arm)).mean():+.3f}) "
                     f"maker {g(c, arm, 'maker').mean():.2f} taker {g(c, arm, 'taker').mean():.2f} "
                     f"forced {g(c, arm, 'forced').mean():.3f} shift {g(c, arm, 'shift_bps').mean():.2f}bps | ")
        d = g(c, "B") - g(c, "A")
        se, cse = d.std(ddof=1) / np.sqrt(n), _cluster_se(d, days)
        line += (f"B-A {d.mean():+.3f} +- {se:.3f} (day SE {cse:.3f}, {d.mean() / cse:+.1f} SE) "
                 f"t p {stats.ttest_rel(g(c, 'B'), g(c, 'A')).pvalue:.1e} | repeg {g(c, 'B', 'repeg').mean():.1f} "
                 f"topup {g(c, 'B', 'topup').mean():.1f}")
        print(line)
    d = g("I1", "B") - g("I1", "A")
    cse = _cluster_se(d, days)
    print(f"  PASS RULE (I1): B-A {d.mean():+.3f}, 2 day SE {2 * cse:.3f} -> "
          f"{'EDGE SURVIVES' if d.mean() < -2 * cse else 'NO EDGE'}")
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
