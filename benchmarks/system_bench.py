"""System benchmark (val, run once): L2 + scripted re-peg L3 (L1 neutral) vs TWAP.
  A  TWAP (TWAPPolicy, bare env)
  B  neutral L2 (1.0, 0.5) + re-peg L3            -- the L3 edge alone
  C  trained L2 (best tune checkpoint) + re-peg L3 -- the system without L1
  C_final  the last checkpoint (reported for transparency; not the pre-registered arm)
Paired seeds 5,000,000+ on val; paired t / Wilcoxon plus a day-clustered bootstrap SE; L2 action
statistics for C; optional pessimistic fill model (out-of-view queue = whole visible side, sweep
beyond depth 3x steeper).
usage: python -I system_bench.py <n> <workers> <out.json> [pess]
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
CKPT = {"C": ("models/l2_system_sys1_best.zip", "models/l2_system_sys1_best_vecnormalize.pkl"),
        "C_final": ("models/l2_system_sys1.zip", "models/l2_system_sys1_vecnormalize.pkl")}
_W, _A = {}, {}


def _setup():
    if _W:
        return _W
    import pickle
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import SAC
    from src.data.split import load_split
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config("models/l2_system_sys1_env_config.yaml")
    d = load_split("val")
    fw = make_system_env(cfg, (d[0].isoformat(), d[-1].isoformat()), H, LB, None, cache_days=1)
    models = {}
    for k, (zp, vp) in CKPT.items():
        m = SAC.load(zp, device="cpu")
        with open(vp, "rb") as f:
            vn = pickle.load(f)
        vn.training, vn.norm_reward = False, False
        models[k] = (m, vn)
    _W.update(fw=fw, models=models)
    return _W


def _pess(env, on):
    if _A["pess"]:
        from diag_sweep4 import _set_pessimistic
        _set_pessimistic(env, on)


def _run(policy, seed):
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    _pess(env, True)
    try:
        obs, _ = fw.reset(seed=seed)
        acts = []
        while True:
            a = policy(obs)
            acts.append(np.asarray(a, dtype=float))
            obs, _, term, trunc, info = fw.step(np.asarray(a, dtype=np.float32))
            if term or trunc:
                break
    finally:
        _pess(env, False)
    q = env.qty_total
    f = env._episode_fills
    acts = np.array(acts)
    return {"is": float(info["implementation_shortfall"].is_total_bps),
            "maker": sum(x["qty"] for x in f if x.get("is_maker")) / q, "forced": env._forced_complete_qty / q,
            "mult": float(acts[:, 0].mean()), "urg": float(acts[:, 1].mean()),
            "mult_sd": float(acts[:, 0].std()), "urg_sd": float(acts[:, 1].std())}


def run_seed(seed):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = _setup()
    env = w["fw"].unwrapped
    _pess(env, True)
    try:
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        r = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)["is_result"]
    finally:
        _pess(env, False)
    day = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
    out = {"seed": seed, "day": day, "A": {"is": float(r.is_total_bps),
           "maker": sum(x["qty"] for x in env._episode_fills if x.get("is_maker")) / env.qty_total}}
    out["B"] = _run(lambda o: np.array([1.0, 0.5]), seed)
    for k, (m, vn) in w["models"].items():
        out[k] = _run(lambda o, m=m, vn=vn: m.predict(vn.normalize_obs(o[None, :]), deterministic=True)[0][0], seed)
    return out


def _cluster_se(d, days, n_boot=2000, rng=np.random.default_rng(0)):
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(ud, len(ud), replace=True)
        means.append(np.concatenate([by[u] for u in pick]).mean())
    return float(np.std(means))


def main(n, workers, out, pess):
    from scipy import stats
    _A["pess"] = pess
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(run_seed, [5_000_000 + i for i in range(n)], chunksize=1)
    json.dump({"rows": rows, "pess": pess}, open(out, "w"))
    days = np.array([r["day"] for r in rows])
    g = lambda k, f="is": np.array([r[k][f] for r in rows])
    print(f"[val{' pess' if pess else ''}] n={n} on {len(set(days))} days")
    for k in ("A", "B", "C", "C_final"):
        extra = "" if k == "A" else (f" forced {g(k,'forced').mean():.3f} L2 mult {g(k,'mult').mean():.2f}"
                                     f"(sd {g(k,'mult_sd').mean():.2f}) urg {g(k,'urg').mean():.2f}(sd {g(k,'urg_sd').mean():.2f})")
        print(f"  {k:8s} IS {g(k).mean():.3f} maker {g(k,'maker').mean():.2f}{extra}")
    for a, b in (("B", "A"), ("C", "A"), ("C", "B"), ("C_final", "B")):
        d = g(a) - g(b)
        print(f"  {a}-{b}: {d.mean():+.3f} +- {d.std(ddof=1)/np.sqrt(n):.3f} (day-clustered SE {_cluster_se(d, days):.3f}) "
              f"t p {stats.ttest_rel(g(a), g(b)).pvalue:.1e} wilcoxon p {stats.wilcoxon(g(a), g(b)).pvalue:.1e}")
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], len(sys.argv) > 4 and sys.argv[4] == "pess")
