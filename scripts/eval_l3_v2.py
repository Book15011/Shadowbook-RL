"""Evaluate an L3 v2 checkpoint (docs/REVIEW_PLAN.md: sweep selection and acceptance checks).

The env is rebuilt from the checkpoint's own env config (the *_env_config.yaml saved next to
it by train_l3.py), so a model is never scored in a different env than it was trained in.
Paired seeds EVAL_SEED_BASE + i on the chosen split (val by default; never test).

Per seed:
  * pure TWAP (TWAPPolicy, n_slices=10) on the bare env -- no L2 target, so the D1 ceiling
    does not bind it; the D4 forced completion applies to it exactly as to L3;
  * the L3 under FrozenL3Wrapper at seven FIXED L2 actions (the R-011 probe arms):
    neutral (1.0, 0.5), urg_0, urg_1, mult_0, mult_2, both_low, both_high.
Reports per arm: IS mean/std, fill, share of qty filled by the forced end sweep, and (for the
neutral arm) every reward component's share of the absolute signal, plus paired t / Wilcoxon
for neutral vs TWAP and each lever arm vs neutral.

usage: PYTHONPATH=. python scripts/eval_l3_v2.py --checkpoint X.zip --vecnormalize X.pkl \
           [--env-config X_env_config.yaml] --n 200 --workers 8 --out result.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

EVAL_SEED_BASE = 5_000_000
HORIZON, LOOKBACK = 3000, 10
ARMS = {"neutral": (1.0, 0.5), "urg_0": (1.0, 0.0), "urg_1": (1.0, 1.0), "mult_0": (0.0, 0.5),
        "mult_2": (2.0, 0.5), "both_low": (0.0, 0.0), "both_high": (2.0, 1.0)}
_W: dict = {}
_ARGS: dict = {}


def _setup():
    if _W:
        return _W
    import torch
    torch.set_num_threads(1)
    from sb3_contrib import RecurrentPPO

    import src.envs.lob_execution_env as lob_mod
    from src.data.split import load_split
    from src.envs.env_config import build_env, load_env_config
    from src.envs.reward import step_reward_components
    from src.envs.wrappers import FrozenL3Wrapper

    cfg = load_env_config(_ARGS["env_config"])
    d = load_split(_ARGS["split"])
    env = build_env(cfg, date_range=(d[0].isoformat(), d[-1].isoformat()), horizon_ticks=HORIZON,
                    lookback_ticks=LOOKBACK)
    env._MAX_CACHED_DAYS = 1
    model = RecurrentPPO.load(_ARGS["checkpoint"], device="cpu")
    wrapped = FrozenL3Wrapper(env, model, _ARGS["vecnormalize"], ticks_per_l2_decision=50,
                              l2_include_prev_action=False, l3_deterministic=True,
                              target_end_of_window=bool(cfg.get("l2_target_end_of_window", False)))
    # Component capture: wrap the env module's step_reward and also record its components.
    comp = {}
    inner = lob_mod.step_reward

    def _capture(w, **kw):
        for k, v in step_reward_components(w, **kw).items():
            comp[k] = comp.get(k, 0.0) + abs(v)
            comp[k + "_net"] = comp.get(k + "_net", 0.0) + v
        val = inner(w, **kw)
        comp["_step_reward_sum"] = comp.get("_step_reward_sum", 0.0) + val
        return val

    lob_mod.step_reward = _capture
    _W.update(env=env, wrapped=wrapped, comp=comp)
    return _W


def _forced_share(env) -> float:
    return env._forced_complete_qty / env.qty_total if env.qty_total > 0 else 0.0


def run_seed(seed: int) -> dict:
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = _setup()
    env, wrapped, comp = w["env"], w["wrapped"], w["comp"]
    out = {"seed": seed}
    env.l2_target_slice_ratio_override = None
    env.l2_urgency = 0.5
    r = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=HORIZON)["is_result"]
    out["twap"] = {"is": float(r.is_total_bps), "fill": float(r.fill_ratio), "forced": _forced_share(env)}
    for arm, act in ARMS.items():
        comp.clear()
        wrapped.reset(seed=seed)
        total = 0.0
        while True:
            _, rr, term, trunc, info = wrapped.step(np.array(act, dtype=np.float32))
            total += rr
            if term or trunc:
                break
        isr = info["implementation_shortfall"]
        res = {"is": float(isr.is_total_bps), "fill": float(isr.fill_ratio), "forced": _forced_share(env)}
        if arm == "neutral":
            # whatever the env added on top of step_reward(): dense MtM IS, or the terminal bump
            other = total - comp.get("_step_reward_sum", 0.0)
            res["components_abs"] = {k: v for k, v in comp.items() if not k.endswith("_net") and not k.startswith("_")}
            res["components_abs"]["is_term_or_mtm"] = abs(other)
            res["components_net"] = {k[:-4]: v for k, v in comp.items() if k.endswith("_net")}
            res["components_net"]["is_term_or_mtm"] = other
        out[arm] = res
    return out


def _paired(a, b):
    from scipy import stats
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return {"mean_diff": 0.0, "t_p": 1.0, "w_p": 1.0}
    return {"mean_diff": round(float((b - a).mean()), 4), "t_p": float(stats.ttest_rel(b, a).pvalue),
            "w_p": float(stats.wilcoxon(b, a).pvalue)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vecnormalize", required=True)
    p.add_argument("--env-config", default=None, help="default: <checkpoint stem>_env_config.yaml")
    p.add_argument("--split", default="val", choices=["val", "train"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg_path = a.env_config or a.checkpoint.removesuffix(".zip") + "_env_config.yaml"
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"env config not found: {cfg_path} (pass --env-config)")
    _ARGS.update(env_config=cfg_path, checkpoint=a.checkpoint, vecnormalize=a.vecnormalize, split=a.split)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=25) as pool:
        rows = pool.map(run_seed, [EVAL_SEED_BASE + i for i in range(a.n)], chunksize=1)
    rows.sort(key=lambda r: r["seed"])
    col = lambda arm, k: [r[arm][k] for r in rows]
    summary = {"n": a.n, "split": a.split, "env_config": cfg_path, "checkpoint": a.checkpoint, "arms": {}}
    for arm in ["twap", *ARMS]:
        is_ = np.array(col(arm, "is"))
        summary["arms"][arm] = {"is_mean": float(is_.mean()), "is_std": float(is_.std()),
                                "fill_mean": float(np.mean(col(arm, "fill"))),
                                "forced_qty_share_mean": float(np.mean(col(arm, "forced")))}
    summary["neutral_vs_twap"] = _paired(col("twap", "is"), col("neutral", "is"))
    summary["arm_vs_neutral"] = {arm: _paired(col("neutral", "is"), col(arm, "is")) for arm in ARMS if arm != "neutral"}
    keys = rows[0]["neutral"]["components_abs"].keys()
    tot = {k: sum(r["neutral"]["components_abs"][k] for r in rows) for k in keys}
    gross = sum(tot.values()) or 1.0
    summary["neutral_component_share_of_abs_signal"] = {k: round(v / gross, 4) for k, v in tot.items()}
    summary["elapsed_s"] = round(time.time() - t0)
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
