"""Evaluate an L3 v2 checkpoint (docs/REVIEW_PLAN.md: sweep selection and acceptance checks).

The env is rebuilt from the checkpoint's own env config (the *_env_config.yaml saved next to
it by train_l3.py), so a model is never scored in a different env than it was trained in.
Paired seeds EVAL_SEED_BASE + i on the chosen split (val by default; never test).

Per seed:
  * pure TWAP (TWAPPolicy, n_slices=10) on the bare env -- no L2 target, so the D1 ceiling
    does not bind it; the D4 forced completion applies to it exactly as to L3;
  * the L3 under FrozenL3Wrapper at seven FIXED L2 actions (the R-011 probe arms):
    neutral (1.0, 0.5), urg_0, urg_1, mult_0, mult_2, both_low, both_high.
Reports per arm: IS mean/std, fill, maker / voluntary-taker / forced-sweep qty shares, and (for the
neutral arm) every reward component's share of the absolute signal, plus paired t / Wilcoxon
for neutral vs TWAP and each lever arm vs neutral.

usage: PYTHONPATH=. python scripts/eval_l3_v2.py --checkpoint X.zip --vecnormalize X.pkl \
           [--env-config X_env_config.yaml] [--stochastic] --n 200 --workers 8 --out result.json

--stochastic samples L3's actions instead of taking the mode (torch seeded per seed and arm, so
a run repeats); deterministic decoding of a high-entropy policy can behave very differently.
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
ARMS = {"neutral": (1.0, 0.5), "urg_0": (1.0, 0.0), "urg_1": (1.0, 1.0), "mult_0": (0.0, 0.5),
        "mult_2": (2.0, 0.5), "both_low": (0.0, 0.0), "both_high": (2.0, 1.0)}
# With the D1 ceiling on, a multiplier of 0 makes the target 0: L3 may fill at most the band
# before the horizon and the rest is swept. Those arms measure the sweep, not L3's response.
MECHANICAL_WITH_CEILING = ("mult_0", "both_low")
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
    from src.envs.env_config import build_env, decision_ticks, load_env_config, window_ticks
    from src.envs.reward import step_reward_components
    from src.envs.wrappers import FrozenL3Wrapper

    cfg = load_env_config(_ARGS["env_config"])
    d = load_split(_ARGS["split"])
    env = build_env(cfg, date_range=(d[0].isoformat(), d[-1].isoformat()), horizon_ticks=_ARGS["horizon"],
                    lookback_ticks=_ARGS["lookback"])
    env._MAX_CACHED_DAYS = 1
    model = RecurrentPPO.load(_ARGS["checkpoint"], device="cpu")
    wrapped = FrozenL3Wrapper(env, model, _ARGS["vecnormalize"], ticks_per_l2_decision=window_ticks(cfg),
                              l2_include_prev_action=False, l3_deterministic=not _ARGS["stochastic"],
                              target_end_of_window=bool(cfg.get("l2_target_end_of_window", False)),
                              l3_decision_ticks=decision_ticks(cfg))
    # Component capture, per tick and on the same gross |.| footing for every term:
    # step_reward's components, plus the env-side IS term -- the dense MtM increment
    # (|Phi(t) - Phi(t-1)| via env._mtm_phi, completion mark included) or, without dense,
    # the terminal -kappa*IS bump.
    comp = {}
    inner = lob_mod.step_reward
    inner_phi = env._mtm_phi

    def _capture(w, **kw):
        for k, v in step_reward_components(w, **kw).items():
            comp[k] = comp.get(k, 0.0) + abs(v)
            comp[k + "_net"] = comp.get(k + "_net", 0.0) + v
        val = inner(w, **kw)
        comp["_step_reward_sum"] = comp.get("_step_reward_sum", 0.0) + val
        return val

    def _capture_phi(tick):
        phi = inner_phi(tick)
        d_phi = phi - comp.get("_last_phi", 0.0)
        comp["is_mtm"] = comp.get("is_mtm", 0.0) + abs(d_phi)
        comp["is_mtm_net"] = comp.get("is_mtm_net", 0.0) + d_phi
        comp["_last_phi"] = phi
        return phi

    lob_mod.step_reward = _capture
    env._mtm_phi = _capture_phi
    _W.update(env=env, wrapped=wrapped, comp=comp)
    return _W


def _forced_share(env) -> float:
    return env._forced_complete_qty / env.qty_total if env.qty_total > 0 else 0.0


def _shares(env) -> dict:
    q = env.qty_total or 1.0
    fills = env._episode_fills
    return {"maker": sum(f["qty"] for f in fills if f.get("is_maker")) / q,
            "taker": sum(f["qty"] for f in fills if not f.get("is_maker") and not f.get("forced")) / q,
            "forced": _forced_share(env)}


def run_seed(seed: int) -> dict:
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = _setup()
    env, wrapped, comp = w["env"], w["wrapped"], w["comp"]
    out = {"seed": seed}
    env.l2_target_slice_ratio_override = None
    env.l2_urgency = 0.5
    r = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=_ARGS["horizon"])["is_result"]
    out["twap"] = {"is": float(r.is_total_bps), "fill": float(r.fill_ratio), **_shares(env)}
    for i, (arm, act) in enumerate(ARMS.items()):
        if _ARGS["stochastic"]:
            import torch
            torch.manual_seed(seed * 16 + i)
        wrapped.reset(seed=seed)
        comp.clear()  # drop reset()'s own Phi(0) call; start from the env's Phi(0)
        comp["_last_phi"] = env._mtm_prev_phi
        total = 0.0
        while True:
            _, rr, term, trunc, info = wrapped.step(np.array(act, dtype=np.float32))
            total += rr
            if term or trunc:
                break
        isr = info["implementation_shortfall"]
        res = {"is": float(isr.is_total_bps), "fill": float(isr.fill_ratio), **_shares(env)}
        if arm == "neutral":
            # Without dense MtM the env adds one terminal -kappa*IS bump (plus r_slip on any
            # forced fills): whatever the episode total has beyond step_reward() and is_mtm.
            other = total - comp.get("_step_reward_sum", 0.0) - comp.get("is_mtm_net", 0.0)
            res["components_abs"] = {k: v for k, v in comp.items() if not k.endswith("_net") and not k.startswith("_")}
            res["components_abs"]["is_terminal_and_forced"] = abs(other)
            res["components_net"] = {k[:-4]: v for k, v in comp.items() if k.endswith("_net")}
            res["components_net"]["is_terminal_and_forced"] = other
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
    p.add_argument("--env-config", default=None,
                   help="default: the config saved with the checkpoint's run (strongly preferred)")
    p.add_argument("--split", default="val", choices=["val", "train"])
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ppo-config", default="configs/ppo_l3.yaml", help="source of horizon/lookback")
    p.add_argument("--stochastic", action="store_true", help="sample L3 actions instead of the mode")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import yaml

    from src.envs.env_config import check_vecnormalize_pairing, env_config_for_checkpoint, load_env_config
    check_vecnormalize_pairing(a.checkpoint, a.vecnormalize)
    saved = env_config_for_checkpoint(a.checkpoint)
    cfg_path = a.env_config or str(saved)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"env config not found: {cfg_path} (pass --env-config)")
    if a.env_config and saved.exists() and load_env_config(a.env_config) != load_env_config(saved):
        raise ValueError(f"--env-config {a.env_config} differs from the config this checkpoint was "
                         f"trained with ({saved}); drop --env-config to use the saved one")
    with open(a.ppo_config) as f:
        env_block = yaml.safe_load(f)["env"]
    _ARGS.update(env_config=cfg_path, checkpoint=a.checkpoint, vecnormalize=a.vecnormalize, split=a.split,
                 stochastic=a.stochastic,
                 horizon=int(env_block["horizon_ticks"]), lookback=int(env_block["lookback_ticks"]))
    ceiling_on = load_env_config(cfg_path).get("env", {}).get("target_ceiling_band") is not None
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=25) as pool:
        rows = pool.map(run_seed, [EVAL_SEED_BASE + i for i in range(a.n)], chunksize=1)
    rows.sort(key=lambda r: r["seed"])
    col = lambda arm, k: [r[arm][k] for r in rows]
    summary = {"n": a.n, "split": a.split, "env_config": cfg_path, "checkpoint": a.checkpoint,
               "l3_decoding": "stochastic" if a.stochastic else "deterministic", "arms": {}}
    for arm in ["twap", *ARMS]:
        is_ = np.array(col(arm, "is"))
        summary["arms"][arm] = {"is_mean": float(is_.mean()), "is_std": float(is_.std()),
                                "fill_mean": float(np.mean(col(arm, "fill"))),
                                "forced_qty_share_mean": float(np.mean(col(arm, "forced"))),
                                "maker_qty_share_mean": float(np.mean(col(arm, "maker"))),
                                "taker_qty_share_mean": float(np.mean(col(arm, "taker")))}
    summary["neutral_vs_twap"] = _paired(col("twap", "is"), col("neutral", "is"))
    summary["arm_vs_neutral"] = {arm: _paired(col("neutral", "is"), col(arm, "is")) for arm in ARMS if arm != "neutral"}
    summary["mechanical_arms"] = list(MECHANICAL_WITH_CEILING) if ceiling_on else []
    summary["horizon_ticks"], summary["lookback_ticks"] = _ARGS["horizon"], _ARGS["lookback"]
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
