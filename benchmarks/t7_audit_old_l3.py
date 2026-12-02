"""Behaviour audit of the best OLD RL executor: RecurrentPPO L3 "sweep 4 V2" (decides every 10 ticks among
HOLD / LIMIT / MARKET / CANCEL_REPLACE with a price offset and size; val: +0.59 bps vs TWAP, ~10% maker).
REPORT ONLY (docs/t7_audit_expectations.md method). Its config predates the R-019 fix (causal_obs_norm off),
so some observations carry whole-episode statistics (a look-ahead leak) -- if it learned to time orders with
it, its market orders would anticipate adverse moves unusually well.

Per decision (neutral L2 action (1.0, 0.5), as in its evaluation): the action, the book state, and the
action-independent outcome (impact off): side-signed mid move over 50 / 100 / 300 / 600 ticks (> 0 = against us).
Implied belief of a MARKET order: "the price will run against me by more than the fee gap, so take now".
Measured: the action mix; AUC of 'chose MARKET' (and of P(MARKET) is not available for a recurrent policy, so
the binary choice) for the adverse move vs qi1 / ofi_10 / flow5 and chance; what drives MARKET choices
(mean features when it takes vs when it rests); case-study timelines.
Tune days, fresh seeds 8,950,000+, n 200.

usage: python -I benchmarks/t7_audit_old_l3.py <workers>
"""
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

from src.agents.exec_features import FEATS, features  # noqa: E402
from t7_audit_old import _auc  # noqa: E402

OLD = "/home/ubuntu/test/lob-execution-hma-v2/models"
MODEL, VECN, CFG = (f"{OLD}/l3_executioner_v1_sweep4_V2.zip", f"{OLD}/l3_vecnormalize_sweep4_V2.pkl",
                    f"{OLD}/l3_executioner_v1_sweep4_V2_env_config.yaml")
TUNE_DAYS = ("2025-06-01", "2025-07-15")
SEED0, N, H, LB = 8_950_000, 200, 3000, 10
HOR = (50, 100, 300, 600)
OUT_DIR = "results/t7_audit"
if os.environ.get("T7_SMOKE"):
    N, OUT_DIR = 4, "/tmp/review_checks/t7smoke/audit"
_W = {}


class _Rec:
    """Proxy around the RecurrentPPO model: records every action it returns with the env state."""

    def __init__(self, model, env):
        self.model, self.env, self.log = model, env, []

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        a, st = self.model.predict(obs, state=state, episode_start=episode_start, deterministic=deterministic)
        e = self.env
        t = e._tick_idx - e._episode_start
        q, rem = e.qty_total, e.qty_remaining
        if rem > 1e-9 and t < e.horizon_ticks:
            tgt = e.l2_target_slice_ratio_override if e.l2_target_slice_ratio_override is not None else (t + 50) / H
            short = float(min(1.0, tgt)) * q - (q - rem)
            aa = np.asarray(a).ravel()
            self.log.append({"t": int(t), "type": int(aa[0]), "off": int(aa[1]), "size": int(aa[2]),
                             "f": features(e, short, rem, t), "filled": float((q - rem) / q)})
        return a, st


def _setup():
    if _W:
        return _W
    import torch
    torch.set_num_threads(1)
    from sb3_contrib import RecurrentPPO
    from src.data.split import load_split
    from src.envs.env_config import build_env, decision_ticks, load_env_config, window_ticks
    from src.envs.wrappers import FrozenL3Wrapper
    cfg = load_env_config(CFG)
    env = build_env(cfg, date_range=TUNE_DAYS, horizon_ticks=H, lookback_ticks=LB)
    env._MAX_CACHED_DAYS = 1
    rec = _Rec(RecurrentPPO.load(MODEL, device="cpu"), env)
    fw = FrozenL3Wrapper(env, rec, VECN, ticks_per_l2_decision=window_ticks(cfg), l2_include_prev_action=False,
                         l3_deterministic=True, target_end_of_window=bool(cfg.get("l2_target_end_of_window", False)),
                         l3_decision_ticks=decision_ticks(cfg))
    train = {d.isoformat() for d in load_split("train")}
    _W.update(fw=fw, env=env, rec=rec, allowed={d for d in train if TUNE_DAYS[0] <= d <= TUNE_DAYS[1]})
    return _W


def audit_seed(seed):
    import datetime as dt
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = _setup()
    fw, env, rec = w["fw"], w["env"], w["rec"]
    env.impact_params = None
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    twap = float(run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)["is_result"].is_total_bps)
    rec.log = []
    fw.reset(seed=seed)
    while True:
        _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
        if term or trunc:
            break
    day = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
    assert day in w["allowed"]
    T, s, i0 = env._ticks, env.side, env._episode_start
    n = len(T) - i0
    for d in rec.log:
        m0 = T[i0 + d["t"]].mid_price
        for h in HOR:
            d[f"adv_{h}"] = float(s * (T[i0 + d["t"] + h].mid_price - m0) / m0 * 1e4) if d["t"] + h < n else None
    q = env.qty_total
    f = env._episode_fills
    return {"seed": seed, "day": day, "TWAP": twap, "RL": float(info["implementation_shortfall"].is_total_bps),
            "maker": float(sum(x["qty"] for x in f if x.get("is_maker")) / q),
            "forced": float(sum(x["qty"] for x in f if x.get("forced")) / q), "dec": rec.log}


def analyse(rows):
    from src.envs.lob_execution_env import ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET
    names = {ORDER_TYPE_HOLD: "HOLD", ORDER_TYPE_LIMIT: "LIMIT", ORDER_TYPE_MARKET: "MARKET",
             ORDER_TYPE_CANCEL_REPLACE: "CANCEL_REPLACE"}
    D = [d for r in rows for d in r["dec"]]
    types = np.array([d["type"] for d in D])
    rep = {"n_episodes": len(rows), "n_decisions": len(D),
           "RL_minus_TWAP": float(np.mean([r["RL"] - r["TWAP"] for r in rows])),
           "maker": float(np.mean([r["maker"] for r in rows])), "forced": float(np.mean([r["forced"] for r in rows])),
           "action_mix": {names.get(k, str(k)): float((types == k).mean()) for k in sorted(set(types.tolist()))},
           "offset_mix_when_resting": {}}
    rest = [d for d in D if d["type"] in (ORDER_TYPE_LIMIT, ORDER_TYPE_CANCEL_REPLACE)]
    if rest:
        offs = np.array([d["off"] for d in rest])
        rep["offset_mix_when_resting"] = {str(k): float((offs == k).mean()) for k in sorted(set(offs.tolist()))}
    for h in HOR:
        g = [d for d in D if d.get(f"adv_{h}") is not None]
        y = np.array([d[f"adv_{h}"] for d in g])
        mk = np.array([d["type"] == ORDER_TYPE_MARKET for d in g])
        line = {"auc_market_choice": _auc(mk.astype(float), y > 0),
                "auc_market_choice_gt_fee": _auc(mk.astype(float), y > 3.5),
                "adv_after_market": float(y[mk].mean()) if mk.any() else None,
                "adv_after_other": float(y[~mk].mean()) if (~mk).any() else None,
                "share_market_followed_by_adverse_gt_fee": float((y[mk] > 3.5).mean()) if mk.any() else None}
        for k in ("qi1", "ofi_10", "flow5", "ret_50"):
            line[f"auc_{k}"] = _auc([d["f"][FEATS.index(k)] for d in g], y > 0)
        rep[f"h{h}"] = line
    mk = np.array([d["type"] == ORDER_TYPE_MARKET for d in D])
    F = np.array([d["f"] for d in D])
    if mk.any() and (~mk).any():
        rep["features_when_market_minus_other_in_sd"] = {
            k: round(float((F[mk, i].mean() - F[~mk, i].mean()) / (F[:, i].std() + 1e-12)), 3) for i, k in enumerate(FEATS)}
    return rep


def plot_case(lab, seed, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.envs.lob_execution_env import ORDER_TYPE_MARKET
    r = audit_seed(seed)
    env = _W["env"]
    T, i0, s = env._ticks, env._episode_start, env.side
    t = np.arange(len(T) - i0)
    bid = np.array([T[i0 + k].best_bid for k in t])
    ask = np.array([T[i0 + k].best_ask for k in t])
    qi = np.array([s * (T[i0 + k].bid_sizes[0] - T[i0 + k].ask_sizes[0])
                   / max(T[i0 + k].bid_sizes[0] + T[i0 + k].ask_sizes[0], 1e-12) for k in t])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(t, bid, color="#2a78d6", lw=0.8, label="best bid")
    a1.plot(t, ask, color="#eb6834", lw=0.8, label="best ask")
    mt = np.array([d["t"] for d in r["dec"] if d["type"] == ORDER_TYPE_MARKET], dtype=int)
    if len(mt):
        a1.scatter(mt, (ask if s == 1 else bid)[np.clip(mt, 0, len(t) - 1)], s=22, marker="x", color="#c0392b",
                   zorder=4, label="RL market order")
    a1.legend(loc="lower left", fontsize=8)
    a1.set_title(f"tune seed {seed} ({lab}): {'buy' if s == 1 else 'sell'}, old RL L3 IS {r['RL']:.2f} vs TWAP "
                 f"{r['TWAP']:.2f} bps, maker {r['maker']:.0%}")
    a2.plot(t, qi, color="#52514e", lw=0.6)
    a2.axhline(0, color="#8d8b85", lw=0.6)
    a2.set_ylabel("queue imbalance\n(>0 against us)")
    a2.set_xlabel("ticks (100 ms)")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return {"label": lab, "seed": seed, "png": out_png, "rl_is": r["RL"], "twap_is": r["TWAP"]}


def main(workers):
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(audit_seed, [SEED0 + i for i in range(N)], chunksize=1)
    rep = analyse(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open("/tmp/review_checks/t7_audit_old_l3_rows.json", "w") as fo:
        json.dump(rows, fo)
    with open(f"{OUT_DIR}/old_l3_summary.json", "w") as fo:          # saved before plotting
        json.dump({"report": rep, "seconds": time.time() - t0}, fo, indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    d = sorted(rows, key=lambda r: r["RL"] - r["TWAP"])
    cases = [plot_case(lab, r["seed"], f"{OUT_DIR}/old_l3_{lab}_{r['seed']}.png")
             for lab, r in (("rl_best", d[0]), ("rl_median", d[len(d) // 2]), ("rl_worst", d[-1]))]
    with open(f"{OUT_DIR}/old_l3_summary.json", "w") as fo:
        json.dump({"report": rep, "cases": cases, "seconds": time.time() - t0}, fo, indent=1)
    print("cases:", cases, "done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
