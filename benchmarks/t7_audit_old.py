"""Behaviour audit of the OLD learned strategist: SAC L2 (sys1 best checkpoint, the arm "C" of the system
benchmark that lost to the neutral L2 by +0.53 bps on val). REPORT ONLY (docs/t7_audit_expectations.md method).

The SAC picks (pace multiplier, urgency) every 50 ticks for the scripted re-peg L3. Speeding up (mult > 1) or
raising urgency only pays if the price is about to move against us, so its action is an implied forecast:
  1. per decision: the action, the book state and the action-independent outcome (impact off) -- side-signed
     mid move over 50 / 100 / 300 / 600 ticks (> 0 = against us);
  2. implied-forecast skill: AUC and Spearman correlation of mult / urgency with that move, against reference
     scores (qi1, ofi_10, flow5) at the same moments and chance (0.5 / 0);
  3. what drives it: correlation of mult with each causal feature;
  4. value of the choice: 3 windows per episode (seeded) replayed with the neutral action (1.0, 0.5) at that
     window only; value = IS(neutral there) - IS(SAC) (> 0 = the SAC's choice helped);
  5. case studies: the episodes where SAC - B is largest and smallest, plus one random, as timelines.
Tune days (2025-06-01 .. 07-15; out of sample for the SAC's training), fresh seeds 8,900,000+, n 300.

usage: python -I benchmarks/t7_audit_old.py <workers>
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

OLD = "/home/ubuntu/test/lob-execution-hma-v2/models"
CKPT = (f"{OLD}/l2_system_sys1_best.zip", f"{OLD}/l2_system_sys1_best_vecnormalize.pkl")
CFG = f"{OLD}/l2_system_sys1_env_config.yaml"
TUNE_DAYS = ("2025-06-01", "2025-07-15")
SEED0, N, H, LB, WIN = 8_900_000, 300, 3000, 10, 50
HOR = (50, 100, 300, 600)
OUT_DIR = "results/t7_audit"
if os.environ.get("T7_SMOKE"):
    N, OUT_DIR = 6, "/tmp/review_checks/t7smoke/audit"
_W = {}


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
    cfg = load_env_config(CFG)
    fw = make_system_env(cfg, TUNE_DAYS, H, LB, None, cache_days=1)
    m = SAC.load(CKPT[0], device="cpu")
    with open(CKPT[1], "rb") as f:
        vn = pickle.load(f)
    vn.training, vn.norm_reward = False, False
    train = {d.isoformat() for d in load_split("train")}
    _W.update(fw=fw, m=m, vn=vn, allowed={d for d in train if TUNE_DAYS[0] <= d <= TUNE_DAYS[1]})
    return _W


def _run(seed, policy="sac", override=None, trace=False):
    """One episode; policy 'sac' or 'neutral'; override = (window j, action) replaces one window's action."""
    import datetime as dt
    w = _setup()
    fw, env = w["fw"], w["fw"].unwrapped
    env.impact_params = None
    obs, _ = fw.reset(seed=seed)
    fw.l3_model.reset()
    recs, tr, j, nf = [], [], 0, 0
    while True:
        if policy == "sac":
            a = np.asarray(w["m"].predict(w["vn"].normalize_obs(obs[None, :]), deterministic=True)[0][0], dtype=float)
        else:
            a = np.array([1.0, 0.5])
        if override is not None and j == override[0]:
            a = np.asarray(override[1], dtype=float)
        t = env._tick_idx - env._episode_start
        q, rem = env.qty_total, env.qty_remaining
        short = min(1.0, (t + WIN) / H) * q - (q - rem)
        if rem > 1e-9:
            tk = env._ticks[env._tick_idx]
            recs.append({"j": j, "t": int(t), "mult": float(a[0]), "urg": float(a[1]), "mid": float(tk.mid_price),
                         "f": features(env, short, rem, t), "filled": float((q - rem) / q)})
        obs, _, term, trunc, info = fw.step(a.astype(np.float32))
        if trace:
            fills = env._episode_fills
            new, nf = fills[nf:], len(fills)
            tk = env._ticks[min(env._tick_idx, len(env._ticks) - 1)]
            tr.append((int(env._tick_idx - env._episode_start), float(a[0]), float(a[1]),
                       float(sum(x["qty"] for x in new if x.get("is_maker"))),
                       float(sum(x["qty"] for x in new if not x.get("is_maker")))))
        j += 1
        if term or trunc:
            break
    day = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
    assert day in w["allowed"]
    return float(info["implementation_shortfall"].is_total_bps), day, recs, tr


def _outcomes(env, r):
    T, s, i = env._ticks, env.side, env._episode_start + r["t"]
    n = len(T) - env._episode_start
    m0 = T[i].mid_price
    for h in HOR:
        r[f"adv_{h}"] = float(s * (T[i + h].mid_price - m0) / m0 * 1e4) if r["t"] + h < n else None


def audit_seed(seed):
    w = _setup()
    env = w["fw"].unwrapped
    b_is, day, _, _ = _run(seed, "neutral")
    is_sac, _, recs, _ = _run(seed, "sac")
    for r in recs:
        _outcomes(env, r)
    rng = np.random.default_rng(seed)
    cf = []
    for j in rng.choice(len(recs), size=min(3, len(recs)), replace=False):
        r = recs[int(j)]
        is_alt, _, _, _ = _run(seed, "sac", override=(r["j"], (1.0, 0.5)))
        cf.append({"j": r["j"], "mult": r["mult"], "urg": r["urg"], "value": is_alt - is_sac})
    return {"seed": seed, "day": day, "B": b_is, "SAC": is_sac, "side": int(env.side), "dec": recs, "cf": cf}


def _auc(score, y):
    from scipy.stats import rankdata
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    days = np.asarray(days)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def analyse(rows):
    from scipy.stats import spearmanr
    D = [(r["day"], d) for r in rows for d in r["dec"]]
    mult = np.array([d["mult"] for _, d in D])
    urg = np.array([d["urg"] for _, d in D])
    rep = {"n_episodes": len(rows), "n_decisions": len(D), "SAC_minus_B": float(np.mean([r["SAC"] - r["B"] for r in rows])),
           "mult": {"mean": float(mult.mean()), "sd": float(mult.std()), "q10_50_90": np.quantile(mult, [.1, .5, .9]).tolist(),
                    "share_gt_1.2": float((mult > 1.2).mean()), "share_lt_0.8": float((mult < 0.8).mean())},
           "urg": {"mean": float(urg.mean()), "sd": float(urg.std())}}
    for h in HOR:
        g = [d for _, d in D if d.get(f"adv_{h}") is not None]
        y = np.array([d[f"adv_{h}"] for d in g])
        m = np.array([d["mult"] for d in g])
        u = np.array([d["urg"] for d in g])
        line = {"auc_mult": _auc(m, y > 0), "auc_urg": _auc(u, y > 0), "auc_mult_gt_fee": _auc(m, y > 3.5),
                "spearman_mult": float(spearmanr(m, y)[0]), "spearman_urg": float(spearmanr(u, y)[0]),
                "adv_if_fast": float(y[m > 1.2].mean()) if (m > 1.2).any() else None,
                "adv_if_slow": float(y[m < 0.8].mean()) if (m < 0.8).any() else None,
                "adv_if_mid": float(y[(m >= 0.8) & (m <= 1.2)].mean()) if ((m >= 0.8) & (m <= 1.2)).any() else None}
        for k in ("qi1", "ofi_10", "flow5", "ret_50"):
            ix = FEATS.index(k)
            line[f"auc_{k}"] = _auc([d["f"][ix] for d in g], y > 0)
        rep[f"h{h}"] = line
    rep["drivers_spearman_mult"] = {k: round(float(spearmanr(mult, [d["f"][i] for _, d in D])[0]), 3)
                                    for i, k in enumerate(FEATS)}
    cf = [(r["day"], c) for r in rows for c in r["cf"]]
    for lab, cond in (("fast", lambda c: c["mult"] > 1.2), ("slow", lambda c: c["mult"] < 0.8),
                      ("near_neutral", lambda c: 0.8 <= c["mult"] <= 1.2)):
        g = [(dd, c) for dd, c in cf if cond(c)]
        if len(g) >= 10:
            v = np.array([c["value"] for _, c in g])
            rep[f"value_{lab}"] = {"n": len(g), "mean": float(v.mean()), "se": _cluster_se(v, [dd for dd, _ in g]),
                                   "share_helped": float((v > 0).mean())}
    return rep


def plot_case(lab, seed, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = _setup()
    env = w["fw"].unwrapped
    b_is, _, _, _ = _run(seed, "neutral")
    is_sac, _, recs, tr = _run(seed, "sac", trace=True)
    T, i0, s = env._ticks, env._episode_start, env.side
    t = np.arange(len(T) - i0)
    bid = np.array([T[i0 + k].best_bid for k in t])
    ask = np.array([T[i0 + k].best_ask for k in t])
    qi = np.array([s * (T[i0 + k].bid_sizes[0] - T[i0 + k].ask_sizes[0])
                   / max(T[i0 + k].bid_sizes[0] + T[i0 + k].ask_sizes[0], 1e-12) for k in t])
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})
    a1.plot(t, bid, color="#2a78d6", lw=0.8, label="best bid")
    a1.plot(t, ask, color="#eb6834", lw=0.8, label="best ask")
    trt = np.array(tr)
    if len(trt):
        mk, tk = trt[:, 3] > 0, trt[:, 4] > 0
        tt = trt[:, 0].astype(int).clip(0, len(t) - 1)
        a1.scatter(tt[mk], (bid if s == 1 else ask)[tt[mk]], s=18, color="#1e9e5a", zorder=4, label="maker fills (window)")
        a1.scatter(tt[tk], (ask if s == 1 else bid)[tt[tk]], s=26, marker="x", color="#c0392b", zorder=4,
                   label="taker fills (window)")
    a1.legend(loc="lower left", fontsize=8, ncol=2)
    a1.set_title(f"tune seed {seed} ({lab}): {'buy' if s == 1 else 'sell'}, SAC L2 IS {is_sac:.2f} vs neutral {b_is:.2f} bps")
    a2.step([r["t"] for r in recs], [r["mult"] for r in recs], where="post", color="#7b3fbf")
    a2.axhline(1.0, color="#8d8b85", lw=0.6)
    a2.set_ylabel("SAC pace\nmultiplier")
    a3.plot(t, qi, color="#52514e", lw=0.6)
    a3.axhline(0, color="#8d8b85", lw=0.6)
    a3.set_ylabel("queue imbalance\n(>0 against us)")
    a3.set_xlabel("ticks (100 ms)")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return {"label": lab, "seed": seed, "png": out_png, "sac_is": is_sac, "neutral_is": b_is}


def main(workers):
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(audit_seed, [SEED0 + i for i in range(N)], chunksize=1)
    rep = analyse(rows)
    d = sorted(rows, key=lambda r: r["SAC"] - r["B"])
    rng = np.random.default_rng(0)
    cases = [plot_case(lab, r["seed"], f"{OUT_DIR}/old_sac_{lab}_{r['seed']}.png")
             for lab, r in (("sac_best", d[0]), ("sac_worst", d[-1]), ("random", rows[int(rng.integers(len(rows)))]))]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/old_sac_summary.json", "w") as fo:
        json.dump({"report": rep, "cases": cases, "seconds": time.time() - t0}, fo, indent=1)
    with open("/tmp/review_checks/t7_audit_old_sac_rows.json", "w") as fo:
        json.dump(rows, fo)
    print(json.dumps(rep, indent=1))
    print("cases:", cases, "done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
