"""T6: at each checkpoint top-up, is it cheaper to cross now or to keep resting k seconds and cross only what
is still missing? (docs/REVIEW_PLAN.md, "T6"). Everything below is fixed BEFORE Stage 1 runs.

System: configs/system_v1.yaml, H = 3000 (5 min), neutral L2 (1.0, 0.5), re-peg executor. 5-minute only: at 1 h
the system is ~98% maker (T14 smoke), so there is nothing to save there.

DeferExecutor(RepegExecutor): identical to the re-peg executor except at a checkpoint where it would top up
(material shortfall). There it asks for k (ticks): k = 0 -> cross now (exactly B). k > 0 -> do not cross; keep
resting and re-pegging; checkpoint top-ups are suppressed until the deadline t + k; at the deadline, cross what
is still missing of the event target (target at the event x q - filled), if material (same rule). Schedule
progress after the event is left to the resting order and the next regular checkpoint, as in B. The resting
order covers the shortfall only roughly (sized when placed, in 20%-of-remaining steps); its coverage
own_qty / shortfall is logged per event ("cover"). A deferral running past the end falls to the final sweep.
In policy mode, suppressed checkpoints are not decisions (decide is not called, nothing is logged).
Wait times k in {5, 10, 20} s: none lands on a checkpoint (checkpoints every 15 s), so a label means "wait
k, then cross what is missing", not "skip a checkpoint".

STAGE 1 -- labels and futility (FIT train days 2025-02-01 .. 05-31 only; seeds 9,200,000+, n = 600; impact off):
  for every top-up event j of plain B and every k in {5, 10, 20} s, rerun the episode deferring ONLY event j by k.
  gain_jk = IS(deferred) - IS(B) for the whole episode (bps; < 0 = deferring is cheaper). The env is
  deterministic, so the run is identical to B up to the event (checked: filled quantity at the event tick).
  Hindsight ceiling per episode = sum_j min(0, min_k gain_jk): CONTEXT ONLY (it picks the best of noisy outcomes
  after the fact, so it is negative even for pure noise). Context arms: "always defer k" for each k.
  FUTILITY RULE (causal): a day-grouped 5-fold cross-fit of the Stage-2 model (per-k HGB regressors on the
  event features) on the Stage-1 events; on each held-out fold, defer event j by k* = argmin_k prediction if that
  prediction < 0, else cross; score with the realised single-event labels, summed per episode. T6 continues only
  if this cross-fitted policy saves >= 0.10 bps per episode AND more than 2 day-clustered SE AND at least
  2 x the expected tune SE (the always-defer arms' paired SE scaled to n = 300). Otherwise T6 stops: no model,
  no tune, no val. A shuffled-label cross-fit (labels permuted across events) is reported as the luck level.
  Caveat: labels are single-event deviations, while a policy defers many events; tune measures the real effect.
  Features at each event are recorded (causal; only ticks <= the decision tick and trailing series):
  side-signed qi1, qi5, micro-price deviation, OFI over 10 / 50 ticks; spread (ticks); realised vol 60 s;
  side-signed taker flow 5 s / 60 s; past mid returns over 10 / 50 / 300 ticks (side-signed); queue ahead of
  our order / level size; our resting size / level size; time since placement; shortfall / remaining;
  shortfall / order; time left. (The optional P(fill) GBM is NOT used: its feature pipeline was built for a
  different config and is not verified against this env.)

STAGES 2-4 (only if Stage 1 passes; fixed now):
  2. FIT-a = Stage-1 events on Feb-Apr days train one HistGradientBoostingRegressor per k (max_iter 300,
     lr 0.05, 31 leaves, l2 1.0, random_state 0) predicting gain_jk (May events are NOT used for training).
     Policy: defer by k* = argmin_k prediction if that prediction < -theta; theta in {0, 0.05, 0.10, 0.20} bps
     chosen by the policy's mean IS (impact off) on fresh FIT-b episodes from an env limited to May days
     (n = 300, seeds 9,300,000+). Placebo: defer at random with the chosen policy's deferral rate and k mix,
     both measured on FIT-b and then fixed; its RNG is seeded per episode (seed) and separate from the env.
     Model, theta and the placebo's rate and mix are committed before tune.
  3. Tune once (seeds 8,600,000+, n = 300; arms B, T6, placebo; impact off and I1). Pass: T6 - B < 0 by more
     than 2 day-clustered SE (off), I1 same sign, and the placebo does NOT beat B by 2 SE.
  4. Val once, only if tune passes (fresh seeds 5,600,000+ on the val days, not the 5,000,000+ episodes used
     by earlier evaluations; n = 500; arms B, T6, same-schedule TWAP, TWAPPolicy report-only; off and I1).
     Claim only if T6 - B < 0 by more than 2 SE. (The 18 val days themselves have been used by earlier
     pre-registered evaluations; only the episodes are fresh.)

usage: python -I benchmarks/t6_topup.py identity
       python -I benchmarks/t6_topup.py stage1 <n> <workers> <out.json>   (rows also stream to <out.json>l)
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

from src.agents.scripted_l3 import (  # noqa: E402
    MIN_TOPUP_FRAC_OF_ORDER, MIN_TOPUP_FRAC_OF_REMAINING, TOUCH_IDX, RepegExecutor, _size_idx,
)
from src.envs.lob_execution_env import ORDER_TYPE_HOLD, ORDER_TYPE_MARKET, TICK_SIZE  # noqa: E402

CFG = "configs/system_v1.yaml"
H, LB = 3000, 10
FIT_DAYS = ("2025-02-01", "2025-05-31")
SEED0 = {"stage1": 9_200_000}
N_STAGE1 = 600
K_SECONDS = (5, 10, 20)
K_TICKS = tuple(int(k * 10) for k in K_SECONDS)
FUTILITY_BPS = 0.10
TUNE_N = 300
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
FEATS = ["qi1", "qi5", "micro_dev", "ofi_10", "ofi_50", "spread_ticks", "rv60", "flow5", "flow60",
         "ret_10", "ret_50", "ret_300", "q_ahead_rel", "own_rel", "since_place_s", "short_rem", "short_q",
         "time_left", "cover"]
_W, _A = {}, {}


# ---------------------------------------------------------------------------------------------
# causal features at the decision tick
# ---------------------------------------------------------------------------------------------
def _level_size(tick, price, side):
    """Visible size at our price on our side of the book (0 if not visible)."""
    prices, sizes = (tick.bid_prices, tick.bid_sizes) if side == 1 else (tick.ask_prices, tick.ask_sizes)
    m = np.abs(np.asarray(prices) - price) < 1e-6
    return float(np.asarray(sizes)[m].sum()) if m.any() else 0.0


def features(env, short, rem, t):
    """Only env._ticks[: i + 1] and trailing series at i are read (i = the current tick)."""
    T, i, s = env._ticks, env._tick_idx, env.side
    tk = T[i]
    qb, qa = float(tk.bid_sizes[0]), float(tk.ask_sizes[0])
    b5, a5 = float(np.sum(tk.bid_sizes[:5])), float(np.sum(tk.ask_sizes[:5]))
    pb, pa, mid = float(tk.best_bid), float(tk.best_ask), float(tk.mid_price)

    def ofi(w):
        lo = max(1, i - w + 1)
        tot, dep = 0.0, 0.0
        for k in range(lo, i + 1):
            p, c = T[k - 1], T[k]
            e = ((c.best_bid >= p.best_bid) * c.bid_sizes[0] - (c.best_bid <= p.best_bid) * p.bid_sizes[0]
                 - (c.best_ask <= p.best_ask) * c.ask_sizes[0] + (c.best_ask >= p.best_ask) * p.ask_sizes[0])
            tot += float(e)
            dep += (c.bid_sizes[0] + c.ask_sizes[0]) / 2.0
        return tot / max(dep / max(1, i + 1 - lo), 1e-12)

    def ret(w):
        p0 = T[max(0, i - w)].mid_price
        return (mid - p0) / p0 * 1e4

    f = {
        "qi1": s * (qb - qa) / max(qb + qa, 1e-12),
        "qi5": s * (b5 - a5) / max(b5 + a5, 1e-12),
        "micro_dev": s * ((pb * qa + pa * qb) / max(qb + qa, 1e-12) - mid) / TICK_SIZE,
        "ofi_10": s * ofi(10), "ofi_50": s * ofi(50),
        "spread_ticks": (pa - pb) / TICK_SIZE,
        "rv60": float(env._rv60s_series[i]) * 1e4,
        "flow5": s * float(env._flow5s_series[i]), "flow60": s * float(env._flow60s_series[i]),
        "ret_10": s * ret(10), "ret_50": s * ret(50), "ret_300": s * ret(300),
        "short_rem": short / rem, "short_q": short / env.qty_total, "time_left": (env.horizon_ticks - t) / env.horizon_ticks,
    }
    if env._resting is not None and env._resting_price is not None:
        lvl = _level_size(tk, env._resting_price, s)
        f["q_ahead_rel"] = float(env._resting.q_ahead) / max(lvl, 1e-9) if lvl > 0 else -1.0
        f["own_rel"] = float(env._resting.own_qty_remaining) / max(lvl, 1e-9) if lvl > 0 else -1.0
        f["since_place_s"] = (i - env._resting_placed_tick_idx) / 10.0 if env._resting_placed_tick_idx is not None else -1.0
        f["cover"] = float(env._resting.own_qty_remaining) / max(short, 1e-12)
    else:
        f["q_ahead_rel"] = f["own_rel"] = f["since_place_s"] = -1.0
        f["cover"] = 0.0
    return [float(f[k]) for k in FEATS]


# ---------------------------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------------------------
class DeferExecutor(RepegExecutor):
    """event = (j, k_ticks): defer only the j-th top-up event by k ticks (label mode);
    decide = f(executor, env, t, short, rem) -> k_ticks (policy mode); neither -> plain B."""

    def __init__(self, env, window, event=None, decide=None, record=False):
        self.event, self.decide, self.record = event, decide, record
        super().__init__(env, fixed_checkpoint_ticks=None, window=window)

    def reset(self) -> None:
        super().reset()
        self.n_events, self.deadline, self.n_deferred, self.tgt_ev = 0, None, 0, None
        self.log = []          # per event: (tick, filled at the event, features or None)

    def act(self) -> np.ndarray:
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        t = e._tick_idx - e._episode_start
        q, rem = e.qty_total, e.qty_remaining
        if rem <= 1e-9 or (t + 1) >= e.horizon_ticks:
            return super().act()
        filled = q - rem
        thr = max(MIN_TOPUP_FRAC_OF_ORDER * q, MIN_TOPUP_FRAC_OF_REMAINING * rem)
        if self.deadline is not None and t >= self.deadline:          # deferral over: cross what is missing
            self.deadline = None
            short = self.tgt_ev * q - filled                          # of the event target, not new schedule
            if (t + 1) % self._c() == 0:                              # (cannot happen for k in 5/10/20 s)
                short = max(short, self._target_now(t) * q - filled)
            if short >= thr:
                self.n_topup += 1
                return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, _size_idx(min(1.0, short / rem))])
        if (t + 1) % self._c() == 0:
            short = self._target_now(t) * q - filled
            if short >= thr:
                if self.deadline is not None:                       # a deferral is running: no top-up
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
                j = self.n_events
                self.n_events += 1
                if self.event is not None:
                    k = self.event[1] if j == self.event[0] else 0
                elif self.decide is not None:
                    k = int(self.decide(self, e, t, short, rem))
                else:
                    k = 0
                self.log.append((int(t), float(filled), features(e, short, rem, t) if self.record else None))
                if k > 0:
                    self.n_deferred += 1
                    self.deadline = t + k
                    self.tgt_ev = self._target_now(t)
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
        return super().act()


# ---------------------------------------------------------------------------------------------
# episodes
# ---------------------------------------------------------------------------------------------
def _setup():
    if _W:
        return _W
    from src.data.split import load_split
    from src.envs.env_config import load_env_config, window_ticks
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config(CFG)
    fw = make_system_env(cfg, FIT_DAYS, H, LB, None, cache_days=1)
    allowed = {d.isoformat() for d in load_split("train") if FIT_DAYS[0] <= d.isoformat() <= FIT_DAYS[1]}
    _W.update(fw=fw, repeg=fw.l3_model, window=window_ticks(cfg), allowed=allowed)
    return _W


def run(fw, w, seed, ex):
    """One episode of the system with executor `ex` (neutral L2). Returns IS (bps) and the executor."""
    fw.l3_model = ex
    try:
        fw.reset(seed=seed)
        ex.reset()
        while True:
            _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
            if term or trunc:
                break
    finally:
        fw.l3_model = w["repeg"]
    return float(info["implementation_shortfall"].is_total_bps), ex


def stage1_seed(seed):
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    env.impact_params = None
    base_is, bex = run(fw, w, seed, DeferExecutor(env, w["window"], record=True))
    day = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
    assert day in w["allowed"], f"{day} is not a FIT day"
    q = env.qty_total
    f = env._episode_fills
    out = {"seed": seed, "day": day, "side": int(env.side), "qty": float(q), "B": base_is,
           "B_maker": float(sum(x["qty"] for x in f if x.get("is_maker")) / q), "n_events": bex.n_events, "events": []}
    for j, (t_ev, filled_ev, feats) in enumerate(bex.log):
        ev = {"j": j, "t": t_ev, "filled": filled_ev / q, "x": feats, "gain": {}}
        for ks, kt in zip(K_SECONDS, K_TICKS):
            is_k, aex = run(fw, w, seed, DeferExecutor(env, w["window"], event=(j, kt)))
            # identical path up to the event: same tick and same filled quantity at event j
            assert aex.log[j][0] == t_ev and abs(aex.log[j][1] - filled_ev) < 1e-9, "path differs before the event"
            ev["gain"][str(ks)] = is_k - base_is
        out["events"].append(ev)
    for ks, kt in zip(K_SECONDS, K_TICKS):
        out[f"always_{ks}"] = run(fw, w, seed, DeferExecutor(env, w["window"], decide=lambda *_a, kt=kt: kt))[0] - base_is
    return out


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def crossfit(rows, shuffle=False, folds=5):
    """Day-grouped K-fold cross-fit of the Stage-2 policy (theta = 0) on Stage-1 events; returns the realised
    per-episode saving (sum of the chosen single-event labels) for every episode, and the deferral rate."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    days = sorted({r["day"] for r in rows})
    rng = np.random.default_rng(1)
    fold_of = {d: i % folds for i, d in enumerate(rng.permutation(days))}
    X = np.array([ev["x"] for r in rows for ev in r["events"]], dtype=float)
    G = np.array([[ev["gain"][str(k)] for k in K_SECONDS] for r in rows for ev in r["events"]], dtype=float)
    ep = np.array([i for i, r in enumerate(rows) for _ in r["events"]], dtype=int)
    fe = np.array([fold_of[rows[i]["day"]] for i in ep], dtype=int)
    if shuffle:
        G = G[rng.permutation(len(G))]
    pred = np.zeros_like(G)
    for f in range(folds):
        tr, te = fe != f, fe == f
        for kj in range(len(K_SECONDS)):
            m = HistGradientBoostingRegressor(**HGB).fit(X[tr], G[tr, kj])
            pred[te, kj] = m.predict(X[te])
    kbest = pred.argmin(1)
    chosen = np.where(pred.min(1) < 0, G[np.arange(len(G)), kbest], 0.0)
    per_ep = np.zeros(len(rows))
    np.add.at(per_ep, ep, chosen)
    return per_ep, float((pred.min(1) < 0).mean())


def stage1(n, workers, out):
    if n != N_STAGE1:
        raise SystemExit(f"pre-registered n for stage 1 is {N_STAGE1}")
    t0 = time.time()
    seeds = [SEED0["stage1"] + i for i in range(n)]
    rows = []
    with open(out + "l", "w") as fl, mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        for r in pool.imap_unordered(stage1_seed, seeds, chunksize=1):
            fl.write(json.dumps(r) + "\n")
            fl.flush()
            rows.append(r)
    rows.sort(key=lambda r: r["seed"])
    days = np.array([r["day"] for r in rows])
    ceil = np.array([sum(min(0.0, min(ev["gain"].values())) for ev in r["events"]) for r in rows])
    gains = {k: np.array([ev["gain"][str(k)] for r in rows for ev in r["events"]]) for k in K_SECONDS}
    best_k = np.array([min(ev["gain"].values()) for r in rows for ev in r["events"]])
    cf, cf_rate = crossfit(rows)
    cf_sh, _ = crossfit(rows, shuffle=True)
    always_se = {k: _cluster_se(np.array([r[f"always_{k}"] for r in rows]), days) for k in K_SECONDS}
    tune_se = float(np.median(list(always_se.values())) * np.sqrt(len(rows) / TUNE_N))
    cf_mean, cf_se = float(cf.mean()), _cluster_se(cf, days)
    summ = {
        "n": len(rows), "days": len(set(days)), "B_mean_is": float(np.mean([r["B"] for r in rows])),
        "B_maker": float(np.mean([r["B_maker"] for r in rows])),
        "events_per_episode": float(np.mean([r["n_events"] for r in rows])),
        "hindsight_ceiling_mean_context_only": float(ceil.mean()), "hindsight_ceiling_se": _cluster_se(ceil, days),
        "share_events_where_waiting_helped": float((best_k < 0).mean()),
        "per_k": {str(k): {"mean_gain": float(g.mean()), "share_negative": float((g < 0).mean())} for k, g in gains.items()},
        "always_defer": {str(k): {"mean": float(np.mean([r[f"always_{k}"] for r in rows])), "se": always_se[k]}
                         for k in K_SECONDS},
        "crossfit_saving_mean": cf_mean, "crossfit_saving_se": cf_se, "crossfit_defer_rate": cf_rate,
        "crossfit_shuffled_mean_luck_level": float(cf_sh.mean()), "crossfit_shuffled_se": _cluster_se(cf_sh, days),
        "expected_tune_se": tune_se,
    }
    go = cf_mean <= -FUTILITY_BPS and cf_mean < -2 * cf_se and cf_mean <= -2 * tune_se
    summ["decision"] = "CONTINUE to stage 2" if go else "STOP: the causal cross-fit saving is below the futility bar"
    json.dump({"summary": summ, "rows": rows, "feats": FEATS, "k_seconds": K_SECONDS}, open(out, "w"))
    print(json.dumps(summ, indent=1))
    print("done in", round(time.time() - t0), "s")


def identity():
    """decide = 0 and event mode with k = 0 must equal plain B exactly; features use no future ticks."""
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    env.impact_params = None
    for seed in range(SEED0["stage1"], SEED0["stage1"] + 10):
        fw.reset(seed=seed)
        w["repeg"].reset()
        while True:
            _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
            if term or trunc:
                break
        b = float(info["implementation_shortfall"].is_total_bps)
        d0, _ = run(fw, w, seed, DeferExecutor(env, w["window"], decide=lambda *_a: 0))
        e0, ex = run(fw, w, seed, DeferExecutor(env, w["window"], event=(0, 0), record=True))
        print(f"  seed {seed}: B {b:.6f}  decide=0 {d0 - b:+.1e}  event k=0 {e0 - b:+.1e}  events {ex.n_events}")
        assert d0 == b and e0 == b
        # causality: features recomputed on a truncated tick list must not change
        if ex.log:
            t_ev = ex.log[0][0]
            fw.reset(seed=seed)
            env._tick_idx = env._episode_start + t_ev
            full = ex.log[0][2]
            ticks = env._ticks
            env._ticks = ticks[: env._tick_idx + 1]
            try:
                r = features(env, full[FEATS.index("short_rem")] * 1.0, 1.0, t_ev)
            finally:
                env._ticks = ticks
            same = [abs(a - b2) < 1e-9 for a, b2, k in zip(full, r, FEATS)
                    if k not in ("short_rem", "short_q", "q_ahead_rel", "own_rel", "since_place_s", "cover")]
            print(f"    truncated-tick features unchanged: {all(same)}")
    print("identity OK")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "identity":
        identity()
    elif mode == "stage1":
        stage1(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
