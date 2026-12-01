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

AMENDMENT (written after Stage 1, before any tune run; replaces Stages 2-4, which were never run):
  Stage 1 (results/t6_stage1.json, n = 600 FIT episodes) met the futility bar: cross-fit saving -0.108 bps
  (SE 0.020). But the shuffled-label cross-fit saved -0.114 bps (SE 0.021): the classifier learned nothing beyond
  "defer most top-ups" (it deferred 84% of events), and the plain "always defer" arms did as well or better:
  5 s -0.060 (SE 0.014), 10 s -0.087 (0.016), 20 s -0.144 (0.024). The Stage-2 classifier would also have
  failed its own random-deferral placebo. So the classifier is dropped and ONE fixed rule is tested instead:
    W20 = DeferExecutor with decide = 20 s at EVERY top-up event (k fixed from Stage 1, FIT days only).
  Caveats fixed now: 20 s was the largest wait tried and the gain was still growing with k, so 20 s is the
  grid edge, not a tuned optimum; and a related rule (fill-gated top-up skipping, R2) failed on tune before.
  W-TUNE, once: tune days 2025-06-01 .. 07-15, seeds 8,600,000+, n = 300; arms B (the canonical re-peg
    executor) and W20; impact off and I1. PASS only if W20 - B < 0 by more than 2 day-clustered SE (off) and
    the I1 difference has the same sign. Reported, no pass rule: SD and 95th percentile of IS, maker / taker /
    forced shares, top-ups and deferrals per episode.
  W-VAL, once, only if W-TUNE passes: val days, fresh seeds 5,600,000+, n = 500; arms B, W20, A (same-schedule
    TWAP = the naive executor that never re-pegs) and Aold (TWAPPolicy(10), report only); off and I1.
    Claim "W20 improves the system" only if W20 - B < 0 by more than 2 SE (off).

usage: python -I benchmarks/t6_topup.py identity
       python -I benchmarks/t6_topup.py stage1 <n> <workers> <out.json>   (rows also stream to <out.json>l)
       python -I benchmarks/t6_topup.py w_identity
       python -I benchmarks/t6_topup.py w_run tune 300 <workers> results/t6_w20_tune.json
       python -I benchmarks/t6_topup.py w_run val 500 <workers> results/t6_w20_val.json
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
TUNE_DAYS = ("2025-06-01", "2025-07-15")
SEED0 = {"stage1": 9_200_000, "tune": 8_600_000, "val": 5_600_000}
W_TICKS = 200                                   # the amendment's single rule: wait 20 s at every top-up
W_N = {"tune": 300, "val": 500}
W_OUT = {"tune": "results/t6_w20_tune.json", "val": "results/t6_w20_val.json"}
W_ARMS = {"tune": ("B", "W20"), "val": ("Aold", "A", "B", "W20")}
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
    """Env for _A['split'] (default 'fit' = Stage 1). Every episode's day is asserted to be in `allowed`."""
    split = _A.get("split", "fit")
    if _W.get("split") == split:
        return _W
    _W.clear()
    from src.agents.scripted_l3 import NaiveScheduleExecutor
    from src.data.split import load_split
    from src.envs.env_config import load_env_config, window_ticks
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config(CFG)
    train = {d.isoformat() for d in load_split("train")}
    if split == "val":
        v = load_split("val")
        dr, allowed = (v[0].isoformat(), v[-1].isoformat()), {d.isoformat() for d in v}
    else:
        dr = TUNE_DAYS if split == "tune" else FIT_DAYS
        allowed = {d for d in train if dr[0] <= d <= dr[1]}
    fw = make_system_env(cfg, dr, H, LB, None, cache_days=1)
    _W.update(split=split, fw=fw, repeg=fw.l3_model, window=window_ticks(cfg), allowed=allowed,
              naive=NaiveScheduleExecutor(fw.unwrapped, window=window_ticks(cfg)))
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


# ---------------------------------------------------------------------------------------------
# AMENDMENT: the single fixed rule W20, tune once, val once
# ---------------------------------------------------------------------------------------------
def _w_stats(env, is_bps, ex=None):
    q = env.qty_total
    f = env._episode_fills
    maker = sum(x["qty"] for x in f if x.get("is_maker")) / q
    forced = sum(x["qty"] for x in f if x.get("forced")) / q
    return {"is": float(is_bps), "maker": float(maker), "forced": float(forced), "taker": float(1.0 - maker - forced),
            "left": float(env.qty_remaining / q), "topup": int(getattr(ex, "n_topup", 0)),
            "deferred": int(getattr(ex, "n_deferred", 0))}


def w_seed(seed):
    from impact_bench import configs
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    from src.envs.market_impact import parse_impact
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    c = configs()
    out = {"seed": seed}
    for iname, imp in (("off", None), ("I1", c["I1"])):
        env.impact_params = parse_impact(imp)
        r = {}
        for arm in _A["arms"]:
            if arm == "Aold":                                         # report only, as in the headline tables
                env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
                res = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)
                r[arm] = _w_stats(env, res["is_result"].is_total_bps)
                continue
            ex = {"A": w["naive"], "B": w["repeg"],
                  "W20": DeferExecutor(env, w["window"], decide=lambda *_a: W_TICKS)}[arm]
            is_bps, ex = run(fw, w, seed, ex)
            r[arm] = _w_stats(env, is_bps, ex)
            if "day" not in out:
                out["day"] = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000,
                                                       dt.timezone.utc).date().isoformat()
                assert out["day"] in w["allowed"], f"episode day {out['day']} is not in split {_A['split']}"
                assert len(env._ticks) - env._episode_start == H, "episode window is not H ticks"
                out.update(side=int(env.side), qty=float(env.qty_total))
        out[iname] = r
    env.impact_params = None
    return out


def w_summary(rows, arms):
    days = np.array([r["day"] for r in rows])
    s = {}
    for i in ("off", "I1"):
        s[i] = {}
        print(f"  impact {i}:")
        for arm in arms:
            x = np.array([r[i][arm]["is"] for r in rows])
            line = {"is": float(x.mean()), "sd": float(x.std()), "p95": float(np.quantile(x, 0.95))}
            for f in ("maker", "taker", "forced", "left", "topup", "deferred"):
                # Aold (TWAPPolicy) has no executor counters: not 0, not available
                line[f] = float(np.mean([r[i][arm][f] for r in rows])) if arm != "Aold" or f not in ("topup", "deferred") else float("nan")
            for ref in ("A", "B"):
                if ref in arms and arm != ref and arm != "Aold":
                    d = x - np.array([r[i][ref]["is"] for r in rows])
                    line[f"d_vs_{ref}"], line[f"se_vs_{ref}"] = float(d.mean()), _cluster_se(d, days)
            s[i][arm] = line
            dv = "  ".join(f"vs {ref} {line[f'd_vs_{ref}']:+.3f} ({line[f'd_vs_{ref}'] / max(line[f'se_vs_{ref}'], 1e-12):+.1f} SE)"
                           for ref in ("A", "B") if f"d_vs_{ref}" in line)
            print(f"    {arm:<4}: IS {line['is']:6.3f} sd {line['sd']:6.2f} p95 {line['p95']:6.2f}  maker {line['maker']:.3f} "
                  f"taker {line['taker']:.3f} forced {line['forced']:.4f}  topup {line['topup']:.2f} "
                  f"deferred {line['deferred']:.2f}  {dv}")
    return s


def w_run(split, n, workers, out):
    if split not in W_N or n != W_N[split] or out != W_OUT[split]:
        raise SystemExit(f"pre-registered: {split} uses n = {W_N.get(split)} and writes {W_OUT.get(split)}")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: each split is run once")
    if split == "val":
        t = json.load(open(W_OUT["tune"]))
        assert t["split"] == "tune" and len(t["rows"]) == W_N["tune"], "W-TUNE output is not the registered run"
        assert t["w_ticks"] == W_TICKS and tuple(t["arms"]) == W_ARMS["tune"], "W-TUNE used a different rule"
        if not t["decision"]["pass"]:
            raise SystemExit("pre-registered: W20 did not pass tune, so there is no val run")
    _A.update(split=split, arms=W_ARMS[split])
    t0 = time.time()
    seeds = [SEED0[split] + i for i in range(n)]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=25) as pool:
        rows = pool.map(w_seed, seeds, chunksize=1)
    with open(out + ".rows.jsonl", "w") as fl:                       # keep the compute if the summary fails
        for r in rows:
            fl.write(json.dumps(r) + "\n")
    print(f"[W20 {split}] n={len(rows)} on {len(set(r['day'] for r in rows))} days")
    s = w_summary(rows, W_ARMS[split])
    off, i1 = s["off"]["W20"], s["I1"]["W20"]
    sig = bool(off["d_vs_B"] < -2 * off["se_vs_B"])
    if split == "tune":
        dec = {"pass": bool(sig and np.sign(i1["d_vs_B"]) == np.sign(off["d_vs_B"])),
               "W20_minus_B_off": off["d_vs_B"], "se_off": off["se_vs_B"], "W20_minus_B_I1": i1["d_vs_B"]}
    else:
        dec = {"W20_improves_system": sig, "W20_minus_B_off": off["d_vs_B"], "se_off": off["se_vs_B"],
               "W20_minus_B_I1": i1["d_vs_B"], "B_minus_A_off": s["off"]["B"]["d_vs_A"],
               "W20_minus_A_off": off["d_vs_A"]}
    print("  DECISION:", json.dumps(dec))
    with open(out + ".tmp", "w") as fo:                              # atomic: no half-written result file
        json.dump({"split": split, "arms": W_ARMS[split], "w_ticks": W_TICKS, "rows": rows, "summary": s,
                   "decision": dec}, fo)
    os.replace(out + ".tmp", out)
    print("done in", round(time.time() - t0), "s")


def w_identity():
    """(1) FIT: W20 reproduces Stage 1's always_20 arm, B reproduces Stage 1's B (3 seeds, from the JSONL);
    (2) tune split, H = 3000: canonical B and TWAPPolicy(10) reproduce results/latency_tune300.json L0 (10 seeds),
    and the naive arm A never re-pegs; (3) the worker path (w_seed) gives the same B as plain stepping."""
    st = {r["seed"]: r for r in json.load(open("results/t6_stage1.json"))["rows"]}
    _A.update(split="fit", arms=("B", "W20"))
    w = _setup()
    fw, env = w["fw"], w["fw"].unwrapped
    env.impact_params = None
    for seed in range(SEED0["stage1"], SEED0["stage1"] + 3):
        b, _ = run(fw, w, seed, w["repeg"])
        w20, ex = run(fw, w, seed, DeferExecutor(env, w["window"], decide=lambda *_a: W_TICKS))
        print(f"  FIT seed {seed}: B diff {b - st[seed]['B']:+.1e}  W20-B {w20 - b:+.4f} vs stage1 always_20 "
              f"{st[seed]['always_20']:+.4f}  deferred {ex.n_deferred}")
        assert abs(b - st[seed]["B"]) < 1e-9 and abs((w20 - b) - st[seed]["always_20"]) < 1e-9
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    _A.update(split="tune", arms=("Aold", "A", "B", "W20"))
    w = _setup()
    fw, env = w["fw"], w["fw"].unwrapped
    env.impact_params = None
    rec = {r["seed"]: r for r in json.load(open("results/latency_tune300.json"))["rows"]}
    mism = {"A": 0, "B": 0, "w_seed_B": 0}
    for seed in range(8_200_000, 8_200_010):
        b, _ = run(fw, w, seed, w["repeg"])
        _, nx = run(fw, w, seed, w["naive"])
        assert nx.n_repeg == 0, "same-schedule TWAP must never re-peg"
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        a = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)["is_result"].is_total_bps
        mism["A"] += abs(a - rec[seed]["L0"]["A"]["is"]) > 1e-9
        mism["B"] += abs(b - rec[seed]["L0"]["B"]["is"]) > 1e-9
        ws = w_seed(seed)
        mism["w_seed_B"] += abs(ws["off"]["B"]["is"] - b) > 1e-9 or abs(ws["off"]["Aold"]["is"] - a) > 1e-9
    print(f"  tune split vs results/latency_tune300.json L0 (10 seeds): mismatches {mism}")
    assert not any(mism.values())
    print("w_identity OK")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "identity":
        identity()
    elif mode == "stage1":
        stage1(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif mode == "w_identity":
        w_identity()
    elif mode == "w_run":
        w_run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
