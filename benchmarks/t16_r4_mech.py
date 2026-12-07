"""T16 (Phase A of Stage C): why does R4 (rest 20% ahead) win? REPORT ONLY, FIT days only. Pre-registered here
(docs/REVIEW_PLAN.md "T16") before any run. Builds on benchmarks/t15_risk.py (its executors, summaries and
statistics are reused unchanged). Val, tune and test are not touched.

ORDERS: FIT-a 9,760,000+ n 500 (the first 300 = the D4 / T15 ladder orders), FIT-b 9,560,000+ n 500 (= D4). Every arm
runs every order in every setting (paired). On the D4 orders the S0 / S1 TWAP, A, B, CONST3 and R4 costs must equal
T15's ladder exactly (asserted in analyse).

SETTINGS (2 x 2 + sensitivity; I1 = calibrated square-root impact, all fills counted, no decay):
  S0 = no impact, latency 0 | IMP = I1, latency 0 | LAT = no impact, latency 1 tick (100 ms) | S1 = I1 + 100 ms.
  Sensitivity (latency 100 ms unless stated): I2 (1/2 x impact), I3 (2 x), I4 (only taker fills move the price),
  I5 (impact decays, half-life 120 s), L2 (I1 + 200 ms).

ARMS (hard deadline 300 s in every arm; the env sweeps any remainder at the horizon):
  TWAP, A (same-schedule TWAP), B, CONST3, R4         as in T15.
  C3-LAND   CONST3, but the final catch-up is sent `latency` ticks before the last tick so it can arrive (CONST3 sends
            it ON the last tick; under latency it arrives after the horizon, is dropped, and the env's forced sweep
            executes the remainder). Identical to CONST3 at latency 0 (asserted).
  C3-DAs    deadline-aware CONST3, soft (b = 30 s): waits and the extension are clipped to end by T - b; at or after
            T - b a material catch-up crosses at once (no new wait); plus LAND. Passive resting continues to the end.
  C3-DAh    hard: C3-DAs, and at T - b everything still left is crossed (the ceiling is lifted for that order).
  R4-DAs    R4 with C3-DAs's deadline handling.
  PACE-a    CONST3 on a compressed TARGET schedule G_a(t) = min(1, G(t) / a), a in {0.9, 0.8, 0.7} (L2 participation
            multiplier 1/a: the target, checkpoints and ceiling all follow it). The hard deadline is unchanged.
  Sensitivity settings run CONST3, R4, C3-LAND and C3-DAs only.
  NOTE FROM THE SELFCHECK (10 FIT orders, before the run): C3-LAND usually leaves the cost unchanged -- the env's
  forced sweep is priced like the last-tick market order. So under latency the "forced" label (cap_f, q_f) largely
  relabels end-of-order taker cost; the readings therefore use taker + forced combined (cap_tf) and term_cost.

PER-ORDER RECORD (each arm, each setting): t15_risk._summ (exact IS decomposition, asserted) plus
  x(t) every 5 s (remaining fraction after that tick's fills); remaining at T - 60 / 30 / 10 s; end-of-order cost
  (term_cost: taker and forced fills on the last tick) and forced share; late non-maker fills (last 30 s, taker AND
  forced, overlapping term_cost: share and cost);
  waits started (tick, planned end, extended end); latency stats incl. dropped_at_horizon; for the S0 CONST3 run the
  order's arrival features (the 31 T9 features at t = 0, size vs depth, hour of day).

PRE-REGISTERED ANALYSES (all report only; "> 2 SE" = day-clustered bootstrap, 1000 resamples; readings that claim "no
difference" report the 2-SE CI and mean "not distinguishable", not "equal"):
  R1 DECOMPOSITION: R4 - CONST3 per setting by component (fees, passive capture, taker capture, forced capture,
     timing; end-of-order cost), and the 2 x 2 interaction (S1 - IMP - LAT + S0) per component.
  R2 MECHANISMS (S0 and S1; S1 primary):
     M3 deadline handling: shares of R4's mean gain reproduced by C3-LAND, C3-DAs, C3-DAh = mean(arm - CONST3) /
       mean(R4 - CONST3) (bootstrap CI; "n/a" if R4's own gain is not > 2 SE); and, as in the expectation, the share
       of R4's EXTRA gain over S0: [(arm - C3)_X - (arm - C3)_S0] / [(R4 - C3)_X - (R4 - C3)_S0]. Latency side
       effects (orders sent, skipped, rejected, dropped) per arm in LAT and S1. R4 - C3-DAs paired. R4-DAs - C3-DAs = R4's gain that
       survives deadline-awareness ("R4 still wins once deadlines are handled" iff its dU < 0 by > 2 SE).
     M2 pace: PACE-a - R4 paired (dmean, dCVaR95, dU). "Pace alone is not worse than R4" iff for some a, dU(PACE - R4)
       is not > 2 SE above 0 (lenient: 3 alphas; "not distinguishable", CIs reported). Exposure (sum x^2 dm^2) and x(t) bands reported per arm.
     M1 passive volume: maker share, fees; per extra passive unit (S0): (markout30_R4 - markout30_C3) / (maker qty
       R4 - maker qty C3) + 3.5 = net value per extra unit.
  R3 INVENTORY AND DEADLINE: x(t) median and 5-95% per arm (S0, S1); remaining at T - 60/30/10 s; end-of-order cost
     by decile of remaining at T - 60 s; waits started in the last 90 s and their end cost.
  R4 ARRIVAL CONDITIONS (S1; conditions known before the order starts): terciles cut on FIT-a of size vs depth,
     rv60, spread_ticks, qi1, ofi_50, log_opp_depth5, and fixed UTC hour bins (0-8, 8-16, 16-24). Per tercile:
     dmean(R4 - CONST3) and dCVaR95 (reported, no reading). (Hour bins: 16-24h minus 0-8h, not ordinal.) "The
     condition changes R4's mean gain" iff top - bottom
     > 2 SE on FIT-a and the same sign > 2 SE on FIT-b. Ex-post drift buckets reported as explanation only.
  R5 EXTRA-FILL QUALITY BY STATE (S0): the R1 per-extra-unit net value per tercile of the same arrival variables.
  R6 SENSITIVITY: R4 - CONST3, C3-LAND - CONST3, C3-DAs - CONST3 (dmean, dCVaR95, dU) in I2, I3, I4, I5, L2.
     "R4's benefit is robust" iff R4's dU < 0 by > 2 SE in every sensitivity setting.
  R7 CASES: 8 FIT-b orders chosen by rule in S1 (2 largest R4 gains vs CONST3, 2 largest losses, 2 nearest the
     median, 2 largest CONST3 end-of-order costs), re-run with tick traces for CONST3, R4 and TWAP (price, our resting
     price, queue ahead, fills, remaining).

DISCLOSED: FIT-b and the first 300 FIT-a orders were already used by T15 / T9 diagnostics to characterise R4, so the
FIT-a -> FIT-b replication is not on fully fresh orders. Markouts (mk30) are truncated at the order's end (slightly
against late extra fills). A blind review (no blockers) led to: the S1 - S0 share, combined taker + forced cost,
latency side effects, a PACE multiplier check, clearing a stale wait after a closing order, 8 cases always.

EXPECTATIONS (stated before the run): latency, not impact, explains most of the larger S1 gain (via the end of the
order); C3-LAND recovers >= half of R4's (S1 - S0) extra mean gain but little of its tail cut; R4 still beats C3-DAs
on U (fees and tail); pace alone cuts the tail at a higher mean cost (R4 dominates on U); R4's mean gain is larger in
calm markets and its tail cut larger in volatile ones; under I5 R4's mean gain shrinks but stays negative.

Usage (repo root):
  .venv/bin/python -I benchmarks/t16_r4_mech.py selfcheck
  .venv/bin/python -I benchmarks/t16_r4_mech.py run 13      # resumable
  .venv/bin/python -I benchmarks/t16_r4_mech.py analyse
T7_SMOKE=1 -> tiny sizes on other FIT orders, scratch outputs.
"""
import json
import os
import sys
import time

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import datetime as dt  # noqa: E402

import numpy as np  # noqa: E402

import t15_risk as T  # noqa: E402
from src.agents.scripted_l3 import TOUCH_IDX  # noqa: E402
from src.envs.lob_execution_env import ORDER_TYPE_MARKET, SIZE_FRACTIONS  # noqa: E402

G, H, L = T.G, T.H, T.L
HZ = L.H                                         # 3000 ticks = 300 s
B_DA = 300                                       # deadline buffer b = 30 s
ALPHAS = (0.9, 0.8, 0.7)
SET_MAIN = ("S0", "IMP", "LAT", "S1")
SET_SENS = ("I2", "I3", "I4", "I5", "L2")
SETS = {"S0": (None, 0), "IMP": ("I1", 0), "LAT": (None, 1), "S1": ("I1", 1),
        "I2": ("I2", 1), "I3": ("I3", 1), "I4": ("I4", 1), "I5": ("I5", 1), "L2": ("I1", 2)}
ARMS_MAIN = (["TWAP", "A", "B", "CONST3", "R4", "C3-LAND", "C3-DAs", "C3-DAh", "R4-DAs"]
             + [f"PACE-{a}" for a in ALPHAS])
ARMS_SENS = ["CONST3", "R4", "C3-LAND", "C3-DAs"]
COND = ["size_depth", "rv60", "spread_ticks", "qi1", "ofi_50", "log_opp_depth5"]
HOURS = ((0, 8), (8, 16), (16, 24))
SEEDS = {"fita": (9_760_000, 500), "fitb": (9_560_000, 500)}
N_BOOT = 1000
D = "/tmp/review_checks/t16"
OUT, FIGS = "results/t16_r4_mech.json", "results/t16"
T15_LADDER = "/tmp/review_checks/t15/ladder.jsonl"
if os.environ.get("T7_SMOKE"):
    SEEDS = {"fita": (9_996_400, 3), "fitb": (9_997_400, 3)}      # not the Phase A orders
    N_BOOT = 50
    D = "/tmp/review_checks/t7smoke/t16"
    OUT, FIGS = f"{D}/t16_r4_mech.json", f"{D}/figs"
RUNS = f"{D}/runs.jsonl"
_CFG = {}


# ------------------------------------------------------------------------------------------------- settings
def _set(env, name):
    from src.envs.market_impact import parse_impact
    if not _CFG:
        from impact_bench import configs
        _CFG.update(configs())
    imp, lat = SETS[name]
    env.impact_params = parse_impact(_CFG[imp] if imp else None)
    env.latency_ticks = int(lat)


def _episode(w, ex, seed, mult=1.0):
    """t7_learn._episode with the neutral L2's participation multiplier as a parameter (PACE arms)."""
    fw = w["fw"]
    fw.l3_model = ex
    try:
        fw.reset(seed=seed)
        ex.reset()
        while True:
            _, _, term, trunc, info = fw.step(np.array([float(mult), 0.5], dtype=np.float32))
            if term or trunc:
                break
    finally:
        fw.l3_model = w["base"]
    env = fw.unwrapped
    day = T._day(env)
    assert day in w["allowed"], f"episode day {day} is not in split {w['split']}"
    assert len(env._ticks) - env._episode_start == HZ
    return float(info["implementation_shortfall"].is_total_bps), day


# ------------------------------------------------------------------------------------------------- executor
class MEx(T.Ex):
    """T15's Ex (CONST3 family) + deadline handling options + wait / market logging + optional tick trace."""

    def __init__(self, env, window, land=False, buf=None, hard=False, feats0=False, trace=False, **kw):
        self.land, self.buf, self.hard, self.feats0, self.trace = bool(land), buf, bool(hard), bool(feats0), bool(trace)
        super().__init__(env, window, **kw)

    def reset(self):
        super().reset()
        self.waits, self.mkts, self.f0, self.tr, self.tg = [], [], None, [], {}

    def _wait_before_topup(self, t, short, rem):
        w = self.topup_wait
        if self.buf is not None:
            w = max(0, min(w, HZ - self.buf - t))
        return w

    def _extend_wait(self, t, short, rem):
        x = self.E
        if self.buf is not None:
            x = max(0, min(x, HZ - self.buf - t))
        return x

    def _market_all(self, e, t):
        self._tag(e, t)
        self.last_t = int(t)
        e.target_ceiling_band = 10.0                       # the cap must not bind on the closing order (restored)
        self.mkts.append(int(t))
        self.deadline, self._extended = None, False        # no stale wait can fire a second order behind this one
        return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, len(SIZE_FRACTIONS) - 1])

    def act(self):
        e = self._e()
        t = e._tick_idx - e._episode_start
        rem, lat = e.qty_remaining, int(getattr(e, "latency_ticks", 0))
        if self.trace:
            tk = e._current_tick()
            self.tr.append((int(t), float(tk.mid_price), float(tk.bid_prices[0]) if len(tk.bid_prices) else None,
                            float(tk.ask_prices[0]) if len(tk.ask_prices) else None,
                            float(e._resting_price) if e._resting is not None else None,
                            float(e._resting.q_ahead / e.qty_total) if e._resting is not None else None,
                            float(e._resting.own_qty_remaining / e.qty_total) if e._resting is not None else None,
                            float(rem / e.qty_total)))
        if t in (1049, 2049):
            self.tg[int(t)] = float(self._target_now(t))
        if self.feats0 and t == 0 and self.f0 is None:
            q = e.qty_total
            self.f0 = self._x(e, 0, max(self._target_now(0) * q, 1e-12))
        if rem > 1e-9 and (t + 1) < e.horizon_ticks:
            busy = getattr(e, "orders_in_flight", None) is not None and e.orders_in_flight()
            if self.hard and self.buf is not None and t >= HZ - self.buf and not busy:
                return self._market_all(e, t)
            if self.land and lat > 0 and t >= HZ - 1 - lat and not busy:
                return self._market_all(e, t)
        before = self.deadline
        out = super().act()
        if before is None and self.deadline is not None:
            self.waits.append([int(t), int(self.deadline)])
        elif before is not None and self.deadline is not None and self.deadline != before and self.waits:
            self.waits[-1].append(int(self.deadline))
        if int(out[0]) == ORDER_TYPE_MARKET:
            self.mkts.append(int(t))
        return out


class _Trace:
    """Tick trace for the TWAP policy (same fields as MEx.trace)."""

    def __init__(self, inner):
        self.inner, self.tr = inner, []

    def reset(self):
        self.inner.reset()
        self.tr = []

    @property
    def nf(self):
        return self.inner.nf

    @property
    def fill_t(self):
        return self.inner.fill_t

    def act(self, env, info):
        t = env._tick_idx - env._episode_start
        tk = env._current_tick()
        self.tr.append((int(t), float(tk.mid_price), float(tk.bid_prices[0]) if len(tk.bid_prices) else None,
                        float(tk.ask_prices[0]) if len(tk.ask_prices) else None,
                        float(env._resting_price) if env._resting is not None else None,
                        float(env._resting.q_ahead / env.qty_total) if env._resting is not None else None,
                        float(env._resting.own_qty_remaining / env.qty_total) if env._resting is not None else None,
                        float(env.qty_remaining / env.qty_total)))
        return self.inner.act(env, info)


# ------------------------------------------------------------------------------------------------- summaries
def _summ(env, ex, is_bps):
    o = T._summ(env, ex, is_bps)
    i0, s, arr, q = env._episode_start, env.side, env.arrival_price, env.qty_total
    n = len(env._ticks) - i0
    filled = np.zeros(n)
    late_q = late_c = 0.0
    for f, t in zip(env._episode_fills, ex.fill_t):
        tt = min(t, n - 1)
        filled[tt] += f["qty"] / q
        if tt >= n - 300 and not f.get("is_maker"):
            m = env._ticks[i0 + tt].mid_price
            late_q += f["qty"] / q
            late_c += f["qty"] / q * (s * (f["price"] - m) / arr * 1e4 + T.TK0)
    R = 1.0 - np.cumsum(filled)
    assert abs(R[-1]) < 1e-6, R[-1]
    assert abs(float(np.mean(R[:-1])) - o["xbar"]) < 1e-9
    o.update(cap_tf=o["cap_t"] + o["cap_f"], q_tf=o["q_t"] + o["q_f"],
             xpath=[round(float(R[k]), 4) for k in range(0, n, 50)],
             r600=float(R[n - 1 - 600]), r300=float(R[n - 1 - 300]), r100=float(R[n - 1 - 100]),
             late_q=late_q, late_c=late_c)
    st = getattr(env, "_latency_stats", None) or {}
    if getattr(env, "latency_ticks", 0) > 0:
        o["lat"] = {k: int(st.get(k, 0)) for k in ("sent", "limit_skipped", "replace_rejected", "dropped_at_horizon")}
    return o


def _run_ex(w, seed, setting, mult=1.0, **kw):
    env = w["fw"].unwrapped
    band = env.target_ceiling_band
    _set(env, setting)
    ex = MEx(env, w["window"], **kw)
    try:
        is_bps, day = _episode(w, ex, seed, mult)
    finally:
        env.target_ceiling_band = band
    G.Rec._tag(ex, env, ex.last_t + 1)
    o = _summ(env, ex, is_bps)
    o["waits"], o["mkts"] = ex.waits, ex.mkts
    if ex.f0 is not None:
        o["f0"] = [float(v) for v in ex.f0]
        o["size_depth"] = float(env._scenario_depth_ratio)
        o["hour"] = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).hour
    return is_bps, day, ex, o


def _run_naive(w, seed, setting):
    env = w["fw"].unwrapped
    _set(env, setting)
    ex = T._TagNaive(env, window=w["window"])
    is_bps, day = _episode(w, ex, seed)
    G.Rec._tag(ex, env, ex.last_t + 1)
    return is_bps, day, _summ(env, ex, is_bps)


def _run_twap(w, seed, setting, trace=False):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    env = w["fw"].unwrapped
    _set(env, setting)
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    pol = T._TagPol(TWAPPolicy(n_slices=10))
    drv = _Trace(pol) if trace else pol
    res = run_episode(env, drv, seed=seed, horizon_ticks=HZ)
    G.Rec._tag(pol, env, pol.last_t + 1)
    day = T._day(env)
    assert day in w["allowed"], f"episode day {day} is not in split {w['split']}"
    is_bps = float(res["is_result"].is_total_bps)
    o = _summ(env, pol, is_bps)
    if trace:
        o["trace"] = drv.tr
    return is_bps, day, o


ARM_KW = {"CONST3": {}, "R4": {"const": 4}, "B": {"W": 0, "E": 0},
          "C3-LAND": {"land": True}, "C3-DAs": {"land": True, "buf": B_DA},
          "C3-DAh": {"land": True, "buf": B_DA, "hard": True}, "R4-DAs": {"const": 4, "land": True, "buf": B_DA}}
ARM_KW.update({f"PACE-{a}": {"_mult": 1.0 / a} for a in ALPHAS})


def _arm(w, seed, setting, arm, **extra):
    if arm == "TWAP":
        return _run_twap(w, seed, setting, trace=extra.get("trace", False))[1:]
    if arm == "A":
        return _run_naive(w, seed, setting)[1:]
    kw = dict(ARM_KW[arm])
    mult = kw.pop("_mult", 1.0)
    kw.update(extra)
    _, day, ex, o = _run_ex(w, seed, setting, mult=mult, **kw)
    if extra.get("trace"):
        o["trace"] = ex.tr
    return day, o


def order_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    out = {"seed": seed, "split": split}
    try:
        for st in SET_MAIN + SET_SENS:
            arms = ARMS_MAIN if st in SET_MAIN else ARMS_SENS
            r = {}
            for a in arms:
                extra = {"feats0": True} if (st == "S0" and a == "CONST3") else {}
                day, r[a] = _arm(w, seed, st, a, **extra)
                out["day"] = day
            out[st] = r
        c = out["S0"]["CONST3"]
        out["f0"], out["size_depth"], out["hour"] = c.pop("f0"), c.pop("size_depth"), c.pop("hour")
    finally:
        _set(env, "S0")
    return out


def _tasks():
    return [(sp, s0 + i) for sp, (s0, n) in SEEDS.items() for i in range(n)]


def run(workers):
    os.makedirs(D, exist_ok=True)
    T._drive(RUNS, _tasks(), order_seed, workers)


# ------------------------------------------------------------------------------------------------- selfcheck
def selfcheck():
    t0 = time.time()
    w = L._setup("fita")
    env = w["fw"].unwrapped
    s0 = 9_760_000
    try:
        for st in ("S0", "S1"):                                    # MEx defaults are T15's executors exactly
            for arm, kw in (("CONST3", {}), ("R4", {"const": 4}), ("B", {"W": 0, "E": 0})):
                a = T._run(w, s0, st, **kw)[3]["is"]
                b = _arm(w, s0, st, arm)[1]["is"]
                assert a == b, (st, arm, a, b)
            assert T._run_twap(w, s0, st)[2]["is"] == _arm(w, s0, st, "TWAP")[1]["is"]
            assert T._run_naive(w, s0, st)[2]["is"] == _arm(w, s0, st, "A")[1]["is"]
        for st in ("S0", "IMP"):                                   # LAND is CONST3 at latency 0
            assert _arm(w, s0, st, "C3-LAND")[1]["is"] == _arm(w, s0, st, "CONST3")[1]["is"], st
        for st in SETS:                                            # settings are what they say
            _set(env, st)
            imp, lat = SETS[st]
            assert env.latency_ticks == lat and ((env.impact_params is None) == (imp is None)), st
        from impact_bench import configs
        from src.envs.market_impact import parse_impact
        for st in SETS:
            _set(env, st)
            imp = SETS[st][0]
            assert env.impact_params == (parse_impact(configs()[imp]) if imp else None), st
        _set(env, "S0")
        # PACE with multiplier 1 is CONST3; with 1/0.8 the target is compressed (reaches 1 at 0.8 T)
        assert _run_ex(w, s0, "S0", mult=1.0)[3]["is"] == _arm(w, s0, "S0", "CONST3")[1]["is"]
        from src.envs.wrappers import l2_target
        assert abs(l2_target(int(0.8 * HZ) - 50, HZ, 50, 1 / 0.8, end_of_window=True) - 1.0) < 1e-9
        assert l2_target(int(0.4 * HZ) - 50, HZ, 50, 1 / 0.8, end_of_window=True) == 0.5
        ex7 = _run_ex(w, s0, "S0", mult=1 / 0.7)[2]                # the multiplier reaches the executor's target
        assert all(abs(ex7.tg[k] - min(1.0, (k + 1) / HZ / 0.7)) < 1e-6 for k in (1049, 2049)), ex7.tg  # window end k+1
        assert "dropped_at_horizon" in env._latency_stats
        n_drop = n_fix = n_da = n_tot = 0
        for i in range(10):
            s = s0 + i
            for st in ("LAT", "S1"):
                c3 = _arm(w, s, st, "CONST3")[1]
                ld = _arm(w, s, st, "C3-LAND")[1]
                if c3["lat"]["dropped_at_horizon"] > 0:
                    n_drop += 1
                    n_fix += int(ld["lat"]["dropped_at_horizon"] == 0)
                da = _arm(w, s, st, "C3-DAs")[1]
                assert all(wt[-1] <= HZ - B_DA for wt in da["waits"]), da["waits"]
                dh = _arm(w, s, st, "C3-DAh")[1]
                done = dh["xpath"][(HZ - B_DA) // 50 + 1]
                n_da += int(done < 1e-6)
                n_tot += 1
                print(f"  seed {s} {st}: CONST3 {c3['is']:.4f} (q_f {c3['q_f']:.3f}, dropped "
                      f"{c3['lat']['dropped_at_horizon']}) LAND {ld['is']:.4f} (q_f {ld['q_f']:.3f}) DAs {da['is']:.4f}"
                      f" DAh {dh['is']:.4f} (left 5 s after T-b {done:.4f})", flush=True)
        print(f"  CONST3 orders with a dropped final order: {n_drop}/{n_tot}; LAND fixed {n_fix} of them; "
              f"DAh done within 5 s of T-b: {n_da}/{n_tot}")
        # a landing order can fill only partly when visible depth runs out; the rest is then swept at the horizon
        assert n_fix >= 0.5 * n_drop and n_da >= 0.8 * n_tot
        if n_drop == 0:
            print("  WARNING: no dropped final order among the check orders; LAND's fix not exercised")
        o = order_seed(("fita", s0 + 1))                           # one full order through the run path
        assert set(o) >= {"S0", "S1", "I5", "L2", "f0"} and len(o["f0"]) == len(H.FEATS9)
        assert len(o["S1"]["CONST3"]["xpath"]) == HZ // 50
        assert o["S1"]["CONST3"]["is"] == T._run(w, s0 + 1, "S1")[3]["is"]
        tw = _arm(w, s0, "S1", "TWAP", trace=True)[1]
        assert len(tw["trace"]) > 100
    finally:
        _set(env, "S0")
    if not os.environ.get("T7_SMOKE"):
        assert os.path.exists(T15_LADDER), "T15 ladder rows needed for the D4 identity check"
    print(f"selfcheck OK in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------- analysis
def _days(rows):
    return np.array([r["day"] for r in rows])


def _v(rows, st, arm, k="is"):
    return np.array([r[st][arm][k] for r in rows], dtype=float)


def _pairU(rows, st, a, b):
    return T._pair(_v(rows, st, a), _v(rows, st, b), _days(rows), N_BOOT)


def _mean_se(x, days):
    x = np.asarray(x, dtype=float)
    return {"mean": float(np.mean(x)), "se": float(T._bse(lambda ix: np.array([np.mean(x[ix])]), days, N_BOOT)[0])}


COMP = ("is", "fees", "cap_m", "cap_t", "cap_f", "cap_tf", "tim", "term_cost", "late_c", "q_m", "q_t", "q_f",
        "q_tf", "xbar", "ac")
LAT_KEYS = ("sent", "limit_skipped", "replace_rejected", "dropped_at_horizon")


def r1_decomp(rows):
    days = _days(rows)
    out = {}
    for st in SET_MAIN:
        out[st] = {k: _mean_se(_v(rows, st, "R4", k) - _v(rows, st, "CONST3", k), days) for k in COMP}
    out["interaction_S1-IMP-LAT+S0"] = {}
    for k in COMP:
        d = {st: _v(rows, st, "R4", k) - _v(rows, st, "CONST3", k) for st in SET_MAIN}
        out["interaction_S1-IMP-LAT+S0"][k] = _mean_se(d["S1"] - d["IMP"] - d["LAT"] + d["S0"], days)
    return out


def _ratio(num, den, days):
    num, den = np.asarray(num), np.asarray(den)
    pt = float(np.mean(num) / np.mean(den)) if abs(np.mean(den)) > 1e-12 else None
    rng = np.random.default_rng(1)
    ud = sorted(set(days))
    by = {u: np.where(days == u)[0] for u in ud}
    bs = []
    for _ in range(N_BOOT):
        ix = np.concatenate([by[u] for u in rng.choice(ud, len(ud))])
        dd = np.mean(den[ix])
        bs.append(np.mean(num[ix]) / dd if abs(dd) > 1e-12 else np.nan)
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return {"share": pt, "ci95": [float(lo), float(hi)]}


def r2_mech(rows):
    days = _days(rows)
    out = {}
    for st in SET_MAIN:
        o = {"vs_const3": {a: _pairU(rows, st, a, "CONST3") for a in ARMS_MAIN if a != "CONST3"}}
        r4 = _v(rows, st, "R4") - _v(rows, st, "CONST3")
        r4g = o["vs_const3"]["R4"]
        sig = r4g["d_mean"] + 2 * r4g["d_mean_se"] < 0
        o["m3_share_of_R4_mean_gain"] = {a: (_ratio(_v(rows, st, a) - _v(rows, st, "CONST3"), r4, days) if sig
                                             else "n/a (R4's mean gain not > 2 SE)")
                                         for a in ("C3-LAND", "C3-DAs", "C3-DAh")}
        if st != "S0":                                     # pre-stated: share of R4's extra gain over S0
            dr4 = r4 - (_v(rows, "S0", "R4") - _v(rows, "S0", "CONST3"))
            o["share_of_R4_extra_gain_vs_S0"] = {
                a: _ratio((_v(rows, st, a) - _v(rows, st, "CONST3")) - (_v(rows, "S0", a) - _v(rows, "S0", "CONST3")),
                          dr4, days) for a in ("C3-LAND", "C3-DAs", "C3-DAh")}
            o["R4_extra_gain_vs_S0"] = _mean_se(dr4, days)
        if SETS[st][1] > 0:                                # latency side effects, per order
            o["latency_stats"] = {a: {k: float(np.mean([r[st][a]["lat"][k] for r in rows])) for k in LAT_KEYS}
                                  for a in ARMS_MAIN}
        o["R4_vs_C3-DAs"] = _pairU(rows, st, "R4", "C3-DAs")
        o["R4-DAs_vs_C3-DAs"] = _pairU(rows, st, "R4-DAs", "C3-DAs")
        o["r4_wins_once_deadlines_handled"] = bool(o["R4-DAs_vs_C3-DAs"]["d_U"] + 2 * o["R4-DAs_vs_C3-DAs"]["d_U_se"] < 0)
        o["pace_vs_R4"] = {f"PACE-{a}": _pairU(rows, st, f"PACE-{a}", "R4") for a in ALPHAS}
        # "not distinguishable from or better than R4" for at least one of 3 alphas (lenient: 3 looks; CIs in pace_vs_R4)
        o["pace_alone_not_worse_than_R4"] = any(p["d_U"] - 2 * p["d_U_se"] <= 0 for p in o["pace_vs_R4"].values())
        o["arms"] = {a: {**T._tail(_v(rows, st, a)),
                         **{k: float(np.mean(_v(rows, st, a, k))) for k in COMP if k != "is"},
                         "U": float(np.mean(_v(rows, st, a)) + T.LAMBDA * T._cvar(_v(rows, st, a)))}
                     for a in ARMS_MAIN}
        if st == "S0":                                     # M1: value per extra passive unit
            dq = _v(rows, st, "R4", "q_m") - _v(rows, st, "CONST3", "q_m")
            dmk = _v(rows, st, "R4", "mk30") - _v(rows, st, "CONST3", "mk30")
            f = lambda ix: np.array([np.sum(dmk[ix]) / np.sum(dq[ix])])   # noqa: E731
            pt = float(f(np.arange(len(rows)))[0])
            o["extra_unit_markout30"] = {"value": pt, "se": float(T._bse(f, days, N_BOOT)[0]),
                                         "net_with_fee_saving": pt + (T.TK0 - T.MK0)}
        out[st] = o
    return out


def r3_inventory(rows):
    out = {}
    for st in ("S0", "S1"):
        o = {}
        for a in ARMS_MAIN:
            X = np.array([r[st][a]["xpath"] for r in rows])
            o[a] = {"x_median": np.median(X, 0).round(4).tolist(), "x_p05": np.quantile(X, 0.05, 0).round(4).tolist(),
                    "x_p95": np.quantile(X, 0.95, 0).round(4).tolist(),
                    **{k: float(np.mean(_v(rows, st, a, k))) for k in ("r600", "r300", "r100", "late_q", "late_c",
                                                                        "term_cost", "q_f")}}
        for a in ("CONST3", "R4", "C3-DAs"):                   # end cost by decile of remaining at T - 60 s
            r6, tc = _v(rows, st, a, "r600"), _v(rows, st, a, "term_cost")
            qs = np.unique(np.quantile(r6, np.linspace(0, 1, 11)))
            b = np.clip(np.searchsorted(qs, r6, side="right") - 1, 0, len(qs) - 2)
            o[a]["end_cost_by_r600_decile"] = [{"r600_mean": float(r6[b == k].mean()), "end_cost": float(tc[b == k].mean()),
                                                "n": int((b == k).sum())} for k in range(len(qs) - 1) if (b == k).any()]
        late = [r[st]["CONST3"] for r in rows]
        lw = np.array([any(wt[0] >= HZ - 900 for wt in c["waits"]) for c in late])
        tc = np.array([c["term_cost"] for c in late])
        o["CONST3_late_wait"] = {"share_orders": float(lw.mean()),
                                 "end_cost_with": float(tc[lw].mean()) if lw.any() else None,
                                 "end_cost_without": float(tc[~lw].mean()) if (~lw).any() else None}
        out[st] = o
    return out


def _cond_values(rows):
    cols = H.FEATS9                                # the arrival features (no resting offset)
    vals = {"size_depth": np.array([r["size_depth"] for r in rows])}
    for v in COND[1:]:
        vals[v] = np.array([r["f0"][cols.index(v)] for r in rows], dtype=float)
    return vals


def r4_conditions(rows):
    days, sp = _days(rows), np.array([r["split"] for r in rows])
    fa, fb = sp == "fita", sp == "fitb"
    r4s1, c3s1 = _v(rows, "S1", "R4"), _v(rows, "S1", "CONST3")
    d = r4s1 - c3s1
    dq = _v(rows, "S0", "R4", "q_m") - _v(rows, "S0", "CONST3", "q_m")
    dmk = _v(rows, "S0", "R4", "mk30") - _v(rows, "S0", "CONST3", "mk30")
    out, extra = {}, {}

    def cells(b, nb):
        res = {}
        for name, m in (("fita", fa), ("fitb", fb)):
            cs = []
            for k in range(nb):
                ix = np.where(m & (b == k))[0]
                if len(ix) < 10:
                    cs.append(None)
                    continue
                r4c, c3c = r4s1[ix], c3s1[ix]
                cs.append({"n": int(len(ix)), "dmean": float(d[ix].mean()),
                           "dcvar95": T._cvar(r4c) - T._cvar(c3c),
                           "extra_unit_net": float(np.sum(dmk[ix]) / np.sum(dq[ix]) + (T.TK0 - T.MK0))
                           if abs(np.sum(dq[ix])) > 1e-9 else None})
            res[name] = cs
            if cs[0] and cs[-1]:
                sub = np.where(m)[0]                       # bootstrap the days of this split only
                ds, bs = d[sub], b[sub]

                def f(ix, ds=ds, bs=bs, nb=nb):
                    hi, lo = ix[bs[ix] == nb - 1], ix[bs[ix] == 0]
                    return np.array([ds[hi].mean() - ds[lo].mean()]) if len(hi) and len(lo) else np.array([np.nan])
                res[name + "_top_minus_bottom"] = float(f(np.arange(len(sub)))[0])
                res[name + "_se"] = float(T._bse(f, days[sub], N_BOOT)[0])
        return res

    vals = _cond_values(rows)
    for v in COND:
        x = vals[v]
        cuts = np.unique(np.quantile(x[fa], [1 / 3, 2 / 3]))
        b = np.digitize(x, cuts, right=True)
        res = cells(b, len(cuts) + 1)
        res["cuts"] = cuts.tolist()
        ta, tb = res.get("fita_top_minus_bottom"), res.get("fitb_top_minus_bottom")
        res["condition_changes_gain"] = (bool(ta is not None and tb is not None and abs(ta) > 2 * res["fita_se"]
                                              and np.sign(ta) == np.sign(tb) and abs(tb) > 2 * res["fitb_se"]))
        out[v] = res
    hr = np.array([r["hour"] for r in rows])
    b = np.array([next(k for k, (lo, hi) in enumerate(HOURS) if lo <= h < hi) for h in hr])
    res = cells(b, len(HOURS))
    ta, tb = res.get("fita_top_minus_bottom"), res.get("fitb_top_minus_bottom")
    res["condition_changes_gain"] = (bool(ta is not None and tb is not None and abs(ta) > 2 * res["fita_se"]
                                          and np.sign(ta) == np.sign(tb) and abs(tb) > 2 * res["fitb_se"]))
    out["hour_utc"] = res
    tc = _v(rows, "S1", "CONST3", "tim")                         # ex-post explanation only
    q = np.quantile(tc, [0.2, 0.8, 0.95])
    extra["by_expost_drift"] = {nm: {"n": int(m.sum()), "dmean": float(d[m].mean()),
                                     "dtim": float((_v(rows, "S1", "R4", "tim") - tc)[m].mean()),
                                     "share_R4_worse": float((d[m] > 0).mean())}
                                for nm, m in (("best20", tc <= q[0]), ("mid60", (tc > q[0]) & (tc <= q[1])),
                                              ("worst20", tc > q[1]), ("worst5", tc > q[2]))}
    return {"by_condition": out, **extra}


def r6_sens(rows):
    out = {}
    for st in SET_SENS + ("S1",):
        out[st] = {a: _pairU(rows, st, a, "CONST3") for a in ("R4", "C3-LAND", "C3-DAs")}
    out["r4_benefit_robust"] = all(out[st]["R4"]["d_U"] + 2 * out[st]["R4"]["d_U_se"] < 0 for st in SET_SENS)
    return out


def _cases(rows):
    fb = [r for r in rows if r["split"] == "fitb"]
    d = np.array([r["S1"]["R4"]["is"] - r["S1"]["CONST3"]["is"] for r in fb])
    endc = np.array([r["S1"]["CONST3"]["term_cost"] for r in fb])
    o = np.argsort(d)
    med = np.argsort(np.abs(d - np.median(d)))
    pick = []
    for lab, order in (("R4 best", o), ("R4 worst", o[::-1]), ("median", med), ("CONST3 end cost", np.argsort(endc)[::-1])):
        k = 0
        for i in order:                                    # next candidate when categories overlap: always 2 each
            if k == 2:
                break
            if fb[i]["seed"] not in [p[1] for p in pick]:
                pick.append((lab, fb[i]["seed"]))
                k += 1
    return pick


def r7_traces(rows):
    w = L._setup("fitb")
    env = w["fw"].unwrapped
    res = []
    try:
        for lab, seed in _cases(rows):
            tr = {}
            for a in ("CONST3", "R4", "TWAP"):
                _, o = _arm(w, seed, "S1", a, trace=True)
                ref = next(r for r in rows if r["seed"] == seed)["S1"][a]["is"]
                assert o["is"] == ref, (seed, a, o["is"], ref)
                tr[a] = {"trace": o["trace"], "is": o["is"], "mkts": o.get("mkts", []), "waits": o.get("waits", []),
                         "xpath": o["xpath"]}
            res.append({"label": lab, "seed": int(seed), "side": int(env.side), "arms": tr})
    finally:
        _set(env, "S0")
    return res


def _identity_t15(rows):
    if not os.path.exists(T15_LADDER):
        return {"checked": 0, "note": "T15 ladder rows not present (smoke)"}
    lad = {r["seed"]: r for r in T._load(T15_LADDER)}
    n = 0
    for r in rows:
        if r["seed"] in lad:
            for st in ("S0", "S1"):
                for a in ("TWAP", "A", "B", "CONST3", "R4"):
                    assert r[st][a]["is"] == lad[r["seed"]][st][a]["is"], (r["seed"], st, a)
            n += 1
    if not os.environ.get("T7_SMOKE"):
        assert n == 800, n
    return {"checked_orders": n, "arms": ["TWAP", "A", "B", "CONST3", "R4"], "settings": ["S0", "S1"]}


COL = T.COL


def _figs(rep, rows, traces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    blue, orange, aqua, grey = COL["blue"], COL["orange"], COL["aqua"], "#9a9a9a"
    # F1 decomposition by setting
    comps = [("fees", "fees"), ("cap_m", "passive price"), ("cap_tf", "taker price incl. end sweep"), ("tim", "timing")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    xs = np.arange(len(SET_MAIN))
    wdt = 0.19
    pal = [blue, aqua, orange, grey]
    for j, (k, lab) in enumerate(comps):
        m = [rep["R1"][st][k]["mean"] for st in SET_MAIN]
        e = [2 * rep["R1"][st][k]["se"] for st in SET_MAIN]
        ax.bar(xs + (j - 1.5) * wdt, m, wdt * 0.9, yerr=e, color=pal[j], label=lab, capsize=2)
    ax.plot(xs, [rep["R1"][st]["is"]["mean"] for st in SET_MAIN], "k_", ms=28, mew=2, label="total")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xticks(xs, ["no impact,\nno latency", "impact only", "latency only", "impact +\nlatency"])
    ax.set_ylabel("R4 minus CONST3 (bps, +-2 SE)")
    ax.set_title("Where R4's saving comes from (FIT orders)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/decomposition_2x2.png", dpi=130)
    plt.close(fig)
    # F2 mechanisms: mean vs CVaR95 relative to CONST3
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, st, ttl in ((axs[0], "S0", "No impact, no latency"), (axs[1], "S1", "Impact + 100 ms latency")):
        vs = rep["R2"][st]["vs_const3"]
        for a, p in vs.items():
            c = blue if a.startswith("R4") else (orange if a.startswith("C3") else (aqua if a.startswith("PACE") else grey))
            ax.errorbar(p["d_mean"], p["d_cvar95"], xerr=2 * p["d_mean_se"], yerr=2 * p["d_cvar95_se"], fmt="o",
                        color=c, ms=5, capsize=2, lw=0.8)
            dy = -11 if a in ("R4-DAs", "C3-LAND", "PACE-0.8") else 4     # near-coincident pairs: one label below
            ax.annotate(a, (p["d_mean"], p["d_cvar95"]), textcoords="offset points", xytext=(4, dy), fontsize=8)
        ax.plot(0, 0, "ks", ms=5)
        ax.annotate("CONST3", (0, 0), textcoords="offset points", xytext=(-8, -12), fontsize=8, ha="right")
        ax.axhline(0, color="#ccc", lw=0.8)
        ax.axvline(0, color="#ccc", lw=0.8)
        ax.set_xlabel("mean cost vs CONST3 (bps)")
        ax.set_ylabel("CVaR95 vs CONST3 (bps)")
        ax.set_title(ttl)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Separating the mechanisms (lower-left is better; +-2 SE)")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/mechanisms.png", dpi=130)
    plt.close(fig)
    # F3 inventory paths (S1)
    tt = np.arange(0, HZ, 50) / 10
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for a, c in (("TWAP", grey), ("CONST3", orange), ("R4", blue), ("C3-DAs", COL["magenta"]), ("PACE-0.8", aqua)):
        p = rep["R3"]["S1"][a]
        ax.plot(tt, p["x_median"], color=c, lw=1.8, label=a)
        ax.fill_between(tt, p["x_p05"], p["x_p95"], color=c, alpha=0.08)
    ax.plot(tt, 1 - np.minimum(1, (np.arange(0, HZ, 50) + 50) / HZ), "k:", lw=1, label="target schedule")
    ax.set_xlabel("seconds into the order")
    ax.set_ylabel("share of the order still to do")
    ax.set_title("Remaining inventory, impact + latency (median, 5-95% band)")
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/inventory_paths.png", dpi=130)
    plt.close(fig)
    # F4 sensitivity
    fig, ax = plt.subplots(figsize=(9, 4))
    sts = list(SET_SENS) + ["S1"]
    for j, (a, c) in enumerate((("R4", blue), ("C3-LAND", orange), ("C3-DAs", COL["magenta"]))):
        m = [rep["R6"][st][a]["d_U"] for st in sts]
        e = [2 * rep["R6"][st][a]["d_U_se"] for st in sts]
        ax.bar(np.arange(len(sts)) + (j - 1) * 0.26, m, 0.24, yerr=e, color=c, label=a, capsize=2)
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xticks(np.arange(len(sts)), ["impact x0.5", "impact x2", "taker-only\nimpact", "decaying\nimpact",
                                        "200 ms", "base (I1,\n100 ms)"])
    ax.set_ylabel("U = mean + 0.1 CVaR95 vs CONST3 (bps)")
    ax.set_title("Robustness of the gain (+-2 SE)")
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/sensitivity.png", dpi=130)
    plt.close(fig)
    # F5 arrival conditions
    cond = rep["R4"]["by_condition"]
    names = COND + ["hour_utc"]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6), sharey=True)
    for ax, v in zip(axs.ravel(), names):
        res = cond[v]
        for off, sp, c in ((-0.18, "fita", blue), (0.18, "fitb", orange)):
            cs = res[sp]
            ax.bar([k + off for k in range(len(cs))], [x["dmean"] if x else 0 for x in cs], 0.34, color=c, label=sp)
        ax.axhline(0, color="#555", lw=0.8)
        ax.set_title(v + (" *" if res["condition_changes_gain"] else ""), fontsize=9)
        ax.set_xticks(range(len(res["fita"])), ["0-8h", "8-16h", "16-24h"] if v == "hour_utc"
                      else ["low", "mid", "high"][:len(res["fita"])])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0, 0].set_ylabel("R4 - CONST3 mean (bps)")
    axs[1, 0].set_ylabel("R4 - CONST3 mean (bps)")
    axs[0, 0].legend(frameon=False, fontsize=8)
    axs.ravel()[-1].axis("off")
    fig.suptitle("R4's mean gain by condition known at arrival (impact + latency; * = replicated FIT-a -> FIT-b)")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/arrival_conditions.png", dpi=130)
    plt.close(fig)
    # F6 case traces
    for k, case in enumerate(traces):
        fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        tr = np.array([(r[0], r[1]) for r in case["arms"]["CONST3"]["trace"]])
        m0 = tr[0, 1]
        axs[0].plot(tr[:, 0] / 10, (tr[:, 1] - m0) / m0 * 1e4 * case["side"], color="#444", lw=0.8,
                    label="mid (+ = against us)")
        for a, c in (("CONST3", orange), ("R4", blue), ("TWAP", grey)):
            trr = case["arms"][a]["trace"]
            rp = np.array([(r[0], r[4]) for r in trr if r[4] is not None])
            if len(rp):
                axs[0].plot(rp[:, 0] / 10, (rp[:, 1] - m0) / m0 * 1e4 * case["side"], ".", ms=1.2, color=c)
            axs[1].plot(np.arange(0, HZ, 50) / 10, case["arms"][a]["xpath"], color=c, lw=1.6,
                        label=f"{a} ({case['arms'][a]['is']:.1f} bps)")
            for m in case["arms"][a]["mkts"]:
                axs[1].axvline(m / 10, color=c, lw=0.6, alpha=0.5)
        axs[0].set_ylabel("price vs arrival (bps)")
        axs[0].legend(frameon=False, fontsize=8)
        axs[1].set_ylabel("still to do")
        axs[1].set_xlabel("seconds (vertical lines = market orders)")
        axs[1].legend(frameon=False, fontsize=8)
        axs[0].set_title(f"Case {k + 1}: {case['label']} (seed {case['seed']}, impact + latency; dots = our resting price)")
        for ax in axs:
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"{FIGS}/case_{k + 1}.png", dpi=120)
        plt.close(fig)


def analyse():
    rows = T._load(RUNS)
    assert len(rows) == len(_tasks()), (len(rows), len(_tasks()))
    rep = {"n_orders": len(rows), "n_days": len(set(_days(rows))), "identity_t15": _identity_t15(rows)}
    rep["R1"] = r1_decomp(rows)
    print("R1 done", flush=True)
    rep["R2"] = r2_mech(rows)
    print("R2 done", flush=True)
    rep["R3"] = r3_inventory(rows)
    rep["R4"] = r4_conditions(rows)
    print("R3/R4 done", flush=True)
    rep["R6"] = r6_sens(rows)
    traces = r7_traces(rows)
    rep["R7_cases"] = [{"label": c["label"], "seed": c["seed"], **{a: c["arms"][a]["is"] for a in c["arms"]}}
                       for c in traces]
    print("R6/R7 done", flush=True)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1)
    _figs(rep, rows, traces)
    s1 = rep["R2"]["S1"]
    print(json.dumps({"identity": rep["identity_t15"],
                      "R1_S0_total": rep["R1"]["S0"]["is"], "R1_S1_total": rep["R1"]["S1"]["is"],
                      "m3_S1": s1["m3_share_of_R4_mean_gain"], "r4_wins_once_deadlines_handled":
                      s1["r4_wins_once_deadlines_handled"], "pace_alone_not_worse_than_R4": s1["pace_alone_not_worse_than_R4"],
                      "r4_benefit_robust": rep["R6"]["r4_benefit_robust"],
                      "conditions": {v: c["condition_changes_gain"] for v, c in rep["R4"]["by_condition"].items()}},
                     indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selfcheck":
        selfcheck()
    elif cmd == "run":
        run(int(sys.argv[2]))
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(f"unknown command {cmd}")
