"""T15: risk-aware execution (docs/REVIEW_PLAN.md "T15"). Stage A = REPORT ONLY on FIT days: a benchmark ladder
with matched random placebos, fee re-optimisation of the fixed rules, the effective passive edge by market state,
and a coherent sequential (greedy) hindsight oracle. Stage B = the PRE-REGISTERED tune-day test of "rest 20% ahead"
(R4) as a risk reducer. Everything below is fixed BEFORE any run (committed with this file; amended only after a
blind independent review, before any run). The T9 gates stand unchanged. Val and test are never read.

SETTINGS (configs/system_v3.yaml, cross_fill depth; maker 2.0 / taker 5.5 bps)
  S0 = impact off, latency 0 (continuity with T9 / D4: CONST3, R3, R4 and SEL must reproduce the D4 tails run
       exactly -- asserted in selfcheck)
  S1 = impact I1 (results/impact_calib.json, as impact_bench "I1") + order latency 1 tick (100 ms): realistic.
ARMS (every arm and setting runs the SAME order: same seed, day, start, side, size)
  TWAP    TWAPPolicy(10) on the bare env (the README baseline; front-loads, R-022)
  A       same-schedule TWAP: NaiveScheduleExecutor (linear schedule, rest at the touch, never re-peg)
  B       the system: re-peg, cross at once at a material checkpoint (= Ex(wait 0, extend 0); asserted equal to the
          env's own L3)
  CONST3  B + wait 60 s at a catch-up + extend 10 s once (T8's best fixed rule)
  R3 / R4 CONST3 + rest 10% / 20% ahead for the whole order (T9 Gate 3b rules)
  SEL     the T9 Gate 3 selective LightGBM policy end to end (t9_diag 'fitpolicy' models; the fold that did not
          train on the order's day; Stage A only)
  PLC0..4 MATCHED RANDOM PLACEBOS of SEL, per order and setting: at each of ITS OWN consultation points (a 5 s
          boundary, something left, no action window running -- the same rule as SEL; the points differ once the
          paths diverge) the placebo acts with SEL's per-order rate FOR THAT STRATUM (in play / on schedule):
          p_s = (SEL's interventions in stratum s on this order) / (SEL's consultations in s), drawing the action
          from SEL's own actions in s on this order (with replacement); else continue. Matched to SEL's per-
          consultation rate and action mix per stratum (its own number of consultations can differ; the
          matching table reports the realised counts), and information-free. It inherits SEL's per-order rate, so it
          tests timing WITHIN an order, not the choice of which orders to act on. 5 seeded draws. An order where
          SEL never intervenes has PLC = CONST3 (identical by construction; asserted in selfcheck).

PER-ORDER MEASURES (bps of arrival x order size; exact, asserted)
  IS = fees + capture + timing (t9_diag._summ): capture = price vs mid at the fill tick; timing = mid at the fill
    tick vs arrival. "schedule" = timing (when the order traded); "execution style" = capture + fees.
    In S1 the mids are the HISTORICAL book's: our own price impact lands in "capture" / "style" (disclosed; the
    S1 decomposition is approximate, IS itself is exact).
  TAKER REPLICA = the arm's own fill ticks and sizes, crossed: timing + half spread at the fill tick + 5.5 taker fee
    (historical book; no depth walk or impact: an approximation). style value = replica - IS.
  S1 latency side effects per arm (orders sent; LIMITs dropped because an order was resting on arrival; amends
    rejected because the order had filled): reported, since T9 actions can partly fail under latency.
  EXPOSURE (Almgren-Chriss check): R_k = order fraction still unfilled after tick k; timing = s(m_0 - arrival) +
    sum_k R_k s dm_k (asserted to equal the timing component); ac = sum_k R_k^2 dm_k^2 (the realised variance the
    remaining inventory was exposed to), x2 = mean R_k^2, xbar = mean R_k.

STAGE A (REPORT ONLY; FIT days; the D4 tails orders: FIT-a 9,760,000+ n 300, FIT-b 9,560,000+ n 500)
  A1 LADDER: per setting and arm: mean, SD, p95, p99, CVaR90/95/99 (mean of the worst 10/5/1%), worst; maker /
     forced share; the decomposition and replica; CVaR95 decomposed (mean components on the arm's own worst 5%);
     paired differences vs CONST3 (mean, SD, p95, p99, CVaR95, U = mean + 0.1 CVaR95) with day-bootstrap SE.
     AC CHECK: per arm, sqrt(mean ac) / that of CONST3 ("predicted" timing-risk ratio) vs SD(timing) and SD(IS)
     ratios.
     SKILL VS LUCK (pre-registered reading, S0 PRIMARY, S1 reported): SEL - mean_k PLC_k per order.
       "SEL shows timing skill" iff the mean is < 0 by > 2 SE;
       risk: if SEL's CVaR95 differs from CONST3's by > 2 SE, its risk change is "mechanical" iff
       |CVaR95(SEL) - mean_k CVaR95(PLC_k)| < 2 SE (NOT DISTINGUISHABLE from the placebos -- absence of a
       difference, so its 2-SE CI is reported with it), else "differs from the placebos"; if SEL's CVaR95 change is
       not > 2 SE, "no detectable risk change to explain". Also the share of SEL's mean / CVaR95 change reproduced
       by the placebos, (PLC - CONST3) / (SEL - CONST3).
       Matching is reported: interventions per order (in play / on schedule) and extra maker share, SEL vs PLC.
  A2 FEE RE-OPTIMISATION (S0): a grid of 31 fixed rules (W wait at a catch-up, E extension, x rest-ahead):
     (0,0,0) = B (with no wait, E is moot), W in {10, 20, 30, 60, 90, 120} s x E in {0, 10, 30} s with x = 0 (18),
     plus x in {0.1, 0.2, 0.3} x W in {0, 30, 60, 120} s with E = 10 s (12). (B, CONST3 = (60,10,0), R3 / R4 =
     (60,10,0.1/0.2): the same runs, generalised path asserted equal.) No decision code reads fees, so each rule is simulated once
     and re-priced exactly per fee gap g in {0, 1, 2, 3.5, 5, 7} (taker 5.5, maker 5.5 - g):
     cost_g = IS + maker share x (maker fee_g - 2.0). Per gap: the best rule on FIT-a; its FIT-b saving vs CONST3
     (SE); the FIT-b-best (optimistic, reported); SEL re-priced (decisions trained at 3.5); and the T9 selective
     LightGBM policy RE-FITTED per gap on the T9 data (t9_headroom.selective on re-priced costs, as D5) with its
     optimistic per-order estimate (sum over sampled points of weight x realised saving).
     Reading: at gap g, "ML's gain is absorbed by a re-optimised fixed rule" iff (ML optimistic per-order -
     best-fixed FIT-b saving) < 2 x sqrt(SE_ml^2 + SE_fixed^2), i.e. ML is NOT DISTINGUISHABLE from (or below) the
     re-optimised rule; the difference and its 2-SE CI are reported with it. NOT APPLES-TO-APPLES (disclosed): the
     ML number is the optimistic T9 per-order estimate (sum of weighted per-point savings, interactions and
     overlapping windows ignored, biased UP) on the T9 dataset orders (FIT-a + FIT-b, cross-fit by day); the fixed
     number is a whole-order saving on the 500 FIT-b ladder orders. The SEs are combined as if independent.
     "CONST3 is near-optimal at the current fees" iff at g = 3.5 the FIT-a-best rule's FIT-b saving vs CONST3 is
     < max(0.03, 2 SE): re-optimising does not DETECTABLY beat CONST3 (CI reported). 6 gaps = multiple looks.
     Also the mean-CVaR95 frontier of all rules (g = 3.5).
  A3 EFFECTIVE PASSIVE EDGE BY STATE (S0, CONST3's own path): every 5 s while our order rests, with > 30 s left
     before the last tick: snapshot (the 31 T9 features + distance behind the touch) and our resting size. The env
     fills a resting order over (t-1, t] BEFORE it applies the decision taken at tick t, so fills tagged t cannot
     be avoided by crossing at t (src/envs/lob_execution_env.py step(): section 1 evolves, then 2 applies): R = resting size minus those fills (snapshot skipped if nothing is left).
     Per unit of R, resting vs crossing it at that moment, measured over the next 30 s (h = 300 ticks):
       cross = half spread + 5.5;  rest = [passive fills tagged in (t, t+h], first R units: s(price - mid_t) + 2.0
       each] + [unfilled units: s(far touch at t+h - mid_t) + 5.5 each], divided by R;  edge = cross - rest
     (positive = resting won). phi = filled share. At fee gap g: edge_g = edge + phi (g - 3.5); break-even gap
     g* = 3.5 - mean edge / mean phi. (CONST3's re-pegs carry the order: this is the realised value of its
     passive tactic, not of a single static order. Crossing is priced at the touch with no depth walk.) Weighted
     by R.
     Buckets: terciles (FIT-a cut points, right-closed so tied values such as a 1-tick spread form a bucket) of
     rv60, spread_ticks, qi1, ofi_50, time_left, log_opp_depth5, own_rel, q_ahead_rel (8 looks). own_rel /
     q_ahead_rel = -1 ("our level not visible in the book") form their own reported cell, outside the terciles.
     Reading per variable: "the state changes the passive edge" iff the top-minus-bottom bucket edge difference is
     > 2 SE on FIT-a AND of the same sign and > 2 SE on FIT-b.
     Model: LightGBM regression of edge (FIT-a -> FIT-b, weight R), with a shuffled-feature control; deciles;
     the FIT-b snapshots predicted edge < 0: "identifiable states where crossing beats resting" iff their realised
     edge is < 0 by > 2 SE.
  A4 COHERENT SEQUENTIAL ORACLE (S0; FIT-b 9,560,000+ n 200, a subset of the ladder orders): start from CONST3;
     walk forward through the points where an action could be taken ON THE CURRENT PATH; at each, replay the whole
     order with each of the five T9 actions added to the committed plan, keep the one with the lowest final IS
     (continue if none is lower), commit, move on along the committed path. The reported gain is the IS of ONE
     realised path: no overlapping replays, no double counting. It is still hindsight (anticipative), so it is an
     upper-type reference, not an attainable gain. Also on the same orders: SEL, SEL0 (the same models with
     tau = 0: always follow the best predicted action, the "predicted greedy") and the placebos (from A1).
     Asserted: replaying the final plan reproduces the greedy IS; every committed action fires at its tick.

STAGE B (PRE-REGISTERED, DECISIVE): tune days 2025-06-01 .. 07-15, fresh seeds 8,980,000+ (n 2000; earlier tune
  runs used 8,200,000 .. 8,970,999). Arms CONST3 and R4 (decisive), R3, B, A, TWAP (reported) in S1 (decisive)
  and S0 (reported). Day-clustered bootstrap SE (2000 resamples). R4 PASSES as a risk reducer only if, in S1:
    (a) dCVaR95 = CVaR95(R4) - CVaR95(CONST3) <= -1.0 bps AND < 0 by > 2 SE;
    (b) dU = dmean + 0.1 x dCVaR95 < 0 by > 2 SE   (lambda = 0.1: pay at most 0.1 bps of mean cost per 1 bps of
        CVaR95; agreed with the user 2026-12-06);
    (c) dmean + 2 SE <= +0.20 bps.
  Pass -> R4 joins the finalists of the final test-split run (with B, CONST3, TWAP) as a risk reducer.
  Fail -> reported; no re-tuning on tune days. R3 under the same rule is reported, not decisive (one look).
  Also reported: SD, p95, p99, worst, CVaR90/99, the AC exposure check, the decomposition.

REVIEW (blind, before any run): 1 blocker fixed (the A3 model-reading SE was computed on the wrong rows) and
  should-fixes applied: fills unavoidable at the decision tick removed from the A3 label; spread / sentinel
  buckets; placebo matched per stratum; absence-of-difference readings reported with CIs and the A2 comparison
  disclosed as not apples-to-apples; S1 latency side effects reported; S1 impact in "style" disclosed; duplicate
  grid rules removed; smoke runs moved off the Stage A orders (an earlier smoke run printed aggregate readings on
  6 of the 800 Stage A orders; meaningless at that size, disclosed). A second blind review of the fixes: no
  blocker; its two should-fixes were checked against the env code (fills over (t-1, t] are applied before the
  decision at t; latency stats reset each episode in env.reset) and needed no change. Outputs live in /tmp/review_checks/t15
  (deterministic: a lost file is re-run).

usage (repo root): python -I benchmarks/t15_risk.py selfcheck | ladder <workers> | oracle <workers>
       | r4tune <workers> | analyse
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

import t9_diag as G  # noqa: E402
from src.agents.scripted_l3 import TOUCH_IDX, NaiveScheduleExecutor  # noqa: E402
from src.envs.lob_execution_env import ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_LIMIT  # noqa: E402

H, L, P = G.H, G.L, G.P
MK0, TK0 = G.MK0, G.TK0
GAPS = G.GAPS
LAMBDA = 0.1
SETTINGS = ("S0", "S1")
N_PLC = 5
PLC = [f"PLC{k}" for k in range(N_PLC)]
ARMS_A = ["TWAP", "A", "B", "CONST3", "R3", "R4", "SEL"] + PLC
ARMS_B = ["TWAP", "A", "B", "CONST3", "R3", "R4"]
EDGE_EVERY, EDGE_H = 50, 300
VARS = ["rv60", "spread_ticks", "qi1", "ofi_50", "time_left", "log_opp_depth5", "own_rel", "q_ahead_rel"]
GRID = ([(0, 0, 0.0)]                                  # with no wait there is no deadline to extend: E is moot
        + [(w, e, 0.0) for w in (100, 200, 300, 600, 900, 1200) for e in (0, 100, 300)]
        + [(w, 100, x) for x in (0.1, 0.2, 0.3) for w in (0, 300, 600, 1200)])
SENTINEL = {"own_rel": -1.0, "q_ahead_rel": -1.0}      # exec_features: our price level not visible in the book
SAME = {(600, 100, 0.0): "CONST3", (0, 0, 0.0): "B", (600, 100, 0.1): "R3", (600, 100, 0.2): "R4"}
SEEDS_A = dict(G.SEEDS_TAIL)                     # FIT-a 9,760,000+ n 300, FIT-b 9,560,000+ n 500
SEEDS_ORC = ("fitb", 9_560_000, 200)
SEEDS_B = ("tune", 8_980_000, 2000)
USED_TUNE_MAX = 8_971_000                        # earlier tune runs: 8,200,000 .. 8,970,999
ORACLE_MAXPTS = 10 ** 9
N_BOOT_A, N_BOOT_B = 1000, 2000
D = "/tmp/review_checks/t15"
OUT, FIGS = "results/t15_risk.json", "results/t15"
if os.environ.get("T7_SMOKE"):                   # code-path smoke run: tiny sizes, scratch outputs, FIT days ONLY
    SEEDS_A = {"fita": (9_996_200, 3), "fitb": (9_997_200, 3)}     # not the Stage A orders
    SEEDS_ORC = ("fitb", 9_997_200, 2)
    SEEDS_B = ("fitb", 9_970_000, 6)             # never touch tune days in a smoke run
    ORACLE_MAXPTS = 3
    N_BOOT_A = N_BOOT_B = 50
    D = "/tmp/review_checks/t7smoke/t15"
    OUT, FIGS = f"{D}/t15_risk.json", f"{D}/figs"
LADDER, ORACLE, TUNE = f"{D}/ladder.jsonl", f"{D}/oracle.jsonl", f"{D}/r4tune.jsonl"
_I1 = {}


def _gkey(g):
    return f"W{g[0]}_E{g[1]}_X{g[2]:.1f}"


def _set(env, setting):
    from src.envs.market_impact import parse_impact
    if "I1" not in _I1:
        from impact_bench import configs
        _I1["I1"] = configs()["I1"]
    env.impact_params = parse_impact(_I1["I1"] if setting == "S1" else None)
    env.latency_ticks = 1 if setting == "S1" else 0


def _day(env):
    return dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()


# ------------------------------------------------------------------------------------------------- executors
class Ex(G.Rec):
    """CONST3-family executor: wait W at a catch-up, extend E once, optional whole-order rest-ahead x (const 3/4
    path, generalised to any x), optional policy built from the executor (mk_policy), optional edge snapshots."""

    def __init__(self, env, window, W=600, E=100, x=None, edge=False, mk_policy=None, **kw):
        self.W, self.E, self.x_ahead, self.edge = int(W), int(E), x, bool(edge)
        super().__init__(env, window, **kw)
        self.topup_wait = self.W
        if mk_policy is not None:
            self.policy = mk_policy(self)

    def reset(self):
        super().reset()
        self.cur_t, self.n_cons, self.cons_t, self.esnap = 0, 0, [], []
        self.cur_s = None
        self.cons_by, self.acts_by = {"in": 0, "on": 0}, {"in": [], "on": []}

    def _extend_wait(self, t, short, rem):
        return self.E

    def act(self):
        e = self._e()
        t = e._tick_idx - e._episode_start
        self.cur_t = int(t)
        pt = self._point(e, t)                            # the stratum of a consultation at this tick (Rec uses
        self.cur_s = None if pt is None else ("in" if pt[1] else "on")   # the same _point, same state)
        rem = e.qty_remaining
        if (self.edge and t % EDGE_EVERY == 0 and e._resting is not None and rem > 1e-9
                and e._resting_price is not None):
            q = e.qty_total
            short = self._target_now(t) * q - (q - rem)
            tk = e._ticks[e._tick_idx]
            own_best = tk.best_bid if e.side == 1 else tk.best_ask
            off = e.side * (own_best - e._resting_price) / tk.mid_price * 1e4
            self.esnap.append((int(t), float(e._resting.own_qty_remaining), self._x(e, t, short) + [float(off)]))
        return super().act()

    def _apply(self, e, t, a, out):
        if a in (3, 4) and self.x_ahead is not None:      # T9Exec._apply's rest-ahead branch with x = x_ahead
            q, rem = e.qty_total, e.qty_remaining
            filled = q - rem
            x = float(self.x_ahead)
            self.band0 = e.target_ceiling_band
            e.target_ceiling_band = (self.band0 or 0.0) + x
            self.ahead = (x, t + H.AHEAD_S)
            c = self._c()
            next_cp = (t // c + 1) * c
            short = self._projected(t, next_cp) * q - filled
            if short <= 1e-9:
                return out
            kind = ORDER_TYPE_CANCEL_REPLACE if e._resting is not None else ORDER_TYPE_LIMIT
            return np.array([kind, TOUCH_IDX, H._snap_up(min(1.0, short / rem))])
        return super()._apply(e, t, a, out)


class _TagNaive(NaiveScheduleExecutor):
    def reset(self):
        super().reset()
        self.nf, self.fill_t, self.last_t = 0, [], 0

    def act(self):
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        t = e._tick_idx - e._episode_start
        G.Rec._tag(self, e, t)
        self.last_t = int(t)
        return super().act()


class _TagPol:
    """Wraps a run_episode policy (policy.act(env, info)) and tags fills like Rec."""

    def __init__(self, inner):
        self.inner = inner
        self.nf, self.fill_t, self.last_t = 0, [], 0

    def reset(self):
        self.inner.reset()
        self.nf, self.fill_t, self.last_t = 0, [], 0

    def act(self, env, info):
        t = env._tick_idx - env._episode_start
        G.Rec._tag(self, env, t)
        self.last_t = int(t)
        return self.inner.act(env, info)


# ------------------------------------------------------------------------------------------------- runs
def _summ(env, ex, is_bps):
    o = G._summ(env, ex, is_bps)
    T, i0, s, arr, q = env._ticks, env._episode_start, env.side, env.arrival_price, env.qty_total
    n = len(T) - i0
    mids = np.array([T[i0 + k].mid_price for k in range(n)])
    filled = np.zeros(n)
    rep = 0.0
    for f, t in zip(env._episode_fills, ex.fill_t):
        tt = min(t, n - 1)
        filled[tt] += f["qty"] / q
        tk = T[i0 + tt]
        far = tk.best_ask if s == 1 else tk.best_bid
        rep += f["qty"] / q * (s * (far - mids[tt]) / arr * 1e4 + TK0)
    R = 1.0 - np.cumsum(filled)
    dm = s * np.diff(mids) / arr * 1e4
    tim = o["tim_m"] + o["tim_t"] + o["tim_f"]
    chk = s * (mids[0] - arr) / arr * 1e4 + float(np.sum(R[:-1] * dm))
    assert abs(chk - tim) < 1e-6 * max(1.0, abs(tim)), ("exposure identity", chk, tim)
    keep = {k: o[k] for k in ("is", "fees", "cap_m", "cap_t", "cap_f", "q_m", "q_t", "q_f", "forced_cost",
                              "term_cost", "last_fill_tick")}
    keep.update(tim=tim, cap=o["cap_m"] + o["cap_t"] + o["cap_f"], mk30=o["mk"]["300"],
                ac=float(np.sum(R[:-1] ** 2 * dm ** 2)), x2=float(np.mean(R[:-1] ** 2)), xbar=float(np.mean(R[:-1])),
                rep=float(tim + rep), rv=float(np.sum(dm ** 2)))
    if getattr(env, "latency_ticks", 0) > 0:          # orders that did not do what was sent (S1)
        st = env._latency_stats
        keep["lat"] = {k: int(st.get(k, 0)) for k in ("sent", "limit_skipped", "replace_rejected")}
    return keep


def _edge_label(R, fl, mid_t, far_t, far_h, s, arr):
    """Resting R units vs crossing them now, over the next h (see A3). fl = [(price, qty)] passive fills in time
    order tagged in (t, t + h], after the fills tagged t were removed from R (_edge_window)."""
    def b(p):
        return s * (p - mid_t) / arr * 1e4
    cross = b(far_t) + TK0
    got = cf = fp = 0.0
    for p, qq in fl:
        u = min(qq, R - got)
        if u <= 0:
            break
        got += u
        cf += u * (b(p) + MK0)
        fp += u * b(p)
    un = R - got
    rest = (cf + un * (b(far_h) + TK0)) / R
    return {"edge": cross - rest, "phi": got / R, "cross": cross, "fp": fp / R, "ra": un * b(far_h) / R}


def _edge_window(t, R, fills):
    """fills = [(tick tag, price, qty)] passive. The env fills a resting order over (t-1, t] BEFORE it applies the
    decision taken at tick t (tagged t): those fills cannot be avoided by crossing at t, so they reduce R; the
    window is then (t, t + h] (fills tagged t + h also precede the decision -- the cross -- at t + h)."""
    R_eff = R - sum(qq for tt, _, qq in fills if tt == t)
    return R_eff, [(p, qq) for tt, p, qq in fills if t < tt <= t + EDGE_H]


def _edge_rows(env, ex):
    T, i0, s, arr, q = env._ticks, env._episode_start, env.side, env.arrival_price, env.qty_total
    n = len(T) - i0
    fills = [(min(t, n - 1), f["price"], f["qty"]) for f, t in zip(env._episode_fills, ex.fill_t)
             if f.get("is_maker") and not f.get("forced")]
    rows = []
    for t, R, x in ex.esnap:
        if t + EDGE_H >= n - 1:
            continue
        R_eff, fl = _edge_window(t, R, fills)
        if R_eff <= 1e-9 * q:
            continue
        tk, th = T[i0 + t], T[i0 + t + EDGE_H]
        far_t = tk.best_ask if s == 1 else tk.best_bid
        far_h = th.best_ask if s == 1 else th.best_bid
        lab = _edge_label(R_eff, fl, tk.mid_price, far_t, far_h, s, arr)
        rows.append(dict(t=int(t), R=float(R_eff / q), x=[round(float(v), 6) for v in x],
                         **{k: float(v) for k, v in lab.items()}))
    return rows


def _run(w, seed, setting, **kw):
    env = w["fw"].unwrapped
    band = env.target_ceiling_band
    _set(env, setting)
    ex = Ex(env, w["window"], **kw)
    try:
        is_bps, day = L._episode(w, ex, seed)
    finally:
        env.target_ceiling_band = band
    G.Rec._tag(ex, env, ex.last_t + 1)
    o = _summ(env, ex, is_bps)
    if ex.edge:
        o["edge"] = _edge_rows(env, ex)
    return is_bps, day, ex, o


def _run_naive(w, seed, setting):
    env = w["fw"].unwrapped
    _set(env, setting)
    ex = _TagNaive(env, window=w["window"])
    is_bps, day = L._episode(w, ex, seed)
    G.Rec._tag(ex, env, ex.last_t + 1)
    return is_bps, day, _summ(env, ex, is_bps)


def _run_twap(w, seed, setting):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    env = w["fw"].unwrapped
    _set(env, setting)
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    pol = _TagPol(TWAPPolicy(n_slices=10))
    res = run_episode(env, pol, seed=seed, horizon_ticks=L.H)
    G.Rec._tag(pol, env, pol.last_t + 1)
    day = _day(env)
    assert day in w["allowed"], f"episode day {day} is not in split {w['split']}"
    is_bps = float(res["is_result"].is_total_bps)
    return is_bps, day, _summ(env, pol, is_bps)


def _sel_factory(day, tau=None):
    pol, f = G._policy_for(day)
    if tau is not None:
        z = G._POL["p"]
        bs = z["boosters"][f]

        def pol(x):                                       # t9_diag._policy_for's rule with tau overridden
            x = np.array(x, dtype=float)
            x[G.CI] = np.clip(x[G.CI], 0.0, H.COVER_CLIP)
            c = np.array([b.predict(x[None, :], num_threads=1)[0] for b in bs])
            j = int(c.argmin())
            return j + 1 if -c[j] > tau else 0

    def mk(ex):
        def p(x):
            a = int(pol(x))
            _note(ex, a)
            return a
        return p
    return mk, f


def _note(ex, a):
    """Book-keeping of one consultation: tick, stratum (in play / on schedule), action."""
    ex.n_cons += 1
    ex.cons_t.append(ex.cur_t)
    ex.cons_by[ex.cur_s] += 1
    if a:
        ex.acts_by[ex.cur_s].append(a)


def _plc_rates(ex_sel):
    """Per stratum: SEL's intervention rate per consultation and its own actions (the placebo's urn)."""
    return ({s: (len(ex_sel.acts_by[s]) / ex_sel.cons_by[s] if ex_sel.cons_by[s] else 0.0) for s in ("in", "on")},
            {s: list(ex_sel.acts_by[s]) for s in ("in", "on")})


def _plc_factory(seed, k, rates, acts, salt):
    """Matched random placebo: at each consultation, act with SEL's rate for that stratum, drawing the action from
    SEL's actions in that stratum (with replacement). Information-free."""
    rng = np.random.default_rng([seed, 31, salt, k])

    def mk(ex):
        def pol(x):
            s = ex.cur_s
            a = 0
            if rng.random() < rates[s] and acts[s]:
                a = int(acts[s][int(rng.integers(len(acts[s])))])
            _note(ex, a)
            return a
        return pol
    return mk


def _plan_factory(plan):
    def mk(ex):
        def pol(x):
            a = int(plan.get(ex.cur_t, 0))
            _note(ex, a)
            return a
        return pol
    return mk


def _strata(ex):
    return {"n_int": int(ex.n_int), "n_cons": int(ex.n_cons), "mix": list(ex.mix),
            "cons_in": ex.cons_by["in"], "cons_on": ex.cons_by["on"],
            "int_in": len(ex.acts_by["in"]), "int_on": len(ex.acts_by["on"])}


def _small(o):
    return {k: o[k] for k in ("is", "q_m", "q_f", "tim", "cap", "fees", "forced_cost", "ac", "xbar")}


def ladder_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    out = {"seed": seed, "split": split}
    try:
        for st in SETTINGS:
            r = {}
            _, day, r["TWAP"] = _run_twap(w, seed, st)
            _, _, r["A"] = _run_naive(w, seed, st)
            _, _, _, r["B"] = _run(w, seed, st, W=0, E=0)
            _, _, _, r["CONST3"] = _run(w, seed, st, edge=(st == "S0"))
            if st == "S0":
                out["edge"] = r["CONST3"].pop("edge")
            _, _, _, r["R3"] = _run(w, seed, st, const=3)
            _, _, _, r["R4"] = _run(w, seed, st, const=4)
            mk, f = _sel_factory(day)
            _, _, exs, ss = _run(w, seed, st, mk_policy=mk)
            ss.update(_strata(exs), fold=f)
            r["SEL"] = ss
            rates, acts = _plc_rates(exs)
            for k in range(N_PLC):
                if exs.n_int == 0:
                    r[PLC[k]] = dict(r["CONST3"], **_strata(exs), copied=True)
                    r[PLC[k]].update(n_int=0, mix=[0] * len(H.ACTION_NAMES), int_in=0, int_on=0)
                    continue
                mk = _plc_factory(seed, k, rates, acts, SETTINGS.index(st))
                _, _, exp_, sp = _run(w, seed, st, mk_policy=mk)
                sp.update(_strata(exp_))
                r[PLC[k]] = sp
            out[st] = r
            out["day"] = day
        g = {}
        for cfg in GRID:
            if cfg in SAME:
                g[_gkey(cfg)] = _small(out["S0"][SAME[cfg]])
                continue
            W, E, x = cfg
            kw = dict(W=W, E=E) if x == 0 else dict(W=W, E=E, const=4, x=x)
            _, _, _, sg = _run(w, seed, "S0", **kw)
            g[_gkey(cfg)] = _small(sg)
        out["grid"] = g
    finally:
        _set(env, "S0")
    return out


def oracle_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    try:
        def run(plan):
            return _run(w, seed, "S0", mk_policy=_plan_factory(plan))
        is0, day, ex0, _ = run({})
        cur_is, cur_cons, plan, decided, steps = is0, list(ex0.cons_t), {}, -1, []
        while True:
            nxt = [t for t in cur_cons if t > decided]
            if not nxt or len(steps) >= ORACLE_MAXPTS:
                break
            t = nxt[0]
            best, costs = (0, cur_is, cur_cons), [0.0]
            for a in range(1, len(H.ACTION_NAMES)):
                is_a, _, ex_a, _ = run({**plan, t: a})
                assert t in ex_a.cons_t and ex_a.n_int == len(plan) + 1, ("action did not fire", seed, t, a)
                costs.append(float(is_a - cur_is))
                if is_a < best[1] - 1e-12:
                    best = (a, is_a, list(ex_a.cons_t))
            if best[0]:
                plan[t] = best[0]
                cur_is, cur_cons = best[1], best[2]
            steps.append({"t": int(t), "a": int(best[0]), "costs": costs})
            decided = t
        chk, _, exc, _ = run(plan)
        assert abs(chk - cur_is) < 1e-9 and exc.n_int == len(plan), ("greedy plan not reproduced", seed)
        mk0, f = _sel_factory(day, tau=0.0)
        is_s0, _, ex_s0, _ = _run(w, seed, "S0", mk_policy=mk0)
        return {"seed": seed, "split": split, "day": day, "const3": is0, "greedy": cur_is,
                "plan": {str(k): v for k, v in plan.items()}, "steps": steps, "sel0": is_s0,
                "sel0_n_int": ex_s0.n_int, "sel0_mix": ex_s0.mix, "fold": f}
    finally:
        _set(env, "S0")


def tune_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    out = {"seed": seed, "split": split}
    try:
        for st in ("S1", "S0"):
            r = {}
            _, day, r["TWAP"] = _run_twap(w, seed, st)
            _, _, r["A"] = _run_naive(w, seed, st)
            _, _, _, r["B"] = _run(w, seed, st, W=0, E=0)
            _, _, _, r["CONST3"] = _run(w, seed, st)
            _, _, _, r["R3"] = _run(w, seed, st, const=3)
            _, _, _, r["R4"] = _run(w, seed, st, const=4)
            out[st] = r
            out["day"] = day
    finally:
        _set(env, "S0")
    return out


def _drive(path, tasks, fn, workers):
    if os.path.exists(path):
        print(f"{path} exists: done, skipped", flush=True)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    good = []
    if os.path.exists(path + ".part"):                    # resume: keep whole lines only
        for line in open(path + ".part"):
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        with open(path + ".part", "w") as fo:
            for r in good:
                fo.write(json.dumps(r) + "\n")
    done = {r["seed"] for r in good}
    todo = [t for t in tasks if t[1] not in done]
    t0 = time.time()
    with open(path + ".part", "a") as fl, L._pool(workers) as pool:
        for r in pool.imap_unordered(fn, todo, chunksize=1):
            fl.write(json.dumps(r) + "\n")
            fl.flush()
    n = sum(1 for _ in open(path + ".part"))
    assert n == len(tasks), (n, len(tasks))
    os.replace(path + ".part", path)
    print(f"{os.path.basename(path)}: {len(todo)} orders in {time.time() - t0:.0f} s "
          f"({len(done)} resumed)", flush=True)


def ladder(workers):
    if not os.path.exists(G.POLICY):
        raise SystemExit("run t9_diag.py fitpolicy first")
    tasks = [(sp, s0 + i) for sp, (s0, n) in SEEDS_A.items() for i in range(n)]
    _drive(LADDER, tasks, ladder_seed, workers)


def oracle(workers):
    sp, s0, n = SEEDS_ORC
    _drive(ORACLE, [(sp, s0 + i) for i in range(n)], oracle_seed, workers)


def r4tune(workers):
    sp, s0, n = SEEDS_B
    assert sp != "tune" or s0 >= USED_TUNE_MAX, "Stage B seeds overlap earlier tune runs"
    _drive(TUNE, [(sp, s0 + i) for i in range(n)], tune_seed, workers)


# ------------------------------------------------------------------------------------------------- selfcheck
def selfcheck():
    t0 = time.time()
    a = _edge_label(2.0, [(99.99, 1.0)], 100.0, 100.01, 100.05, 1, 100.0)     # buyer: cross 1 + 5.5 = 6.5;
    assert abs(a["edge"] - 0.75) < 1e-9 and abs(a["phi"] - 0.5) < 1e-12, a   # rest (1 x (-1 + 2) + 1 x (5 + 5.5)) / 2
    a = _edge_label(2.0, [(100.01, 3.0)], 100.0, 99.99, 99.9, -1, 100.0)      # seller: cross 6.5; both units fill
    assert abs(a["edge"] - 5.5) < 1e-9 and a["phi"] == 1.0, a                 # 1 bps above mid: rest = -1 + 2 = 1
    # fills tagged t (the interval ending at t, before the decision at t) reduce R; window (t, t + h]
    R_eff, fl = _edge_window(100, 3.0, [(99, 9.9, 5.0), (100, 9.9, 1.0), (101, 9.8, 0.5), (100 + EDGE_H, 9.7, 0.25),
                                        (101 + EDGE_H, 9.6, 9.0)])
    assert R_eff == 2.0 and fl == [(9.8, 0.5), (9.7, 0.25)], (R_eff, fl)
    w = L._setup("fita")
    env = w["fw"].unwrapped
    tails = {}
    if not os.environ.get("T7_SMOKE"):
        assert os.path.exists(G.TAILS), "the D4 tails run is needed for the identity check"
        tails = {e["seed"]: e for e in map(json.loads, open(G.TAILS))}
    s0 = SEEDS_A["fita"][0]
    sel_seed = min([s for s, e in tails.items() if e["SEL"]["n_int"] > 0 and s0 <= s < s0 + SEEDS_A["fita"][1]],
                   default=s0 + 2)                     # an order on which SEL does intervene
    for seed in (s0, s0 + 1, sel_seed):
        is3, day, ex3, s3 = _run(w, seed, "S0", edge=True)
        assert s3["edge"] and all(0.0 <= r["phi"] <= 1.0 + 1e-12 for r in s3["edge"])
        is_r3 = _run(w, seed, "S0", const=3)[0]
        is_r4 = _run(w, seed, "S0", const=4)[0]
        mk, _ = _sel_factory(day)
        is_sel, _, exs, _ = _run(w, seed, "S0", mk_policy=mk)
        if seed in tails:                                  # (1) D4 reproduced in S0
            e = tails[seed]
            for got, want in ((is3, e["CONST3"]["is"]), (is_r3, e["R3_rest_ahead_10"]["is"]),
                              (is_r4, e["R4_rest_ahead_20"]["is"]), (is_sel, e["SEL"]["is"])):
                assert abs(got - want) < 1e-9, ("D4 not reproduced", seed, got, want)
            assert exs.n_int == e["SEL"]["n_int"]
        for st in SETTINGS:                                # (2) B == the env's own L3
            _set(env, st)
            ref = L._episode(w, w["base"], seed)[0]
            got = _run(w, seed, st, W=0, E=0)[0]
            assert abs(ref - got) < 1e-12, ("B", st, ref, got)
            # (3) tagging is passive: TWAP / A tagged == untagged
            from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
            _set(env, st)
            env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
            ref_t = float(run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=L.H)["is_result"].is_total_bps)
            assert abs(_run_twap(w, seed, st)[0] - ref_t) < 1e-12, "TWAP tagging changed IS"
            _set(env, st)
            ref_a = L._episode(w, NaiveScheduleExecutor(env, window=w["window"]), seed)[0]
            assert abs(_run_naive(w, seed, st)[0] - ref_a) < 1e-12, "A tagging changed IS"
        _set(env, "S0")
        # (4) generalised rest-ahead == const path; (5) placebo p=0 == CONST3; Ex policy path == Rec policy path
        assert abs(_run(w, seed, "S0", const=4, x=0.2)[0] - is_r4) < 1e-12
        assert abs(_run(w, seed, "S0", const=4, x=0.1)[0] - is_r3) < 1e-12
        zero = ({"in": 0.0, "on": 0.0}, {"in": [], "on": []})
        assert abs(_run(w, seed, "S0", mk_policy=_plc_factory(seed, 0, *zero, 0))[0] - is3) < 1e-12
        one = ({"in": 1.0, "on": 1.0}, {"in": [4], "on": [4]})
        is_all4, _, ex_all4, _ = _run(w, seed, "S0", mk_policy=_plc_factory(seed, 0, *one, 0))
        assert ex_all4.n_cons == sum(ex_all4.cons_by.values()) and ex_all4.n_int == len(sum(ex_all4.acts_by.values(), []))
        band = env.target_ceiling_band
        rr = G.Rec(env, w["window"], policy=lambda x: 4)
        try:
            ref4, _ = L._episode(w, rr, seed)
        finally:
            env.target_ceiling_band = band
        assert abs(is_all4 - ref4) < 1e-12 and ex_all4.n_int == rr.n_int >= 1, ("policy paths differ", is_all4, ref4)
        # (6) plan path: {} == CONST3; {t: a} == T9's forced replay
        is_p0, _, exp0, _ = _run(w, seed, "S0", mk_policy=_plan_factory({}))
        assert abs(is_p0 - is3) < 1e-12 and exp0.cons_t
        tp = exp0.cons_t[len(exp0.cons_t) // 2]
        for act in range(1, len(H.ACTION_NAMES)):
            want, _, _ = H._run(w, seed, force=(tp, act))
            got, _, exa, _ = _run(w, seed, "S0", mk_policy=_plan_factory({tp: act}))
            assert abs(got - want) < 1e-12 and exa.n_int == 1, ("plan != forced replay", seed, tp, act, got, want)
        # S1 sanity: realistic setting runs and differs from S0
        is3s1, _, _, s3s1 = _run(w, seed, "S1")
        lat = dict(env._latency_stats)
        assert lat.get("sent", 0) > 0 and abs(is3s1 - is3) > 0, ("S1 not active", lat, is3s1, is3)
        print(f"  seed {seed} ({day}): CONST3 {is3:.4f} R3 {is_r3:.4f} R4 {is_r4:.4f} SEL {is_sel:.4f} "
              f"({exs.n_int} int / {exs.n_cons} cons) | S1 CONST3 {is3s1:.4f} | edge rows {len(s3['edge'])} | "
              f"D4 {'checked' if seed in tails else 'n/a'}", flush=True)
    _set(env, "S0")
    # (7) TWAP / A / B in both settings == T8's own code path (configs/system_v1.yaml + cross_fill depth set as an
    #     attribute, its own impact / latency switch), on FIT orders: an independent check of S0 / S1
    import t8_crossfill as T8
    w8 = T8._setup(L.DAYS["fita"])
    try:
        for seed in (SEEDS_A["fita"][0], SEEDS_A["fita"][0] + 2):
            for st, (imp, lat) in (("S0", ("off", 0)), ("S1", ("I1", 1))):
                T8._set(w8, "depth", imp, lat)
                want = {arm: T8._episode(w8, arm, seed)["is"] for arm in ("TWAP", "A", "B")}
                T8._set(w8, "off", "off", 0)
                got = {"TWAP": _run_twap(w, seed, st)[0], "A": _run_naive(w, seed, st)[0],
                       "B": _run(w, seed, st, W=0, E=0)[0]}
                for arm in want:
                    assert abs(got[arm] - want[arm]) < 1e-9, ("T8 path differs", seed, st, arm, got[arm], want[arm])
            print(f"  seed {seed}: TWAP / A / B equal T8's code path in S0 and S1", flush=True)
    finally:
        T8._set(w8, "off", "off", 0)
        _set(env, "S0")
    # (8) one oracle order (truncated), one ladder order on which SEL intervenes (S0 arms == D4 after the TWAP / A
    #     runs on the same env), one Stage-B order (on a FIT order: tune days are read only by the real run)
    global ORACLE_MAXPTS
    keep = ORACLE_MAXPTS
    ORACLE_MAXPTS = 2
    try:
        o = oracle_seed(("fita", s0))
    finally:
        ORACLE_MAXPTS = keep
    print(f"  oracle (2 points): CONST3 {o['const3']:.4f} greedy {o['greedy']:.4f} plan {o['plan']} "
          f"SEL0 {o['sel0']:.4f}", flush=True)
    assert o["greedy"] <= o["const3"] + 1e-12
    r = ladder_seed(("fita", sel_seed))
    assert set(r["S0"]) == set(ARMS_A) == set(r["S1"]) and len(r["grid"]) == len(GRID)
    assert abs(r["grid"][_gkey((600, 100, 0.0))]["is"] - r["S0"]["CONST3"]["is"]) < 1e-12
    if sel_seed in tails:
        e = tails[sel_seed]
        for arm, key in (("CONST3", "CONST3"), ("R3", "R3_rest_ahead_10"), ("R4", "R4_rest_ahead_20"), ("SEL", "SEL")):
            assert abs(r["S0"][arm]["is"] - e[key]["is"]) < 1e-9, ("ladder S0 != D4", arm)
    sp = r["S0"]["SEL"]
    print(f"  ladder order {sel_seed}: SEL {sp['n_int']} int ({sp['int_in']} in play / {sp['int_on']} on schedule) of "
          f"{sp['n_cons']} cons; placebos {[r['S0'][p]['n_int'] for p in PLC]} int; S1 latency "
          f"{r['S1']['CONST3'].get('lat')}", flush=True)
    rb = tune_seed(("fita", s0 + 1))
    assert set(rb["S1"]) == set(ARMS_B) == set(rb["S0"])
    assert abs(rb["S0"]["CONST3"]["is"] - _run(w, s0 + 1, "S0")[0]) < 1e-12
    assert SEEDS_B[0] != "tune" or SEEDS_B[1] >= USED_TUNE_MAX
    print(f"selfcheck OK in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------- analysis
def _load(path):
    return sorted((json.loads(line) for line in open(path)), key=lambda e: e["seed"])


def _cvar(v, a=0.95):
    v = np.asarray(v)
    k = max(1, int(round((1 - a) * len(v))))
    return float(np.sort(v)[-k:].mean())


def _tail(v):
    v = np.asarray(v)
    return {"mean": float(v.mean()), "sd": float(v.std()), "p95": float(np.quantile(v, 0.95)),
            "p99": float(np.quantile(v, 0.99)), "cvar90": _cvar(v, 0.90), "cvar95": _cvar(v, 0.95),
            "cvar99": _cvar(v, 0.99), "worst": float(v.max())}


def _bse(fn, days, n):
    """Day-clustered bootstrap SE of a vector statistic fn(index array)."""
    rng = np.random.default_rng(0)
    days = np.asarray(days)
    ud = sorted(set(days))
    by = {u: np.where(days == u)[0] for u in ud}
    vals = np.array([fn(np.concatenate([by[u] for u in rng.choice(ud, len(ud))])) for _ in range(n)], dtype=float)
    return np.nanstd(vals, 0)


def _pairstats(v, c):
    dm = float(np.mean(v - c))
    dc = _cvar(v) - _cvar(c)
    return np.array([dm, float(v.std() - c.std()), float(np.quantile(v, 0.95) - np.quantile(c, 0.95)),
                     float(np.quantile(v, 0.99) - np.quantile(c, 0.99)), dc, dm + LAMBDA * dc])


PAIR_KEYS = ("d_mean", "d_sd", "d_p95", "d_p99", "d_cvar95", "d_U")


def _pair(v, c, days, n):
    v, c = np.asarray(v), np.asarray(c)
    pt = _pairstats(v, c)
    se = _bse(lambda ix: _pairstats(v[ix], c[ix]), days, n)
    return {**{k: float(x) for k, x in zip(PAIR_KEYS, pt)}, **{k + "_se": float(x) for k, x in zip(PAIR_KEYS, se)}}


def _arm_block(eps, st, arms, n_boot):
    days = [e["day"] for e in eps]
    c3 = np.array([e[st]["CONST3"]["is"] for e in eps])
    res = {}
    for a in arms:
        v = np.array([e[st][a]["is"] for e in eps])
        d = _tail(v)
        for k in ("fees", "cap", "tim", "q_m", "q_f", "forced_cost", "rep", "ac", "x2", "xbar", "mk30"):
            d[k] = float(np.mean([e[st][a][k] for e in eps]))
        d["style_value"] = d["rep"] - d["mean"]
        k5 = max(1, int(round(0.05 * len(v))))
        worst = np.argsort(v)[-k5:]
        d["worst5_components"] = {k: float(np.mean([eps[i][st][a][k] for i in worst]))
                                  for k in ("fees", "cap", "tim", "forced_cost", "xbar")}
        d["sd_tim"] = float(np.std([e[st][a]["tim"] for e in eps]))
        d["sqrt_mean_ac"] = float(np.sqrt(np.mean([e[st][a]["ac"] for e in eps])))
        if a != "CONST3":
            d["vs_const3"] = _pair(v, c3, days, n_boot)
        res[a] = d
    for a in arms:
        res[a]["ac_ratio_pred"] = res[a]["sqrt_mean_ac"] / res["CONST3"]["sqrt_mean_ac"]
        res[a]["sd_tim_ratio"] = res[a]["sd_tim"] / res["CONST3"]["sd_tim"]
        res[a]["sd_is_ratio"] = res[a]["sd"] / res["CONST3"]["sd"]
    return res


def a1_ladder(lad):
    out = {}
    days = [e["day"] for e in lad]
    for st in SETTINGS:
        res = _arm_block(lad, st, ARMS_A, N_BOOT_A)
        S = np.array([e[st]["SEL"]["is"] for e in lad])
        Pk = np.array([[e[st][p]["is"] for p in PLC] for e in lad])
        C = np.array([e[st]["CONST3"]["is"] for e in lad])

        def f(ix):
            cp = np.mean([_cvar(Pk[ix, k]) for k in range(N_PLC)])
            return np.array([np.mean(S[ix] - Pk[ix].mean(1)), _cvar(S[ix]) - cp,
                             np.mean(S[ix] - C[ix]), _cvar(S[ix]) - _cvar(C[ix]),
                             np.mean(Pk[ix].mean(1) - C[ix]), cp - _cvar(C[ix])])
        pt, se = f(np.arange(len(lad))), _bse(f, days, N_BOOT_A)
        names = ("sel_minus_placebo_mean", "sel_minus_placebo_cvar95", "sel_minus_const3_mean",
                 "sel_minus_const3_cvar95", "placebo_minus_const3_mean", "placebo_minus_const3_cvar95")
        sk = {"primary": st == "S0"}
        for nm, p_, s_ in zip(names, pt, se):
            sk[nm] = float(p_)
            sk[nm + "_se"] = float(s_)
            sk[nm + "_ci2se"] = [float(p_ - 2 * s_), float(p_ + 2 * s_)]
        qm = lambda a: float(np.mean([e[st][a]["q_m"] for e in lad]))      # noqa: E731
        mn = lambda a, k: float(np.mean([e[st][a][k] for e in lad]))       # noqa: E731
        sk.update({
            "share_of_sel_mean_change_reproduced_by_placebo": float(pt[4] / pt[2]) if abs(pt[2]) > 1e-12 else None,
            "share_of_sel_cvar95_change_reproduced_by_placebo": float(pt[5] / pt[3]) if abs(pt[3]) > 1e-12 else None,
            "sel_interventions_per_order": mn("SEL", "n_int"),
            "placebo_interventions_per_order": float(np.mean([mn(p, "n_int") for p in PLC])),
            "sel_in_play_interventions_per_order": mn("SEL", "int_in"),
            "placebo_in_play_interventions_per_order": float(np.mean([mn(p, "int_in") for p in PLC])),
            "sel_on_schedule_interventions_per_order": mn("SEL", "int_on"),
            "placebo_on_schedule_interventions_per_order": float(np.mean([mn(p, "int_on") for p in PLC])),
            "sel_extra_maker_share": qm("SEL") - qm("CONST3"),
            "placebo_extra_maker_share": float(np.mean([qm(p) for p in PLC])) - qm("CONST3"),
            "timing_skill": bool(pt[0] < -2 * se[0])})
        # risk: only meaningful if SEL detectably changes CVaR95 at all; then "mechanical" = not distinguishable
        # from its placebos (absence of a difference, so the CI is reported with it)
        if abs(pt[3]) > 2 * se[3]:
            sk["risk_change"] = ("mechanical (not distinguishable from the placebos)" if abs(pt[1]) < 2 * se[1]
                                 else "differs from the placebos")
        else:
            sk["risk_change"] = "no detectable CVaR95 change vs CONST3 to explain"
        res["skill_vs_luck"] = sk
        if st == "S1":
            res["latency_effects_per_order"] = {a: {k: float(np.mean([e[st][a].get("lat", {}).get(k, 0) for e in lad]))
                                                    for k in ("sent", "limit_skipped", "replace_rejected")}
                                                for a in ARMS_A}
        out[st] = res
    return out


def _ml_per_gap():
    eps, rows = G._t9_rows()
    rec = G._load_rec()
    eps_rec = {e["seed"]: e for sp in rec for e in rec[sp]}
    mk_act = []
    for r in rows:
        e = eps_rec[r["seed"]]
        p = [p for p in e["pts"] if p["t"] == r["t"]]
        assert len(p) == 1
        mk_act.append([e["base"]["q_m"]] + [s["q_m"] for s in p[0]["acts"]])
    mk_act = np.array(mk_act)
    dm = mk_act - mk_act[:, :1]
    C0 = np.array([r["cost"] for r in rows])
    out = {}
    for g in GAPS:
        Cg = C0 + dm * ((TK0 - g) - MK0)
        rg = [dict(r, cost=Cg[i].tolist()) for i, r in enumerate(rows)]
        v, days, choice, _, _ = H.selective(eps, rg, "lgbm", H.FEATS9)
        po, pdays = H._per_order(eps, rg, choice)
        out[str(g)] = {"per_order_optimistic": float(po.mean()), "se": G._se(po, pdays),
                       "per_point": float(v.mean())}
        print(f"  ML re-fit gap {g}: per order (optimistic) {po.mean():+.4f}", flush=True)
    if not os.environ.get("T7_SMOKE"):
        t9 = json.load(open(H.OUT))["selective"]["lgbm"]["saving_per_point"]
        assert abs(out["3.5"]["per_point"] - t9) < 1e-12, "re-pricing at current fees != T9"
    return out


def a2_fees(lad, ml):
    keys = [_gkey(g) for g in GRID]
    c3k = _gkey((600, 100, 0.0))
    fa = np.array([e["split"] == "fita" for e in lad])
    fb = ~fa
    days = np.array([e["day"] for e in lad])
    out = {}
    for g in GAPS:
        dmk = (TK0 - g) - MK0
        cost = {k: np.array([e["grid"][k]["is"] + e["grid"][k]["q_m"] * dmk for e in lad]) for k in keys}
        best_a = min(keys, key=lambda k: cost[k][fa].mean())
        best_b = min(keys, key=lambda k: cost[k][fb].mean())
        sav = cost[c3k][fb] - cost[best_a][fb]
        sel = np.array([e["S0"]["SEL"]["is"] + e["S0"]["SEL"]["q_m"] * dmk for e in lad])
        ssel = cost[c3k] - sel
        se_fix = G._se(sav, days[fb]) if best_a != c3k else 0.0
        mlg = ml[str(g)]
        res = {"maker_fee": TK0 - g, "best_fita": best_a,
               "best_fita_saving_fitb": float(sav.mean()), "se": se_fix,
               "best_fitb_optimistic": best_b, "best_fitb_saving": float((cost[c3k][fb] - cost[best_b][fb]).mean()),
               "sel_saving_all": float(ssel.mean()), "sel_se": G._se(ssel, days),
               "ml_refit_per_order_optimistic": mlg["per_order_optimistic"], "ml_se": mlg["se"],
               "ml_minus_fixed": float(mlg["per_order_optimistic"] - sav.mean()),
               "ml_minus_fixed_ci2se": [float(mlg["per_order_optimistic"] - sav.mean() - 2 * np.hypot(mlg["se"], se_fix)),
                                        float(mlg["per_order_optimistic"] - sav.mean() + 2 * np.hypot(mlg["se"], se_fix))],
               # "absorbed" = ML (optimistic, other orders) NOT distinguishable from / below the re-optimised rule
               "ml_absorbed_by_fixed_rule": bool(mlg["per_order_optimistic"] - sav.mean()
                                                 < 2 * np.hypot(mlg["se"], se_fix)),
               "rule_means": {k: float(cost[k].mean()) for k in keys}}
        if g == 3.5:
            res["frontier"] = {k: {"mean": float(cost[k].mean()), "cvar95": _cvar(cost[k])} for k in keys}
        out[str(g)] = res
    r = out["3.5"]
    # "near-optimal" = re-optimising does not DETECTABLY beat CONST3 (absence of evidence; CI reported with it)
    out["const3_near_optimal_at_current_fees"] = bool(r["best_fita_saving_fitb"] < max(0.03, 2 * r["se"]))
    out["reoptimised_saving_ci2se_at_3.5"] = [r["best_fita_saving_fitb"] - 2 * r["se"],
                                             r["best_fita_saving_fitb"] + 2 * r["se"]]
    out["looks"] = "6 fee gaps (and 31 rules selected on FIT-a): multiple looks, report only"
    return out


def a3_edge(lad):
    rows = [(e["split"], e["day"], r) for e in lad for r in e["edge"]]
    if len(rows) < 30:
        return {"n": len(rows), "note": "too few snapshots"}
    sp = np.array([s for s, _, _ in rows])
    day = np.array([d for _, d, _ in rows])
    ed = np.array([r["edge"] for _, _, r in rows])
    ph = np.array([r["phi"] for _, _, r in rows])
    wR = np.array([r["R"] for _, _, r in rows])
    X = np.array([r["x"] for _, _, r in rows], dtype=float)
    X[:, G.CI] = np.clip(X[:, G.CI], 0.0, H.COVER_CLIP)
    cols = G.FEATS_F
    wm = lambda v, ix: float(np.sum(v[ix] * wR[ix]) / np.sum(wR[ix]))   # noqa: E731
    allx = np.arange(len(rows))
    out = {"n_snapshots": len(rows),
           "edge": wm(ed, allx), "edge_se": float(_bse(lambda ix: np.array([wm(ed, ix)]), day, N_BOOT_A)[0]),
           "phi": wm(ph, allx), "cross": wm(np.array([r["cross"] for _, _, r in rows]), allx),
           "fill_part": wm(np.array([r["fp"] for _, _, r in rows]), allx),
           "runaway_part": wm(np.array([r["ra"] for _, _, r in rows]), allx)}
    out["breakeven_gap"] = 3.5 - out["edge"] / out["phi"] if out["phi"] > 0 else None
    out["by_gap"] = {str(g): {"mean_edge": wm(ed + ph * (g - 3.5), allx),
                              "weight_share_edge_below_0": float(np.sum(wR * ((ed + ph * (g - 3.5)) < 0)) / wR.sum())}
                     for g in GAPS}
    fa, fb = sp == "fita", sp == "fitb"
    buckets, verdict = {}, {}
    for v in VARS:
        j = cols.index(v)
        sen = (X[:, j] == SENTINEL[v]) if v in SENTINEL else np.zeros(len(X), dtype=bool)
        cuts = np.unique(np.quantile(X[fa & ~sen, j], [1 / 3, 2 / 3]))
        b = np.digitize(X[:, j], cuts, right=True)        # right-closed: a value equal to a tied cut stays below it
        b[sen] = -1                                       # sentinel rows: their own cell, outside the terciles
        nb = len(cuts) + 1
        res = {"cuts": cuts.tolist(), "n_buckets": int(nb)}
        if sen.any():
            res["sentinel_cell"] = {name: ({"n": int((m & sen).sum()), "edge": wm(ed, np.where(m & sen)[0]),
                                            "phi": wm(ph, np.where(m & sen)[0])} if (m & sen).sum() >= 20 else None)
                                    for name, m in (("fita", fa), ("fitb", fb))}
        ok = True
        for name, m in (("fita", fa), ("fitb", fb)):
            cells = []
            for k in range(nb):
                ix = np.where(m & (b == k))[0]
                cells.append(None if len(ix) < 20 else
                             {"n": int(len(ix)), "edge": wm(ed, ix), "phi": wm(ph, ix),
                              "breakeven_gap": (3.5 - wm(ed, ix) / wm(ph, ix)) if wm(ph, ix) > 0 else None})
            res[name] = cells
            lo, hi = np.where(m & (b == 0))[0], np.where(m & (b == nb - 1))[0]
            if nb < 2 or len(lo) < 20 or len(hi) < 20:
                ok = False
                continue
            dd = wm(ed, hi) - wm(ed, lo)
            idx = np.where(m & ((b == 0) | (b == nb - 1)))[0]

            def f(ix, b=b, nb=nb):                          # ix indexes all snapshots
                l_, h_ = ix[b[ix] == 0], ix[b[ix] == nb - 1]
                return np.array([wm(ed, h_) - wm(ed, l_)]) if len(l_) and len(h_) else np.array([np.nan])
            se = float(_bse(lambda j, idx=idx, f=f: f(idx[j]), day[idx], N_BOOT_A)[0])
            res[f"{name}_top_minus_bottom"] = float(dd)
            res[f"{name}_se"] = se
        if ok:
            da, sa, db, sb = res["fita_top_minus_bottom"], res["fita_se"], res["fitb_top_minus_bottom"], res["fitb_se"]
            verdict[v] = bool(abs(da) > 2 * sa and np.sign(db) == np.sign(da) and abs(db) > 2 * sb)
        else:
            verdict[v] = None
        buckets[v] = res
    out["buckets"], out["state_changes_edge"] = buckets, verdict
    # model: FIT-a -> FIT-b
    from sklearn.metrics import r2_score
    m = G._fitw("lgbm", "reg", X[fa], ed[fa], wR[fa])
    pr = m.predict(X[fb])
    perm = np.random.default_rng(3).permutation(int(fa.sum()))
    msh = G._fitw("lgbm", "reg", X[fa][perm], ed[fa], wR[fa])
    prs = msh.predict(X[fb])
    ib = np.where(fb)[0]
    dec = np.digitize(pr, np.quantile(pr, np.linspace(0.1, 0.9, 9)))
    neg = ib[pr < 0]
    out["model"] = {"r2_fitb": float(r2_score(ed[fb], pr, sample_weight=wR[fb])),
                    "r2_fitb_shuffled": float(r2_score(ed[fb], prs, sample_weight=wR[fb])),
                    "deciles_realised_edge": [wm(ed, ib[dec == k]) if np.any(dec == k) else None for k in range(10)],
                    "deciles_predicted_edge": [float(pr[dec == k].mean()) if np.any(dec == k) else None for k in range(10)],
                    "pred_negative_weight_share": float(wR[neg].sum() / wR[fb].sum()) if len(neg) else 0.0}
    if len(neg) >= 20:
        re = wm(ed, neg)
        se = float(_bse(lambda j: np.array([wm(ed, neg[j])]), day[neg], N_BOOT_A)[0])
        out["model"].update(pred_negative_realised_edge=re, pred_negative_se=se,
                            identifiable_cross_states=bool(re < -2 * se))
    else:
        out["model"].update(pred_negative_realised_edge=None, identifiable_cross_states=False)
    return out


def a4_oracle(orc, lad):
    by = {e["seed"]: e for e in lad}
    for o in orc:
        assert abs(o["const3"] - by[o["seed"]]["S0"]["CONST3"]["is"]) < 1e-9, "oracle CONST3 != ladder CONST3"
    days = [o["day"] for o in orc]
    c3 = np.array([o["const3"] for o in orc])
    sav = {"hindsight_greedy": c3 - np.array([o["greedy"] for o in orc]),
           "sel0_predicted_greedy": c3 - np.array([o["sel0"] for o in orc]),
           "sel": c3 - np.array([by[o["seed"]]["S0"]["SEL"]["is"] for o in orc]),
           "placebo": c3 - np.array([np.mean([by[o["seed"]]["S0"][p]["is"] for p in PLC]) for o in orc])}
    out = {"n_orders": len(orc)}
    for k, v in sav.items():
        out[k] = {"saving_per_order": float(v.mean()), "se": G._se(v, days), "median": float(np.median(v)),
                  "p90": float(np.quantile(v, 0.9))}
    mix = np.zeros(len(H.ACTION_NAMES), dtype=int)
    for o in orc:
        for a in o["plan"].values():
            mix[a] += 1
    out["hindsight_committed_actions_per_order"] = float(mix.sum() / len(orc))
    out["hindsight_action_mix"] = {H.ACTION_NAMES[a]: int(mix[a]) for a in range(1, len(H.ACTION_NAMES))}
    out["points_tried_per_order"] = float(np.mean([len(o["steps"]) for o in orc]))
    out["sel0_interventions_per_order"] = float(np.mean([o["sel0_n_int"] for o in orc]))
    return out


def b_stage(rows):
    out = {"n_orders": len(rows), "n_days": len({r["day"] for r in rows})}
    for st in ("S1", "S0"):
        out[st] = _arm_block(rows, st, ARMS_B, N_BOOT_B)
    v = {}
    for arm in ("R4", "R3"):
        p = out["S1"][arm]["vs_const3"]
        a_ = p["d_cvar95"] <= -1.0 and p["d_cvar95"] + 2 * p["d_cvar95_se"] < 0
        b_ = p["d_U"] + 2 * p["d_U_se"] < 0
        c_ = p["d_mean"] + 2 * p["d_mean_se"] <= 0.20
        v[arm] = {"a_tail": bool(a_), "b_utility": bool(b_), "c_mean": bool(c_), "pass": bool(a_ and b_ and c_),
                  "d_mean": p["d_mean"], "d_mean_se": p["d_mean_se"], "d_cvar95": p["d_cvar95"],
                  "d_cvar95_se": p["d_cvar95_se"], "d_U": p["d_U"], "d_U_se": p["d_U_se"]}
    v["R4"]["decisive"] = True
    v["R3"]["decisive"] = False
    out["verdict"] = v
    return out


COL = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "magenta": "#ee7fac",
       "green": "#008a17", "violet": "#6a4ce2", "grid": "#d0d0d0", "text": "#191919", "text2": "#666666"}


def _figs(rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    plt.rcParams.update({"axes.edgecolor": COL["text2"], "axes.labelcolor": COL["text"], "xtick.color": COL["text2"],
                         "ytick.color": COL["text2"], "axes.spines.top": False, "axes.spines.right": False})
    if "A1" in rep:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, st, ttl in ((axs[0], "S0", "No impact, no latency (S0)"), (axs[1], "S1", "Impact I1 + 100 ms latency (S1)")):
            r = rep["A1"][st]
            if st == "S0" and "A2" in rep:
                fr = rep["A2"]["3.5"]["frontier"]
                ax.scatter([x["mean"] for x in fr.values()], [x["cvar95"] for x in fr.values()], s=14,
                           color=COL["grid"], label="fixed-rule grid", zorder=1)
            ax.scatter([r[p]["mean"] for p in PLC], [r[p]["cvar95"] for p in PLC], s=22, color=COL["orange"],
                       label="random placebos of SEL", zorder=2)
            main = ["TWAP", "A", "B", "CONST3", "R3", "R4", "SEL"]
            ax.scatter([r[a]["mean"] for a in main], [r[a]["cvar95"] for a in main], s=36, color=COL["blue"],
                       label="benchmarks and policies", zorder=3, edgecolors="white", linewidths=1.5)
            for a in main:
                ax.annotate(a, (r[a]["mean"], r[a]["cvar95"]), xytext=(5, 4), textcoords="offset points",
                            fontsize=8, color=COL["text"])
            ax.set_xlabel("mean IS (bps)")
            ax.set_ylabel("CVaR95: mean of the worst 5% (bps)")
            ax.set_title(ttl, fontsize=10, color=COL["text"])
            ax.grid(color="#eeeeee", linewidth=0.8)
            ax.legend(fontsize=7, frameon=False)
        fig.suptitle("Cost vs tail risk on identical FIT orders (lower-left is better)", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{FIGS}/ladder_frontier.png", dpi=110)
        plt.close(fig)
    if "A3" in rep and "buckets" in rep["A3"]:
        bk = rep["A3"]["buckets"]
        fig, axs = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
        for ax, v in zip(axs.ravel(), VARS):
            for off, sp, c in ((-0.18, "fita", COL["blue"]), (0.18, "fitb", COL["orange"])):
                cells = bk[v][sp]
                xs = [k + off for k, cc in enumerate(cells) if cc]
                ax.bar(xs, [cc["edge"] for cc in cells if cc], width=0.34, color=c,
                       label="FIT-a" if sp == "fita" else "FIT-b")
            ax.axhline(0, color=COL["text2"], linewidth=0.8)
            ax.set_title(v, fontsize=9)
            nb = len(bk[v]["fita"])
            ax.set_xticks(range(nb))
            ax.set_xticklabels({1: ["all"], 2: ["low", "high"]}.get(nb, ["low", "mid", "high"]), fontsize=8)
        axs[0, 0].set_ylabel("resting edge vs crossing (bps/unit)")
        axs[1, 0].set_ylabel("resting edge vs crossing (bps/unit)")
        axs[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle("Effective passive edge over 30 s by market state (CONST3; terciles cut on FIT-a)", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{FIGS}/edge_by_state.png", dpi=110)
        plt.close(fig)
    if "A4" in rep:
        r = rep["A4"]
        ks = ["hindsight_greedy", "sel0_predicted_greedy", "sel", "placebo"]
        lab = ["hindsight\ngreedy", "predicted\ngreedy (tau 0)", "selective\npolicy", "random\nplacebo"]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.bar(range(4), [r[k]["saving_per_order"] for k in ks], yerr=[2 * (r[k]["se"] or 0) for k in ks],
               color=[COL["blue"], COL["aqua"], COL["aqua"], COL["orange"]], width=0.6, capsize=3)
        ax.axhline(0, color=COL["text2"], linewidth=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(lab, fontsize=8)
        ax.set_ylabel("saving vs CONST3 per order (bps)")
        ax.set_title("Coherent sequential oracle (one realised path per order; +-2 SE)", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{FIGS}/oracle.png", dpi=110)
        plt.close(fig)
    if "B" in rep:
        r = rep["B"]["S1"]
        arms = [a for a in ARMS_B if a != "CONST3"]
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, k, ttl in ((axs[0], "d_mean", "mean IS vs CONST3"), (axs[1], "d_cvar95", "CVaR95 vs CONST3")):
            ax.bar(range(len(arms)), [r[a]["vs_const3"][k] for a in arms],
                   yerr=[2 * r[a]["vs_const3"][k + "_se"] for a in arms], capsize=3, width=0.6,
                   color=[COL["blue"] if a == "R4" else COL["grid"] for a in arms])
            ax.axhline(0, color=COL["text2"], linewidth=0.8)
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels(arms, fontsize=8)
            ax.set_title(ttl + " (bps, +-2 SE)", fontsize=10)
        fig.suptitle("Stage B, tune days, impact I1 + 100 ms latency", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{FIGS}/r4_tune.png", dpi=110)
        plt.close(fig)


def analyse():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists: run once")
    rep = {}
    lad = _load(LADDER) if os.path.exists(LADDER) else None
    if lad:
        rep["A1"] = a1_ladder(lad)
        print("A1 done", flush=True)
        rep["A2"] = a2_fees(lad, _ml_per_gap())
        print("A2 done", flush=True)
        rep["A3"] = a3_edge(lad)
        print("A3 done", flush=True)
        if os.path.exists(ORACLE):
            rep["A4"] = a4_oracle(_load(ORACLE), lad)
            print("A4 done", flush=True)
    if os.path.exists(TUNE):
        rep["B"] = b_stage(_load(TUNE))
        print("B done", flush=True)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as fo:
        json.dump(rep, fo, indent=1, default=float)
    _figs(rep)
    short = {}
    if "A1" in rep:
        short["A1_skill_vs_luck"] = {st: rep["A1"][st]["skill_vs_luck"] for st in SETTINGS}
    if "A2" in rep:
        short["A2"] = {"const3_near_optimal_at_current_fees": rep["A2"]["const3_near_optimal_at_current_fees"],
                       "absorbed": {g: rep["A2"][str(g)]["ml_absorbed_by_fixed_rule"] for g in GAPS}}
    if "A3" in rep:
        short["A3"] = {k: rep["A3"].get(k) for k in ("edge", "phi", "breakeven_gap", "state_changes_edge")}
    if "A4" in rep:
        short["A4"] = {k: rep["A4"][k]["saving_per_order"] for k in ("hindsight_greedy", "sel0_predicted_greedy",
                                                                     "sel", "placebo")}
    if "B" in rep:
        short["B_verdict"] = rep["B"]["verdict"]
    print(json.dumps(short, indent=1, default=float))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selfcheck":
        selfcheck()
    elif mode == "ladder":
        ladder(int(sys.argv[2]))
    elif mode == "oracle":
        oracle(int(sys.argv[2]))
    elif mode == "r4tune":
        r4tune(int(sys.argv[2]))
    elif mode == "analyse":
        analyse()
    else:
        raise SystemExit(mode)
