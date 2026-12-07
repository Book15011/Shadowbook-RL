"""T9 diagnostics (REPORT ONLY; docs/REVIEW_PLAN.md "T9 diagnostics"). The T9 gates stand unchanged. FIT days only;
val and test never read. Everything below is fixed BEFORE any new simulation is run (committed with this file;
amended after a blind independent review, before any run).

QUESTIONS (from the user, 2026-12-06)
  D1 the hindsight oracle (20 bps): how it was built, double counting, what is left after hindsight and noise
     (already computed on the existing T9 data with benchmarks/t9_oracle_check.py and read before this
     file was written; repeated here for the record and per fee setting).
  D2 adverse selection: did resting more ahead fail BECAUSE the extra passive fills were adversely selected?
  D3 behaviour audit of the T9 selective policy (LightGBM): what drove its choices, when it intervened, right vs
     wrong decisions, tick-by-tick case studies.
  D4 tails: p95 / p99 / worst-order cost and forced-sweep losses, including the selective policy simulated end to
     end on whole orders for the first time.
  D5 fee sensitivity: do market-aware decisions become valuable at other maker-taker fee gaps?
  F  "Can ML predict whether we actually want our order to fill at this moment, at this price and quantity?"

RUNS (configs/system_v3.yaml, impact off, as T9)
  selfcheck  The recorder reproduces T9Exec (features at points, IS); a policy firing one action at one point
          equals T9's forced replay; a policy firing at every point runs and restores the band; record_seed on
          2 real orders per split reproduces the stored T9 costs.
  record  The T9 dataset orders again (FIT-a 9,740,000+ n 2000; FIT-b 9,540,000+ n 1000). Deliberate reuse: the
          simulator is deterministic, so every stored T9 cost must be reproduced (asserted, |diff| < 1e-9) and the
          sampled points must be the same (asserted). Per order: CONST3 with every fill stored (compact: tick,
          price, size, maker / taker / forced, merged per tick and kind), the 1 s mid path, and a feature snapshot
          every 1 s while an order rests; the five T9 actions at the same sampled points (fill summaries); and two
          whole-order rules on the same order, R4 (rest 20% ahead) and R5 (rest 2 bps back), stored like CONST3
          (they vary the quantity and the price of our passive order). A finished split is skipped on a rerun.
  fitpolicy  Refits the T9 Gate 3 LightGBM cost models per outer fold (same folds, same rows, same settings, same
          per-fold tau as results/t9_headroom.json) and asserts the refit reproduces the Gate 3 choices
          (agreement >= 99.9%); saves them for 'tails' and D3. Separate process (no OpenMP before the worker fork).
  tails   The Gate 3b orders again (FIT-a 9,760,000+ n 300; FIT-b 9,560,000+ n 500): CONST3, R1..R5 and SEL = the
          Gate 3 selective policy run end to end (at every 5 s point with no action window running; the model of
          the fold that did NOT train on that order's day; a day not in the T9 data uses fold 0). Identity: the
          R1..R5 mean savings must equal results/t9_construles.json (asserted, |diff| < 1e-9).
  cases   8 decisions of the Gate 3 policy (2 largest-right, 2 median-right, 2 largest-wrong, 2 median-wrong by
          realised cost), re-simulated with a per-tick trace; one figure each (book, our order, fills, progress,
          both paths) in results/t9_diag_cases/. (The trace shows the resting order before that tick's order.)
  analyse Everything below -> results/t9_diag.json and figures.

DEFINITIONS
  Fill tick: the env processes tick k in one step (book k, trades in (k-1, k]); fills of that step are tagged k
    (observed at the next act() and tagged one tick back; the fills of the last step -- an order completing early
    or the horizon tick 2999 with CONST3's last cross and any env sweep -- are tagged with the tick of the last
    act(), i.e. the last processed tick).
  Cost decomposition of one order (bps of arrival x order size; exact, asserted against the env's IS):
    IS = fees + capture + timing, capture = sum qty * s * (fill price - mid at the fill tick),
    timing = sum qty * s * (mid at the fill tick - arrival); each split into maker / taker / forced fills.
    terminal cost = capture + taker fee of the non-passive fills at the horizon tick 2999 (CONST3's own last-tick
    completion plus any env sweep; 0 for an order that completed earlier).
  Markout of a passive fill at h = 5 / 30 / 60 s: s * (mid(min(t + h, end)) - fill price) / arrival in bps,
    positive = good for us (a buyer whose price then rises bought cheaply). PRIMARY (D2) = capped at the order's
    last tick, so every fill counts in both runs (fills near the end get a shorter horizon, which pulls the
    later-filling run's markouts towards 0); also reported uncensored (only fills with t + h before the end).
  Marginal markout of the EXTRA passive fills of an action = (sum over runs of qty x markout, action - CONST3) /
    (passive qty, action - CONST3): the quality of the fills the action ADDED.

D2 ADVERSE SELECTION (pre-registered reading): primary = whole-order R4 vs CONST3 on the record orders, capped
  30 s markout. (a) EXISTS: the marginal markout of R4's extra passive fills is < 0 by > 2 SE AND below CONST3's
  own passive-fill markout by > 2 SE (day-clustered bootstrap of the ratio / difference). (b) EXPLAINS the null
  result: (a) holds AND the net value per extra passive unit, (sum qty x markout difference - fee difference) /
  extra passive qty = markout + fee saved per extra unit, has its upper 2-SE bound below half the fee saved per
  extra unit (the markout loss eats at least half of the fee saving, with confidence). (a) without (b):
  "exists, does not (clearly) explain".
  Also reported: uncensored markouts, the same at the T9 points for rest_ahead_10 / 20, the full decomposition of
  the cost difference (fees, capture, timing, forced).
D4 TAILS: per policy on the tails orders: mean, p95, p99, worst, CVaR95 (mean of the worst 5%) of IS; paired
  differences vs CONST3 with day-bootstrap SE (quantiles recomputed per bootstrap; p99 of 800 orders rests on ~8
  orders and its SE is rough; 'worst' has none); forced share, forced and terminal cost. Conditional view on
  CONST3's worst 5% (biased in favour of alternatives by regression to the mean, so also on each alternative's own
  worst 5%). Tail-guard check on the T9 points: a day-grouped 5-fold LightGBM sweep classifier for the CONST3
  path; in its top predicted-risk decile, the mean cost of each action.
D5 FEES: the taker fee stays 5.5 bps, the maker fee = 5.5 - gap, gap in {0, 1, 2, 3.5 (current), 5, 7}
  (gap 7 = a 1.5 bps maker rebate). No decision code reads fees (checked in review), so the fills are unchanged
  and every cost is re-priced exactly: cost(gap) = cost + (maker share of the action - maker share of CONST3) x
  (maker fee - 2.0). Per gap: per-action mean cost per point, oracle per point vs its independent-actions null,
  best single deviation per order, out-of-fold R^2, the T9 selective policy (Ridge and LightGBM, same procedure)
  with its shuffled control, and R1..R5 savings. CONST3 is not re-tuned per fee (stated). Reading: if at some
  gap the selective policy saves > 2 SE per point and beats its shuffled control by > 2 SE, the T9 failure is
  (at least partly) economic; if not at any gap, it is a predictability / decision limitation. (6 gaps x 2
  families = 12 looks: a single marginal pass is weak evidence.)
F  FILL DESIRABILITY. Events = passive fills grouped by tick, up to 20 sampled per run (seeded; weight = events /
  sampled); every statistic weights an event by weight x its quantity (a per-unit claim). Features = the 31 T9
  features + our order's distance behind the touch (bps), from the last 1 s snapshot at least LEAD before the
  fill tick (LEAD = 1 s or 5 s, and no older than LEAD + 1 s). Targets: 30 s markout (continuous; fills with
  t + 30 s after the order's end are excluded); UNWANTED_FEE = markout < -3.5 bps (crossing 30 s later as a taker
  would have been cheaper than this passive fill); UNWANTED = markout < 0 (a passive fill 30 s later would have
  been cheaper). Secondary label REPL = the run's own replacement cost: VWAP + average fee of all the run's later
  fills minus (this fill's price + maker fee), in bps; REPL < 0 = the units bought later were cheaper.
  Fit on FIT-a events, score on FIT-b events; Ridge / logistic and LightGBM (t8 settings); a shuffled-feature
  control and a day-bootstrap SE of the AUC; market vs order feature groups; deciles of predicted markout.
  THE VERDICT USES CONST3 EVENTS ONLY (R4 / R5 events are reported separately: pooling would let the model
  learn which rule produced the fill, which Gate 3b already answered; price and quantity effects are reported
  within each run). CONTROL for "fill-specific": the same models predicting the 30 s mid move (from 1 s after
  the snapshot) at random CONST3 resting snapshots with no passive fill in the next 2 s.
  ANSWER (pre-registered, CONST3, lead 1 s, LightGBM):
    "yes, usefully" if FIT-b AUC(UNWANTED_FEE) >= 0.60 and >= shuffled + 0.05 AND the worst predicted decile's
      mean 30 s markout is < -3.5 bps and < 0 by > 2 SE;
    "predictable but not worth acting on" if the AUC conditions hold but the decile condition does not;
    "no" otherwise.
  Interpretation limits (stated before the run): the labels are conditional on a fill happening, so deciles of
  fill events are not deciles of resting states; pulling an order also costs queue place and schedule pressure;
  so even "yes, usefully" only motivates a T9-style replay of "pull / step back when flagged", it is not a gain.
  The verdict does not use the no-fill control: the control only decides whether any signal is FILL-SPECIFIC
  (fill AUC clearly above the control AUC) or generic short-horizon price direction.

usage (repo root): python -I benchmarks/t9_diag.py selfcheck | record <workers> | fitpolicy | tails <workers> | cases
       | analyse
"""
import json
import os
import pickle
import sys
import time

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t9_headroom as H  # noqa: E402
from src.agents.exec_features import features  # noqa: E402

L, P = H.L, H.P
SNAP = 10                                   # 1 s feature snapshots
LEADS = (10, 50)                            # 1 s, 5 s
MARK_H = (50, 300, 600)                     # 5, 30, 60 s
MK0, TK0 = 2.0, 5.5                         # configs/system_v3.yaml
GAPS = (0.0, 1.0, 2.0, 3.5, 5.0, 7.0)
N_EV = 20
FEE_GAP = 3.5
WHOLE = {"R4": 4, "R5": 5}
RUN_ID = {"CONST3": 0, "R4": 1, "R5": 2}
SEEDS_REC = H.SEEDS
SEEDS_TAIL = {"fita": (9_760_000, 300), "fitb": (9_560_000, 500)}
D = "/tmp/review_checks"
REC = {s: f"{D}/t9diag_record_{s}.jsonl" for s in SEEDS_REC}
TAILS = f"{D}/t9diag_tails.jsonl"
POLICY = f"{D}/t9diag_policy.pkl"
CHOICE = f"{D}/t9diag_choice.json"
OUT = "results/t9_diag.json"
FIGS = "results/t9_diag"
CASES = "results/t9_diag_cases"
T9_DATA = H.DATA
if os.environ.get("T7_SMOKE"):
    D = "/tmp/review_checks/t7smoke"
    SEEDS_TAIL = {"fita": (9_760_000, 6), "fitb": (9_560_000, 6)}     # = the T9 smoke construles orders
    REC = {s: f"{D}/t9diag_record_{s}.jsonl" for s in SEEDS_REC}
    TAILS, POLICY, CHOICE = f"{D}/t9diag_tails.jsonl", f"{D}/t9diag_policy.pkl", f"{D}/t9diag_choice.json"
    OUT, FIGS, CASES = f"{D}/t9_diag.json", f"{D}/t9_diag", f"{D}/t9_diag_cases"
FEATS_F = H.FEATS9 + ["rest_off_bps"]
CI = H.FEATS9.index("cover")


class Rec(H.T9Exec):
    """T9Exec + fill tick tags, optional 1 s feature snapshots, optional selective policy."""

    def __init__(self, env, window, force=None, const=None, snap=False, record=False, policy=None):
        self.snap, self.policy = snap, policy
        super().__init__(env, window, force=force, record=record, const=const)

    def reset(self):
        super().reset()
        self.nf, self.fill_t, self.snaps, self.last_t = 0, [], {}, 0
        self.n_int, self.mix = 0, [0] * len(H.ACTION_NAMES)

    def _tag(self, e, t_obs):
        """Fills appended since the last call came from the step that processed tick t_obs - 1."""
        f = e._episode_fills
        while self.nf < len(f):
            self.fill_t.append(max(0, int(t_obs) - 1))
            self.nf += 1

    def _x(self, e, t, short):
        """Exactly T9Exec's recorded point features (identity-checked in selfcheck)."""
        q, rem = e.qty_total, e.qty_remaining
        st = [float(self.deadline is not None),
              float((self.deadline - t) / 10.0) if self.deadline is not None else 0.0,
              float(e._resting.own_qty_remaining / q) if e._resting is not None else 0.0,
              float(e._resting.q_ahead / q) if e._resting is not None else 0.0]
        return features(e, max(short, 1e-12), rem, t) + P.extra_features(e, rem, t) + st

    def act(self):
        e = self._e()
        t = e._tick_idx - e._episode_start
        self._tag(e, t)
        self.last_t = int(t)
        rem = e.qty_remaining
        if self.snap and t % SNAP == 0 and e._resting is not None and rem > 1e-9 and e._resting_price is not None:
            q = e.qty_total
            short = self._target_now(t) * q - (q - rem)
            tk = e._ticks[e._tick_idx]
            own_best = tk.best_bid if e.side == 1 else tk.best_ask
            off = e.side * (own_best - e._resting_price) / tk.mid_price * 1e4
            self.snaps[int(t)] = self._x(e, t, short) + [float(off)]
        if self.policy is not None and self.const is None:
            pt = self._point(e, t)
            active = ((self.ahead is not None and t < self.ahead[1]) or
                      (self.back_until is not None and t < self.back_until) or self.pending is not None)
            if pt is not None and not active:
                a = self.policy(self._x(e, t, pt[0]))
                self.force = (t, a) if a else None
                if a:
                    self.n_int += 1
                    self.mix[a] += 1
        return super().act()


def _summ(env, ex, is_bps, store=False):
    """Exact cost decomposition and passive-fill markouts of the finished order (+ compact fills / 1 s mids)."""
    T, i0, s, arr, q = env._ticks, env._episode_start, env.side, env.arrival_price, env.qty_total
    n = len(T) - i0
    mids = np.array([T[i0 + k].mid_price for k in range(n)])
    F = env._episode_fills
    assert len(ex.fill_t) == len(F), (len(ex.fill_t), len(F))
    o = {"is": float(is_bps)}
    for c in ("m", "t", "f"):
        o["q_" + c] = o["cap_" + c] = o["tim_" + c] = 0.0
    mk = {str(h): 0.0 for h in MARK_H}                       # capped at the order's end (all passive fills)
    mku = {str(h): [0.0, 0.0] for h in MARK_H}               # uncensored: [sum qty x markout, qty]
    mk_end = term = 0.0
    last = max(ex.fill_t) if ex.fill_t else n - 1
    comp = {}
    for f, t in zip(F, ex.fill_t):
        tt = min(t, n - 1)
        m, qq = mids[tt], f["qty"]
        c = "f" if f.get("forced") else ("m" if f.get("is_maker") else "t")
        o["q_" + c] += qq / q
        o["cap_" + c] += qq * s * (f["price"] - m) / arr * 1e4 / q
        o["tim_" + c] += qq * s * (m - arr) / arr * 1e4 / q
        if c == "m":
            for h in MARK_H:
                mk[str(h)] += qq * s * (mids[min(tt + h, n - 1)] - f["price"]) / arr * 1e4 / q
                if tt + h < n:
                    mku[str(h)][0] += qq * s * (mids[tt + h] - f["price"]) / arr * 1e4 / q
                    mku[str(h)][1] += qq / q
            mk_end += qq * s * (mids[n - 1] - f["price"]) / arr * 1e4 / q
        elif tt == n - 1:
            term += qq * (s * (f["price"] - m) / arr * 1e4 + TK0) / q
        if store:
            a = comp.setdefault((tt, c), [0.0, 0.0])
            a[0] += qq
            a[1] += qq * f["price"]
    assert abs(o["q_m"] + o["q_t"] + o["q_f"] - 1.0) < 1e-6, "order not complete"
    fees = o["q_m"] * MK0 + (o["q_t"] + o["q_f"]) * TK0
    # E2 (charge="integrated"): synthetic impact accounting on top of the fill prices; 0.0 otherwise
    adj = env._impact_adj_bps() if hasattr(env, "_impact_adj_bps") else 0.0
    recon = sum(o[k + c] for k in ("cap_", "tim_") for c in ("m", "t", "f")) + fees + adj
    assert abs(recon - is_bps) < 1e-6 * max(1.0, abs(is_bps)), (recon, is_bps)
    o.update(impact_adj=adj, fees=fees, mk=mk, mku=mku, mk_end=mk_end, forced_cost=o["cap_f"] + o["q_f"] * TK0, term_cost=term,
             last_fill_tick=int(last))
    if store:
        o["fills"] = [[int(t), round(v[1] / v[0], 2), float(f"{v[0] / q:.6g}"), c] for (t, c), v in sorted(comp.items())]
        o["mid1s"] = [round(float(x), 2) for x in mids[::SNAP]]
        o["arr"], o["side"] = float(arr), int(s)
    return o


def _events(env, ex, seed, run):
    """Sampled passive-fill events (labels + lead snapshots) and sampled no-fill resting snapshots (control)."""
    T, i0, s, arr = env._ticks, env._episode_start, env.side, env.arrival_price
    n = len(T) - i0
    mids = np.array([T[i0 + k].mid_price for k in range(n)])
    fl = [(min(t, n - 1), f) for f, t in zip(env._episode_fills, ex.fill_t)]
    by = {}
    for t, f in fl:
        if f.get("is_maker") and not f.get("forced"):
            a = by.setdefault(t, [0.0, 0.0])
            a[0] += f["qty"]
            a[1] += f["qty"] * f["price"]
    ticks = sorted(by)
    rng = np.random.default_rng([seed, 17, RUN_ID[run]])
    out = []
    if ticks:
        pick = sorted(rng.choice(len(ticks), size=min(N_EV, len(ticks)), replace=False).tolist())
        wt = len(ticks) / len(pick)
        for j in pick:
            t = ticks[j]
            qty, vw = by[t][0], by[t][1] / by[t][0]
            m = {str(h): (float(s * (mids[t + h] - vw) / arr * 1e4) if t + h < n else None) for h in MARK_H}
            later = [(f["qty"], f["price"], MK0 if (f.get("is_maker") and not f.get("forced")) else TK0)
                     for tt, f in fl if tt > t]
            if later:
                lq = sum(x[0] for x in later)
                repl = (s * (sum(x[0] * x[1] for x in later) / lq - vw) / arr * 1e4
                        + sum(x[0] * x[2] for x in later) / lq - MK0)
            else:
                repl = None
            x = {}
            for lead in LEADS:
                cand = [k for k in ex.snaps if t - lead - SNAP < k <= t - lead]
                x[str(lead)] = [round(v, 6) for v in ex.snaps[max(cand)]] if cand else None
            out.append({"kind": "fill", "run": run, "t": int(t), "qty": float(qty / env.qty_total), "w": float(wt),
                        "m": m, "repl": repl, "x": x})
    if run == "CONST3" and ex.snaps:
        fill_ticks = set(ticks)
        ok = [k for k in sorted(ex.snaps)
              if not any(k < u <= k + 2 * SNAP for u in fill_ticks) and k + SNAP + 300 < n]
        if ok:
            pick = sorted(rng.choice(len(ok), size=min(N_EV, len(ok)), replace=False).tolist())
            wt = len(ok) / len(pick)
            for j in pick:
                k = ok[j]
                mv = float(s * (mids[k + SNAP + 300] - mids[k + SNAP]) / arr * 1e4)
                out.append({"kind": "snap", "run": run, "t": int(k), "w": float(wt), "move30": mv,
                            "x": [round(v, 6) for v in ex.snaps[k]]})
    return out


def _run(w, seed, store=False, **kw):
    env = w["fw"].unwrapped
    band = env.target_ceiling_band
    ex = Rec(env, w["window"], **kw)
    try:
        is_bps, day = L._episode(w, ex, seed)
    finally:
        env.target_ceiling_band = band
    ex._tag(env, ex.last_t + 1)                          # the last step processed tick last_t (early finish or horizon)
    return is_bps, day, ex, _summ(env, ex, is_bps, store=store)


# ------------------------------------------------------------------------------------------------- selfcheck
def selfcheck():
    w = L._setup("fita")
    env = w["fw"].unwrapped
    env.impact_params = None
    band0 = env.target_ceiling_band
    for seed in range(9_739_990, 9_739_995):
        ref, _, ex_ref = H._run(w, seed, record=True)
        seen = []

        def pol(x):
            seen.append(x)
            return 0
        got, _, ex, s = _run(w, seed, record=True, snap=True, policy=pol, store=True)
        assert got == ref, (seed, got, ref)
        assert len(seen) == len(ex.points) == len(ex_ref.points), (len(seen), len(ex.points))
        for x, p in zip(seen, ex.points):
            assert np.array_equal(np.array(x), np.array(p["x"]), equal_nan=True)
        assert ex.snaps, "no snapshots"
        assert max(ex.fill_t) <= H.L.H - 1
        # one action at one point through the policy path == T9's forced replay
        tp = ex_ref.points[len(ex_ref.points) // 2]["t"]
        for a in range(1, len(H.ACTION_NAMES)):
            want, _, _ = H._run(w, seed, force=(tp, a))
            got_a = _fire_once(w, seed, tp, a)
            assert got_a == want, ("policy path != forced replay", seed, tp, a, got_a, want)
        # a policy that rests 20% ahead at every allowed point: runs, and the band is back whenever no window runs
        bad = []

        class BandCheck(Rec):
            def act(self_i):
                out = super().act()
                e = self_i._e()
                if self_i.ahead is None and e.target_ceiling_band != band0:
                    bad.append(e._tick_idx - e._episode_start)
                return out
        bandv = env.target_ceiling_band
        ex_all = BandCheck(env, w["window"], policy=lambda x: 4)
        try:
            got_all, _ = L._episode(w, ex_all, seed)
        finally:
            env.target_ceiling_band = bandv
        assert not bad, ("band not restored outside a window", bad[:5])
        assert ex_all.n_int >= 1
        print(f"  seed {seed}: IS {got:.4f} points {len(seen)} snapshots {len(ex.snaps)} fills stored "
              f"{len(s['fills'])} last fill tick {s['last_fill_tick']} maker {s['q_m']:.2f} | always-R4-policy "
              f"{ex_all.n_int} interventions, IS {got_all:.4f}")
    exp = {}
    for split in SEEDS_REC:
        s0 = SEEDS_REC[split][0]
        for line in open(T9_DATA[split]):
            e = json.loads(line)
            if e["seed"] in (s0, s0 + 1):
                exp[e["seed"]] = (split, [(r["t"], r["cost"], r["x"]) for r in e["rows"]])
    for sd, (split, rows) in sorted(exp.items()):
        r = record_seed((split, sd, rows))
        print(f"  record_seed {split} {sd}: {len(r['pts'])} points reproduced, {len(r['events'])} events, "
              f"R4 IS {r['whole']['R4']['is']:.3f}")
    print("selfcheck OK")


def _fire_once(w, seed, tp, a):
    """Run with a policy that returns action a only at tick tp (decision points are 5 s boundaries)."""
    env = w["fw"].unwrapped
    state = {}

    class One(Rec):
        def act(self_i):
            e = self_i._e()
            state["t"] = e._tick_idx - e._episode_start
            return super().act()
    band = env.target_ceiling_band
    ex = One(env, w["window"], policy=lambda x: a if state["t"] == tp else 0)
    try:
        is_bps, _ = L._episode(w, ex, seed)
    finally:
        env.target_ceiling_band = band
    return is_bps


# ------------------------------------------------------------------------------------------------- record
def record_seed(task):
    split, seed, exp = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    base, day, ex0, s0 = _run(w, seed, record=True, snap=True, store=True)
    ev = _events(env, ex0, seed, "CONST3")
    pts = ex0.points
    rng = np.random.default_rng([seed, 9])                     # exactly t9_headroom.dataset_seed's draw
    inp = [i for i, p in enumerate(pts) if p["in_play"]]
    onp = [i for i, p in enumerate(pts) if not p["in_play"]]
    pick_in = rng.choice(inp, size=min(H.N_POINTS, len(inp)), replace=False).tolist() if inp else []
    pick_on = rng.choice(onp, size=min(H.N_POINTS_ON, len(onp)), replace=False).tolist() if onp else []
    ks = sorted(set(pick_in) | set(pick_on))
    assert [pts[k]["t"] for k in ks] == [e[0] for e in exp], "sampled points differ from the T9 dataset"
    for k, e in zip(ks, exp):
        assert np.allclose(pts[k]["x"], e[2], rtol=0, atol=1e-12, equal_nan=True), "point features differ from T9"
    acts = []
    for k, (t, cost, _) in zip(ks, exp):
        row = []
        for a in range(1, len(H.ACTION_NAMES)):
            is_a, _, exa, sa = _run(w, seed, force=(t, a))
            assert exa.applied == t
            assert abs((is_a - base) - cost[a]) < 1e-9, ("T9 cost not reproduced", seed, t, a, is_a - base, cost[a])
            row.append(sa)
        acts.append({"t": t, "acts": row})
    whole = {}
    for name, a in WHOLE.items():
        _, _, exr, sr = _run(w, seed, const=a, snap=True, store=True)
        assert exr.applied == 0
        whole[name] = sr
        ev += _events(env, exr, seed, name)
    return {"seed": seed, "day": day, "base": s0, "pts": acts, "whole": whole, "events": ev}


def record(workers):
    for split, (s0, n) in SEEDS_REC.items():
        if os.path.exists(REC[split]):
            print(f"{REC[split]} exists: split done, skipped", flush=True)
            continue
        exp = {}
        for line in open(T9_DATA[split]):
            e = json.loads(line)
            exp[e["seed"]] = [(r["t"], r["cost"], r["x"]) for r in e["rows"]]
        assert sorted(exp) == list(range(s0, s0 + n)), "T9 dataset seeds differ"
        os.makedirs(D, exist_ok=True)
        t0 = time.time()
        with open(REC[split] + ".part", "w") as fl, L._pool(workers) as pool:
            for r in pool.imap_unordered(record_seed, [(split, s, exp[s]) for s in range(s0, s0 + n)], chunksize=1):
                fl.write(json.dumps(r) + "\n")
                fl.flush()
        os.replace(REC[split] + ".part", REC[split])
        print(f"record {split}: {n} orders in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- policy
def _t9_rows():
    A, B = H._load("fita"), H._load("fitb")
    eps = A + B
    return eps, [r for e in eps for r in e["rows"]]


def fitpolicy():
    if os.path.exists(POLICY):
        raise SystemExit(f"{POLICY} exists")
    eps, rows = _t9_rows()
    t9 = json.load(open(H.OUT))
    taus = t9["selective"]["lgbm"]["taus"]
    v, _, choice, taus_re, _ = H.selective(eps, rows, "lgbm", H.FEATS9)
    assert taus_re == taus, (taus_re, taus)
    assert abs(float(v.mean()) - t9["selective"]["lgbm"]["saving_per_point"]) < 1e-12, "Gate 3 not reproduced"
    outer = H._folds(rows, 5, 1)
    fold_of_day = {r["day"]: int(g) for r, g in zip(rows, outer)}
    import lightgbm as lgb
    models, mine = [], np.zeros(len(rows), dtype=int)
    X = H._X(rows, H.FEATS9)
    for f in range(5):
        tr = [r for r, g in zip(rows, outer) if g != f]
        Xtr = H._X(tr, H.FEATS9)
        ms = []
        for a in range(1, len(H.ACTION_NAMES)):
            m = P._family("lgbm", "reg").fit(Xtr, np.array([r["cost"][a] for r in tr]))
            ms.append(m.booster_.model_to_string())
        models.append(ms)
        bs = [lgb.Booster(model_str=s) for s in ms]
        te = np.where(outer == f)[0]
        Pm = np.zeros((len(te), len(H.ACTION_NAMES)))
        for a, b in enumerate(bs, start=1):
            Pm[:, a] = b.predict(X[te], num_threads=1)
        mine[te] = H._choose(Pm, taus[f])
    agree = float((mine == choice).mean())
    print(f"refit policy agrees with the Gate 3 choices on {agree:.5f} of points", flush=True)
    assert agree >= 0.999
    with open(POLICY, "wb") as fo:
        pickle.dump({"models": models, "taus": taus, "fold_of_day": fold_of_day, "outer": outer.tolist()}, fo)
    with open(CHOICE, "w") as fo:
        json.dump({"choice": choice.tolist()}, fo)


_POL = {}


def _policy_for(day):
    if "p" not in _POL:
        import lightgbm as lgb
        z = pickle.load(open(POLICY, "rb"))
        _POL["p"] = dict(z, boosters=[[lgb.Booster(model_str=s) for s in ms] for ms in z["models"]])
    z = _POL["p"]
    f = z["fold_of_day"].get(day, 0)
    bs, tau = z["boosters"][f], z["taus"][f]

    def pol(x):
        x = np.array(x, dtype=float)
        x[CI] = np.clip(x[CI], 0.0, H.COVER_CLIP)
        c = np.array([b.predict(x[None, :], num_threads=1)[0] for b in bs])
        j = int(c.argmin())
        return j + 1 if -c[j] > tau else 0
    return pol, f


# ------------------------------------------------------------------------------------------------- tails
def tails_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    _, day, _, s0 = _run(w, seed)
    out = {"seed": seed, "day": day, "CONST3": s0}
    for name, a in H.RULES.items():
        _, _, _, out[name] = _run(w, seed, const=a)
    pol, f = _policy_for(day)
    _, _, exs, ss = _run(w, seed, policy=pol)
    ss.update(n_int=exs.n_int, mix=exs.mix, fold=f)
    out["SEL"] = ss
    return out


def tails(workers):
    if os.path.exists(TAILS):
        raise SystemExit(f"{TAILS} exists")
    if not os.path.exists(POLICY):
        raise SystemExit("run 'fitpolicy' first")
    tasks = [(sp, s0 + i) for sp, (s0, n) in SEEDS_TAIL.items() for i in range(n)]
    t0 = time.time()
    with open(TAILS + ".part", "w") as fl, L._pool(workers) as pool:
        for r in pool.imap_unordered(tails_seed, tasks, chunksize=1):
            fa = SEEDS_TAIL["fita"]
            r["split"] = "fita" if fa[0] <= r["seed"] < fa[0] + fa[1] else "fitb"
            fl.write(json.dumps(r) + "\n")
            fl.flush()
    os.replace(TAILS + ".part", TAILS)
    print(f"tails: {len(tasks)} orders in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- cases
class Tracer(Rec):
    def reset(self):
        super().reset()
        self.trace = []

    def act(self):
        out = super().act()
        e = self._e()
        t = e._tick_idx - e._episode_start
        tk = e._ticks[e._tick_idx]
        q = e.qty_total
        self.trace.append((t, tk.mid_price, tk.best_bid, tk.best_ask,
                           e._resting_price if e._resting is not None else np.nan,
                           e._resting.own_qty_remaining / q if e._resting is not None else 0.0,
                           e._resting.q_ahead / q if e._resting is not None else 0.0,
                           (q - e.qty_remaining) / q, self._target_now(t)))
        return out


def _pick_cases(rows, choice):
    idx = np.where(choice > 0)[0]
    c = np.array([rows[i]["cost"][choice[i]] for i in idx])
    out = []
    for ii, cc, tag in ((idx[c < 0], c[c < 0], "right"), (idx[c > 0], c[c > 0], "wrong")):
        o = np.argsort(np.abs(cc))[::-1]
        if len(o) < 4:
            continue
        big = [int(ii[o[0]]), int(ii[o[1]])]
        med = [int(ii[o[len(o) // 2]]), int(ii[o[len(o) // 2 + 1]])]
        out += [(i, f"{tag}_largest") for i in big] + [(i, f"{tag}_median") for i in med]
    return out


def cases():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(CASES, exist_ok=True)
    eps, rows = _t9_rows()
    choice = np.array(json.load(open(CHOICE))["choice"])
    fa = H.SEEDS["fita"]
    split_of = {e["seed"]: ("fita" if fa[0] <= e["seed"] < fa[0] + fa[1] else "fitb") for e in eps}
    index = []
    for n_case, (i, tag) in enumerate(_pick_cases(rows, choice)):
        r = rows[i]
        a = int(choice[i])
        w = L._setup(split_of[r["seed"]])
        env = w["fw"].unwrapped
        env.impact_params = None
        paths = {}
        for name, force in (("CONST3", None), (H.ACTION_NAMES[a], (r["t"], a))):
            band = env.target_ceiling_band
            ex = Tracer(env, w["window"], force=force)
            try:
                is_bps, _ = L._episode(w, ex, r["seed"])
            finally:
                env.target_ceiling_band = band
            ex._tag(env, ex.last_t + 1)
            fills = [(t, f["price"], f["qty"] / env.qty_total, bool(f.get("is_maker")), bool(f.get("forced")))
                     for f, t in zip(env._episode_fills, ex.fill_t)]
            paths[name] = (np.array(ex.trace, dtype=float), fills, is_bps)
        d = paths[H.ACTION_NAMES[a]][2] - paths["CONST3"][2]
        assert abs(d - r["cost"][a]) < 1e-9
        t0 = r["t"]
        lo, hi = max(0, t0 - 300), t0 + 900
        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
        tr0 = paths["CONST3"][0]
        msk = (tr0[:, 0] >= lo) & (tr0[:, 0] <= hi)
        mid0 = tr0[msk, 1][0]
        bps = lambda p: (p - mid0) / mid0 * 1e4  # noqa: E731
        ax[0].plot(tr0[msk, 0] / 10, bps(tr0[msk, 2]), color="#888", lw=0.7, label="best bid")
        ax[0].plot(tr0[msk, 0] / 10, bps(tr0[msk, 3]), color="#bbb", lw=0.7, label="best ask")
        for (name, (tr, fl, _)), col in zip(paths.items(), ("#1f77b4", "#d62728")):
            mm = (tr[:, 0] >= lo) & (tr[:, 0] <= hi)
            ax[0].step(tr[mm, 0] / 10, bps(tr[mm, 4]), where="post", color=col, lw=1.2, label=f"{name}: our resting price")
            for t, p, qq, mkr, frc in fl:
                if lo <= t <= hi:
                    ax[0].scatter(t / 10, bps(p), s=10 + 400 * qq, color=col, marker="o" if mkr else ("X" if frc else "^"),
                                  alpha=0.7, edgecolor="k", lw=0.3)
            ax[1].plot(tr[mm, 0] / 10, tr[mm, 7], color=col, lw=1.4, label=f"{name}: filled")
            ax[1].plot(tr[mm, 0] / 10, tr[mm, 5], color=col, lw=0.8, ls=":", label=f"{name}: resting size")
        ax[1].plot(tr0[msk, 0] / 10, tr0[msk, 8], color="k", lw=0.8, ls="--", label="schedule target")
        for x in ax:
            x.axvline(t0 / 10, color="k", lw=0.8)
        ax[0].set_ylabel("bps from mid at window start")
        ax[1].set_ylabel("fraction of order")
        ax[1].set_xlabel("seconds into the order (o passive fill, ^ taker, X forced sweep; size ~ quantity)")
        ax[0].legend(fontsize=7, loc="upper left")
        ax[1].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"case {n_case + 1} ({tag}): {H.ACTION_NAMES[a]} at {t0 / 10:.1f} s, cost vs CONST3 {d:+.2f} bps "
                     f"(side {'buy' if env.side == 1 else 'sell'}, {r['day']})", fontsize=10)
        fn = f"{CASES}/case{n_case + 1}_{tag}_{H.ACTION_NAMES[a]}.png"
        fig.tight_layout()
        fig.savefig(fn, dpi=110)
        plt.close(fig)
        index.append({"case": n_case + 1, "tag": tag, "seed": r["seed"], "day": r["day"], "t": t0,
                      "action": H.ACTION_NAMES[a], "cost": d, "in_play": r["in_play"],
                      "x": dict(zip(H.FEATS9, r["x"])), "file": fn})
    with open(f"{CASES}/index.json", "w") as fo:
        json.dump(index, fo, indent=1)
    print(f"cases: {len(index)} figures in {CASES}")


# ------------------------------------------------------------------------------------------------- analysis
def _boot(fn, days, n=1000):
    """Day-clustered bootstrap SE of a statistic fn(index array)."""
    rng = np.random.default_rng(0)
    days = np.asarray(days)
    ud = sorted(set(days))
    by = {u: np.where(days == u)[0] for u in ud}
    vals = []
    for _ in range(n):
        ix = np.concatenate([by[u] for u in rng.choice(ud, len(ud))])
        try:
            vals.append(fn(ix))
        except (ValueError, ZeroDivisionError):
            pass
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.std(vals)) if len(vals) > 10 else float("nan")


def _se(v, days):
    v = np.asarray(v, dtype=float)
    return L._cluster_se(v, list(days)) if len(v) > 1 else float("nan")


def _load_rec():
    out = {}
    for sp in SEEDS_REC:
        out[sp] = sorted((json.loads(line) for line in open(REC[sp])), key=lambda e: e["seed"])
    return out


def _ratio(num, den):
    return float(num.sum() / den.sum()) if abs(den.sum()) > 1e-12 else float("nan")


def d1_oracle(eps, rows, C):
    W = np.array([r["w"] for r in rows])
    inplay = np.array([r["in_play"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    gain = np.maximum(0.0, -C.min(1))
    rng = np.random.default_rng(0)
    Cp = C.copy()
    for a in range(1, C.shape[1]):
        Cp[:, a] = rng.permutation(Cp[:, a])
    best_single = {e["seed"]: 0.0 for e in eps}
    tot = {e["seed"]: 0.0 for e in eps}
    for g, w_, s in zip(gain, W, seeds):
        best_single[s] = max(best_single[s], g)
        tot[s] += g * w_
    return {"published_sum_of_weighted_point_gains": float(np.mean(list(tot.values()))),
            "share_from_on_schedule_points": float((gain * W)[~inplay].sum() / (gain * W).sum()),
            "per_point_gain": float(gain.mean()),
            "per_point_gain_independent_actions_null": float(np.maximum(0, -Cp.min(1)).mean()),
            "best_single_deviation_per_order": float(np.mean(list(best_single.values()))),
            "hindsight_best_action_share": {H.ACTION_NAMES[a]: float((C.argmin(1) == a).mean()) for a in range(C.shape[1])}}


def _oof_r2(rows, C):
    from sklearn.metrics import r2_score
    folds = H._folds(rows, 5, 1)
    out = {}
    for fam in ("ridge", "lgbm"):
        Pm = np.zeros_like(C)
        for f in range(5):
            tr = [r for r, g in zip(rows, folds) if g != f]
            te = [r for r, g in zip(rows, folds) if g == f]
            Pm[folds == f] = H._fit_predict(tr, te, fam, H.FEATS9)
        out[fam] = {H.ACTION_NAMES[a]: float(r2_score(C[:, a], Pm[:, a])) for a in range(1, C.shape[1])}
    return out


def d2_adverse(rec):
    eps = rec["fita"] + rec["fitb"]
    days = [e["day"] for e in eps]
    out = {}
    H_ = [str(h) for h in MARK_H]
    bnum = {h: np.array([e["base"]["mk"][h] for e in eps]) for h in H_}
    bq = np.array([e["base"]["q_m"] for e in eps])
    bunum = {h: np.array([e["base"]["mku"][h][0] for e in eps]) for h in H_}
    buq = {h: np.array([e["base"]["mku"][h][1] for e in eps]) for h in H_}
    out["const3_passive_markout_per_unit"] = {h: _ratio(bnum[h], bq) for h in H_}
    out["const3_passive_markout_per_unit_uncensored"] = {h: _ratio(bunum[h], buq[h]) for h in H_}
    comp = ("is", "fees", "cap_m", "cap_t", "cap_f", "tim_m", "tim_t", "tim_f", "q_m", "q_t", "q_f", "forced_cost",
            "term_cost")
    for name in WHOLE:
        dd = {k: np.array([e["whole"][name][k] - e["base"][k] for e in eps]) for k in comp}
        res = {"mean_diff_vs_const3": {k: float(v.mean()) for k, v in dd.items()},
               "se": {k: _se(v, days) for k, v in dd.items()}, "marginal_markout": {}}
        den = dd["q_m"]
        dfee = dd["fees"]
        for h in H_:
            num = np.array([e["whole"][name]["mk"][h] for e in eps]) - bnum[h]
            unum = np.array([e["whole"][name]["mku"][h][0] for e in eps]) - bunum[h]
            uden = np.array([e["whole"][name]["mku"][h][1] for e in eps]) - buq[h]
            mm = _ratio(num, den)
            res["marginal_markout"][h] = {
                "extra_passive_qty_per_order": float(den.mean()), "per_unit": mm,
                "se": _boot(lambda ix: _ratio(num[ix], den[ix]), days),
                "minus_const3_per_unit": mm - _ratio(bnum[h], bq),
                "se_minus": _boot(lambda ix: _ratio(num[ix], den[ix]) - _ratio(bnum[h][ix], bq[ix]), days),
                "net_per_extra_unit": _ratio(num - dfee, den),
                "se_net": _boot(lambda ix: _ratio(num[ix] - dfee[ix], den[ix]), days),
                "fee_saved_per_extra_unit": -_ratio(dfee, den),
                "uncensored_per_unit": _ratio(unum, uden),
                "uncensored_se": _boot(lambda ix: _ratio(unum[ix], uden[ix]), days)}
        out[name] = res
    m30 = out["R4"]["marginal_markout"]["300"]
    exists = bool(m30["per_unit"] < -2 * m30["se"] and m30["minus_const3_per_unit"] < -2 * m30["se_minus"])
    out["verdict_R4"] = {"adverse_selection_exists": exists,
                         "adverse_selection_explains_null": bool(exists and m30["net_per_extra_unit"] + 2 * m30["se_net"]
                                                                 < 0.5 * m30["fee_saved_per_extra_unit"]),
                         "markout_30s_per_extra_unit": m30["per_unit"], "fee_saved_per_extra_unit": m30["fee_saved_per_extra_unit"],
                         "net_per_extra_unit": m30["net_per_extra_unit"]}
    pts = [(e, p) for e in eps for p in e["pts"]]
    pdays = [e["day"] for e, _ in pts]
    for a in (3, 4):
        res = {}
        den = np.array([p["acts"][a - 1]["q_m"] - e["base"]["q_m"] for e, p in pts])
        for h in H_:
            num = np.array([p["acts"][a - 1]["mk"][h] - e["base"]["mk"][h] for e, p in pts])
            res[h] = {"per_unit": _ratio(num, den), "se": _boot(lambda ix: _ratio(num[ix], den[ix]), pdays),
                      "extra_passive_qty_per_point": float(den.mean())}
        res["mean_diff_components"] = {k: float(np.mean([p["acts"][a - 1][k] - e["base"][k] for e, p in pts]))
                                       for k in comp}
        out[f"points_{H.ACTION_NAMES[a]}"] = res
    return out


def _qstats(v):
    v = np.asarray(v)
    k = max(1, int(round(0.05 * len(v))))
    return {"mean": float(v.mean()), "p95": float(np.quantile(v, 0.95)), "p99": float(np.quantile(v, 0.99)),
            "worst": float(v.max()), "cvar95": float(np.sort(v)[-k:].mean())}


def d4_tails(rows_t9, tails_eps):
    eps = tails_eps
    cr = json.load(open(H.OUT_RULES))
    for sp in ("fita", "fitb"):                       # identity with the Gate 3b run
        ee = [e for e in eps if e["split"] == sp]
        for name in H.RULES:
            sv = -np.mean([e[name]["is"] - e["CONST3"]["is"] for e in ee])
            assert abs(sv - cr[sp][name]["saving"]) < 1e-9, ("Gate 3b not reproduced", sp, name, sv)
    days = [e["day"] for e in eps]
    pols = ["CONST3"] + list(H.RULES) + ["SEL"]
    out = {"n_orders": len(eps), "policies": {}}
    c3 = np.array([e["CONST3"]["is"] for e in eps])
    for p in pols:
        v = np.array([e[p]["is"] for e in eps])
        st = _qstats(v)
        for k in ("q_f", "q_m"):
            st[k] = float(np.mean([e[p][k] for e in eps]))
        for k in ("forced_cost", "term_cost"):
            x = [e[p][k] for e in eps]
            st[k + "_mean"], st[k + "_p99"] = float(np.mean(x)), float(np.quantile(x, 0.99))
        if p != "CONST3":
            d = v - c3
            st["diff_mean"] = float(d.mean())
            st["diff_mean_se"] = _se(d, days)
            for qn, qv in (("p95", 0.95), ("p99", 0.99)):
                st[f"diff_{qn}"] = float(np.quantile(v, qv) - np.quantile(c3, qv))
                st[f"diff_{qn}_se"] = _boot(lambda ix, qv=qv: np.quantile(v[ix], qv) - np.quantile(c3[ix], qv), days)
            st["diff_cvar95"] = st["cvar95"] - _qstats(c3)["cvar95"]
            st["diff_cvar95_se"] = _boot(lambda ix: _qstats(v[ix])["cvar95"] - _qstats(c3[ix])["cvar95"], days)
            k = max(1, int(round(0.05 * len(v))))
            st["on_const3_worst5pct_mean_diff"] = float(d[np.argsort(c3)[-k:]].mean())
            st["on_own_worst5pct_mean_diff"] = float(d[np.argsort(v)[-k:]].mean())
        if p == "SEL":
            st["interventions_per_order"] = float(np.mean([e["SEL"]["n_int"] for e in eps]))
            st["action_mix"] = np.sum([e["SEL"]["mix"] for e in eps], 0).tolist()
        out["policies"][p] = st
    folds = H._folds(rows_t9, 5, 1)
    y = np.array([r["sweep"][0] for r in rows_t9]).astype(int)
    pr = np.full(len(rows_t9), np.nan)
    X = H._X(rows_t9, H.FEATS9)
    for f in range(5):
        tr, te = folds != f, folds == f
        if y[tr].min() == y[tr].max():
            continue
        m = P._family("lgbm", "clf").fit(X[tr], y[tr])
        pr[te] = m.predict_proba(X[te])[:, 1]
    ok = np.isfinite(pr)
    if ok.sum() > 50:
        top = ok & (pr >= np.nanquantile(pr, 0.9))
        C = np.array([r["cost"] for r in rows_t9])
        tdays = [r["day"] for r, t in zip(rows_t9, top) if t]
        out["tail_guard_top_decile_sweep_risk"] = {
            "auc": P._auc(y[ok], pr[ok]), "base_rate_top": float(y[top].mean()), "base_rate_all": float(y.mean()),
            "mean_cost": {H.ACTION_NAMES[a]: float(C[top, a].mean()) for a in range(1, C.shape[1])},
            "se": {H.ACTION_NAMES[a]: _se(C[top, a], tdays) for a in range(1, C.shape[1])},
            "sweep_share_under_action": {H.ACTION_NAMES[a]: float(np.mean([r["sweep"][a] for r, t in zip(rows_t9, top) if t]))
                                         for a in range(C.shape[1])}}
    return out


def d3_audit(rows, choice):
    import lightgbm as lgb
    z = pickle.load(open(POLICY, "rb"))
    outer = np.array(z["outer"])
    X = H._X(rows, H.FEATS9)
    C = np.array([r["cost"] for r in rows])
    mkt = set(f for f in H.FEATS9 if f not in H.ORDER_FEATS)
    nA = len(H.ACTION_NAMES)
    con = np.zeros((len(rows), nA, len(H.FEATS9)))           # out-of-fold contributions of the deciding models
    for f in range(5):
        te = np.where(outer == f)[0]
        for a, s in enumerate(z["models"][f], start=1):
            con[te, a] = lgb.Booster(model_str=s).predict(X[te], pred_contrib=True, num_threads=1)[:, :-1]
    out = {"contributions_all_points": {}, "contributions_chosen_action_at_interventions": {},
           "intervened_vs_not": {}, "right_vs_wrong": {}}
    for a in range(1, nA):
        sh = np.abs(con[:, a]).mean(0)
        sh = sh / sh.sum()
        out["contributions_all_points"][H.ACTION_NAMES[a]] = {
            "top": [(H.FEATS9[i], round(float(sh[i]), 3)) for i in np.argsort(sh)[::-1][:8]],
            "market_share": float(sum(sh[i] for i, f in enumerate(H.FEATS9) if f in mkt))}
    for a in np.unique(choice[choice > 0]):
        ii = np.where(choice == a)[0]
        sh = np.abs(con[ii, a]).mean(0)
        sh = sh / sh.sum()
        sg = con[ii, a].mean(0)
        out["contributions_chosen_action_at_interventions"][H.ACTION_NAMES[a]] = {
            "n": int(len(ii)), "top": [(H.FEATS9[i], round(float(sh[i]), 3), round(float(sg[i]), 4))
                                       for i in np.argsort(sh)[::-1][:8]],
            "market_share": float(sum(sh[i] for i, f in enumerate(H.FEATS9) if f in mkt))}
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd

    def smd(m1, m0):
        if m1.sum() < 5 or m0.sum() < 5:
            return None
        d = Z[m1].mean(0) - Z[m0].mean(0)
        return [(H.FEATS9[i], round(float(d[i]), 3)) for i in np.argsort(np.abs(d))[::-1][:8]]
    out["intervened_vs_not"]["any"] = smd(choice > 0, choice == 0)
    for a in np.unique(choice[choice > 0]):
        out["intervened_vs_not"][H.ACTION_NAMES[a]] = smd(choice == a, choice == 0)
    cc = np.array([C[i, choice[i]] for i in range(len(rows))])
    out["right_vs_wrong"]["any"] = smd((choice > 0) & (cc < 0), (choice > 0) & (cc > 0))
    for a in np.unique(choice[choice > 0]):
        out["right_vs_wrong"][H.ACTION_NAMES[a]] = smd((choice == a) & (cc < 0), (choice == a) & (cc > 0))
    out["in_play_share_of_interventions"] = float(np.mean([rows[i]["in_play"] for i in np.where(choice > 0)[0]]))
    return out


def d5_fees(eps_t9, rows, rec, tails_eps):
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
    for gap in GAPS:
        mk = TK0 - gap
        Cg = C0 + dm * (mk - MK0)
        rg = [dict(r, cost=Cg[i].tolist()) for i, r in enumerate(rows)]
        res = {"maker_fee": mk, "taker_fee": TK0,
               "mean_cost_per_point": {H.ACTION_NAMES[a]: float(Cg[:, a].mean()) for a in range(1, Cg.shape[1])},
               "oracle": d1_oracle(eps_t9, rg, Cg), "oof_r2": _oof_r2(rg, Cg), "selective": {}}
        for fam in ("ridge", "lgbm"):
            v, days, choice, taus, _ = H.selective(eps_t9, rg, fam, H.FEATS9)
            vs, _, _, _, _ = H.selective(eps_t9, rg, fam, H.FEATS9, shuffle=True)
            res["selective"][fam] = {"saving_per_point": float(v.mean()), "se": _se(v, days),
                                     "shuffled": float(vs.mean()), "real_minus_shuffled": float((v - vs).mean()),
                                     "se_diff": _se(v - vs, days), "intervene": float((choice > 0).mean()),
                                     "taus": taus}
        rr = {}
        for name in H.RULES:
            d = np.array([e[name]["is"] - e["CONST3"]["is"] + (e[name]["q_m"] - e["CONST3"]["q_m"]) * (mk - MK0)
                          for e in tails_eps])
            rr[name] = {"saving": float(-d.mean()), "se": _se(-d, [e["day"] for e in tails_eps])}
        res["fixed_rules_saving"] = rr
        res["economic_reading"] = any(res["selective"][f]["saving_per_point"] > 2 * res["selective"][f]["se"] and
                                      res["selective"][f]["real_minus_shuffled"] > 2 * res["selective"][f]["se_diff"]
                                      for f in ("ridge", "lgbm"))
        out[str(gap)] = res
        print(f"fees gap {gap}: lgbm {res['selective']['lgbm']['saving_per_point']:+.4f} "
              f"(SE {res['selective']['lgbm']['se']:.4f}) ridge {res['selective']['ridge']['saving_per_point']:+.4f}",
              flush=True)
    t9 = json.load(open(H.OUT))["selective"]["lgbm"]["saving_per_point"]
    assert abs(out["3.5"]["selective"]["lgbm"]["saving_per_point"] - t9) < 1e-12, "re-pricing at current fees != T9"
    return out


def _fitw(fam, kind, X, y, w):
    m = P._family(fam, kind)
    if fam == "ridge":
        step = "ridge" if kind == "reg" else "logisticregression"
        return m.fit(X, y, **{f"{step}__sample_weight": w})
    return m.fit(X, y, sample_weight=w)


def _wmean(v, w):
    return float(np.sum(v * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def _wauc(y, p, w):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p, sample_weight=w)) if 0 < y.sum() < len(y) else float("nan")


def _mat(xs, lead=None):
    X = np.array([x["x"][lead] if lead is not None else x["x"] for x in xs], dtype=float)
    ci = FEATS_F.index("cover")
    X[:, ci] = np.clip(X[:, ci], 0.0, H.COVER_CLIP)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _clf_block(XA, yA, wA, XB, yB, wB, dB, cols_groups, perm):
    res = {}
    for fam in ("ridge", "lgbm"):
        if yA.min() == yA.max():
            continue
        for g, cols in cols_groups:
            m = _fitw(fam, "clf", XA[:, cols], yA, wA)
            p = m.predict_proba(XB[:, cols])[:, 1]
            res[f"{fam}|{g}"] = _wauc(yB, p, wB)
            if g == "all":
                res[f"{fam}|all|se"] = _boot(lambda ix: _wauc(yB[ix], p[ix], wB[ix]), dB, n=300)
        m = _fitw(fam, "clf", XA[perm], yA, wA)
        res[f"{fam}|shuffled"] = _wauc(yB, m.predict_proba(XB)[:, 1], wB)
    return res


def f_fills(rec):
    from scipy.stats import spearmanr
    out = {"n_events": {}, "by_run": {}, "by_lead": {}}
    ev = {sp: [dict(x, day=e["day"]) for e in rec[sp] for x in e["events"]] for sp in rec}
    fills = {sp: [x for x in v if x["kind"] == "fill"] for sp, v in ev.items()}
    snaps = {sp: [x for x in v if x["kind"] == "snap"] for sp, v in ev.items()}
    out["n_events"] = {sp: {"fills": len(fills[sp]), "snaps": len(snaps[sp])} for sp in ev}
    mkt = [i for i, f in enumerate(FEATS_F) if f not in H.ORDER_FEATS + ["rest_off_bps"]]
    ordf = [i for i, f in enumerate(FEATS_F) if f in H.ORDER_FEATS + ["rest_off_bps"]]
    groups = (("all", list(range(len(FEATS_F)))), ("market", mkt), ("order", ordf))
    for run in RUN_ID:
        rr = [x for x in fills["fita"] + fills["fitb"] if x["run"] == run and x["m"]["300"] is not None]
        if not rr:
            continue
        m = np.array([x["m"]["300"] for x in rr])
        w = np.array([x["w"] * x["qty"] for x in rr])
        off = [x["x"]["10"][-1] for x in rr if x["x"]["10"] is not None]
        out["by_run"][run] = {"n": len(rr), "mean_markout_30s": _wmean(m, w),
                              "share_unwanted": _wmean((m < 0).astype(float), w),
                              "share_unwanted_fee": _wmean((m < -FEE_GAP).astype(float), w),
                              "mean_rest_off_bps": float(np.mean(off)) if off else None}
    for lead in map(str, LEADS):
        sel = lambda xs, run: [x for x in xs if x["run"] == run and x["x"][lead] is not None  # noqa: E731
                               and x["m"]["300"] is not None]
        A, B = sel(fills["fita"], "CONST3"), sel(fills["fitb"], "CONST3")
        if len(A) < 50 or len(B) < 50:
            out["by_lead"][lead] = {"n_fita": len(A), "n_fitb": len(B), "skipped": True}
            continue
        XA, XB = _mat(A, lead), _mat(B, lead)
        mA, mB = np.array([x["m"]["300"] for x in A]), np.array([x["m"]["300"] for x in B])
        wA, wB = np.array([x["w"] * x["qty"] for x in A]), np.array([x["w"] * x["qty"] for x in B])
        dB = [x["day"] for x in B]
        perm = np.random.default_rng(5).permutation(len(A))
        res = {"n_fita": len(A), "n_fitb": len(B),
               "base_rate_unwanted_fee_fitb": _wmean((mB < -FEE_GAP).astype(float), wB),
               "base_rate_unwanted_fitb": _wmean((mB < 0).astype(float), wB), "auc": {}, "spearman_markout": {}}
        for tgt, thr in (("unwanted_fee", -FEE_GAP), ("unwanted", 0.0)):
            yA, yB = (mA < thr).astype(int), (mB < thr).astype(int)
            for k, v in _clf_block(XA, yA, wA, XB, yB, wB, dB, groups, perm).items():
                res["auc"][f"{tgt}|{k}"] = v
        # secondary label: the run's own replacement cost
        okA = np.array([x["repl"] is not None for x in A])
        okB = np.array([x["repl"] is not None for x in B])
        if okA.sum() > 50 and okB.sum() > 50:
            yA = np.array([x["repl"] < 0 for x in np.array(A)[okA]]).astype(int)
            yB = np.array([x["repl"] < 0 for x in np.array(B)[okB]]).astype(int)
            blk = _clf_block(XA[okA], yA, wA[okA], XB[okB], yB, wB[okB], list(np.array(dB)[okB]), groups[:1],
                             np.random.default_rng(6).permutation(int(okA.sum())))
            res["auc_repl_below_0"] = blk
            res["base_rate_repl_below_0_fitb"] = _wmean(yB.astype(float), wB[okB])
        for fam in ("ridge", "lgbm"):
            m = _fitw(fam, "reg", XA, mA, wA)
            pB = m.predict(XB)
            res["spearman_markout"][fam] = float(spearmanr(pB, mB)[0])
            if fam == "lgbm":
                q = np.quantile(pB, np.linspace(0, 1, 11))
                dec = np.clip(np.searchsorted(q, pB, side="right") - 1, 0, 9)
                rows_ = []
                for k in range(10):
                    mk_ = dec == k
                    if mk_.sum() < 3:
                        rows_.append({"decile": k + 1, "n": int(mk_.sum())})
                        continue
                    ix_k = np.where(mk_)[0]
                    rows_.append({"decile": k + 1, "n": int(mk_.sum()), "pred_mean": float(pB[mk_].mean()),
                                  "realised_markout": _wmean(mB[mk_], wB[mk_]),
                                  "se": _boot(lambda ix, ix_k=ix_k: _wmean(mB[ix_k][ix], wB[ix_k][ix]),
                                              [dB[i] for i in ix_k], n=500),
                                  "share_unwanted_fee": _wmean((mB[mk_] < -FEE_GAP).astype(float), wB[mk_])})
                res["deciles_lgbm_predicted"] = rows_
                con = np.abs(m.predict(XB, pred_contrib=True)[:, :-1]).mean(0)
                sh = con / con.sum()
                res["top_features_markout"] = [(FEATS_F[i], round(float(sh[i]), 3)) for i in np.argsort(sh)[::-1][:10]]
                # the CONST3 model applied to the R4 / R5 fills (FIT-b), reported separately
                for run in WHOLE:
                    Rb = sel(fills["fitb"], run)
                    if len(Rb) >= 50:
                        Xr = _mat(Rb, lead)
                        mr = np.array([x["m"]["300"] for x in Rb])
                        wr = np.array([x["w"] * x["qty"] for x in Rb])
                        mc = _fitw("lgbm", "clf", XA, (mA < -FEE_GAP).astype(int), wA)
                        res[f"auc_unwanted_fee_on_{run}_fills"] = _wauc((mr < -FEE_GAP).astype(int),
                                                                        mc.predict_proba(Xr)[:, 1], wr)
                        res[f"mean_markout_{run}_fills"] = _wmean(mr, wr)
        # price and quantity within each run (FIT-a + FIT-b)
        res["within_run"] = {}
        for run in RUN_ID:
            rr = sel(fills["fita"] + fills["fitb"], run)
            if len(rr) < 30:
                continue
            X_ = _mat(rr, lead)
            m_ = np.array([x["m"]["300"] for x in rr])
            w_ = np.array([x["w"] * x["qty"] for x in rr])
            off = X_[:, FEATS_F.index("rest_off_bps")]
            own = X_[:, FEATS_F.index("own_rel")]
            e1, e2 = np.quantile(own, [1 / 3, 2 / 3])
            res["within_run"][run] = {
                "by_price": {k: {"n": int(mk_.sum()), "markout": _wmean(m_[mk_], w_[mk_]) if mk_.any() else None}
                             for k, mk_ in (("at_touch", off < 0.5), ("behind_touch", off >= 0.5))},
                "by_own_size_tercile": [{"n": int(mk_.sum()), "markout": _wmean(m_[mk_], w_[mk_]) if mk_.any() else None}
                                        for mk_ in (own <= e1, (own > e1) & (own <= e2), own > e2)]}
        # control: the same task at random no-fill resting snapshots (generic 30 s direction)
        SA, SB = snaps["fita"], snaps["fitb"]
        if lead == "10" and len(SA) >= 50 and len(SB) >= 50:
            XSA, XSB = _mat(SA), _mat(SB)
            yA = np.array([x["move30"] < -FEE_GAP for x in SA]).astype(int)
            yB = np.array([x["move30"] < -FEE_GAP for x in SB]).astype(int)
            res["control_no_fill_snapshots"] = {
                "n_fita": len(SA), "n_fitb": len(SB), "base_rate_fitb": float(yB.mean()),
                "auc": _clf_block(XSA, yA, np.array([x["w"] for x in SA]), XSB, yB, np.array([x["w"] for x in SB]),
                                  [x["day"] for x in SB], groups[:1], np.random.default_rng(7).permutation(len(SA)))}
        out["by_lead"][lead] = res
    r1 = out["by_lead"].get("10", {})
    if r1.get("skipped", True) and "auc" not in r1:
        out["answer"] = {"verdict": "not computable (too few events)"}
        return out
    a_ = r1["auc"].get("unwanted_fee|lgbm|all", float("nan"))
    s_ = r1["auc"].get("unwanted_fee|lgbm|shuffled", float("nan"))
    worst = r1["deciles_lgbm_predicted"][0]
    if not np.isfinite(a_):
        out["answer"] = {"verdict": "not computable (single-class labels)"}
        return out
    auc_ok = bool(a_ >= 0.60 and a_ >= s_ + 0.05)
    dec_ok = bool(worst.get("realised_markout", 0) < -FEE_GAP and worst.get("realised_markout", 0) < -2 * worst.get("se", np.inf))
    out["answer"] = {"auc_unwanted_fee_lgbm": a_, "auc_se": r1["auc"].get("unwanted_fee|lgbm|all|se"),
                     "auc_shuffled": s_, "worst_decile_markout": worst.get("realised_markout"),
                     "worst_decile_se": worst.get("se"),
                     "verdict": "yes, usefully" if (auc_ok and dec_ok) else
                                ("predictable but not worth acting on" if auc_ok else "no")}
    return out


def _figs(rep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGS, exist_ok=True)
    dec = [d for d in rep["F"]["by_lead"].get("10", {}).get("deciles_lgbm_predicted", []) if "realised_markout" in d]
    if dec:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.errorbar([d["decile"] for d in dec], [d["realised_markout"] for d in dec],
                    yerr=[2 * d["se"] if np.isfinite(d["se"]) else 0 for d in dec], fmt="o-", color="#1f77b4",
                    label="realised 30 s markout (FIT-b, CONST3 fills)")
        ax.plot([d["decile"] for d in dec], [d["pred_mean"] for d in dec], "s--", color="#999", label="predicted")
        ax.axhline(0, color="k", lw=0.6)
        ax.axhline(-FEE_GAP, color="#d62728", lw=0.8, ls=":", label="-3.5 bps: crossing later would be cheaper")
        ax.set_xlabel("decile of predicted markout (1 = fills predicted worst)")
        ax.set_ylabel("bps per unit (+ = good fill)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{FIGS}/fill_deciles.png", dpi=110)
        plt.close(fig)
    g = [float(k) for k in rep["D5"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for fam, col in (("lgbm", "#1f77b4"), ("ridge", "#ff7f0e")):
        y = [rep["D5"][k]["selective"][fam]["saving_per_point"] for k in rep["D5"]]
        e = [2 * rep["D5"][k]["selective"][fam]["se"] for k in rep["D5"]]
        ax.errorbar(g, y, yerr=e, fmt="o-", color=col, label=f"selective {fam} (saving per point, 2 SE)")
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(3.5, color="#999", ls=":", lw=0.8)
    ax.set_xlabel("maker-taker fee gap (bps; taker 5.5)")
    ax.set_ylabel("bps per decision point")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fee_sensitivity.png", dpi=110)
    plt.close(fig)
    pol = rep["D4"]["policies"]
    names = list(pol)
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.arange(len(names))
    for j, (k, col) in enumerate((("mean", "#1f77b4"), ("p95", "#ff7f0e"), ("p99", "#d62728"))):
        ax.bar(xs + (j - 1) * 0.27, [pol[n][k] for n in names], 0.27, color=col, label=k)
    ax.set_xticks(xs)
    ax.set_xticklabels([n.split("_")[0] for n in names])
    ax.set_ylabel("IS per order (bps)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/tails.png", dpi=110)
    plt.close(fig)


def analyse():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists: run once")
    eps, rows = _t9_rows()
    C = np.array([r["cost"] for r in rows])
    choice = np.array(json.load(open(CHOICE))["choice"])
    rec = _load_rec()
    tails_eps = sorted((json.loads(line) for line in open(TAILS)), key=lambda e: e["seed"])
    rep = {"D1": d1_oracle(eps, rows, C)}
    rep["D1"]["oof_r2"] = _oof_r2(rows, C)
    print("D1 done", flush=True)
    rep["D2"] = d2_adverse(rec)
    print("D2 done", flush=True)
    rep["D3"] = d3_audit(rows, choice)
    print("D3 done", flush=True)
    rep["D4"] = d4_tails(rows, tails_eps)
    print("D4 done", flush=True)
    rep["D5"] = d5_fees(eps, rows, rec, tails_eps)
    print("D5 done", flush=True)
    rep["F"] = f_fills(rec)
    print("F done", flush=True)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w") as fo:
        json.dump(rep, fo, indent=1, default=float)
    _figs(rep)
    print(json.dumps({"D2_verdict": rep["D2"]["verdict_R4"], "F_answer": rep["F"]["answer"],
                      "D5_economic": {k: v["economic_reading"] for k, v in rep["D5"].items()}}, indent=1, default=float))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selfcheck":
        selfcheck()
    elif mode == "record":
        record(int(sys.argv[2]))
    elif mode == "fitpolicy":
        fitpolicy()
    elif mode == "tails":
        tails(int(sys.argv[2]))
    elif mode == "cases":
        cases()
    elif mode == "analyse":
        analyse()
    else:
        raise SystemExit(mode)
