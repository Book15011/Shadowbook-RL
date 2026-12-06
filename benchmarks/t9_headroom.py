"""T9: headroom of a reassessing, volume-aware execution agent (docs/REVIEW_PLAN.md, "T9"). Everything below is
fixed BEFORE the dataset is built (committed with this file). FIT days only; test split never read.

BASE: CONST3 (results/t8_grid.json: re-peg at once, wait 60 s at a catch-up, wait 10 s more at the deadline,
once) under configs/system_v3.yaml (cross_fill depth), as a RepegExecutor with the existing hooks.

REASSESSMENT POINTS: every 5 s boundary ((t + 1) % 50 == 0, not the last tick, something left to do), in two
strata: IN PLAY (a wait is running, or the shortfall against the current target is material, >= max(1e-4 q,
0.1 remaining)) and ON SCHEDULE (all other boundaries; tests proactive volume, e.g. resting ahead).
At each point: the 27 causal features (benchmarks/t8_predict.ALL_FEATS) plus wait-running, wait time left,
resting size / order and queue ahead. Feature 'cover' (own resting size / shortfall) is clipped to [0, 10] in
the analysis (the shortfall can be ~0 at on-schedule / waiting points).
TIMING: on a forced tick CONST3's own logic runs first (a catch-up wait starting, a deadline cross, counters),
then the action overrides the order sent on that tick; if CONST3 sends a MARKET on that tick (a deadline cross
or the last tick), it goes through and the action is applied on the next tick.
LIMITATIONS (documented): in this env a MARKET order cancels the resting order (loses queue place); sizes are on
the 20..100%-of-remaining grid; there is no pure cancel (step back re-places 2 bps behind).

ACTIONS at a point (each applied only there; CONST3 resumes after its window):
  0 continue        CONST3 as is (cost 0 by definition)
  1 cross shortfall MARKET for max(target-now, wait-event-target) * q - filled, snapped UP to the 20..100%-of-
                    remaining grid (env ceiling applies); aborts a running wait
  2 cross slice     MARKET for 20% of what is left (env ceiling applies); a running wait continues
  3 rest ahead 10%  for 30 s: the resting order is sized to the schedule shortfall + 10% of the order (snapped up)
                    and the ceiling band is lifted to 0.15; re-placed at the touch at once
  4 rest ahead 20%  as 3 with + 20% and band 0.25
  5 step back 10 s  for 10 s the resting order sits 2 bps behind the touch (offset grid -2 bps) and is not
                    re-pegged; new placements in that window also go 2 bps back; then normal
DATA: FIT-a 2025-02-01 .. 04-30, seeds 9,740,000+, n 2000; FIT-b 05-01 .. 05-31, seeds 9,540,000+, n 1000.
  Per order, up to 4 IN-PLAY and up to 2 ON-SCHEDULE points drawn at random (seed-derived RNG); each row
  carries its stratum weight w = (stratum points) / (sampled in stratum). For each, the order is replayed with
  each action 1..5 at that point only (path asserted identical up to it). Labels: cost = IS(action) -
  IS(CONST3); forced-sweep share per action; adverse mid move > 3.5 bps within 5 / 10 / 30 s.

ANALYSIS (pre-registered):
  1 per-action mean cost (FIT-a, FIT-b); 2 hindsight oracle and symmetry (share better / worse by > 0.5, 1, 2 bps);
  3 SELECTIVE POLICY: per-action cost regressors on the 27 features, families Ridge (alpha 1, standardised) and
    LightGBM (t8 settings); at a point take the action with the lowest predicted cost if its predicted saving
    > tau, else continue; tau in {0, 0.05, 0.1, 0.2, 0.5, 1.0} chosen by an inner day-grouped 4-fold inside each
    outer training fold (mean saving per point); outer day-grouped 5-fold over all FIT points; best family =
    the larger mean (picked on the same cross-fit: slightly optimistic, so a FAIL is conclusive).
    SHUFFLED CONTROL: the feature rows x permuted across points (true costs kept) -- "the features carry no
    information"; same procedure.
  GATE 3 (selective policy), tested PER POINT (no extrapolation in the significance test): passes only if
    (a) the mean realised saving per point > 2 day-clustered SE, (b) (real - shuffled) per point > 2 SE
    (paired), and (c) the optimistic size check: the mean over orders of sum_k w_k x saving_k (each sampled
    point weighted by its stratum's points / sampled) >= 0.03 bps. (Summing per-point gains ignores
    interactions and overlapping windows, so (c) is optimistic and used only as a size threshold.)
  GATE 3b (constant reassessment rules, no model), simulated DIRECTLY as whole policies (mode 'construles'),
    paired with CONST3 on whole orders: R1 cross the shortfall at every in-play point (never wait); R2 cross a
    20% slice at every in-play point; R3 / R4 rest 10% / 20% ahead for the whole order (band 0.15 / 0.25);
    R5 rest 2 bps behind the touch for the whole order and never re-peg. FRESH seeds (CONST3 was selected on
    the T7/T8 grid seeds, so reusing them would bake its selection luck into the baseline): FIT-a 9,760,000+
    (n 300), FIT-b 9,560,000+ (n 500). A rule passes if FIT-a saving >= 0.03 bps and > 2 SE AND FIT-b saving
    > 2 SE. (Amendment before any rule result was read: a first run on the reused grid seeds was stopped
    unfinished after the second review and its output set aside unread.)
  Either gate passing -> plan T10 / a tune test of the rule. Both failing -> stop learning experiments.
  Reported, no gate: feature-group ablation of the selective policy (market / order / all, Ridge); condition
  buckets found on FIT-a and checked on FIT-b (incl. tail states); override accuracy; tails of the per-order
  estimate.

usage: python -I benchmarks/t9_headroom.py identity
       python -I benchmarks/t9_headroom.py construles <workers>
       python -I benchmarks/t9_headroom.py dataset <workers>
       python -I benchmarks/t9_headroom.py analyse
"""
import json
import os
import sys
import time

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t7_learn as L  # noqa: E402
import t8_predict as P  # noqa: E402
from src.agents.exec_features import features  # noqa: E402
from src.agents.scripted_l3 import (  # noqa: E402
    MIN_TOPUP_FRAC_OF_ORDER, MIN_TOPUP_FRAC_OF_REMAINING, TOUCH_IDX, RepegExecutor,
)
from src.envs.lob_execution_env import (  # noqa: E402
    ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET, SIZE_FRACTIONS,
)

assert L.CFG == "configs/system_v3.yaml"
CONST3 = {"chase": 0, "catchup": 600, "deadline": 100}
ACTION_NAMES = ("continue", "cross_shortfall", "cross_slice", "rest_ahead_10", "rest_ahead_20", "step_back")
STEP = 50
AHEAD_S, BACK_S = 300, 100
BACK_IDX = 0                                    # offset grid index 0 = -2 bps
SEEDS = {"fita": (9_740_000, 2000), "fitb": (9_540_000, 1000)}
N_POINTS = 4            # in play
N_POINTS_ON = 2         # on schedule
COVER_CLIP = 10.0
DATA = {s: f"/tmp/review_checks/t9_dataset_{s}.jsonl" for s in SEEDS}
OUT = "results/t9_headroom.json"
STATE = ["wait_running", "wait_left_s", "rest_frac", "q_ahead_rest"]
TAUS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
if os.environ.get("T7_SMOKE"):
    SEEDS = {"fita": (9_996_000, 10), "fitb": (9_997_000, 8)}
    DATA = {s: f"/tmp/review_checks/t7smoke/t9_dataset_{s}.jsonl" for s in SEEDS}
    OUT = "/tmp/review_checks/t7smoke/t9_headroom.json"


def _snap_up(frac):
    for f in SIZE_FRACTIONS:
        if f >= frac - 1e-12:
            return SIZE_FRACTIONS.index(f)
    return len(SIZE_FRACTIONS) - 1


class T9Exec(RepegExecutor):
    """CONST3 with optional recording of reassessment points and one forced action (t, action) at a point."""

    def __init__(self, env, window, force=None, record=False, const=None):
        self.force, self.record, self.const = force, record, const
        super().__init__(env, window=window, topup_wait_ticks=CONST3["catchup"])

    def reset(self):
        super().reset()
        self.points, self.ahead, self.back_until, self.band0, self.applied = [], None, None, None, None
        self.pending = None

    # CONST3 hooks
    def _extend_wait(self, t, short, rem):
        return CONST3["deadline"]

    def _projected(self, t, at_tick):
        p = super()._projected(t, at_tick)
        return min(1.0, p + self.ahead[0]) if self.ahead is not None else p

    def _e(self):
        return self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

    def _point(self, e, t):
        """(short, in_play) at a 5 s boundary with something left to do, else None."""
        q, rem = e.qty_total, e.qty_remaining
        if rem <= 1e-9 or (t + 1) >= e.horizon_ticks or (t + 1) % STEP != 0:
            return None
        short = self._target_now(t) * q - (q - rem)
        thr = max(MIN_TOPUP_FRAC_OF_ORDER * q, MIN_TOPUP_FRAC_OF_REMAINING * rem)
        return short, bool(self.deadline is not None or short >= thr)

    def act(self):
        e = self._e()
        t = e._tick_idx - e._episode_start
        if self.ahead is not None and t >= self.ahead[1]:
            e.target_ceiling_band = self.band0
            self.ahead = None
        if self.back_until is not None and t >= self.back_until:
            self.back_until = None
        pt = self._point(e, t)
        if pt is not None and self.record:
            q, rem = e.qty_total, e.qty_remaining
            st = [float(self.deadline is not None),
                  float((self.deadline - t) / 10.0) if self.deadline is not None else 0.0,
                  float(e._resting.own_qty_remaining / q) if e._resting is not None else 0.0,
                  float(e._resting.q_ahead / q) if e._resting is not None else 0.0]
            self.points.append({"t": int(t), "in_play": pt[1], "short": float(pt[0]),
                                "x": features(e, max(pt[0], 1e-12), rem, t) + P.extra_features(e, rem, t) + st})
        out = super().act()                                       # CONST3's own logic and bookkeeping first
        if self.back_until is not None:
            if int(out[0]) == ORDER_TYPE_CANCEL_REPLACE:          # no re-peg while stepped back
                out = np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
            elif int(out[0]) == ORDER_TYPE_LIMIT:                 # new placements also 2 bps back
                out = np.array([ORDER_TYPE_LIMIT, BACK_IDX, int(out[2])])
        a = None
        if self.const is not None:                                # GATE 3b: a constant reassessment rule
            if self.const in (3, 4, 5) and self.ahead is None and self.back_until is None and t == 0:
                a = self.const                                    # whole-order windows, set on the first tick
                self.applied = t
            elif self.const in (1, 2) and pt is not None and pt[1] and int(out[0]) != ORDER_TYPE_MARKET:
                a = self.const
                self.applied = t
            if self.const in (3, 4) and self.ahead is not None:
                self.ahead = (self.ahead[0], 10 ** 9)
            if self.const == 5 and self.back_until is not None:
                self.back_until = 10 ** 9
        elif self.pending is not None:                            # deferred from the previous tick
            a, self.pending = self.pending, None
        elif self.force is not None and pt is not None and t == self.force[0]:
            self.applied = t
            if int(out[0]) == ORDER_TYPE_MARKET:                  # CONST3 crosses now: let it, act next tick
                self.pending = self.force[1]
            else:
                a = self.force[1]
        if a is not None and (t + 1) < e.horizon_ticks and e.qty_remaining > 1e-9:
            return self._apply(e, t, a, out)
        return out

    def _apply(self, e, t, a, out):
        q, rem = e.qty_total, e.qty_remaining
        filled = q - rem
        if a == 0:
            return out
        if a == 1:
            short = self._target_now(t) * q - filled
            if self.deadline is not None:
                short = max(short, self.tgt_ev * q - filled)
            self.deadline, self._extended = None, False
            if short <= 1e-9:
                return out
            self.n_topup += 1
            return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, _snap_up(min(1.0, short / rem))])
        if a == 2:
            self.n_topup += 1
            return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, 0])
        if a in (3, 4):
            x = 0.10 if a == 3 else 0.20
            self.band0 = e.target_ceiling_band
            e.target_ceiling_band = (self.band0 or 0.0) + x
            self.ahead = (x, t + AHEAD_S)
            c = self._c()
            next_cp = (t // c + 1) * c
            short = self._projected(t, next_cp) * q - filled
            if short <= 1e-9:
                return out
            kind = ORDER_TYPE_CANCEL_REPLACE if e._resting is not None else ORDER_TYPE_LIMIT
            return np.array([kind, TOUCH_IDX, _snap_up(min(1.0, short / rem))])
        if a == 5:
            self.back_until = t + BACK_S
            if e._resting is None:
                if int(out[0]) == ORDER_TYPE_LIMIT:
                    return np.array([ORDER_TYPE_LIMIT, BACK_IDX, int(out[2])])
                return out
            frac = min(1.0, float(e._resting.own_qty_remaining) / rem)
            return np.array([ORDER_TYPE_CANCEL_REPLACE, BACK_IDX, _snap_up(frac)])
        raise ValueError(a)


def _run(w, seed, force=None, record=False):
    env = w["fw"].unwrapped
    band = env.target_ceiling_band
    ex = T9Exec(env, w["window"], force=force, record=record)
    try:
        is_bps, day = L._episode(w, ex, seed)
    finally:
        env.target_ceiling_band = band
    return is_bps, day, ex


def _forced_share(env):
    return float(sum(x["qty"] for x in env._episode_fills if x.get("forced")) / env.qty_total)


def dataset_seed(task):
    split, seed = task
    w = P.L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    base, day, ex = _run(w, seed, record=True)
    base_forced = _forced_share(env)
    pts = ex.points
    rng = np.random.default_rng([seed, 9])
    inp = [i for i, p in enumerate(pts) if p["in_play"]]
    onp = [i for i, p in enumerate(pts) if not p["in_play"]]
    pick_in = rng.choice(inp, size=min(N_POINTS, len(inp)), replace=False).tolist() if inp else []
    pick_on = rng.choice(onp, size=min(N_POINTS_ON, len(onp)), replace=False).tolist() if onp else []
    wt = {k: len(inp) / len(pick_in) for k in pick_in}
    wt.update({k: len(onp) / len(pick_on) for k in pick_on})
    T, i0, s = env._ticks, env._episode_start, env.side
    n = len(T) - i0
    rows = []
    for k in sorted(wt):
        p = pts[k]
        cost, sweep = [0.0], [base_forced > 0.05]
        for a in range(1, len(ACTION_NAMES)):
            is_a, _, ex_a = _run(w, seed, force=(p["t"], a), record=True)
            assert ex_a.applied == p["t"], "forced point not reached"
            assert [q["t"] for q in ex_a.points[:k + 1]] == [q["t"] for q in pts[:k + 1]], "path differs before the point"
            cost.append(is_a - base)
            sweep.append(_forced_share(env) > 0.05)
        m0 = T[i0 + p["t"]].mid_price
        adv = {str(h): (bool(s * (T[i0 + p["t"] + h].mid_price - m0) / m0 * 1e4 > P.FEE_GAP) if p["t"] + h < n else None)
               for h in P.ADV_H}
        rows.append({"seed": seed, "day": day, "t": p["t"], "in_play": p["in_play"], "short": p["short"],
                     "w": float(wt[k]), "x": p["x"], "cost": cost, "sweep": sweep, "adv": adv})
    return {"seed": seed, "day": day, "base": base, "n_in": len(inp), "n_on": len(onp), "rows": rows}


def identity():
    """With no forced action, T9Exec == the T8 constant CONST3 policy (EventPolicyExecutor), exactly."""
    from impact_bench import configs
    from src.agents.event_executor import EventPolicyExecutor, LinearEventPolicy, constant_theta
    from src.envs.market_impact import parse_impact
    w = L._setup("fita")
    env = w["fw"].unwrapped
    const = P._const3()
    assert {"chase": 0, "catchup": 4, "deadline": 1} == const, const
    mism = 0
    for seed in range(9_739_990, 9_740_000):
        for imp in (None, configs()["I1"]):
            env.impact_params = parse_impact(imp)
            ref, _ = L._episode(w, EventPolicyExecutor(env, LinearEventPolicy(constant_theta(const, False), False),
                                                       window=w["window"]), seed)
            got, _, ex = _run(w, seed, record=True)
            mism += abs(got - ref) > 0
            if seed == 9_739_990:
                print(f"  seed {seed} impact {imp is not None}: CONST3 {ref:.6f} T9 {got:.6f} 5 s points {len(ex.points)}")
    env.impact_params = None
    print(f"identity: {mism} mismatches (10 seeds x 2 impacts)")
    assert mism == 0
    # action checks on one real episode
    _, _, ex = _run(w, 9_739_991, record=True)
    pts = [p for p in ex.points if p["in_play"]] or ex.points
    assert pts, "no reassessment points"
    print(f"  seed 9739991: {sum(p['in_play'] for p in ex.points)} in-play and "
          f"{sum(not p['in_play'] for p in ex.points)} on-schedule points")
    t0 = pts[len(pts) // 2]["t"]
    for a in range(1, len(ACTION_NAMES)):
        band = env.target_ceiling_band
        trace = []

        class Tr(T9Exec):
            def act(self_i):
                out = super().act()
                e = self_i._e()
                tt = e._tick_idx - e._episode_start
                trace.append((tt, int(out[0]), int(out[1]), e.target_ceiling_band, self_i.deadline))
                return out
        exa = Tr(env, w["window"], force=(t0, a), record=True)
        L._episode(w, exa, 9_739_991)
        at = [r for r in trace if r[0] == t0][0]
        after = [r for r in trace if r[0] > t0]
        if a in (1, 2):
            assert at[1] in (ORDER_TYPE_MARKET, ORDER_TYPE_HOLD), at
        if a == 1:
            assert at[4] is None or at[1] == ORDER_TYPE_HOLD
        if a in (3, 4):
            assert any(r[3] != band for r in trace if t0 <= r[0] < t0 + AHEAD_S) or at[1] == ORDER_TYPE_HOLD
            assert all(r[3] == band for r in after if r[0] >= t0 + AHEAD_S + 1)
        if a == 5:
            assert not any(r[1] == ORDER_TYPE_CANCEL_REPLACE and r[2] == TOUCH_IDX for r in after if r[0] < t0 + BACK_S)
        env.target_ceiling_band = band
        print(f"  action {ACTION_NAMES[a]} at t={t0}: first order {at[1:3]} ok")
    print("identity OK")


RULES = {"R1_cross_shortfall_always": 1, "R2_cross_slice_always": 2, "R3_rest_ahead_10": 3, "R4_rest_ahead_20": 4,
         "R5_rest_2bps_back": 5}
OUT_RULES = "results/t9_construles.json"
if os.environ.get("T7_SMOKE"):
    OUT_RULES = "/tmp/review_checks/t7smoke/t9_construles.json"


def rule_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    base, day, _ = _run(w, seed)
    out = {"seed": seed, "day": day}
    for name, a in RULES.items():
        ex = T9Exec(env, w["window"], const=a)
        band = env.target_ceiling_band
        try:
            is_r, _ = L._episode(w, ex, seed)
        finally:
            env.target_ceiling_band = band
        if a in (3, 4, 5):
            assert ex.applied == 0, f"constant rule {name} did not fire on the first tick"
        out[name] = {"d": is_r - base, "fired": ex.applied is not None, "forced": _forced_share(env),
                     "maker": float(sum(x["qty"] for x in env._episode_fills if x.get("is_maker")) / env.qty_total)}
    return out


def construles(workers):
    if os.path.exists(OUT_RULES):
        raise SystemExit(f"{OUT_RULES} exists")
    n = {"fita": 300, "fitb": 500} if not os.environ.get("T7_SMOKE") else {"fita": 6, "fitb": 6}
    s0 = {"fita": 9_760_000, "fitb": 9_560_000}                  # fresh: not the grid seeds CONST3 was chosen on
    res = {}
    with L._pool(workers) as pool:
        for split in ("fita", "fitb"):
            rows = pool.map(rule_seed, [(split, s0[split] + i) for i in range(n[split])], chunksize=1)
            days = [r["day"] for r in rows]
            res[split] = {}
            for name in RULES:
                v = -np.array([r[name]["d"] for r in rows])
                res[split][name] = {"saving": float(v.mean()), "se": L._cluster_se(v, days),
                                    "worst_vs_const3": float(-v.min()),
                                    "forced": float(np.mean([r[name]["forced"] for r in rows])),
                                    "maker": float(np.mean([r[name]["maker"] for r in rows]))}
    res["pass"] = {name: bool(res["fita"][name]["saving"] >= 0.03 and res["fita"][name]["saving"] > 2 * res["fita"][name]["se"]
                              and res["fitb"][name]["saving"] > 2 * res["fitb"][name]["se"]) for name in RULES}
    with open(OUT_RULES, "w") as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps(res, indent=1))


def dataset(workers):
    for split, (s0, n) in SEEDS.items():
        if os.path.exists(DATA[split]):
            raise SystemExit(f"{DATA[split]} exists")
        os.makedirs(os.path.dirname(DATA[split]), exist_ok=True)
        t0 = time.time()
        with open(DATA[split], "w") as fl, L._pool(workers) as pool:
            for r in pool.imap_unordered(dataset_seed, [(split, s0 + i) for i in range(n)], chunksize=1):
                fl.write(json.dumps(r) + "\n")
                fl.flush()
        print(f"{split}: {n} orders in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
FEATS9 = P.ALL_FEATS + STATE
ORDER_FEATS = ["q_ahead_rel", "own_rel", "since_place_s", "short_rem", "short_q", "time_left", "cover"] + STATE
GROUPS = {"all": FEATS9, "market": [f for f in FEATS9 if f not in ORDER_FEATS], "order": ORDER_FEATS}


def _load(split):
    eps = [json.loads(line) for line in open(DATA[split])]
    eps.sort(key=lambda e: e["seed"])
    return eps


def _X(rows, cols):
    ix = [FEATS9.index(c) for c in cols]
    X = np.array([r["x"] for r in rows], dtype=float)[:, ix]
    if "cover" in cols:                                   # pre-registered: shortfall ~0 makes 'cover' explode
        j = cols.index("cover")
        X[:, j] = np.clip(X[:, j], 0.0, COVER_CLIP)
    return X


def _fit_predict(tr, te, fam, cols):
    """Predicted cost for actions 1..5 (column 0 = continue = 0)."""
    Pm = np.zeros((len(te), len(ACTION_NAMES)))
    if not tr or not te:
        return Pm
    Xtr, Xte = _X(tr, cols), _X(te, cols)
    for a in range(1, len(ACTION_NAMES)):
        m = P._family(fam, "reg").fit(Xtr, np.array([r["cost"][a] for r in tr]))
        Pm[:, a] = m.predict(Xte)
    return Pm


def _choose(Pm, tau):
    best = Pm[:, 1:].argmin(1) + 1
    sav = -Pm[np.arange(len(Pm)), best]
    return np.where(sav > tau, best, 0)


def _folds(rows, k, seed):
    days = sorted({r["day"] for r in rows})
    rng = np.random.default_rng(seed)
    f = {d: i % k for i, d in enumerate(rng.permutation(days))}
    return np.array([f[r["day"]] for r in rows])


def _per_order(eps, rows, choice):
    """Per-order saving estimate: sum over the order's sampled points of w x realised saving."""
    s = {e["seed"]: 0.0 for e in eps}
    for r, c in zip(rows, choice):
        s[r["seed"]] -= r["cost"][c] * r["w"]
    return np.array([s[e["seed"]] for e in eps]), [e["day"] for e in eps]


def selective(eps, rows, fam, cols, shuffle=False):
    rows = [dict(r) for r in rows]
    if shuffle:                                   # null: features carry no information (costs, weights kept)
        perm = np.random.default_rng(2).permutation(len(rows))
        xs = [rows[i]["x"] for i in perm]
        for r, x in zip(rows, xs):
            r["x"] = x
    outer = _folds(rows, 5, 1)
    choice = np.zeros(len(rows), dtype=int)
    taus = []
    for f in range(5):
        tr = [r for r, g in zip(rows, outer) if g != f]
        te_i = np.where(outer == f)[0]
        inner = _folds(tr, 4, 3)
        Pin = np.zeros((len(tr), len(ACTION_NAMES)))
        for g in range(4):
            a_i = np.where(inner != g)[0]
            b_i = np.where(inner == g)[0]
            Pin[b_i] = _fit_predict([tr[i] for i in a_i], [tr[i] for i in b_i], fam, cols)
        realised = {tau: -np.mean([tr[i]["cost"][c] for i, c in enumerate(_choose(Pin, tau))]) for tau in TAUS}
        tau = max(TAUS, key=lambda t: (realised[t], t))
        taus.append(tau)
        Pte = _fit_predict(tr, [rows[i] for i in te_i], fam, cols)
        choice[te_i] = _choose(Pte, tau)
    v = -np.array([r["cost"][c] for r, c in zip(rows, choice)])            # realised saving per point
    return v, [r["day"] for r in rows], choice, taus, rows


def analyse():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists: run once")
    A, B = _load("fita"), _load("fitb")
    eps = A + B
    rows = [r for e in eps for r in e["rows"]]
    ra = [r for e in A for r in e["rows"]]
    rb = [r for e in B for r in e["rows"]]
    rep = {"actions": ACTION_NAMES, "n_orders": len(eps), "n_points": len(rows),
           "in_play_points_per_order": float(np.mean([e["n_in"] for e in eps])),
           "on_schedule_points_per_order": float(np.mean([e["n_on"] for e in eps])),
           "orders_without_in_play_points": int(sum(e["n_in"] == 0 for e in eps))}
    C = lambda rr: np.array([r["cost"] for r in rr])  # noqa: E731
    rep["mean_cost_per_point"] = {
        f"{sp}|{st}": C([r for r in rr if r["in_play"] == (st == "in_play")]).mean(0).round(4).tolist()
        for sp, rr in (("fita", ra), ("fitb", rb)) for st in ("in_play", "on_schedule")
        if any(r["in_play"] == (st == "in_play") for r in rr)}
    c = C(rows)
    rep["symmetry"] = {ACTION_NAMES[a]: {"better_by": {str(x): float((c[:, a] < -x).mean()) for x in (0.5, 1, 2)},
                                         "worse_by": {str(x): float((c[:, a] > x).mean()) for x in (0.5, 1, 2)}}
                       for a in range(1, len(ACTION_NAMES))}
    o = {e["seed"]: 0.0 for e in eps}
    for r in rows:
        o[r["seed"]] -= min(r["cost"]) * r["w"]
    ov = np.array([o[e["seed"]] for e in eps])
    rep["hindsight_oracle_per_order"] = {"mean": float(ov.mean()), "se": L._cluster_se(ov, [e["day"] for e in eps])}
    # GATE 3b: constant rules simulated directly (mode construles)
    if not os.path.exists(OUT_RULES):
        raise SystemExit(f"{OUT_RULES} is missing: run 'construles' first (Gate 3b)")
    cr = json.load(open(OUT_RULES))
    rep["gate3b_constant_rules"] = {k: {"fita": cr["fita"][k], "fitb": cr["fitb"][k], "pass": cr["pass"][k]}
                                    for k in RULES}
    inplay = np.array([r["in_play"] for r in rows])
    sel = {}
    for fam in ("ridge", "lgbm"):
        v, days, choice, taus, _ = selective(eps, rows, fam, FEATS9)
        size = float(_per_order(eps, rows, choice)[0].mean())    # mean over orders of sum_k w_k x saving_k
        sel[fam] = {"saving_per_point": float(v.mean()), "se": L._cluster_se(v, days), "taus": taus,
                    "per_point_in_play": float(v[inplay].mean()),
                    "per_point_on_schedule": float(v[~inplay].mean()) if (~inplay).any() else None,
                    "size_check_per_order_upper": size,
                    "intervene_share": float((choice > 0).mean()),
                    "action_mix": np.bincount(choice, minlength=len(ACTION_NAMES)).tolist(), "_v": v, "_choice": choice}
        print(f"selective {fam}: per point {v.mean():+.5f} (SE {sel[fam]['se']:.5f}) size check {size:+.4f} "
              f"intervene {sel[fam]['intervene_share']:.3f} taus {taus}", flush=True)
    best = max(("ridge", "lgbm"), key=lambda f: (sel[f]["saving_per_point"], f == "ridge"))
    v = sel[best]["_v"]
    vs, days, _, _, _ = selective(eps, rows, best, FEATS9, shuffle=True)
    se_v, se_d = sel[best]["se"], L._cluster_se(v - vs, days)
    size = sel[best]["size_check_per_order_upper"]
    gate = bool(v.mean() > 2 * se_v and (v - vs).mean() > 2 * se_d and size >= 0.03)
    rep["gate3"] = {"best_family": best, "per_point": float(v.mean()), "se": se_v, "shuffled_per_point": float(vs.mean()),
                    "real_minus_shuffled": float((v - vs).mean()), "se_diff": se_d,
                    "size_check_per_order_upper": size, "pass": gate}
    # override accuracy of the best family
    ch = sel[best]["_choice"]
    acc = {}
    for a in range(1, len(ACTION_NAMES)):
        m = ch == a
        if m.any():
            cc = np.array([rows[i]["cost"][a] for i in np.where(m)[0]])
            acc[ACTION_NAMES[a]] = {"n": int(m.sum()), "right_share": float((cc < 0).mean()),
                                    "saving_when_right": float(-cc[cc < 0].mean()) if (cc < 0).any() else None,
                                    "loss_when_wrong": float(cc[cc >= 0].mean()) if (cc >= 0).any() else None}
    rep["override_accuracy"] = acc
    for f in sel:
        sel[f] = {k: v_ for k, v_ in sel[f].items() if not k.startswith("_")}
    rep["selective"] = sel
    # feature-group ablation (ridge)
    rep["ablation_ridge"] = {}
    for g in ("market", "order"):
        vg, dg, chg, _, _ = selective(eps, rows, "ridge", GROUPS[g])
        rep["ablation_ridge"][g] = {"saving_per_point": float(vg.mean()), "se": L._cluster_se(vg, dg),
                                    "intervene_share": float((chg > 0).mean())}
    # condition buckets (FIT-a discovery, FIT-b check)
    buckets = {}
    for feat in ("time_left", "log_opp_depth5", "rv60", "qi1", "ofi_50", "wait_running", "short_rem", "own_rel"):
        ix = FEATS9.index(feat)
        if feat == "wait_running":
            edges = np.array([0.5])
        else:
            edges = np.quantile([r["x"][ix] for r in ra], [1 / 3, 2 / 3])
        res = {}
        for k in range(len(edges) + 1):
            ga = [r for r in ra if int(np.searchsorted(edges, r["x"][ix])) == k]
            gb = [r for r in rb if int(np.searchsorted(edges, r["x"][ix])) == k]
            if len(ga) < 50 or len(gb) < 30:
                continue
            ma, mb = C(ga).mean(0), C(gb).mean(0)
            bst = int(ma[1:].argmin()) + 1
            res[f"b{k}"] = {"n": [len(ga), len(gb)], "fita": ma.round(3).tolist(), "fitb": mb.round(3).tolist(),
                            "best_alt_fita": ACTION_NAMES[bst],
                            "confirmed": bool(ma[bst] < 0 and mb[bst] < 0)}
        buckets[feat] = {"edges": np.round(edges, 4).tolist(), "buckets": res}
    rep["conditions"] = buckets
    passing_rules = [k for k, v_ in (rep["gate3b_constant_rules"] or {}).items() if v_["pass"]]
    rep["decision"] = {"gate3_selective_policy": rep["gate3"]["pass"], "gate3b_constant_rules_passing": passing_rules,
                       "headroom_found": bool(rep["gate3"]["pass"] or passing_rules)}
    print("DECISION:", json.dumps(rep["decision"]), flush=True)
    with open(OUT + ".tmp", "w") as fo:
        json.dump(rep, fo, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(json.dumps({k: rep[k] for k in ("n_orders", "n_points", "in_play_points_per_order",
                                           "on_schedule_points_per_order", "orders_without_in_play_points",
                                           "mean_cost_per_point", "symmetry", "hindsight_oracle_per_order",
                                           "gate3b_constant_rules", "selective", "gate3", "override_accuracy",
                                           "ablation_ridge")}, indent=1))
    conf = {f: {k: v_ for k, v_ in d["buckets"].items() if v_["confirmed"]} for f, d in buckets.items()}
    print("confirmed buckets:", json.dumps({f: v_ for f, v_ in conf.items() if v_}, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "identity":
        identity()
    elif mode == "construles":
        construles(int(sys.argv[2]))
    elif mode == "dataset":
        dataset(int(sys.argv[2]))
    elif mode == "analyse":
        analyse()
