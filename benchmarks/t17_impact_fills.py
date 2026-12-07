"""T17: how the impact model (I1) prices our fills -- why R4 pays less impact (report only, FIT days).

T16 found that impact adds a different amount to each arm's mean IS (S1 - S0: CONST3 3.13, R4 2.88, TWAP 2.92 bps),
although I1's permanent cost was expected to be schedule-independent, and that R4's mean gain vanishes when impact
decays. This diagnostic records, for every fill under impact, the price shift it actually paid and compares it with
the square-root law's continuous cost, to locate the schedule dependence. Nothing in src/ changes: MarketImpact.on_fills
is wrapped to log each step's fills with the impact state BEFORE they update it (exactly what the env uses).

Per fill (weights w = qty / order qty; costs in bps of arrival, + = against us):
  paid      the shift its price embeds: a taker / forced fill walks the book shifted by S(Q before the step);
            a maker fill is at the price set at placement, so it embeds the shift recorded when the order was
            placed (env._impact_place_shift);
  at_fill   the shift at the time of the fill, S(Q before the step);
  cont      the square-root law's continuous cost, S(Q_mid) with Q_mid = Q before + qty / 2 (unrounded). Without
            decay, sum_k w_k S(Q_mid,k) ~ integral S(Q) dQ, the same for every schedule (checked across arms).
Per order:  stale = at_fill - paid (maker fills placed earlier keep the old price);
            chunk = cont - at_fill (a step's fills are all priced at the shift before them);
            discount = cont - paid = stale + chunk.
The rest of the arm's impact cost (IS under impact - IS without, from T16 on the same orders) minus `paid` is the
fill-selection residual: how impact changes which fills happen and at which raw prices.

Settings: IMP (I1, no latency) and S1 (I1, 100 ms) on the T16 orders (IS asserted equal to T16's), plus I5L0
(decaying impact, no latency). Arms: CONST3, R4, TWAP, PACE-0.7, B. Orders: the first 150 of FIT-a and FIT-b.
DISCLOSED: these are T16 orders, reused on purpose (the question is about T16's result); report only, no gate.

Usage: t17_impact_fills.py selfcheck | run <workers> | analyse.  T7_SMOKE=1 -> 2+2 orders, scratch outputs.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import t16_r4_mech as M  # noqa: E402
from src.envs import market_impact as MI  # noqa: E402

T, L = M.T, M.L
M.SETS["I5L0"] = ("I5", 0)
SETTINGS = ("IMP", "S1", "I5L0")
ARMS = ("CONST3", "R4", "TWAP", "PACE-0.7", "B")
SEEDS = {"fita": (9_760_000, 150), "fitb": (9_560_000, 150)}
D = "/tmp/review_checks/t17"
OUT = "results/t17_impact_fills.json"
T16_RUNS = "/tmp/review_checks/t16/runs.jsonl"
if os.environ.get("T7_SMOKE"):
    SEEDS = {"fita": (9_760_000, 2), "fitb": (9_560_000, 2)}
    D = "/tmp/review_checks/t7smoke/t17"
    OUT = f"{D}/t17_impact_fills.json"
RUNS = f"{D}/runs.jsonl"

# --------------------------------------------------------------------------------------------- the fill log
_ENV = {}
_orig_on_fills = MI.MarketImpact.on_fills


def _logged_on_fills(self, fills, ts_ms):
    """Record each fill with the impact state before this step's update, then apply it unchanged."""
    log = getattr(self, "_t17_log", None)
    if log is None:
        log = self._t17_log = []
    if fills:
        q_before = self._q_at(ts_ms)
        s_now = self.shift_ticks(ts_ms)
        place = _ENV.get("pre")          # placement shift of the order resting at the START of this step
        cum = q_before
        for f in fills:
            counted = self.p.count == "all" or not f.get("is_maker")
            q_mid = cum + (f["qty"] / 2 if counted else 0.0)
            log.append({"qty": float(f["qty"]), "maker": bool(f.get("is_maker")), "forced": False,
                        "s_now": int(s_now), "s_place": place if f.get("is_maker") else int(s_now),
                        "s_cont": self.side * self.p.y * self.sigma_d * math.sqrt(max(q_mid, 0.0) / self.v_d)
                        * self.arrival / self.tick})
            if counted:
                cum += f["qty"]
    return _orig_on_fills(self, fills, ts_ms)


MI.MarketImpact.on_fills = _logged_on_fills


def _patch_step(env_cls):
    """Snapshot, before each step, the shift the currently resting order was placed under. Maker fills in a step
    always come from the order resting at its start; a replace in the same step would overwrite the env's record."""
    if getattr(env_cls, "_t17_patched", False):
        return
    orig = env_cls.step

    def step(self, action):
        pre = None
        if self._impact is not None and self._resting is not None                 and self._impact_place_shift[0] == self._resting_placed_tick_idx:
            pre = int(self._impact_place_shift[1])
        _ENV["pre"] = pre
        return orig(self, action)

    env_cls.step = step
    env_cls._t17_patched = True


def _forced(env, imp):
    """The D4 sweep is priced on the terminal view (shift at that tick) and does not pass through on_fills."""
    ts = env._ticks[min(env._tick_idx, len(env._ticks) - 1)].ts
    s = imp.shift_ticks(ts)
    q0 = imp._q_at(ts)
    out, cum = [], q0
    for f in env._episode_fills:
        if not f.get("forced"):
            continue
        q_mid = cum + f["qty"] / 2
        out.append({"qty": float(f["qty"]), "maker": False, "forced": True, "s_now": int(s), "s_place": int(s),
                    "s_cont": imp.side * imp.p.y * imp.sigma_d * math.sqrt(q_mid / imp.v_d) * imp.arrival / imp.tick})
        if imp.p.count == "all":
            cum += f["qty"]
    return out


def _price_terms(env, log):
    """Order-level paid / at_fill / cont in bps (+ = against us); maker fills without a placement shift: counted."""
    q, arr, tick, s = env.qty_total, env.arrival_price, env._impact.tick, env.side
    bps = tick / arr * 1e4
    o = {"paid": 0.0, "at_fill": 0.0, "cont": 0.0, "paid_m": 0.0, "at_fill_m": 0.0, "paid_t": 0.0, "at_fill_t": 0.0,
         "q_logged": 0.0, "n_no_place": 0}
    for f in log:
        w = f["qty"] / q
        sp = f["s_place"]
        if sp is None:
            o["n_no_place"] += 1
            sp = f["s_now"]
        o["paid"] += w * s * sp * bps
        o["at_fill"] += w * s * f["s_now"] * bps
        o["cont"] += w * s * f["s_cont"] * bps
        k = "m" if f["maker"] else "t"
        o[f"paid_{k}"] += w * s * sp * bps
        o[f"at_fill_{k}"] += w * s * f["s_now"] * bps
        o["q_logged"] += w
    o["stale"] = o["at_fill"] - o["paid"]
    o["chunk"] = o["cont"] - o["at_fill"]
    o["discount"] = o["cont"] - o["paid"]
    return o


def _one(w, seed, setting, arm):
    env = w["fw"].unwrapped
    _patch_step(type(env))
    day, o = M._arm(w, seed, setting, arm)
    imp = env._impact
    log = list(getattr(imp, "_t17_log", [])) + _forced(env, imp)
    r = _price_terms(env, log)
    r.update(is_=o["is"], q_m=o["q_m"], q_tf=o["q_tf"], xbar=o["xbar"], day=day,
             n_fills=len(log), mean_fill=float(np.mean([f["qty"] / env.qty_total for f in log])) if log else 0.0,
             max_shift=int(imp.max_shift_ticks))
    return r


def order_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    out = {"seed": seed, "split": split}
    try:
        for st in SETTINGS:
            out[st] = {a: _one(w, seed, st, a) for a in ARMS}
    finally:
        M._set(env, "S0")
        _ENV.clear()
    return out


def _tasks():
    return [(sp, s0 + i) for sp, (s0, n) in SEEDS.items() for i in range(n)]


def run(workers):
    os.makedirs(D, exist_ok=True)
    T._drive(RUNS, _tasks(), order_seed, workers)


def _t16_rows():
    rows = {}
    for line in open(T16_RUNS):
        r = json.loads(line)
        rows[r["seed"]] = r
    return rows


# --------------------------------------------------------------------------------------------- selfcheck
def selfcheck():
    t0 = time.time()
    t16 = _t16_rows()
    for split, (s0, _) in (("fita", SEEDS["fita"]), ("fitb", SEEDS["fitb"])):
        r = order_seed((split, s0))
        ref = t16[s0]
        for st in ("IMP", "S1"):
            for a in ARMS:
                assert r[st][a]["is_"] == ref[st][a]["is"], (s0, st, a, r[st][a]["is_"], ref[st][a]["is"])
                assert abs(r[st][a]["q_logged"] - 1.0) < 1e-6, (s0, st, a, r[st][a]["q_logged"])
                assert r[st][a]["max_shift"] > 0, "impact is on"
        # without decay the continuous cost is (nearly) the same for every schedule: integral S(Q) dQ
        cs = [r["IMP"][a]["cont"] for a in ARMS]
        assert max(cs) - min(cs) < 0.02 * max(abs(c) for c in cs) + 1e-3, cs
        for st in SETTINGS:
            print(f"  {s0} {st}: " + "  ".join(
                f"{a} paid {r[st][a]['paid']:.3f} at_fill {r[st][a]['at_fill']:.3f} cont {r[st][a]['cont']:.3f}"
                f" (no_place {r[st][a]['n_no_place']})" for a in ARMS), flush=True)
    print(f"selfcheck OK in {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------- analysis
def _mean_se(x, days):
    x = np.asarray(x, float)
    return float(np.mean(x)), float(T._bse(lambda ix: np.mean(x[ix]), days, 1000))


def analyse():
    rows = [json.loads(line) for line in open(RUNS)]
    t16 = _t16_rows()
    days = np.array([r["IMP"]["CONST3"]["day"] for r in rows])
    rep = {"n_orders": len(rows), "n_days": int(len(set(days.tolist())))}
    keys = ("paid", "at_fill", "cont", "stale", "chunk", "discount", "paid_m", "paid_t", "mean_fill", "n_fills")
    for st in SETTINGS:
        lv, dv = {}, {}
        for a in ARMS:
            lv[a] = {k: float(np.mean([r[st][a][k] for r in rows])) for k in keys}
            lv[a]["n_no_place"] = int(sum(r[st][a]["n_no_place"] for r in rows))
            if st in ("IMP", "S1"):
                base = "S0" if st == "IMP" else "LAT"   # same latency, impact off (T16, same orders)
                imp_cost = [t16[r["seed"]][st][a]["is"] - t16[r["seed"]][base][a]["is"] for r in rows]
                lv[a]["impact_cost"] = float(np.mean(imp_cost))
                lv[a]["residual"] = lv[a]["impact_cost"] - lv[a]["paid"]
        for a in ARMS:
            if a == "CONST3":
                continue
            d = {}
            for k in ("paid", "at_fill", "cont", "stale", "chunk", "discount"):
                x = [r[st][a][k] - r[st]["CONST3"][k] for r in rows]
                m, se = _mean_se(x, days)
                d[k] = {"mean": m, "se": se}
            if st in ("IMP", "S1"):
                base = "S0" if st == "IMP" else "LAT"
                x = [(t16[r["seed"]][st][a]["is"] - t16[r["seed"]][base][a]["is"])
                     - (t16[r["seed"]][st]["CONST3"]["is"] - t16[r["seed"]][base]["CONST3"]["is"]) for r in rows]
                m, se = _mean_se(x, days)
                d["impact_cost"] = {"mean": m, "se": se}
                x = [((t16[r["seed"]][st][a]["is"] - t16[r["seed"]][base][a]["is"]) - r[st][a]["paid"])
                     - ((t16[r["seed"]][st]["CONST3"]["is"] - t16[r["seed"]][base]["CONST3"]["is"])
                        - r[st]["CONST3"]["paid"]) for r in rows]
                m, se = _mean_se(x, days)
                d["residual"] = {"mean": m, "se": se}
            if st == "I5L0":
                x = [r[st][a]["is_"] - r[st]["CONST3"]["is_"] for r in rows]
                m, se = _mean_se(x, days)
                d["is"] = {"mean": m, "se": se}
            dv[a] = d
        rep[st] = {"levels": lv, "vs_const3": dv}
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1)
    s = rep["IMP"]["vs_const3"]["R4"]
    print(json.dumps({"IMP_R4_minus_CONST3": {k: round(v["mean"], 3) for k, v in s.items()}}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selfcheck":
        selfcheck()
    elif cmd == "run":
        run(int(sys.argv[2]))
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(__doc__)
