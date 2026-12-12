"""Tests of p4_compare.py on synthetic units with known laws and on synthetic TWAP rows. No market data is read."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import p4_compare as P

f1, f2 = json.load(open(P.F1)), json.load(open(P.S.F2))
ND, SC, VC = 30, 0.02, 60000.0


def recs_for(law, burst=(1.0, 0.95, 0.9, 0.75, 0.6), noise=1.0, seed=1):
    out = []
    for d in range(ND):
        g = np.random.default_rng([seed, d])
        r = {"day": str(d)}
        for key, n, vol in (("A_1m", 1440, 40.0), ("A_5m", 288, 200.0)):
            G = vol * np.exp(g.normal(0, 0.9, n))
            eta = np.clip(np.exp(g.normal(-1.6, 0.8, n)), 1e-4, 1.0)
            M = {"Q": eta * G, "part": eta, "w": np.ones(n)}
            y = SC * 1e4 * law(eta, G / VC) + noise * g.normal(0, 1, n)
            for tg in P.S.TGS:
                r[(key, tg)] = P.day_fits("A", M, y, SC, VC, f2)
        Q = np.exp(g.normal(1, 1, 2000))
        x = 1.396 * SC * 1e4 * np.sqrt(Q / VC)
        for h, b in zip(P.S.X.EHN, burst):
            for tg in P.S.TGS:
                r[(f"B_{h}", tg)] = P.day_fits("B", {"Q": Q, "w": np.ones(2000)}, b * x + noise * g.normal(0, 1, 2000),
                                               SC, VC, f2)
        out.append(r)
    return out


C = P.boot(ND)
# 1. the square-root law: exponent 0.5 for size, 0.5 / 0.5 on the surface, power beats log
a = P.analyse_units(recs_for(lambda e, F: 0.9 * np.sqrt(e * F)), C, f1)
for k in ("A_1m|raw|exponent", "A_5m|ctl|exponent"):
    assert a[k]["d_ci"][0] <= 0.5 <= a[k]["d_ci"][1] and abs(a[k]["d"] - 0.5) < 0.05 and a[k]["shape"] == "consistent", a[k]
assert a["A_1m|raw|size_shape"]["log_fits_better"] != "consistent", a["A_1m|raw|size_shape"]
s = a["A_pooled|raw|surf"]
assert abs(s["delta"] - 0.5) <= 0.021 and abs(s["gamma"] - 0.5) <= 0.021 and s["rising_and_concave"] == "yes", s
# 1b. the interval rule (0.52 and 0.54, SE 0.01) can pass, fail, and stay open
s = P.analyse_units(recs_for(lambda e, F: 0.9 * e ** 0.52 * F ** 0.54, noise=0.02), C, f1)["A_pooled|raw|surf"]
assert s["published_interval_verdict"] == {"delta": "consistent", "gamma": "consistent"}, s
s = P.analyse_units(recs_for(lambda e, F: 0.9 * e ** 0.70 * F ** 0.80, noise=0.02), C, f1)["A_pooled|raw|surf"]
assert s["published_interval_verdict"] == {"delta": "inconsistent", "gamma": "inconsistent"}, s
assert P.interval(0.60, [0.45, 0.75], 0.52, 0.01) == "not demonstrated"
# 1c. exponents between grid points, noise-free: the quadratic step finds them
R_ = recs_for(lambda e, F: 0.9 * e ** 0.5244 * F ** 0.5363, noise=0.0)
s = P.analyse_units(R_, C, f1)["A_pooled|raw|surf"]
assert abs(s["delta"] - 0.5244) < 2e-4 and abs(s["gamma"] - 0.5363) < 2e-4 and s["role"] == "primary", s
assert s["delta_ci"][1] - s["delta_ci"][0] < 4e-4, s
assert abs(a["B_300s|raw|decay_over_next_snapshot"]["ratio"] - 0.6) < 0.02
assert a["B_300s|raw|decay_over_next_snapshot"]["shape"] == "consistent"
# 2. unequal surface exponents are told apart (0.3 on participation, 0.8 on duration)
s = P.analyse_units(recs_for(lambda e, F: 0.9 * e ** 0.3 * F ** 0.8, noise=0.3), C, f1)["A_pooled|raw|surf"]
assert abs(s["delta"] - 0.3) <= 0.051 and abs(s["gamma"] - 0.8) <= 0.051, s
# 3. a logarithmic law: log fits better; 4. a linear law is not called concave
b = P.analyse_units(recs_for(lambda e, F: 0.02 * np.log10(1 + 5e3 * e * F), noise=0.3), C, f1)["A_1m|raw|size_shape"]
assert b["log_fits_better"] == "consistent" and 2e3 < b["log_b"] < 1.2e4, b
c = P.analyse_units(recs_for(lambda e, F: 30 * e * F, noise=0.3), C, f1)["A_1m|raw|exponent"]
assert c["shape"] != "consistent" and abs(c["d"] - 1) < 0.05, c
# 4b. a response that keeps growing after the burst, and a convex size law, are called inconsistent, not undecided
u = P.analyse_units(recs_for(lambda e, F: 900 * (e * F) ** 1.3, burst=(1.0, 1.2, 1.4, 1.8, 1.7), noise=0.3), C, f1)
assert u["B_300s|raw|decay_over_next_snapshot"]["shape"] == "inconsistent", u["B_300s|raw|decay_over_next_snapshot"]
assert u["A_1m|raw|exponent"]["shape"] == "inconsistent" and abs(u["A_1m|raw|exponent"]["d"] - 1.3) < 0.05
assert P.shape([0.9, 1.1]) == "not demonstrated" and P.shape([None, None]) == "not demonstrated"
# 5. pure noise gives no demonstrated shape (the grid edge or a wide interval)
n = P.analyse_units(recs_for(lambda e, F: 0 * e, burst=(0, 0, 0, 0, 0), noise=3.0), C, f1)
print("noise only:", n["A_5m|raw|exponent"], n["B_300s|raw|decay_over_next_snapshot"])
# 6. TWAP buckets: the weighted-median bootstrap equals a literal resampling; edges half-open; verdicts
g = np.random.default_rng(3)
days = [f"d{i:02d}" for i in range(25)]
rows = []
for d in days:
    for _ in range(12):
        p = g.uniform(0.04, 0.16)
        rows.append({"day": d, "qty": p * 1000, "vol": (1 - p) * 1000, "q_m": float(np.clip(1.1 - 4 * p + g.normal(0, .05), 0, 1))})
CT = P.boot(25)
o = P.twap_cell(rows, days, CT)
assert o["fall"]["verdict"] == "consistent", o
pp, qq = np.array([x["qty"] / 1000 for x in rows]), np.array([x["q_m"] for x in rows])
dd = np.array([days.index(x["day"]) for x in rows])
m = (pp >= .05) & (pp < .10)
lit = []
for c_ in CT:
    x = np.sort(np.repeat(qq[m], c_[dd[m]].astype(int)))
    lit.append(x[int(np.ceil(0.5 * len(x))) - 1])
assert P.ci(lit) == o["0.05-0.1"]["ci"], (P.ci(lit), o["0.05-0.1"])
assert o["0.05-0.1"]["orders"] == m.sum()
e = P.twap_cell([dict(r, q_m=0.5) for r in rows], days, CT)
assert e["fall"]["verdict"] == "not demonstrated"
assert "not estimable" in P.twap_cell([r for r in rows if r["day"] < "d05"], days, CT)["fall"]["verdict"]
ex = P.twap_cell([{"day": d, "qty": 10.0, "vol": 90.0, "q_m": 0.7} for d in days], days, CT)
assert ex["0.05-0.1"]["orders"] == 0 and ex["0.1-0.15"]["orders"] == 25                    # exactly 10% -> second bucket
print("all P4 tests pass")
# 7. p4_latency: the accumulating trigger, failures, slippage and the arrival markout on a hand-made day
import p4_latency as LT  # noqa: E402
assert LT.triggers(np.array([9000., 400., 200., 9000., 400., 101., 30000., 1.])).tolist() == [2, 5, 6], "trigger"
n = 12100
ts = 1000 + 100 * np.arange(n)
ask, bid = np.full(n, 100000.1), np.full(n, 100000.0)
ask[51:], bid[51:] = 100002.1, 100002.0                                                    # +0.2 bp at snapshot 51, for good
ask[58:], bid[58:] = 100004.1, 100004.0                                                    # and again at 58
vol = np.zeros(n)
vol[50] = 1.0                                                                             # one trigger, at snapshot 50
o = LT.day_core(ts, bid, ask, np.ones(n), np.ones(n), vol)
assert o["probe_times"] == 1 and o["dropped_gap"] == 0
assert o[0]["fail_thr"] == 0 and o[1]["fail_thr"] == 1 and o[1]["n"] == 2                 # the buy fails, the sell does not
assert abs(o[1]["slip"] - (-2 / 100000.1 + 2 / 100000.0) * 1e4) < 1e-9 and o[1]["better"] == 1
assert abs(o[1]["post_failed"] - 2 / 100002.1 * 1e4) < 1e-9                                # the second move, after arrival
ts2 = ts.copy()
ts2[60:] += 500
assert LT.day_core(ts2, bid, ask, np.ones(n), np.ones(n), vol)["dropped_gap"] == 1
vol[[200, 201]] = 0.06                                                                    # 6,000 USD in each of two steps
assert LT.day_core(ts, bid, ask, np.ones(n), np.ones(n), vol)["probe_times"] == 1          # per step: neither
assert LT.day_core(ts, bid, ask, np.ones(n), np.ones(n), vol, accumulate=True)["probe_times"] == 2
print("all P4 latency tests pass")
