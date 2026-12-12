"""Checks of p3_part2.py's inference helpers on synthetic rows and of two identities on April-May rows (calibration).
usage: p3_part2_tests.py <repo_root> <extract_dir>"""
import json
import sys

import numpy as np

root, ext = sys.argv[1:3]
sys.path.insert(0, f"{root}/scripts/sim")
import p3_part2 as P  # noqa: E402

X = P.Ctx()
X.EST = P.load_mod("p3_estimand", f"{root}/scripts/sim/p3_estimand.py")
X.AT = P.load_mod("p3_amp_transfer", f"{root}/scripts/sim/p3_amp_transfer.py")
X.AT.EST = P.INF.EST = X.EST
P.BN = 1999
g = np.random.default_rng(1)
# 1. ratio(): the estimate, the jackknife and the bootstrap bounds equal p3_amp_transfer's on the same amplitude
n = 4000
G, H, M = g.integers(0, 60, n), g.integers(0, 40, n), g.integers(0, 90, n)
x, w = g.gamma(2, 1, n), g.gamma(1, 1, n) + 0.05
y = 0.5 * x + g.normal(0, 3, n) + g.normal(0, 0.4, 60)[G] + g.normal(0, 0.4, 40)[H]
P.INF.rng = np.random.default_rng(7)
a = P.ratio(w * x * y, w * x * x, G, H)
b, _, _ = X.AT.lam_infer(G, H, w, x, y, np.random.default_rng(7), 1999)
assert abs(a["est"] - b["lambda"]) < 1e-12 and np.allclose(a["ci95"], b["ci95_reported"], rtol=1e-9), (a, b["ci95_reported"])
assert a["ci95"][0] <= a["ci95_jackknife"][0] and a["ci95"][1] >= a["ci95_jackknife"][1]
j = P.one(P.jk2(np.c_[w * x * y, w * x * x], lambda t: (t[:, 0] / t[:, 1])[:, None], G, H))
assert np.allclose(a["ci95_jackknife"], j["ci95"], rtol=1e-9)
# 2. special cases: a constant has no width; fewer than four days give no CI
c = P.ratio(w, w, G, H)
assert c["est"] == 1 and np.allclose(c["ci95"], [1, 1])
assert np.isnan(P.ratio(w * y, w, G, H % 3)["ci95"][0])
# 3. per-master mean: theta under balanced weights, the plain per-master mean of the weighted loss otherwise
X.rng = np.random.default_rng(3)
z = 0 * y
bal = X.AT.balanced(M, w)
r = P.loss_cmp(X, y, bal, G, H, M, z, 0.5 * x)
assert r["equal_weight_per_master_mean"] == r["theta"]
d = bal * (y ** 2 - (y - 0.5 * x) ** 2)
per = [np.sum(d[M == k]) / np.sum(bal[M == k]) for k in np.unique(M)]
assert abs(np.mean(per) * bal.mean() - r["theta"]) < 1e-12                                # each master's own weighted mean
q = P.loss_cmp(X, y, w, G, H, M, z, 0.5 * x)
d = w * (y ** 2 - (y - 0.5 * x) ** 2)
assert abs(q["equal_weight_per_master_mean"] - np.mean([d[M == k].mean() for k in np.unique(M)])) < 1e-12
# 4. Huber: equal to the squared loss when c is large; literal value otherwise
for hc in (1e9, 1.3):
    f = lambda p: np.where(np.abs(y - p) * w ** .5 <= hc, w * (y - p) ** 2, 2 * hc * np.abs(y - p) * w ** .5 - hc ** 2)  # noqa: E731,B023
    h_ = P.loss_cmp(X, y, w, G, H, M, z, 0.5 * x, loss=f)
    assert abs(h_["theta"] - np.mean(f(z) - f(0.5 * x))) < 1e-12
    assert (hc < 2) or abs(h_["theta"] - q["theta"]) < 1e-12
# 5. April-May: E3 with the 15-minute depth replaced by the 5-minute depth and its reference is E3 itself
T = P.rows(f"{ext}/cal_full.npz", P.WIN["cal"])
E3 = json.load(open(f"{root}/results/sim/f2_frozen.json"))["params"]["E3"]
FR = json.load(open(f"{root}/results/sim/p3_holdout_frozen_inputs_public.json"))
k = T["keep"]
z3 = T["z_hl"].copy()
z3[:, 0] = np.log(np.maximum(T["depth5m"], 1e-6) / FR["ref_hl"]["depth5m"])
norm = FR["norm_hl"]
m = np.clip(1 + z3 @ np.array(E3["coef"]), E3["lo"], E3["hi"]) / norm
assert np.allclose((T["pred_E3"] / T["m_hl"] * m)[k], T["pred_E3"][k], rtol=1e-9)
# 6. April-May: the isolated subset reproduces p3_power.json (5.18a), counts and retention
PW = json.load(open(f"{root}/results/sim/p3_power.json"))["power_decay"]
for h in (300, 1800, 7200):
    ok = k & np.isfinite(T["r_10"]) & np.isfinite(T[f"r_{h}"])
    Vh = T["s2"] * (T["t1"] + h * 1000 - T["tp0"]) / 1000.0 * 1e8 + P.E_D2
    W = 1.5 * T["pred_E2"] / Vh
    s = ok & (T["dnext"] > h)
    R = np.sum((W * T[f"r_{h}"])[s]) / np.sum((W * T["r_10"])[s])
    ref = PW[str(h)]["weighted"]
    print(h, int(s.sum()), ref["n_isolated"], round(R, 4), round(ref["R_cal_isolated"], 4))
    assert int(s.sum()) == ref["n_isolated"] and abs(R - ref["R_cal_isolated"]) < 1e-9
    assert abs(np.sum(T[f"r_{h}"][ok]) / np.sum(T["r_10"][ok]) - PW[str(h)]["unweighted"]["R_cal"]) < 1e-9
print("all part 2 tests pass")
