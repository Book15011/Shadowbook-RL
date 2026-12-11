"""A-11: is the day-permutation test of coverage heterogeneity reliable under serial dependence? Calibration only.
1. Day-level conformal coverage (the 'all' bucket) on the 100 FIT days (F2's cached extracts, scored by p2_score's
   own day_stats; spread / participation fields are unused by the 'all' bucket and filled with placeholders).
2. Lag-1 autocorrelation of daily coverage over consecutive calendar days, FIT-a (79 days), per study x horizon x
   target, for E2.
3. Null simulation on the actual V1 block calendar (results/sim/a1_blocks.json): a stationary Gaussian AR(1) daily
   coverage series with that rho and FIT-a's SD, day weights resampled from FIT-a; the scorer's statistic and
   permutation p (500 permutations; 300 replications); all 13 blocks and the 12 random blocks.
Decision rule (fixed before running): if the largest null rejection rate at nominal 5% over the 14 study x horizon x
target combinations, at the point estimate of rho, exceeds 0.075, HET_MODE = "descriptive" (p-values reported, no
significance claim); otherwise "test". The rejection at rho's upper 95% bound is reported as a sensitivity.
usage: a4_het_serial_check.py <out.json>"""
import hashlib, json, os, pickle, sys
from datetime import date, timedelta
from concurrent.futures import ProcessPoolExecutor
import numpy as np
out_path = sys.argv[1]
sys.argv = ["x"]
sys.path.insert(0, "/home/ubuntu/test/lob-execution-hma-t7/scripts/sim")
import p2_score as S
os.chdir("/home/ubuntu/test/lob-execution-hma-t7")
f2 = json.load(open(S.F2))
days = list(f2["days"]["fit_a"]) + list(f2["days"]["fit_b"])
assert all(d < "2025-06-01" for d in days)
csv = json.load(open(S.T20))["frozen_params"]["causal_sv"]
now = {"frozen": {p: S.md5(p) for p in S.FROZEN_CODE[:4]}, "driver": S.md5(S.DRIVER)}
tmp = "/tmp/review_checks/a4/het_fit"
os.makedirs(tmp, exist_ok=True)
for d in days:
    r = pickle.load(open(f"/tmp/review_checks/f2/day_{d}.pkl", "rb"))
    for h in ("1m", "5m"):
        U = r["A"][h]
        U["spread1"] = np.ones(len(U["N"]), bool)
        U["part"] = np.abs(U["N"]) / np.maximum(U["G"], 1e-12)
    r["B"]["spread1"] = np.ones(len(r["B"]["q"]), bool)
    r["set"], r["driver_md5"] = "FITB", now["driver"]
    pickle.dump(r, open(f"{tmp}/day_{d}.pkl", "wb"))
with ProcessPoolExecutor(8) as ex:
    recs = list(ex.map(S.day_stats, [(f"{tmp}/day_{d}.pkl", csv[d][0], csv[d][1], "FITB", now) for d in days]))
ie2 = S.MI["E2"]
keys = [f"{s}_{h}" for s, h, _ in S.KEYS]
fa = [i for i, d in enumerate(days) if d <= "2025-04-30"]
dd = [date.fromisoformat(d) for d in days]
pairs = [(i, j) for i in fa for j in fa if (dd[j] - dd[i]).days == 1]
bl = json.load(open("results/sim/a1_blocks.json"))["periods"]["V1"]["blocks"]
cal0 = date(2025, 8, 21)
ncal = (date(2026, 2, 28) - cal0).days + 1
ev = [((date.fromisoformat(x) - cal0).days, bi) for bi, b in enumerate(bl) for x in b["eval"]]
stress = [bi for bi, b in enumerate(bl) if b["history"] == S.STRESS_HISTORY]
rng = np.random.default_rng(20261213)

def null_rate(rho, sd, wpool, keep_blocks, R=300, NPm=500):
    pos = np.array([p for p, b in ev if b in keep_blocks])
    lab0 = np.array([keep_blocks.index(b) for p, b in ev if b in keep_blocks])
    nb = len(keep_blocks)
    oh0 = (lab0[:, None] == np.arange(nb)[None, :]).astype(float)
    rej = 0
    for _ in range(R):
        x = np.empty(ncal)
        x[0] = rng.normal()
        e = rng.normal(size=ncal) * np.sqrt(1 - rho ** 2)
        for t in range(1, ncal):
            x[t] = rho * x[t - 1] + e[t]
        c = np.clip(0.8 + sd * x[pos], 0, 1)
        w = rng.choice(wpool, len(pos))
        perms = np.stack([rng.permutation(lab0) for _ in range(NPm)])
        oh = (perms[:, :, None] == np.arange(nb)[None, None, :]).astype(float)
        T0 = S.het_stat(w @ oh0, (w * c) @ oh0)
        Tp = S.het_stat(np.einsum("d,pdb->pb", w, oh), np.einsum("d,pdb->pb", w * c, oh))
        rej += (1 + np.sum(Tp >= T0)) / (1 + NPm) < 0.05
    return rej / R

res = {"rule": __doc__, "n_fit_a_pairs": len(pairs), "combos": {}}
allb = list(range(len(bl)))
rnd = [b for b in allb if b not in stress]
for key in keys:
    for ti, tg in enumerate(S.TGS):
        w = np.array([r["S"][key][ti, ie2, 0, S.S_["w"]] for r in recs])
        c = np.array([r["S"][key][ti, ie2, 0, S.S_["wcov"]] for r in recs]) / w
        ca = c[fa] - np.average(c[fa], weights=w[fa])
        a = np.array([c[i] - c[fa].mean() for i, _ in pairs]); b_ = np.array([c[j] - c[fa].mean() for _, j in pairs])
        rho = float(np.corrcoef(a, b_)[0, 1])
        rho_hi = min(0.95, rho + 1.96 / np.sqrt(len(pairs)))
        sd = float(np.sqrt(np.average(ca ** 2, weights=w[fa])))
        rec = {"rho_lag1": round(rho, 4), "rho_upper95": round(rho_hi, 4), "sd_daily_cov": round(sd, 5),
               "fitb_mean_cov": round(float(np.average(c[len(fa):], weights=w[len(fa):])), 4)}
        for nm, kb in (("all_blocks", allb), ("without_stress", rnd)):
            rec[f"null_rej_rho0_{nm}"] = null_rate(0.0, sd, w[fa], kb)
            rec[f"null_rej_rho_{nm}"] = null_rate(max(rho, 0.0), sd, w[fa], kb)
            rec[f"null_rej_rho_upper_{nm}"] = null_rate(max(rho_hi, 0.0), sd, w[fa], kb)
        res["combos"][f"{key}_{tg}"] = rec
        print(key, tg, rec, flush=True)
mx = max(max(v["null_rej_rho_all_blocks"], v["null_rej_rho_without_stress"]) for v in res["combos"].values())
res["max_null_rejection_at_rho_hat"] = mx
res["HET_MODE"] = "descriptive" if mx > 0.075 else "test"
print("max", mx, "->", res["HET_MODE"])
json.dump(res, open(out_path, "w"), indent=1)
