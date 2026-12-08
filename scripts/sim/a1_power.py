"""A1 power analysis on CALIBRATION data only (FIT, from T20's per-day pickles). How many validation days are needed
to (a) detect a 0.25 bps bucket bias, (b) pin a calibration slope to +-0.1, (c) detect skill differences between
amplitude-misspecified models, with day-clustered uncertainty. Reads no validation data."""
import glob, json, pickle, sys
import numpy as np
F = json.load(open("results/t20_impact_calib.json"))["frozen_params"]
y = F["y_causal"]; csv = F["causal_sv"]
rows = []
for f in sorted(glob.glob("/tmp/review_checks/t20/day_2025-0[2-5]*.pkl")):
    r = pickle.load(open(f, "rb"))
    if "K" not in r or r["day"] not in csv: continue
    s, V, _ = csv[r["day"]]
    for name in ("5m", "1m"):
        K = r["K"][name]
        X = s * np.sqrt(np.abs(K["N"]) / V) * np.sign(K["N"]) * 1e4
        rows.append((name, r["day"], X, K["dm"], np.abs(K["N"]) / V, K["vol60"]))
def run(name):
    R = [x for x in rows if x[0] == name]
    days = [x[1] for x in R]
    X = np.concatenate([x[2] for x in R]); dm = np.concatenate([x[3] for x in R])
    sz = np.concatenate([x[4] for x in R]); vol = np.concatenate([x[5] for x in R])
    di = np.concatenate([[i] * len(x[2]) for i, x in enumerate(R)])
    qs = np.quantile(sz, [0.2, 0.4, 0.6, 0.8]); szb = np.searchsorted(qs, sz)
    vb = np.searchsorted([0.6461, 1.2913], vol)
    pred = y * X; res = dm - pred
    D = len(days); out = {"n_days": D, "n_units": int(len(dm)), "units_per_day": round(len(dm) / D, 1)}
    # (a) bucket bias: SD of per-day bucket mean residual -> days for SE <= 0.25/2.8
    need = {}
    for lab, b in (("size", szb), ("vol", vb)):
        for k in np.unique(b):
            m = []; w = []
            for d in range(D):
                sel = (di == d) & (b == k)
                if sel.sum() >= 3: m.append(res[sel].mean()); w.append(sel.sum())
            m = np.array(m); w = np.array(w)
            sd = np.sqrt(np.average((m - np.average(m, weights=w)) ** 2, weights=w))
            need[f"{lab}{k}"] = {"sd_day_mean_bps": round(float(sd), 2), "days_for_SE_0.089": int(np.ceil((sd / 0.0893) ** 2)),
                                 "units_per_day": round(float(w.mean()), 1), "mean_resid_bps": round(float(np.average(m, weights=w)), 3)}
    out["bias"] = need
    # (b) slope: bootstrap over days, SE vs number of days
    rng = np.random.default_rng(1); pos = [np.where(di == d)[0] for d in range(D)]
    def slope(idx): p = pred[idx]; return np.polyfit(p, dm[idx], 1)[0]
    se = {}
    for nd in (20, 40, 60, 100):
        v = [slope(np.concatenate([pos[j] for j in rng.choice(D, nd)])) for _ in range(400)]
        se[nd] = round(float(np.std(v)), 3)
    out["slope_se_by_days"] = se
    # (c) skill difference E2 vs E2x0.75 (a 25% amplitude error): per-day dMSE
    d1 = np.array([np.mean((dm[p] - pred[p]) ** 2) - np.mean((dm[p] - 0.75 * pred[p]) ** 2) for p in pos])
    d2 = np.array([np.mean((dm[p] - pred[p]) ** 2) - np.mean((dm[p] - 0.5 * pred[p]) ** 2) for p in pos])
    for lab, d in (("vs_x0.75", d1), ("vs_x0.5", d2)):
        out[f"dMSE_{lab}"] = {"mean": round(float(d.mean()), 3), "sd_day": round(float(d.std(ddof=1)), 3),
                              "days_for_2.8SE": int(np.ceil((2.8 * d.std(ddof=1) / max(abs(d.mean()), 1e-9)) ** 2))}
    return out
res = {n: run(n) for n in ("5m", "1m")}
print(json.dumps(res, indent=1))
json.dump(res, open("/tmp/review_checks/a1_power.json", "w"), indent=1)
