"""A1 Amendment 2: expected share of inconclusive buckets, and the power of pooled metrics.
CALIBRATION data only (FIT 2025-02..05, T20 per-day pickles, frozen y and causal sigma/V). Reads no validation data.

Responses and predictions are SIGN-ALIGNED (multiplied by sign(N)), as the bias rule requires (prereg §11, Amendment 2).
Per bucket: predicted mean m (E2), economic threshold T = max(0.25, 0.25*m) bps, day-clustered SE of the bucket bias
at N evaluation days, SE_N = sd(day-mean residual)/sqrt(N); MDB = 2.8*SE_N; inconclusive if MDB > T.
Pooled metrics: (a) all-bucket pooled bias; (b) a 1-df size trend in bias (OLS of bucket bias on bucket index, SE by
day bootstrap); (c) random-effects pooling across size buckets (DerSimonian-Laird) - expected SE of the pooled mean.
"""
import glob, json, pickle
import numpy as np

F = json.load(open("results/t20_impact_calib.json"))["frozen_params"]
y = F["y_causal"]; csv = F["causal_sv"]
rows = []
for f in sorted(glob.glob("/tmp/review_checks/t20/day_2025-0[2-5]*.pkl")):
    r = pickle.load(open(f, "rb"))
    if "K" not in r or r["day"] not in csv:
        continue
    s, V, _ = csv[r["day"]]
    for name in ("5m", "1m"):
        K = r["K"][name]
        sg = np.sign(K["N"])
        X = s * np.sqrt(np.abs(K["N"]) / V) * 1e4          # aligned prediction / y (>= 0)
        keep = sg != 0
        rows.append((name, r["day"], (y * X)[keep], (K["dm"] * sg)[keep], (np.abs(K["N"]) / V)[keep], K["vol60"][keep]))
NS = {"V1": 91, "V2": 84}
rng = np.random.default_rng(20261208)


def run(name):
    R = [x for x in rows if x[0] == name]
    D = len(R)
    pred = np.concatenate([x[2] for x in R]); obs = np.concatenate([x[3] for x in R])
    sz = np.concatenate([x[4] for x in R]); vol = np.concatenate([x[5] for x in R])
    di = np.concatenate([[i] * len(x[2]) for i, x in enumerate(R)])
    res = obs - pred
    szb = np.searchsorted(np.quantile(sz, [0.2, 0.4, 0.6, 0.8]), sz)
    vb = np.searchsorted([0.6461, 1.2913], vol)
    fams = {"size": szb, "vol": vb, "size_x_vol": szb * 3 + vb}
    out = {"n_days": D, "families": {}}
    daymean = {}
    for fam, b in fams.items():
        rec = {}
        for k in np.unique(b):
            m, w = [], []
            for d in range(D):
                sel = (di == d) & (b == k)
                if sel.sum() >= 3:
                    m.append(res[sel].mean()); w.append(sel.sum())
            m, w = np.array(m), np.array(w)
            sd = float(np.sqrt(np.average((m - np.average(m, weights=w)) ** 2, weights=w)))
            pm = float(pred[b == k].mean())
            T = max(0.25, 0.25 * pm)
            r = {"pred_mean_bps": round(pm, 3), "threshold_bps": round(T, 3), "sd_day_mean_bps": round(sd, 3),
                 "fit_mean_resid_bps": round(float(np.average(m, weights=w)), 3)}
            for lab, N in NS.items():
                mdb = 2.8 * sd / np.sqrt(N)
                r[f"MDB_{lab}"] = round(mdb, 3); r[f"inconclusive_{lab}"] = bool(mdb > T)
            rec[str(int(k))] = r
        out["families"][fam] = {"buckets": rec, **{f"share_inconclusive_{lab}": round(np.mean([v[f"inconclusive_{lab}"] for v in rec.values()]), 3) for lab in NS}}
    # pooled (a): all units, per-day mean residual
    dm_all = np.array([res[di == d].mean() for d in range(D)])
    pm_all = float(pred.mean())
    out["pooled_all"] = {"pred_mean_bps": round(pm_all, 3), "threshold_bps": round(max(0.25, 0.25 * pm_all), 3),
                         **{f"MDB_{lab}": round(2.8 * dm_all.std(ddof=1) / np.sqrt(N), 3) for lab, N in NS.items()}}
    # pooled (b): size trend (slope of bucket bias on bucket index 0..4), day bootstrap
    B = np.array([[res[(di == d) & (szb == k)].mean() if ((di == d) & (szb == k)).sum() >= 3 else np.nan for k in range(5)] for d in range(D)])
    def trend(rows_):
        mb = np.nanmean(rows_, axis=0); return np.polyfit(np.arange(5), mb, 1)[0]
    bs = [trend(B[rng.choice(D, D)]) for _ in range(1000)]
    se100 = float(np.std(bs))
    out["pooled_size_trend"] = {"note": "bias change per size quintile step; SE scaled from the FIT bootstrap",
                                **{f"MDB_{lab}": round(2.8 * se100 * np.sqrt(D / N), 3) for lab, N in NS.items()}}
    # pooled (c): random-effects mean across size buckets (DL), expected SE at N days
    fb = out["families"]["size"]["buckets"]
    for lab, N in NS.items():
        bi = np.array([fb[str(k)]["fit_mean_resid_bps"] for k in range(5)])
        vi = np.array([(fb[str(k)]["sd_day_mean_bps"] / np.sqrt(N)) ** 2 for k in range(5)])
        wi = 1 / vi; mu = np.sum(wi * bi) / wi.sum()
        Q = np.sum(wi * (bi - mu) ** 2); c = wi.sum() - np.sum(wi ** 2) / wi.sum()
        tau2 = max(0.0, (Q - 4) / c)
        ws = 1 / (vi + tau2)
        out.setdefault("pooled_random_effects_size", {})[f"MDB_{lab}"] = round(2.8 * float(np.sqrt(1 / ws.sum())), 3)
        out["pooled_random_effects_size"][f"tau_bps_{lab}"] = round(float(np.sqrt(tau2)), 3)
    out["pooled_random_effects_size"]["note"] = "ignores the positive correlation of bucket means within a day (same days), so it is optimistic; the A4 analysis uses a day bootstrap of the whole procedure"
    return out


res = {n: run(n) for n in ("1m", "5m")}
json.dump(res, open("results/sim/a1_power_buckets.json", "w"), indent=1)
for n, o in res.items():
    print(n, {f: {k: v for k, v in o["families"][f].items() if k.startswith("share")} for f in o["families"]})
    print("  pooled_all", o["pooled_all"]); print("  trend", o["pooled_size_trend"]); print("  RE", o["pooled_random_effects_size"])
    print("  size buckets", {k: (v["pred_mean_bps"], v["threshold_bps"], v["MDB_V1"]) for k, v in o["families"]["size"]["buckets"].items()})
    print("  vol buckets", {k: (v["pred_mean_bps"], v["threshold_bps"], v["MDB_V1"]) for k, v in o["families"]["vol"]["buckets"].items()})
