"""Pillar 3 part 2 (amendment 5; A4): every frozen Hyperliquid item that part 1 (p3_holdout.py) left open. Readings of
the frozen text are A-16 and A-18 in docs/a4_inventory.md. Inputs: the rows written by p3_part2_extract.py (no
statistic), the calibration inputs (results/sim/p3_calib_inputs.json), the frozen April-May results, and the inference
code of p3_estimand.py and p3_amp_transfer.py, used unchanged.

LABEL for every item that uses p3_calib_inputs.json: "calibration inputs computed after part 1's June-August results
were known".

Estimands (5.33, 5.36): (iii) institutional, account-balanced = PRIMARY; (i) all kept rows, noise weights = secondary;
(ii) all kept rows, account-balanced, and (i)-institutional: reported. No claim moves from (iii) to another estimand.
Inference (5.33 C1, D-15): the reported CI is the outermost bounds of the two-way (account cluster x day) CV3 jackknife and
the two WCR intervals, for every weighted mean, amplitude and loss difference ("ci95_reported", or "ci95" beside
"ci95_jackknife"). Exceptions: D1-HL-T (5.34 asks for the jackknife); C4 and C5 (their own frozen bootstraps); and the
statistics that the WCR code does not cover, which use the jackknife alone and say "inference": "jackknife" (regressions of
5.18c, 5.20 and 5.23, retention ratios, the fitted exponent and its amplitude); 5.15's fits (day-clustered, as in the paper). p_reported = the largest of the jackknife-t and the two WCR
p-values (used for Holm).

Sections
 A  estimands: lambda (E2, E3); E2 and E3 vs E0, P-1 with its margin (frozen April-May refits); P-2 and P-3 with
    Holm over the two, NE by Q/V_D quintile, and by duration x participation beside it (5.9, 5.33, 5.36, A-16)
 B  variants V0-V3 for all models: skill vs E0, MAE, RMSE, bias; E2 vs SQ-cal under V0 (5.8, 5.9, 5.11)
 C  5.24: E3 vs AL-cal, P-weak vs E2, P-strong vs E2, P-weak vs AL-cal, P-strong vs AL-cal; Holm over the five
 D  cost by duration tercile x participation bucket (5.11)
 E  5.19 intervals: coverage (overall and conditional), width, pinball loss, 80% interval score, tail coverage,
    residual autocorrelation
 F  5.20 excess dispersion, spec (i): r^2 - b regressions for E2 (V2), the flexible mean and E0
 G  5.18 raw post-completion curves and retention by group (descriptive)
 H  5.32 C4 decay regression with its frozen June-August rule
 I  5.32 C5 TWAPs with the frozen x 0.33 rule; populations
 J  5.34 D1-HL-T trajectories with the D1 rule
 K  5.23 liquidation events (descriptive)
 L  5.10 grouping grid (12 cells) and 5.3 exclusion sensitivities; each cell is refitted on its own April-May rows
 M  5.11 arrival-price variants
 N  normalised parameters: exponent, amplitude (sec. 6)
 O  5.15 Barone & Lillo-compatible fits (their values stay unread; no comparison is made here)
 P  the frozen sensitivities and reported items of 5.6, 5.8 and 5.9: Huber loss (c frozen), unfloored loss, 15-minute
    depth, tail concentration of E0's loss, fees, and the path 1 / 5 / 30 / 60 min after completion
usage: p3_part2.py <smoke|full> <extract_dir> <repo_root> <out_json> <workers> [section letters]
  smoke: scores April-May rows (cal_*.npz) with the April-May inputs: a code check, not a test.
  full:  scores June-August rows (ja_*.npz); asserts the window and that part 1's results are reproduced.
"""
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from datetime import datetime, timezone

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import stats as sst

SEED = 20261215
E2_Y, E_D2 = 1.396, 0.3148 ** 2
GRID = [(g, c, ch) for g in (15, 30, 60) for c in (5, 10) for ch in ("orders", "fills")]
PRIM = (30, 10, "orders")
MMI = 0.25
POST = (300, 900, 1800)
BN = 9999


def _d(y_, m_, d_):
    return int(datetime(y_, m_, d_, tzinfo=timezone.utc).timestamp()) // 86400


WIN = {"cal": (_d(2026, 4, 2), _d(2026, 6, 1)), "ja": (_d(2026, 6, 1), _d(2026, 9, 1))}


def load_mod(name, path):
    spec_ = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


# ------------------------------------------------------------------------------------------------ inference helpers
def _groups(key):
    u, inv = np.unique(key, return_inverse=True)
    o = np.argsort(inv, kind="stable")
    return len(u), o, np.r_[0, np.nonzero(np.diff(inv[o]))[0] + 1]


def jk2(C, f, g, h):
    """Two-way (g x h) delete-one-cluster jackknife (CV3, centred at the estimate, max rule) of f(column totals).
    C: rows x m contributions; f maps (K, m) totals to (K, p). Returns estimate, SE, 95% CI (t, min(G, H) - 1 df)."""
    C = np.asarray(C, float)
    tot = C.sum(0)[None]
    with np.errstate(all="ignore"):
        th = np.asarray(f(tot))[0]
        hi = np.unique(h, return_inverse=True)[1]
        gi = np.unique(g, return_inverse=True)[1]
        V, K = {}, {}
        for lab, key in (("G", gi), ("H", hi), ("GH", gi.astype(np.int64) * (hi.max() + 1) + hi)):
            k, o, st = _groups(key)
            S = np.add.reduceat(C[o], st, axis=0)
            V[lab], K[lab] = (k - 1) / max(k, 1) * np.sum((np.asarray(f(tot - S)) - th) ** 2, 0), k
    v = np.maximum(np.maximum(V["G"] + V["H"] - V["GH"], V["G"]), V["H"])
    df = min(K["G"], K["H"]) - 1
    se = np.sqrt(v) if df >= 3 else np.full(np.shape(th), np.nan)
    t = sst.t.ppf(0.975, df) if df >= 3 else np.nan
    return {"est": th, "se": se, "lo": th - t * se, "hi": th + t * se, "df": df, "G": K["G"], "H": K["H"]}


def one(r, i=0):
    """One component of a jk2 result as a small dict."""
    return {"est": float(np.ravel(r["est"])[i]), "se": float(np.ravel(r["se"])[i]),
            "ci95": [float(np.ravel(r["lo"])[i]), float(np.ravel(r["hi"])[i])], "inference": "jackknife"}


class Ctx:
    pass


INF = Ctx()                                                # EST (p3_estimand) and rng, set in main and per section


def ratio(num, den, g, h):
    """sum(num) / sum(den), den > 0 (a weighted mean or a through-origin amplitude), with the reported CI (5.33 C1)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(den) == 0:
        return {"est": None, "note": "no rows"}
    c = float(den.mean())
    tw = INF.EST.TwoWay(g, h, den / c)                     # asserts den > 0
    d = num / c
    th, df = tw.theta(d), min(tw.G, tw.H) - 1
    if df < 3:
        return {"est": th, "note": "too few clusters or days for a CI", "ci95": [math.nan, math.nan]}
    se = math.sqrt(tw.cv3(d)["2W"])
    t = INF.EST.tq(df)
    jk = [th - t * se, th + t * se]
    cis, flag = [jk], False
    if tw.cv1(d)["2W"] > 1e-24 * max(1.0, th * th):        # no bootstrap for a constant (e.g. coverage exactly 1)
        for dim in ("H", "G"):
            wb = tw.wcr(d, dim, INF.rng, alpha_list=(0.05,), Bn=BN)
            cis.append(wb["ci_0.95"])
            flag |= bool(wb["ci_0.95_degenerate"] or wb["ci_0.95_unbounded_at_60se"])
    return {"est": th, "se": se, "ci95": [min(q[0] for q in cis), max(q[1] for q in cis)], "ci95_jackknife": jk,
            "wcr_flagged": flag}


def wls_jk(X, y, w, g, h, names):
    """WLS coefficients with two-way delete-one-cluster jackknife SEs."""
    p = X.shape[1]
    sc = np.sqrt(np.mean(X ** 2, 0))
    Xs = X / sc
    W = w / np.mean(w)
    C = np.concatenate([(Xs[:, :, None] * Xs[:, None, :] * W[:, None, None]).reshape(len(y), -1),
                        Xs * (W * y)[:, None]], 1)

    def f(t):
        A, b = t[:, :p * p].reshape(-1, p, p), t[:, p * p:]
        return np.linalg.solve(A, b[:, :, None])[:, :, 0] / sc
    r = jk2(C, f, g, h)
    return {nm: one(r, i) for i, nm in enumerate(names)} | {"_n": int(len(y)), "_df": r["df"], "_clusters": r["G"]}


def holm(ps):
    k = sorted(ps, key=lambda a: ps[a])
    out, run = {}, 0.0
    for r, a in enumerate(k):
        run = max(run, min(1.0, (len(k) - r) * ps[a]))
        out[a] = run
    return out


def loss_cmp(X, y, w, g, h, m, pb, pm, ci90=False, loss=None):
    """Paired primary-loss difference (baseline - model; > 0 favours the model): p3_estimand's units and inference.
    loss: another per-row loss of a prediction, weights included (5.9's Huber sensitivity)."""
    c = float(np.mean(w))
    tw = X.EST.TwoWay(g, h, w / c)
    lb, lm = (w * (y - q) ** 2 if loss is None else loss(q) for q in (pb, pm))
    d = lb - lm
    th, df = tw.theta(d), min(tw.G, tw.H) - 1
    Lb = float(np.sum(lb))
    r = {"theta": th, "skill": float(d.sum() / Lb) if Lb > 0 else None, "n": int(len(y)), "clusters": tw.G, "days": tw.H}
    if df < 3:
        return r | {"inference": "too few clusters or days"}
    se = math.sqrt(tw.cv3(d)["2W"])
    t95, t90 = X.EST.tq(df), X.EST.tq(df, X.EST.Z95)
    r |= {"se_cv3_2w": se, "ci95_jackknife": [th - t95 * se, th + t95 * se]}
    ps = [float(2 * sst.t.sf(abs(th) / se, df)) if se > 0 else 1.0]
    c95, c90 = [r["ci95_jackknife"]], [[th - t90 * se, th + t90 * se]]
    if tw.cv1(d)["2W"] > 0:                                # zero only for identical predictions
        for dim in ("H", "G"):
            wb = tw.wcr(d, dim, X.rng, alpha_list=(0.05, 0.10) if ci90 else (0.05,))
            for lst, nm in ((c95, "ci_0.95"), (c90, "ci_0.90")):
                if wb.get(nm) is not None:
                    lst.append(wb[nm])
            ps.append(wb["p_value_theta0_eq_0"])
            r[f"wcr_{dim}_degenerate"] = bool(wb.get("ci_0.95") is None or wb.get("ci_0.95_degenerate") or
                                              wb.get("ci_0.95_unbounded_at_60se"))
    r["ci95_reported"] = [min(q[0] for q in c95), max(q[1] for q in c95)]
    if ci90:
        r["ci90_reported"] = [min(q[0] for q in c90), max(q[1] for q in c90)]
    r["p_reported"] = max(ps)
    Wg, Sd, om = np.bincount(tw.gi, w), np.bincount(tw.gi, d), np.bincount(tw.gi, tw.om)
    top = np.argsort(-Wg)
    lo95, hi95 = r["ci95_reported"]
    for k in (1, 3):
        r[f"theta_without_{k}_largest_clusters"] = float((d.sum() - Sd[top[:k]].sum()) / (tw.N - om[top[:k]].sum()))
    r["robust_leave_out"] = bool(all(np.sign(r[f"theta_without_{k}_largest_clusters"]) == np.sign(th) and
                                     lo95 <= r[f"theta_without_{k}_largest_clusters"] <= hi95 for k in (1, 3)))
    # 5.9 "Reporting": each master's mean loss difference, averaged with equal weights. Account-balanced weights already
    # give every master the same total, so there theta itself is that mean
    mi = np.unique(m, return_inverse=True)[1]
    Wm = np.bincount(mi, w)
    r["equal_weight_per_master_mean"] = th if np.allclose(Wm, Wm[0], rtol=1e-9) else \
        float(np.mean(np.bincount(mi, d) / np.bincount(mi)))
    return r


def lam_full(X, w, x, y, g, h):
    r, tw, d = X.AT.lam_infer(g, h, w, x, y, X.rng, BN)
    if "ci95_reported" not in r:
        return r
    Wg = np.bincount(tw.gi, w)
    om, S = np.bincount(tw.gi, tw.om), np.bincount(tw.gi, d)
    top = np.argsort(-om)
    out = {k: r[k] for k in ("lambda", "n", "clusters", "days", "df", "ci95_jackknife_2w", "ci95_reported")}
    out["effective_clusters"] = X.EST.kish(Wg)
    for k in (1, 3):
        out[f"lambda_without_{k}_largest_clusters"] = float((d.sum() - S[top[:k]].sum()) /
                                                            (tw.om.sum() - om[top[:k]].sum()))
    jk = r["ci95_jackknife_2w"]
    wc = max((r["wcr_H"]["ci_0.95"], r["wcr_G"]["ci_0.95"]), key=lambda c: c[1] - c[0])
    a, b = jk[1] - jk[0], wc[1] - wc[0]
    hw = (r["ci95_reported"][1] - r["ci95_reported"][0]) / 2
    out["reliable"] = bool(out["effective_clusters"] >= 30 and max(a, b) / min(a, b) <= 1.25 and
                           abs(out["lambda_without_3_largest_clusters"] - out["lambda"]) < hw / 2)     # 5.33 C1
    return out


# ------------------------------------------------------------------------------------------------ rows and predictions
def rows(path, win):
    T = dict(np.load(path, allow_pickle=False))
    T["QV"] = T["Q"] / T["V"]
    T["wU"] = 1.0 / T["b"]                                 # the unfloored weights (5.9, sensitivity)
    k = T["keep"]
    assert np.all((T["day"][k] >= win[0]) & (T["day"][k] < win[1])), path
    return T


def clusters(X, T, sel):
    return X.EST.clusters(np.nonzero(sel)[0], T["master"], T["t0"], T["t1"])


def spec(X, T, keep, gcl, sk, wcol="wN"):
    """sk: i | ii | iii | i_inst -> rows, weights, clusters, days, masters."""
    sel = keep & T["in_bounds"] if sk in ("iii", "i_inst") else keep
    idx = np.nonzero(sel)[0]
    s = Ctx()
    s.idx, s.k = idx, sk
    s.w = X.AT.balanced(T["master"][idx], T[wcol][idx]) if sk in ("ii", "iii") else T[wcol][idx].copy()
    s.g, s.h, s.m, s.y = gcl[idx], T["day"][idx], T["master"][idx], T["y"][idx]
    return s


def bins(x, cuts):
    return np.searchsorted(np.asarray(cuts), x, side="right")


def dims(X, T, sk):
    c = X.J["cuts"]["by_spec"][sk]
    return {"dur": bins(T["Tsec"], c["duration_terciles_s"]), "part": bins(T["eta"], c["participation_edges"]),
            "size": bins(T["QV"], c["Q_over_VD_quintiles"])}


def cellvals(tab, D, dd, col="value"):
    """Per-row value of a stored cell table (list of rows with the integer keys dd)."""
    out = np.full(len(next(iter(D.values()))), np.nan)
    for r in tab:
        m = np.ones(len(out), bool)
        for k in dd:
            m &= D[k] == r[k]
        out[m] = np.nan if r[col] is None else r[col]
    return out


def al(X, T, p, vol=False):
    A = X.AL
    xP = 0.5 * T["sig"] * T["QV"] * (A["Theta_BTC"] / T["V"]) ** 0.25 * 1e4
    rate = T["eta"] if vol else T["Q"] / (T["V"] * np.maximum(T["Tsec"], 10.0) / 86400.0)
    return p["gamma"] * xP + p["eta"] * T["sig"] * rate ** A["beta_fixed"] * 1e4


def predictions(X, T, sk, win="AprMay"):
    """{variant: {model: yhat}} for every row of T. win = AprMay (used out of sample) or Apr (5.19)."""
    J = X.J
    v2 = J["V2_scalars_5_8"]["by_spec"][sk][win]
    ac = J["AL_cal_5_24"]["by_spec"][sk]
    D = dims(X, T, sk)
    P = {"V0": {"E2": T["pred_E2"], "E3": T["pred_E3-bybitref"], "SQ-pub": T["pred_SQ-pub"],
                "AL-pub": T["pred_AL-pub"], "P-weak": T["pred_P-weak"], "P-strong": T["pred_P-strong"]}}
    P["V1"] = P["V0"] | {"E3": T["pred_E3"]}
    P["V2"] = {k: v2[k] * T[f"pred_{k}"] for k in ("E2", "E3", "AL-pub", "P-weak", "P-strong")}
    P["V2"] |= {"AL-cal": al(X, T, ac["clock_time_published_exponents"][win]),
                "AL-cal-volume-time": al(X, T, ac["volume_time_published_exponents_secondary"][win], True),
                "NE_QV": cellvals(J["NE_fits"]["by_spec"][sk]["NE_QV"][win], D, ("size",)),
                "NE_DP": cellvals(J["NE_fits"]["by_spec"][sk]["NE_DP"][win], D, ("dur", "part"))}
    e2, e3 = J["V3_5_8"]["by_spec"][sk]["E2"][win], J["V3_5_8"]["by_spec"][sk]["E3"][win]
    U3 = T["pred_E3"] / (X.E3["y_sim"] * T["m_hl"])
    P["V3"] = {"E2": e2["y"] * T["sig"] * T["QV"] ** e2["delta"] * 1e4 / (1 + e2["delta"]),
               "E3": e3["A_effective_ysim_over_norm"] * U3 * np.clip(1 + T["z_hl"] @ np.array(e3["coef"]),
                                                                      X.E3["lo"], X.E3["hi"])}
    return P


# ------------------------------------------------------------------------------------------------ sections
def part1_numbers(X):
    """Part 1's statistics on these rows, before any section runs; `main` compares five of them with p3_holdout.json."""
    T, o = X.T, {}
    for sk, nm in (("iii", "iii_account_balanced_institutional"), ("i", "i_current")):
        s = spec(X, T, T["keep"], X.gcl, sk)
        lam = X.ES[nm]["lambda_all_Apr_May"]
        x2, x3 = T["pred_E2"][s.idx], T["pred_E3"][s.idx]
        e0, e2, e3 = (float(np.mean(s.w * (s.y - p) ** 2)) for p in (0 * x2, lam["E2"] * x2, lam["E3"] * x3))
        o |= {f"lambda_{sk}": float(np.sum(s.w * x2 * s.y) / np.sum(s.w * x2 ** 2)), f"E2_vs_E0_{sk}": e0 - e2,
              f"P1_{sk}": e2 - e3, f"P1_margin_{sk}": float(0.0625 * np.mean(s.w) * np.sum(s.w * x2 ** 2) / np.sum(s.w))}
    return o


def sec_A(X):
    T, out = X.T, {}
    frozen = {"i": "i_current", "ii": "ii_account_balanced", "iii": "iii_account_balanced_institutional",
              "i_inst": "i_current_institutional"}
    for sk, nm in frozen.items():
        s = spec(X, T, T["keep"], X.gcl, sk)
        lam = X.ES[nm]["lambda_all_Apr_May"]
        x2, x3 = T["pred_E2"][s.idx], T["pred_E3"][s.idx]
        r = {"n": len(s.idx), "masters": int(len(np.unique(s.m))), "kish_n": float(X.EST.kish(s.w)),
             "frozen_amplitudes_Apr_May": lam,
             "lambda_E2": lam_full(X, s.w, x2, s.y, s.g, s.h), "lambda_E3": lam_full(X, s.w, x3, s.y, s.g, s.h)}
        mg = 0.0625 * float(np.mean(s.w) * np.sum(s.w * x2 ** 2) / np.sum(s.w))
        cmp_ = {"E2 vs E0": (0 * x2, lam["E2"] * x2), "E3 vs E0": (0 * x2, lam["E3"] * x3),
                "P-1 E3 vs SQ-cal": (lam["E2"] * x2, lam["E3"] * x3)}
        if sk in ("i", "iii"):
            V2 = {k: v[s.idx] for k, v in predictions(X, T, sk)["V2"].items()}
            assert np.allclose(V2["E2"], lam["E2"] * x2, rtol=1e-10)
            assert np.allclose(V2["E3"], lam["E3"] * x3, rtol=1e-10)
            for ne in ("NE_QV", "NE_DP"):
                assert np.all(np.isfinite(V2[ne]))
                cmp_ |= {f"P-2 E3 vs {ne}": (V2[ne], V2["E3"]), f"P-3 E2 vs {ne}": (V2[ne], V2["E2"])}
        r["comparisons"] = {k: loss_cmp(X, s.y, s.w, s.g, s.h, s.m, a, b, ci90=True) for k, (a, b) in cmp_.items()}
        for ne in ("NE_QV", "NE_DP") if sk in ("i", "iii") else ():
            ks = [k for k in r["comparisons"] if k.endswith(ne)]
            for k, p in holm({k: r["comparisons"][k]["p_reported"] for k in ks}).items():
                r["comparisons"][k]["p_holm_over_P2_P3"] = p
        lo, hi = r["comparisons"]["P-1 E3 vs SQ-cal"]["ci95_reported"]
        r["P1_reading"] = {"margin_0.0625_S2": mg, "non_inferior": bool(lo > -mg), "superior": bool(lo > 0),
                           "equivalent": bool(lo > -mg and hi < mg)}
        out[sk] = r
    n1 = X.part1                                           # the same numbers as the check before the sections
    for a, b in ((out["iii"]["lambda_E2"]["lambda"], n1["lambda_iii"]), (out["i"]["lambda_E2"]["lambda"], n1["lambda_i"]),
                 (out["iii"]["comparisons"]["E2 vs E0"]["theta"], n1["E2_vs_E0_iii"]),
                 (out["iii"]["comparisons"]["P-1 E3 vs SQ-cal"]["theta"], n1["P1_iii"]),
                 (out["iii"]["P1_reading"]["margin_0.0625_S2"], n1["P1_margin_iii"])):
        assert abs(a - b) < 1e-9 * max(1, abs(b)), (a, b)
    return out


def sec_B(X):
    T, out = X.T, {}
    for sk in ("iii", "i"):
        s = spec(X, T, T["keep"], X.gcl, sk)
        P = predictions(X, T, sk)
        y, w = s.y, s.w
        o = {"E0": {"wloss": float(np.mean(w * y * y)), "MAE": float(np.mean(np.abs(y))),
                    "RMSE": float(np.sqrt(np.mean(y * y))), "bias": float(np.mean(y)),
                    "bias_weighted": ratio(w * y, w, s.g, s.h)}}
        for v, mods in P.items():
            for k, ph in mods.items():
                if v == "V1" and k != "E3":
                    continue                               # V1 changes only E3's state reference
                e = y - ph[s.idx]
                o[f"{v}|{k}"] = {"wloss": float(np.mean(w * e * e)), "MAE": float(np.mean(np.abs(e))),
                                 "RMSE": float(np.sqrt(np.mean(e * e))), "bias": float(np.mean(e)),
                                 "bias_weighted": ratio(w * e, w, s.g, s.h),
                                 "vs_E0": loss_cmp(X, y, w, s.g, s.h, s.m, 0 * y, ph[s.idx])}
        o["E2_V0_vs_SQcal (transfer effect; > 0 favours Bybit's y)"] = loss_cmp(
            X, y, w, s.g, s.h, s.m, P["V2"]["E2"][s.idx], P["V0"]["E2"][s.idx])
        out[sk] = o
    out["note"] = ("E2 = SQ-pub up to a scalar, so E2 and SQ-pub coincide under V2 and V3; E2-taker and E2-noext equal "
                   "E2 for hidden metaorders (all-taker fills). Under (iii) the V3 fits are not identified (A-16). "
                   "bias = y - yhat, unweighted; bias_weighted uses the estimand's weights")
    return out


def sec_C(X):
    T, out = X.T, {}
    pairs = {"E3 vs AL-cal": ("AL-cal", "E3"), "P-weak vs E2": ("E2", "P-weak"), "P-strong vs E2": ("E2", "P-strong"),
             "P-weak vs AL-cal": ("AL-cal", "P-weak"), "P-strong vs AL-cal": ("AL-cal", "P-strong")}
    for sk in ("iii", "i"):
        s = spec(X, T, T["keep"], X.gcl, sk)
        V2 = {k: v[s.idx] for k, v in predictions(X, T, sk)["V2"].items()}
        r = {k: loss_cmp(X, s.y, s.w, s.g, s.h, s.m, V2[a], V2[b], ci90=True) for k, (a, b) in pairs.items()}
        for k, p in holm({k: r[k]["p_reported"] for k in r}).items():
            r[k]["p_holm_over_five"] = p
        r["E3 vs AL-cal (volume time, secondary)"] = loss_cmp(X, s.y, s.w, s.g, s.h, s.m, V2["AL-cal-volume-time"],
                                                              V2["E3"])
        out[sk] = r
    out["child_orders_walking_more_than_one_price_level"] = X.ext["child_orders_multi_level"]
    return out


def sec_D(X):
    T, out = X.T, {}
    for sk in ("iii", "i"):
        s = spec(X, T, T["keep"], X.gcl, sk)
        D = {k: v[s.idx] for k, v in dims(X, T, sk).items()}
        P = predictions(X, T, sk)
        o = {}
        for a, b in itertools.product(range(3), range(5)):
            m = (D["dur"] == a) & (D["part"] == b)
            if m.sum() < 20:
                o[f"dur{a}|part{b}"] = {"n": int(m.sum())}
                continue
            q = s.w[m]
            o[f"dur{a}|part{b}"] = {
                "n": int(m.sum()), "masters": int(len(np.unique(s.m[m]))), "kish_n": X.EST.kish(q),
                "mean_cost_bp": ratio(q * s.y[m], q, s.g[m], s.h[m]), "unweighted_mean_bp": float(np.mean(s.y[m])),
                "pred_bp": {f"{v}|{k}": float(np.sum(q * P[v][k][s.idx][m]) / q.sum())
                            for v, k in (("V0", "E2"), ("V1", "E3"), ("V2", "E2"), ("V2", "E3"), ("V2", "AL-cal"),
                                         ("V2", "NE_QV"), ("V2", "NE_DP"))}}
        out[sk] = o
    return out


def _pin(t, y, v):
    return (y - v) * (t - (y < v))


def _lag1(u, o, key):
    """Correlation of u with the previous u of the same key, in the order o."""
    a, k = u[o], key[o]
    same = k[1:] == k[:-1]
    return float(np.corrcoef(a[1:][same], a[:-1][same])[0, 1])


def state_bins(X, T, sk):
    """State terciles at the April-May cuts of p3_calib_inputs.json (z_hl is log(x / the Hyperliquid reference))."""
    c = X.J["cuts"]["by_spec"][sk]
    return {"depth5m": bins(T["depth5m"], c["depth5m_terciles_btc"]),
            "vol60": bins(X.ref["vol60"] * np.exp(T["z_hl"][:, X.iz["vol60"]]), c["vol60_terciles_bp_per_sqrt_s"]),
            "gross5m": bins(X.ref["gross5m"] * np.exp(T["z_hl"][:, X.iz["gross5m"]]), c["gross5m_terciles_btc"])}


def sec_E(X):
    T, out = X.T, {}
    models = ("E0", "E2", "E3", "AL-pub", "P-weak", "P-strong", "AL-cal", "NE_QV", "NE_DP")
    for sk in ("iii", "i"):
        s = spec(X, T, T["keep"], X.gcl, sk)
        D = dims(X, T, sk)
        A = predictions(X, T, sk, "Apr")["V2"] | {"E0": np.zeros(len(T["y"]))}
        sb_ = state_bins(X, T, sk)
        state = {"vol60": sb_["vol60"][s.idx], "depth5m": sb_["depth5m"][s.idx], "duration": D["dur"][s.idx],
                 "participation": bins(T["eta"], X.J["cuts"]["by_spec"][sk]["participation_terciles"])[s.idx]}
        sb, w, y = np.sqrt(T["b"][s.idx]), s.w, s.y
        om_, ot = np.lexsort((T["t0"][s.idx], s.m)), np.lexsort((T["t0"][s.idx], s.h))
        for vn in ("weighted",) if sk == "iii" else ("weighted", "unweighted_sensitivity"):
            tabs = X.J["conformal_5_19"]["by_spec"][sk][vn]
            o, IS = {}, {}
            for k in models:
                q = {t: cellvals(tabs[k]["cells_central"], D, ("dur", "part"), t)[s.idx] for t in ("q10", "q90")}
                q |= {t: cellvals(tabs[k]["cells_tail"], D, ("dur", "part"), t)[s.idx] for t in ("q0.95", "q0.99")}
                yh = A[k][s.idx]
                L = {t: yh + v * sb for t, v in q.items()}
                assert all(np.all(np.isfinite(v)) for v in L.values()), k
                c80 = (y >= L["q10"]) & (y <= L["q90"])
                IS[k] = (L["q90"] - L["q10"]) + 10 * np.maximum(L["q10"] - y, 0) + 10 * np.maximum(y - L["q90"], 0)
                pb = (_pin(0.1, y, L["q10"]) + _pin(0.9, y, L["q90"])) / 2
                pt = (_pin(0.95, y, L["q0.95"]) + _pin(0.99, y, L["q0.99"])) / 2
                u = (y - yh) / sb
                o[k] = {"cov80": ratio(w * c80, w, s.g, s.h), "cov80_unweighted": float(np.mean(c80)),
                        "cov_upper95": ratio(w * (y <= L["q0.95"]), w, s.g, s.h),
                        "cov_upper99": ratio(w * (y <= L["q0.99"]), w, s.g, s.h),
                        "below_q10": float(np.sum(w * (y < L["q10"])) / w.sum()),
                        "above_q90": float(np.sum(w * (y > L["q90"])) / w.sum()),
                        "mean_width80_bp": float(np.sum(w * (L["q90"] - L["q10"])) / w.sum()),
                        "pinball_mean_0.1_0.9": float(np.sum(w * pb) / w.sum()),
                        "pinball_mean_0.95_0.99": float(np.sum(w * pt) / w.sum()),
                        "pinball_mean_all_four": float(np.sum(w * (pb + pt) / 2) / w.sum()),
                        "interval_score80": float(np.sum(w * IS[k]) / w.sum()),
                        "lag1_corr_u_within_master": _lag1(u, om_, s.m), "lag1_corr_u_within_day": _lag1(u, ot, s.h),
                        "cov80_by_tercile": {nm: {str(t): ratio((w * c80)[b == t], w[b == t], s.g[b == t], s.h[b == t])
                                                  for t in range(3) if np.sum(b == t) >= 50}
                                             for nm, b in state.items()}}
            o["interval_score_differences"] = {
                f"{a} - {b}": ratio(w * (IS[a] - IS[b]), w, s.g, s.h)
                for a, b in (("E0", "E2"), ("E2", "E3"), ("AL-cal", "E3"), ("NE_QV", "E3"), ("E2", "P-weak"),
                             ("E2", "P-strong"))}
            out[f"{sk}|{vn}"] = o
    out["note"] = ("positive interval-score difference 'a - b' favours b; quantiles of May, amplitudes of April (5.19). "
                   "Lag-1 correlations of the standardised residual are unweighted")
    return out


def sec_F(X):
    T, s = X.T, spec(X, X.T, X.T["keep"], X.gcl, "i")
    i = s.idx
    V2 = predictions(X, T, "i")["V2"]
    D = dims(X, T, "i")
    flex = cellvals(X.J["flexible_mean_5_20"]["by_spec"]["i"]["cells_fitted_AprMay_for_out_of_sample_use"], D,
                    ("dur", "part", "size"))
    te = state_bins(X, T, "i")
    names = ["const", "pred_impact_E2_V2_bp", "Q_over_VD", "participation", "duration_s", "sigma_D"] + \
        [f"{a}_T{k + 1}" for a in te for k in (1, 2)]
    Xm = np.column_stack([np.ones(len(i)), V2["E2"][i], T["QV"][i], T["eta"][i], T["Tsec"][i], T["sig"][i]] +
                         [(te[a][i] == k).astype(float) for a in te for k in (1, 2)])
    y, b = s.y, T["b"][i]
    assert np.all(np.isfinite(flex[i]))
    out = {}
    for lab, r in (("E2_V2", y - V2["E2"][i]), ("flexible_mean", y - flex[i]), ("E0_background", y)):
        for wl, w in (("1/b^2", 1 / b ** 2), ("1/max(b,b_floor)^2", 1 / np.maximum(b, X.b_floor) ** 2)):
            out[f"{lab}|{wl}"] = wls_jk(Xm, r ** 2 - b, w, s.g, s.h, names)
    q = D["size"][i]
    out["background_by_size_quintile"] = {
        str(k): {"n": int(np.sum(q == k)),
                 "wls_mean_y2_minus_b": ratio(((y ** 2 - b) / b ** 2)[q == k], (1 / b ** 2)[q == k], s.g[q == k],
                                              s.h[q == k]),
                 "median_y2_over_b": float(np.median((y ** 2 / b)[q == k]))} for k in range(5)}

    def pos(lab, nm):
        return out[f"{lab}|1/b^2"][nm]["ci95"][0] > 0
    sl = [n for n in names if n in ("pred_impact_E2_V2_bp", "Q_over_VD") or "_T" in n]
    bg = out["background_by_size_quintile"]["0"]["wls_mean_y2_minus_b"]["ci95"]
    out["reading"] = {"positive_significant_for_E2": [n for n in sl if pos("E2_V2", n)],
                      "survives_the_flexible_mean": [n for n in sl if pos("E2_V2", n) and pos("flexible_mean", n)],
                      "background_calibrated_in_smallest_quintile": bool(bg[0] <= 0 <= bg[1]),
                      "rule": "5.20: a positive, significant size or state slope after both checks is evidence of "
                              "unexplained dispersion (motivates, does not establish, stochastic impact); a flat slope "
                              "does not show absence"}
    return out


def sec_G(X):
    T, s = X.T, spec(X, X.T, X.T["keep"], X.gcl, "i")
    C = X.Tcal
    i, D, st = s.idx, dims(X, T, "i"), state_bins(X, T, "i")
    om_cuts = np.quantile(C["omega"][C["keep"]], [1 / 3, 2 / 3])                                # April-May cuts
    grp = {"all": np.zeros(len(i), int), "dur_x_part": (D["dur"] * 5 + D["part"])[i], "vol60_tercile": st["vol60"][i],
           "depth5m_tercile": st["depth5m"][i], "omega_tercile": bins(T["omega"], om_cuts)[i],
           "pre30_drift_tercile": bins(T["pre_1800"], X.AT.DRIFT_CUTS)[i]}
    peak = 1.5 * T["pred_E2"]
    out = {}
    for h in (300, 1800, 7200):
        r0, rh, e0, eh = (T[k][i] for k in ("r_10", f"r_{h}", "e3lvl_10", f"e3lvl_{h}"))
        Vh = (T["s2"] * (T["t1"] + h * 1000 - T["tp0"]) / 1000.0 * 1e8 + E_D2)[i]
        w = peak[i] / Vh
        ok = np.isfinite(r0) & np.isfinite(rh)
        o = {"dropped_horizon_crosses_window_end": int(np.sum(~ok))}
        iso = T["dnext"][i] > h                             # (a) no taker fill of the same master in (t_end, t_end + h]
        for nm, gr in (grp | {"isolated_same_account": iso}).items():
            for v in np.unique(gr):
                m = ok & (gr == v)
                if m.sum() < 50:
                    continue
                q = w[m]
                r = jk2(np.c_[q * rh[m], q * r0[m], q * eh[m], q * e0[m], rh[m], r0[m]],
                        lambda t: np.c_[t[:, 0] / t[:, 1], t[:, 2] / t[:, 3], t[:, 4] / t[:, 5]], s.g[m], s.h[m])
                u = np.ones(m.sum())
                o[f"{nm}|{int(v)}"] = {"n": int(m.sum()), "retention_R": one(r, 0), "R_E3": float(r["est"][1]),
                                       "unweighted_retention_R": one(r, 2)} | {
                    k: ratio(a_ * b_, a_, s.g[m], s.h[m]) for k, a_, b_ in (
                        ("mean_r_h_bp", q, rh[m]), ("mean_r_10s_bp", q, r0[m]), ("unweighted_mean_r_h_bp", u, rh[m]),
                        ("unweighted_mean_r_10s_bp", u, r0[m]))}
        o["MDE_of_R_frozen_Apr_May (two-sided 5%, 80% power, 3 months)"] = {
            k: X.PW["power_decay"][str(h)][k]["MDE_R_alpha05_80"]["3"] for k in ("weighted", "unweighted")}
        if h in HC:                                        # post-treatment, so shown only (5.18c)
            fl = T[f"c4_X{h}"][:, X.ext["c4_design"].index("ext_flow_sqrt_bps")]
            o["others_flow_after_completion"] = {
                "unit": "bp: sign(f) sigma_D sqrt(|f| / V_D) 1e4, without E2's 1.396; f = aligned net flow of others in (t_end, t_end + h]",
                "n": len(fl), "p10_p50_p90": _pct(fl), "mean": float(np.mean(fl)), "share_same_direction": float(np.mean(fl > 0))}
        om = T["omega"][i][ok]                              # (c) overlapping metaorders
        o["regression_on_r10_and_omega"] = wls_jk(np.c_[np.ones(ok.sum()), r0[ok], r0[ok] * om, om], rh[ok], w[ok], s.g[ok],
                                                  s.h[ok], ["const", "r_10s", "r_10s_x_omega", "omega"])
        out[str(h)] = o
    buy = T["eps"][i] > 0
    di = np.unique(s.h, return_inverse=True)[1]
    sh = np.bincount(di, buy) / np.bincount(di)
    out["share_same_direction_by_day"] = {"mean_of_max_side_share": float(np.mean(np.maximum(sh, 1 - sh)))}
    out["pre_start_drift_bp"] = {}
    for h in (300, 1800, 3600):
        out["pre_start_drift_bp"][str(h)] = {}
        for k in ("iii", "i"):
            q = spec(X, T, T["keep"] & np.isfinite(T[f"pre_{h}"]), X.gcl, k)
            out["pre_start_drift_bp"][str(h)][k] = ratio(q.w * T[f"pre_{h}"][q.idx], q.w, q.g, q.h)
    out["note"] = "descriptive; 2 h is supporting only (5.18). The decay rule is section H"
    return out


HC = (10, 300, 1800)
OWN, EXT = [2, 3], [4]


def c4_parts(T, sub, m_):
    """p3_calib.adj_parts, unchanged in substance: numerator and denominator of every retention ratio."""
    beta, parts = {}, {}
    for h in HC:
        sw = np.sqrt(T[f"c4_wr{h}"][sub] * m_)
        beta[h] = np.linalg.lstsq(T[f"c4_X{h}"][sub] * sw[:, None], T[f"c4_r{h}"][sub] * sw, rcond=None)[0]
    isb = T["c4_iso_db"][sub]
    for h in HC[1:]:
        aw = T[f"c4_wa{h}"][sub] * m_
        sa = max(float(np.sum(aw)), 1e-300)
        for lab, zc in (("own0", OWN), ("own0_ext0", OWN + EXT)):
            Xn, Xd = T[f"c4_X{h}"][sub].copy(), T["c4_X10"][sub].copy()
            Xn[:, zc] = 0.0
            Xd[:, zc] = 0.0
            parts[f"adjR_{lab}_{h}"] = (np.sum(aw * (Xn @ beta[h])) / sa, np.sum(aw * (Xd @ beta[10])) / sa)
        parts[f"R_E3_{h}"] = (np.sum(aw * T[f"c4_e3{h}"][sub]) / sa, np.sum(aw * T["c4_e310"][sub]) / sa)
        parts[f"R_raw_{h}"] = (np.sum(aw * T[f"c4_r{h}"][sub]) / sa, np.sum(aw * T["c4_r10"][sub]) / sa)
        awi = aw * isb
        si = max(float(np.sum(awi)), 1e-300)
        parts[f"R_raw_DBiso_{h}"] = (np.sum(awi * T[f"c4_r{h}"][sub]) / si, np.sum(awi * T["c4_r10"][sub]) / si)
    return parts, beta


def sec_H(X, R=1000):
    T = X.T
    ci = T["c4_row"]
    g, d = np.unique(X.gcl[ci], return_inverse=True)[1], np.unique(T["day"][ci], return_inverse=True)[1]
    al_ = np.arange(len(ci))
    p0, beta = c4_parts(T, al_, np.ones(len(ci)))
    pt = {k: n / q for k, (n, q) in p0.items()}
    DF = [(f"diff_{lab}_{h}", f"adjR_{lab}_{h}", f"R_E3_{h}") for lab in ("own0", "own0_ext0") for h in HC[1:]]
    L = {k: np.empty(R) for k in p0}
    rg = np.random.default_rng(SEED + 1)
    G, H = g.max() + 1, d.max() + 1
    for r in range(R):
        m = (np.bincount(rg.integers(0, G, G), minlength=G)[g] *
             np.bincount(rg.integers(0, H, H), minlength=H)[d]).astype(float)
        for k, (n, q) in c4_parts(T, al_, m)[0].items():
            L[k][r] = (n - pt[k] * q) / p0[k][1]
    st = {k: {"est": float(pt[k]), "se": float(L[k].std(ddof=1))} for k in pt}
    for dk, a, b in DF:
        st[dk] = {"est": float(pt[a] - pt[b]), "se": float((L[a] - L[b]).std(ddof=1))}
    for v in st.values():
        v["ci95"] = [v["est"] - 1.959964 * v["se"], v["est"] + 1.959964 * v["se"]]
    cal = X.PW["prefreeze_checks"]["C4_decay_regression"]["stats"]
    rule = {}
    for h in HC[1:]:
        a, b = st[f"diff_own0_{h}"], st[f"diff_own0_ext0_{h}"]
        mde = cal[f"diff_own0_{h}"]["MDE_alpha05_80"]["3"]
        c = {"exceeds_MDE_and_0.15": bool(abs(a["est"]) > max(mde, 0.15)),
             "ci95_excludes_0": bool(a["ci95"][0] > 0 or a["ci95"][1] < 0),
             "same_direction_ge_0.15_with_external_flow_0": bool(a["est"] * b["est"] > 0 and abs(b["est"]) >= 0.15)}
        rule[str(h)] = {"difference": a["est"], "frozen_MDE": mde} | c | {"fires": bool(all(c.values()))}
    out = {"n": int(len(ci)), "masters": int(len(np.unique(T["master"][ci]))), "bootstrap": R, "stats": st, "rule": rule,
           "coefficients": {str(h): dict(zip(X.ext["c4_design"], map(float, beta[h]))) for h in HC},
           "retrading_direction": X.ext["c4_retrading_direction"], "isolated_DB_n": int(T["c4_iso_db"].sum()),
           "reading": "slow decay stays an A5 candidate" if any(v["fires"] for v in rule.values())
           else "E3 kept: not falsified at detectable effect sizes"}
    if X.mode == "smoke":
        dm = {k: st[k]["est"] - cal[k]["cal"] for k in st if k in cal}
        sr = [st[k]["se"] / cal[k]["se_2months"] for k in st if k in cal and "DBiso" not in k]
        out["smoke_check_vs_p3_power"] = {"max_abs_diff_of_estimates": float(max(map(abs, dm.values()))),
                                          "compared": len(dm), "se_ratio_min_max": [min(sr), max(sr)]}
        assert dm and max(map(abs, dm.values())) < 1e-8, dm
    return out


def amp_boot(x, y, w, g, d, R, rg):
    if len(x) < 50:
        return {"n": int(len(x))}
    gg, dd = np.unique(g, return_inverse=True)[1], np.unique(d, return_inverse=True)[1]
    G, H = gg.max() + 1, dd.max() + 1
    a, b = w * x * y, w * x * x
    reps = np.empty(R)
    for r in range(R):
        m = np.bincount(rg.integers(0, G, G), minlength=G)[gg] * np.bincount(rg.integers(0, H, H), minlength=H)[dd]
        reps[r] = np.sum(m * a) / np.sum(m * b)
    e, se = float(a.sum() / b.sum()), float(reps.std(ddof=1))
    return {"n": int(len(x)), "masters": int(G), "amplitude": e, "se_two_way": se,
            "ci95": [e - 1.959964 * se, e + 1.959964 * se]}


def _pct(v):
    return [float(x) for x in np.percentile(v, [10, 50, 90])] if len(v) else None


def sec_I(X):
    T = X.T
    tw = {k[3:]: v for k, v in T.items() if k.startswith("tw_")}
    rg = np.random.default_rng(SEED + 2)
    w = 1.0 / np.maximum(tw["b"], X.b_floor)
    BM = np.load(f"{X.root}/results/sim/p3_bybit_benchmark.npz")
    q0, q1 = np.percentile(BM["qv"], [5, 95])
    e0, e1 = np.percentile(BM["eta"], [5, 95])
    inb = ((tw["qv"] >= q0) & (tw["qv"] <= q1) & (tw["part"] >= e0) & (tw["part"] <= e1) & (tw["plan_s"] >= 60) &
           (tw["plan_s"] <= 1800))
    pops = {k: tw["pop"] == k for k in ("completed", "incomplete_failed", "missing_intent", "status_other")}
    both = pops["completed"] | pops["incomplete_failed"]
    pops["completed_plus_incomplete"] = both

    def A(m, R=1000):
        return amp_boot(tw["pred"][m], tw["y"][m], w[m], tw["master"][m], tw["day"][m], R, rg)
    out = {"counts": X.ext["twap"], "rule_population": A(both & inb, 2000), "populations": {}}
    for nm, m in pops.items():
        if not m.sum():
            continue
        out["populations"][nm] = {
            "n": int(m.sum()), "amplitude_intended_size": A(m), "share_in_institutional_bounds": float(np.mean(inb[m])),
            "IS_bp": {k: ratio(w[m] * tw[c][m], w[m], tw["master"][m], tw["day"][m])
                      for k, c in (("total", "y"), ("execution", "exec_bps"), ("opportunity", "opp_bps"))},
            "fee_bp_median": float(np.median(tw["fee_bps"][m])), "fill_ratio_p10_50_90": _pct(tw["fill_ratio"][m]),
            "executed_over_planned_s_p10_50_90": _pct(tw["exec_s"][m] / np.maximum(tw["plan_s"][m], 1.0)),
            "participation_p10_50_90": _pct(tw["part"][m]), "pre30_drift_bp_p10_50_90": _pct(tw["pre30"][m])}
    dt = bins(tw["pre30"], X.AT.DRIFT_CUTS)
    out["amplitude_by_pre30_tercile_pooled"] = {str(k): A(both & (dt == k)) for k in range(3)}
    c = out["rule_population"].get("ci95")
    out["rule"] = {"statement": "5.32 C5: if the CI lies entirely below 0.5 with comparable targets, add E2 x 0.33 to "
                                "Part B's ensemble (the member was already adopted by 5.33 C4)",
                   "fires": None if c is None else bool(c[1] < 0.5), "ci95": c}
    if X.mode == "smoke":
        C5 = X.PW["prefreeze_checks"]["C5_twap"]
        ref = C5["amplitude_institutional_bounds_pooled"]
        # p3_power.json was computed with the benchmark used before the freeze (v1); the rule above uses the frozen v2
        # bounds (5.36). With the v1 bounds the same rows must give the same number.
        o_ = X.PW["representativeness"]["stratum_bounds"]
        old = ((tw["qv"] >= o_["Q_over_VD"][0]) & (tw["qv"] <= o_["Q_over_VD"][1]) & (tw["plan_s"] >= 60) &
               (tw["part"] >= o_["participation"][0]) & (tw["part"] <= o_["participation"][1]) & (tw["plan_s"] <= 1800))
        r_ = A(both & old, 2000)
        assert r_["n"] == ref["n"] and abs(r_["amplitude"] - ref["amplitude"]) < 1e-10, (r_, ref)
        out["smoke_check_vs_p3_power"] = {
            "n": [r_["n"], ref["n"]], "amplitude": [r_["amplitude"], ref["amplitude"]],
            "se": [r_["se_two_way"], ref["se_two_way"]], "n_completed": [int(pops["completed"].sum()), C5["completed"]["n"]]}
    return out


def sec_J(X):
    T, out = X.T, {}
    r_ = T["d1_row"]
    n13 = 13
    lab = [f"u={k / 10:.1f}" for k in range(1, 11)] + [f"+{p // 60} min" for p in POST]
    for sk in ("iii", "i"):
        m = T["keep"][r_] & (T["in_bounds"][r_] if sk == "iii" else True)
        q = r_[m]
        w = X.AT.balanced(T["master"][q], T["wN"][q]) if sk == "iii" else T["wN"][q]
        x = 1.5 * T["pred_E2"][q]                           # E2's predicted terminal price change (peak)
        ye, fr, e3 = T["d1_y"][m], T["d1_frac"][m], T["d1_e3"][m]
        assert np.all(np.isfinite(ye)) and np.all(np.isfinite(e3)), "unfinished horizon"
        a = (w * x)[:, None]
        C = np.concatenate([a * ye, a * x[:, None] * np.sqrt(fr), a * e3, a * x[:, None]], 1)

        def f(t):
            sxx = t[:, -1:]
            lam = t[:, :n13] / sxx
            res = [lam]
            for j in (1, 2):
                pth = t[:, j * n13:(j + 1) * n13] / sxx
                sc = lam[:, 9:10] * pth / pth[:, 9:10]
                dd = lam - sc
                res += [dd, dd[:, :9].mean(1, keepdims=True), dd[:, 10:13].mean(1, keepdims=True), sc]
            return np.concatenate(res, 1)
        r = jk2(C, f, X.gcl[q], T["day"][q])
        elig = T["keep"] & (T["Tsec"] >= 60) & (T["nfill"] >= 5) & (T["in_bounds"] if sk == "iii" else True)
        o = {"n": int(len(q)), "masters": int(len(np.unique(T["master"][q]))),
             "dropped_30_min_horizon_crosses_window_end": int(elig.sum() - len(q)),
             "lambda_path": {a_: one(r, j) for j, a_ in enumerate(lab)}}
        c1 = o["lambda_path"]["u=1.0"]["ci95"]
        for j, md in enumerate(("E2", "E3")):
            k0 = n13 + j * (2 * n13 + 2)
            De, Dp = one(r, k0 + n13), one(r, k0 + n13 + 1)
            ins = [(-MMI <= v["ci95"][0] and v["ci95"][1] <= MMI) for v in (De, Dp)]
            outs = [(v["ci95"][0] > MMI or v["ci95"][1] < -MMI) for v in (De, Dp)]
            o[md] = {"D": {a_: one(r, k0 + i_) for i_, a_ in enumerate(lab)}, "D_exec": De, "D_post": Dp,
                     "scaled_model_path": {a_: float(r["est"][k0 + n13 + 2 + i_]) for i_, a_ in enumerate(lab)},
                     "verdict": "shape not estimable (lambda(1)'s CI contains 0)" if c1[0] <= 0 <= c1[1] else
                     "consistent with empirical average behaviour" if all(ins) else
                     "demonstrated weakness" if any(outs) else "inconclusive"}
        out[sk] = o
    out["note"] = ("y(u) uses the last trade when the executed share first reaches u, minus half the causal spread during "
                   "execution (our own fill sits on our side of the spread); no subtraction after completion. Shape only: "
                   "each model's path is scaled to lambda(1)")
    return out


def sec_K(X):
    L = {k[3:]: v for k, v in X.T.items() if k.startswith("lq_")}
    lo, hi = X.win
    ok = np.ones(len(L["ok"]), bool)
    out = {"events": int(len(ok)), "hlp_liquidator": X.ext["liquidations"]}
    for nm, c in (("outside_the_scored_days", (L["day"] >= lo) & (L["day"] < hi)), ("near_a_pause", ~L["pause"]),
                  ("no_trade_in_the_10_s_before", L["ok"]), ("mixed_side", L["oneside"]),
                  ("no_daily_inputs", np.isfinite(L["sig"]))):
        out[f"dropped_{nm}"] = int(np.sum(ok & ~c))         # in this order
        ok &= c
    out |= {"scored": int(ok.sum()), "cascade_clusters": int(len(np.unique(L["cluster"][ok])))}
    qv = L["Q"] / L["V"]
    peak = E2_Y * L["sig"] * np.sqrt(qv) * 1e4
    tz = bins(qv, np.quantile(qv[ok], [1 / 3, 2 / 3]))
    for j, h in enumerate((10, 60, 300, 1800, 7200)):
        m = ok & np.isfinite(L["r"][:, j])
        Vh = L["s2"] * (L["t1"] + h * 1000 - L["tp0"]) / 1000.0 * 1e8 + E_D2
        w = (1 / np.maximum(Vh, np.quantile(Vh[m], 0.05)))[m]
        g, d, r, x, z = L["cluster"][m], L["day"][m], L["r"][m, j], peak[m], tz[m]
        Xm = np.c_[np.ones(m.sum()), x, L["pre5"][m], L["pre30"][m], L["vol60"][m],
                   np.log(np.maximum(L["depth5m"][m], 1e-6))]
        out[str(h)] = {
            "n": int(m.sum()), "amplitude_vs_E2_peak": ratio(w * x * r, w * x * x, g, d),
            "weighted_mean_r_bp": ratio(w * r, w, g, d), "weighted_mean_E2_peak_bp": float(np.sum(w * x) / w.sum()),
            "controlled_regression": wls_jk(Xm, r, w, g, d, ["const", "E2_peak_bp", "pre_5min_bp", "pre_30min_bp", "vol60",
                                                             "log_depth5m"]),
            "by_size_tercile": {str(k): {"n": int(np.sum(z == k)),
                                         "mean_r_bp": ratio((w * r)[z == k], w[z == k], g[z == k], d[z == k]),
                                         "mean_E2_peak_bp": float(np.sum((w * x)[z == k]) / w[z == k].sum())}
                                for k in range(3)}}
    out["note"] = "descriptive: liquidations follow adverse price moves (5.23), so the pre-event return is a control"
    return out


def simple_cell(X, T, C, kT, kC, wcol="wN", e3="pred_E3"):
    """lambda and the loss comparisons for one sample, refitted on the same sample's April-May rows."""
    out = {}
    gT, gC = clusters(X, T, kT), clusters(X, C, kC)
    for sk in ("iii", "i"):
        s, c = spec(X, T, kT, gT, sk, wcol), spec(X, C, kC, gC, sk, wcol)
        am = {k: float(np.sum(c.w * C[q][c.idx] * c.y) / np.sum(c.w * C[q][c.idx] ** 2))
              for k, q in (("E2", "pred_E2"), ("E3", e3))}
        cu = np.quantile(C["QV"][c.idx], [0.2, 0.4, 0.6, 0.8])
        bc, bt = bins(C["QV"][c.idx], cu), bins(T["QV"][s.idx], cu)
        ne = np.array([np.sum((c.w * c.y)[bc == k]) / np.sum(c.w[bc == k]) for k in range(5)])[bt]
        x2, x3 = T["pred_E2"][s.idx], T[e3][s.idx]
        p2, p3 = am["E2"] * x2, am["E3"] * x3

        def F(a, b):
            r = loss_cmp(X, s.y, s.w, s.g, s.h, s.m, a, b)
            return {k: r[k] for k in ("theta", "ci95_reported", "ci95_jackknife", "equal_weight_per_master_mean",
                                      "robust_leave_out")}
        out[sk] = {"n": len(s.idx), "masters": int(len(np.unique(s.m))), "amplitudes_Apr_May": am,
                   "lambda_E2": ratio(s.w * x2 * s.y, s.w * x2 * x2, s.g, s.h),
                   "lambda_E3": ratio(s.w * x3 * s.y, s.w * x3 * x3, s.g, s.h), "E2 vs E0": F(0 * x2, p2),
                   "P-1 E3 vs SQ-cal": F(p2, p3), "P-2 E3 vs NE_QV": F(ne, p3), "P-3 E2 vs NE_QV": F(ne, p2)}
    return out


def sec_L(X):
    out = {"cells": {}, "exclusions": {}}
    for g, c, ch in GRID:
        nm = f"{g}_{c}_{ch}"
        T, C = rows(f"{X.ext_dir}/{X.pre}_{nm}.npz", X.win), rows(f"{X.ext_dir}/cal_{nm}.npz", WIN["cal"])
        out["cells"][nm] = simple_cell(X, T, C, T["keep"], C["keep"])
        if (g, c, ch) == PRIM:
            for k in ("y", "keep", "master", "day", "wN", "QV", "pred_E2", "pred_E3"):
                assert np.array_equal(T[k], X.T[k], equal_nan=T[k].dtype.kind == "f"), f"primary cell differs: {k}"
    rule = {}
    for sk in ("iii", "i"):
        for q in ("lambda_E2", "E2 vs E0", "P-1 E3 vs SQ-cal", "P-2 E3 vs NE_QV", "P-3 E2 vs NE_QV"):
            est = {k: (v[sk][q].get("est", v[sk][q].get("theta")), v[sk][q].get("ci95", v[sk][q].get("ci95_reported")))
                   for k, v in out["cells"].items()}
            s0 = np.sign(est["30_10_orders"][0])
            same = int(sum(np.sign(e) == s0 for e, _ in est.values()))
            opp = [k for k, (e, ci) in est.items() if np.sign(e) != s0 and (ci[0] > 0 or ci[1] < 0)]
            rule[f"{sk}|{q}"] = {"same_sign_cells": same, "significant_opposite_cells": opp,
                                 "sign_robust": bool(same >= 10 and not opp)}
    out["rule_5_10"] = rule | {"note": "a conclusion also needs significance in the primary cell (section A)"}

    def kept(t, win, vaults, mms):
        return (t["ok_p0"] & np.isfinite(t["sig"]) & ~t["near_pause"] & (t["day"] >= win[0]) & (t["day"] < win[1]) &
                (~t["is_vault"] | vaults) & (~t["is_mm"] | mms))
    T, C = X.T, X.Tcal
    assert np.array_equal(kept(T, X.win, False, False), T["keep"]), "the keep rule is not reproduced"
    for nm, v, mm in (("with_vaults", True, False), ("with_market_makers", False, True), ("with_both", True, True)):
        out["exclusions"][nm] = simple_cell(X, T, C, kept(T, X.win, v, mm), kept(C, WIN["cal"], v, mm))
    return out


def sec_M(X):
    T, out = X.T, {}
    for nm in ("D2_primary", "D1", "D2bc", "bookmid"):
        y = T["y"] if nm == "D2_primary" else T[f"y_{nm}"]
        ok = T["keep"] & np.isfinite(y)
        g = clusters(X, T, ok)
        for sk in ("iii", "i"):
            s = spec(X, T, ok, g, sk)
            x, yy = T["pred_E2"][s.idx], y[s.idx]
            a = X.J["V2_scalars_5_8"]["by_spec"][sk]["AprMay"]["E2"]
            out[f"{nm}|{sk}"] = {"n": len(s.idx), "mean_cost_bp": ratio(s.w * yy, s.w, s.g, s.h),
                                 "lambda_E2": ratio(s.w * x * yy, s.w * x * x, s.g, s.h),
                                 "E2_vs_E0": loss_cmp(X, yy, s.w, s.g, s.h, s.m, 0 * x, a * x)}
    out["note"] = "D2 = the last trade (primary); the amplitude of E2 vs E0 stays the frozen one, fitted against D2"
    return out


def sec_N(X):
    T, out = X.T, {}
    gr = np.round(np.arange(0.05, 1.501, 0.01), 2)
    i5, n = int(np.nonzero(gr == 0.5)[0][0]), len(gr)
    for sk in ("iii", "i"):
        s = spec(X, T, T["keep"], X.gcl, sk)
        B = T["sig"][s.idx][:, None] * 1e4 * T["QV"][s.idx][:, None] ** gr[None] / (1 + gr)
        C = np.concatenate([(s.w * s.y)[:, None] * B, s.w[:, None] * B * B], 1)

        def f(t):
            j = np.argmax(t[:, :n] ** 2 / t[:, n:], 1)
            k = np.arange(len(t))
            return np.c_[gr[j], t[k, j] / t[k, n + j]]
        r = jk2(C, f, s.g, s.h)
        ex = C[:, :n].sum(0) ** 2 / C[:, n:].sum(0)
        out[sk] = {"exponent": one(r, 0), "y_at_exponent": one(r, 1), "y_at_0.5 (E2: 1.396)": ratio(C[:, i5], C[:, n + i5], s.g, s.h),
                   "negative_amplitude": bool(r["est"][1] < 0), "on_grid_edge": bool(r["est"][0] in (gr[0], gr[-1])),
                   "loss_increase_at_0.5_vs_best_share": float((ex.max() - ex[i5]) / np.sum(s.w * s.y ** 2)),
                   "grid": [0.05, 1.5, 0.01]}
    out["note"] = ("exponent by the weighted primary loss on this window; jackknife SEs are coarse (grid argmax). Not "
                   "interpretable if the amplitude's CI contains 0. Compared with Bybit's fits in the A4 report")
    return out


def gn(L, y, b0, it=60):
    """Least squares of y = exp(b0 + L b) by damped Gauss-Newton (positive scale)."""
    A = np.c_[np.ones(len(y)), L]
    b, mu = b0.copy(), 1e-3
    yh = np.exp(np.clip(A @ b, -50, 50))
    sse = np.sum((y - yh) ** 2)
    for _ in range(it):
        Jm = A * yh[:, None]
        H, g_ = Jm.T @ Jm, Jm.T @ (y - yh)
        st = np.linalg.solve(H + mu * np.diag(np.diag(H)), g_)
        y2 = np.exp(np.clip(A @ (b + st), -50, 50))
        s2 = np.sum((y - y2) ** 2)
        if s2 <= sse:
            done = sse - s2 < 1e-12 * sse
            b, yh, sse, mu = b + st, y2, s2, mu / 3
            if done:
                break
        else:
            mu *= 5
            if mu > 1e8:
                break
    return b, float(sse)


def sec_O(X):
    T, out = X.T, {}
    for lab in ("hidden", "visible"):
        pre = f"bl_{lab}_"
        B = {k[len(pre):]: v for k, v in T.items() if k.startswith(pre)}
        ok = np.isfinite(B["I"]) & (B["phi"] > 0) & (B["eta"] > 0) & (B["F"] > 0)
        y, day = B["I"][ok], B["t0"][ok] // 86400000
        lp, le, lf = np.log(B["phi"][ok]), np.log(B["eta"][ok]), np.log(B["F"][ok])
        o = {"n": int(ok.sum()), "dropped": int((~ok).sum()), "addresses": int(len(np.unique(B["addr"][ok]))),
             "T_min_p50": float(np.median(B["T"][ok]) / 60), "phi_p10_50_90": _pct(np.exp(lp))}
        du = np.unique(day)
        for nm, M in (("I = Y phi^delta", lp[:, None]), ("I = Y eta^delta F^gamma", np.c_[le, lf])):
            p = M.shape[1]
            best = min((gn(M, y, np.r_[a, np.full(p, d_)]) for a in (-2.0, 0.0, 2.0) for d_ in (0.2, 0.5, 0.8)),
                       key=lambda q: q[1])
            lo_ = np.array([gn(M[day != k], y[day != k], best[0])[0] for k in du])
            se = np.sqrt((len(du) - 1) / len(du) * np.sum((lo_ - best[0]) ** 2, 0))
            o[nm] = {"Y": float(np.exp(best[0][0])), "log_Y_se_day": float(se[0]),
                     "exponents": [float(v) for v in best[0][1:]], "exponents_se_day": [float(v) for v in se[1:]],
                     "r2": float(1 - best[1] / np.sum((y - y.mean()) ** 2))}
        ed = np.linspace(np.quantile(lp, 0.01), np.quantile(lp, 0.99), 21)
        bb = np.searchsorted(ed, lp, "right") - 1
        bm = [(float(lp[bb == k].mean()), float(y[bb == k].mean()), int(np.sum(bb == k)))
              for k in range(20) if np.sum(bb == k) >= 100]
        pos = np.array([(a, math.log(v)) for a, v, _ in bm if v > 0])
        o["bin_means_log_phi_mean_I_n"] = bm
        o["log_log_slope_of_positive_bin_means"] = float(np.polyfit(pos[:, 0], pos[:, 1], 1)[0]) if len(pos) >= 5 else None
        out[lab] = o
    out["note"] = ("per address, no exclusions, forward 24-h Parkinson sigma and volume, last trade in place of their "
                   "midquote. Their fitting method is not stated, so both a direct fit and a fit on bin means are given")
    return out


def sec_P(X):
    T, C, out = X.T, X.Tcal, {}
    hc = float(X.PW["power_cost"]["noise_weighted_huber99_proposal"]["huber_c"])
    r15 = X.calx["depth15m_reference"]
    for t in (T, C):                                       # 5.8: E3 with the 15-minute depth, same April-May rules
        z = t["z_hl"].copy()
        z[:, X.iz["depth5m"]] = np.log(np.maximum(t["depth15m"], 1e-6) / r15["ref"])
        m = np.clip(1.0 + z @ np.array(X.E3["coef"]), X.E3["lo"], X.E3["hi"]) / r15["norm"]
        t["pred_E3_d15"] = t["pred_E3"] / t["m_hl"] * m
    for sk in ("iii", "i"):
        s = spec(X, T, T["keep"], X.gcl, sk)
        V2 = {k: v[s.idx] for k, v in predictions(X, T, sk)["V2"].items()}
        wn = T["wN"][s.idx]

        def hub(q):                                        # 5.9: rho_c(|y - yhat| sqrt(w)), w the noise weight
            u = np.abs(s.y - q) * np.sqrt(wn)
            return s.w / wn * np.where(u <= hc, u ** 2, 2 * hc * u - hc ** 2)
        z0 = 0 * s.y
        l0 = np.sort(s.w * s.y ** 2)[::-1]
        o = {"huber_c": hc, "huber_loss (least-squares amplitudes, as on April-May)": {
                k: loss_cmp(X, s.y, s.w, s.g, s.h, s.m, a, b, loss=hub) for k, a, b in (
                    ("E2 vs E0", z0, V2["E2"]), ("E3 vs E0", z0, V2["E3"]), ("P-1 E3 vs SQ-cal", V2["E2"], V2["E3"]),
                    ("P-2 E3 vs NE_QV", V2["NE_QV"], V2["E3"]), ("P-3 E2 vs NE_QV", V2["NE_QV"], V2["E2"]))},
             "tail_concentration_E0": {
                 "share_of_loss_in_top_1pct_of_metaorders": float(l0[:max(1, len(l0) // 100)].sum() / l0.sum()),
                 "n_abs_u_gt_10": int(np.sum(np.abs(s.y) * np.sqrt(wn) > 10))},
             "fee_bp_of_notional": {"weighted_mean": ratio(s.w * T["fee_bps"][s.idx], s.w, s.g, s.h),
                                    "p10_p50_p90": _pct(T["fee_bps"][s.idx])},
             "path_after_completion_bp": {}}
        for h in (60, 300, 1800, 3600):                    # 5.6
            q = spec(X, T, T["keep"] & np.isfinite(T[f"r_{h}"]), X.gcl, sk)
            o["path_after_completion_bp"][f"{h // 60} min"] = {"n": len(q.idx)} | ratio(q.w * T[f"r_{h}"][q.idx], q.w, q.g, q.h)
        out[sk] = o
    out["unfloored_loss (weights 1/b, amplitudes refitted with them)"] = simple_cell(X, T, C, T["keep"], C["keep"], wcol="wU")
    out["depth_over_15_min"] = {"reference": r15} | simple_cell(X, T, C, T["keep"], C["keep"], e3="pred_E3_d15")
    out["note"] = "sensitivities and reported items; no claim rests on them (5.9, 5.11)"
    return out


SECTIONS = (("A_estimands", sec_A), ("B_variants", sec_B), ("C_almgren_participation_5_24", sec_C),
            ("D_cost_buckets", sec_D), ("E_intervals_5_19", sec_E), ("F_dispersion_5_20", sec_F),
            ("G_decay_descriptive_5_18", sec_G), ("H_decay_C4", sec_H), ("I_twaps_C5", sec_I),
            ("J_trajectory_D1_HL_T", sec_J), ("K_liquidations_5_23", sec_K), ("L_grid_and_exclusions", sec_L),
            ("M_arrival_variants", sec_M), ("N_normalised_parameters", sec_N), ("O_barone_lillo_compatible", sec_O),
            ("P_sensitivities_and_reported_items", sec_P))
GX = None                                                  # the shared inputs (read by the section processes)


def run_section(j):
    nm, fn = SECTIONS[j]
    t1 = time.time()
    GX.rng = INF.rng = np.random.default_rng([SEED, j])    # a result does not depend on the order of the sections
    return nm, GX.AT.clean(fn(GX)), round(time.time() - t1, 1)


def main(mode, ext_dir, root, outp, workers="1", only=""):
    global GX
    assert mode in ("smoke", "full")
    t0 = time.time()
    X = Ctx()
    X.mode, X.ext_dir, X.root, X.pre = mode, ext_dir, root, "cal" if mode == "smoke" else "ja"
    X.win = WIN[X.pre]
    X.EST = load_mod("p3_estimand", f"{root}/scripts/sim/p3_estimand.py")
    X.AT = load_mod("p3_amp_transfer", f"{root}/scripts/sim/p3_amp_transfer.py")
    X.AT.EST = INF.EST = X.EST

    def R(q):
        with open(f"{root}/results/sim/{q}") as fh:
            return json.load(fh)
    X.J, X.ES, X.PW = R("p3_calib_inputs.json"), R("p3_estimand.json"), R("p3_power.json")
    X.E3, X.AL = R("f2_frozen.json")["params"]["E3"], R("f1_values.json")["AL_pub"]
    FR = R("p3_holdout_frozen_inputs_public.json")
    X.ref, X.b_floor = FR["ref_hl"], float(FR["b_floor"])
    X.rng = np.random.default_rng(SEED)
    with open(f"{ext_dir}/{X.pre}_full.json") as fh:
        X.ext = json.load(fh)
    with open(f"{ext_dir}/cal_full.json") as fh:
        X.calx = json.load(fh)
    X.iz = {"depth5m": 0, "vol60": 1, "gross5m": 2}                         # impact_state.state_z's column order
    X.T, X.Tcal = rows(f"{ext_dir}/{X.pre}_full.npz", X.win), rows(f"{ext_dir}/cal_full.npz", WIN["cal"])
    assert abs(X.b_floor - X.PW["weights"]["b_floor_bps2"]) < 1e-12
    k = X.T["keep"]
    assert np.allclose(X.ref["depth5m"] * np.exp(X.T["z_hl"][k, X.iz["depth5m"]]), X.T["depth5m"][k], rtol=1e-6), "z order"
    if mode == "full":
        k = X.T["keep"]
        assert X.T["t0"][k].min() >= WIN["ja"][0] * 86400000 and X.T["t1"][k].max() < WIN["ja"][1] * 86400000
    X.gcl = clusters(X, X.T, X.T["keep"])
    files = [f"{ext_dir}/{p}_{g}_{c}_{ch}.npz" for p in {X.pre, "cal"} for g, c, ch in GRID if not only or "L" in only] + \
        sorted({f"{ext_dir}/{p}_full.{e}" for p in (X.pre, "cal") for e in ("npz", "json")})
    sums = {p: md5(p) for p in sorted(files)}
    for p in (q for q in files if q.endswith(".npz")):      # rows written by the extractor of this checkout, and unchanged
        with open(p[:-4] + ".json") as fh:
            e = json.load(fh)
        assert e["inputs_md5"]["p3_part2_extract.py"] == md5(f"{root}/scripts/sim/p3_part2_extract.py"), ("old extractor", p)
        assert e["out_npz_md5"] == sums[p], ("rows changed after extraction", p)
    X.part1 = part1_numbers(X)
    if mode == "full":                                     # the rows must reproduce part 1 before any section runs
        P1 = R("p3_holdout.json")
        c1, dc = P1["C2_C3"], P1["decomposition"]
        for k, q in (("lambda_iii", dc["iii_account_balanced_institutional"]["lambda"]), ("lambda_i", dc["i_current"]["lambda"]),
                     ("E2_vs_E0_iii", c1["E2_refit_vs_E0"]["theta"]), ("P1_iii", c1["P1_E3_refit_vs_SQcal"]["theta"]),
                     ("P1_margin_iii", c1["P1_margin_governing"])):
            assert abs(X.part1[k] - q) < 1e-9 * max(1, abs(q)), (k, X.part1[k], q)
        print("part 1 reproduced", flush=True)
    res = {"version": "p3_part2 v4", "mode": mode,
           "note": "SMOKE on April-May: a code check, not a test" if mode == "smoke" else
           "June-August 2026; calibration inputs computed after part 1's June-August results were known",
           "definition": __doc__.split("usage:")[0].strip(), "seed": SEED, "numpy": np.__version__,
           "part1_numbers": X.part1, "inputs_md5": {p.split("/")[-1]: v for p, v in sums.items()} |
           {q: md5(f"{root}/{q}") for q in (
               "scripts/sim/p3_part2.py", "scripts/sim/p3_part2_extract.py", "scripts/sim/p3_estimand.py",
               "scripts/sim/p3_amp_transfer.py", "results/sim/p3_calib_inputs.json", "results/sim/p3_estimand.json",
               "results/sim/p3_power.json", "results/sim/p3_holdout_frozen_inputs_public.json",
               "results/sim/f2_frozen.json", "results/sim/f1_values.json", "results/sim/p3_bybit_benchmark.npz")}}
    GX, todo = X, [j for j, (nm, _) in enumerate(SECTIONS) if not only or nm[0] in only]
    done = {}
    with multiprocessing.get_context("fork").Pool(int(workers), maxtasksperchild=1) as pool:
        for nm, r, secs in pool.imap_unordered(run_section, todo, chunksize=1):
            done[nm] = r
            print(nm, secs, "s", flush=True)
            with open(outp, "w") as fh:
                json.dump(X.AT.clean(res) | {k: done[k] for k, _ in SECTIONS if k in done}, fh, indent=1)
    print("EXIT 0", round(time.time() - t0, 1), "s", md5(outp), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:7])
