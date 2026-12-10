"""Pillar 3 amplitude-transfer test: design checks on April-May (user, 2026-12-10, third review: "accept estimand
(iii), provisionally support the amplitude-transfer primary test, complete these limited checks, and then freeze").
Reads ONLY the April-May metaorder table (meta_cal_final2.npz, asserted), the v2 institutional flag
(p3_inst_v2.py) and the bp conversion (p3_amp_mmi_bp.json). No June-or-later data.

What lambda measures (the E2 amplitude under estimand (iii)):
  lambda = sum_i w_i x_i y_i / sum_i w_i x_i^2  (WLS through the origin), with
  y_i  realised cost of HL hidden metaorder i, bp, before fees: eps (VWAP / p0 - 1) 1e4 - s / 2. VWAP over the
       metaorder's TAKER fills only (p3_calib: metaorders are taker runs; the master's maker fills in [t0, t_end]
       are not in Q or y, their share is taker_share = Q / (Q + maker BTC)). p0 = the last trade strictly before
       the first fill; s = the causal quoted spread. No adjustment for background price movement: y contains the
       market's move during execution, whatever its cause.
  x_i  E2's predicted average cost for the same order, (2/3) 1.396 sigma_D sqrt(Q / V_D) 1e4, HL's causal
       sigma_D / V_D. lambda = 1: E2's Bybit-calibrated amplitude transfers; 0: no cost related to E2's prediction.
  w_i  estimand (iii): noise weights 1 / max(b, b_floor) (b = the ex-ante background variance of y), rescaled so
       that every master has the same total weight within the institutional regime (inst v2).
  lambda is a realised-cost amplitude. It is not the causal impact coefficient: y includes the traders' own timing
  and information (selection), and the venue is Hyperliquid, not Bybit.
Inference: lambda = sum d / sum omega with d = w x y and omega = w x^2 is an intercept-only ratio statistic, so
  p3_estimand.TwoWay applies unchanged (scores w x (y - lambda x)): two-way CV3 jackknife t-CI (df min(G, H) - 1),
  WCR wild cluster bootstrap on days and on account clusters (B = 9,999), reported 95% CI = the outermost bounds.
Tests: nested one-sided nulls H_c: lambda >= c, c in {1, 0.5, 0.33}; reject H_c iff U < c, U = the upper bound
  of the reported 95% CI. One interval serves every c: a false rejection of any true H_c requires U < lambda_true,
  which has probability <= 2.5% (one-sided), so the family-wise error is <= 2.5% with no multiplicity adjustment.
Power curve:
  (a) analytic: P(U < c) = Phi((c - lambda) / SE_JA - t_df), SE_JA = the April-May two-way CV3 SE projected to
      June-August (K = 3 months; Var(K) = A + B / K from the CV3 variances of April, May and both, p3_calib's rule)
      times the ratio (U - lambda_hat) / (t x CV3 SE) of the reported interval on April-May; df = 92 days - 1.
  (b) Monte Carlo with the actual procedure (v2, after the independent review): R pigeonhole resamples (account
      clusters and 92 days, the June-August length, both drawn with replacement from April-May; copies of a
      cluster get separate master ids). This scheme GOVERNS the power statement. It is pessimistic: it counts
      both dimensions' variance without subtracting their intersection, so its SD of lambda_hat exceeds the
      projected SE. Also R day-block resamples (92 days drawn, clusters kept), reported as a REJECTED
      diagnostic, not a power model: re-balancing gives every master equal total weight, so a day drawn twice
      adds nothing to its masters and the day multiplicity collapses to present / absent; the scheme then
      understates even the day-clustered variance. Weights recomputed on each resample; CI = jackknife + WCR
      (B = 999) on both dimensions, outermost bounds. The procedure is translation-equivariant: replacing y by
      y + delta x shifts lambda_hat and both bounds by exactly delta. So one set of resamples at delta = 0 gives the whole curve:
      U(lambda_true) = U* - lambda_hat_0 - b + lambda_true, with b = mean(lambda*) - lambda_hat_0 the resampling
      bias (re-balancing on a resample under-represents masters active on one day only), so that the resampled
      mean equals lambda_true. Also for the reference cell (taker share >= 0.8 and the middle drift tercile):
      P(U_ref < 1).
Window composition: lambda for masters active on one day vs more days in the window (descriptive; (iii) weights).
Decomposition (i) 0.39 -> (iii): Shapley over the two changes (account balancing, institutional filter).
Diagnostics within (iii), (iii) weights: taker share (cuts 0.2 / 0.8) and 30-min pre-start drift terciles, cuts
  frozen in 5.27 (p3_power.json amplitude_diagnostics). Drift = eps (p0 / p(t0 - 30 min) - 1) 1e4: positive = the
  price had already moved in the trade's direction. Differences between strata: two-way delete-one-cluster
  jackknife of the difference.
usage: p3_amp_transfer.py <meta_cal npz> <inst_v2 npz> <p3_estimand.py> <p3_amp_mmi_bp.json> <out_json> [R_mc] [workers]
"""
import hashlib
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np

SEED = 20261212
B_MAIN, B_MC = 9999, 999
H_JA = 92
CS = (1.0, 0.5, 0.33)
DRIFT_CUTS = (-12.77139635130024, 10.406102601059342)      # 5.27, p3_power.json amplitude_diagnostics
TS_CUTS = (0.2, 0.8)
EST = None
MC = {}


def load_est(path):
    spec = importlib.util.spec_from_file_location("p3_estimand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def balanced(masters, wn):
    u, inv = np.unique(masters, return_inverse=True)
    return wn / np.bincount(inv, wn)[inv] * wn.sum() / len(u)


def lam_infer(g, h, w, x, y, rng, Bn, wcb=True):
    """lambda and the reported-CI procedure of p3_estimand (amendment 5.33 C1) applied to the ratio statistic."""
    om = w * x * x
    c = float(om.mean())
    tw = EST.TwoWay(g, h, om / c)
    d = w * x * y / c
    th = tw.theta(d)
    c1, c3 = tw.cv1(d), tw.cv3(d)
    df = min(tw.G, tw.H) - 1
    r = {"lambda": th, "n": int(len(y)), "clusters": tw.G, "days": tw.H}
    if df < 3:
        r["inference"] = "too few clusters or days"
        return r, tw, d
    t95 = EST.tq(df)
    se3 = math.sqrt(c3["2W"])
    jk = [th - t95 * se3, th + t95 * se3]
    r.update({"se_cv1": {k: math.sqrt(v) for k, v in c1.items()},
              "se_cv3": {k: math.sqrt(v) for k, v in c3.items() if not k.startswith("_")},
              "df": df, "t95": t95, "ci95_jackknife_2w": jk})
    if wcb:
        cis = [jk]
        for dim in ("H", "G"):
            wb = tw.wcr(d, dim, rng, alpha_list=(0.05,), Bn=Bn)
            wb.pop("_tstar")
            r[f"wcr_{dim}"] = wb
            cis.append(wb["ci_0.95"])
        r["ci95_reported"] = [min(ci[0] for ci in cis), max(ci[1] for ci in cis)]
    return r, tw, d


def jk_diff(g, h, dA, oA, dB, oB):
    """Two-way delete-one-cluster jackknife (CV3, centred) of sum dA / sum oA - sum dB / sum oB."""
    tot = np.array([dA.sum(), oA.sum(), dB.sum(), oB.sum()])
    th = tot[0] / tot[1] - tot[2] / tot[3]
    gi = np.unique(g, return_inverse=True)[1]
    hi = np.unique(h, return_inverse=True)[1]
    out = {}
    for lab, key in (("G", gi), ("H", hi), ("GH", gi * (hi.max() + 1) + hi)):
        u, inv = np.unique(key, return_inverse=True)
        S = [np.bincount(inv, v, minlength=len(u)) for v in (dA, oA, dB, oB)]
        den1, den2 = tot[1] - S[1], tot[3] - S[3]
        ok = (den1 > 0) & (den2 > 0)
        tho = (tot[0] - S[0][ok]) / den1[ok] - (tot[2] - S[2][ok]) / den2[ok]
        C = len(u)
        out[lab] = float((C - 1) / C * np.sum((tho - th) ** 2))
    v2 = max(out["G"] + out["H"] - out["GH"], out["G"], out["H"])
    df = min(len(np.unique(g)), len(np.unique(h))) - 1
    se = math.sqrt(v2)
    return {"difference": float(th), "se_cv3_2w": se, "df": df,
            "ci95": [float(th - EST.tq(df) * se), float(th + EST.tq(df) * se)]}


def om_w(w, x, s_):
    om = w * x * x
    return om[s_].sum() / om.sum()


def clean(o):
    """JSON without inf / nan: +-inf -> "inf" / "-inf", nan -> None; numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else (None if math.isnan(f) else ("inf" if f > 0 else "-inf"))
    return o


def mc_rep(args):
    """One resample at delta = 0 (scheme 'day' or 'pigeonhole'): lambda, the reported bounds, the jackknife SE, and
    the same for the reference cell."""
    scheme, seed = args
    M = MC
    rng = np.random.default_rng(seed)
    Gu, Hu = M["Gu"], M["Hu"]
    ga = rng.integers(0, Gu, Gu) if scheme == "pigeonhole" else np.arange(Gu)
    hb = rng.integers(0, Hu, H_JA)
    A = np.repeat(np.arange(Gu), H_JA)
    Bb = np.tile(np.arange(H_JA), Gu)
    cells = ga[A] * Hu + hb[Bb]
    ln = M["cnt"][cells]
    nz = ln > 0
    A, Bb, cells, ln = A[nz], Bb[nz], cells[nz], ln[nz]
    off = np.arange(ln.sum()) - np.repeat(np.r_[0, np.cumsum(ln)[:-1]], ln)
    rows = M["order"][np.repeat(M["st"][cells], ln) + off]
    gl, hl = np.repeat(A, ln), np.repeat(Bb, ln)
    ml = gl.astype(np.int64) * (1 << 32) + M["mloc"][rows]
    x, yy = M["x"][rows], M["y"][rows]
    w = balanced(ml, M["wn"][rows])
    out = {"scheme": scheme, "n": int(len(rows))}
    rf = M["ref"][rows]
    for lab, s_ in (("all", np.ones(len(rows), bool)), ("ref", rf)):
        r, _, _ = lam_infer(gl[s_], hl[s_], w[s_], x[s_], yy[s_], rng, B_MC)
        if "ci95_reported" not in r:
            out[lab] = None
            continue
        out[lab] = {"lambda": r["lambda"], "U": r["ci95_reported"][1], "L": r["ci95_reported"][0],
                    "se_cv3": r["se_cv3"]["2W"], "G": r["clusters"], "H": r["days"],
                    "degenerate": bool(r["wcr_H"]["ci_0.95_degenerate"] or r["wcr_G"]["ci_0.95_degenerate"])}
    return out


def project(EST_, g, h, w, x, y, mo, r_full, t_ja):
    """p3_calib's K-month rule on the two-way CV3 variances of April, May and both, scaled by the reported
    interval's upper reach over the jackknife's (at least 1)."""
    vm = {}
    lam_m = {}
    for mth in (4, 5):
        s_ = mo == mth
        rm, _, _ = lam_infer(g[s_], h[s_], w[s_], x[s_], y[s_], None, 0, wcb=False)
        vm[mth] = rm["se_cv3"]["2W"] ** 2
        lam_m[mth] = rm["lambda"]
    v45 = r_full["se_cv3"]["2W"] ** 2
    vv1 = (vm[4] + vm[5]) / 2
    A_ = max(2 * v45 - vv1, 0.0)
    B_ = max(vv1 - A_, 0.0)
    se3K = math.sqrt(A_ + B_ / 3)
    U, L, th = r_full["ci95_reported"][1], r_full["ci95_reported"][0], r_full["lambda"]
    ratio_up = (U - th) / (r_full["t95"] * r_full["se_cv3"]["2W"])
    return {"lambda_April": lam_m[4], "lambda_May": lam_m[5], "v_cv3_April": vm[4], "v_cv3_May": vm[5],
            "v_cv3_both": v45, "A_persistent": A_, "B_per_month": B_, "se_cv3_K3": se3K,
            "se_simple_sqrt_scaling": r_full["se_cv3"]["2W"] * math.sqrt(r_full["days"] / H_JA),
            "ratio_reported_upper_over_jackknife": ratio_up,
            "ratio_reported_halfwidth_over_jackknife": (U - L) / 2 / (r_full["t95"] * r_full["se_cv3"]["2W"]),
            "se_JA_used": se3K * max(ratio_up, 1.0), "t_df": t_ja, "df": H_JA - 1}


def main(npz, inst_npz, est_py, mmi_json, outp, R=1000, workers=12):
    global EST
    R, workers = int(R), int(workers)
    t_start = time.time()
    EST = load_est(est_py)
    rng = np.random.default_rng(SEED)
    z = np.load(npz)
    keep, t0, t1 = z["keep"], z["t0"], z["t1"]
    assert np.all(t1[keep] < int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)), "June data"
    gm, gday, y, wN, x = z["master"], z["day"], z["y"], z["wN"], z["pred_E2"]
    ts, pre30 = z["taker_share"], z["pre_1800"]
    zi = np.load(inst_npz)
    inst = zi["inst"]
    assert inst.shape == keep.shape and not np.any(inst & ~keep)
    K = np.nonzero(keep)[0]
    gcl = EST.clusters(K, gm, t0, t1)
    mo = np.where(t0 < int(datetime(2026, 5, 1, tzinfo=timezone.utc).timestamp() * 1000), 4, 5)
    with open(mmi_json) as fh:
        mmi = json.load(fh)
    e2bp = {q: mmi["by_parent_btc"][q]["E2_cost_bps_p10_p50_p90"][1] for q in ("5", "20", "50")}
    out = {"definition": __doc__.split("usage:")[0].strip(), "seed": SEED, "B_main": B_MAIN, "B_mc": B_MC,
           "R_mc": R, "inputs_md5": {}, "inst_v2_report": json.loads(str(zi["report"])),
           "e2_cost_bps_p50_300s": e2bp}
    for p_ in (npz, inst_npz, est_py, mmi_json, __file__):
        with open(p_, "rb") as fh:
            out["inputs_md5"][p_.split("/")[-1]] = hashlib.md5(fh.read()).hexdigest()

    # ---- (iii): lambda with the reported-CI procedure, dependence, influence
    I = np.nonzero(inst)[0]
    assert np.all(x[I] > 0) and np.all(np.isfinite(y[I]))
    wI = balanced(gm[I], wN[I])
    r3, tw3, d3 = lam_infer(gcl[I], gday[I], wI, x[I], y[I], rng, B_MAIN)
    th3 = r3["lambda"]
    omg = np.bincount(tw3.gi, tw3.om)
    v1 = {k: v ** 2 for k, v in r3["se_cv1"].items()}
    r3.update({
        "masters": int(len(np.unique(gm[I]))),
        "effective_clusters_kish_lambda_weight": EST.kish(omg),
        "effective_clusters_kish_estimand_weight": EST.kish(np.bincount(tw3.gi, wI)),
        "effective_days_kish_lambda_weight": EST.kish(np.bincount(tw3.hi, tw3.om)),
        "top3_cluster_share_lambda_weight": [float(v) for v in np.sort(omg)[::-1][:3] / omg.sum()],
        "dependence_cv1_variance_shares": {"V_G / V_2W": v1["G"] / v1["2W"], "V_H / V_2W": v1["H"] / v1["2W"],
                                           "V_GH / V_2W": v1["GH"] / v1["2W"]},
    })
    Sg = np.bincount(tw3.gi, d3)
    top = np.argsort(-omg)
    for k_ in (1, 3):
        r3[f"lambda_without_{k_}_largest_clusters"] = float((d3.sum() - Sg[top[:k_]].sum()) /
                                                           (tw3.om.sum() - omg[top[:k_]].sum()))
    U3, L3 = r3["ci95_reported"][1], r3["ci95_reported"][0]
    r3["robust_leave_out"] = bool(all(np.sign(r3[f"lambda_without_{k_}_largest_clusters"]) == np.sign(th3) and
                                      L3 <= r3[f"lambda_without_{k_}_largest_clusters"] <= U3 for k_ in (1, 3)))
    out["iii"] = r3
    out["dry_run_April_May_not_a_test"] = {"U": U3, "L": L3, "reject_H_c": {str(c): bool(U3 < c) for c in CS},
                                            "lower_bound_above_0": bool(L3 > 0)}

    # ---- strata flags (5.27's frozen cuts) and the reference cell
    tsI, dI = ts[I], pre30[I]
    tsb = np.where(tsI >= TS_CUTS[1], 2, np.where(tsI >= TS_CUTS[0], 1, 0))
    okd = np.isfinite(dI)
    dterc = np.where(okd, np.searchsorted(np.array(DRIFT_CUTS), np.where(okd, dI, 0.0), "right"), -1)
    REF = (tsb == 2) & (dterc == 1)

    # ---- projection to June-August (K = 3 months) and the analytic power curve: all, and the reference cell
    t_ja = EST.tq(H_JA - 1)
    pj = project(EST, gcl[I], gday[I], wI, x[I], y[I], mo[I], r3, t_ja)
    out["iii"]["lambda_month_4"], out["iii"]["lambda_month_5"] = pj["lambda_April"], pj["lambda_May"]
    rref, _, _ = lam_infer(gcl[I][REF], gday[I][REF], wI[REF], x[I][REF], y[I][REF], rng, B_MAIN)
    pjr = project(EST, gcl[I][REF], gday[I][REF], wI[REF], x[I][REF], y[I][REF], mo[I][REF], rref, t_ja)
    out["projection_June_August"] = {"all": pj, "reference_cell": pjr,
                                     "note": "assumes June-August has April-May's composition"}
    se_ja, se_jr = pj["se_JA_used"], pjr["se_JA_used"]
    grid = sorted(set([round(v, 2) for v in np.arange(-0.50, 1.201, 0.05)] + [-0.10, 0.10, 0.20, 0.33]))
    out["power_analytic"] = {str(c): {f"{lam:+.2f}": EST.phi((c - lam) / se_ja - t_ja) for lam in grid} for c in CS}
    out["power_analytic_reference_cell_U_ref_below_1"] = {f"{lam:+.2f}": EST.phi((1 - lam) / se_jr - t_ja)
                                                          for lam in grid}
    out["power_analytic_user_se_0.19_normal"] = {str(c): {f"{lam:+.2f}": EST.phi((c - lam) / 0.19 - 1.959964)
                                                          for lam in (-0.10, 0.10, 0.20, 0.33)} for c in CS}

    # ---- Monte Carlo of the actual procedure (one set of resamples per scheme; bias-centred shift)
    gi3, hi3 = tw3.gi, tw3.hi
    Gu, Hu = tw3.G, tw3.H
    cell = gi3 * Hu + hi3
    order = np.argsort(cell, kind="stable")
    cnt = np.bincount(cell, minlength=Gu * Hu)
    MC.update({"Gu": Gu, "Hu": Hu, "cnt": cnt, "st": np.r_[0, np.cumsum(cnt)[:-1]], "order": order,
               "mloc": np.unique(gm[I], return_inverse=True)[1].astype(np.int64), "x": x[I], "y": y[I],
               "wn": wN[I], "ref": REF})
    jobs = [(sc, SEED * 1000 + 7919 * j + (0 if sc == "day" else 500000)) for sc in ("day", "pigeonhole")
            for j in range(R)]
    t_mc = time.time()
    with Pool(workers) as pool:
        res = pool.map(mc_rep, jobs, chunksize=4)
    pm = {}
    for sc in ("day", "pigeonhole"):
        rs_ = [q for q in res if q["scheme"] == sc]
        blk = {}
        for lab, lam0, cs_ in (("all", th3, CS), ("ref", rref["lambda"], (1.0,))):
            ok = [q[lab] for q in rs_ if q[lab] is not None]
            lh = np.array([q["lambda"] for q in ok])
            Us = np.array([q["U"] for q in ok])
            Ls = np.array([q["L"] for q in ok])
            se = np.array([q["se_cv3"] for q in ok])
            b = float(lh.mean() - lam0)
            # bias-centred offsets: U(lambda_true) = Us - lam0 - b + lambda_true
            uo, lo = Us - lam0 - b, Ls - lam0 - b
            blk[lab] = {
                "R_ok": len(ok), "lambda_hat_0": lam0, "bias_b": b, "sd_lambda_hat": float(lh.std(ddof=1)),
                "mean_se_cv3": float(se.mean()), "corr_se_lambda_hat": float(np.corrcoef(se, lh)[0, 1]),
                "median_U_minus_lambda_hat": float(np.median(Us - lh)),
                "share_U_unbounded": float(np.mean(~np.isfinite(Us))),
                "share_degenerate_wcb": float(np.mean([q["degenerate"] for q in ok])),
                "upper_bound_miss_rate_P_U_below_truth": float(np.mean(uo < 0)),
                "lower_bound_miss_rate_P_L_above_truth": float(np.mean(lo > 0)),
                "median_G": float(np.median([q["G"] for q in ok])), "median_H": float(np.median([q["H"] for q in ok])),
                "power": {str(c): {f"{lam:+.2f}": float(np.mean(uo + lam < c)) for lam in grid} for c in cs_},
                "mc_se_at_0.5": float(math.sqrt(0.25 / len(ok)))}
        blk["median_n"] = float(np.median([q["n"] for q in rs_]))
        pm[sc] = blk
    out["power_monte_carlo"] = pm
    out["power_monte_carlo_secs"] = round(time.time() - t_mc, 1)

    # ---- window composition: masters active on one day vs more days in the window ((iii) weights)
    mi = np.unique(gm[I], return_inverse=True)[1]
    nd = np.zeros(mi.max() + 1, int)
    for m_, d_ in set(zip(mi.tolist(), gday[I].tolist())):
        nd[m_] += 1
    one = nd[mi] == 1
    wc = {"masters_one_day": int(np.sum(nd == 1)), "masters_multi_day": int(np.sum(nd > 1))}
    for lab, s_ in (("one_day_masters", one), ("multi_day_masters", ~one)):
        rs_, tws_, _ = lam_infer(gcl[I][s_], gday[I][s_], wI[s_], x[I][s_], y[I][s_], rng, B_MAIN)
        rs_["share_lambda_weight"] = float(om_w(wI, x[I], s_))
        rs_["share_estimand_weight"] = float(wI[s_].sum() / wI.sum())
        wc[lab] = rs_
    wc["difference_one_minus_multi"] = jk_diff(gcl[I], gday[I], wI * x[I] * y[I] * one, wI * x[I] ** 2 * one,
                                               wI * x[I] * y[I] * ~one, wI * x[I] ** 2 * ~one)
    out["window_composition"] = wc

    # ---- decomposition of the change (i) -> (iii)
    def lam_simple(sel, bal):
        ix = np.nonzero(sel)[0]
        w = balanced(gm[ix], wN[ix]) if bal else wN[ix]
        om = w * x[ix] ** 2
        num = w * x[ix] * y[ix]
        gi = np.unique(gcl[ix], return_inverse=True)[1]
        og, ng = np.bincount(gi, om), np.bincount(gi, num)
        o_ = np.argsort(-og)
        r = {"lambda": float(num.sum() / om.sum()), "n": int(len(ix)), "masters": int(len(np.unique(gm[ix]))),
             "top_cluster_share_lambda_weight": float(og[o_[0]] / og.sum()),
             "lambda_without_largest_cluster": float((num.sum() - ng[o_[0]]) / (om.sum() - og[o_[0]])),
             "effective_clusters_kish_lambda_weight": EST.kish(og)}
        tw = EST.TwoWay(gcl[ix], gday[ix], om / om.mean())
        r["se_cv3_2w"] = math.sqrt(tw.cv3(num / om.mean())["2W"])
        return r
    dec = {"i_current": lam_simple(keep, False), "ii_account_balanced": lam_simple(keep, True),
           "i_current_institutional": lam_simple(inst, False), "iii_account_balanced_institutional": lam_simple(inst, True)}
    li, lii = dec["i_current"]["lambda"], dec["ii_account_balanced"]["lambda"]
    lin, liii = dec["i_current_institutional"]["lambda"], dec["iii_account_balanced_institutional"]["lambda"]
    dec["shapley"] = {"total_change": liii - li,
                      "account_balancing": 0.5 * ((lii - li) + (liii - lin)),
                      "institutional_filter": 0.5 * ((lin - li) + (liii - lii)),
                      "path_balance_first": {"balancing": lii - li, "filter": liii - lii},
                      "path_filter_first": {"filter": lin - li, "balancing": liii - lin}}
    out["decomposition"] = dec

    # ---- diagnostics within (iii): taker share x pre-start drift, (iii) weights
    strata = {"aggressive_ge_0.8": tsb == 2, "mixed_0.2_0.8": tsb == 1, "passive_lt_0.2": tsb == 0,
              "drift_T1_against": dterc == 0, "drift_T2_middle": dterc == 1, "drift_T3_with": dterc == 2,
              "aggressive_x_drift_T2": (tsb == 2) & (dterc == 1),
              "aggressive_x_drift_T1": (tsb == 2) & (dterc == 0), "aggressive_x_drift_T3": (tsb == 2) & (dterc == 2)}
    om_all = wI * x[I] ** 2
    st_out = {"drift_missing_n": int((~okd).sum()), "drift_cuts_bps_frozen_5_27": list(DRIFT_CUTS),
              "taker_share_p10_p50_p90_rows": [float(v) for v in np.percentile(tsI, [10, 50, 90])]}
    for name, s in strata.items():
        if s.sum() < 30:
            st_out[name] = {"n": int(s.sum())}
            continue
        rs, tws, _ = lam_infer(gcl[I][s], gday[I][s], wI[s], x[I][s], y[I][s], rng, B_MAIN)
        rs["masters"] = int(len(np.unique(gm[I][s])))
        rs["share_lambda_weight"] = float(om_all[s].sum() / om_all.sum())
        rs["share_estimand_weight"] = float(wI[s].sum() / wI.sum())
        rs["effective_clusters_kish_lambda_weight"] = EST.kish(np.bincount(tws.gi, tws.om))
        rs["median_drift_bps"] = float(np.median(dI[s & okd])) if np.any(s & okd) else None
        if "wcr_H" in rs:
            rs["wcb_degenerate"] = bool(rs["wcr_H"]["ci_0.95_degenerate"] or rs["wcr_G"]["ci_0.95_degenerate"])
        st_out[name] = rs
    num_all = wI * x[I] * y[I]
    het = {}
    for lab, a_, b_ in (("aggressive_minus_rest", tsb == 2, tsb < 2),
                        ("drift_T3_minus_T1", dterc == 2, dterc == 0),
                        ("aggressive_x_T2_minus_rest", (tsb == 2) & (dterc == 1), ~((tsb == 2) & (dterc == 1)))):
        het[lab] = jk_diff(gcl[I], gday[I], num_all * a_, om_all * a_, num_all * b_, om_all * b_)
    st_out["heterogeneity"] = het
    out["diagnostics_within_iii"] = st_out
    out["secs"] = round(time.time() - t_start, 1)
    with open(outp, "w") as fh:
        json.dump(clean(out), fh, indent=1, allow_nan=False)
    print(json.dumps({"lambda_iii": th3, "ci95_reported": r3["ci95_reported"], "se_JA": se_ja,
                      "mc_bias": {k: v["all"]["bias_b"] for k, v in pm.items()}, "shapley": dec["shapley"],
                      "secs": out["secs"]}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:8])
