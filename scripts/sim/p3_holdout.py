"""Pillar 3 holdout (June-August 2026), part 1: the primary amplitude-transfer test and its frozen companions.
Amendment 5, frozen 2026-12-11 (prereg; tag p3-freeze-v7): 5.36 (lambda, H_1 and the secondary readings, the blind
gate, reliability, the reference cell, D_ref, rules R0-R4, the strata, the one-day / multi-day split, lambda by
month), 5.37 (the master-day sensitivity, its wording rule, the composition report, the upper-reach ratio, the
R1 level check) and 5.33 C2 / C3 (frozen-refit E2 vs E0, the zero refit, P-1 against the frozen margin).
Everything not listed here (decay, intervals, dispersion, TWAPs, liquidations, Almgren, exclusion and grid
sensitivities, D1-HL-T, estimands (ii) and (i)-institutional) is part 2, in A4.

Inputs: the June-August table (p3_holdout_table.py ja: frozen exclusion lists, mapping, HL state reference,
b_floor, benchmark v2 and the 5.28 rule), the April-May table with the v2 flag (ONLY for the frozen April-May refit
amplitudes), p3_estimand.json (ONLY the frozen P-1 margin), and the code of p3_estimand.py, p3_amp_transfer.py and
p3_window_check.py, whose functions are used unchanged.
Modes:
  gate   membership and weights only; the realised cost y is never read (5.36 blind gate).
  full   everything; asserts that every scored metaorder starts in 2026-06-01..08-31 and ends before 09-01.
  smoke  'full' on any table (used on April-May to check the code); the output is labelled "not a test".
lambda = sum w x y / sum w x^2 over (iii) (5.36), reported 95% CI = outermost bounds of the two-way CV3 jackknife
t-interval and the WCR intervals on days and on account clusters (B = 9,999).
Reliability (5.33 C1 applied to lambda): >= 30 effective clusters (Kish, estimand weight), width ratio of the
jackknife CI and the wider WCR CI <= 1.25, and the shift without the three largest clusters (by lambda's weight)
below half the reported CI's half-width.
Rules (5.36): R0 gate or reliability fails; R4 U >= 1; R1 U < 1 and U_ref < 1; R2 U < 1, U_ref >= 1 and D_ref > 0
(whole CI); R3 U < 1, U_ref >= 1 and D_ref contains 0.
Resolutions logged before unblinding (holdout code review, 2026-12-11; decisions.md):
  - D_ref entirely below 0 with U_ref >= 1 is not covered by 5.36: reported as such and read as R3, the reading
    that changes nothing; U_ref not estimable (< 4 clusters or days in the cell) with U < 1: also read as R3.
  - Subsets with < 4 clusters or < 4 days get lambda only (no inference); the functions used need df >= 3.
  - "Largest clusters" for lambda's reliability and robustness are ranked by lambda's weight w x^2 (as
    p3_amp_transfer / p3_window_check, which gave the frozen April-May verdicts); the estimand-weight ranking
    (p3_estimand) is reported alongside. For the loss differences (C2 / C3) the ranking is by estimand weight.
  - P-1 margin: 5.33 C3 freezes m = 0.0625 S2. S2 = mean(w x_E2^2) is in the window's weight units, so the
    governing margin is 0.0625 S2 computed on June-August (from weights and predictions only; logged by the blind
    gate). The April-May number (0.0774) is reported as a sensitivity reading.
  - D-10 robustness (largest / three largest clusters left out: same sign and inside the 95% CI) is reported for
    every result, including C2 / C3 and lambda by month (jackknife CI there).
usage: p3_holdout.py <gate|full|smoke> <ja_table npz> <cal_table npz> <cal_inst npz> <benchmark_v2 npz>
       <p3_inst_v2.py> <p3_estimand.py> <p3_amp_transfer.py> <p3_window_check.py> <p3_estimand.json> <out_json>
"""
import hashlib
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np

SEED = 20261214
B_MAIN = 9999
CS = (1.0, 0.5, 0.33)
ENSEMBLE = (1.5, 1.0, 0.5, 0.33, 0.0)
GATE_EFF_CLUSTERS, GATE_MASTERS = 30, 100
K_R1 = 0.507809 / 1.396          # 5.37: F2 SQ-cal, P2-B 300 s, R-ctl, over E2's y
K_R1_RAW = 0.599245 / 1.396
LS = (10, 20, 30, 40, 50, 60)
BENCH_V2_MD5 = "98b8c665718b71db0b13756d0faba07e"
AMP_E2_FROZEN = -0.12539063133051334             # April-May (iii), v2 flag (5.36; p3_window_check asserts it)
M_P1_APR_MAY = 0.07742119892055234              # p3_estimand.json (iii) C3_P1 margin_m (v2 flag)
MIN_CL = 4                                       # inference needs >= 4 clusters and >= 4 days (df >= 3)
JUN1 = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
SEP1 = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def md5f(p_):
    with open(p_, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def main(mode, ja_npz, cal_npz, cal_inst, bench_v2, inst_py, est_py, amp_py, win_py, est_json, out_json):
    assert mode in ("gate", "full", "smoke")
    t_start = time.time()
    AT = load("p3_amp_transfer", amp_py)
    EST = AT.load_est(est_py)
    AT.EST = EST
    WC = load("p3_window_check", win_py)
    rng = np.random.default_rng(SEED)
    out = {"definition": __doc__.split("usage:")[0].strip(), "mode": mode, "seed": SEED, "B": B_MAIN,
           "inputs_md5": {}}
    if mode == "smoke":
        out["note"] = "SMOKE RUN on a non-holdout table: a code check, not a test"
    for k_, p_ in (("table", ja_npz), ("cal_table", cal_npz), ("cal_inst_v2", cal_inst), ("benchmark_v2", bench_v2),
                   ("p3_inst_v2.py", inst_py), ("p3_estimand.py", est_py), ("p3_amp_transfer.py", amp_py),
                   ("p3_window_check.py", win_py), ("p3_estimand.json", est_json), ("p3_holdout.py", __file__)):
        out["inputs_md5"][k_] = md5f(p_)
    assert out["inputs_md5"]["benchmark_v2"] == BENCH_V2_MD5, "not benchmark v2"

    def save():
        out["secs"] = round(time.time() - t_start, 1)
        with open(out_json, "w") as fh:
            json.dump(AT.clean(out), fh, indent=1)

    z = np.load(ja_npz)
    keep, t0, t1 = z["keep"], z["t0"], z["t1"]
    gm, gday, wN, inst = z["master"], z["day"], z["wN"], z["inst"]
    IV = load("p3_inst_v2", inst_py)          # the v2 flag recomputed from membership (blind) and compared
    f2, bd2 = IV.flag(z, np.load(bench_v2))
    assert np.array_equal(f2, inst.astype(bool)), "table's institutional flag is not the v2 flag"
    if mode != "smoke":
        assert np.all(t0[keep] >= JUN1) and np.all(t1[keep] < SEP1), "not the June-August holdout"
    K = np.nonzero(keep)[0]
    gcl = EST.clusters(K, gm, t0, t1)
    I = np.nonzero(keep & inst)[0]
    g, h, m = gcl[I], gday[I], gm[I]
    W = {"iii": AT.balanced(m, wN[I]), "md": WC.md_balanced(m, h, wN[I])}

    # ---- blind gate: membership and weights only
    gate = {}
    for k, w in W.items():
        gi = np.unique(g, return_inverse=True)[1]
        eff = EST.kish(np.bincount(gi, w))
        gate[k] = {"n": int(len(I)), "masters": int(len(np.unique(m))), "clusters": int(gi.max() + 1),
                   "days": int(len(np.unique(h))), "effective_clusters_kish_estimand_weight": eff,
                   "pass": bool(eff >= GATE_EFF_CLUSTERS and len(np.unique(m)) >= GATE_MASTERS)}
    out["gate"] = gate
    out["sample"] = {"keep": int(len(K)), "masters_keep": int(len(np.unique(gm[K]))),
                     "clusters_keep": int(len(np.unique(gcl[K]))), "inst_v2_bounds": bd2,
                     "inst_ending_in_last_30_min_of_window": int(np.sum(t1[I] >= (SEP1 if mode != "smoke" else
                                                                                   JUN1) - 1800000))}
    # P-1 margin in this window's units (weights and E2 predictions only; no realised cost)
    x = z["pred_E2"][I]
    assert np.all(x > 0)
    S2_win = float(np.mean(W["iii"] * x * x))
    out["P1_margin"] = {"governing_0.0625_S2_this_window": 0.0625 * S2_win, "S2_this_window": S2_win,
                        "sensitivity_April_May_number": M_P1_APR_MAY}
    if mode == "gate":
        save()
        print(json.dumps(AT.clean({k: out[k] for k in ("gate", "sample", "P1_margin")}), indent=1))
        return

    y, x3 = z["y"][I], z["pred_E3"][I]
    assert np.all(np.isfinite(y))
    ts, pre30 = z["taker_share"][I], z["pre_1800"][I]
    wI = W["iii"]

    def infer(sel, w, full=True):
        ng_, nh_ = len(np.unique(g[sel])), len(np.unique(h[sel]))
        if min(ng_, nh_) < MIN_CL:
            om_ = w[sel] * x[sel] ** 2
            return ({"lambda": float(np.sum(w[sel] * x[sel] * y[sel]) / om_.sum()) if om_.sum() > 0 else None,
                     "n": int(sel.sum()), "clusters": ng_, "days": nh_, "masters": int(len(np.unique(m[sel]))),
                     "inference": f"too few clusters or days (< {MIN_CL}): lambda only"}, None, None)
        r, tw, d = AT.lam_infer(g[sel], h[sel], w[sel], x[sel], y[sel], rng, B_MAIN, wcb=full)
        omg = np.bincount(tw.gi, tw.om)
        top = np.argsort(-omg)
        Sg = np.bincount(tw.gi, d)
        Wg_ = np.bincount(tw.gi, w[sel])
        top_e = np.argsort(-Wg_)
        r["masters"] = int(len(np.unique(m[sel])))
        r["effective_clusters_kish_estimand_weight"] = EST.kish(Wg_)
        r["effective_clusters_kish_lambda_weight"] = EST.kish(omg)
        r["top3_cluster_share_lambda_weight"] = [float(v) for v in omg[top[:3]] / omg.sum()]
        for k_ in (1, 3):
            r[f"lambda_without_{k_}_largest_clusters"] = float((d.sum() - Sg[top[:k_]].sum()) /
                                                               (tw.om.sum() - omg[top[:k_]].sum()))
            r[f"lambda_without_{k_}_largest_clusters_by_estimand_weight"] = float(
                (d.sum() - Sg[top_e[:k_]].sum()) / (tw.om.sum() - omg[top_e[:k_]].sum()))
        if not full:
            L_, U_ = r["ci95_jackknife_2w"]
            r["robust_leave_out_jackknife_ci"] = bool(all(
                np.sign(r[f"lambda_without_{k_}_largest_clusters"]) == np.sign(r["lambda"]) and
                L_ <= r[f"lambda_without_{k_}_largest_clusters"] <= U_ for k_ in (1, 3)))
        if full:
            L_, U_ = r["ci95_reported"]
            jk = r["ci95_jackknife_2w"]
            wcr = [r["wcr_H"]["ci_0.95"], r["wcr_G"]["ci_0.95"]]
            wider = max(wcr, key=lambda c: c[1] - c[0])
            wr = max(jk[1] - jk[0], wider[1] - wider[0]) / min(jk[1] - jk[0], wider[1] - wider[0])
            ups = [jk[1]] + [c[1] for c in wcr]
            hw = (U_ - L_) / 2
            shift3 = abs(r["lambda_without_3_largest_clusters"] - r["lambda"])
            r["width_ratio_jk_vs_wider_wcr"] = float(wr)
            r["upper_reach_ratio"] = float((max(ups) - r["lambda"]) / (min(ups) - r["lambda"]))
            r["wcb_degenerate"] = bool(r["wcr_H"]["ci_0.95_degenerate"] or r["wcr_G"]["ci_0.95_degenerate"])
            r["reliable"] = bool(r["effective_clusters_kish_estimand_weight"] >= 30 and wr <= 1.25 and
                                 shift3 < hw / 2)
            r["robust_leave_out"] = bool(all(
                np.sign(r[f"lambda_without_{k_}_largest_clusters"]) == np.sign(r["lambda"]) and
                L_ <= r[f"lambda_without_{k_}_largest_clusters"] <= U_ for k_ in (1, 3)))
        return r, tw, d

    ALL = np.ones(len(I), bool)
    # ---- primary: lambda under (iii)
    r3, tw3, d3 = infer(ALL, wI)
    L3, U3 = r3["ci95_reported"]
    r3["reject"] = {f"H_{c}": bool(U3 < c) for c in CS}
    r3["lower_bound_above_0"] = bool(L3 > 0)
    r3["ensemble_members_inside_ci"] = {str(a): bool(L3 <= a <= U3) for a in ENSEMBLE}
    out["primary_iii"] = r3

    # ---- reference cell and D_ref (5.27's frozen cuts)
    tsb = np.where(ts >= AT.TS_CUTS[1], 2, np.where(ts >= AT.TS_CUTS[0], 1, 0))
    okd = np.isfinite(pre30)
    dterc = np.where(okd, np.searchsorted(np.array(AT.DRIFT_CUTS), np.where(okd, pre30, 0.0), "right"), -1)
    REF = (tsb == 2) & (dterc == 1)
    rr, _, _ = infer(REF, wI)
    num_all, om_all = wI * x * y, wI * x * x
    dref = (AT.jk_diff(g, h, num_all * REF, om_all * REF, num_all * ~REF, om_all * ~REF)
            if "ci95_reported" in rr else {"ci95": None, "note": "reference cell not estimable"})
    rr["n"], rr["share_lambda_weight"] = int(REF.sum()), float(om_all[REF].sum() / om_all.sum())
    out["reference_cell"] = rr
    out["D_ref"] = dref

    # ---- rules R0-R4
    Uref = rr["ci95_reported"][1] if "ci95_reported" in rr else None
    dlo, dhi = dref["ci95"] if dref["ci95"] is not None else (None, None)
    if not (gate["iii"]["pass"] and r3["reliable"]):
        rule, why = "R0", "blind gate or reliability failed: estimation only"
    elif U3 >= 1:
        rule, why = "R4", "U >= 1: transfer of E2's amplitude not rejected"
    elif Uref is None:
        rule, why = "R3", "U < 1, U_ref not estimable: read as R3 (logged before unblinding)"
    elif Uref < 1:
        rule, why = "R1", "U < 1 and U_ref < 1: scalar amplitude candidate (level from 5.37, not from HL)"
    elif dlo > 0:
        rule, why = "R2", "U < 1, U_ref >= 1, D_ref entirely above 0: conditional mechanism"
    elif dhi < 0:
        rule, why = "R3", "U < 1, U_ref >= 1, D_ref entirely BELOW 0: not covered by 5.36; read as R3"
    else:
        rule, why = "R3", "U < 1, U_ref >= 1, D_ref contains 0: transfer rejected, mechanism unresolved"
    out["rule"] = {"outcome": rule, "reason": why, "U": U3, "U_ref": Uref, "D_ref_ci95": dref["ci95"],
                   "k_R1": K_R1, "k_R1_raw_sensitivity": K_R1_RAW,
                   "k_R1_above_U_ref_conflict": bool(Uref is not None and K_R1 > Uref),
                   "k_R1_above_U_reported_only": bool(K_R1 > U3)}
    save()

    # ---- 5.37: master-day sensitivity and the wording rule
    rmd, _, _ = infer(ALL, W["md"])
    rmd["gate_pass"] = gate["md"]["pass"]
    rmd["reject_H_1"] = bool(rmd["ci95_reported"][1] < 1)
    out["sensitivity_master_day"] = rmd
    if rule == "R0":
        out["wording"] = "R0: estimation only; no confirmatory claim (5.36)"
    elif U3 < 1:
        out["wording"] = ("H_1 rejected; robust to window-invariant weighting" if (rmd["reject_H_1"] and
                          gate["md"]["pass"] and rmd["reliable"]) else
                          "H_1 rejected under the primary estimand; not robust to window-invariant weighting")
    else:
        out["wording"] = "H_1 not rejected under the primary estimand"
    save()

    # ---- composition report (5.37) and the one-day / multi-day split (5.36)
    mi = np.unique(m, return_inverse=True)[1]
    nd = np.zeros(mi.max() + 1, int)
    for a_, b_ in set(zip(mi.tolist(), h.tolist())):
        nd[a_] += 1
    one = nd[mi] == 1
    comp = {"masters": int(len(nd)), "active_days_per_master_median": float(np.median(nd)),
            "share_one_day_masters": float(np.mean(nd == 1)), "masters_one_day": int(np.sum(nd == 1)),
            "masters_multi_day": int(np.sum(nd > 1))}
    for lab, s_ in (("one_day_masters", one), ("multi_day_masters", ~one)):
        rs_, _, _ = infer(s_, wI)
        rs_["n"] = int(s_.sum())
        rs_["share_lambda_weight"] = float(om_all[s_].sum() / om_all.sum())
        rs_["share_estimand_weight"] = float(wI[s_].sum() / wI.sum())
        comp[lab] = rs_
    comp["multi_day_reading_reject_H_1"] = (bool(comp["multi_day_masters"]["ci95_reported"][1] < 1)
                                            if "ci95_reported" in comp["multi_day_masters"] else None)
    comp["difference_one_minus_multi"] = AT.jk_diff(g, h, num_all * one, om_all * one, num_all * ~one, om_all * ~one)
    du = np.unique(h)
    wl = {}
    for L in list(LS) + [len(du)]:
        rows = []
        for s in range(0, len(du) - L + 1):
            sel = np.isin(h, du[s:s + L])
            ms, ds_ = m[sel], h[sel]
            u2, i2 = np.unique(ms, return_inverse=True)
            nd2 = np.zeros(len(u2), int)
            for a_, b_ in set(zip(i2.tolist(), ds_.tolist())):
                nd2[a_] += 1
            one2 = nd2[i2] == 1
            w3 = AT.balanced(ms, wN[I][sel])
            wm = WC.md_balanced(ms, ds_, wN[I][sel])
            om3 = w3 * x[sel] ** 2
            rows.append([WC.lam(w3, x[sel], y[sel]), WC.lam(wm, x[sel], y[sel]),
                         float(om3[one2].sum() / om3.sum()), len(u2)])
        a = np.array(rows)
        wl[str(L)] = {"windows": int(len(a)), "mean_lambda_iii": float(a[:, 0].mean()),
                      "mean_lambda_md": float(a[:, 1].mean()),
                      "mean_one_day_share_lambda_weight_iii": float(a[:, 2].mean()), "mean_masters": float(a[:, 3].mean())}
    comp["window_length"] = wl
    mo = np.array([datetime.fromtimestamp(int(v) * 86400, timezone.utc).month for v in h])
    comp["lambda_by_month"] = {}
    for mth in np.unique(mo):
        s_ = mo == mth
        rs_, _, _ = infer(s_, wI, full=False)
        comp["lambda_by_month"][str(int(mth))] = {k: rs_.get(k) for k in (
            "lambda", "n", "clusters", "days", "ci95_jackknife_2w", "masters", "inference",
            "lambda_without_1_largest_clusters", "lambda_without_3_largest_clusters", "robust_leave_out_jackknife_ci")}
    out["composition"] = comp

    # ---- strata within (iii) (5.36, descriptive)
    strata = {"aggressive_ge_0.8": tsb == 2, "mixed_0.2_0.8": tsb == 1, "passive_lt_0.2": tsb == 0,
              "drift_T1_against": dterc == 0, "drift_T2_middle": dterc == 1, "drift_T3_with": dterc == 2,
              "aggressive_x_drift_T1": (tsb == 2) & (dterc == 0), "aggressive_x_drift_T2": REF,
              "aggressive_x_drift_T3": (tsb == 2) & (dterc == 2)}
    st_out = {"drift_missing_n": int((~okd).sum())}
    for name, s in strata.items():
        if s.sum() < 30:
            st_out[name] = {"n": int(s.sum())}
            continue
        rs, _, _ = infer(s, wI)
        rs["n"] = int(s.sum())
        rs["share_lambda_weight"] = float(om_all[s].sum() / om_all.sum())
        rs["median_drift_bps"] = float(np.median(pre30[s & okd])) if np.any(s & okd) else None
        st_out[name] = rs
    st_out["heterogeneity"] = {
        lab: AT.jk_diff(g, h, num_all * a_, om_all * a_, num_all * b_, om_all * b_)
        for lab, a_, b_ in (("aggressive_minus_rest", tsb == 2, tsb < 2),
                            ("drift_T3_minus_T1", dterc == 2, dterc == 0),
                            ("aggressive_x_T2_minus_rest", REF, ~REF))}
    out["strata"] = st_out

    # ---- decomposition of (i) -> (iii) (5.36, descriptive; p3_amp_transfer's definition)
    yK, xK = z["y"], z["pred_E2"]

    def lam_simple(sel, bal):
        ix = np.nonzero(sel)[0]
        w = AT.balanced(gm[ix], wN[ix]) if bal else wN[ix]
        om, num = w * xK[ix] ** 2, w * xK[ix] * yK[ix]
        gi = np.unique(gcl[ix], return_inverse=True)[1]
        og, ng = np.bincount(gi, om), np.bincount(gi, num)
        o_ = np.argsort(-og)
        r = {"lambda": float(num.sum() / om.sum()), "n": int(len(ix)), "masters": int(len(np.unique(gm[ix]))),
             "top_cluster_share_lambda_weight": float(og[o_[0]] / og.sum()),
             "lambda_without_largest_cluster": float((num.sum() - ng[o_[0]]) / (om.sum() - og[o_[0]])),
             "effective_clusters_kish_lambda_weight": EST.kish(og)}
        tw_ = EST.TwoWay(gcl[ix], gday[ix], om / om.mean())
        r["se_cv3_2w"] = math.sqrt(tw_.cv3(num / om.mean())["2W"])
        return r
    dec = {"i_current": lam_simple(keep, False), "ii_account_balanced": lam_simple(keep, True),
           "i_current_institutional": lam_simple(keep & inst, False),
           "iii_account_balanced_institutional": lam_simple(keep & inst, True)}
    li, lii = dec["i_current"]["lambda"], dec["ii_account_balanced"]["lambda"]
    lin, liii = dec["i_current_institutional"]["lambda"], dec["iii_account_balanced_institutional"]["lambda"]
    assert abs(liii - r3["lambda"]) < 1e-9 * max(1.0, abs(liii))
    dec["shapley"] = {"total_change": liii - li,
                      "account_balancing": 0.5 * ((lii - li) + (liii - lin)),
                      "institutional_filter": 0.5 * ((lin - li) + (liii - lii)),
                      "path_balance_first": {"balancing": lii - li, "filter": liii - lii},
                      "path_filter_first": {"filter": lin - li, "balancing": liii - lin}}
    out["decomposition"] = dec

    # ---- 5.33 C2 / C3: frozen April-May refit amplitudes (iii, v2 flag), scored on the holdout
    zc = np.load(cal_npz)
    ic = np.load(cal_inst)["inst"]
    Ic = np.nonzero(zc["keep"] & ic)[0]
    wc = AT.balanced(zc["master"][Ic], zc["wN"][Ic])
    amp = {k: float(np.sum(wc * zc[f"pred_{k}"][Ic] * zc["y"][Ic]) / np.sum(wc * zc[f"pred_{k}"][Ic] ** 2))
           for k in ("E2", "E3")}
    assert abs(amp["E2"] - AMP_E2_FROZEN) < 1e-12, "wrong April-May table or flag"
    with open(est_json) as fh:
        m_AM = float(json.load(fh)["iii_account_balanced_institutional"]["C3_P1"]["margin_m"])
    assert abs(m_AM - M_P1_APR_MAY) < 1e-12, "wrong p3_estimand.json"
    m_P1 = out["P1_margin"]["governing_0.0625_S2_this_window"]
    c_spec = float(np.mean(wI))
    tw = EST.TwoWay(g, h, wI / c_spec)
    df = min(tw.G, tw.H) - 1
    comps = {"E2_refit_vs_E0": (np.zeros(len(y)), amp["E2"] * x),
             "E2_zero_refit_vs_E0": (np.zeros(len(y)), x),
             "P1_E3_refit_vs_SQcal": (amp["E2"] * x, amp["E3"] * x3)}
    assert abs(0.0625 * c_spec * np.sum(wI * x * x) / np.sum(wI) - m_P1) < 1e-9 * m_P1
    c23 = {"frozen_refit_amplitudes_Apr_May_iii": amp, "P1_margin_governing": m_P1,
           "P1_margin_April_May_sensitivity": m_AM}
    Wg3 = np.bincount(tw.gi, wI)
    top3e = np.argsort(-Wg3)
    om3 = np.bincount(tw.gi, tw.om)
    for name, (pb, pm) in comps.items():
        d = wI * ((y - pb) ** 2 - (y - pm) ** 2)
        th = tw.theta(d)
        c3 = tw.cv3(d)
        se = math.sqrt(c3["2W"])
        r = {"theta": th, "se_cv3_2w": se, "df": df,
             "ci95_jackknife_2w": [th - EST.tq(df) * se, th + EST.tq(df) * se],
             "ci90_jackknife_2w": [th - EST.tq(df, EST.Z95) * se, th + EST.tq(df, EST.Z95) * se]}
        cis95, cis90 = [r["ci95_jackknife_2w"]], [r["ci90_jackknife_2w"]]
        for dim in ("H", "G"):
            wb = tw.wcr(d, dim, rng)
            wb.pop("_tstar")
            r[f"wcr_{dim}"] = wb
            if wb.get("ci_0.95") is not None:
                cis95.append(wb["ci_0.95"])
            if wb.get("ci_0.90") is not None:
                cis90.append(wb["ci_0.90"])
        r["ci95_reported"] = [min(c[0] for c in cis95), max(c[1] for c in cis95)]
        r["ci90_reported"] = [min(c[0] for c in cis90), max(c[1] for c in cis90)]
        Sd = np.bincount(tw.gi, d)
        for k_ in (1, 3):      # D-10, largest clusters by estimand weight (p3_estimand)
            r[f"theta_without_{k_}_largest_clusters"] = float((d.sum() - Sd[top3e[:k_]].sum()) /
                                                              (tw.N - om3[top3e[:k_]].sum()))
        r["robust_leave_out"] = bool(all(
            np.sign(r[f"theta_without_{k_}_largest_clusters"]) == np.sign(th) and
            r["ci95_reported"][0] <= r[f"theta_without_{k_}_largest_clusters"] <= r["ci95_reported"][1]
            for k_ in (1, 3)))
        c23[name] = r
    lo95, hi95 = c23["P1_E3_refit_vs_SQcal"]["ci95_reported"]
    lo90, hi90 = c23["P1_E3_refit_vs_SQcal"]["ci90_reported"]

    def p1_read(mm):
        return {"margin": mm, "non_inferiority_lower95_above_minus_m": bool(lo95 > -mm),
                "superiority_lower95_above_0_after_NI": bool(lo95 > -mm and lo95 > 0),
                "equivalence_ci95_within_pm_m": bool(-mm < lo95 and hi95 < mm),
                "tost90_within_pm_m": bool(-mm < lo90 and hi90 < mm)}
    c23["P1_reading"] = p1_read(m_P1)
    c23["P1_reading_April_May_margin_sensitivity"] = p1_read(m_AM)
    out["C2_C3"] = c23

    save()
    keys = ("gate", "rule", "wording")
    print(json.dumps(AT.clean({k: out[k] for k in keys}), indent=1))
    print("lambda", r3["lambda"], "CI", r3["ci95_reported"], "reliable", r3["reliable"], "U_ref", Uref,
          "D_ref", dref["ci95"], "md", rmd["lambda"], rmd["ci95_reported"])


if __name__ == "__main__":
    main(*sys.argv[1:12])
