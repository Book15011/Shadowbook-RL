"""A5-C, Hyperliquid: the reserved-window test of 5.37 with the choices of Amendment 7.
Primary: lambda = sum w x y / sum w x^2 under estimand (iii), with the reported 95% CI (outermost bounds of the two-way
CV3 jackknife t-interval and the WCR intervals on days and on account clusters, B = 9,999), exactly as p3_holdout.py
(same functions, same seed, same order of random draws; `infer` is its code).
The test passes iff (C1) the blind gate passes (at least 30 effective clusters and 100 masters; membership and weights
only), AND lambda is reliable (5.33 C1), AND U < (1 + K_R1) / 2 = 0.68188. If the gate or reliability fails, the test
counts as not passed and lambda is an estimate only.
Reported beside it, with no effect on the verdict: U against (1 + K_RAW) / 2 (the 0.429 sensitivity); the master-day
weighting (5.37); one-day / multi-day masters and lambda by month (5.36, 5.37); lambda per stratum and the residual
bias of k E2 per stratum: sum w (y - k x) / sum w in bp, two-way CV3 jackknife CI, for k = K_R1, K_RAW and 1 (5.37:
taker share, drift tercile, reference cell).
Not computed: rules R0-R4 and U_ref's level check (made on June-August), the loss tests of 5.33, the decomposition.
Modes:
  gate      membership and weights only; the realised cost is never read.
  full      everything. Reserved window: needs a5_common.guard and a written gate file.
  check_ja  'full' on the June-August table (seen data): must reproduce results/sim/p3_holdout.json (a5_checks.py).
usage: a5_hl_confirm.py <gate|full|check_ja> <table npz> <benchmark_v2 npz> <out_json> [gate_json] [--open-sealed]
"""
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import a5_common as C  # noqa: E402
import p3_amp_transfer as AT  # noqa: E402
import p3_holdout as H  # noqa: E402
import p3_inst_v2 as IV  # noqa: E402
import p3_window_check as WC  # noqa: E402

CODE_MD5 = {"p3_holdout.py": "3f4f7fb054f05fa9551aa81cf37fd872", "p3_amp_transfer.py": "08a6ccd070bdf499e99f0ee5c7fc6a02",
            "p3_estimand.py": "9e2f4d3b6180fcf11529dd61c947f7dc", "p3_window_check.py": "f4149624a1cb5eea933f55e95391def8",
            "p3_inst_v2.py": "a1350cb670f9dd57a15f80ee01ad2ca0"}      # as recorded in results/sim/p3_holdout.json
KS = {"K_R1": C.K_R1, "K_RAW": C.K_RAW, "E2": 1.0}


def _ms(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def main():
    mode, npz, bench, outp = sys.argv[1:5]
    assert mode in ("gate", "full", "check_ja")
    assert np.__version__ == "2.2.6", f"numpy {np.__version__}: the June-August run used 2.2.6 (hlenv)"
    t0_ = time.time()
    for f, m_ in CODE_MD5.items():
        assert C.md5(f"{HERE}/{f}") == m_, f"{f} changed since the June-August run"
    assert C.md5(bench) == H.BENCH_V2_MD5, "not benchmark v2"
    assert (H.K_R1, H.K_R1_RAW) == (C.K_R1, C.K_RAW)
    commit = None if mode == "check_ja" else C.guard(sys.argv)
    EST = AT.load_est(f"{HERE}/p3_estimand.py")
    AT.EST = EST
    rng = np.random.default_rng(H.SEED)
    z = np.load(npz)
    lo, hi = (H.JUN1, H.SEP1) if mode == "check_ja" else (_ms(C.RS_SCORED), _ms(C.RS_END))
    keep, t0, t1 = z["keep"], z["t0"], z["t1"]
    gm, gday, wN, inst = z["master"], z["day"], z["wN"], z["inst"]
    f2, bd2 = IV.flag(z, np.load(bench))
    assert np.array_equal(f2, inst.astype(bool)), "table's institutional flag is not the v2 flag"
    assert np.all(t0[keep] >= lo) and np.all(t1[keep] < hi), "a metaorder is outside the window"
    K = np.nonzero(keep)[0]
    gcl = EST.clusters(K, gm, t0, t1)
    I = np.nonzero(keep & inst)[0]
    g, h, m = gcl[I], gday[I], gm[I]
    W = {"iii": AT.balanced(m, wN[I]), "md": WC.md_balanced(m, h, wN[I])}
    out = {"definition": __doc__.split("usage:")[0].strip(), "mode": mode, "commit": commit, "seed": H.SEED,
           "B": H.B_MAIN, "numpy_version": np.__version__, "window_scored": [datetime.fromtimestamp(v / 1000, timezone.utc).isoformat() for v in (lo, hi)],
           "inputs_md5": {"table": C.md5(npz), "benchmark_v2": C.md5(bench), "a5_hl_confirm.py": C.md5(__file__),
                          "a5_common.py": C.md5(C.__file__), **CODE_MD5}}
    if mode == "check_ja":
        out["note"] = "check on seen data (June-August), not a test"

    # ---- blind gate (5.36; C1): membership and weights only
    gate = {}
    for k, w in W.items():
        gi = np.unique(g, return_inverse=True)[1]
        eff = EST.kish(np.bincount(gi, w))
        gate[k] = {"n": int(len(I)), "masters": int(len(np.unique(m))), "clusters": int(gi.max() + 1),
                   "days": int(len(np.unique(h))), "effective_clusters_kish_estimand_weight": eff,
                   "pass": bool(eff >= H.GATE_EFF_CLUSTERS and len(np.unique(m)) >= H.GATE_MASTERS)}
    out["gate"] = gate
    out["sample"] = {"keep": int(len(K)), "masters_keep": int(len(np.unique(gm[K]))),
                     "clusters_keep": int(len(np.unique(gcl[K]))), "inst_v2_bounds": bd2}

    def save():
        out["secs"] = round(time.time() - t0_, 1)
        with open(outp, "w") as fh:
            json.dump(AT.clean(out), fh, indent=1)
        print("wrote", outp, C.md5(outp), out["secs"], "s", flush=True)      # no result is printed

    if mode == "gate":
        save()
        return
    if mode == "full":                                 # the gate was written first, on the same table
        gj = json.load(open(sys.argv[5]))
        assert gj["mode"] == "gate" and gj["gate"] == AT.clean(gate)
        assert gj["inputs_md5"]["table"] == out["inputs_md5"]["table"]
        out["gate_commit"] = gj["commit"]              # differs from commit only after a reviewed fix (C7)

    x, y = z["pred_E2"][I], z["y"][I]
    assert np.all(x > 0) and np.all(np.isfinite(y))
    ts, pre30 = z["taker_share"][I], z["pre_1800"][I]
    wI = W["iii"]

    def infer(sel, w, full=True):                      # p3_holdout.py's infer, copied
        ng_, nh_ = len(np.unique(g[sel])), len(np.unique(h[sel]))
        if min(ng_, nh_) < H.MIN_CL:
            om_ = w[sel] * x[sel] ** 2
            return {"lambda": float(np.sum(w[sel] * x[sel] * y[sel]) / om_.sum()) if om_.sum() > 0 else None,
                    "n": int(sel.sum()), "clusters": ng_, "days": nh_, "masters": int(len(np.unique(m[sel]))),
                    "inference": f"too few clusters or days (< {H.MIN_CL}): lambda only"}
        r, tw, d = AT.lam_infer(g[sel], h[sel], w[sel], x[sel], y[sel], rng, H.B_MAIN, wcb=full)
        omg = np.bincount(tw.gi, tw.om)
        top = np.argsort(-omg)
        Sg = np.bincount(tw.gi, d)
        Wg_ = np.bincount(tw.gi, w[sel])
        r["masters"] = int(len(np.unique(m[sel])))
        r["effective_clusters_kish_estimand_weight"] = EST.kish(Wg_)
        r["effective_clusters_kish_lambda_weight"] = EST.kish(omg)
        r["top3_cluster_share_lambda_weight"] = [float(v) for v in omg[top[:3]] / omg.sum()]
        for k_ in (1, 3):
            r[f"lambda_without_{k_}_largest_clusters"] = float((d.sum() - Sg[top[:k_]].sum()) /
                                                               (tw.om.sum() - omg[top[:k_]].sum()))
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
        return r

    # ---- primary (first random draw) and the test
    r3 = infer(np.ones(len(I), bool), wI)
    L3, U3 = r3["ci95_reported"]
    out["primary_iii"] = r3
    gate_ok, rel = gate["iii"]["pass"], r3["reliable"]
    below = bool(U3 < C.HL_LIMIT)
    why = ([] if gate_ok else ["blind gate failed: estimate only"]) + ([] if rel else ["not reliable: estimate only"]) + \
        ([] if below else ["U is not below the limit"])
    out["test"] = {"pass": bool(gate_ok and rel and below), "gate_pass": gate_ok, "reliable": rel, "lambda": r3["lambda"],
                   "ci95_reported": [L3, U3], "limit": C.HL_LIMIT, "U_below_limit": below, "reasons_not_passed": why,
                   "sensitivity_0.429": {"limit": (1 + C.K_RAW) / 2, "U_below_limit": bool(U3 < (1 + C.K_RAW) / 2)},
                   "U_below_1": bool(U3 < 1), "L_above_0": bool(L3 > 0)}
    save()

    # ---- strata cuts (5.27), the master-day weighting, composition; the draws follow p3_holdout.py's order
    tsb = np.where(ts >= AT.TS_CUTS[1], 2, np.where(ts >= AT.TS_CUTS[0], 1, 0))
    okd = np.isfinite(pre30)
    dterc = np.where(okd, np.searchsorted(np.array(AT.DRIFT_CUTS), np.where(okd, pre30, 0.0), "right"), -1)
    REF = (tsb == 2) & (dterc == 1)
    om_all = wI * x * x
    rr = infer(REF, wI)
    rmd = infer(np.ones(len(I), bool), W["md"])
    rmd["gate_pass"] = gate["md"]["pass"]
    rmd["U_below_limit"] = bool(rmd["ci95_reported"][1] < C.HL_LIMIT)
    out["master_day_weighting"] = rmd
    mi = np.unique(m, return_inverse=True)[1]
    nd = np.zeros(mi.max() + 1, int)
    for a_, _ in set(zip(mi.tolist(), h.tolist())):
        nd[a_] += 1
    one = nd[mi] == 1
    comp = {"masters": int(len(nd)), "active_days_per_master_median": float(np.median(nd)),
            "share_one_day_masters": float(np.mean(nd == 1))}
    for lab, s_ in (("one_day_masters", one), ("multi_day_masters", ~one)):
        comp[lab] = {**infer(s_, wI), "share_lambda_weight": float(om_all[s_].sum() / om_all.sum())}
    mo = np.array([datetime.fromtimestamp(int(v) * 86400, timezone.utc).strftime("%Y-%m") for v in h])
    comp["lambda_by_month"] = {}
    for mth in np.unique(mo):
        rs = infer(mo == mth, wI, full=False)
        comp["lambda_by_month"][str(mth)] = {k: rs.get(k) for k in ("lambda", "n", "clusters", "days", "masters",
                                                                   "ci95_jackknife_2w", "inference")}
    out["composition"] = comp

    def residual(sel, k):
        """Weighted mean of y - k x in bp; its interval from lam_infer with x = 1 (no random draw). As for lambda, no
        interval with fewer than 4 clusters or days."""
        e = y[sel] - k * x[sel]
        mean = float(np.sum(wI[sel] * e) / wI[sel].sum())
        if min(len(np.unique(g[sel])), len(np.unique(h[sel]))) < H.MIN_CL:
            return {"mean_residual_bp": mean, "ci95_jackknife_2w": None}
        r_ = AT.lam_infer(g[sel], h[sel], wI[sel], np.ones(len(e)), e, rng, 0, wcb=False)[0]
        assert math.isclose(r_["lambda"], mean, rel_tol=1e-9, abs_tol=1e-9)
        return {"mean_residual_bp": mean, "ci95_jackknife_2w": r_["ci95_jackknife_2w"]}

    strata = {"aggressive_ge_0.8": tsb == 2, "mixed_0.2_0.8": tsb == 1, "passive_lt_0.2": tsb == 0,
              "drift_T1_against": dterc == 0, "drift_T2_middle": dterc == 1, "drift_T3_with": dterc == 2,
              "aggressive_x_drift_T1": (tsb == 2) & (dterc == 0), "aggressive_x_drift_T2": REF,
              "aggressive_x_drift_T3": (tsb == 2) & (dterc == 2)}
    so = {"drift_missing_n": int((~okd).sum())}
    for nm, s in {"all": np.ones(len(I), bool), **strata}.items():
        rec = {"n": int(s.sum()), "share_lambda_weight": float(om_all[s].sum() / om_all.sum())}
        if s.sum() >= 30:
            if nm != "all":
                rl = infer(s, wI)
                rec["lambda"] = {k: rl.get(k) for k in ("lambda", "ci95_reported", "ci95_jackknife_2w", "clusters", "days",
                                                        "masters", "inference")}
            rec["mean_cost_bp"] = float(np.sum(wI[s] * y[s]) / wI[s].sum())
            rec["mean_E2_prediction_bp"] = float(np.sum(wI[s] * x[s]) / wI[s].sum())
            rec["residual_bias"] = {kn: residual(s, kv) for kn, kv in KS.items()}
        so[nm] = rec
    out["strata"] = so
    out["reference_cell"] = rr
    assert math.isclose(so["all"]["mean_cost_bp"] - C.K_R1 * so["all"]["mean_E2_prediction_bp"],
                        so["all"]["residual_bias"]["K_R1"]["mean_residual_bp"], rel_tol=1e-9, abs_tol=1e-9)
    save()


if __name__ == "__main__":
    main()
