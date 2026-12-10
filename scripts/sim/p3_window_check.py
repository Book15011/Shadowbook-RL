"""Pillar 3, window sensitivity of estimand (iii) (user, 2026-12-11: "consider window-invariant weighting if feasible
without another major methodological revision. Otherwise, retain the pre-registered single-day/multi-day split and
report population-composition changes explicitly"). April-May only (asserted); no June-or-later data.

Two weightings of the same institutional sample (inst v2), both from the noise weights wN of 5.9:
  (iii) the frozen estimand: every master has the same total weight in the window;
  (md)  master-day balanced: every (master, day) pair with at least one metaorder has the same total weight, so a
        master's weight is proportional to its number of active days. If masters' activity rates do not change, the
        relative weights of two masters do not depend on the window's length (in expectation), unlike (iii).
For each: lambda = sum w x y / sum w x^2 with the reported-CI procedure (p3_amp_transfer.lam_infer), effective
clusters, the largest clusters' share of lambda's weight, leave-largest-out, and the one-day / multi-day split.
Window-length check (descriptive, no inference): for L consecutive sample days (L = 10, 20, 30, 40, 50 and all
days), every window of L days; weights are recomputed inside each window; reported are the mean over windows of
lambda, of the one-day masters' share of lambda's weight and of the number of masters.
usage: p3_window_check.py <meta_cal npz> <inst_v2 npz> <p3_estimand.py> <p3_amp_transfer.py> <out_json>
"""
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

SEED = 20261213
B_MAIN = 9999
LS = (10, 20, 30, 40, 50)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def md_balanced(masters, days, wn):
    key = np.unique(np.stack([masters, days], 1), axis=0, return_inverse=True)[1].ravel()
    return wn / np.bincount(key, wn)[key] * wn.sum() / (key.max() + 1)


def lam(w, x, y):
    return float(np.sum(w * x * y) / np.sum(w * x * x))


def main(npz, inst_npz, est_py, amp_py, out_json):
    t_start = time.time()
    AT = load("p3_amp_transfer", amp_py)
    EST = AT.load_est(est_py)
    AT.EST = EST
    rng = np.random.default_rng(SEED)
    z = np.load(npz)
    keep, t0, t1 = z["keep"], z["t0"], z["t1"]
    assert np.all(t1[keep] < int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)), "June data"
    gm, gday, y, wN, x = z["master"], z["day"], z["y"], z["wN"], z["pred_E2"]
    inst = np.load(inst_npz)["inst"]
    assert inst.shape == keep.shape and not np.any(inst & ~keep)
    K = np.nonzero(keep)[0]
    gcl = EST.clusters(K, gm, t0, t1)
    I = np.nonzero(inst)[0]
    m, d, xx, yy, ww, g = gm[I], gday[I], x[I], y[I], wN[I], gcl[I]
    out = {"definition": __doc__.split("usage:")[0].strip(), "seed": SEED, "B_main": B_MAIN, "inputs_md5": {}}
    for p_ in (npz, inst_npz, est_py, amp_py, __file__):
        with open(p_, "rb") as fh:
            out["inputs_md5"][p_.split("/")[-1]] = hashlib.md5(fh.read()).hexdigest()

    # active days per master (in the full window)
    um, minv = np.unique(m, return_inverse=True)
    ndays = np.array([len(np.unique(d[minv == j])) for j in range(len(um))])
    one = ndays[minv] == 1
    out["masters"] = int(len(um))
    out["active_days_per_master"] = {"median": float(np.median(ndays)), "max": int(ndays.max()),
                                     "share_one_day": float(np.mean(ndays == 1))}

    W = {"iii": AT.balanced(m, ww), "md": md_balanced(m, d, ww)}
    assert abs(lam(W["iii"], xx, yy) - (-0.12539063133051334)) < 1e-9, "(iii) does not reproduce 5.36"
    for k, w in W.items():
        r, tw, dd = AT.lam_infer(g, d, w, xx, yy, rng, B_MAIN)
        omg = np.bincount(tw.gi, tw.om)
        top = np.argsort(-omg)
        Sg = np.bincount(tw.gi, dd)
        r["effective_clusters_kish_lambda_weight"] = EST.kish(omg)
        r["effective_clusters_kish_estimand_weight"] = EST.kish(np.bincount(tw.gi, w))
        r["top3_cluster_share_lambda_weight"] = [float(v) for v in omg[top[:3]] / omg.sum()]
        for k_ in (1, 3):
            r[f"lambda_without_{k_}_largest_clusters"] = float((dd.sum() - Sg[top[:k_]].sum()) /
                                                               (tw.om.sum() - omg[top[:k_]].sum()))
        om = w * xx * xx
        r["one_day_masters"] = {"share_lambda_weight": float(om[one].sum() / om.sum()),
                                "lambda_one_day": lam(w[one], xx[one], yy[one]),
                                "lambda_multi_day": lam(w[~one], xx[~one], yy[~one])}
        mw = np.bincount(minv, w)
        r["top5_master_share_estimand_weight"] = [float(v) for v in np.sort(mw)[::-1][:5] / mw.sum()]
        out[k] = r

    # window-length check
    du = np.unique(d)
    wl = {}
    for L in list(LS) + [len(du)]:
        rows = []
        for s in range(0, len(du) - L + 1):
            sel = np.isin(d, du[s:s + L])
            ms, ds_ = m[sel], d[sel]
            u2, i2 = np.unique(ms, return_inverse=True)
            nd2 = np.array([len(np.unique(ds_[i2 == j])) for j in range(len(u2))])
            one2 = nd2[i2] == 1
            w3 = AT.balanced(ms, ww[sel])
            wm = md_balanced(ms, ds_, ww[sel])
            om3 = w3 * xx[sel] ** 2
            rows.append([lam(w3, xx[sel], yy[sel]), lam(wm, xx[sel], yy[sel]),
                         float(om3[one2].sum() / om3.sum()), len(u2)])
        a = np.array(rows)
        wl[str(L)] = {"windows": int(len(a)), "mean_lambda_iii": float(a[:, 0].mean()),
                      "mean_lambda_md": float(a[:, 1].mean()),
                      "mean_one_day_share_lambda_weight_iii": float(a[:, 2].mean()),
                      "mean_masters": float(a[:, 3].mean())}
    out["window_length"] = wl
    out["days"] = int(len(du))
    out["secs"] = round(time.time() - t_start, 1)
    with open(out_json, "w") as fh:
        json.dump(AT.clean(out), fh, indent=1)
    print(json.dumps(AT.clean({k: out[k] for k in ("masters", "active_days_per_master", "window_length")}), indent=1))
    for k in W:
        r = out[k]
        print(k, "lambda", round(r["lambda"], 4), "CI", [round(v, 3) for v in r["ci95_reported"]],
              "effG", round(r["effective_clusters_kish_lambda_weight"], 1), "top3", [round(v, 3) for v in
                                                                                  r["top3_cluster_share_lambda_weight"]],
              "w/o1", round(r["lambda_without_1_largest_clusters"], 3), "one-day", r["one_day_masters"])


if __name__ == "__main__":
    main(*sys.argv[1:6])
