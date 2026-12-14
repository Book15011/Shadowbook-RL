"""A5-C known-answer tests on data already seen (Amendment 7). Each must pass before the code is frozen.
  extract  <dir_new> <dir_A4>        every V1 day pickle equals A4's, field by field, exactly
  score    <a5 V1 json> <a4 json.gz> every number of every original model in the three shared studies equals A4's 'ALL'
                                     analysis exactly; the added models obey slope(k E2) = slope(E2) / k and equal the
                                     frozen SQ-cal where the two are the same model (300 s: K_R1 on ctl, K_RAW on raw)
  table    <npz_new> <npz_stored> [inst npz]   every array equal (NaN-equal)
  confirm  <a5 check json> <p3_holdout.json>  lambda, all intervals, gate, md, one- / multi-day, months, strata: equal
"""
import glob
import gzip
import json
import math
import os
import pickle
import sys

import numpy as np


def same(a, b, path=""):
    """List of differences between nested dicts / lists / arrays."""
    if isinstance(a, dict) and isinstance(b, dict):
        d = [f"{path}: keys {sorted(set(a) ^ set(b))[:4]}"] if set(a) != set(b) else []
        for k in set(a) & set(b):
            d += same(a[k], b[k], f"{path}/{k}")
        return d
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        ok = a.shape == b.shape and a.dtype == b.dtype and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f"
                                                            else np.array_equal(a, b))
        return [] if ok else [f"{path}: array differs"]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} / {len(b)}"]
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in same(u, v, f"{path}[{i}]")]
    return [] if (a == b or (a != a and b != b)) else [f"{path}: {a} / {b}"]


def leaves(o):
    if isinstance(o, dict):
        return sum(leaves(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(leaves(v) for v in o)
    return 1


def extract(new, old):
    fn = sorted(os.path.basename(p) for p in glob.glob(f"{new}/day_*.pkl"))
    fo = sorted(os.path.basename(p) for p in glob.glob(f"{old}/day_*.pkl"))
    assert fn == fo and len(fn) == 104, (len(fn), len(fo))
    bad = []
    for f in fn:
        a, b = (pickle.load(open(f"{d}/{f}", "rb")) for d in (new, old))
        a.pop("secs"), b.pop("secs")
        bad += same(a, b, f)
    return bad, f"{len(fn)} days"


def score(new, old):
    a, b = json.load(open(new)), json.load(gzip.open(old))
    A, B = a["analysis"], b["analyses"]["ALL"]
    new_m = set(a["models_added"])
    bad = same(a["causal_sv"], b["causal_sv"], "causal_sv") + same(a["days"], b["days"], "days")
    n = 0
    for key, ka in A["keys"].items():
        kb = B["keys"][key]
        for f in ("units", "excluded_gap", "excluded_zero_flow"):
            bad += same(ka[f], kb[f], f"{key}/{f}")
        for tg, ta in ka["targets"].items():
            tb = kb["targets"][tg]
            sa = {bk: {**{f: v for f, v in r.items() if f != "models"},
                       "models": {m: v for m, v in r["models"].items() if m not in new_m}} for bk, r in ta["buckets"].items()}
            pa = {m: v for m, v in ta["pooled"].items() if m not in new_m}
            bad += same(sa, tb["buckets"], f"{key}/{tg}") + same(pa, tb["pooled"], f"{key}/{tg}/pooled")
            bad += same(ta["decomposition"], tb["decomposition"], f"{key}/{tg}/dec")
            n += leaves(sa) + leaves(pa)
            for m, k in a["models_added"].items():
                for bk, r in ta["buckets"].items():
                    q, e = r["models"][m], r["models"]["E2"]
                    for fld, c, tol in (("slope", 1 / k, 2e-6 * (1 + 1 / k)), ("intercept", 1.0, 2e-6), ("pred_mean", k, 2e-6)):
                        for u, v in zip(q[fld], e[fld]):          # None (an empty bucket) must be None in both
                            if (u is None) != (v is None) or (u is not None and abs(u - c * v) > tol):
                                bad.append(f"{key}/{tg}/{bk}/{m}: {fld} {u} vs {v}")
    for m, tg in (("E2xK_R1", "ctl"), ("E2xK_RAW", "raw")):
        for bk, r in A["keys"]["B_300s"]["targets"][tg]["buckets"].items():
            q, s = r["models"][m], r["models"]["SQ-cal"]
            for f in ("bias", "mae", "rmse", "slope", "intercept", "pred_mean", "mdb", "threshold", "powered", "n_days_power"):
                bad += same(q[f], s[f], f"{m}=SQ-cal/{tg}/{bk}/{f}")
            bad += same(q["p_holm"]["slope"], s["p_holm"]["slope"], f"{m}=SQ-cal/{tg}/{bk}/p_slope")
    wa = [w for w in A["weaknesses"] if w["model"] not in new_m]
    wb = [w for w in B["weaknesses"] if w["key"] in A["keys"]]
    want = {"E2": ((49, 25), (49, 24)), "E2xK_R1": ((36, 0), (36, 0)), "E2xK_RAW": ((41, 0), (41, 0))}    # A4; review
    for m, w_ in want.items():
        for tg, (pw, nw) in zip(("raw", "ctl"), w_):
            o = a["test"]["models"][m][tg]
            bad += same([o["powered"], len(o["slope_weakness"])], [pw, nw], f"test/{m}/{tg}")
    bad += same([a["test"]["pass"], a["test"]["uninformative"], a["test"]["buckets"]], [True, False, 66], "test")
    bad += same(wa, wb, "weaknesses") + same(A["headline_E2"], {k: v for k, v in B["headline_E2"].items()
                                                                if k in A["headline_E2"]}, "headline")
    return bad, f"{n} numbers"


def table(new, old, inst_npz=None):
    """inst_npz: the stored April-May table was written with benchmark v1; its v2 flag is in p3_inst_v2.npz (5.36)."""
    a, b = np.load(new), np.load(old)
    assert set(a.files) == set(b.files), set(a.files) ^ set(b.files)
    ref = {} if inst_npz is None else {"inst": np.load(inst_npz)["inst"]}
    return [x for k in a.files for x in same(a[k], ref.get(k, b[k]) if ref else b[k], k)], f"{len(a.files)} arrays"


def confirm(new, old):
    a, b = json.load(open(new)), json.load(open(old))
    bad, n = [], 0

    def sub(u, v, path):
        nonlocal n, bad
        new_only = {k for k in u if k not in v and u[k] is not None}
        if new_only - {"U_below_limit"}:               # the only quantity that p3_holdout does not store
            bad.append(f"{path}: not compared {sorted(new_only)}")
        ks = [k for k in u if k in v]
        bad += [x for k in ks for x in same(u[k], v[k], f"{path}/{k}")]
        n += sum(leaves(u[k]) for k in ks)
    bad += same(a["gate"], b["gate"], "gate")
    sub(a["sample"], b["sample"], "sample")
    sub(a["primary_iii"], b["primary_iii"], "primary")
    assert {"lambda", "ci95_reported", "reliable", "wcr_H", "wcr_G"} <= set(a["primary_iii"]) & set(b["primary_iii"])
    sub(a["reference_cell"], b["reference_cell"], "reference")
    sub(a["master_day_weighting"], b["sensitivity_master_day"], "md")
    for k in ("one_day_masters", "multi_day_masters"):
        sub(a["composition"][k], b["composition"][k], k)
    for k, v in a["composition"]["lambda_by_month"].items():
        sub(v, b["composition"]["lambda_by_month"][str(int(k[5:]))], k)
    for k, v in a["strata"].items():
        if isinstance(v, dict) and "lambda" in v:
            sub(v["lambda"], b["strata"][k], k)
            sub({f: v[f] for f in ("n", "share_lambda_weight")}, b["strata"][k], k)
    # the residual of the whole sample at k equals sum w (y - k x) / sum w; linear in k
    t = a["test"]
    bad += same([t["pass"], t["gate_pass"], t["reliable"], t["U_below_limit"], t["U_below_1"], t["L_above_0"]],
                [False, True, True, False, True, False], "test")
    R = a["strata"]["all"]["residual_bias"]
    ks = {"K_R1": 0.507809 / 1.396, "K_RAW": 0.599245 / 1.396, "E2": 1.0}
    s = a["strata"]["all"]
    for k, kv in ks.items():
        if not math.isclose(R[k]["mean_residual_bp"], s["mean_cost_bp"] - kv * s["mean_E2_prediction_bp"], abs_tol=1e-9):
            bad.append(f"residual {k}")
    return bad, f"{n} numbers"


if __name__ == "__main__":
    bad, what = {"extract": extract, "score": score, "table": table, "confirm": confirm}[sys.argv[1]](*sys.argv[2:])
    print(sys.argv[1], "PASS" if not bad else "FAIL", what, "differences:", len(bad))
    for x in bad[:20]:
        print("  ", x)
    sys.exit(bool(bad))
