"""A5-C, Bybit: the frozen Pillar 2 scoring (p2_score.py and p2_models.py, unchanged) with two more models:
  E2xK_R1  = k E2, k = K_R1  = 0.36376 (5.37's candidate)
  E2xK_RAW = k E2, k = K_RAW = 0.42926 (5.37's sensitivity, reported only)
Everything that p2_score does is per model (Holm families, power, weakness rules), so the other models are unaffected;
on V1 they must equal A4's output exactly (a5_checks.py). Studies scored: P2-B at 300 s (the test) and P2-A at 1 and 5
min (reported, 5.37). The other P2-B horizons, the D1 curves and the block / quarter tables are not computed. The two
added models have no frozen conformal quantiles, so their interval fields are removed (rule (iii) does not apply).
Day sets: V2 (84 days; sealed, a5_common.guard) or V1 (check). Causal sigma / V as p2_score's V1 branch. Seed 20261209,
2,000 day-bootstrap resamples (the 'ALL' analysis, the first draw of p2_score; V2 has no forced stress block, so there
is no separate 'RANDOM' analysis).
The test (5.37, Amendment 7 C4): every powered P2-B 300 s bucket, R-raw and R-ctl, primary Holm: E2xK_R1 passes if no
bucket shows weakness (ii). Uninformative (C2, C6): E2 passes the same test, or the candidate has fewer than 18 powered
buckets on either target. The pass rule itself does not change.
usage: a5_p2_score.py <V1|V2> <workers> <extract_dir> <out.json> [--open-sealed]
"""
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import p2_score as S  # noqa: E402  (changes to the repository root)
import a5_common as C  # noqa: E402
import a5_p2_extract as AX  # noqa: E402

P2_SCORE_MD5 = "fa9b885054e43d455f6826a5e0b4a3c3"
NEW = {"E2xK_R1": C.K_R1, "E2xK_RAW": C.K_RAW}
TEST_KEY = "B_300s"
INTERVAL_FIELDS = ("cov", "width", "iscore", "is_minus_ne", "is_minus_e2")

_predict, _ctx0 = S.PM.predict, S._ctx


def predict(model, P, *a, **k):
    if model in NEW:
        return NEW[model] * _predict("E2", P, *a, **k)
    return _predict(model, P, *a, **k)


def ctx():
    """f2_frozen with E2's conformal quantiles as placeholders for the new models (their intervals are removed)."""
    f2 = _ctx0()
    for key in f2["conformal"].values():
        for tg in key.values():
            for m in NEW:
                tg[m] = tg["E2"]
    return f2


def patch():
    S.PM.predict, S._ctx = predict, ctx
    S.MODELS = tuple(S.MODELS) + tuple(NEW)
    S.NM = len(S.MODELS)
    S.MI = {m: i for i, m in enumerate(S.MODELS)}
    S.CANDIDATES = tuple(S.CANDIDATES) + tuple(NEW)
    S.KEYS = [("A", "1m", None), ("A", "5m", None), ("B", "300s", S.X.EHN.index("300s"))]
    S.d1 = lambda res: None


def load_v2(workers, exdir):
    """p2_score.load's V1 branch with the V2 blocks."""
    assert S.md5(S.F2) == S.F2_MD5, "f2_frozen.json changed"
    f2 = json.load(open(S.F2))
    now = {"frozen": {p: S.md5(p) for p in S.FROZEN_CODE[:4]}, "driver": S.md5(S.DRIVER)}
    for p in S.FROZEN_CODE:
        assert S.md5(p) == f2["code_md5"][p], f"{p} differs from the code frozen at F2"
    bl = AX.v2_blocks()
    days, meta = [], {}
    for b in bl:
        for d in b["eval"]:
            meta[d] = {"block": b["history"], "stratum": str(b["stratum"]), "random": True}
            days.append(d)
    allday = AX.v2_days()
    ds = {}
    for d in allday:
        with open(f"{exdir}/day_{d}.pkl", "rb") as fh:
            r = pickle.load(fh)
        S.check_extract(r, f"{exdir}/day_{d}.pkl", "V2", now)
        ds[d] = (r["sigma_d"], r["v_d"])
    sv = {}
    for d in days:
        s, v, _ = S.IS.causal_sv(d, ds)
        sv[d] = (round(s, 8), round(v, 3))
    days = sorted(days)
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(S.day_stats, [(f"{exdir}/day_{d}.pkl", sv[d][0], sv[d][1], "V2", now) for d in days]))
    assert [x["day"] for x in recs] == days
    return f2, days, meta, sv, "V2 day statistics, as p2_score's V1 branch", recs


def strip_intervals(res):
    for kr in res["keys"].values():
        for tr in kr["targets"].values():
            for rec in tr["buckets"].values():
                for m in NEW:
                    q = rec["models"][m]
                    for f in INTERVAL_FIELDS:
                        q.pop(f, None)
                    for f in ("cov", "is_vs_ne"):
                        q["p_holm"].pop(f, None)
                    for f in ("weakness", "weakness_broad_holm"):
                        q[f] = [w for w in q[f] if w != "iii_intervals"]
    res["weaknesses"] = [w for w in res["weaknesses"] if not (w["model"] in NEW and w["rule"] == "iii_intervals")]
    for w in res["weaknesses"]:
        if w["model"] in NEW:
            w.pop("cov", None)
    res.pop("d1", None)
    res.pop("validity_range", None)


def test(res):
    """The frozen Bybit test and its labels."""
    T = res["keys"][TEST_KEY]["targets"]
    out = {"key": TEST_KEY, "buckets": len(T["raw"]["buckets"]), "models": {}}
    for m in ("E2xK_R1", "E2", "E2xK_RAW"):
        o = {}
        for tg in S.TGS:
            B = T[tg]["buckets"]
            pw = [b for b, r in B.items() if r["models"][m]["powered"]]
            pe = [b for b, r in B.items() if r["models"]["E2"]["powered"]]
            ii = [b for b in B if "ii_slope" in B[b]["models"][m]["weakness"]]
            o[tg] = {"powered": len(pw), "unpowered_buckets": [b for b in B if b not in pw],
                     "slope_weakness": ii, "slope_weakness_broad_holm":
                     [b for b in B if "ii_slope" in B[b]["models"][m]["weakness_broad_holm"]],
                     "bias_weakness": [b for b in B if "i_bias" in B[b]["models"][m]["weakness"]],
                     "powered_for_E2": len(pe),
                     "powered_for_E2_but_not_for_this_model": [b for b in pe if b not in pw]}
        o["passes"] = bool(not o["raw"]["slope_weakness"] and not o["ctl"]["slope_weakness"])
        out["models"][m] = o
    c = out["models"]["E2xK_R1"]
    few = [tg for tg in S.TGS if c[tg]["powered"] < C.MIN_POWERED]
    out["pass"] = c["passes"]
    out["uninformative"] = bool(out["models"]["E2"]["passes"] or few)
    out["uninformative_reasons"] = (["E2 x 1 also passes (C2)"] if out["models"]["E2"]["passes"] else []) + \
        [f"fewer than {C.MIN_POWERED} powered buckets on {tg} (C6)" for tg in few]
    return out


def main():
    name, workers, exdir, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    assert name in ("V1", "V2")
    assert np.__version__ == "1.26.4", f"numpy {np.__version__}: the frozen bootstrap draws need numpy 1.26.4"
    assert S.md5("scripts/sim/p2_score.py") == P2_SCORE_MD5, "p2_score.py changed since A4"
    commit = C.guard(sys.argv) if name == "V2" else None
    assert mp.get_start_method() == "fork"                    # the workers inherit patch()
    t0 = time.time()
    patch()
    f2, days, meta, sv, note, recs = S.load("V1", workers, exdir) if name == "V1" else load_v2(workers, exdir)
    y, cells = f2["params"]["E2"]["y"], f2["cells"][TEST_KEY]
    assert abs(cells["ctl"]["SQ-cal"]["Y"] / y - C.K_R1) < 1e-12 and abs(cells["raw"]["SQ-cal"]["Y"] / y - C.K_RAW) < 1e-12
    n = len(days)
    idx = np.random.default_rng(S.SEED).integers(0, n, (S.NB, n))
    Cb = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
    res = S.analyse(f2, days, meta, recs, np.ones(n, bool), Cb, name)
    strip_intervals(res)
    out = {"set": name, "note": "confirmation, scored once" if name == "V2" else "check on seen data, not a test",
           "commit": commit, "days": days, "causal_sv": {d: list(sv[d]) for d in days}, "causal_sv_source": note,
           "models_added": NEW, "f2_md5": S.F2_MD5, "numpy_version": np.__version__, "rules": __doc__.split("usage:")[0],
           "code_md5": {p: S.md5(p) for p in (*S.FROZEN_CODE, S.DRIVER, "scripts/sim/p2_score.py",
                                              "scripts/sim/a5_common.py", "scripts/sim/a5_p2_extract.py",
                                              "scripts/sim/a5_p2_score.py")},
           "test": test(res), "analysis": res,
           "counts_by_day": {r["day"]: r["counts"] for r in recs},
           "share_spread1_by_day": {r["day"]: r["share_spread1"] for r in recs}, "secs": round(time.time() - t0, 1)}
    with open(outp, "w") as fh:
        json.dump(out, fh, allow_nan=False)
    print("wrote", outp, S.md5(outp), out["secs"], "s")       # no result is printed


if __name__ == "__main__":
    main()
