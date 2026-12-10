"""Pillar 3, institutional regime v2 (user, 2026-12-10, third review: "fix the institutional-stratum volume
inconsistency now that (iii) is our main estimand"). The rule is unchanged (amendment 5.28, p3_calib.py v3):
  inst = keep & Q/V_D and participation within the Bybit benchmark's [p5, p95] & duration in [60, 1800] s.
Only the benchmark changes: p3_bybit_benchmark.py v2 uses the env's frozen causal V_D for every FIT-a day.
Checks that the v1 benchmark reproduces the stored flag exactly, then writes the v2 flag. April-May table only.
usage: p3_inst_v2.py <meta_cal npz> <benchmark_v1 npz> <benchmark_v2 npz> <out npz>
"""
import hashlib
import json
import sys

import numpy as np


def flag(z, bm):
    qv_lo, qv_hi = np.percentile(bm["qv"], [5, 95])
    et_lo, et_hi = np.percentile(bm["eta"], [5, 95])
    qv = z["Q"] / z["V"]
    eta, T = z["eta"], z["Tsec"]
    f = z["keep"] & (qv >= qv_lo) & (qv <= qv_hi) & (eta >= et_lo) & (eta <= et_hi) & (T >= 60) & (T <= 1800)
    return f, {"Q_over_VD": [float(qv_lo), float(qv_hi)], "participation": [float(et_lo), float(et_hi)],
               "duration_s": [60, 1800]}


def main(npz, b1, b2, outp):
    z = np.load(npz)
    f1, bd1 = flag(z, np.load(b1))
    assert np.array_equal(f1, z["inst"].astype(bool)), "v1 benchmark does not reproduce the stored inst flag"
    f2, bd2 = flag(z, np.load(b2))
    m = z["master"]
    add, rem = f2 & ~f1, f1 & ~f2
    rep = {"bounds_v1": bd1, "bounds_v2": bd2, "n_v1": int(f1.sum()), "n_v2": int(f2.sum()),
           "masters_v1": int(len(np.unique(m[f1]))), "masters_v2": int(len(np.unique(m[f2]))),
           "rows_added": int(add.sum()), "rows_removed": int(rem.sum()),
           "masters_added": int(len(np.setdiff1d(np.unique(m[f2]), np.unique(m[f1])))),
           "masters_removed": int(len(np.setdiff1d(np.unique(m[f1]), np.unique(m[f2])))),
           "removed_by_participation_lower_bound": int((rem & (z["eta"] < bd2["participation"][0])).sum()),
           "removed_by_QV_upper_bound": int((rem & (z["Q"] / z["V"] > bd2["Q_over_VD"][1])).sum()),
           "inputs_md5": {p.split("/")[-1]: hashlib.md5(open(p, "rb").read()).hexdigest() for p in (b1, b2, __file__)}}
    np.savez_compressed(outp, inst=f2, report=np.array(json.dumps(rep)))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
