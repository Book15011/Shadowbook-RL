"""Pillar 3, amendment 5.33 C1: who carries the weight under each candidate estimand, and a cluster-robust SE of
the refit amplitude. April-May calibration table only (the primary table built by p3_calib.py).

Estimands (as in p3_estimand.py): (i) floored noise weight wN; (ii) account-balanced, wN / W_master * W / M;
(iii) account-balanced within the institutional regime; (i) within the institutional regime.
Per estimand: weighted p10 / p50 / p90 of Q (BTC), Q / V_D and duration (s); weight shares on Q >= 1 and >= 5 BTC,
on the institutional regime, and on masters with at most 3 metaorders. Refit amplitude lambda = sum(w x y) /
sum(w x^2) (WLS through the origin; x = E2's unscaled prediction), with SEs clustered as in p3_estimand.py
(G = coordinated-account clusters, p3_calib's union-find, taken from p3_estimand.clusters; H = days): one-way CV1
by cluster and by day, two-way CV1 (V_G + V_H - V_GH, max fallback), and the delete-one-cluster jackknife (CV3,
centred at lambda). Account-balancing is by master, as the estimand is defined.
Optional 4th argument (v3, user 2026-12-10 third review): the p3_inst_v2.py npz; its `inst` replaces the table's.
Usage: p3_estimand_sizes.py <meta_cal.npz> <p3_estimand.py> <out.json> [inst_v2.npz]
"""
import hashlib
import json
import sys

import numpy as np

npz, est_py, outp = sys.argv[1], sys.argv[2], sys.argv[3]
inst_npz = sys.argv[4] if len(sys.argv) > 4 else None
import importlib.util                                               # noqa: E402
_spec = importlib.util.spec_from_file_location("p3_estimand", est_py)
EST = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EST)
z = np.load(npz, allow_pickle=False)
k = z["keep"].astype(bool)
Q, V, wN, m, d = z["Q"][k], z["V"][k], z["wN"][k], z["master"][k], z["day"][k]
inst_all = np.load(inst_npz)["inst"] if inst_npz else z["inst"]
assert inst_all.shape == z["inst"].shape
y, x, inst = z["y"][k], z["pred_E2"][k], inst_all[k].astype(bool)
dur = (z["t1"][k] - z["t0"][k]).astype(float) / 1000.0          # t in ms
gcl = EST.clusters(np.nonzero(k)[0], z["master"], z["t0"], z["t1"])[k]   # coordinated-account clusters


def bal(mask):
    mm, ww = m[mask], wN[mask]
    u, inv = np.unique(mm, return_inverse=True)
    return ww / np.bincount(inv, ww)[inv] * ww.sum() / len(u)


def wq(v, w, qs=(0.1, 0.5, 0.9)):
    o = np.argsort(v, kind="stable")
    cw = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(cw, q), len(v) - 1)]) for q in qs]


def vclu(score, g):
    u, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, score)
    G = len(u)
    return G / (G - 1) * float((s ** 2).sum())


out = {"definition": __doc__, "inputs_md5": {npz.split("/")[-1]: hashlib.md5(open(npz, "rb").read()).hexdigest(),
                                             "p3_estimand_sizes.py": hashlib.md5(open(__file__, "rb").read()).hexdigest(),
                                             "p3_estimand.py": hashlib.md5(open(est_py, "rb").read()).hexdigest()}}
if inst_npz:
    out["inputs_md5"][inst_npz.split("/")[-1]] = hashlib.md5(open(inst_npz, "rb").read()).hexdigest()
all_ = np.ones(k.sum(), bool)
for name, mask, w in (("i_current", all_, wN), ("ii_account_balanced", all_, bal(all_)),
                      ("iii_account_balanced_institutional", inst, bal(inst)),
                      ("i_current_institutional", inst, wN[inst])):
    q, v, du, mm, dd, gg = Q[mask], V[mask], dur[mask], m[mask], d[mask], gcl[mask]
    X, Y = x[mask], y[mask]
    _, inv, cnt = np.unique(mm, return_inverse=True, return_counts=True)
    A = float((w * X * X).sum())
    lam = float((w * X * Y).sum()) / A
    e = w * X * (Y - lam * X) / A                                   # influence of each metaorder on lambda
    vg, vh = vclu(e, gg), vclu(e, dd)
    pair = np.unique(np.stack([gg, dd], 1), axis=0, return_inverse=True)[1].ravel()
    vgh = vclu(e, pair)
    v2 = max(vg + vh - vgh, vg, vh)
    u, inv2 = np.unique(gg, return_inverse=True)
    Bg, Ag = np.bincount(inv2, w * X * Y), np.bincount(inv2, w * X * X)
    lj = (Bg.sum() - Bg) / (A - Ag)
    G = len(u)
    se3 = float(np.sqrt((G - 1) / G * ((lj - lam) ** 2).sum()))     # CV3, centred at lambda
    H = len(np.unique(dd))
    out[name] = {
        "n": int(mask.sum()), "masters": int(len(np.unique(mm))), "clusters": G, "days": H,
        "Q_btc_p10_50_90": wq(q, w), "Q_over_VD_p10_50_90": wq(q / v, w), "duration_s_p10_50_90": wq(du, w),
        "weight_share_Q_ge_1btc": float(w[q >= 1].sum() / w.sum()),
        "weight_share_Q_ge_5btc": float(w[q >= 5].sum() / w.sum()),
        "weight_share_institutional": float(w[inst[mask]].sum() / w.sum()),
        "weight_share_masters_le_3_metaorders": float(w[cnt[inv] <= 3].sum() / w.sum()),
        "lambda_E2": lam, "se_cv1_cluster": float(np.sqrt(vg)), "se_cv1_day": float(np.sqrt(vh)),
        "se_cv1_two_way": float(np.sqrt(v2)), "se_cv3_cluster_jackknife": se3,
        "ci95_cv3": [lam - 1.96 * se3, lam + 1.96 * se3],
        "ci95_two_way_t": [lam - 2.0 * float(np.sqrt(v2)), lam + 2.0 * float(np.sqrt(v2))],  # t(59) ~ 2.00
    }
with open(outp, "w") as fh:
    json.dump(out, fh, indent=1, allow_nan=False)
print(json.dumps({k_: {a: b for a, b in v_.items() if a.startswith(("lambda", "se_", "Q_btc"))}
                  for k_, v_ in out.items() if isinstance(v_, dict) and "n" in v_}, indent=0))
