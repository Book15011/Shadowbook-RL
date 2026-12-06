"""T8 analysis A (REPORT ONLY; existing replay dataset, FIT days, no new simulation): where does the predictive
power come from -- market information or our own order state?

Feature groups (27 features of benchmarks/t8_predict.py):
  MARKET (20): qi1, qi5, qi2, qi3, micro_dev, ofi_10, ofi_50, ofi_300, spread_ticks, rv60, flow5, flow60, ret_10,
               ret_50, ret_300, secs_since_trade, log_opp_depth5, log_own_depth5, taker_ours_5s, taker_opp_5s
               (the last four are book / tape quantities scaled by what is left of our order);
  ORDER (7):   q_ahead_rel, own_rel, since_place_s, short_rem, short_q, time_left, cover.
Models fitted on FIT-a, scored on FIT-b: ridge / logistic (standardised) and LightGBM (t8_predict settings), on
MARKET only, ORDER only and ALL. Targets: fill within 10 / 20 / 40 s (catch-ups), forced sweep > 5% under
CONST3's action (catch-ups, deadlines), adverse move > 3.5 bps within 5 / 10 / 30 s (with positive counts), and
the cost of crossing now at a catch-up (Spearman). Also: sweep AUC by time-left tercile.

usage: python -I benchmarks/t8_ablation.py
"""
import json
import os
import sys

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t8_predict as P  # noqa: E402

OUT = "results/t8_ablation.json"
ORDER = ["q_ahead_rel", "own_rel", "since_place_s", "short_rem", "short_q", "time_left", "cover"]
GROUPS = {"market": [f for f in P.ALL_FEATS if f not in ORDER], "order": ORDER, "all": list(P.ALL_FEATS)}


def _X(rows, cols):
    ix = [P.ALL_FEATS.index(c) for c in cols]
    return np.array([r["x"] for r in rows], dtype=float)[:, ix]


def _model(fam, kind):
    return P._family("ridge" if fam == "linear" else "lgbm", kind)


def _auc(y, p):
    return P._auc(y, p)


def clf_task(tr, te, lab):
    ytr = np.array([lab(r) for r in tr]).astype(int)
    yte = np.array([lab(r) for r in te]).astype(int)
    out = {"positives_fitb": int(yte.sum()), "n_fitb": len(yte)}
    for g, cols in GROUPS.items():
        for fam in ("linear", "lgbm"):
            if ytr.min() == ytr.max():
                out[f"{g}|{fam}"] = None
                continue
            m = _model(fam, "clf").fit(_X(tr, cols), ytr)
            out[f"{g}|{fam}"] = _auc(yte, m.predict_proba(_X(te, cols))[:, 1])
    return out


def main():
    from scipy.stats import spearmanr
    const = P._const3()
    A, B = P._load("fita"), P._load("fitb")
    ra = [r for e in A for r in e["rows"]]
    rb = [r for e in B for r in e["rows"]]
    cu_a, cu_b = [r for r in ra if r["event"] == "catchup"], [r for r in rb if r["event"] == "catchup"]
    dl_a, dl_b = [r for r in ra if r["event"] == "deadline"], [r for r in rb if r["event"] == "deadline"]
    rep = {"groups": GROUPS, "const3": const, "fill": {}, "sweep": {}, "adv": {}, "cost_cross_now": {},
           "sweep_by_time_left": {}}
    for a, k in P.FILL_K.items():
        rep["fill"][f"{k // 10}s"] = clf_task(cu_a, cu_b, lambda r, a=a: r["fill"][str(a)])
    rep["sweep"]["catchup"] = clf_task(cu_a, cu_b, lambda r: r["sweep"][const["catchup"]])
    rep["sweep"]["deadline"] = clf_task(dl_a, dl_b, lambda r: r["sweep"][const["deadline"]])
    for h in P.ADV_H:
        ta = [r for r in ra if r["adv"][str(h)] is not None]
        tb = [r for r in rb if r["adv"][str(h)] is not None]
        rep["adv"][f"{h // 10}s"] = clf_task(ta, tb, lambda r, h=h: r["adv"][str(h)])
    y = np.array([r["cost"][0] for r in cu_b])
    for g, cols in GROUPS.items():
        for fam in ("linear", "lgbm"):
            m = _model(fam, "reg").fit(_X(cu_a, cols), np.array([r["cost"][0] for r in cu_a]))
            rep["cost_cross_now"][f"{g}|{fam}"] = float(spearmanr(m.predict(_X(cu_b, cols)), y)[0])
    ti = P.ALL_FEATS.index("time_left")
    edges = np.quantile([r["x"][ti] for r in cu_a], [1 / 3, 2 / 3])
    m = _model("linear", "clf").fit(_X(cu_a, GROUPS["all"]), np.array([r["sweep"][const["catchup"]] for r in cu_a]).astype(int))
    p = m.predict_proba(_X(cu_b, GROUPS["all"]))[:, 1]
    for k, name in enumerate(("late (little time left)", "middle", "early (much time left)")):
        mask = np.array([int(np.searchsorted(edges, r["x"][ti])) == k for r in cu_b])
        yy = np.array([r["sweep"][const["catchup"]] for r in cu_b])[mask]
        rep["sweep_by_time_left"][name] = {"n": int(mask.sum()), "base_rate": float(yy.mean()) if mask.any() else None,
                                           "auc_all_linear": _auc(yy, p[mask])}
    rep["sweep_by_time_left"]["edges_time_left"] = edges.round(3).tolist()
    with open(OUT, "w") as fo:
        json.dump(rep, fo, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
