"""T8 stage 2 diagnosis (REPORT ONLY; the pre-registered gate result stands). Why did ML action selection lose to
CONST3 although the predictors score well? Uses the existing replay dataset (FIT-a / FIT-b days, no new
simulation, no tune / val / test data). Anything promising found here must be pre-registered and tested on
fresh tune episodes before it counts.

A. Oracle: per decision, the best action in hindsight (an upper bound, inflated by noise: it picks the luckiest
   outcome); plus the distribution of how much the best alternative beats CONST3.
B. Override accuracy: cost models fitted on FIT-a, applied on FIT-b; when they override CONST3, how often the
   override is right, the mean saving when right, the mean loss when wrong, by predicted-edge size.
C. Conditions: terciles (edges from FIT-a) of volatility, size vs level, queue imbalance, OFI, time left,
   shortfall, opposite depth; per bucket and event, the mean cost of each action vs CONST3 on FIT-a and FIT-b,
   and whether a better action is confirmed on both.
D. Selective intervention (choices made on FIT-a only, scored on FIT-b):
   D1 cost models overriding only if the predicted saving exceeds tau (tau chosen by day-grouped 5-fold
      cross-fit on FIT-a);
   D2 classifier rule at catch-ups: cross now if P(sweep when waiting 60 s) > s and P(fill within 40 s) < f;
      at deadlines: cross if P(sweep when waiting more) > s (s, f chosen on cross-fitted FIT-a predictions);
   D3 bucket rule: in each confirmed bucket of C (better on FIT-a), switch to its best FIT-a action.

usage: python -I benchmarks/t8_diagnose.py
"""
import json
import os
import sys

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t7_learn as L  # noqa: E402
import t8_predict as P  # noqa: E402
from src.agents.event_executor import ACTIONS  # noqa: E402

OUT = "results/t8_diagnose.json"
EVS = ("catchup", "deadline")
COND = ["rv60", "own_rel", "qi1", "ofi_10", "time_left", "short_rem", "log_opp_depth5"]
TAUS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)


def _per_order(eps, picks):
    """picks: {(seed, j): cost of the chosen action}; per-order saving (> 0 = cheaper than CONST3)."""
    s = {e["seed"]: 0.0 for e in eps}
    for (seed, _j), c in picks.items():
        s[seed] -= c
    v = np.array([s[e["seed"]] for e in eps])
    return v, [e["day"] for e in eps]


def _summ(eps, picks):
    v, days = _per_order(eps, picks)
    return {"saving": float(v.mean()), "se": L._cluster_se(v, days)}


def _folds(rows, k=5, seed=1):
    days = sorted({r["day"] for r in rows})
    rng = np.random.default_rng(seed)
    f = {d: i % k for i, d in enumerate(rng.permutation(days))}
    return [f[r["day"]] for r in rows]


def oracle(eps, rows):
    picks = {(r["seed"], r["j"]): min(r["cost"]) for r in rows}
    best_alt = np.array([min(c for a, c in enumerate(r["cost"]) if a != P._const3()[r["event"]]) for r in rows])
    return {"hindsight_oracle": _summ(eps, picks),
            "share_alt_better_by": {str(x): float((best_alt < -x).mean()) for x in (0, 0.5, 1, 2, 5)},
            "share_alt_worse_by": {str(x): float((best_alt > x).mean()) for x in (0, 0.5, 1, 2, 5)}}


def override_accuracy(ra, rb, const):
    out = {}
    for fam in ("ridge", "lgbm", "xgb"):
        rec = {}
        for ev in EVS:
            rows = [r for r in rb if r["event"] == ev]
            Pm = P._fit_cost(ra, fam, ev, const)(rows)
            ch = Pm.argmin(1)
            ov = [(r, c, -Pm[i, c]) for i, (r, c) in enumerate(zip(rows, ch)) if c != const[ev]]
            costs = np.array([r["cost"][c] for r, c, _ in ov])
            pred = np.array([p for *_, p in ov])
            line = {"decisions": len(rows), "overrides": len(ov), "override_share": len(ov) / max(1, len(rows))}
            if len(ov):
                right = costs < 0
                line.update(right_share=float(right.mean()),
                            mean_saving_when_right=float(-costs[right].mean()) if right.any() else None,
                            mean_loss_when_wrong=float(costs[~right].mean()) if (~right).any() else None,
                            mean_predicted_saving=float(pred.mean()), mean_realised_saving=float(-costs.mean()))
                q = np.quantile(pred, [0.5, 0.9])
                for lab, m in (("pred_edge_top50%", pred >= q[0]), ("pred_edge_top10%", pred >= q[1])):
                    line[lab] = {"n": int(m.sum()), "realised_saving": float(-costs[m].mean()),
                                 "right_share": float((costs[m] < 0).mean())}
            rec[ev] = line
        out[fam] = rec
    return out


def conditions(ra, rb, const):
    out = {}
    for feat in COND:
        ix = P.ALL_FEATS.index(feat)
        edges = np.quantile([r["x"][ix] for r in ra], [1 / 3, 2 / 3])
        b = lambda r: int(np.searchsorted(edges, r["x"][ix]))  # noqa: E731
        res = {}
        for ev in EVS:
            for k in range(3):
                ga = [r for r in ra if r["event"] == ev and b(r) == k]
                gb = [r for r in rb if r["event"] == ev and b(r) == k]
                if len(ga) < 30 or len(gb) < 20:
                    continue
                ma, mb = np.mean([r["cost"] for r in ga], 0), np.mean([r["cost"] for r in gb], 0)
                best = int(ma.argmin())
                res[f"{ev}|t{k}"] = {"n": [len(ga), len(gb)], "mean_cost_fita": ma.round(3).tolist(),
                                     "mean_cost_fitb": mb.round(3).tolist(), "best_fita": best,
                                     "confirmed": bool(best != const[ev] and ma[best] < 0 and mb[best] < 0),
                                     "fitb_saving_if_switch": float(-mb[best])}
        out[feat] = {"edges": edges.round(4).tolist(), "buckets": res}
    return out


def selective_cost(ra, rb, eps_b, const):
    out = {}
    for fam in ("ridge", "lgbm", "xgb"):
        # tau by day-grouped cross-fit on FIT-a
        fa = _folds(ra)
        cf = {}
        for f in range(5):
            tr = [r for r, g in zip(ra, fa) if g != f]
            for ev in EVS:
                te = [r for r, g in zip(ra, fa) if g == f and r["event"] == ev]
                if te:
                    Pm = P._fit_cost(tr, fam, ev, const)(te)
                    for r, p in zip(te, Pm):
                        cf[(r["seed"], r["j"])] = (r, p)
        eps_a = {}
        for r in ra:
            eps_a.setdefault(r["seed"], r["day"])
        eps_a_list = [{"seed": s, "day": d} for s, d in eps_a.items()]

        def apply(pairs, tau):
            picks = {}
            for key, (r, p) in pairs.items():
                c = int(p.argmin())
                if c != const[r["event"]] and -p[c] > tau:
                    picks[key] = r["cost"][c]
            return picks
        scores = {tau: float(_per_order(eps_a_list, apply(cf, tau))[0].mean()) for tau in TAUS}
        tau = max(TAUS, key=lambda t: (scores[t], t))
        pb = {}
        for ev in EVS:
            rows = [r for r in rb if r["event"] == ev]
            Pm = P._fit_cost(ra, fam, ev, const)(rows)
            for r, p in zip(rows, Pm):
                pb[(r["seed"], r["j"])] = (r, p)
        picks = apply(pb, tau)
        out[fam] = {"fita_crossfit_by_tau": scores, "tau": tau, "fitb": _summ(eps_b, picks),
                    "fitb_override_share": len(picks) / max(1, len(rb))}
    return out


def selective_classifier(ra, rb, eps_b, const):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def clf():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    cu_a = [r for r in ra if r["event"] == "catchup"]
    cu_b = [r for r in rb if r["event"] == "catchup"]
    dl_a = [r for r in ra if r["event"] == "deadline"]
    dl_b = [r for r in rb if r["event"] == "deadline"]
    base_cu, base_dl = const["catchup"], const["deadline"]

    def probs(train, test, lab):
        y = np.array([lab(r) for r in train]).astype(int)
        if y.min() == y.max():
            return np.full(len(test), float(y[0]))
        m = clf().fit(P._X(train, "ridge"), y)
        return m.predict_proba(P._X(test, "ridge"))[:, 1]

    def crossfit(rows, lab):
        g = _folds(rows)
        p = np.zeros(len(rows))
        for f in range(5):
            tr = [r for r, k in zip(rows, g) if k != f]
            te_i = [i for i, k in enumerate(g) if k == f]
            if te_i:
                p[te_i] = probs(tr, [rows[i] for i in te_i], lab)
        return p
    sweep_cu = lambda r: r["sweep"][base_cu]  # noqa: E731
    fill40 = lambda r: r["fill"]["3"]  # noqa: E731
    sweep_dl = lambda r: r["sweep"][base_dl]  # noqa: E731
    pa_s, pa_f, pa_d = crossfit(cu_a, sweep_cu), crossfit(cu_a, fill40), crossfit(dl_a, sweep_dl)
    S, F = (0.1, 0.2, 0.3, 0.5, 0.7), (0.3, 0.5, 0.7, 1.01)
    eps_a = [{"seed": s, "day": d} for s, d in {r["seed"]: r["day"] for r in ra}.items()]

    def picks_for(cu, ps, pf, dl, pd, s_cu, f_cu, s_dl):
        out = {}
        for r, a, b in zip(cu, ps, pf):
            if a > s_cu and b < f_cu:
                out[(r["seed"], r["j"])] = r["cost"][0]
        for r, d in zip(dl, pd):
            if d > s_dl:
                out[(r["seed"], r["j"])] = r["cost"][0]
        return out
    best, best_v = None, -1e9
    for s_cu in S:
        for f_cu in F:
            for s_dl in S + (1.01,):
                v = _per_order(eps_a, picks_for(cu_a, pa_s, pa_f, dl_a, pa_d, s_cu, f_cu, s_dl))[0].mean()
                if v > best_v + 1e-12:
                    best, best_v = (s_cu, f_cu, s_dl), v
    pb_s, pb_f, pb_d = probs(cu_a, cu_b, sweep_cu), probs(cu_a, cu_b, fill40), probs(dl_a, dl_b, sweep_dl)
    picks = picks_for(cu_b, pb_s, pb_f, dl_b, pb_d, *best)
    return {"thresholds_s_cu_f_cu_s_dl": best, "fita_crossfit_saving": float(best_v),
            "fitb": _summ(eps_b, picks), "fitb_interventions": len(picks),
            "fitb_intervention_right_share": float(np.mean([c < 0 for c in picks.values()])) if picks else None}


def bucket_rule(cond, rb, eps_b, const):
    rules = []
    for feat, d in cond.items():
        ix = P.ALL_FEATS.index(feat)
        for key, v in d["buckets"].items():
            ev, k = key.split("|")
            if v["best_fita"] != const[ev] and v["mean_cost_fita"][v["best_fita"]] < 0:
                rules.append((feat, ix, d["edges"], ev, int(k[1]), v["best_fita"], v["mean_cost_fita"][v["best_fita"]]))
    rules.sort(key=lambda x: x[-1])
    picks = {}
    for r in rb:
        for feat, ix, edges, ev, k, a, _m in rules:          # strongest FIT-a rule first
            if r["event"] == ev and int(np.searchsorted(edges, r["x"][ix])) == k:
                picks[(r["seed"], r["j"])] = r["cost"][a]
                break
    return {"rules_from_fita": [(f, ev, k, a, round(m, 3)) for f, _i, _e, ev, k, a, m in rules],
            "fitb": _summ(eps_b, picks), "fitb_switches": len(picks)}


def main():
    const = P._const3()
    A, B = P._load("fita"), P._load("fitb")
    ra = [r for e in A for r in e["rows"]]
    rb = [r for e in B for r in e["rows"]]
    rep = {"const3": const}
    rep["A_oracle"] = {"fita": oracle(A, ra), "fitb": oracle(B, rb)}
    rep["B_override_accuracy_fitb"] = override_accuracy(ra, rb, const)
    rep["C_conditions"] = conditions(ra, rb, const)
    rep["D1_selective_cost"] = selective_cost(ra, rb, B, const)
    rep["D2_selective_classifier"] = selective_classifier(ra, rb, B, const)
    rep["D3_bucket_rule"] = bucket_rule(rep["C_conditions"], rb, B, const)
    with open(OUT, "w") as fo:
        json.dump(rep, fo, indent=1)
    print(json.dumps({k: rep[k] for k in ("A_oracle", "B_override_accuracy_fitb", "D1_selective_cost",
                                           "D2_selective_classifier", "D3_bucket_rule")}, indent=1))
    conf = {f: {k: v for k, v in d["buckets"].items() if v["confirmed"]} for f, d in rep["C_conditions"].items()}
    print("C confirmed buckets:", json.dumps({f: v for f, v in conf.items() if v}, indent=1))


if __name__ == "__main__":
    main()
