"""A-10 (user, 2026-12-11; fixed before V1): organise Pillar 2 weaknesses by economic mechanism for the A4 report.
Weakness entries are not independent problems: bucket dimensions overlap (a size bucket and its size x vol cells
share units), the two targets share flow, and horizons share events. So the report counts unique powered
combinations and flags the findings that are most defensible, rather than counting entries.

Mechanism of each weakness entry (exactly one; by rule and bucket family):
  uncertainty_calibration  rule (iii) intervals, any family
  size_scaling             rule (ii) slope, any family; rules (i) / (iv) in size, part, size_x_part, btc; D1's P2-A
                           participation profile D_p (A-4: size and participation scaling)
  amplitude                rules (i) / (iv) in the 'all' bucket; the pooled DerSimonian-Laird mean
  state_sensitivity        rules (i) / (iv) in vol, depth, spread, size_x_vol, size_x_depth, size_x_spread
  persistence              D1 verdicts 'weakness': P2-B Dbar per size bucket and pooled; P2-A D_scale (1 vs 5 min)
  mechanical_execution     Pillar 1, P2-C and P2-E (filled from their own outputs; none here)
A combination = (model, study x horizon, target, bucket). Per mechanism x model the summary reports: entries; unique
combinations; unique (study x horizon, bucket) collapsed over targets; horizons affected; the sign split (bias < 0 =
the model over-predicts); the median relative bias; and the PRIORITY subset, where all of these hold:
  (a) survives the broad Holm family (A-7);
  (b) the same model, study x horizon, bucket, rule and bias sign on both targets (R-raw and R-ctl);
  (c) present in V1-random as well as V1-all;
  (d) recurs across related conditions: P2-B at two or more of the five horizons, or P2-A at both 1 and 5 minutes
      (same model, bucket, rule and sign);
  (a), (c) and (d) must hold on BOTH targets, not only on the entry's own.
Candidates only (E2, E3, E2x0.5, E2x1.5), as the section-11 rules; baselines' D1 verdicts stay in the P2 output. D1
entries (D_p under size_scaling_d1, Dbar and D_scale under persistence) have no Holm family: priority = weakness with
the same sign on both targets, in V1-all and V1-random. P2-A's D1 uses E2's shape, so its entries are E2's.
Economic significance is already part of every rule.
usage: a4_weakness_summary.py <p2_score json> <out json>
"""
import json
import sys
from collections import defaultdict

import numpy as np

FAM_MECH = {"size": "size_scaling", "part": "size_scaling", "size_x_part": "size_scaling", "btc": "size_scaling",
            "all": "amplitude", "pooled": "amplitude",
            "vol": "state_sensitivity", "depth": "state_sensitivity", "spread": "state_sensitivity",
            "size_x_vol": "state_sensitivity", "size_x_depth": "state_sensitivity",
            "size_x_spread": "state_sensitivity"}
MECHS = ("amplitude", "size_scaling", "size_scaling_d1", "state_sensitivity", "persistence",
         "uncertainty_calibration", "mechanical_execution")
CANDIDATES = ("E2", "E3", "E2x0.5", "E2x1.5")


def mechanism(w):
    if w["rule"] == "iii_intervals":
        return "uncertainty_calibration"
    if w["rule"] == "ii_slope":
        return "size_scaling"
    return FAM_MECH[w["bucket"].split(":")[0]]


def sign(w):
    b = w["bias"][0] if isinstance(w["bias"], list) else None
    return 0 if b is None else int(np.sign(b))


def study_h(key):
    return key.split("_", 1)


def summarise(res):
    A, Rn = res["analyses"]["ALL"], res["analyses"]["RANDOM"]
    rnd = {(w["key"], w["target"], w["bucket"], w["model"], w["rule"], sign(w)) for w in Rn["weaknesses"]}
    allset = {(w["key"], w["target"], w["bucket"], w["model"], w["rule"], sign(w)) for w in A["weaknesses"]}
    # recurrence across horizons: (study, bucket, model, rule, sign, target) -> horizons
    hz = defaultdict(set)
    for w in A["weaknesses"]:
        st, h = study_h(w["key"])
        hz[(st, w["bucket"], w["model"], w["rule"], sign(w), w["target"])].add(h)
    out = {m: {} for m in MECHS}
    rows = defaultdict(list)

    def own(w):
        """(a), (c), (d) on one entry's own target."""
        st_, _ = study_h(w["key"])
        return bool(w["survives_broad_holm"]
                    and (w["key"], w["target"], w["bucket"], w["model"], w["rule"], sign(w)) in rnd
                    and len(hz[(st_, w["bucket"], w["model"], w["rule"], sign(w), w["target"])]) >= 2)

    ok_own = {(w["key"], w["target"], w["bucket"], w["model"], w["rule"], sign(w)): own(w) for w in A["weaknesses"]}
    for w in A["weaknesses"]:
        assert w["model"] in CANDIDATES
        st, h = study_h(w["key"])
        s_ = sign(w)
        other = "ctl" if w["target"] == "raw" else "raw"
        both = (w["key"], other, w["bucket"], w["model"], w["rule"], s_) in allset
        in_rnd = (w["key"], w["target"], w["bucket"], w["model"], w["rule"], s_) in rnd
        nh = len(hz[(st, w["bucket"], w["model"], w["rule"], s_, w["target"])])
        pri = bool(ok_own[(w["key"], w["target"], w["bucket"], w["model"], w["rule"], s_)]
                   and ok_own.get((w["key"], other, w["bucket"], w["model"], w["rule"], s_), False))
        rel = None
        b = w["bias"][0] if isinstance(w["bias"], list) else None
        if b is not None and w["bucket"] != "pooled:DL_mu":
            q = A["keys"][w["key"]]["targets"][w["target"]]["buckets"][w["bucket"]]["models"][w["model"]]
            rel = q["rel_bias"][0]
        rows[(mechanism(w), w["model"])].append({**w, "both_targets": both, "in_random": in_rnd,
                                                  "n_horizons": nh, "priority": pri, "rel_bias": rel})
    for (mech, model), L in rows.items():
        combos = {(x["key"], x["target"], x["bucket"]) for x in L}
        collapsed = {(x["key"], x["bucket"]) for x in L}
        pri = [x for x in L if x["priority"]]
        rels = [x["rel_bias"] for x in L if x["rel_bias"] is not None]
        out[mech][model] = {
            "entries": len(L), "unique_combinations": len(combos), "unique_over_targets": len(collapsed),
            "horizons": sorted({x["key"] for x in L}),
            "over_prediction_share": round(float(np.mean([sign(x) < 0 for x in L])), 4),
            "median_rel_bias": None if not rels else round(float(np.median(rels)), 4),
            "priority_entries": len(pri),
            "priority_unique_over_targets": len({(x["key"], x["bucket"]) for x in pri}),
            "priority_examples": sorted({(x["key"], x["bucket"], x["rule"]) for x in pri})[:25]}
    # D1: entries keyed (mechanism, model) -> {(study, group): {target: (sign in V1-all, sign in V1-random or None)}}
    d1 = defaultdict(lambda: defaultdict(dict))

    def sg(v, f):
        return int(np.sign(v[f][0])) if v["verdict"] == "weakness" else None

    for tg in ("raw", "ctl"):
        for grp, g in A["d1"]["B"][tg].items():
            for m, v in g["models"].items():
                if m in CANDIDATES and sg(v, "Dbar") is not None:
                    d1[("persistence", m)][("B", grp)][tg] = (sg(v, "Dbar"),
                                                             sg(Rn["d1"]["B"][tg][grp]["models"][m], "Dbar"))
        for kk, g in A["d1"]["A"][tg].items():
            if kk.startswith("A_"):
                for grp, v in g["participation"].items():
                    if sg(v, "D_p") is not None:
                        d1[("size_scaling_d1", "E2")][(kk, grp)][tg] = (
                            sg(v, "D_p"), sg(Rn["d1"]["A"][tg][kk]["participation"][grp], "D_p"))
            elif kk == "D_scale_1m_minus_5m" and sg(g, "D") is not None:
                d1[("persistence", "E2")][("A", kk)][tg] = (sg(g, "D"), sg(Rn["d1"]["A"][tg][kk], "D"))
    for (mech, m), E in d1.items():
        pri = sorted(k for k, t in E.items() if len(t) == 2 and len({x for v in t.values() for x in v}) == 1)
        out[mech][m] = {"entries": sum(len(t) for t in E.values()), "unique_over_targets": len(E),
                        "priority_unique_over_targets": len(pri), "priority_examples": pri[:25]}
    out["mechanical_execution"] = {"note": "filled from Pillar 1, P2-C and P2-E outputs"}
    return out


def main():
    res = json.load(open(sys.argv[1]))
    out = {"source": sys.argv[1], "rules": __doc__.split("usage:")[0], "by_mechanism": summarise(res)}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    for mech, d in out["by_mechanism"].items():
        if mech == "mechanical_execution":
            continue
        for m, v in d.items():
            print(f"{mech:24s} {m:8s} entries {v['entries']:5d} unique(over targets) {v['unique_over_targets']:4d} "
                  f"priority {v['priority_unique_over_targets']:4d}")


if __name__ == "__main__":
    main()
