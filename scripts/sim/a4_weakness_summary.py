"""A-10 (user, 2026-12-11; fixed before V1): organise Pillar 2 weaknesses by economic mechanism for the A4 report.
Weakness entries are not independent problems: bucket dimensions overlap (a size bucket and its size x vol cells
share units), the two targets share flow, and horizons share events. So the report counts unique powered
combinations and flags the findings that are most defensible, rather than counting entries.

Mechanism of each weakness entry (exactly one; by rule and bucket family):
  uncertainty_calibration  rule (iii) intervals, any family
  size_scaling             rule (ii) slope, any family; rules (i) / (iv) in size, part, size_x_part, btc
  amplitude                rules (i) / (iv) in the 'all' bucket; the pooled DerSimonian-Laird mean
  state_sensitivity        rules (i) / (iv) in vol, depth, spread, size_x_vol, size_x_depth, size_x_spread
  persistence              D1 verdicts 'weakness' (P2-B Dbar per size bucket and pooled; P2-A D_p and D_scale)
  mechanical_execution     Pillar 1, P2-C and P2-E (filled from their own outputs; none here)
A combination = (model, study x horizon, target, bucket). Per mechanism x model the summary reports: entries; unique
combinations; unique (study x horizon, bucket) collapsed over targets; horizons affected; the sign split (bias < 0 =
the model over-predicts); the median relative bias; and the PRIORITY subset, where all of these hold:
  (a) survives the broad Holm family (A-7);
  (b) the same model, study x horizon, bucket, rule and bias sign on both targets (R-raw and R-ctl);
  (c) present in V1-random as well as V1-all;
  (d) recurs across related conditions: P2-B at two or more of the five horizons, or P2-A at both 1 and 5 minutes
      (same model, bucket, rule and sign).
Persistence entries come from D1 and use (b)-(c) only. Economic significance is already part of every rule.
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
MECHS = ("amplitude", "size_scaling", "state_sensitivity", "persistence", "uncertainty_calibration",
         "mechanical_execution")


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
    for w in A["weaknesses"]:
        st, h = study_h(w["key"])
        s_ = sign(w)
        other = "ctl" if w["target"] == "raw" else "raw"
        both = (w["key"], other, w["bucket"], w["model"], w["rule"], s_) in allset
        in_rnd = (w["key"], w["target"], w["bucket"], w["model"], w["rule"], s_) in rnd
        nh = len(hz[(st, w["bucket"], w["model"], w["rule"], s_, w["target"])])
        recur = nh >= 2
        pri = bool(w["survives_broad_holm"] and both and in_rnd and recur)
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
    # persistence (D1): verdicts per model, with (b) both targets and (c) V1-random
    pers = defaultdict(list)
    for tg in ("raw", "ctl"):
        for grp, g in A["d1"]["B"][tg].items():
            for m, v in g["models"].items():
                if v["verdict"] == "weakness":
                    okr = Rn["d1"]["B"][tg][grp]["models"][m]["verdict"] == "weakness"
                    pers[m].append(("B", grp, tg, okr, v["Dbar"][0]))
        for kk, g in A["d1"]["A"][tg].items():
            if kk.startswith("A_"):
                for grp, v in g["participation"].items():
                    if v["verdict"] == "weakness":
                        okr = Rn["d1"]["A"][tg][kk]["participation"][grp]["verdict"] == "weakness"
                        pers["E2-shape"].append((kk, grp, tg, okr, v["D_p"][0]))
            elif kk == "D_scale_1m_minus_5m" and g["verdict"] == "weakness":
                okr = Rn["d1"]["A"][tg][kk]["verdict"] == "weakness"
                pers["E2-shape"].append(("A", kk, tg, okr, g["D"][0]))
    for m, L in pers.items():
        keyset = {(a, b) for a, b, _, _, _ in L}
        both = {k for k in keyset if sum(1 for a, b, t, _, _ in L if (a, b) == k) == 2}
        pri = {(a, b) for a, b, t, okr, _ in L if okr and (a, b) in both}
        out["persistence"][m] = {"entries": len(L), "unique_over_targets": len(keyset),
                                 "priority_unique_over_targets": len(pri), "priority_examples": sorted(pri)[:25]}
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
