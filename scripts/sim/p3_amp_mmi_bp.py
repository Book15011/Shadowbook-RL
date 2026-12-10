"""Pillar 3: the amplitude MMI (E2-amplitude units) in bp of execution cost for the benchmark orders (user review
2026-12-10, item B5). Reads only the F2 FIT-a extracts (2025-02-01..04-30; calibration data frozen in F2).

E2 average cost of a parent order executed over the 300-s episode: (2/3) Y sigma_D sqrt(Q / V_D) 1e4 bp, with
Y = 1.396 (F2 frozen E2) and the env's frozen causal sigma_D / V_D (results/t20_impact_calib.json, frozen_params.causal_sv,
which includes the January history; v2, independent review 2026-12-10). An amplitude deviation of a (E2 units)
changes that cost by a times it. Reported per parent size over FIT-a days (p10 / p50 / p90).
usage: p3_amp_mmi_bp.py <f2_extract_dir> <repo_root> <out_json>
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

FITA = ("2025-02-01", "2025-04-30")
SIZES = (5.0, 20.0, 50.0)
E2_Y = 1.396
AMPS = {"amplitude_MMI_0.25": 0.25, "stratum_amplitude_MDE_K3_0.52": 0.52, "full_sample_amplitude_MDE_K3_0.27": 0.27}


def main(d, root, outp):
    with open(os.path.join(root, "results/t20_impact_calib.json")) as fh:
        CSV = json.load(fh)["frozen_params"]["causal_sv"]
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "day_*.pkl"))):
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        assert r["day"] <= "2025-05-31"
        recs.append((r["day"], r["sigma_d"], r["v_d"]))
    rows = {q: [] for q in SIZES}
    nd = 0
    for k, _, _ in recs:
        if not (FITA[0] <= k <= FITA[1]):
            continue
        if k not in CSV:
            continue
        sc, vc = float(CSV[k][0]), float(CSV[k][1])
        nd += 1
        for q in SIZES:
            rows[q].append((2.0 / 3.0) * E2_Y * sc * np.sqrt(q / vc) * 1e4)
    out = {"definition": __doc__.split("usage")[0].strip(), "fit_a_days": nd, "by_parent_btc": {}}
    for q in SIZES:
        c = np.array(rows[q])
        out["by_parent_btc"][str(int(q))] = {
            "E2_cost_bps_p10_p50_p90": [float(v) for v in np.percentile(c, [10, 50, 90])],
            **{k: [float(v) for v in a * np.percentile(c, [10, 50, 90])] for k, a in AMPS.items()}}
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["by_parent_btc"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
