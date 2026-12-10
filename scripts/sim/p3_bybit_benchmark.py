"""Pillar 3 representativeness (user request 2026-12-09, item 6): the Bybit benchmark regime that the simulator is
built for, in the same normalised units as the Hyperliquid metaorders. Reads only the F2 FIT-a extracts
(2025-02-01..04-30, calibration data already frozen in F2); no V1 / V2 data.

Benchmark order set: parent orders of 5, 20 and 50 BTC (the Pillar 1 / agent parent sizes) executed over one env
episode (3,000 ticks = 300 s), started at every gap-free 5-min bucket of every FIT-a day. Per order:
  Q / V_D        with the env's frozen causal V_D (results/t20_impact_calib.json, frozen_params.causal_sv; v2,
                 2026-12-10: v1 recomputed it from the extracts alone, which dropped 2025-02-01 and changed 02-02 and
                 02-03 because the January history was missing)
  duration       300 s
  participation  Q / (Q + tape volume in the bucket)
  Q / depth      Q over the one-side 20-level depth (depth5m) at the bucket start (Bybit tick 0.1 USD)
usage: p3_bybit_benchmark.py <f2_extract_dir> <repo_root> <out_npz>
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

FITA = ("2025-02-01", "2025-04-30")
SIZES = (5.0, 20.0, 50.0)


def main(d, root, outp):
    with open(os.path.join(root, "results/t20_impact_calib.json")) as fh:
        CSV = json.load(fh)["frozen_params"]["causal_sv"]
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "day_*.pkl"))):
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        assert r["day"] <= "2025-05-31"
        recs.append(r)
    rows = {"qv": [], "eta": [], "qdep": [], "size": [], "day": []}
    for r in recs:
        if not (FITA[0] <= r["day"] <= FITA[1]):
            continue
        assert r["day"] in CSV, ("FIT-a day missing from the frozen causal_sv", r["day"])
        vc = float(CSV[r["day"]][1])
        U = r["A"]["5m"]
        ok = ~U["gap"].astype(bool)
        for q in SIZES:
            rows["qv"].append(np.full(ok.sum(), q / vc))
            rows["eta"].append(q / (q + U["G"][ok]))
            rows["qdep"].append(q / np.maximum(U["depth5m"][ok], 1e-6))
            rows["size"].append(np.full(ok.sum(), q))
            rows["day"].append(np.full(ok.sum(), r["day"]))
    out = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez_compressed(outp, **out)
    for k in ("qv", "eta", "qdep"):
        print(k, np.percentile(out[k], [5, 25, 50, 75, 95]))
    print("n", len(out["qv"]), "days", len(np.unique(out["day"])))


if __name__ == "__main__":
    main(*sys.argv[1:4])
