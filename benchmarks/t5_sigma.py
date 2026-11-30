"""T5 helper: std of signed mid moves over 30 / 60 / 300 s on TRAIN days (same days and 10 s grid as
t4_moves.py). These fix the oracle signal's scale (sigma_h) before any tune episode is run.
usage: python -I t5_sigma.py <workers> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
HORIZONS_S = [30, 60, 300]
GRID_MS = 10_000


def one_day(day):
    from pathlib import Path
    from src.data.l2_numeric_format import read_day
    d = read_day(Path(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst"))
    ts = np.asarray(d["ts"], dtype=np.int64)
    lm = np.log(np.asarray(d["mid_price"], dtype=float))
    t0 = (ts[0] // GRID_MS + 1) * GRID_MS
    out = {}
    for h in HORIZONS_S:
        starts = np.arange(t0, ts[-1] - h * 1000, GRID_MS)
        i0 = np.searchsorted(ts, starts, side="right") - 1
        i1 = np.searchsorted(ts, starts + h * 1000, side="right") - 1
        m = (lm[i1] - lm[i0]) * 1e4
        out[h] = (float(m.sum()), float((m * m).sum()), int(m.size))
    return out


def main(workers, out):
    from src.data.split import load_split
    days = [d.isoformat() for d in load_split("train") if d.isoformat() <= "2025-05-31"][::3]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(one_day, days, chunksize=1)
    res = {"n_days": len(days), "first": days[0], "last": days[-1], "sigma_bps": {}}
    for h in HORIZONS_S:
        s = sum(r[h][0] for r in rows)
        ss = sum(r[h][1] for r in rows)
        n = sum(r[h][2] for r in rows)
        mean = s / n
        res["sigma_bps"][str(h)] = float(np.sqrt(ss / n - mean * mean))
        print(f"h={h}s: n={n} mean {mean:+.3f} bps, std {res['sigma_bps'][str(h)]:.3f} bps")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
