"""T4 (docs/REVIEW_PLAN.md, next-step proposal): how big are BTCUSDT mid moves over 5/30/60/300 s?
Train days only (<= 2025-05-31, every 3rd day). Replaces the illustrative "4 bps" in D8 with data.

For each horizon h: |log mid return| over h, sampled on a 10 s grid (last snapshot at or before each
grid point). Reports mean / median / p75 / p90 |move| in bps, the share of moves larger than the
3.5 bps maker/taker fee gap, the perfect-oracle value 0.5 * E[(|m| - 3.5)+] (cross early only before an
adverse move bigger than the gap; adverse half the time), and the break-even hit rate
p* = 0.5 * (1 + 3.5 / E|m|) for a rule that crosses early on a direction call (D8's formula).
usage: python -I t4_moves.py <workers> <out.json>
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
HORIZONS_S = [5, 30, 60, 300]
GRID_MS = 10_000
GAP_BPS = 3.5


def one_day(day):
    from pathlib import Path
    from src.data.l2_numeric_format import read_day
    d = read_day(Path(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst"))
    ts = np.asarray(d["ts"], dtype=np.int64)
    lm = np.log(np.asarray(d["mid_price"], dtype=float))
    spread_bps = float(np.median((d["best_ask"] - d["best_bid"]) / d["mid_price"]) * 1e4) if "best_ask" in d else float("nan")
    out = {"day": day, "spread_bps": spread_bps}
    t0 = (ts[0] // GRID_MS + 1) * GRID_MS
    for h in HORIZONS_S:
        starts = np.arange(t0, ts[-1] - h * 1000, GRID_MS)
        i0 = np.searchsorted(ts, starts, side="right") - 1
        i1 = np.searchsorted(ts, starts + h * 1000, side="right") - 1
        out[h] = (np.abs(lm[i1] - lm[i0]) * 1e4).astype(np.float32).tolist()
    return out


def main(workers, out):
    from src.data.split import load_split
    days = [d.isoformat() for d in load_split("train") if d.isoformat() <= "2025-05-31"][::3]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(one_day, days, chunksize=1)
    res = {"n_days": len(days), "first": days[0], "last": days[-1],
           "median_spread_bps": float(np.nanmedian([r["spread_bps"] for r in rows])), "horizons": {}}
    print(f"T4 on {len(days)} train days ({days[0]} .. {days[-1]}), 10 s grid; "
          f"median spread {res['median_spread_bps']:.3f} bps; fee gap {GAP_BPS} bps")
    print(f"{'h':>5} {'n':>8} {'mean':>6} {'med':>6} {'p75':>6} {'p90':>6} {'>gap':>6} {'oracle':>7} {'p*':>6}"
          f" | day-mean range (min..max)")
    for h in HORIZONS_S:
        m = np.concatenate([np.asarray(r[h]) for r in rows])
        per_day = np.array([np.mean(r[h]) for r in rows])
        mean = float(m.mean())
        r = {"n": int(m.size), "mean": mean, "median": float(np.median(m)), "p75": float(np.percentile(m, 75)),
             "p90": float(np.percentile(m, 90)), "share_gt_gap": float((m > GAP_BPS).mean()),
             "oracle_value": float(0.5 * np.maximum(m - GAP_BPS, 0).mean()),
             "breakeven_p": float(0.5 * (1 + GAP_BPS / mean)),
             "day_mean_min": float(per_day.min()), "day_mean_max": float(per_day.max())}
        res["horizons"][h] = r
        print(f"{h:>4}s {r['n']:>8} {r['mean']:>6.2f} {r['median']:>6.2f} {r['p75']:>6.2f} {r['p90']:>6.2f} "
              f"{r['share_gt_gap']:>6.1%} {r['oracle_value']:>7.3f} {min(r['breakeven_p'], 9.99):>6.3f}"
              f" | {r['day_mean_min']:.2f}..{r['day_mean_max']:.2f}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
