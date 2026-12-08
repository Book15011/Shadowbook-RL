"""Part A (sim-v1): process one Bybit order-book archive day (ob200 from 2025-08-21, ob500 before) into
  1. the env's numeric top-20 day file (src/data/l2_numeric_format.write_day), and
  2. deep-book summaries at 1 s: cumulative depth within 1, 2, 5, 10, 25, 50, 100 bps of the mid per side, the
     number of levels and the farthest level's distance (bps).

Reconstruction follows scripts/collect_l2_bybit.py exactly (same L2Book / apply_diff from
src/data/l2_capture_daemon.py, same stale-skip and gap-reset rules, a row only when both sides exist). The only
difference is that the top 20 levels go straight to float64 arrays instead of through a JSON string; Python's
float -> json -> float round trip is exact, so the values are identical (checked against an existing ob500 day by
`--compare`).

Usage:
  ob_process.py process <zip> <date> <numeric_out.npzst> <depth_out.npz>
  ob_process.py compare <numeric_a.npzst> <numeric_b.npzst>
"""
from __future__ import annotations

import heapq
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.l2_capture_daemon import L2Book, apply_diff  # noqa: E402
from src.data.l2_numeric_format import ARRAY_ORDER, read_day, write_day  # noqa: E402

N = 20
BANDS_BPS = np.array([1, 2, 5, 10, 25, 50, 100], dtype=float)


def _depth(book: L2Book, mid: float):
    bp = np.fromiter(book.bids.keys(), float, len(book.bids))
    bq = np.fromiter(book.bids.values(), float, len(book.bids))
    ap = np.fromiter(book.asks.keys(), float, len(book.asks))
    aq = np.fromiter(book.asks.values(), float, len(book.asks))
    bd = (mid - bp) / mid * 1e4
    ad = (ap - mid) / mid * 1e4
    bc = np.array([bq[bd <= b].sum() for b in BANDS_BPS])
    ac = np.array([aq[ad <= b].sum() for b in BANDS_BPS])
    return bc, ac, len(bp), len(ap), float(bd.max()), float(ad.max())


def process(zip_path: str, day: str, out_num: str, out_depth: str) -> dict:
    t0 = time.time()
    book = L2Book()
    ts, bb, ba = [], [], []
    bpx, bsz, apx, asz = [], [], [], []
    d_ts, d_bc, d_ac, d_nb, d_na, d_fb, d_fa = [], [], [], [], [], [], []
    gaps = short = msgs = 0
    last_sec = None
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".data"))
        with zf.open(name) as raw_fh:
            for line in io.TextIOWrapper(raw_fh, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                data = obj.get("data", {})
                u = data.get("u")
                if u is None:
                    continue
                msgs += 1
                bids, asks = data.get("b", []), data.get("a", [])
                if obj.get("type") == "snapshot":
                    book.apply_snapshot({"bids": bids, "asks": asks}, seq=u)
                else:
                    if book.last_u is not None and u <= book.last_u:
                        continue
                    if book.last_u is not None and u > book.last_u + 1:
                        gaps += 1
                        book.apply_snapshot({"bids": [], "asks": []}, seq=u)
                    apply_diff(book, {"u": u, "bids": bids, "asks": asks})
                if not book.bids or not book.asks:
                    continue
                t = int(obj.get("ts", 0))
                topb = heapq.nlargest(N, book.bids.items(), key=lambda kv: kv[0])
                topa = heapq.nsmallest(N, book.asks.items(), key=lambda kv: kv[0])
                if len(topb) < N or len(topa) < N:
                    short += 1
                    topb = topb + [(np.nan, np.nan)] * (N - len(topb))
                    topa = topa + [(np.nan, np.nan)] * (N - len(topa))
                b0, a0 = topb[0][0], topa[0][0]
                ts.append(t)
                bb.append(b0)
                ba.append(a0)
                bpx.append([p for p, _ in topb]); bsz.append([q for _, q in topb])
                apx.append([p for p, _ in topa]); asz.append([q for _, q in topa])
                sec = t // 1000
                if sec != last_sec:
                    last_sec = sec
                    bc, ac, nb, na, fb, fa = _depth(book, (b0 + a0) / 2.0)
                    d_ts.append(t); d_bc.append(bc); d_ac.append(ac)
                    d_nb.append(nb); d_na.append(na); d_fb.append(fb); d_fa.append(fa)
    bb = np.array(bb, float); ba = np.array(ba, float)
    arrays = {"ts": np.array(ts, np.int64), "best_bid": bb, "best_ask": ba, "mid_price": (bb + ba) / 2.0,
              "spread": ba - bb, "bid_prices": np.array(bpx, float), "bid_sizes": np.array(bsz, float),
              "ask_prices": np.array(apx, float), "ask_sizes": np.array(asz, float)}
    write_day(arrays, out_num)
    Path(out_depth).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_depth, ts=np.array(d_ts, np.int64), bands_bps=BANDS_BPS, bid_cum=np.array(d_bc),
                        ask_cum=np.array(d_ac), bid_nlev=np.array(d_nb), ask_nlev=np.array(d_na),
                        bid_far_bps=np.array(d_fb), ask_far_bps=np.array(d_fa))
    info = {"day": day, "msgs": msgs, "rows": len(ts), "gaps": gaps, "rows_short_of_20": short,
            "secs": round(time.time() - t0, 1), "num_bytes": Path(out_num).stat().st_size,
            "depth_bytes": Path(out_depth).stat().st_size,
            "median_dt_ms": float(np.median(np.diff(arrays["ts"]))) if len(ts) > 1 else None,
            "far_bps_median": [float(np.median(d_fb)), float(np.median(d_fa))],
            "far_bps_p5": [float(np.percentile(d_fb, 5)), float(np.percentile(d_fa, 5))]}
    print(json.dumps(info), flush=True)
    return info


def compare(a: str, b: str) -> None:
    x, y = read_day(a), read_day(b)
    out = {}
    for k in ARRAY_ORDER:
        same_shape = x[k].shape == y[k].shape
        out[k] = {"shape": [list(x[k].shape), list(y[k].shape)],
                  "identical": bool(same_shape and np.array_equal(x[k], y[k], equal_nan=True))}
    print(json.dumps(out))


if __name__ == "__main__":
    if sys.argv[1] == "process":
        process(*sys.argv[2:6])
    else:
        compare(sys.argv[2], sys.argv[3])
