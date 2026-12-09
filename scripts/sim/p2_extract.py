"""Pillar 2 unit extraction for one day: P2-A flow buckets and P2-B burst events, with every input the models and
the pressure control need. ONE definition, used at F2 (FIT days) and at A4 (V1 days); only the file paths differ.

Conventions (snapshot k = 100 ms; tape interval k = (ts[k-1], ts[k]], the env's rule):
P2-A bucket (prereg §5): intervals (s0, s0+B], s0 on the grid B, 2B, ... with s0 >= 3000; B = 600 (1 min) or
  3000 (5 min). N = signed taker flow, G = gross taker volume in the bucket, dm = (mid[s0+B] - mid[s0]) / mid[s0].
  State at s0 (impact_state.day_state: depth5m, vol60, gross5m, hour; information up to s0 - 1).
  Pressure at s0 (information up to ts[s0]): touch imbalance of the book at s0, signed flow in the previous 5 s
  (intervals s0-49..s0) and 60 s (s0-599..s0), gross volume in the previous 60 s.
P2-B event (T18 section E): a tape interval k with |net taker flow| > 5e-4 BTC; k >= 3000 (state windows full)
  and k + 3000 < n. Events below half the pre-event touch are kept with probability 0.05 (weight 20), as in T18.
  q = |net|, s = sign, ttyp = mean hit-side touch over snapshots k-601..k-2 (T18), touch = hit-side touch at k-1.
  dm_h = (mid[k+h] - mid[k-1]) / mid[k-1] for h = 0 (next snapshot), 10, 50, 600, 3000 snapshots.
  State at k (day_state), pressure at k-1: touch imbalance of the book at k-1, flow in intervals k-50..k-1 and
  k-600..k-1, gross volume in k-600..k-1.
Gap flag: a unit is flagged when its window, from 60 s before the start to the end of its longest horizon,
  contains a snapshot gap > 1 s (decided at F2; flagged units are excluded everywhere).
All responses are in bps and NOT sign-aligned here (alignment happens in scoring).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.l2_numeric_format import read_day  # noqa: E402
from src.envs import impact_state as IS  # noqa: E402
from src.envs.market_impact import day_sigma  # noqa: E402

HB = {"1m": 600, "5m": 3000}
EH = (0, 10, 50, 600, 3000)
EHN = ("0", "1s", "5s", "60s", "300s")
SMALL_KEEP = 0.05
GAP_MS = 1000
PRE = 600


def _cs(x):
    return np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])


def load_day(l2_path, tape_path):
    L = read_day(l2_path)
    with np.load(tape_path) as z:
        keep = z["rpi"] == 0
        tt, side, size = z["ts_01ms"][keep], z["side"][keep].astype(int), z["size"][keep].astype(float)
    return L, tt, side, size


def extract(L, tt, side, size, seed):
    ts = np.asarray(L["ts"], dtype=np.int64)
    mid = np.asarray(L["mid_price"], dtype=float)
    bs = np.asarray(L["bid_sizes"], dtype=float)
    as_ = np.asarray(L["ask_sizes"], dtype=float)
    n = len(ts)
    st = IS.day_state(ts, mid, bs, as_, IS.tape_per_interval(ts, tt, size))
    net = IS.tape_per_interval(ts, tt, size * side)
    cs, cg = _cs(net), _cs(st["taker"])
    b0, a0 = bs[:, 0], as_[:, 0]
    obi = (b0 - a0) / np.maximum(b0 + a0, 1e-9)
    gap = np.zeros(n)
    gap[1:] = np.diff(ts) > GAP_MS
    cgap = _cs(gap)

    def gapflag(lo, hi):          # any gap between snapshots lo..hi (a gap at j means ts[j] - ts[j-1] > 1 s)
        lo = np.maximum(lo, 1)
        return (cgap[hi + 1] - cgap[lo]) > 0

    out = {"sigma_d": day_sigma(ts, mid), "v_d": float(size.sum()), "n_snap": n,
           "n_gaps": int(gap.sum()), "max_gap_ms": int(np.max(np.diff(ts))) if n > 1 else 0, "A": {}}
    for name, B in HB.items():
        s0 = np.arange(IS.W5M, n - B - 1, B)
        out["A"][name] = {
            "N": cs[s0 + B + 1] - cs[s0 + 1], "G": cg[s0 + B + 1] - cg[s0 + 1],
            "dm": (mid[s0 + B] - mid[s0]) / mid[s0] * 1e4,
            "depth5m": st["depth5m"][s0], "vol60": st["vol60"][s0], "gross5m": st["gross5m"][s0],
            "hour": st["hour"][s0].astype(np.int8),
            "obi": obi[s0], "f5": cs[s0 + 1] - cs[s0 - 49], "f60": cs[s0 + 1] - cs[s0 - 599],
            "g60": cg[s0 + 1] - cg[s0 - 599], "gap": gapflag(s0 - PRE, s0 + B), "s0": s0.astype(np.int32)}
    # P2-B
    rng = np.random.default_rng(seed)
    k = np.where(np.abs(net) > 5e-4)[0]
    k = k[(k >= IS.W5M) & (k + EH[-1] < n)]
    s = np.sign(net[k]).astype(np.int8)
    q = np.abs(net[k])
    touch = np.where(s > 0, a0[k - 1], b0[k - 1])
    rel = q / np.maximum(touch, 1e-9)
    pick = (rel >= 0.5) | (rng.random(len(k)) < SMALL_KEEP)
    k, s, q, touch, rel = k[pick], s[pick], q[pick], touch[pick], rel[pick]
    cs_a0, cs_b0 = _cs(a0), _cs(b0)
    ttyp = np.where(s > 0, cs_a0[k - 1] - cs_a0[k - 601], cs_b0[k - 1] - cs_b0[k - 601]) / 600
    out["B"] = {
        "q": q, "s": s, "touch": touch, "ttyp": ttyp, "w": np.where(rel >= 0.5, 1.0, 1.0 / SMALL_KEEP),
        "dm": np.stack([(mid[k + h] - mid[k - 1]) / mid[k - 1] * 1e4 for h in EH], 1).astype(np.float32),
        "depth5m": st["depth5m"][k], "vol60": st["vol60"][k], "gross5m": st["gross5m"][k],
        "hour": st["hour"][k].astype(np.int8),
        "obi": obi[k - 1], "f5": cs[k] - cs[k - 50], "f60": cs[k] - cs[k - 600], "g60": cg[k] - cg[k - 600],
        "gap": gapflag(k - PRE, k + EH[-1]), "k": k.astype(np.int32)}
    return out


__all__ = ["load_day", "extract", "HB", "EH", "EHN"]
