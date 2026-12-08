"""Causal market-state inputs for the impact model (T20; docs/IMPACT_AUDIT.md section 5).

One definition, used both by the calibration (benchmarks/t20_impact_calib.py, FIT-a fit / FIT-b check) and by
the simulator (src/envs/market_impact.py, E3 and the participation term), so the two cannot drift apart.

Everything at snapshot k uses information up to snapshot k-1 / tape interval k-1 only (causal):
  depth5m[k]   mean one-side 20-level depth over snapshots [k-3000, k) (every 10th), BTC
  vol60[k]     rms of overlapping 1 s log-mid returns over the previous 600 snapshots, bps per sqrt(s)
  gross5m[k]   tape volume (both sides) in intervals [k-3000, k-1], BTC
  taker[k]     tape volume in interval k itself, (ts[k-1], ts[k]] -- the market's volume DURING step k, used
               only for the participation term's denominator at that step (it is the volume that trades
               alongside our step-k fills, not a forecast input)
  hour[k]      UTC hour of snapshot k

Causal day-level sigma_D / V_D: `causal_sv(date, daystats)` = root-mean-square sigma and mean V over the up to
3 most recent usable days (sigma > 0, V > 0) strictly before `date` within 7 calendar days, else the most recent
usable earlier day within 30 days (else an error).
"""
from __future__ import annotations

import math
from datetime import date as _date

import numpy as np

W5M = 3000          # snapshots in 5 minutes
W60 = 600
NEUTRAL_START = W5M   # the simulator's multiplier is 1 before the 5-minute windows are full (calibration: s0 >= W5M)


def _csum(x):
    return np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])


def tape_per_interval(ts_ms: np.ndarray, trade_ts_01ms: np.ndarray, trade_size: np.ndarray) -> np.ndarray:
    """Volume per snapshot interval k = (ts[k-1], ts[k]] -- the env's trade->interval rule."""
    n = len(ts_ms)
    k = np.searchsorted(np.asarray(ts_ms, dtype=np.int64) * 10, trade_ts_01ms, side="left")
    ok = (k >= 1) & (k < n)
    return np.bincount(k[ok], np.asarray(trade_size, dtype=float)[ok], minlength=n)


def day_state(ts_ms, mid, bid_sizes, ask_sizes, vol_per_interval) -> dict[str, np.ndarray]:
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    n = len(ts_ms)
    idx = np.arange(n)
    # depth: one-side mean of the two sides' 20-level depth, sampled every 10th snapshot
    d = (np.asarray(bid_sizes, dtype=float).sum(1) + np.asarray(ask_sizes, dtype=float).sum(1)) / 2.0
    samp = np.zeros(n)
    samp[::10] = d[::10]
    cnt = np.zeros(n)
    cnt[::10] = 1.0
    cs_d, cs_c = _csum(samp), _csum(cnt)
    lo = np.maximum(idx - W5M, 0)
    nd = cs_c[idx] - cs_c[lo]
    depth5m = np.where(nd > 0, (cs_d[idx] - cs_d[lo]) / np.maximum(nd, 1), d)      # k = 0: its own (first) value
    # 60 s volatility
    lm = np.log(np.asarray(mid, dtype=float))
    r1 = np.zeros(n)
    r1[10:] = (lm[10:] - lm[:-10]) * 1e4
    cs_r2 = _csum(r1 ** 2)
    lo6 = np.maximum(idx - W60, 10)
    c6 = np.maximum(idx - lo6, 1)
    vol60 = np.sqrt(np.maximum(cs_r2[idx] - cs_r2[lo6], 0) / c6)
    # volume
    v = np.asarray(vol_per_interval, dtype=float)
    cs_v = _csum(v)
    gross5m = cs_v[idx] - cs_v[lo]                                                  # intervals [k-3000, k-1]
    hour = ((ts_ms // 3_600_000) % 24).astype(np.int8)
    return {"depth5m": depth5m, "vol60": vol60, "gross5m": gross5m, "taker": v, "hour": hour}


def causal_sv(day: str, daystats: dict[str, tuple[float, float]], n_days: int = 3, window: int = 7):
    """(sigma_c, v_c, n_used) from strictly earlier days. daystats: date -> (sigma_D, V_D)."""
    d0 = _date.fromisoformat(day)
    prior = sorted((k for k in daystats if k < day and daystats[k][0] > 0 and daystats[k][1] > 0), reverse=True)
    prior = [k for k in prior if (d0 - _date.fromisoformat(k)).days <= 30]
    if not prior:
        raise ValueError(f"no usable day within 30 days before {day} for the causal sigma / V")
    near = [k for k in prior if (d0 - _date.fromisoformat(k)).days <= window][:n_days]
    use = near if near else prior[:1]
    s = math.sqrt(float(np.mean([daystats[k][0] ** 2 for k in use])))
    v = float(np.mean([daystats[k][1] for k in use]))
    return s, v, len(use)


def transient_level_factor(share: float, half_life_s: float, bucket_s: float = 300.0, n: int = 3000) -> float:
    """E3 level match (review 2). y is fitted to the price response over a 5-minute bucket, by which time much of
    the transient part has decayed, but the simulator applies the full k at once. Returns the simulator's
    end-of-bucket level for flow spread evenly over the bucket, relative to k * sqrt(X) (the level model's own
    recursion; homogeneous in X), so y_sim = y_fit / factor matches the fitted 5-minute level. An approximation:
    real flow within a bucket is not uniform."""
    if share <= 0:
        return 1.0
    f = 0.5 ** (bucket_s / n / half_life_s)
    tr = qd = 0.0
    q = 1.0 / n
    for i in range(n):
        if i:
            tr *= f
            qd *= f
        tr += math.sqrt(qd + q) - math.sqrt(qd)
        qd += q
    return (1.0 - share) + share * tr * f


def state_z(st: dict, k, ref: dict) -> np.ndarray:
    """The multiplier's standardised inputs at snapshot(s) k: log ratios to fixed FIT-a reference values."""
    return np.stack([np.log(np.maximum(st["depth5m"][k], 1e-6) / ref["depth5m"]),
                     np.log(np.maximum(st["vol60"][k], 1e-3) / ref["vol60"]),
                     np.log(np.maximum(st["gross5m"][k], 1e-3) / ref["gross5m"]),
                     np.log(np.asarray(ref["tod"])[st["hour"][k]])], -1)


Z_NAMES = ("log_depth5m", "log_vol60", "log_gross5m", "log_tod_volume")


def multiplier(z: np.ndarray, coef, norm: float, lo: float, hi: float) -> np.ndarray:
    """m = clip(1 + z . coef, lo, hi) / norm  (norm makes the FIT-a flow-weighted mean exactly 1)."""
    return np.clip(1.0 + np.asarray(z) @ np.asarray(coef, dtype=float), lo, hi) / norm


__all__ = ["day_state", "tape_per_interval", "causal_sv", "transient_level_factor", "state_z", "multiplier",
           "Z_NAMES", "W5M", "NEUTRAL_START"]
