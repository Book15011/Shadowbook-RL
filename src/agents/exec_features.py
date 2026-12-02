"""Causal execution features at an L3 decision tick (T6 / T7; docs/REVIEW_PLAN.md).

Moved unchanged from benchmarks/t6_topup.py so the T7 learners use exactly the features T6 recorded.
Only env._ticks[: i + 1] (i = the current tick) and trailing series at i are read, plus our own order
state. Price-direction features are side-signed (> 0 = the market is moving against us).
"""
from __future__ import annotations

import numpy as np

from src.envs.lob_execution_env import TICK_SIZE

FEATS = ["qi1", "qi5", "micro_dev", "ofi_10", "ofi_50", "spread_ticks", "rv60", "flow5", "flow60",
         "ret_10", "ret_50", "ret_300", "q_ahead_rel", "own_rel", "since_place_s", "short_rem", "short_q",
         "time_left", "cover"]
# features that read our own order / schedule state rather than the market (excluded from tick-truncation checks)
STATE_FEATS = ("short_rem", "short_q", "q_ahead_rel", "own_rel", "since_place_s", "cover")


def _level_size(tick, price, side):
    """Visible size at our price on our side of the book (0 if not visible)."""
    prices, sizes = (tick.bid_prices, tick.bid_sizes) if side == 1 else (tick.ask_prices, tick.ask_sizes)
    m = np.abs(np.asarray(prices) - price) < 1e-6
    return float(np.asarray(sizes)[m].sum()) if m.any() else 0.0


def features(env, short, rem, t):
    """Feature vector (order of FEATS) for the env at its current tick; `t` = ticks since episode start."""
    T, i, s = env._ticks, env._tick_idx, env.side
    tk = T[i]
    qb, qa = float(tk.bid_sizes[0]), float(tk.ask_sizes[0])
    b5, a5 = float(np.sum(tk.bid_sizes[:5])), float(np.sum(tk.ask_sizes[:5]))
    pb, pa, mid = float(tk.best_bid), float(tk.best_ask), float(tk.mid_price)

    def ofi(w):
        lo = max(1, i - w + 1)
        tot, dep = 0.0, 0.0
        for k in range(lo, i + 1):
            p, c = T[k - 1], T[k]
            e = ((c.best_bid >= p.best_bid) * c.bid_sizes[0] - (c.best_bid <= p.best_bid) * p.bid_sizes[0]
                 - (c.best_ask <= p.best_ask) * c.ask_sizes[0] + (c.best_ask >= p.best_ask) * p.ask_sizes[0])
            tot += float(e)
            dep += (c.bid_sizes[0] + c.ask_sizes[0]) / 2.0
        return tot / max(dep / max(1, i + 1 - lo), 1e-12)

    def ret(w):
        p0 = T[max(0, i - w)].mid_price
        return (mid - p0) / p0 * 1e4

    f = {
        "qi1": s * (qb - qa) / max(qb + qa, 1e-12),
        "qi5": s * (b5 - a5) / max(b5 + a5, 1e-12),
        "micro_dev": s * ((pb * qa + pa * qb) / max(qb + qa, 1e-12) - mid) / TICK_SIZE,
        "ofi_10": s * ofi(10), "ofi_50": s * ofi(50),
        "spread_ticks": (pa - pb) / TICK_SIZE,
        "rv60": float(env._rv60s_series[i]) * 1e4,
        "flow5": s * float(env._flow5s_series[i]), "flow60": s * float(env._flow60s_series[i]),
        "ret_10": s * ret(10), "ret_50": s * ret(50), "ret_300": s * ret(300),
        "short_rem": short / rem, "short_q": short / env.qty_total,
        "time_left": (env.horizon_ticks - t) / env.horizon_ticks,
    }
    if env._resting is not None and env._resting_price is not None:
        lvl = _level_size(tk, env._resting_price, s)
        f["q_ahead_rel"] = float(env._resting.q_ahead) / max(lvl, 1e-9) if lvl > 0 else -1.0
        f["own_rel"] = float(env._resting.own_qty_remaining) / max(lvl, 1e-9) if lvl > 0 else -1.0
        f["since_place_s"] = ((i - env._resting_placed_tick_idx) / 10.0
                              if env._resting_placed_tick_idx is not None else -1.0)
        f["cover"] = float(env._resting.own_qty_remaining) / max(short, 1e-12)
    else:
        f["q_ahead_rel"] = f["own_rel"] = f["since_place_s"] = -1.0
        f["cover"] = 0.0
    return [float(f[k]) for k in FEATS]


__all__ = ["FEATS", "STATE_FEATS", "features"]
