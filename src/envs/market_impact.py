"""Our own market impact (docs/REVIEW_LOG.md R-013, docs/REVIEW_PLAN.md "Market impact").

The simulator replays history, so without this our orders never move the market. Opt-in via the
env's `impact` dict; with it off (None) nothing here is constructed and the env is unchanged.

Price impact (square-root law). After each step's fills,
    I = y * sigma_D * sqrt(Q_eff / V_D)        (fraction of price)
where sigma_D is the day's volatility (1-min mid returns scaled to a day), V_D the day's traded
volume, and Q_eff our counted traded quantity so far ("all" fills, or "taker" fills only),
optionally decaying with a half-life. The whole book -- every price and the mid -- is shifted
AGAINST us by S = side * round(I * arrival / tick) ticks. A resting order at price p is matched
against the historical book and tape at p - S, so when the price runs away our resting orders
fill less.

Depth depletion. Liquidity we take (taker fills) at an absolute price is removed from later views
of that price on that side and refills exponentially with a half-life. The mid stays the shifted
historical mid (depletion does not move it), so the two effects are not counted twice. If depletion
would empty a whole visible side, the view keeps the shifted, undepleted side instead (so the
forced sweep can never become a cheap exit at the mid).

Charging (`charge`). "shift" (default, the original behaviour): the impact a fill pays is only the shift
its price embeds. Every fill of one env step is matched on the book shifted by S(Q before the step), so a
step's own fills never pay for the impact they cause (T17: a lumpy or front-loaded schedule is undercharged).
"integrated" (E2): matching and fill prices are unchanged, and each step adds a synthetic accounting charge
so that the counted quantity of the step pays the square-root law's integral,
    integral = arrival * (2/3) * y * sigma_D / sqrt(V_D) * [(Q0 + q)^(3/2) - Q0^(3/2)],
    adjust   = integral - (side * S0 * tick) * q,
with Q0 the (decayed) counted quantity before the step, q the step's counted quantity and S0 the shift
the step's fills were matched under. Without decay the total charged (embedded shift + adjust) is then
(2/3) * y * sigma_D * Q^(3/2) / sqrt(V_D) * arrival for ANY subdivision of the fills. Fills that are not
counted (maker fills under count="taker") keep the shift they embed (no adjust). The env adds the adjust
to the implementation shortfall as `impact_adj_bps`, separately from the fill prices.

Known limit: the env's precomputed observation features stay historical. That is fine for scripted
policies; RL trained under impact would need them recomputed on the impacted book.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

COUNT_MODES = ("all", "taker")
CHARGE_MODES = ("shift", "integrated")


@dataclass(frozen=True)
class ImpactParams:
    y: float
    count: str = "all"
    depletion_half_life_s: float | None = None
    decay_half_life_s: float | None = None
    charge: str = "shift"


def parse_impact(d) -> ImpactParams | None:
    """None / {} -> off. Raises on anything malformed (fail at construction, not mid-run)."""
    if not d:
        return None
    if isinstance(d, ImpactParams):
        return d
    unknown = set(d) - {"y", "count", "depletion_half_life_s", "decay_half_life_s", "charge"}
    if unknown:
        raise ValueError(f"unknown impact keys: {sorted(unknown)}")

    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    y = d.get("y")
    if not (num(y) and y > 0):
        raise ValueError(f"impact.y must be a number > 0, got {y!r}")
    count = d.get("count", "all")
    if count not in COUNT_MODES:
        raise ValueError(f"impact.count must be one of {COUNT_MODES}, got {count!r}")
    for k in ("depletion_half_life_s", "decay_half_life_s"):
        v = d.get(k)
        if v is not None and not (num(v) and v > 0):
            raise ValueError(f"impact.{k} must be a number > 0 or null, got {v!r}")
    charge = d.get("charge") or "shift"
    if charge not in CHARGE_MODES:
        raise ValueError(f"impact.charge must be one of {CHARGE_MODES}, got {charge!r}")
    return ImpactParams(float(y), count, d.get("depletion_half_life_s"), d.get("decay_half_life_s"), charge)


def day_sigma(ts_ms: np.ndarray, mid: np.ndarray) -> float:
    """Daily volatility: std of 1-min log mid returns (last snapshot at or before each minute
    boundary) * sqrt(1440). Same definition as the calibration script."""
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    logmid = np.log(np.asarray(mid, dtype=float))
    t0 = (ts_ms[0] // 60_000 + 1) * 60_000
    edges = np.arange(t0, ts_ms[-1], 60_000)
    if len(edges) < 3:
        return 0.0
    i = np.searchsorted(ts_ms, edges, side="right") - 1
    return float(np.std(np.diff(logmid[i])) * math.sqrt(1440))


class MarketImpact:
    """Per-episode impact state. `tick_size` is the price grid; `side` +1 buy / -1 sell."""

    def __init__(self, params: ImpactParams, sigma_d: float, v_d: float, side: int, arrival: float,
                 tick_size: float, ts0_ms: int) -> None:
        if v_d <= 0 or sigma_d < 0:
            raise ValueError(f"impact needs V_D > 0 and sigma_D >= 0, got {v_d}, {sigma_d}")
        self.p, self.sigma_d, self.v_d = params, float(sigma_d), float(v_d)
        self.side, self.arrival, self.tick = int(side), float(arrival), float(tick_size)
        self.q_eff, self.q_ts = 0.0, int(ts0_ms)
        self.depl: dict[int, tuple[float, int]] = {}     # price key -> (amount at ts, ts)
        self.version = 0
        self._cache: dict = {}
        self.max_shift_ticks = 0

    # --- price impact ---------------------------------------------------------------------
    def _q_at(self, ts_ms: int) -> float:
        hl = self.p.decay_half_life_s
        if hl is None or self.q_eff == 0.0:
            return self.q_eff
        dt = max(0, int(ts_ms) - self.q_ts) / 1000.0
        return self.q_eff * 0.5 ** (dt / hl)

    def impact_frac(self, ts_ms: int) -> float:
        q = self._q_at(ts_ms)
        return self.p.y * self.sigma_d * math.sqrt(q / self.v_d) if q > 0 else 0.0

    def shift_ticks(self, ts_ms: int) -> int:
        """Signed shift in ticks: + moves prices up (a buyer's impact)."""
        return self.side * int(round(self.impact_frac(ts_ms) * self.arrival / self.tick))

    def _counted(self, fills: list[dict]) -> float:
        return sum(f["qty"] for f in fills if self.p.count == "all" or not f.get("is_maker"))

    def integrated_adjust(self, fills: list[dict], ts_ms: int) -> tuple[float, float, float]:
        """E2 accounting for fills matched under the CURRENT state at ts_ms (call before on_fills).
        Returns (adjust, integral, embedded) in price * qty units, + = against us. Pure: no state change."""
        q = self._counted(fills)
        if q <= 0:
            return 0.0, 0.0, 0.0
        q0 = self._q_at(ts_ms)
        k = self.p.y * self.sigma_d / math.sqrt(self.v_d)
        integral = self.arrival * (2.0 / 3.0) * k * ((q0 + q) ** 1.5 - q0 ** 1.5)
        embedded = self.side * self.shift_ticks(ts_ms) * self.tick * q
        return integral - embedded, integral, embedded

    # --- depletion ------------------------------------------------------------------------
    def _depl_at(self, key: int, ts_ms: int) -> float:
        amt, t = self.depl[key]
        hl = self.p.depletion_half_life_s
        return amt * 0.5 ** (max(0, int(ts_ms) - t) / 1000.0 / hl)

    # --- updates --------------------------------------------------------------------------
    def on_fills(self, fills: list[dict], ts_ms: int) -> None:
        """Apply one step's fills (executed at the tick with timestamp ts_ms)."""
        if not fills:
            return
        counted = self._counted(fills)
        if counted > 0:
            self.q_eff = self._q_at(ts_ms) + counted
            self.q_ts = int(ts_ms)
        if self.p.depletion_half_life_s is not None:
            for f in fills:
                if f.get("is_maker"):
                    continue
                k = int(round(f["price"] / self.tick))
                prev = self._depl_at(k, ts_ms) if k in self.depl else 0.0
                self.depl[k] = (prev + f["qty"], int(ts_ms))
        self.version += 1
        self._cache.clear()

    # --- the impacted book ----------------------------------------------------------------
    def view(self, tick, view_cls, shift: int | None = None):
        """`tick` as our orders see it now: shifted by S ticks, our taker side depleted."""
        s = self.shift_ticks(tick.ts) if shift is None else shift
        key = (id(tick), s, self.version)
        hit = self._cache.get(key)
        if hit is not None and hit[0] is tick:
            return hit[1]
        self.max_shift_ticks = max(self.max_shift_ticks, abs(s))
        dpx = s * self.tick
        bp = np.round(np.asarray(tick.bid_prices, dtype=float) + dpx, 1)
        ap = np.round(np.asarray(tick.ask_prices, dtype=float) + dpx, 1)
        bs = np.asarray(tick.bid_sizes, dtype=float)
        as_ = np.asarray(tick.ask_sizes, dtype=float)
        if self.p.depletion_half_life_s is not None and self.depl:
            if self.side == 1:
                ap, as_ = self._deplete(ap, as_, tick.ts)
            else:
                bp, bs = self._deplete(bp, bs, tick.ts)
        best_bid = float(bp[0]) if len(bp) else tick.best_bid + dpx
        best_ask = float(ap[0]) if len(ap) else tick.best_ask + dpx
        v = view_cls(ts=tick.ts, best_bid=best_bid, best_ask=best_ask, mid_price=tick.mid_price + dpx,
                     spread=best_ask - best_bid, bid_prices=bp, bid_sizes=bs, ask_prices=ap, ask_sizes=as_)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = (tick, v)
        return v

    def _deplete(self, prices: np.ndarray, sizes: np.ndarray, ts_ms: int):
        keys = np.rint(prices / self.tick).astype(np.int64)
        out = sizes.copy()
        hit = False
        for j, k in enumerate(keys):
            k = int(k)
            if k in self.depl:
                d = self._depl_at(k, ts_ms)
                if d > 1e-12:
                    out[j] = max(0.0, out[j] - d)
                    hit = True
        if not hit:
            return prices, sizes
        keep = out > 1e-12
        if not keep.any():          # never empty a whole side (see module docstring)
            return prices, sizes
        return prices[keep], out[keep]


__all__ = ["ImpactParams", "MarketImpact", "parse_impact", "day_sigma", "COUNT_MODES", "CHARGE_MODES"]
