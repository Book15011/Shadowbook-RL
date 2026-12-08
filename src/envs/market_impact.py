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

Step 2 extensions (T20; docs/IMPACT_AUDIT.md section 5; all opt-in, all require charge="integrated"):
* `sv: "causal"` -- sigma_D / V_D from earlier days only (src/envs/impact_state.causal_sv, frozen in the
  calibration file `calib`), instead of the same (future-containing) day. Set by the env.
* E3 "level" model (`state: true` and/or `transient_share` > 0; not with decay_half_life_s). The impact is a
  price LEVEL built from increments, so a changing market state never moves the price without our trading:
      k_t = y * sigma_D / sqrt(V_D) * m(state_t)        m: bounded, FIT-a mean 1 (impact_state.multiplier)
      on q counted at t:  P  += (1 - phi) k_t [sqrt(Q + q) - sqrt(Q)],               Q  += q   (permanent)
                          Tr += phi k_t [sqrt(Qd + q) - sqrt(Qd)],                      Qd += q   (transient)
      Tr and Qd decay with `transient_half_life_s`; I(t) = P + Tr(t).
  The step's integral is arrival * [ (P + Tr) q + (1-phi) k_t G(Q, q) + phi k_t G(Qd, q) ],
  G(Q, q) = (2/3)[(Q+q)^1.5 - Q^1.5] - sqrt(Q) q. With m = 1 and phi = 0 this is exactly E2.
* Participation term (`participation`; P-weak / P-strong): a pure per-unit charge on TAKER fills (forced
  sweep included; maker fills exempt), no book shift:
      c(x) = a_bps * 1e-4 * arrival * (rho(x) / rho_ref)^beta,   rho(x) = (X0 + x) / (max(M, floor) + X0 + x)
  integrated over the step's taker quantity x in [0, q] (the current fill counts, and our own volume is in
  the denominator). X = our taker volume and M = the market's tape volume, both exponentially decayed with
  `half_life_s` (no hard window). M at a step includes the tape interval of that step.
* `depletion_coords: "historical"` -- depletion is recorded at the HISTORICAL price level (fill price minus
  the shift it was matched under), so the same historical liquidity stays depleted after the book shifts
  (with "absolute", the default, the shift carries the book past the depleted prices and depletion is inert).

Known limit: the env's precomputed observation features stay historical. That is fine for scripted
policies; RL trained under impact would need them recomputed on the impacted book.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

COUNT_MODES = ("all", "taker")
CHARGE_MODES = ("shift", "integrated")
SV_MODES = ("same_day", "causal")
DEPL_COORDS = ("absolute", "historical")
PART_KEYS = {"a_bps", "rho_ref", "beta", "half_life_s", "floor_btc"}
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class ImpactParams:
    y: float
    count: str = "all"
    depletion_half_life_s: float | None = None
    decay_half_life_s: float | None = None
    charge: str = "shift"
    sv: str = "same_day"
    calib: str | None = None
    state: bool = False
    transient_share: float = 0.0
    transient_half_life_s: float | None = None
    participation: tuple | None = None          # sorted (key, value) pairs; see PART_KEYS
    depletion_coords: str = "absolute"

    @property
    def level_model(self) -> bool:
        return self.state or self.transient_share > 0

    @property
    def part(self) -> dict | None:
        return dict(self.participation) if self.participation else None


def parse_impact(d) -> ImpactParams | None:
    """None / {} -> off. Raises on anything malformed (fail at construction, not mid-run)."""
    if not d:
        return None
    if isinstance(d, ImpactParams):
        return d
    unknown = set(d) - {"y", "count", "depletion_half_life_s", "decay_half_life_s", "charge", "sv", "calib", "state",
                        "transient_share", "transient_half_life_s", "participation", "depletion_coords"}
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
    sv = d.get("sv") or "same_day"
    if sv not in SV_MODES:
        raise ValueError(f"impact.sv must be one of {SV_MODES}, got {sv!r}")
    dc = d.get("depletion_coords") or "absolute"
    if dc not in DEPL_COORDS:
        raise ValueError(f"impact.depletion_coords must be one of {DEPL_COORDS}, got {dc!r}")
    state = d.get("state", False)
    if not isinstance(state, bool):
        raise ValueError(f"impact.state must be true / false, got {state!r}")
    share = d.get("transient_share", 0.0) or 0.0
    if not (num(share) and 0 <= share < 1):
        raise ValueError(f"impact.transient_share must be in [0, 1), got {share!r}")
    thl = d.get("transient_half_life_s")
    if share > 0 and not (num(thl) and thl > 0):
        raise ValueError("impact.transient_share > 0 needs transient_half_life_s > 0")
    part = d.get("participation")
    if part is not None:
        if not isinstance(part, dict) or set(part) != PART_KEYS:
            raise ValueError(f"impact.participation needs exactly the keys {sorted(PART_KEYS)}, got {part!r}")
        if not all(num(v) and v > 0 for v in part.values()):
            raise ValueError(f"impact.participation values must be numbers > 0, got {part!r}")
        part = tuple(sorted((k, float(v)) for k, v in part.items()))
    calib = d.get("calib")
    extended = sv == "causal" or state or share > 0 or part is not None or dc == "historical"
    if extended and charge != "integrated":
        raise ValueError("the Step 2 impact options (sv=causal, state, transient, participation, historical "
                         "depletion) require charge='integrated'")
    if (state or share > 0) and d.get("decay_half_life_s") is not None:
        raise ValueError("the E3 level model (state / transient) cannot be combined with decay_half_life_s")
    if (sv == "causal" or state) and not calib:
        raise ValueError("impact.sv='causal' and impact.state need impact.calib (the frozen calibration file)")
    if dc == "historical" and d.get("depletion_half_life_s") is None:
        raise ValueError("impact.depletion_coords='historical' needs depletion_half_life_s")
    return ImpactParams(float(y), count, d.get("depletion_half_life_s"), d.get("decay_half_life_s"), charge,
                        sv, calib, state, float(share), float(thl) if share > 0 else None, part, dc)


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
                 tick_size: float, ts0_ms: int, ctx: dict | None = None) -> None:
        """ctx (Step 2 options only): {"ts": int64 ms per episode tick, "mult": state multiplier per tick or
        None, "mkt_vol": market tape volume per tick interval or None}."""
        if v_d <= 0 or sigma_d < 0:
            raise ValueError(f"impact needs V_D > 0 and sigma_D >= 0, got {v_d}, {sigma_d}")
        self.p, self.sigma_d, self.v_d = params, float(sigma_d), float(v_d)
        self.side, self.arrival, self.tick = int(side), float(arrival), float(tick_size)
        self.q_eff, self.q_ts = 0.0, int(ts0_ms)
        self.k0 = self.p.y * self.sigma_d / math.sqrt(self.v_d)
        ctx = ctx or {}
        self._ts = np.asarray(ctx["ts"], dtype=np.int64) if "ts" in ctx else None
        self._mult = None if ctx.get("mult") is None else np.asarray(ctx["mult"], dtype=float)
        if params.state and (self._mult is None or self._ts is None):
            raise ValueError("impact.state needs the per-tick multiplier (ctx['mult'])")
        # E3 level-model state
        self.lv_p, self.lv_tr, self.lv_qd, self.lv_t = 0.0, 0.0, 0.0, int(ts0_ms)
        # participation: our decayed taker volume, and the market's decayed tape volume per tick
        self.pt = params.part
        self.px, self.px_t = 0.0, int(ts0_ms)
        self._mkt = None
        if self.pt is not None:
            if ctx.get("mkt_vol") is None or self._ts is None:
                raise ValueError("impact.participation needs the per-tick market volume (ctx['mkt_vol'])")
            v = np.asarray(ctx["mkt_vol"], dtype=float)
            m = np.zeros(len(v))
            acc = 0.0
            for i in range(len(v)):
                if i:
                    acc *= 0.5 ** ((self._ts[i] - self._ts[i - 1]) / 1000.0 / self.pt["half_life_s"])
                acc += v[i]
                m[i] = acc
            self._mkt = m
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

    def _idx(self, ts_ms: int) -> int:
        return max(0, int(np.searchsorted(self._ts, int(ts_ms), side="right")) - 1)

    def k_at(self, ts_ms: int) -> float:
        """E3: y sigma_D / sqrt(V_D) times the state multiplier at ts (1 without `state`)."""
        return self.k0 * (float(self._mult[self._idx(ts_ms)]) if self.p.state else 1.0)

    def _tr_at(self, ts_ms: int) -> tuple[float, float]:
        if self.p.transient_share <= 0 or self.lv_tr == 0.0 and self.lv_qd == 0.0:
            return self.lv_tr, self.lv_qd
        f = 0.5 ** (max(0, int(ts_ms) - self.lv_t) / 1000.0 / self.p.transient_half_life_s)
        return self.lv_tr * f, self.lv_qd * f

    def impact_frac(self, ts_ms: int) -> float:
        if self.p.level_model:
            return self.lv_p + self._tr_at(ts_ms)[0]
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
        embedded = self.side * self.shift_ticks(ts_ms) * self.tick * q
        if self.p.level_model:
            k, phi = self.k_at(ts_ms), self.p.transient_share
            tr0, qd0 = self._tr_at(ts_ms)
            qc = self.q_eff

            def g(a):
                return (2.0 / 3.0) * ((a + q) ** 1.5 - a ** 1.5) - math.sqrt(a) * q
            integral = self.arrival * ((self.lv_p + tr0) * q + (1 - phi) * k * g(qc) + phi * k * g(qd0))
            return integral - embedded, integral, embedded
        q0 = self._q_at(ts_ms)
        k = self.p.y * self.sigma_d / math.sqrt(self.v_d)
        integral = self.arrival * (2.0 / 3.0) * k * ((q0 + q) ** 1.5 - q0 ** 1.5)
        return integral - embedded, integral, embedded

    def _px_at(self, ts_ms: int) -> float:
        if self.px == 0.0:
            return 0.0
        return self.px * 0.5 ** (max(0, int(ts_ms) - self.px_t) / 1000.0 / self.pt["half_life_s"])

    def market_volume_at(self, ts_ms: int) -> float:
        return float(self._mkt[self._idx(ts_ms)])

    def participation_charge(self, fills: list[dict], ts_ms: int) -> float:
        """Participation term for the step's TAKER fills at ts (pure; call before on_fills). Price * qty units."""
        if self.pt is None:
            return 0.0
        q = sum(f["qty"] for f in fills if not f.get("is_maker"))
        if q <= 0:
            return 0.0
        pt = self.pt
        x0 = self._px_at(ts_ms)
        m = max(self.market_volume_at(ts_ms), pt["floor_btc"])
        x = 0.5 * q * (_GL_X + 1.0)                       # Gauss-Legendre nodes on [0, q]
        rho = (x0 + x) / (m + x0 + x)
        val = 0.5 * q * float(np.sum(_GL_W * (rho / pt["rho_ref"]) ** pt["beta"]))
        return pt["a_bps"] * 1e-4 * self.arrival * val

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
        s_fill = self.shift_ticks(ts_ms) if self.p.depletion_coords == "historical" else 0
        if self.pt is not None:
            taker = sum(f["qty"] for f in fills if not f.get("is_maker"))
            if taker > 0:
                self.px = self._px_at(ts_ms) + taker
                self.px_t = int(ts_ms)
        if counted > 0 and self.p.level_model:
            k, phi = self.k_at(ts_ms), self.p.transient_share
            tr0, qd0 = self._tr_at(ts_ms)
            qc = self.q_eff
            self.lv_p += (1 - phi) * k * (math.sqrt(qc + counted) - math.sqrt(qc))
            self.lv_tr = tr0 + phi * k * (math.sqrt(qd0 + counted) - math.sqrt(qd0))
            self.lv_qd = qd0 + counted
            self.lv_t = int(ts_ms)
            self.q_eff = qc + counted
            self.q_ts = int(ts_ms)
        elif counted > 0:
            self.q_eff = self._q_at(ts_ms) + counted
            self.q_ts = int(ts_ms)
        if self.p.depletion_half_life_s is not None:
            for f in fills:
                if f.get("is_maker"):
                    continue
                k = int(round(f["price"] / self.tick)) - s_fill      # s_fill = 0 for absolute coordinates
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
            hist = self.p.depletion_coords == "historical"
            if self.side == 1:
                ap, as_ = self._deplete(ap, as_, tick.ts, tick.ask_prices if hist else None)
            else:
                bp, bs = self._deplete(bp, bs, tick.ts, tick.bid_prices if hist else None)
        best_bid = float(bp[0]) if len(bp) else tick.best_bid + dpx
        best_ask = float(ap[0]) if len(ap) else tick.best_ask + dpx
        v = view_cls(ts=tick.ts, best_bid=best_bid, best_ask=best_ask, mid_price=tick.mid_price + dpx,
                     spread=best_ask - best_bid, bid_prices=bp, bid_sizes=bs, ask_prices=ap, ask_sizes=as_)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = (tick, v)
        return v

    def _deplete(self, prices: np.ndarray, sizes: np.ndarray, ts_ms: int, key_prices=None):
        """key_prices: the HISTORICAL (unshifted) prices of the same levels, for depletion_coords='historical'."""
        keys = np.rint(np.asarray(prices if key_prices is None else key_prices, dtype=float) / self.tick).astype(np.int64)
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


__all__ = ["ImpactParams", "MarketImpact", "parse_impact", "day_sigma", "COUNT_MODES", "CHARGE_MODES", "SV_MODES",
           "DEPL_COORDS"]
