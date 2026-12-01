"""Scripted L3: the re-peg executor (docs/REVIEW_PLAN.md, "Leak fix and fill-aware resting").

After R-019 (the observation look-ahead leak) the only honest edge over TWAP found in this
simulator is on the fill side: TWAP rests one order at the touch per slice and leaves it
stranded when price moves away, then pays a taker top-up at the slice end. Re-pegging the
order to the new touch keeps it passive (val n=500: -0.28 +- 0.06 bps vs TWAP, maker share
59% vs 45%). This module turns that rule into an L3 that executes L2's schedule:

  * schedule  -- L2's cumulative target for the current window (env.l2_target_slice_ratio_override,
                 end-of-window convention); with no L2 present, the linear schedule;
  * rest      -- one passive order at the touch, sized (TWAP's size snapping) to the shortfall
                 against the next checkpoint's projected target;
  * re-peg    -- if that order is no longer at the touch, cancel-replace it at the new touch;
  * top-up    -- at each checkpoint (every c ticks), a MARKET order for the shortfall against
                 L2's target -- only if it is material (>= 10% of what is left and >= 0.01% of
                 the order). Smaller shortfalls stay passive: snapping them to the smallest
                 order size (20% of what is left) would pay taker fees on ~5% of the order for
                 nothing, and a MARKET order also cancels the resting order's queue place. c is set by L2's URGENCY: c(u) = 50 * 12**(1-u), rounded to a
                 multiple of 50 (600 ticks at u=0, ~150 at u=0.5, 50 at u=1) -- urgency is
                 "how long to wait for passive fills before taking";
  * the final tick takes whatever is left (the env's forced sweep would anyway).

Optional waiting before a top-up (T6, docs/REVIEW_PLAN.md "T6"; `topup_wait_ticks`, 0 = the rule above):
  * at a checkpoint with a material shortfall, do not cross; keep resting and re-pegging for
    `topup_wait_ticks`, with further checkpoint top-ups suppressed meanwhile;
  * at the deadline, cross what is still missing of the target AT THE EVENT (if material).
  200 ticks (20 s) = "W20", which beat the plain rule on tune and val (configs/system_v2.yaml).
Three decision hooks (T7 learning) default to the rules above: _wait_before_topup (ticks to wait at a
material checkpoint), _extend_wait (extra ticks at a deadline that is still short; at most once per
wait) and _hold_before_repeg (ticks to leave a stranded order before re-pegging; the hold ends early
if the order is back at the touch). With the defaults the executor is bit-identical to before.

It exposes RecurrentPPO's predict() signature so FrozenL3Wrapper can drive it as a frozen L3
(pass l3_vecnormalize_path=None). It reads the env it is bound to, not the observation.
"""
from __future__ import annotations

import numpy as np

from src.envs.lob_execution_env import (
    ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET, SIZE_FRACTIONS,
)

TOUCH_IDX = 5          # offset index 5 = at the touch in both the tick and the bps grid
MIN_TOPUP_FRAC_OF_REMAINING = 0.1   # below this a top-up would snap to 0 (SIZE_FRACTIONS start at 0.2)
MIN_TOPUP_FRAC_OF_ORDER = 1e-4      # float dust (e.g. float32 L2 actions) never triggers a taker order
WINDOW = 50            # L2 decision window (ticks); checkpoints are multiples of it


def checkpoint_ticks(urgency: float, window: int = WINDOW) -> int:
    """c(u) = window * 12**(1-u), rounded to a multiple of `window` (>= window)."""
    u = float(np.clip(urgency, 0.0, 1.0))
    return max(window, int(round(window * 12.0 ** (1.0 - u) / window)) * window)


def _size_idx(frac: float) -> int:
    return int(np.argmin(np.abs(np.asarray(SIZE_FRACTIONS) - frac)))


class RepegExecutor:
    def __init__(self, env, fixed_checkpoint_ticks: int | None = None, window: int = WINDOW,
                 topup_wait_ticks: int = 0) -> None:
        self.env = env
        self.fixed = fixed_checkpoint_ticks
        self.window = window
        self.topup_wait = int(topup_wait_ticks)
        if self.topup_wait < 0:
            raise ValueError("topup_wait_ticks must be >= 0")
        self.reset()

    def reset(self) -> None:
        self.n_repeg = self.n_topup = 0
        self.n_deferred = self.n_extended = self.n_held = 0
        self.deadline = self.tgt_ev = self.hold_until = None
        self._extended = False

    # --- decision hooks (T7 overrides these; the defaults are the scripted rules) -------------
    def _wait_before_topup(self, t: int, short: float, rem: float) -> int:
        """Ticks to wait at a checkpoint with a material shortfall (0 = cross now)."""
        return self.topup_wait

    def _extend_wait(self, t: int, short: float, rem: float) -> int:
        """Extra ticks to wait at a deadline that is still materially short (0 = cross now)."""
        return 0

    def _hold_before_repeg(self, t: int, short: float, rem: float) -> int:
        """Ticks to leave a stranded order in place before re-pegging (0 = re-peg now)."""
        return 0

    # --- schedule ------------------------------------------------------------------------
    def _window_end(self, t: int) -> int:
        return (t // self.window + 1) * self.window

    def _target_now(self, t: int) -> float:
        """L2's cumulative target for the window containing tick t (end-of-window convention)."""
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if e.l2_target_slice_ratio_override is not None:
            return float(np.clip(e.l2_target_slice_ratio_override, 0.0, 1.0))
        return min(1.0, self._window_end(t) / e.horizon_ticks)

    def _projected(self, t: int, at_tick: int) -> float:
        """Project L2's current pace (target / window end) to a later tick."""
        we = self._window_end(t)
        return min(1.0, self._target_now(t) * at_tick / we)

    def _c(self) -> int:
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        return self.fixed if self.fixed else checkpoint_ticks(e.l2_urgency, self.window)

    # --- policy --------------------------------------------------------------------------
    def act(self) -> np.ndarray:
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        t = e._tick_idx - e._episode_start
        q, rem = e.qty_total, e.qty_remaining
        if rem <= 1e-9:
            return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
        filled = q - rem
        c = self._c()
        last = (t + 1) >= e.horizon_ticks
        if last:
            return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, len(SIZE_FRACTIONS) - 1])
        thr = max(MIN_TOPUP_FRAC_OF_ORDER * q, MIN_TOPUP_FRAC_OF_REMAINING * rem)
        if self.deadline is not None and t >= self.deadline:     # a wait is over: cross what is missing
            short = self.tgt_ev * q - filled                     # of the target at the event
            if (t + 1) % c == 0:
                short = max(short, self._target_now(t) * q - filled)
            if short >= thr and not self._extended:
                extra = int(self._extend_wait(t, short, rem))
                if extra > 0:
                    self._extended = True
                    self.n_extended += 1
                    self.deadline = t + extra
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
            self.deadline, self._extended = None, False
            if short >= thr:
                self.n_topup += 1
                return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, _size_idx(min(1.0, short / rem))])
        if (t + 1) % c == 0:                                     # checkpoint: catch up to L2
            short = self._target_now(t) * q - filled
            if short >= thr:
                if self.deadline is not None:                    # a wait is running: no top-up
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
                wait = int(self._wait_before_topup(t, short, rem))
                if wait > 0:
                    self.n_deferred += 1
                    self.deadline, self.tgt_ev = t + wait, self._target_now(t)
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
                self.n_topup += 1
                return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, _size_idx(min(1.0, short / rem))])
            return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
        next_cp = (t // c + 1) * c
        short = self._projected(t, next_cp) * q - filled
        if short <= 1e-9:
            self.hold_until = None
            return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
        size = _size_idx(min(1.0, short / rem))
        if getattr(e, "orders_in_flight", None) is not None and e.orders_in_flight():
            return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])   # T1: wait for the last order to land
        if e._resting is None:
            self.hold_until = None
            return np.array([ORDER_TYPE_LIMIT, TOUCH_IDX, size])
        tick = e._current_tick()     # the impacted book when R-013 impact is on
        if e.side == 1:
            stranded = len(tick.bid_prices) > 0 and e._resting_price < float(tick.bid_prices[0]) - 1e-9
        else:
            stranded = len(tick.ask_prices) > 0 and e._resting_price > float(tick.ask_prices[0]) + 1e-9
        if stranded:
            if self.hold_until is None:                          # newly stranded: re-peg now or hold?
                hold = int(self._hold_before_repeg(t, short, rem))
                if hold > 0:
                    self.n_held += 1
                    self.hold_until = t + hold
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
            elif t < self.hold_until:                            # holding: leave the order where it is
                return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
            self.hold_until = None
            self.n_repeg += 1
            return np.array([ORDER_TYPE_CANCEL_REPLACE, TOUCH_IDX, size])
        self.hold_until = None                                   # back at the touch: a hold ends
        return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])

    # --- RecurrentPPO-compatible surface (FrozenL3Wrapper) ----------------------------------
    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        if episode_start is not None and bool(np.asarray(episode_start).ravel()[0]):
            self.reset()
        return self.act(), state


class NaiveScheduleExecutor(RepegExecutor):
    """The fair L3 benchmark: the same schedule and checkpoints, but TWAP's resting tactic
    (no re-peg -- a stranded order waits for the next top-up)."""

    def act(self) -> np.ndarray:
        a = super().act()
        if int(a[0]) == ORDER_TYPE_CANCEL_REPLACE:
            self.n_repeg -= 1
            return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
        return a


def act_as_policy(executor: RepegExecutor):
    """Adapter for scripts/phase2a_sanity_suite.run_episode (policy.act(env, info))."""
    class _P:
        def reset(self_inner):
            executor.reset()

        def act(self_inner, env, info):
            return executor.act()
    return _P()


__all__ = ["RepegExecutor", "NaiveScheduleExecutor", "checkpoint_ticks", "act_as_policy"]
