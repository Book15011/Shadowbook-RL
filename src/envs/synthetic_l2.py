"""Synthetic L2 for L3 training (docs/REVIEW_PLAN.md D5, R-001/R-011).

The frozen L3 was trained with urgency fixed at 0.5 and a target that only ever equalled
elapsed time, so it never learned what L2's two levers mean. During L3 training there is no
real L2 yet, so this wrapper plays one: every `ticks_per_window` ticks it may draw a new
(participation multiplier, urgency) and sets the env's target exactly the way
FrozenL3Wrapper does at serving time -- through the SAME `l2_target` function -- so what L3
learns to respond to is what it will receive later.

Timing matches FrozenL3Wrapper exactly, including reset: reset() clears the target and sets
urgency 0.5 before env.reset() (so the first observation is the same neutral one the real
wrapper produces), and every window's values -- the first one included -- are set
immediately before the env.step() that starts the window. The action for that tick was
therefore chosen from the previous observation, as when a real L2 drives the frozen L3.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from src.envs.wrappers import L2_ACTION_HIGH, L2_ACTION_LOW, l2_target

NEUTRAL = (1.0, 0.5)


class SyntheticL2(gym.Wrapper):
    def __init__(
        self,
        env,
        ticks_per_window: int = 50,
        neutral_episode_prob: float = 0.2,
        resample_prob: float = 0.5,
        target_end_of_window: bool = True,
    ) -> None:
        super().__init__(env)
        self.ticks_per_window = ticks_per_window
        self.neutral_episode_prob = neutral_episode_prob
        self.resample_prob = resample_prob
        self.target_end_of_window = target_end_of_window
        self._rng = np.random.default_rng()
        self._neutral = False
        self._mult, self._urg = NEUTRAL
        self._ticks = 0

    def _draw(self) -> None:
        if self._neutral:
            self._mult, self._urg = NEUTRAL
            return
        self._mult = float(self._rng.uniform(L2_ACTION_LOW[0], L2_ACTION_HIGH[0]))
        self._urg = float(self._rng.uniform(L2_ACTION_LOW[1], L2_ACTION_HIGH[1]))

    def _apply(self, ticks_elapsed: int) -> None:
        base = self.env.unwrapped
        base.l2_target_slice_ratio_override = l2_target(
            ticks_elapsed, base.horizon_ticks, self.ticks_per_window, self._mult,
            end_of_window=self.target_end_of_window,
        )
        base.l2_urgency = self._urg

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            # Own generator, so the env's RNG draw sequence (day/window/side/size) is
            # identical with and without this wrapper for the same seed.
            self._rng = np.random.default_rng([int(seed), 0x5E2])
        self._neutral = bool(self._rng.random() < self.neutral_episode_prob)
        self._draw()
        self._ticks = 0
        # Same as FrozenL3Wrapper.reset(): neutral state for the first observation.
        base = self.env.unwrapped
        base.l2_target_slice_ratio_override = None
        base.l2_urgency = 0.5
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        if self._ticks % self.ticks_per_window == 0:
            if self._ticks > 0 and self._rng.random() < self.resample_prob:
                self._draw()
            self._apply(self._ticks)
        self._ticks += 1
        obs, r, term, trunc, info = self.env.step(action)
        info["synthetic_l2"] = (self._mult, self._urg)
        return obs, r, term, trunc, info
