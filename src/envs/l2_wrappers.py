"""L2 learning aids (docs/REVIEW_PLAN.md, "Give the learned L2 a fair chance").

The first L2 trained on the scripted re-peg L3 (SAC, run sys1) lost to the neutral L2 by
+0.53 bps on val: it rushed in every episode, trading average cost for lower variance. Its
reward was already exact (-kappa * IS), so the suspects are learning noise and SAC's
pessimistic twin critic. Two opt-in wrappers around FrozenL3Wrapper:

PairedNeutralReward -- the noise-cancelling reward. On reset it plays the SAME episode once with
    the neutral L2 action (a shadow run), recording that run's per-window rewards, then restores
    the env's RNG and resets again so the real episode is the identical market window / side /
    size. Each real window's reward becomes r - r_neutral[w] (remaining shadow rewards are
    subtracted on the last step), so the episode total is exactly -kappa * (IS - IS_neutral):
    the policy's cost relative to neutral on the same price path. The subtracted term does not
    depend on the policy's actions, so with gamma = 1 (episodes are <= 60 L2 steps and always
    terminate) the optimal policy is unchanged and only variance drops. With gamma < 1 the
    undiscounted settle-up on the last step depends on when the episode ends (a small tilt,
    measured at 0.03-0.06 bps), so train with gamma = 1 when using this wrapper.

ResidualL2Action -- small steps around neutral. The policy outputs a in [-1, 1]^2, mapped to
    multiplier = 1 + h_m * a0, urgency = 0.5 + h_u * a1. Action 0 is exactly neutral, so a fresh
    policy starts there.
"""
from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np

NEUTRAL_L2 = np.array([1.0, 0.5], dtype=np.float32)


def map_residual(a, mult_halfwidth: float, urg_halfwidth: float) -> np.ndarray:
    a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1)[:2], -1.0, 1.0)
    return np.array([np.clip(1.0 + mult_halfwidth * a[0], 0.0, 2.0),
                     np.clip(0.5 + urg_halfwidth * a[1], 0.0, 1.0)], dtype=np.float32)


class ResidualL2Action(gym.ActionWrapper):
    def __init__(self, env, mult_halfwidth: float = 0.3, urg_halfwidth: float = 0.3) -> None:
        super().__init__(env)
        if not (0 < mult_halfwidth <= 1.0 and 0 < urg_halfwidth <= 0.5):
            raise ValueError("need 0 < mult_halfwidth <= 1 and 0 < urg_halfwidth <= 0.5")
        self.h_m, self.h_u = mult_halfwidth, urg_halfwidth
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def action(self, action):
        return map_residual(action, self.h_m, self.h_u)


class PairedNeutralReward(gym.Wrapper):
    def __init__(self, env) -> None:
        super().__init__(env)
        self._r_neutral: list[float] = []
        self._w = 0

    def _base(self):
        return self.env.unwrapped

    def reset(self, *, seed=None, options=None):
        base = self._base()
        state = copy.deepcopy(base.np_random.bit_generator.state) if seed is None else None
        self.env.reset(seed=seed, options=options)
        r_n = []
        while True:
            _, r, term, trunc, _ = self.env.step(NEUTRAL_L2)
            r_n.append(float(r))
            if term or trunc:
                break
        if seed is None:
            base.np_random.bit_generator.state = state      # replay the same draws -> same episode
            obs, info = self.env.reset(options=options)
        else:
            obs, info = self.env.reset(seed=seed, options=options)
        self._r_neutral, self._w = r_n, 0
        info["paired_neutral_return"] = float(sum(r_n))
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        rn = self._r_neutral[self._w] if self._w < len(self._r_neutral) else 0.0
        self._w += 1
        if term or trunc:
            rn += sum(self._r_neutral[self._w:])     # the shadow ran longer: settle the rest now
        info["paired_neutral_reward"] = rn
        return obs, float(r) - rn, term, trunc, info
