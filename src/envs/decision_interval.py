"""L3 decides every k ticks (docs/REVIEW_PLAN.md D9, sweep 4).

At one decision per 100 ms tick, keeping a passive order in the queue needs HOLD (or a
LIMIT, which is a no-op while an order rests) chosen tick after tick, and any MARKET or
CANCEL_REPLACE throws the queue place away. Sweep-2/3 policies kept orders a median of ~2
ticks while TWAP's first passive fill takes ~35, so the passive-fill reward was almost never
seen. Here the agent's action is applied on the first tick of each k-tick block and the env
HOLDs for the rest: a resting order stays in the queue by default.

Rewards are summed undiscounted inside a block, so the dense IS reward still telescopes
exactly over the episode. The bare env is untouched (TWAP baselines still act every tick);
FrozenL3Wrapper(l3_decision_ticks=k) serves a trained model with the same cadence.

Wrapper order in training: base env -> SyntheticL2 -> DecisionInterval, so SyntheticL2 still
sees single ticks and changes L2 targets at the same ticks as without this wrapper.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from src.envs.lob_execution_env import ORDER_TYPE_HOLD

HOLD_ACTION = np.array([ORDER_TYPE_HOLD, 5, 0])


class DecisionInterval(gym.Wrapper):
    def __init__(self, env, k: int) -> None:
        super().__init__(env)
        if not (isinstance(k, int) and k >= 1):
            raise ValueError(f"k must be a positive int, got {k!r}")
        self.k = k

    def step(self, action):
        total = 0.0
        obs, r, term, trunc, info = self.env.step(action)
        total += r
        n = 1
        while n < self.k and not (term or trunc):
            obs, r, term, trunc, info = self.env.step(HOLD_ACTION)
            total += r
            n += 1
        info["decision_ticks"] = n
        return obs, total, term, trunc, info
