"""Event-level learned decisions on top of the re-peg executor (T7; docs/REVIEW_PLAN.md, "T7").

The scripted executor stays the skeleton. A policy takes only three decisions, at the moments they occur:
  chase     the resting order was just stranded (the touch moved away): re-peg now, or hold it h ticks
            (the hold ends early if the price comes back to it);
  catchup   a checkpoint with a material shortfall: cross now, or wait k ticks, then cross what is missing;
  deadline  a wait ran out still materially short: cross now, or wait once more.
Everything else is RepegExecutor's rules. The policy class is shared by all T7 learners: per event, a
linear softmax over that event's actions on normalised causal features (src/agents/exec_features.py).
"""
from __future__ import annotations

import numpy as np

from src.agents.exec_features import FEATS, features
from src.agents.scripted_l3 import RepegExecutor

EVENTS = ("chase", "catchup", "deadline")
ACTIONS = {"chase": (0, 10, 30, 100),                # ticks: re-peg now / hold 1 s / 3 s / 10 s
           "catchup": (0, 100, 200, 400, 600),       # cross now / wait 10 / 20 / 40 / 60 s
           "deadline": (0, 100)}                     # cross now / wait 10 s more (once)
W20_ACTION = {"chase": 0, "catchup": 2, "deadline": 0}
NF = len(FEATS)
FEAT_CLIP = 5.0


def n_params(context: bool) -> int:
    return sum(len(ACTIONS[e]) * ((NF + 1) if context else 1) for e in EVENTS)


def _split(theta: np.ndarray, context: bool) -> dict:
    """Flat parameter vector -> {event: (bias[A], W[A, NF] or None)}; layout: per event, bias then W."""
    out, k = {}, 0
    for e in EVENTS:
        a = len(ACTIONS[e])
        b = theta[k:k + a]
        k += a
        W = None
        if context:
            W = theta[k:k + a * NF].reshape(a, NF)
            k += a * NF
        out[e] = (b, W)
    assert k == len(theta), "parameter vector has the wrong length"
    return out


def constant_theta(choice: dict, context: bool, margin: float = 1.0) -> np.ndarray:
    """Parameters whose greedy policy always takes `choice[event]` (action index); W = 0."""
    parts = []
    for e in EVENTS:
        b = np.zeros(len(ACTIONS[e]))
        b[choice[e]] = margin
        parts.append(b)
        if context:
            parts.append(np.zeros(len(ACTIONS[e]) * NF))
    return np.concatenate(parts)


class LinearEventPolicy:
    """Per event: logits = W x + b on x = clip((features - mu) / sd, +-5).
    mode 'greedy' takes the argmax; 'sample' draws from the softmax with `rng` (training only).
    `shuffle_pool` (placebo): the features where `shuffle_mask` is True (default: all) are replaced by those of
    a random recorded vector of the same event type (by the mean, i.e. x = 0, if that pool is empty)."""

    def __init__(self, theta, context: bool, mu=None, sd=None, mode: str = "greedy", rng=None, shuffle_pool=None,
                 shuffle_mask=None):
        self.theta = np.asarray(theta, dtype=float)
        self.context = context
        self.p = _split(self.theta, context)
        self.mu = np.zeros(NF) if mu is None else np.asarray(mu, dtype=float)
        self.sd = np.ones(NF) if sd is None else np.asarray(sd, dtype=float)
        self.mode, self.rng, self.pool = mode, rng, shuffle_pool
        self.mask = np.ones(NF, dtype=bool) if shuffle_mask is None else np.asarray(shuffle_mask, dtype=bool)

    def x(self, feats) -> np.ndarray:
        return np.clip((np.asarray(feats, dtype=float) - self.mu) / self.sd, -FEAT_CLIP, FEAT_CLIP)

    def probs(self, event: str, x: np.ndarray) -> np.ndarray:
        b, W = self.p[event]
        z = b + (W @ x if W is not None else 0.0)
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def act(self, event: str, feats):
        """Returns (action index, normalised x, log-prob of the action)."""
        if self.pool is not None:
            pool = self.pool[event]
            src = np.asarray(pool[self.rng.integers(len(pool))], dtype=float) if len(pool) else self.mu
            feats = np.asarray(feats, dtype=float).copy()
            feats[self.mask] = src[self.mask]
        x = self.x(feats)
        p = self.probs(event, x)
        if self.mode == "sample":
            a = int(self.rng.choice(len(p), p=p))
        else:
            a = int(np.argmax(p))
        return a, x, float(np.log(max(p[a], 1e-300)))


class EventPolicyExecutor(RepegExecutor):
    """RepegExecutor whose three decision hooks ask `policy`. record=True logs (event, x, action, logp)."""

    def __init__(self, env, policy, window: int, record: bool = False, record_raw: bool = False) -> None:
        self.policy, self.record, self.record_raw = policy, record, record_raw
        super().__init__(env, fixed_checkpoint_ticks=None, window=window, topup_wait_ticks=0)

    def reset(self) -> None:
        super().reset()
        self.log = []
        self.counts = {e: np.zeros(len(ACTIONS[e]), dtype=int) for e in EVENTS}

    def _ask(self, event: str, t: int, short: float, rem: float) -> int:
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        f = features(e, short, rem, t)
        a, x, lp = self.policy.act(event, f)
        self.counts[event][a] += 1
        if self.record:
            self.log.append((event, x, a, lp, f if self.record_raw else None))
        return ACTIONS[event][a]

    def _hold_before_repeg(self, t, short, rem):
        return self._ask("chase", t, short, rem)

    def _wait_before_topup(self, t, short, rem):
        return self._ask("catchup", t, short, rem)

    def _extend_wait(self, t, short, rem):
        return self._ask("deadline", t, short, rem)


__all__ = ["EVENTS", "ACTIONS", "W20_ACTION", "n_params", "constant_theta", "LinearEventPolicy",
           "EventPolicyExecutor"]
