"""T7 event-level policy executor (src/agents/event_executor.py) and causal features
(src/agents/exec_features.py)."""
import numpy as np
import pytest

from src.agents.event_executor import (
    ACTIONS, EVENTS, W20_ACTION, EventPolicyExecutor, LinearEventPolicy, constant_theta, n_params,
)
from src.agents.exec_features import FEATS, STATE_FEATS, features
from src.agents.scripted_l3 import RepegExecutor
from tests.test_l3_v2 import FLOW, _books, _env
from tests.test_scripted_l3 import _rising_books, _run


def _toy(tmp_path, books):
    return _env(tmp_path, books, FLOW, horizon=600, lookback=2, force_complete_at_horizon=True,
                tape_flow_features=True)


def test_parameter_layout():
    assert n_params(False) == sum(len(ACTIONS[e]) for e in EVENTS) == 11
    assert n_params(True) == 11 * (len(FEATS) + 1)
    rng = np.random.default_rng(0)
    for ctx in (False, True):
        choice = {"chase": 2, "catchup": 4, "deadline": 1}
        pol = LinearEventPolicy(constant_theta(choice, ctx), ctx)
        for e in EVENTS:
            for _ in range(5):
                assert pol.act(e, rng.normal(size=len(FEATS)) * 3)[0] == choice[e]


@pytest.mark.parametrize("books", ["flat", "rising"])
def test_w20_constant_policy_is_bit_identical_to_the_w20_executor(tmp_path, books):
    b = _books(n=700) if books == "flat" else _rising_books(700)
    env = _toy(tmp_path, b)
    ref, got = [], []
    i_ref = _run(env, RepegExecutor(env, topup_wait_ticks=200), record=ref)
    for ctx in (False, True):
        got = []
        ex = EventPolicyExecutor(env, LinearEventPolicy(constant_theta(W20_ACTION, ctx), ctx), window=50, record=True)
        i_got = _run(env, ex, record=got)
        assert got == ref
        assert i_got["implementation_shortfall"].is_total_bps == i_ref["implementation_shortfall"].is_total_bps
        assert sum(int(c.sum()) for c in ex.counts.values()) == len(ex.log) > 0


def test_constant_policies_change_behaviour(tmp_path):
    env = _toy(tmp_path, _rising_books(700))
    hold = EventPolicyExecutor(env, LinearEventPolicy(constant_theta({"chase": 3, "catchup": 0, "deadline": 0}, False),
                                                      False), window=50)
    _run(env, hold)
    assert hold.n_held > 0
    flat = _toy(tmp_path / "f", _books(n=700))
    ext = EventPolicyExecutor(flat, LinearEventPolicy(constant_theta({"chase": 0, "catchup": 1, "deadline": 1}, False),
                                                      False), window=50)
    _run(flat, ext)
    assert ext.n_deferred > 0 and ext.n_extended > 0


def test_sampling_and_shuffle_pool_are_seeded():
    th = constant_theta(W20_ACTION, True, margin=0.0)            # uniform: sampling explores every action
    acts = [LinearEventPolicy(th, True, mode="sample", rng=np.random.default_rng(3)).act("catchup", np.zeros(len(FEATS)))[0]
            for _ in range(3)]
    assert len(set(acts)) == 1                                   # same seed, same draw
    pool = {e: [np.full(len(FEATS), 7.0)] for e in EVENTS}
    pol = LinearEventPolicy(th, True, rng=np.random.default_rng(0), shuffle_pool=pool)
    _, x, _ = pol.act("chase", np.zeros(len(FEATS)))
    assert np.allclose(x, 5.0)                                   # the pool vector (7, clipped to 5) was used
    mask = np.array([k not in STATE_FEATS for k in FEATS])
    part = LinearEventPolicy(th, True, rng=np.random.default_rng(0), shuffle_pool=pool, shuffle_mask=mask)
    _, x, _ = part.act("chase", np.full(len(FEATS), -1.0))
    assert np.allclose(x[mask], 5.0) and np.allclose(x[~mask], -1.0)   # only masked features replaced
    empty = LinearEventPolicy(th, True, rng=np.random.default_rng(0), shuffle_pool={e: [] for e in EVENTS})
    _, x, _ = empty.act("deadline", np.full(len(FEATS), 3.0))
    assert np.allclose(x, 0.0)                                   # empty pool -> the mean, not the real state


def test_features_read_no_future_ticks(tmp_path):
    env = _toy(tmp_path, _rising_books(700))
    env.reset(seed=1)
    env.side, env.qty_total, env.qty_remaining = 1, 20.0, 20.0
    from src.envs.lob_execution_env import ORDER_TYPE_HOLD
    for _ in range(320):
        env.step(np.array([ORDER_TYPE_HOLD, 5, 0]))
    t = env._tick_idx - env._episode_start
    full = features(env, 1.0, 10.0, t)
    ticks = env._ticks
    env._ticks = ticks[: env._tick_idx + 1]
    try:
        cut = features(env, 1.0, 10.0, t)
    finally:
        env._ticks = ticks
    for k, a, b in zip(FEATS, full, cut):
        if k not in STATE_FEATS:
            assert a == b, k
