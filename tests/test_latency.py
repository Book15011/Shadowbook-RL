"""T1: opt-in order latency (env latency_ticks). An order decided on the book at tick t reaches the
venue at t + d: prices fixed at decision, the order it replaces stays live until then, and it meets
the book as it is on arrival. latency_ticks = 0 must leave the env exactly as it was."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
from src.agents.scripted_l3 import RepegExecutor
from src.envs.lob_execution_env import (
    ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET,
)
from src.envs.reward import RewardWeights
from tests.test_l3_v2 import _env
from tests.test_lob_execution_env_tape import _books
from tests.test_market_impact import DENSE, TRADES, _tick

HOLD = np.array([ORDER_TYPE_HOLD, 5, 0])
LIMIT = np.array([ORDER_TYPE_LIMIT, 5, 0])          # at the touch, 20% of what is left
REPLACE = np.array([ORDER_TYPE_CANCEL_REPLACE, 5, 0])
MKT = np.array([ORDER_TYPE_MARKET, 5, 0])


def _mk(tmp_path, n=220, horizon=150, **kw):
    kw.setdefault("force_complete_at_horizon", True)
    return _env(tmp_path, _books(n=n), TRADES, horizon=horizon, **kw)


def _seed(env, side):
    for seed in range(60):
        env.reset(seed=seed)
        if env.side == side:
            return seed
    raise AssertionError("no episode with that side")


GOLDEN = Path(__file__).parent / "data" / "latency_golden.json"


@pytest.mark.parametrize("case", ["ticks", "bps", "ticks_impact", "bps_impact"])
def test_latency_zero_matches_pre_latency_golden(tmp_path, monkeypatch, case):
    """Golden episodes recorded from the code before T1 (commit 71e3726, scratch generator
    golden_gen.py): random actions, latency_ticks=0 must reproduce them exactly."""
    monkeypatch.setattr("src.envs.lob_execution_env.day_sigma", lambda ts, mid: 0.05)
    want = json.load(open(GOLDEN))[case]
    mode = case.split("_")[0]
    kw = dict(offset_mode=mode, latency_ticks=0)
    if case.endswith("impact"):
        kw.update(impact={"y": 1.0, "depletion_half_life_s": 0.3}, maker_fee_bps=2.0, taker_fee_bps=5.5)
    env = _mk(tmp_path, **kw)
    for w in want:
        env.reset(seed=w["seed"])
        rs = []
        for x in w["acts"]:
            _, r, term, trunc, info = env.step(np.array(x))
            rs.append(float(r))
            if term or trunc:
                break
        f = env._episode_fills
        assert len(rs) == w["n_steps"] and len(f) == w["n_fills"]
        assert float(np.sum(rs)) == w["reward_sum"]
        assert float(sum(x["price"] * x["qty"] for x in f)) == w["notional"]
        assert float(sum(x["qty"] for x in f if x.get("is_maker"))) == w["maker_qty"]
        assert float(info["implementation_shortfall"].is_total_bps) == w["is"]


@pytest.mark.parametrize("mode", ["ticks", "bps"])
def test_latency_zero_is_the_default(tmp_path, mode):
    a = _mk(tmp_path / "a", offset_mode=mode, latency_ticks=0)
    b = _mk(tmp_path / "b", offset_mode=mode)
    rng = np.random.default_rng(0)
    for seed in range(4):
        acts = [np.array([rng.integers(4), rng.integers(11), rng.integers(5)]) for _ in range(160)]
        out = []
        for env in (a, b):
            env.reset(seed=seed)
            rs = []
            for x in acts:
                _, r, term, trunc, info = env.step(x)
                rs.append(r)
                if term or trunc:
                    break
            out.append((rs, [(f["price"], f["qty"], f["is_maker"]) for f in env._episode_fills],
                        info["implementation_shortfall"].is_total_bps))
        assert out[0] == out[1]
        assert not a.orders_in_flight() and a.inflight_market_qty() == 0.0


def test_limit_rests_only_after_the_delay_at_the_decision_price(tmp_path):
    env = _mk(tmp_path, latency_ticks=3)
    _seed(env, 1)
    price = env._current_tick().best_bid
    env.step(LIMIT)
    for _ in range(2):
        assert env._resting is None and env.orders_in_flight()
        env.step(HOLD)
    assert env._resting is None
    env.step(HOLD)                                   # third step after the decision: it lands
    assert env._resting is not None and env._resting_price == pytest.approx(price)
    assert not env.orders_in_flight()
    assert env._latency_stats["sent"] == 1 and env._latency_stats["arrived"] == 1


def test_old_order_stays_live_until_the_cancel_lands(tmp_path):
    env = _mk(tmp_path, latency_ticks=2)
    _seed(env, 1)
    env.step(LIMIT)
    env.step(HOLD)
    env.step(HOLD)
    old = env._resting_price
    assert env._resting is not None
    # a huge queue ahead so the synthetic tape cannot fill it during the flight
    from src.envs.matching_engine import QueueState
    env._resting = QueueState(q_ahead=1e9, own_qty_remaining=env._resting.own_qty_remaining)
    evolved = []
    orig = env._evolve_resting

    def spy(state, price, side, prev_idx, curr_idx):
        evolved.append(price)
        return orig(state, price, side, prev_idx, curr_idx)

    env._evolve_resting = spy
    env.step(REPLACE)                                # decided now; the old order keeps working
    assert env._resting is not None and env._resting_price == old
    env.step(HOLD)
    assert env._resting is not None and env._resting_price == old
    env.step(HOLD)                                   # the replace lands: old cancelled, new placed
    assert evolved.count(old) >= 3                   # the old order was evolved during the flight
    assert env._resting is not None and env._resting_placed_tick_idx == env._tick_idx - 1


def test_market_order_trades_on_the_arrival_book_and_cancels_then(tmp_path):
    env = _mk(tmp_path, latency_ticks=2)
    _seed(env, 1)
    env.step(LIMIT)
    env.step(HOLD)
    env.step(HOLD)
    assert env._resting is not None
    from src.envs.matching_engine import QueueState
    env._resting = QueueState(q_ahead=1e9, own_qty_remaining=env._resting.own_qty_remaining)
    q0 = env.qty_remaining
    env.step(MKT)
    assert env._resting is not None and env.inflight_market_qty() == pytest.approx(0.2 * q0)
    # make the arrival book different from the decision book: asks 2 ticks higher
    arr = env._tick_idx + 1
    t = env._ticks[arr]
    env._ticks[arr] = _tick(t.ts, [(100.0, 10.0), (99.9, 5.0)], [(100.3, 1.0), (100.4, 50.0)])
    env.step(HOLD)
    env.step(HOLD)
    fills = [f for f in env._episode_fills if not f["is_maker"]]
    assert env._resting is None
    assert [round(f["price"], 1) for f in fills] == [100.3, 100.4]
    assert sum(f["qty"] for f in fills) == pytest.approx(0.2 * q0)


def test_passive_order_marketable_on_arrival_takes_only_up_to_its_price(tmp_path):
    env = _mk(tmp_path, latency_ticks=1)
    _seed(env, 1)
    price = env._current_tick().best_bid            # 100.0
    env.step(LIMIT)
    arr = env._tick_idx
    t = env._ticks[arr]
    # by arrival the market fell through our bid: asks at 99.9 (0.05 BTC) and 100.0 (0.03), 100.1 beyond
    env._ticks[arr] = _tick(t.ts, [(99.8, 5.0), (99.7, 5.0)], [(99.9, 0.05), (100.0, 0.03), (100.1, 50.0)])
    size = 0.2 * env.qty_remaining
    env.step(HOLD)
    taker = [f for f in env._episode_fills if not f["is_maker"]]
    assert [round(f["price"], 1) for f in taker] == [99.9, 100.0]      # never above our own price
    took = sum(f["qty"] for f in taker)
    assert took == pytest.approx(min(size, 0.08))
    if size > 0.08:
        assert env._resting is not None and env._resting_price == pytest.approx(price)
        assert env._resting.own_qty_remaining == pytest.approx(size - 0.08)
    assert env._latency_stats["marketable_on_arrival_qty"] == pytest.approx(took)


def test_stale_order_fills_at_its_old_price_during_the_flight_then_the_replace_is_rejected(tmp_path):
    """The key T1 effect: after a CANCEL_REPLACE is sent, the old order is still on the book and
    trades at its OLD price until the cancel lands. Here the tape fills it completely mid-flight,
    so the amend arrives for an order that no longer exists and is rejected."""
    from src.envs.matching_engine import QueueState
    env = _mk(tmp_path, latency_ticks=2)
    _seed(env, 1)
    env.step(LIMIT)
    env.step(HOLD)
    env.step(HOLD)
    old = env._resting_price
    own = env._resting.own_qty_remaining
    env._resting = QueueState(q_ahead=1e9, own_qty_remaining=own)        # no fill in the decision step
    env.step(REPLACE)
    assert env._resting is not None and env.orders_in_flight()
    n0 = len(env._episode_fills)
    env._resting = QueueState(q_ahead=0.0, own_qty_remaining=own)
    env._tape_fill_inputs = lambda prev_idx, curr_idx, price, side: (1e6, 0.0, 10.0)   # a big taker sweep
    env.step(HOLD)                                   # mid-flight: the stale order is hit
    mid = env._episode_fills[n0:]
    assert [f["is_maker"] for f in mid] == [True]
    assert mid[0]["price"] == pytest.approx(old) and mid[0]["qty"] == pytest.approx(own)
    env.step(HOLD)                                   # the amend lands: nothing left to amend
    assert env._resting is None and env._latency_stats["replace_rejected"] == 1


def test_replace_sent_with_nothing_resting_places_like_latency_zero(tmp_path):
    env = _mk(tmp_path, latency_ticks=2)
    _seed(env, 1)
    price = env._current_tick().best_bid
    env.step(REPLACE)
    env.step(HOLD)
    env.step(HOLD)
    assert env._resting is not None and env._resting_price == pytest.approx(price)
    assert env._latency_stats["replace_rejected"] == 0


def test_ioc_buy_through_the_ask_takes_only_up_to_its_decision_cap(tmp_path):
    env = _mk(tmp_path, latency_ticks=1, offset_mode="bps", offset_grid_bps=(-2, -1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1, 2))
    _seed(env, 1)
    tick = env._current_tick()
    cap_ticks = int(np.floor(0.25 * tick.mid_price / 1e4 / 0.1 + 1e-9))     # grid index 7 = +0.25 bps
    cap = round(tick.best_ask + cap_ticks * 0.1, 1)
    env.step(np.array([ORDER_TYPE_LIMIT, 7, 4]))
    arr = env._tick_idx
    t = env._ticks[arr]
    # on arrival the asks moved up: only the level at the cap is still within it
    env._ticks[arr] = _tick(t.ts, [(round(cap - 0.2, 1), 5.0)], [(cap, 0.01), (round(cap + 0.1, 1), 50.0)])
    env.step(HOLD)
    taker = [f for f in env._episode_fills if not f["is_maker"]]
    assert [round(f["price"], 1) for f in taker] == [cap] and taker[0]["qty"] == pytest.approx(0.01)
    assert env._resting is None                      # IOC: the rest is not rested


def test_ceiling_applies_on_arrival_to_market_and_limit(tmp_path):
    env = _mk(tmp_path, latency_ticks=2, target_ceiling_band=0.05)
    _seed(env, 1)
    env.l2_target_slice_ratio_override = 0.3
    q = env.qty_total
    env.step(MKT)                                    # decided: capped at (0.3 + 0.05) q, 20% of remaining here
    sent = env._pending_orders[0]["qty"]
    # fills land during the flight: the cap on arrival leaves room for only 0.05 q more
    env.qty_remaining = q * (1 - 0.30)
    env.step(HOLD)
    env.step(HOLD)
    taken = sum(f["qty"] for f in env._episode_fills if not f["is_maker"])
    assert sent > 0.05 * q and taken == pytest.approx(0.05 * q)


def test_orders_in_flight_at_the_horizon_are_dropped_and_swept(tmp_path):
    env = _mk(tmp_path, horizon=20, latency_ticks=5)
    _seed(env, -1)
    for _ in range(17):
        env.step(HOLD)
    env.step(MKT)                                    # lands after the horizon
    while True:
        *_, term, trunc, info = env.step(HOLD)
        if term or trunc:
            break
    assert env.qty_remaining == 0.0 and not env.orders_in_flight()
    assert info["latency_stats"]["dropped_at_horizon"] == 1
    assert all(f.get("forced") for f in env._episode_fills)


@pytest.mark.parametrize("d", [1, 3])
def test_dense_reward_still_telescopes_under_latency(tmp_path, d):
    rw = RewardWeights(**DENSE, dense_mtm_is=True)
    env = _mk(tmp_path, reward_weights=rw, maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark="touch",
              offset_mode="bps", latency_ticks=d, impact={"y": 1.0})
    rng = np.random.default_rng(2)
    for seed in range(5):
        env.reset(seed=seed)
        phi0, total = env._mtm_prev_phi, 0.0
        while True:
            _, r, term, trunc, info = env.step(np.array([rng.choice([0, 1, 2, 3]), rng.integers(11), rng.integers(5)]))
            total += r
            if term or trunc:
                break
        assert total == pytest.approx(-info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)


def test_policies_wait_for_orders_in_flight(tmp_path):
    env = _mk(tmp_path, latency_ticks=3)
    _seed(env, 1)
    env.l2_target_slice_ratio_override, env.l2_urgency = 1.0, 0.0
    ex = RepegExecutor(env, fixed_checkpoint_ticks=100)
    assert int(ex.act()[0]) == ORDER_TYPE_LIMIT
    env.step(ex.act())
    assert int(ex.act()[0]) == ORDER_TYPE_HOLD                 # resting is None but an order is in flight
    tw = TWAPPolicy(n_slices=10)
    info = {"ticks_elapsed": env._tick_idx - env._episode_start}
    assert int(tw.act(env, info)[0]) == ORDER_TYPE_HOLD
    # a slice-end MARKET still in flight belongs to the previous slice
    env._pending_orders = [{"kind": "market", "qty": 0.7, "arrive": env._tick_idx + 2, "replace": False}]
    tw._current_slice = -1
    tw.act(env, info)
    assert tw._qty_remaining_at_slice_start == pytest.approx(env.qty_remaining - 0.7)


@pytest.mark.parametrize("d", [1, 2, 5])
def test_full_episodes_run_and_complete(tmp_path, d):
    env = _mk(tmp_path, latency_ticks=d, offset_mode="bps", maker_fee_bps=2.0, taker_fee_bps=5.5)
    for seed in range(3):
        res = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=150)
        assert env.qty_remaining == 0.0 and np.isfinite(res["is_result"].is_total_bps)
        env.reset(seed=seed)
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        ex = RepegExecutor(env)
        while True:
            *_, term, trunc, info = env.step(ex.act())
            if term or trunc:
                break
        assert env.qty_remaining == 0.0 and info["latency_ticks"] == d


def test_guards(tmp_path):
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            _mk(tmp_path / f"b{bad}", n=40, horizon=20, latency_ticks=bad)
    with pytest.raises(ValueError):
        _mk(tmp_path / "s", n=40, horizon=20, latency_ticks=1, reward_weights=RewardWeights(subtract_twap_baseline=True))
    from src.envs.env_config import _validate_types
    for env in ({"latency_ticks": -1}, {"latency_ticks": 2.0}):
        with pytest.raises(ValueError):
            _validate_types({"env": env}, "cfg")
    with pytest.raises(ValueError):
        _validate_types({"env": {"latency_ticks": 1}, "reward": {"subtract_twap_baseline": True}}, "cfg")
    _validate_types({"env": {"latency_ticks": 2}}, "cfg")
