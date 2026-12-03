"""R-023 (T8): cross_fill -- a resting order that the historical market crosses trades with the crossing
liquidity ("depth": queue ahead first, then us, each unit once per resting order; "full": the whole
remainder at once). "off" is the original tape model."""
import numpy as np
import pytest

from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
from src.envs.lob_execution_env import LOBExecutionEnv
from src.envs.matching_engine import QueueState
from tests.test_lob_execution_env_tape import DATE, DEFAULT_BIDS, T0, _books, _write_day, _write_tape


def _env(tmp_path, books, trades=(), **kw):
    d, t = tmp_path / "l2", tmp_path / "tape"
    d.mkdir(parents=True, exist_ok=True)
    t.mkdir(parents=True, exist_ok=True)
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", books)
    _write_tape(t / f"trades-{DATE}.npz", list(trades))
    args = dict(data_dir=d, horizon_ticks=8, lookback_ticks=2, date_range=(DATE, DATE), trade_tape_dir=t)
    args.update(kw)
    env = LOBExecutionEnv(**args)
    env.reset(seed=0)
    assert [x.ts for x in env._ticks[:10]] == [T0 + 100 * k for k in range(10)]
    return env


# row 5: the bids at 100.0 are gone and asks sit at 100.0 (3) -- the market crossed our 100.0 bid with no
# trade printed; row 6: more asks arrive at 99.9 / 100.0 (crossing size 10 in total)
CROSS5 = ([(99.9, 5.0), (99.8, 5.0)], [(100.0, 3.0), (100.1, 10.0), (100.2, 5.0)])
CROSS6 = ([(99.8, 5.0), (99.7, 5.0)], [(99.9, 4.0), (100.0, 6.0), (100.1, 10.0)])
LOCKED5 = (list(DEFAULT_BIDS), [(100.0, 3.0), (100.1, 10.0), (100.2, 5.0)])   # bids at 100.0 still there


def test_off_is_the_original_model(tmp_path):
    books = _books(overrides={5: CROSS5})
    off = _env(tmp_path / "a", books)
    ref = _env(tmp_path / "b", books, cross_fill="off")
    s = QueueState(q_ahead=5.0, own_qty_remaining=2.0)
    a, b = off._evolve_resting(s, 100.0, "bid", 4, 5), ref._evolve_resting(s, 100.0, "bid", 4, 5)
    assert a == b and a.filled_qty == 0.0            # the original: crossed by quotes alone, never filled


def test_depth_crossing_clears_the_queue_ahead_first_then_fills_us_once(tmp_path):
    env = _env(tmp_path, _books(overrides={5: LOCKED5, 6: CROSS6}), cross_fill="depth")
    env._resting_placed_tick_idx = 3
    s = QueueState(q_ahead=5.0, own_qty_remaining=5.0)
    s1 = env._evolve_resting(s, 100.0, "bid", 4, 5)        # locked: 3 at our price, the 5 ahead go first
    assert s1.q_ahead == pytest.approx(2.0) and s1.filled_qty == 0.0
    s2 = env._evolve_resting(s1, 100.0, "bid", 5, 6)       # crossing size 3 -> 10: 7 new units
    assert s2.filled_qty == pytest.approx(5.0)              # level gone + 7 new: clears ahead, fills our 5
    env2 = _env(tmp_path / "b", _books(overrides={5: LOCKED5, 6: LOCKED5}), cross_fill="depth")
    env2._resting_placed_tick_idx = 3
    t1 = env2._evolve_resting(QueueState(q_ahead=5.0, own_qty_remaining=5.0), 100.0, "bid", 4, 5)
    t2 = env2._evolve_resting(t1, 100.0, "bid", 5, 6)       # the same standing 3 again: not counted twice
    assert t2.q_ahead == pytest.approx(t1.q_ahead) and t2.filled_qty == t1.filled_qty


def test_depth_counter_restarts_for_a_new_resting_order(tmp_path):
    env = _env(tmp_path, _books(overrides={5: LOCKED5, 7: LOCKED5}), cross_fill="depth")
    env._resting_placed_tick_idx = 3
    env._evolve_resting(QueueState(q_ahead=5.0, own_qty_remaining=5.0), 100.0, "bid", 4, 5)
    env._resting_placed_tick_idx = 6                       # re-placed while uncrossed, then crossed at 7
    s = env._evolve_resting(QueueState(q_ahead=1.0, own_qty_remaining=5.0), 100.0, "bid", 6, 7)
    assert s.q_ahead == 0.0 and s.filled_qty == pytest.approx(2.0)


def test_depth_counter_resets_when_the_book_uncrosses(tmp_path):
    # crossed by 3, uncrossed, crossed by 3 again: the second crossing trades again (the R-023 escape case)
    env = _env(tmp_path, _books(overrides={5: LOCKED5, 7: LOCKED5}), cross_fill="depth")
    env._resting_placed_tick_idx = 3
    s = QueueState(q_ahead=4.0, own_qty_remaining=5.0)
    s = env._evolve_resting(s, 100.0, "bid", 4, 5)
    assert s.q_ahead == pytest.approx(1.0) and s.filled_qty == 0.0
    s = env._evolve_resting(s, 100.0, "bid", 5, 6)          # uncrossed
    s = env._evolve_resting(s, 100.0, "bid", 6, 7)          # crossed again by 3: 1 ahead, 2 to us
    assert s.q_ahead == 0.0 and s.filled_qty == pytest.approx(2.0)


def test_liquidity_standing_at_placement_is_not_counted(tmp_path):
    # an order that arrived marketable (latency) took the crossing liquidity; the replay still shows it
    env = _env(tmp_path, _books(overrides={5: LOCKED5, 6: LOCKED5}), cross_fill="depth")
    env._resting_placed_tick_idx = 5
    s = env._evolve_resting(QueueState(q_ahead=0.0, own_qty_remaining=2.0), 100.0, "bid", 5, 6)
    assert s.filled_qty == 0.0
    full = _env(tmp_path / "f", _books(overrides={5: LOCKED5, 6: LOCKED5}), cross_fill="full")
    full._resting_placed_tick_idx = 5
    assert full._evolve_resting(QueueState(q_ahead=0.0, own_qty_remaining=2.0), 100.0, "bid", 5, 6).filled_qty == 0.0


def test_opposite_taker_trades_through_our_price_prove_a_crossing(tmp_path):
    # the snapshot never shows it, but a taker BUY printed at 100.0 = our bid: a seller sat at our price
    trades = [((T0 + 450) * 10, 1, 100.0, 2.0, 0), ((T0 + 460) * 10, 1, 100.1, 9.0, 0)]
    env = _env(tmp_path, _books(), trades, cross_fill="depth")
    env._resting_placed_tick_idx = 3
    s = env._evolve_resting(QueueState(q_ahead=0.0, own_qty_remaining=5.0), 100.0, "bid", 4, 5)
    assert s.filled_qty == pytest.approx(2.0)               # the buy at 100.1 is above our bid: not ours
    off = _env(tmp_path / "o", _books(), trades)
    assert off._evolve_resting(QueueState(q_ahead=0.0, own_qty_remaining=5.0), 100.0, "bid", 4, 5).filled_qty == 0.0


def test_system_v3_reaches_the_env(tmp_path):
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    d, t = tmp_path / "l2", tmp_path / "tape"
    d.mkdir()
    t.mkdir()
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", _books(n=160))
    _write_tape(t / f"trades-{DATE}.npz", [])
    cfg = load_env_config("configs/system_v3.yaml")
    cfg["env"].update(data_dir=str(d), trade_tape_dir=str(t), use_numeric_format=False)
    assert make_system_env(cfg, (DATE, DATE), 100, 2, None, cache_days=1).unwrapped.cross_fill == "depth"


def test_full_fills_the_whole_remainder_when_crossed(tmp_path):
    env = _env(tmp_path, _books(overrides={5: LOCKED5}), cross_fill="full")
    env._resting_placed_tick_idx = 3
    s = env._evolve_resting(QueueState(q_ahead=50.0, own_qty_remaining=4.0), 100.0, "bid", 4, 5)
    assert s.is_resolved and s.filled_qty == pytest.approx(4.0)
    quiet = env._evolve_resting(QueueState(q_ahead=50.0, own_qty_remaining=4.0), 100.0, "bid", 3, 4)
    assert quiet.filled_qty == 0.0                          # not crossed: nothing


def test_ask_side_and_uncrossed_book_are_untouched(tmp_path):
    # a resting ask at 100.1: crossed when bids reach 100.1
    up = ([(100.1, 4.0), (100.0, 10.0)], [(100.2, 5.0), (100.3, 5.0)])
    env = _env(tmp_path, _books(overrides={5: up}), cross_fill="depth")
    env._resting_placed_tick_idx = 3
    s = env._evolve_resting(QueueState(q_ahead=0.0, own_qty_remaining=3.0), 100.1, "ask", 4, 5)
    assert s.filled_qty == pytest.approx(3.0)
    flat = _env(tmp_path / "f", _books(), cross_fill="depth")
    flat._resting_placed_tick_idx = 3
    assert flat._evolve_resting(QueueState(q_ahead=1.0, own_qty_remaining=3.0), 100.0, "bid", 4, 5).filled_qty == 0.0


def test_guards_and_config(tmp_path):
    from src.envs.env_config import load_env_config
    with pytest.raises(ValueError):
        _env(tmp_path / "a", _books(), cross_fill="sometimes")
    d = tmp_path / "x"
    d.mkdir()
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", _books())
    with pytest.raises(ValueError):                         # needs the tape model
        LOBExecutionEnv(data_dir=d, horizon_ticks=8, lookback_ticks=2, date_range=(DATE, DATE), cross_fill="depth")
    cfg = load_env_config("configs/system_v3.yaml")
    assert cfg["env"]["cross_fill"] == "depth"
    assert "cross_fill" not in load_env_config("configs/system_v1.yaml")["env"]
    bad = tmp_path / "bad.yaml"
    bad.write_text("env:\n  cross_fill: maybe\n")
    with pytest.raises(ValueError):
        load_env_config(bad)


@pytest.mark.parametrize("latency", [0, 1])
@pytest.mark.parametrize("mode", ["depth", "full"])
def test_twap_episode_runs_and_completes(tmp_path, mode, latency):
    """End to end through step(), with and without order latency (a stale order still live while its
    replacement is in flight is crossed like any resting order)."""
    books = _books(n=12, overrides={5: CROSS5, 6: CROSS6})
    env = _env(tmp_path, books, [(T0 * 10 + 4_500, -1, 99.9, 1.0, 0)], cross_fill=mode,
               force_complete_at_horizon=True, latency_ticks=latency)
    r = run_episode(env, TWAPPolicy(n_slices=2), seed=0, horizon_ticks=8)["is_result"]
    assert r.fill_ratio == pytest.approx(1.0)
    assert np.isfinite(r.is_total_bps)
