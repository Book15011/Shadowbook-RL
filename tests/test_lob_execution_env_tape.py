"""Tape-driven fill model (docs/REVIEW_LOG.md R-006): LOBExecutionEnv(trade_tape_dir=...).

Synthetic L2 days + synthetic packed trade tapes, so every depth change and every trade is
known exactly. With lookback_ticks=2 / horizon_ticks=8 on a 12-row day, reset() draws
start in {2, 3} and keeps the whole lookback buffer, so self._ticks[k] is row k (asserted).
Each case checks the tape model and, where it differs, the original model on the same data.
"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
from src.envs.lob_execution_env import LOBExecutionEnv
from src.envs.matching_engine import QueueState
from src.envs.reward import RewardWeights

DATE = "2024-01-01"
T0 = 1_704_067_200_000  # 2024-01-01T00:00:00Z, epoch ms
DEFAULT_BIDS = [(100.0, 10.0), (99.9, 5.0), (99.8, 5.0)]
DEFAULT_ASKS = [(100.1, 10.0), (100.2, 5.0), (100.3, 5.0)]


def _write_day(path, books):
    rows = []
    for i, (bids, asks) in enumerate(books):
        rows.append({
            "ts": T0 + 100 * i,
            "best_bid": bids[0][0], "best_ask": asks[0][0],
            "mid_price": (bids[0][0] + asks[0][0]) / 2, "spread": asks[0][0] - bids[0][0],
            "bids": json.dumps([list(l) for l in bids]), "asks": json.dumps([list(l) for l in asks]),
        })
    pd.DataFrame(rows).to_parquet(path, index=False)


def _write_tape(path, trades):
    """trades: (ts_01ms, side, price, size, rpi); side +1 = taker Buy, -1 = taker Sell."""
    trades = sorted(trades, key=lambda t: t[0])
    arr = lambda i, dt: np.array([t[i] for t in trades], dtype=dt)
    np.savez_compressed(
        path, ts_01ms=arr(0, np.int64), side=arr(1, np.int8),
        pkey=np.array([int(round(t[2] * 10)) for t in trades], dtype=np.int64),
        size=arr(3, np.float64), rpi=arr(4, np.int8),
    )


def _in_interval(k, before_ms=50):
    """A tape timestamp strictly inside (row k-1, row k]."""
    return (T0 + 100 * k - before_ms) * 10


def _envs(tmp_path, books, trades, **kw):
    data_dir = tmp_path / "l2"
    tape_dir = tmp_path / "tape"
    data_dir.mkdir(exist_ok=True)
    tape_dir.mkdir(exist_ok=True)
    _write_day(data_dir / f"l2-BTCUSDT-{DATE}.parquet", books)
    _write_tape(tape_dir / f"trades-{DATE}.npz", trades)
    args = dict(data_dir=data_dir, horizon_ticks=8, lookback_ticks=2, date_range=(DATE, DATE))
    args.update(kw)
    tape_env = LOBExecutionEnv(trade_tape_dir=tape_dir, **args)
    legacy_env = LOBExecutionEnv(**args)
    for env in (tape_env, legacy_env):
        env.reset(seed=0)
        if args["horizon_ticks"] == 8:
            assert [t.ts for t in env._ticks[:10]] == [T0 + 100 * k for k in range(10)]
    return tape_env, legacy_env


def _books(n=12, overrides=None):
    books = [(list(DEFAULT_BIDS), list(DEFAULT_ASKS)) for _ in range(n)]
    for k, (bids, asks) in (overrides or {}).items():
        books[k] = (bids if bids is not None else list(DEFAULT_BIDS), asks if asks is not None else list(DEFAULT_ASKS))
    return books


def test_cancel_only_decrease_moves_queue_but_never_fills(tmp_path):
    # bid at 100.0 drops 10 -> 4 between rows 4 and 5; no trades at all
    books = _books(overrides={5: ([(100.0, 4.0), (99.9, 5.0), (99.8, 5.0)], None)})
    tape_env, legacy_env = _envs(tmp_path, books, trades=[])
    s = QueueState(q_ahead=3.0, own_qty_remaining=1.0)
    got = tape_env._evolve_resting(s, 100.0, "bid", 4, 5)
    assert got.filled_qty == 0.0
    assert got.q_ahead == pytest.approx(3.0 - 6.0 * 3.0 / 10.0)  # proportional cancel ahead of us
    legacy = legacy_env._evolve_resting(s, 100.0, "bid", 4, 5)
    assert legacy.filled_qty == pytest.approx(1.0)  # the original model filled us from cancels


def test_trades_at_price_drain_queue_then_fill(tmp_path):
    books = _books(overrides={5: ([(100.0, 4.0), (99.9, 5.0), (99.8, 5.0)], None)})
    trades = [(_in_interval(5), -1, 100.0, 6.0, 0)]
    tape_env, _ = _envs(tmp_path, books, trades)
    v_trade, v_cancel, q_p = tape_env._tape_fill_inputs(4, 5, 100.0, "bid")
    assert (v_trade, v_cancel, q_p) == (6.0, 0.0, 10.0)
    got = tape_env._evolve_resting(QueueState(q_ahead=3.0, own_qty_remaining=5.0), 100.0, "bid", 4, 5)
    assert got.q_ahead == 0.0
    assert got.filled_qty == pytest.approx(3.0)  # 6 traded: 3 ahead of us, 3 to us


def test_hidden_refill_trades_count_even_without_depth_decrease(tmp_path):
    # depth unchanged (new orders refilled what traded) but 5 traded at our price
    trades = [(_in_interval(5), -1, 100.0, 5.0, 0)]
    tape_env, legacy_env = _envs(tmp_path, _books(), trades)
    s = QueueState(q_ahead=3.0, own_qty_remaining=1.0)
    assert tape_env._evolve_resting(s, 100.0, "bid", 4, 5).filled_qty == pytest.approx(1.0)
    assert legacy_env._evolve_resting(s, 100.0, "bid", 4, 5).filled_qty == 0.0


def test_trade_through_volume_reaches_our_level_first_but_is_capped(tmp_path):
    # sweep: 100.0 and 99.9 consumed, prints at 99.9 (5) and beyond our 99.9 bid at 99.8 (1)
    books = _books(overrides={5: ([(99.8, 4.0), (99.7, 5.0)], None)})
    trades = [
        (_in_interval(5), -1, 100.0, 10.0, 0),
        (_in_interval(5), -1, 99.9, 5.0, 0),
        (_in_interval(5), -1, 99.8, 1.0, 0),
    ]
    tape_env, _ = _envs(tmp_path, books, trades)
    v_trade, v_cancel, _ = tape_env._tape_fill_inputs(4, 5, 99.9, "bid")
    assert v_trade == pytest.approx(6.0)  # 5 at our price + 1 beyond; the 10 at 100.0 is not ours
    assert v_cancel == 0.0  # level fully explained by trades
    got = tape_env._evolve_resting(QueueState(q_ahead=5.0, own_qty_remaining=2.0), 99.9, "bid", 4, 5)
    assert got.filled_qty == pytest.approx(1.0)  # only 1 left after the 5 ahead: capped, not "fill all"


def test_better_priced_order_inside_spread_fills_from_trades_beyond_it(tmp_path):
    # wide spread (100.0 / 100.4): our bid at 100.2 sits inside it, ahead of every real bid.
    # A taker who sold 2 at 100.0 would have hit our better-priced bid first.
    wide_asks = [(100.4, 10.0), (100.5, 5.0), (100.6, 5.0)]
    books = [(list(DEFAULT_BIDS), list(wide_asks)) for _ in range(12)]
    trades = [(_in_interval(5), -1, 100.0, 2.0, 0)]
    tape_env, legacy_env = _envs(tmp_path, books, trades)
    s = QueueState(q_ahead=0.0, own_qty_remaining=3.0)
    assert tape_env._evolve_resting(s, 100.2, "bid", 4, 5).filled_qty == pytest.approx(2.0)
    assert legacy_env._evolve_resting(s, 100.2, "bid", 4, 5).filled_qty == 0.0  # original: never fills


def test_wrong_side_and_rpi_trades_are_ignored(tmp_path):
    trades = [
        (_in_interval(5), 1, 100.0, 7.0, 0),   # taker BUY: hits asks, never our bid
        (_in_interval(5), -1, 100.0, 7.0, 1),  # RPI: not in the visible book
    ]
    tape_env, _ = _envs(tmp_path, _books(), trades)
    v_trade, v_cancel, _ = tape_env._tape_fill_inputs(4, 5, 100.0, "bid")
    assert (v_trade, v_cancel) == (0.0, 0.0)
    got = tape_env._evolve_resting(QueueState(q_ahead=0.0, own_qty_remaining=1.0), 100.0, "bid", 4, 5)
    assert got.filled_qty == 0.0


def test_out_of_view_level_freezes_queue_instead_of_counting_it_traded(tmp_path):
    # market moves up: our 99.8 bid falls below the deepest visible bid at row 5
    up_bids = [(100.3, 10.0), (100.2, 5.0), (100.1, 5.0)]
    up_asks = [(100.4, 10.0), (100.5, 5.0), (100.6, 5.0)]
    books = _books(overrides={5: (up_bids, up_asks)})
    tape_env, legacy_env = _envs(tmp_path, books, trades=[])
    s = QueueState(q_ahead=2.0, own_qty_remaining=1.0)
    got = tape_env._evolve_resting(s, 99.8, "bid", 4, 5)
    assert (got.q_ahead, got.filled_qty) == (2.0, 0.0)
    assert legacy_env._evolve_resting(s, 99.8, "bid", 4, 5).filled_qty == pytest.approx(1.0)


def test_level_gone_inside_visible_range_is_a_cancel(tmp_path):
    # 99.9 vanishes while 99.8 is still visible: the level was cancelled, not traded
    books = _books(overrides={5: ([(100.0, 10.0), (99.8, 5.0)], None)})
    tape_env, _ = _envs(tmp_path, books, trades=[])
    v_trade, v_cancel, q_p = tape_env._tape_fill_inputs(4, 5, 99.9, "bid")
    assert (v_trade, v_cancel, q_p) == (0.0, 5.0, 5.0)
    got = tape_env._evolve_resting(QueueState(q_ahead=5.0, own_qty_remaining=1.0), 99.9, "bid", 4, 5)
    assert (got.q_ahead, got.filled_qty) == (0.0, 0.0)


def test_interval_boundaries_match_snapshot_timestamps(tmp_path):
    trades = [
        ((T0 + 400) * 10, -1, 100.0, 1.0, 0),      # exactly at row 4 -> interval (3, 4]
        ((T0 + 400) * 10 + 1, -1, 100.0, 2.0, 0),  # just after row 4 -> interval (4, 5]
        ((T0 + 500) * 10, -1, 100.0, 4.0, 0),      # exactly at row 5 -> interval (4, 5]
    ]
    tape_env, _ = _envs(tmp_path, _books(), trades)
    assert tape_env._tape_fill_inputs(3, 4, 100.0, "bid")[0] == pytest.approx(1.0)
    assert tape_env._tape_fill_inputs(4, 5, 100.0, "bid")[0] == pytest.approx(6.0)


def test_missing_tape_file_fails_at_construction(tmp_path):
    data_dir = tmp_path / "l2"
    data_dir.mkdir()
    _write_day(data_dir / f"l2-BTCUSDT-{DATE}.parquet", _books())
    (tmp_path / "empty_tape").mkdir()
    with pytest.raises(FileNotFoundError, match="trade tape missing"):
        LOBExecutionEnv(data_dir=data_dir, horizon_ticks=8, lookback_ticks=2,
                        date_range=(DATE, DATE), trade_tape_dir=tmp_path / "empty_tape")


def test_tape_does_not_change_seed_to_window_resolution(tmp_path):
    tape_env, legacy_env = _envs(tmp_path, _books(n=40), trades=[], horizon_ticks=20)
    for seed in range(6):
        tape_env.reset(seed=seed)
        legacy_env.reset(seed=seed)
        fp = lambda e: (e._ticks[e._episode_start].ts, e.side, e.qty_total)
        assert fp(tape_env) == fp(legacy_env)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_twap_shadow_matches_real_twap_policy_with_tape(tmp_path, seed):
    """Same guard as test_twap_baseline_reward's exact-match test, in tape mode and with
    real maker fills happening: step() and the TWAP shadow must share one fill model."""
    n = 400
    trades = []
    # TWAP re-places every 10-tick slice behind a 10-lot queue, so trades must be big and
    # frequent enough to get through it within a slice
    for k in range(1, n):
        if k % 2 == 0:
            trades.append((_in_interval(k), -1, 100.0, 8.0, 0))  # sells hit the 100.0 bid
        else:
            trades.append((_in_interval(k), 1, 100.1, 8.0, 0))   # buys lift the 100.1 ask
    data_dir, tape_dir = tmp_path / "l2", tmp_path / "tape"
    data_dir.mkdir()
    tape_dir.mkdir()
    _write_day(data_dir / f"l2-BTCUSDT-{DATE}.parquet", _books(n=n))
    _write_tape(tape_dir / f"trades-{DATE}.npz", trades)
    env = LOBExecutionEnv(data_dir=data_dir, horizon_ticks=100, lookback_ticks=5, date_range=(DATE, DATE),
                          trade_tape_dir=tape_dir, reward_weights=RewardWeights(subtract_twap_baseline=True))
    result = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=100)
    maker_fills = [f for f in env._episode_fills if f["is_maker"]]
    assert maker_fills, "fixture should produce real passive fills, or this test proves nothing"
    assert env._twap_shadow_terminal_is_bps is not None
    assert result["is_result"].is_total_bps == pytest.approx(env._twap_shadow_terminal_is_bps, abs=1e-6)
