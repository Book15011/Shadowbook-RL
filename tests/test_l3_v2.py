"""L3 v2 switches (docs/REVIEW_PLAN.md D1-D8). Synthetic days and tapes with known contents;
every switch is checked on its own, plus the TWAP shadow with all of them on together.
Legacy (all switches off) is covered by the existing suite staying green and by the
real-data identity check recorded in REVIEW_PLAN."""
import numpy as np
import pytest
import yaml

from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
from src.envs.env_config import build_env, load_env_config
from src.envs.lob_execution_env import (
    BPS_OFFSET_GRID, LOBExecutionEnv, ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET,
)
from src.envs.reward import RewardWeights, step_reward_components
from src.envs.synthetic_l2 import SyntheticL2
from src.envs.wrappers import l2_target
from tests.test_lob_execution_env_tape import DATE, T0, _books, _in_interval, _write_day, _write_tape

ZERO = dict(alpha=0.0, lam=0.0, beta=0.0, gamma=0.0, delta=0.0, kappa=1.0, zeta=0.0)
HOLD = np.array([ORDER_TYPE_HOLD, 5, 0])


def _env(tmp_path, books, trades=(), horizon=8, lookback=2, **kw):
    d, t = tmp_path / "l2", tmp_path / "tape"
    d.mkdir(parents=True, exist_ok=True)
    t.mkdir(parents=True, exist_ok=True)
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", books)
    _write_tape(t / f"trades-{DATE}.npz", list(trades))
    return LOBExecutionEnv(data_dir=d, horizon_ticks=horizon, lookback_ticks=lookback,
                           date_range=(DATE, DATE), trade_tape_dir=t, **kw)


def _start(env, seed=0, side=1, qty=20.0):
    env.reset(seed=seed)
    env.side, env.qty_total, env.qty_remaining = side, qty, qty
    return env


# BTC-scale book: at ~100,000, 1 bps = 10.0 = 100 ticks. Levels 10 and 25 ticks behind.
BIG_BIDS = [(100000.0, 10.0), (99999.0, 5.0), (99997.5, 5.0)]
BIG_ASKS = [(100000.1, 10.0), (100001.1, 5.0), (100002.6, 5.0)]
BIG = [(list(BIG_BIDS), list(BIG_ASKS)) for _ in range(12)]


# ---- R-003 / D5: shared target function ---------------------------------------------

def test_l2_target_default_matches_original_and_end_of_window_shifts_one_window():
    assert l2_target(0, 3000, 50, 1.0) == 0.0  # original: nothing to target at tick 0 (R-003)
    assert l2_target(150, 3000, 50, 2.0) == pytest.approx(0.1)
    assert l2_target(0, 3000, 50, 1.0, end_of_window=True) == pytest.approx(50 / 3000)
    assert l2_target(2990, 3000, 50, 2.0, end_of_window=True) == 1.0  # clipped


# ---- D1: ceiling -------------------------------------------------------------------------

def test_ceiling_caps_orders_only_while_an_l2_target_is_set(tmp_path):
    env = _start(_env(tmp_path, BIG, target_ceiling_band=0.05))
    env.l2_target_slice_ratio_override = 0.10           # cap = (0.10 + 0.05) * 20 = 3
    env.step(np.array([ORDER_TYPE_MARKET, 5, 4]))
    assert env.qty_total - env.qty_remaining == pytest.approx(3.0)
    env2 = _start(_env(tmp_path / "b", BIG, target_ceiling_band=0.05))
    env2.step(np.array([ORDER_TYPE_MARKET, 5, 4]))        # no L2 target -> no ceiling
    assert env2.qty_total - env2.qty_remaining == pytest.approx(20.0)


def test_ceiling_also_caps_resting_order_size(tmp_path):
    env = _start(_env(tmp_path, BIG, target_ceiling_band=0.05))
    env.l2_target_slice_ratio_override = 0.10
    env.step(np.array([ORDER_TYPE_LIMIT, 5, 4]))
    assert env._resting.own_qty_remaining == pytest.approx(3.0)


# ---- D4: forced completion ------------------------------------------------------------

def test_force_complete_sweeps_remainder_at_horizon_and_flags_beyond_depth(tmp_path):
    env = _start(_env(tmp_path, BIG, force_complete_at_horizon=True), qty=25.0)
    while True:
        _, _, term, trunc, info = env.step(HOLD)
        if term or trunc:
            break
    assert env.qty_remaining == 0.0
    assert info["forced_complete_qty"] == pytest.approx(25.0)
    assert info["forced_beyond_depth_qty"] == pytest.approx(5.0)  # 20 visible on the ask side
    assert info["implementation_shortfall"].fill_ratio == pytest.approx(1.0)
    legacy = _start(_env(tmp_path / "b", BIG), qty=25.0)
    while True:
        _, _, term, trunc, info = legacy.step(HOLD)
        if term or trunc:
            break
    assert info["implementation_shortfall"].fill_ratio == 0.0  # original: left unfilled


# ---- D2/D3: lag penalty ------------------------------------------------------------------

def test_lag_reference_interpolates_across_the_window_and_urgency_scales_it(tmp_path):
    rw = RewardWeights(**ZERO, use_lag_penalty=True, lam_lag=1.0, urgency_scales_lag=True)
    env = _start(_env(tmp_path, _books(n=80), horizon=60, reward_weights=rw))
    env.l2_target_slice_ratio_override = 0.5
    env.l2_urgency = 1.0
    _, r, *_ = env.step(HOLD)
    assert env._last_schedule_lag == pytest.approx(0.5 / 50)        # 1/50 of the way to 0.5
    assert r == pytest.approx(-1.0 * 4.0 * (0.5 / 50) ** 2)        # u=1 -> 4x
    for _ in range(49):
        env.step(HOLD)
    assert env._last_schedule_lag == pytest.approx(0.5)             # reached by window end


def test_lag_component_formula_and_r_inv_replaced():
    base = dict(side=1, fills=[], arrival_price=100.0, mid_price=100.0, qty_remaining=10.0,
                qty_total=10.0, dt=0.1, l1_risk_score=0.0, canceled_via_market=False,
                canceled_via_replace=False, queue_ahead_at_cancel=None, queue_at_level=None)
    on = RewardWeights(use_lag_penalty=True, lam_lag=2.0, urgency_scales_lag=True)
    c = step_reward_components(on, schedule_lag=0.1, urgency=0.0, **base)
    assert c["r_inv"] == 0.0 and c["r_lag"] == pytest.approx(-2.0 * 0.25 * 0.01)
    off = step_reward_components(RewardWeights(), schedule_lag=0.1, urgency=0.0, **base)
    assert off["r_lag"] == 0.0 and off["r_inv"] < 0.0


# ---- D6: dense mark-to-market IS -------------------------------------------------------

def test_dense_mtm_rewards_telescope_exactly_to_minus_kappa_is(tmp_path):
    trades = [(_in_interval(k), -1 if k % 2 else 1, 100.0 if k % 2 else 100.1, 4.0, 0) for k in range(1, 40)]
    rw = RewardWeights(**dict(ZERO, kappa=1.7), dense_mtm_is=True)
    env = _env(tmp_path, _books(n=40), trades, horizon=30, reward_weights=rw, force_complete_at_horizon=True)
    rng = np.random.default_rng(0)
    for seed in range(4):
        env.reset(seed=seed)
        total = 0.0
        while True:
            a = np.array([rng.integers(4), rng.integers(11), rng.integers(5)])
            _, r, term, trunc, info = env.step(a)
            total += r
            if term or trunc:
                break
        assert total == pytest.approx(-1.7 * info["implementation_shortfall"].is_total_bps, abs=1e-9)


def test_dense_mtm_and_twap_baseline_cannot_be_combined(tmp_path):
    with pytest.raises(ValueError, match="cannot be combined"):
        _env(tmp_path, _books(), reward_weights=RewardWeights(dense_mtm_is=True, subtract_twap_baseline=True))


# ---- D7: offsets in bps ------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 1, 2, 3, 4, 5])
def test_bps_passive_price_is_never_less_passive_than_asked(tmp_path, idx):
    env = _start(_env(tmp_path, BIG, offset_mode="bps"), side=1)
    tick = env._current_tick()
    env.step(np.array([ORDER_TYPE_LIMIT, idx, 0]))
    want = tick.best_bid - abs(BPS_OFFSET_GRID[idx]) * tick.mid_price / 1e4
    assert env._resting_price <= want + 1e-6
    assert env._resting_price > want - 0.1 - 1e-6  # within one tick of it


def test_bps_out_of_view_placement_seeds_median_visible_size(tmp_path):
    env = _start(_env(tmp_path, BIG, offset_mode="bps"), side=1)
    env.step(np.array([ORDER_TYPE_LIMIT, 1, 0]))  # -1 bps = 100 ticks back: beyond 3 levels
    assert env._resting.q_ahead == pytest.approx(5.0)  # median of (10, 5, 5)
    assert env._oov_seeded_placements == 1


def test_bps_positive_offset_is_capped_ioc_and_never_rests(tmp_path):
    env = _start(_env(tmp_path, BIG, offset_mode="bps"), side=1, qty=30.0)
    _, _, _, _, info = env.step(np.array([ORDER_TYPE_LIMIT, 6, 4]))  # +0.1 bps = 10 ticks
    prices = sorted(f["price"] for f in info["fills_this_step"])
    assert prices == pytest.approx([100000.1, 100001.1])  # 100002.6 is beyond the cap
    assert env.qty_remaining == pytest.approx(15.0)
    assert env._resting is None


def test_bps_index_5_is_the_touch_like_tick_mode(tmp_path):
    a = _start(_env(tmp_path, BIG, offset_mode="bps"))
    b = _start(_env(tmp_path / "b", BIG))
    a.step(np.array([ORDER_TYPE_LIMIT, 5, 2]))
    b.step(np.array([ORDER_TYPE_LIMIT, 5, 2]))
    assert a._resting_price == b._resting_price and a._resting.q_ahead == b._resting.q_ahead


# ---- D5: synthetic L2 ------------------------------------------------------------------

def test_synthetic_l2_sets_targets_like_frozen_wrapper_and_keeps_env_rng(tmp_path):
    env = _env(tmp_path, _books(n=400), horizon=200)
    syn = SyntheticL2(env, ticks_per_window=50, neutral_episode_prob=0.0, resample_prob=1.0)
    syn.reset(seed=7)
    fp = (env._ticks[env._episode_start].ts, env.side, env.qty_total)
    m0 = syn._mult
    # like FrozenL3Wrapper.reset(): neutral until the first step applies the first window
    assert env.l2_target_slice_ratio_override is None and env.l2_urgency == 0.5
    syn.step(HOLD)
    assert env.l2_target_slice_ratio_override == pytest.approx(l2_target(0, 200, 50, m0, end_of_window=True))
    for _ in range(49):
        syn.step(HOLD)
    syn.step(HOLD)  # first step of window 2 applies the new draw
    assert env.l2_target_slice_ratio_override == pytest.approx(l2_target(50, 200, 50, syn._mult, end_of_window=True))
    plain = _env(tmp_path / "b", _books(n=400), horizon=200)
    plain.reset(seed=7)
    assert (plain._ticks[plain._episode_start].ts, plain.side, plain.qty_total) == fp


def test_synthetic_l2_neutral_share_and_reproducibility(tmp_path):
    env = _env(tmp_path, _books(n=400), horizon=200)
    syn = SyntheticL2(env, neutral_episode_prob=0.2)
    neutral = 0
    for s in range(400):
        syn.reset(seed=s)
        neutral += (syn._mult, syn._urg) == (1.0, 0.5)
    assert 0.12 < neutral / 400 < 0.28
    syn.reset(seed=11)
    first = (syn._mult, syn._urg)
    syn.reset(seed=11)
    assert (syn._mult, syn._urg) == first


# ---- D8: tape flow features ---------------------------------------------------------------

def test_tape_flow_features_use_real_trades_and_compute_cancel_add_ratio(tmp_path):
    books = _books(overrides={5: ([(100.0, 4.0), (99.9, 5.0), (99.8, 5.0)], None)})
    trades = [(_in_interval(k), 1, 100.1, 1.0, 0) for k in range(1, 12)]  # buys only
    env = _env(tmp_path, books, trades, tape_flow_features=True)
    obs, _ = env.reset(seed=0)
    assert env._flow5s_series[3] == pytest.approx(1.0, abs=1e-6)  # all taker buys
    assert env._car_bid_series[5] == pytest.approx(5.0)           # 6 cancelled, nothing added
    assert env._car_ask_series[5] == 0.0
    legacy = _env(tmp_path / "b", books, trades)
    obs_l, _ = legacy.reset(seed=0)
    assert obs_l[10] == 0.0 and obs_l[11] == 0.0


def test_tape_flow_features_require_the_tape(tmp_path):
    d = tmp_path / "l2"
    d.mkdir()
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", _books())
    with pytest.raises(ValueError, match="needs trade_tape_dir"):
        LOBExecutionEnv(data_dir=d, horizon_ticks=8, lookback_ticks=2, date_range=(DATE, DATE),
                        tape_flow_features=True)


# ---- env config ----------------------------------------------------------------------------

def test_env_config_round_trip_and_unknown_keys(tmp_path):
    _env(tmp_path, BIG)  # writes the day + tape
    cfg = {"env": {"data_dir": str(tmp_path / "l2"), "trade_tape_dir": str(tmp_path / "tape"),
                   "offset_mode": "bps", "force_complete_at_horizon": True, "target_ceiling_band": 0.05},
           "reward": {"dense_mtm_is": True, "zeta": 0.01}, "l2_target_end_of_window": True}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = build_env(load_env_config(p), date_range=(DATE, DATE), horizon_ticks=8, lookback_ticks=2)
    assert env.offset_mode == "bps" and env.force_complete_at_horizon and env.target_ceiling_band == 0.05
    assert env.reward_weights.dense_mtm_is and env.reward_weights.zeta == 0.01
    p.write_text(yaml.safe_dump({"env": {"offset_mod": "bps"}}))
    with pytest.raises(ValueError, match="unknown env keys"):
        load_env_config(p)
    p.write_text(yaml.safe_dump({"reward": {"lamlag": 1}}))
    with pytest.raises(ValueError, match="unknown reward keys"):
        load_env_config(p)


def test_repo_v2_config_loads():
    cfg = load_env_config("configs/env_l3_v2.yaml")
    assert cfg["env"]["offset_mode"] == "bps" and cfg["synthetic_l2"]["enabled"]


# ---- all switches together: TWAP shadow == real TWAP policy --------------------------------

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_twap_shadow_matches_real_twap_with_all_switches_on(tmp_path, seed):
    n = 400
    trades = [(_in_interval(k), -1 if k % 2 == 0 else 1, 100.0 if k % 2 == 0 else 100.1, 8.0, 0) for k in range(1, n)]
    rw = RewardWeights(subtract_twap_baseline=True, use_lag_penalty=True, lam_lag=0.033,
                       urgency_scales_lag=True, zeta=0.01)
    env = _env(tmp_path, _books(n=n), trades, horizon=100, lookback=5, reward_weights=rw,
               offset_mode="bps", force_complete_at_horizon=True, target_ceiling_band=0.05,
               tape_flow_features=True)
    result = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=100)
    assert result["is_result"].is_total_bps == pytest.approx(env._twap_shadow_terminal_is_bps, abs=1e-6)


# ---- review fixes (2026-11-24) and review-identified test gaps ------------------------------

def _drift_books(n):
    """mid moves up one tick every row, so the opportunity term is non-zero."""
    out = []
    for i in range(n):
        b = round(100.0 + 0.1 * i, 1)
        out.append(([(b, 10.0), (round(b - 0.1, 1), 5.0)], [(round(b + 0.1, 1), 10.0), (round(b + 0.2, 1), 5.0)]))
    return out


def test_dense_mtm_telescopes_with_a_moving_mid(tmp_path):
    books = _drift_books(40)
    trades = [(_in_interval(k), -1, books[k - 1][0][0][0], 3.0, 0) for k in range(1, 40)]
    rw = RewardWeights(**ZERO, dense_mtm_is=True)
    env = _env(tmp_path, books, trades, horizon=30, reward_weights=rw, force_complete_at_horizon=True)
    rng = np.random.default_rng(1)
    for seed in range(4):
        env.reset(seed=seed)
        total = 0.0
        while True:
            _, r, term, trunc, info = env.step(np.array([rng.integers(4), rng.integers(11), rng.integers(5)]))
            total += r
            if term or trunc:
                break
        isr = info["implementation_shortfall"]
        assert total == pytest.approx(-isr.is_total_bps, abs=1e-9)


def test_forced_sweep_extends_book_beyond_visible_depth(tmp_path):
    env = _start(_env(tmp_path, BIG, force_complete_at_horizon=True), qty=25.0)
    while True:
        _, _, term, trunc, info = env.step(HOLD)
        if term or trunc:
            break
    beyond = [f for f in env._episode_fills if f.get("beyond_depth")]
    span, visible = 100002.6 - 100000.1, 20.0
    assert beyond and beyond[0]["price"] == pytest.approx(100002.6 + span * (5.0 / visible) / 2)


def test_forced_fills_pay_r_slip_like_voluntary_fills_when_dense_is_off(tmp_path):
    rw = RewardWeights(**dict(ZERO, alpha=1.0, kappa=0.0))
    env = _start(_env(tmp_path, BIG, force_complete_at_horizon=True, reward_weights=rw), qty=15.0)
    while True:
        _, r, term, trunc, _ = env.step(HOLD)
        if term or trunc:
            break
    forced = [f for f in env._episode_fills if f.get("forced")]
    want = sum(-1.0 * (f["price"] - env.arrival_price) / env.arrival_price * (f["qty"] / 15.0) * 1e4 for f in forced)
    assert want < 0 and r == pytest.approx(want)


def test_lag_reference_drops_immediately_when_l2_lowers_target(tmp_path):
    rw = RewardWeights(**ZERO, use_lag_penalty=True, lam_lag=1.0)
    env = _start(_env(tmp_path, _books(n=200), horizon=150, reward_weights=rw))
    env.l2_target_slice_ratio_override = 0.5
    for _ in range(50):
        env.step(HOLD)
    assert env._last_schedule_lag == pytest.approx(0.5)
    env.l2_target_slice_ratio_override = 0.3   # L2 lowers its target
    env.step(HOLD)
    assert env._last_schedule_lag == pytest.approx(0.3)   # not ramping down from 0.5
    env.l2_target_slice_ratio_override = 0.6   # raise: ramps from 0.3
    env.step(HOLD)
    assert env._last_schedule_lag == pytest.approx(0.3 + 0.3 / 50)


def test_ceiling_caps_cancel_replace_and_trims_resting_when_target_drops(tmp_path):
    env = _start(_env(tmp_path, BIG, target_ceiling_band=0.05))
    env.l2_target_slice_ratio_override = 0.5      # cap = 0.55 * 20 = 11
    env.step(np.array([ORDER_TYPE_LIMIT, 5, 4]))
    assert env._resting.own_qty_remaining == pytest.approx(11.0)
    env.l2_target_slice_ratio_override = 0.2      # cap = 0.25 * 20 = 5 -> trimmed
    env.step(HOLD)
    assert env._resting.own_qty_remaining == pytest.approx(5.0)
    env.l2_target_slice_ratio_override = 0.1
    env.step(np.array([3, 5, 4]))                  # CANCEL_REPLACE, full size asked
    assert env._resting.own_qty_remaining == pytest.approx(3.0)
    env.l2_target_slice_ratio_override = 0.0      # cap = 0.05 * 20 = 1 -> trimmed to 1
    env.step(HOLD)
    assert env._resting.own_qty_remaining == pytest.approx(1.0)


def test_ceiling_never_places_dust_orders(tmp_path):
    env = _start(_env(tmp_path, BIG, target_ceiling_band=1e-5))
    env.l2_target_slice_ratio_override = 0.0      # cap = 2e-4 < 0.1% of 20 -> zero
    env.step(np.array([ORDER_TYPE_LIMIT, 5, 4]))
    assert env._resting is None


def test_out_of_view_queue_is_reconciled_when_level_becomes_visible(tmp_path):
    books = [(list(BIG_BIDS), list(BIG_ASKS)) for _ in range(12)]
    for k in range(4, 12):
        books[k] = (list(BIG_BIDS) + [(99989.9, 50.0)], list(BIG_ASKS))
    env = _start(_env(tmp_path, books, offset_mode="bps"))
    env.step(np.array([ORDER_TYPE_LIMIT, 1, 0]))   # -1 bps -> 99989.9, out of view at start
    assert env._resting_price == pytest.approx(99989.9) and env._resting.q_ahead == pytest.approx(5.0)
    for _ in range(4):
        env.step(HOLD)
    assert env._resting.q_ahead == pytest.approx(50.0)  # real visible size, not the guess


def test_bps_sell_side_passive_and_ioc(tmp_path):
    env = _start(_env(tmp_path, BIG, offset_mode="bps"), side=-1)
    tick = env._current_tick()
    env.step(np.array([ORDER_TYPE_LIMIT, 3, 0]))   # -0.25 bps passive sell
    want = tick.best_ask + 0.25 * tick.mid_price / 1e4
    assert want - 1e-6 <= env._resting_price < want + 0.1 + 1e-6
    env2 = _start(_env(tmp_path / "b", BIG, offset_mode="bps"), side=-1, qty=30.0)
    _, _, _, _, info = env2.step(np.array([ORDER_TYPE_LIMIT, 6, 4]))  # +0.1 bps IOC sell
    assert sorted(f["price"] for f in info["fills_this_step"]) == pytest.approx([99999.0, 100000.0])
    assert env2._resting is None


def test_tape_cancel_add_ratio_aligns_trades_with_the_previous_touch(tmp_path):
    books = _books(overrides={5: ([(100.0, 4.0), (99.9, 5.0), (99.8, 5.0)], None)})
    traded = _env(tmp_path, books, [(_in_interval(5), -1, 100.0, 6.0, 0)], tape_flow_features=True)
    traded.reset(seed=0)
    assert traded._car_bid_series[5] == 0.0        # the 6 that left the touch were traded
    late = _env(tmp_path / "b", books, [(_in_interval(6), -1, 100.0, 6.0, 0)], tape_flow_features=True)
    late.reset(seed=0)
    assert late._car_bid_series[5] == pytest.approx(5.0)  # trade in the next interval: cancels


def test_twap_shadow_matches_real_twap_when_forced_sweep_runs(tmp_path):
    n = 400
    thin = [([(100.0, 1.0), (99.9, 1.0)], [(100.1, 1.0), (100.2, 1.0)]) for _ in range(n)]
    # qty 40-80 vs at most 2 fillable per slice-end MARKET (10 per episode): a remainder is certain
    env = _env(tmp_path, thin, [], horizon=100, lookback=5, min_size_mult=20.0, max_size_mult=40.0,
               reward_weights=RewardWeights(subtract_twap_baseline=True), force_complete_at_horizon=True,
               offset_mode="bps")
    ran = 0
    for seed in range(1, 6):
        result = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=100)
        assert result["is_result"].is_total_bps == pytest.approx(env._twap_shadow_terminal_is_bps, abs=1e-6)
        ran += env._forced_complete_qty > 0
    assert ran > 0, "fixture must exercise the forced sweep in both paths"


def test_synthetic_l2_first_observation_matches_neutral_reset(tmp_path):
    env = _env(tmp_path, _books(n=400), horizon=200)
    syn = SyntheticL2(env, neutral_episode_prob=0.0)
    obs_syn, _ = syn.reset(seed=4)
    plain = _env(tmp_path / "b", _books(n=400), horizon=200)
    plain.l2_target_slice_ratio_override, plain.l2_urgency = None, 0.5
    obs_plain, _ = plain.reset(seed=4)
    assert np.array_equal(obs_syn, obs_plain)


def test_env_config_rejects_wrong_types_and_mismatched_windows(tmp_path):
    p = tmp_path / "c.yaml"
    for bad, msg in [
        ({"reward": {"lam_lag": "1e-2"}}, "must be a number"),
        ({"reward": {"dense_mtm_is": "true"}}, "must be true/false"),
        ({"env": {"offset_grid_bps": [0, 1, 2]}}, "offset_grid_bps"),
        ({"env": {"schedule_window_ticks": 40}, "synthetic_l2": {"ticks_per_window": 50}}, "must match"),
    ]:
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError, match=msg):
            load_env_config(p)


def test_maker_taker_fees_are_charged_per_fill_and_flat_path_unchanged():
    from src.envs.reward import compute_implementation_shortfall
    fills = [{"price": 100.0, "qty": 2.0, "is_maker": True}, {"price": 100.0, "qty": 3.0, "is_maker": False}]
    kw = dict(side=1, fills=fills, qty_total=10.0, arrival_price=100.0, terminal_mid_price=100.0)
    split = compute_implementation_shortfall(**kw, fee_bps_per_fill=1.0, maker_fee_bps=2.0, taker_fee_bps=5.5)
    assert split.fees_bps == pytest.approx((2 * 2.0 + 3 * 5.5) / 10)
    flat = compute_implementation_shortfall(**kw, fee_bps_per_fill=1.0)
    assert flat.fees_bps == pytest.approx(1.0 * 0.5)


def test_fee_split_needs_both_sides(tmp_path):
    with pytest.raises(ValueError, match="both maker_fee_bps and taker_fee_bps"):
        _env(tmp_path, _books(), maker_fee_bps=2.0)


def test_dense_mtm_telescopes_with_maker_taker_fees(tmp_path):
    # steady two-sided flow so resting orders fill (maker) while random MARKETs take (taker)
    trades = [(_in_interval(k), -1 if k % 2 else 1, 100.0 if k % 2 else 100.1, 20.0, 0) for k in range(1, 40)]
    rw = RewardWeights(**ZERO, dense_mtm_is=True)
    env = _env(tmp_path, _books(n=40), trades, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
               maker_fee_bps=2.0, taker_fee_bps=5.5)
    rng = np.random.default_rng(2)
    makers = takers = 0
    for seed in range(5):
        env.reset(seed=seed)
        total = 0.0
        while True:
            _, r, term, trunc, info = env.step(np.array([rng.integers(4), rng.integers(11), rng.integers(5)]))
            total += r
            if term or trunc:
                break
        makers += any(f.get("is_maker") for f in env._episode_fills)
        takers += any(not f.get("is_maker") for f in env._episode_fills)
        assert total == pytest.approx(-info["implementation_shortfall"].is_total_bps, abs=1e-9)
        # the env really charges split fees (not just self-consistently)
        mq = sum(f["qty"] for f in env._episode_fills if f.get("is_maker"))
        tq = sum(f["qty"] for f in env._episode_fills if not f.get("is_maker"))
        assert info["implementation_shortfall"].fees_bps == pytest.approx((2.0 * mq + 5.5 * tq) / env.qty_total)
    assert makers and takers, "fixture should produce both maker and taker fills"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_twap_shadow_matches_real_twap_with_maker_taker_fees(tmp_path, seed):
    n = 400
    # thin flow: some passive fills, but slices still need their slice-end MARKET (taker)
    trades = [(_in_interval(k), -1 if k % 2 == 0 else 1, 100.0 if k % 2 == 0 else 100.1, 3.0, 0) for k in range(1, n)]
    env = _env(tmp_path, _books(n=n), trades, horizon=100, lookback=5,
               reward_weights=RewardWeights(subtract_twap_baseline=True), force_complete_at_horizon=True,
               offset_mode="bps", maker_fee_bps=2.0, taker_fee_bps=5.5)
    result = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=100)
    assert any(f["is_maker"] for f in env._episode_fills) and any(not f["is_maker"] for f in env._episode_fills)
    assert result["is_result"].is_total_bps == pytest.approx(env._twap_shadow_terminal_is_bps, abs=1e-6)
    mq = sum(f["qty"] for f in env._episode_fills if f["is_maker"])
    tq = sum(f["qty"] for f in env._episode_fills if not f["is_maker"])
    assert result["is_result"].fees_bps == pytest.approx((2.0 * mq + 5.5 * tq) / env.qty_total)
    flat = _env(tmp_path / "flat", _books(n=n), trades, horizon=100, lookback=5,
                reward_weights=RewardWeights(subtract_twap_baseline=True), force_complete_at_horizon=True,
                offset_mode="bps")
    flat_r = run_episode(flat, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=100)["is_result"]
    assert flat_r.fees_bps == pytest.approx(1.0 * flat_r.fill_ratio)  # flat path unchanged
    assert result["is_result"].is_total_bps > flat_r.is_total_bps    # split fees cost more here


def test_env_config_fee_keys_validated(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"env": {"maker_fee_bps": 2.0}}))
    with pytest.raises(ValueError, match="set together"):
        load_env_config(p)
    for bad in ({"maker_fee_bps": "2", "taker_fee_bps": 5.5}, {"maker_fee_bps": None, "taker_fee_bps": 5.5},
                {"maker_fee_bps": -1.0, "taker_fee_bps": 5.5}, {"fee_bps_per_fill": None}):
        p.write_text(yaml.safe_dump({"env": bad}))
        with pytest.raises(ValueError, match="must be a number"):
            load_env_config(p)
    p.write_text(yaml.safe_dump({"env": {"maker_fee_bps": 2.0, "taker_fee_bps": 5.5, "fee_bps_per_fill": 1.0}}))
    with pytest.raises(ValueError, match="unused"):
        load_env_config(p)


def test_env_config_paths_for_checkpoints():
    from src.envs.env_config import check_vecnormalize_pairing, env_config_for_checkpoint
    assert env_config_for_checkpoint("models/l3_checkpoints/l3_ppo_runA_250000_steps.zip").name == "l3_ppo_runA_env_config.yaml"
    assert env_config_for_checkpoint("models/l3_executioner_v1_runA.zip").name == "l3_executioner_v1_runA_env_config.yaml"
    check_vecnormalize_pairing("x/l3_ppo_runA_250000_steps.zip", "x/l3_ppo_runA_vecnormalize_250000_steps.pkl")
    with pytest.raises(ValueError, match="not a saved pair"):
        check_vecnormalize_pairing("x/l3_ppo_runA_250000_steps.zip", "x/l3_ppo_runA_vecnormalize_500000_steps.pkl")


# ---- R-014: dense potential values unfilled qty at its cost of finishing ---------------

FLOW = [(_in_interval(k), -1 if k % 2 else 1, 100.0 if k % 2 else 100.1, 20.0, 0) for k in range(1, 40)]


def _run_random(env, rng, seed):
    env.reset(seed=seed)
    phi0, total, rewards = env._mtm_prev_phi, 0.0, []
    while True:
        n_before = len(env._episode_fills)
        _, r, term, trunc, info = env.step(np.array([rng.integers(4), rng.integers(11), rng.integers(5)]))
        rewards.append((r, env._episode_fills[n_before:]))
        total += r
        if term or trunc:
            return phi0, total, rewards, info


@pytest.mark.parametrize("mark", ["touch", "liquidation"])
@pytest.mark.parametrize("books", ["flat", "drift"])
def test_completion_mark_telescopes_to_minus_kappa_is_minus_phi0(tmp_path, mark, books):
    b = _books(n=40) if books == "flat" else _drift_books(40)
    rw = RewardWeights(**dict(ZERO, kappa=1.3), dense_mtm_is=True)
    env = _env(tmp_path, b, FLOW, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
               maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark=mark)
    rng = np.random.default_rng(3)
    for seed in range(5):
        phi0, total, _, info = _run_random(env, rng, seed)
        assert phi0 < 0.0                                   # the whole order still to finish
        assert env._mtm_prev_phi == pytest.approx(-1.3 * info["implementation_shortfall"].is_total_bps, abs=1e-9)
        assert total == pytest.approx(-1.3 * info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)


def test_touch_mark_pays_maker_savings_now_and_makes_taker_fills_neutral(tmp_path):
    # constant book: mid = arrival = 100.05, touch 0.05 away. Each step's reward must be
    # kappa/Q * sum_fills x * (C_touch - cost of that fill), C_touch = half spread + taker fee.
    rw = RewardWeights(**ZERO, dense_mtm_is=True)
    env = _env(tmp_path, _books(n=40), FLOW, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
               maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark="touch")
    rng = np.random.default_rng(4)
    saw_maker = saw_taker = 0
    for seed in range(6):
        _, _, rewards, _ = _run_random(env, rng, seed)
        arr, s = env.arrival_price, env.side
        c_touch = s * ((100.1 if s == 1 else 100.0) - 100.05) / arr * 1e4 + 5.5
        for r, fills in rewards:
            want = sum(f["qty"] * (c_touch - s * (f["price"] - 100.05) / arr * 1e4 - (2.0 if f["is_maker"] else 5.5))
                       for f in fills) / env.qty_total
            assert r == pytest.approx(want, abs=1e-9)
            for f in fills:
                if f["is_maker"]:
                    saw_maker += 1
                    assert r > 0.0                          # passive fill pays at once
                elif not f.get("forced") and f["price"] in (100.0, 100.1):
                    saw_taker += 1
            if not fills:
                assert r == pytest.approx(0.0, abs=1e-12)   # waiting is no longer a free gain
    assert saw_maker and saw_taker


def test_liquidation_mark_prices_the_forced_sweep_so_the_last_step_has_no_hidden_cost(tmp_path):
    # 25 to buy, 20 visible: hold all episode. "liquidation" marks the remainder at the sweep's
    # own price, so on a constant book every step (sweep included) pays 0; "touch" hides the
    # depth cost until the final step.
    rw = RewardWeights(**ZERO, dense_mtm_is=True)
    out = {}
    for mark in ("touch", "liquidation"):
        env = _env(tmp_path / mark, BIG, horizon=8, reward_weights=rw, force_complete_at_horizon=True,
                   maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark=mark)
        env.reset(seed=0)
        env.side, env.qty_total, env.qty_remaining = 1, 25.0, 25.0
        env._mtm_prev_phi = env._mtm_phi(env._ticks[env._tick_idx])
        rs = []
        while True:
            _, r, term, trunc, info = env.step(HOLD)
            rs.append(r)
            if term or trunc:
                break
        assert info["forced_beyond_depth_qty"] == pytest.approx(5.0)
        out[mark] = rs
    assert all(r == pytest.approx(0.0, abs=1e-9) for r in out["liquidation"])
    assert all(r == pytest.approx(0.0, abs=1e-9) for r in out["touch"][:-1]) and out["touch"][-1] < -1e-6


def test_completion_mark_none_is_the_original_potential(tmp_path):
    rw = RewardWeights(**ZERO, dense_mtm_is=True)
    a = _env(tmp_path / "a", _books(n=40), FLOW, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
             maker_fee_bps=2.0, taker_fee_bps=5.5)
    b = _env(tmp_path / "b", _books(n=40), FLOW, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
             maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark="none")
    for seed in range(3):
        ra = _run_random(a, np.random.default_rng(seed), seed)
        rb = _run_random(b, np.random.default_rng(seed), seed)
        assert ra[0] == rb[0] == 0.0
        assert [r for r, _ in ra[2]] == [r for r, _ in rb[2]]


def test_completion_mark_validation(tmp_path):
    with pytest.raises(ValueError, match="none/touch/liquidation"):
        _env(tmp_path, _books(), reward_weights=RewardWeights(dense_mtm_is=True), mtm_completion_mark="mid")
    with pytest.raises(ValueError, match="dense_mtm_is"):
        _env(tmp_path / "b", _books(), mtm_completion_mark="touch")
    with pytest.raises(ValueError, match="force_complete_at_horizon"):
        _env(tmp_path / "c", _books(), reward_weights=RewardWeights(dense_mtm_is=True), mtm_completion_mark="touch")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"env": {"mtm_completion_mark": "touch"}}))
    with pytest.raises(ValueError, match="dense_mtm_is"):
        load_env_config(p)
    p.write_text(yaml.safe_dump({"env": {"mtm_completion_mark": "bogus"}, "reward": {"dense_mtm_is": True}}))
    with pytest.raises(ValueError, match="none/touch/liquidation"):
        load_env_config(p)
    p.write_text(yaml.safe_dump({"env": {"mtm_completion_mark": "touch"}, "reward": {"dense_mtm_is": True}}))
    with pytest.raises(ValueError, match="force_complete_at_horizon"):
        load_env_config(p)
    p.write_text(yaml.safe_dump({"env": {"mtm_completion_mark": "liquidation", "force_complete_at_horizon": True},
                                 "reward": {"dense_mtm_is": True}}))
    assert load_env_config(p)["env"]["mtm_completion_mark"] == "liquidation"


# ---- R-016: the forced sweep completes the order, so the episode terminates ------------

def test_forced_sweep_terminates_the_episode_and_legacy_still_truncates(tmp_path):
    env = _start(_env(tmp_path, BIG, force_complete_at_horizon=True), qty=5.0)
    while True:
        _, _, term, trunc, _ = env.step(HOLD)
        if term or trunc:
            break
    assert term and trunc and env.qty_remaining == 0.0
    legacy = _start(_env(tmp_path / "b", BIG), qty=5.0)
    while True:
        _, _, term, trunc, _ = legacy.step(HOLD)
        if term or trunc:
            break
    assert trunc and not term and legacy.qty_remaining == 5.0


# ---- D9: L3 decides every k ticks --------------------------------------------------------

from src.envs.decision_interval import DecisionInterval  # noqa: E402


def _record_actions(env):
    seen = []
    inner = env.step

    def _s(a):
        seen.append(tuple(int(x) for x in np.asarray(a).ravel()))
        return inner(a)
    env.step = _s
    return seen


def test_decision_interval_applies_action_once_then_holds_and_stops_at_the_end(tmp_path):
    env = _start(_env(tmp_path, BIG, horizon=8, force_complete_at_horizon=True), qty=5.0)
    seen = _record_actions(env)
    w = DecisionInterval(env, 5)
    _, _, term, trunc, info = w.step(np.array([ORDER_TYPE_LIMIT, 5, 0]))
    assert seen == [(ORDER_TYPE_LIMIT, 5, 0)] + [tuple(HOLD)] * 4 and info["decision_ticks"] == 5
    assert not (term or trunc) and info["ticks_elapsed"] == 5
    _, _, term, trunc, info = w.step(np.array([ORDER_TYPE_HOLD, 5, 0]))
    assert info["decision_ticks"] == 3 and (term or trunc) and len(seen) == 8  # horizon 8: 5 + 3 ticks


def test_decision_interval_rewards_sum_ticks_and_dense_sum_still_telescopes(tmp_path):
    rw = RewardWeights(**dict(ZERO, kappa=1.3), dense_mtm_is=True)
    mk = lambda p: _env(p, _books(n=40), FLOW, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
                        maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark="touch")
    a, b = mk(tmp_path / "a"), mk(tmp_path / "b")
    w = DecisionInterval(b, 4)
    rng = np.random.default_rng(7)
    for seed in range(4):
        a.reset(seed=seed)
        w.reset(seed=seed)
        phi0, total_w, per_tick = b._mtm_prev_phi, 0.0, 0.0
        while True:
            act = np.array([rng.integers(4), rng.integers(11), rng.integers(5)])
            _, r, term, trunc, info = w.step(act)
            total_w += r
            # replay the same block on the unwrapped twin, tick by tick
            for j in range(info["decision_ticks"]):
                _, ra, ta, ua, ia = a.step(act if j == 0 else HOLD)
                per_tick += ra
            if term or trunc:
                break
        assert total_w == pytest.approx(per_tick, abs=1e-12)
        assert ia["implementation_shortfall"].is_total_bps == info["implementation_shortfall"].is_total_bps
        assert total_w == pytest.approx(-1.3 * info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)


def test_decision_interval_keeps_synthetic_l2_targets_on_the_same_ticks(tmp_path):
    def run(k):
        env = _env(tmp_path / f"k{k}", _books(n=80), horizon=60, force_complete_at_horizon=True)
        targets = []
        inner = env.step

        def _s(a):
            out = inner(a)
            targets.append((env.l2_target_slice_ratio_override, env.l2_urgency))
            return out
        env.step = _s
        w = SyntheticL2(env, ticks_per_window=10, neutral_episode_prob=0.0)
        w = DecisionInterval(w, k) if k > 1 else w
        w.reset(seed=3)
        while True:
            _, _, term, trunc, _ = w.step(HOLD)
            if term or trunc:
                return targets
    assert run(5) == run(1) and len(run(5)) == 60


class _ScriptedModel:
    """Stands in for RecurrentPPO inside FrozenL3Wrapper; counts predict() calls."""

    def __init__(self, actions):
        self.actions, self.calls = actions, 0

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        a = self.actions[self.calls % len(self.actions)]
        self.calls += 1
        return np.asarray(a), state


def test_frozen_wrapper_with_decision_ticks_matches_decision_interval(tmp_path):
    from src.envs.wrappers import FrozenL3Wrapper
    from tests.test_wrappers import _write_fake_vecnormalize
    acts = [np.array([ORDER_TYPE_LIMIT, 5, 1]), np.array([ORDER_TYPE_HOLD, 5, 0]),
            np.array([ORDER_TYPE_MARKET, 5, 0]), np.array([ORDER_TYPE_LIMIT, 4, 2])]
    rw = RewardWeights(**ZERO, dense_mtm_is=True)
    mk = lambda p: _env(p, _books(n=40), FLOW, horizon=30, reward_weights=rw, force_complete_at_horizon=True,
                        maker_fee_bps=2.0, taker_fee_bps=5.5, offset_mode="bps")
    a = mk(tmp_path / "a")
    vn = _write_fake_vecnormalize(tmp_path, a, mean=np.zeros(42), var=np.ones(42))
    model = _ScriptedModel(acts)
    fw = FrozenL3Wrapper(a, model, vn, ticks_per_l2_decision=10, l3_deterministic=True, l3_decision_ticks=5)
    fw.reset(seed=2)
    while True:
        _, _, term, trunc, ia = fw.step(np.array([1.0, 0.5], dtype=np.float32))
        if term or trunc:
            break
    assert model.calls == 6                                   # 30 ticks / 5
    b = mk(tmp_path / "b")
    w = DecisionInterval(b, 5)
    w.reset(seed=2)
    for i in range(6):
        _, _, term, trunc, ib = w.step(acts[i % len(acts)])
    assert term or trunc
    assert [(f["price"], f["qty"], f["is_maker"]) for f in a._episode_fills] == \
           [(f["price"], f["qty"], f["is_maker"]) for f in b._episode_fills]
    assert ia["implementation_shortfall"].is_total_bps == ib["implementation_shortfall"].is_total_bps
    with pytest.raises(ValueError, match="dividing"):
        FrozenL3Wrapper(a, model, vn, ticks_per_l2_decision=10, l3_decision_ticks=3)


def test_decision_ticks_config(tmp_path):
    from src.envs.env_config import decision_ticks, wrap_decision_interval
    p = tmp_path / "c.yaml"
    for bad, msg in ((3, "must divide"), (0, "positive int"), (2.0, "positive int"), (True, "positive int")):
        p.write_text(yaml.safe_dump({"l3_decision_ticks": bad, "synthetic_l2": {"ticks_per_window": 50}}))
        with pytest.raises(ValueError, match=msg):
            load_env_config(p)
    p.write_text(yaml.safe_dump({"l3_decision_ticks": 10, "synthetic_l2": {"ticks_per_window": 50}}))
    cfg = load_env_config(p)
    assert decision_ticks(cfg) == 10 and decision_ticks({}) == 1
    env = _env(tmp_path, _books())
    assert wrap_decision_interval(env, {}) is env
    assert isinstance(wrap_decision_interval(env, cfg), DecisionInterval)


# ---- R-019: no observation may depend on the future -------------------------------------

def _wiggle_books(n, cut=None, trend_after=False):
    """Prices wiggle (so return statistics are non-trivial); optionally, after row `cut`,
    the future is rewritten: a strong up-trend, a wider spread and thicker book."""
    out = []
    for i in range(n):
        b = round(100.0 + 0.1 * ((i * 7) % 4), 1)
        spread, sz = 0.1, 10.0 + (i * 3) % 5
        if trend_after and cut is not None and i > cut:
            b, spread, sz = round(100.5 + 0.1 * i, 1), 0.2, 30.0
        out.append(([(b, sz), (round(b - 0.1, 1), 5.0)], [(round(b + spread, 1), sz), (round(b + spread + 0.1, 1), 5.0)]))
    return out


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("tape_features", [False, True])
def test_observations_never_depend_on_future_ticks(tmp_path, causal, tape_features):
    # n_rows = horizon + lookback + 1 pins the episode start at row `lookback`, so tick index i
    # IS day row i and the cut is unambiguous.
    horizon, lb, cut = 30, 2, 15
    n = horizon + lb + 1
    kw = dict(horizon=horizon, lookback=lb, force_complete_at_horizon=True, causal_obs_norm=causal,
              tape_flow_features=tape_features)
    past = [(_in_interval(k), 1 if k % 3 else -1, 100.1 if k % 3 else 100.0, 2.0, 0) for k in range(1, cut)]
    future = [(_in_interval(k), 1, 105.0, 50.0, 0) for k in range(cut + 1, n)]   # heavy buying, future only
    a = _env(tmp_path / "a", _wiggle_books(n), past, **kw)
    b = _env(tmp_path / "b", _wiggle_books(n, cut=cut, trend_after=True), past + future, **kw)
    obs_a, _ = a.reset(seed=4)
    obs_b, _ = b.reset(seed=4)
    assert a._episode_start == b._episode_start == lb and a.side == b.side
    seen_a, seen_b = [obs_a], [obs_b]
    while a._tick_idx < cut:
        seen_a.append(a.step(HOLD)[0])
        seen_b.append(b.step(HOLD)[0])
    same = all(np.array_equal(x, y) for x, y in zip(seen_a, seen_b)) and a.qty_total == b.qty_total
    if causal:
        assert same, "an observation (or the order size) up to the cut changed when only the future changed"
    else:
        assert not same, "the legacy normalisation should see the rewritten future (R-019) -- test lost its teeth"


def test_causal_obs_norm_uses_trailing_statistics_only(tmp_path):
    horizon, lb = 700, 10
    n = horizon + lb + 1
    env = _env(tmp_path, _wiggle_books(n), horizon=horizon, lookback=lb, causal_obs_norm=True)
    env.reset(seed=1)
    mids = np.array([t.mid_price for t in env._ticks])
    w60 = 600

    def trailing_z(series, i):
        win = series[max(0, i - w60 + 1): i + 1]
        mu, sd = win.mean(), win.std()
        return 0.0 if sd <= 0 else float(np.clip((series[i] - mu) / sd, -5, 5))
    r1 = np.zeros(len(mids)); r1[lb:] = (mids[lb:] - mids[:-lb]) / mids[:-lb]
    r5 = np.zeros(len(mids)); r5[50:] = (mids[50:] - mids[:-50]) / mids[:-50]
    tick = np.zeros(len(mids)); tick[1:] = (mids[1:] - mids[:-1]) / mids[:-1]
    rv = np.array([np.sqrt(np.mean(tick[max(0, i - w60 + 1): i + 1] ** 2)) for i in range(len(mids))])
    for _ in range(650):
        env.step(HOLD)
        i = env._tick_idx
        obs = env._build_obs()
        assert obs[3] == pytest.approx(trailing_z(r1, i), abs=1e-6)
        assert obs[4] == pytest.approx(trailing_z(r5, i), abs=1e-6)
        assert obs[5] == pytest.approx(trailing_z(rv, i), abs=1e-6)


def test_causal_obs_norm_config_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"env": {"causal_obs_norm": "yes"}}))
    with pytest.raises(ValueError, match="causal_obs_norm must be true/false"):
        load_env_config(p)
    p.write_text(yaml.safe_dump({"env": {"causal_obs_norm": True}}))
    assert load_env_config(p)["env"]["causal_obs_norm"] is True


def test_causal_obs_norm_doubles_the_pre_episode_buffer(tmp_path):
    # idx 5's trailing stats (60 s window over a 60 s RMS) need ~1200 ticks of history.
    horizon, lb = 50, 10
    n = horizon + 1500
    on = _env(tmp_path / "on", _wiggle_books(n), horizon=horizon, lookback=lb, causal_obs_norm=True)
    off = _env(tmp_path / "off", _wiggle_books(n), horizon=horizon, lookback=lb)
    for seed in range(5):
        on.reset(seed=seed)
        off.reset(seed=seed)
        b_on, b_off = on._episode_start, off._episode_start   # buffer = min(cap, start row)
        assert on._ticks[b_on].ts == off._ticks[b_off].ts      # the same episode window was drawn
        assert b_on <= 1200 and b_off <= 600
        assert b_off == min(600, b_on)                          # both are min(cap, the same start row)
        if b_on < 1200:
            assert b_on == b_off or b_off == 600                # start < 1200: on keeps all of it
