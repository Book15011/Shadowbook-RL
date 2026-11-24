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
    assert env.l2_target_slice_ratio_override == pytest.approx(l2_target(0, 200, 50, m0, end_of_window=True))
    for _ in range(50):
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
