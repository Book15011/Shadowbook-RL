"""L2 learning aids (src/envs/l2_wrappers.py): the paired-neutral reward must leave the real
episode untouched and sum to exactly -kappa*(IS - IS_neutral); the residual action must stay in
bounds and make action 0 exactly neutral."""
import numpy as np
import pytest

from src.envs.l2_wrappers import NEUTRAL_L2, PairedNeutralReward, ResidualL2Action, map_residual
from tests.test_l3_v2 import FLOW, _books, _in_interval


def _cfg(tmp_path, n=260):
    from tests.test_lob_execution_env_tape import DATE, _write_day, _write_tape
    d, t = tmp_path / "l2", tmp_path / "tape"
    d.mkdir(parents=True, exist_ok=True)
    t.mkdir(parents=True, exist_ok=True)
    # a drifting mid so neutral and non-neutral policies really differ in IS
    books = []
    for i in range(n):
        b = round(100.0 + 0.1 * ((i // 7) % 5), 1)
        books.append(([(b, 10.0), (round(b - 0.1, 1), 5.0)], [(round(b + 0.1, 1), 10.0), (round(b + 0.2, 1), 5.0)]))
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", books)
    _write_tape(t / f"trades-{DATE}.npz", FLOW + [(_in_interval(k), -1 if k % 3 else 1, 100.0, 15.0, 0) for k in range(40, n - 5)])
    cfg = {"env": {"data_dir": str(d), "trade_tape_dir": str(t), "offset_mode": "bps", "force_complete_at_horizon": True,
                   "target_ceiling_band": 0.05, "schedule_window_ticks": 50, "maker_fee_bps": 2.0, "taker_fee_bps": 5.5,
                   "mtm_completion_mark": "touch", "causal_obs_norm": True},
           "reward": {"dense_mtm_is": True, "lam": 0.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0, "zeta": 0.0,
                      "eta_replace": 0.0},
           "synthetic_l2": {"enabled": False, "ticks_per_window": 50}, "l2_target_end_of_window": True}
    return cfg, DATE


def _episode(env, actions, seed=None):
    if seed is not None:
        env.reset(seed=seed)
    total, k = 0.0, 0
    while True:
        _, r, term, trunc, info = env.step(np.array(actions[k % len(actions)], dtype=np.float32))
        total += r
        k += 1
        if term or trunc:
            base = env.unwrapped
            return total, info["implementation_shortfall"].is_total_bps, [(f["price"], f["qty"], f["is_maker"]) for f in base._episode_fills]


def test_paired_reward_leaves_the_episode_untouched_and_sums_to_cost_vs_neutral(tmp_path):
    from src.train.train_l2_system import make_system_env
    cfg, day = _cfg(tmp_path)
    acts = [(2.0, 0.9), (0.6, 0.1), (1.4, 0.5)]
    plain = make_system_env(cfg, (day, day), 200, 2, None, cache_days=1)
    neutral = make_system_env(cfg, (day, day), 200, 2, None, cache_days=1)
    paired = PairedNeutralReward(make_system_env(cfg, (day, day), 200, 2, None, cache_days=1))
    for seed in (0, 1, 2):
        _, is_plain, fills_plain = _episode(plain, acts, seed)
        _, is_neutral, _ = _episode(neutral, [tuple(NEUTRAL_L2)], seed)
        tot_p, is_p, fills_p = _episode(paired, acts, seed)
        assert fills_p == fills_plain and is_p == is_plain              # the shadow never perturbs the real run
        assert tot_p == pytest.approx(-(is_plain - is_neutral), abs=1e-9)   # kappa = 1
    # seedless resets (what a VecEnv does after the first episode) replay the same draws
    plain.reset(seed=7)
    paired.reset(seed=7)
    _episode(plain, acts)
    _episode(paired, acts)
    plain.reset()
    paired.reset()
    _, is_plain2, f2 = _episode(plain, acts)
    _, is_p2, fp2 = _episode(paired, acts)
    assert fp2 == f2 and is_p2 == is_plain2


def test_residual_action_bounds_and_zero_is_neutral(tmp_path):
    from src.train.train_l2_system import make_system_env
    assert np.allclose(map_residual([0, 0], 0.3, 0.3), NEUTRAL_L2)
    assert np.allclose(map_residual([1, -1], 0.3, 0.3), [1.3, 0.2])
    assert np.allclose(map_residual([5, 5], 0.3, 0.3), [1.3, 0.8])       # clipped to the residual box
    cfg, day = _cfg(tmp_path)
    res = ResidualL2Action(make_system_env(cfg, (day, day), 200, 2, None, cache_days=1), 0.3, 0.3)
    neutral = make_system_env(cfg, (day, day), 200, 2, None, cache_days=1)
    assert res.action_space.shape == (2,) and float(res.action_space.low[0]) == -1.0
    _, is_r, f_r = _episode(res, [(0.0, 0.0)], seed=3)
    _, is_n, f_n = _episode(neutral, [tuple(NEUTRAL_L2)], seed=3)
    assert f_r == f_n and is_r == is_n
    with pytest.raises(ValueError):
        ResidualL2Action(neutral, 0.0, 0.3)
