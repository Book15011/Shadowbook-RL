"""Scripted re-peg L3 (src/agents/scripted_l3.py): schedule following, re-peg rule, urgency
cadence, and serving through FrozenL3Wrapper without VecNormalize stats."""
import numpy as np
import pytest

from src.agents.scripted_l3 import NaiveScheduleExecutor, RepegExecutor, act_as_policy, checkpoint_ticks
from src.envs.lob_execution_env import ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET
from tests.test_l3_v2 import FLOW, _books, _env, _in_interval


def test_checkpoint_cadence_follows_urgency():
    assert checkpoint_ticks(0.0) == 600 and checkpoint_ticks(1.0) == 50 and checkpoint_ticks(0.5) == 150
    cs = [checkpoint_ticks(u) for u in np.linspace(0, 1, 11)]
    assert all(c % 50 == 0 for c in cs) and cs == sorted(cs, reverse=True)   # more urgent -> sooner


def _rising_books(n, every=5):
    """Bid/ask step up one tick every `every` rows: a resting buy is stranded repeatedly."""
    out = []
    for i in range(n):
        b = round(100.0 + 0.1 * (i // every), 1)
        out.append(([(b, 10.0), (round(b - 0.1, 1), 5.0)], [(round(b + 0.1, 1), 10.0), (round(b + 0.2, 1), 5.0)]))
    return out


def _run(env, ex, seed=0, side=1, qty=20.0, override=None, urgency=0.5, record=None):
    env.reset(seed=seed)
    env.side, env.qty_total, env.qty_remaining = side, qty, qty
    env.l2_target_slice_ratio_override = override
    env.l2_urgency = urgency
    ex.reset()
    while True:
        a = ex.act()
        if record is not None:
            record.append((env._tick_idx - env._episode_start, int(a[0])))
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            return info


def test_repeg_only_when_stranded(tmp_path):
    rising = _env(tmp_path / "r", _rising_books(140), horizon=100, lookback=2, force_complete_at_horizon=True)
    acts = []
    _run(rising, RepegExecutor(rising, fixed_checkpoint_ticks=100), record=acts)
    assert any(a == ORDER_TYPE_CANCEL_REPLACE for _, a in acts)
    flat = _env(tmp_path / "f", _books(n=140), horizon=100, lookback=2, force_complete_at_horizon=True)
    acts = []
    _run(flat, RepegExecutor(flat, fixed_checkpoint_ticks=100), record=acts)
    assert not any(a == ORDER_TYPE_CANCEL_REPLACE for _, a in acts)
    naive_acts = []
    _run(rising, NaiveScheduleExecutor(rising, fixed_checkpoint_ticks=100), record=naive_acts)
    assert not any(a == ORDER_TYPE_CANCEL_REPLACE for _, a in naive_acts)


@pytest.mark.parametrize("urgency", [0.0, 0.5, 1.0])
def test_market_top_ups_only_on_checkpoints_and_catch_up_to_l2(tmp_path, urgency):
    env = _env(tmp_path, _books(n=700), horizon=600, lookback=2, force_complete_at_horizon=True)
    ex = RepegExecutor(env)
    acts, before = [], {}
    env.reset(seed=1)
    env.side, env.qty_total, env.qty_remaining = 1, 20.0, 20.0
    env.l2_urgency = urgency
    c = checkpoint_ticks(urgency)
    while True:
        t = env._tick_idx - env._episode_start
        env.l2_target_slice_ratio_override = min(1.0, (t // 50 + 1) * 50 / 600 * 1.5)   # L2: 1.5x pace
        before[t] = env.qty_total - env.qty_remaining
        a = ex.act()
        acts.append((t, int(a[0])))
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    act = dict(acts)
    for t, a in acts:                                    # MARKET only on checkpoints (or the last tick)
        if a == ORDER_TYPE_MARKET:
            assert (t + 1) % c == 0 or t + 1 >= 600
    for t in range(c - 1, min(599, max(act)), c):        # behind L2 at a checkpoint -> top up
        tgt = min(1.0, (t // 50 + 1) * 50 / 600 * 1.5) * 20.0
        short, rem = tgt - before[t], 20.0 - before[t]
        if short >= max(1e-4 * 20.0, 0.1 * rem):          # materially behind -> top up
            assert act[t] == ORDER_TYPE_MARKET


def test_runs_as_frozen_l3_without_vecnormalize(tmp_path):
    from src.envs.wrappers import FrozenL3Wrapper
    env = _env(tmp_path, _books(n=140), FLOW + [(_in_interval(k), -1, 100.0, 20.0, 0) for k in range(40, 120)],
               horizon=100, lookback=2, force_complete_at_horizon=True, maker_fee_bps=2.0, taker_fee_bps=5.5,
               offset_mode="bps")
    ex = RepegExecutor(env)
    fw = FrozenL3Wrapper(env, ex, None, ticks_per_l2_decision=50, l3_deterministic=True, target_end_of_window=True)
    fw.reset(seed=2)
    while True:
        _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
        if term or trunc:
            break
    assert info["implementation_shortfall"].fill_ratio == pytest.approx(1.0)
    assert any(f["is_maker"] for f in env._episode_fills)


def test_policy_adapter_drives_run_episode(tmp_path):
    from scripts.phase2a_sanity_suite import run_episode
    env = _env(tmp_path, _books(n=140), horizon=100, lookback=2, force_complete_at_horizon=True)
    r = run_episode(env, act_as_policy(RepegExecutor(env)), seed=3, horizon_ticks=100)["is_result"]
    assert r.fill_ratio == pytest.approx(1.0)
    assert ORDER_TYPE_LIMIT == 1   # touch offset index 5 is shared by both offset modes


def test_system_env_l2_reward_telescopes_to_minus_is(tmp_path):
    """L2's env (scripted re-peg L3, dense completion-mark reward, causal obs): the L2 window
    rewards sum to -kappa*IS - Phi(0), so L2 optimises execution cost exactly."""
    from src.train.train_l2_system import make_system_env
    from tests.test_lob_execution_env_tape import DATE, _write_day, _write_tape
    d, t = tmp_path / "l2", tmp_path / "tape"
    d.mkdir(parents=True)
    t.mkdir(parents=True)
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", _books(n=160))
    _write_tape(t / f"trades-{DATE}.npz", FLOW + [(_in_interval(k), -1, 100.0, 20.0, 0) for k in range(40, 150)])
    cfg = {"env": {"data_dir": str(d), "trade_tape_dir": str(t), "offset_mode": "bps", "force_complete_at_horizon": True,
                   "target_ceiling_band": 0.05, "schedule_window_ticks": 50, "maker_fee_bps": 2.0, "taker_fee_bps": 5.5,
                   "mtm_completion_mark": "touch", "causal_obs_norm": True},
           "reward": {"dense_mtm_is": True, "lam": 0.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0, "zeta": 0.0,
                      "eta_replace": 0.0},
           "synthetic_l2": {"enabled": False, "ticks_per_window": 50}, "l2_target_end_of_window": True}
    fw = make_system_env(cfg, (DATE, DATE), 100, 2, None, cache_days=1)
    for seed, act in ((0, (1.0, 0.5)), (1, (2.0, 0.0)), (2, (0.5, 1.0))):
        fw.reset(seed=seed)
        phi0, total = fw.unwrapped._mtm_prev_phi, 0.0
        while True:
            _, r, term, trunc, info = fw.step(np.array(act, dtype=np.float32))
            total += r
            if term or trunc:
                break
        assert total == pytest.approx(-info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)


def _markets(acts):
    return [t for t, a in acts if a == ORDER_TYPE_MARKET]


def test_topup_wait_defers_each_material_checkpoint_then_crosses(tmp_path):
    """W20-style wait (T6): no MARKET on a checkpoint tick; each top-up comes `wait` ticks later."""
    env = _env(tmp_path, _books(n=700), horizon=600, lookback=2, force_complete_at_horizon=True)
    plain, acts = [], []
    _run(env, RepegExecutor(env, fixed_checkpoint_ticks=100), record=plain)
    ex = RepegExecutor(env, fixed_checkpoint_ticks=100, topup_wait_ticks=30)
    _run(env, ex, record=acts)
    mk = [t for t in _markets(acts) if t + 1 < 600]
    assert _markets(plain)[0] == 99 and mk and mk[0] == 129           # plain crosses at the checkpoint
    assert all((t - 99) % 100 == 30 for t in mk) and ex.n_deferred == len(mk)


def test_extend_wait_applies_at_most_once_per_wait(tmp_path):
    class _Ext(RepegExecutor):
        def _extend_wait(self, t, short, rem):
            return 10
    env = _env(tmp_path, _books(n=700), horizon=600, lookback=2, force_complete_at_horizon=True)
    acts = []
    ex = _Ext(env, fixed_checkpoint_ticks=100, topup_wait_ticks=30)
    _run(env, ex, record=acts)
    mk = [t for t in _markets(acts) if t + 1 < 600]
    assert mk[0] == 139 and all((t - 99) % 100 == 40 for t in mk) and ex.n_extended == len(mk)


def test_hold_before_repeg_delays_the_repeg(tmp_path):
    class _Hold(RepegExecutor):
        def _hold_before_repeg(self, t, short, rem):
            return 3
    rising = _env(tmp_path / "r", _rising_books(140), horizon=100, lookback=2, force_complete_at_horizon=True)
    base, held = [], []
    _run(rising, RepegExecutor(rising, fixed_checkpoint_ticks=100), record=base)
    ex = _Hold(rising, fixed_checkpoint_ticks=100)
    _run(rising, ex, record=held)
    first = lambda acts: min(t for t, a in acts if a == ORDER_TYPE_CANCEL_REPLACE)   # noqa: E731
    assert first(held) == first(base) + 3 and ex.n_held >= 1
    assert [a for t, a in held if t < first(base)] == [a for t, a in base if t < first(base)]


def test_default_hooks_are_bit_identical_to_the_plain_rule(tmp_path):
    class _Explicit(RepegExecutor):
        def _wait_before_topup(self, t, short, rem):
            return 0
    rising = _env(tmp_path / "r", _rising_books(700), horizon=600, lookback=2, force_complete_at_horizon=True)
    a, b = [], []
    ia = _run(rising, RepegExecutor(rising), record=a)
    ib = _run(rising, _Explicit(rising, topup_wait_ticks=50), record=b)
    assert a == b and ia["implementation_shortfall"].is_total_bps == ib["implementation_shortfall"].is_total_bps


def test_config_topup_wait_reaches_the_executor(tmp_path):
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    from tests.test_lob_execution_env_tape import DATE, _write_day, _write_tape
    assert load_env_config("configs/system_v2.yaml")["l3_topup_wait_ticks"] == 200
    assert "l3_topup_wait_ticks" not in load_env_config("configs/system_v1.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("l3_topup_wait_ticks: -1\n")
    with pytest.raises(ValueError):
        load_env_config(bad)
    d, t = tmp_path / "l2", tmp_path / "tape"
    d.mkdir(parents=True)
    t.mkdir(parents=True)
    _write_day(d / f"l2-BTCUSDT-{DATE}.parquet", _books(n=160))
    _write_tape(t / f"trades-{DATE}.npz", FLOW)
    cfg = {"env": {"data_dir": str(d), "trade_tape_dir": str(t), "offset_mode": "bps", "force_complete_at_horizon": True,
                   "schedule_window_ticks": 50}, "l3_topup_wait_ticks": 200}
    assert make_system_env(cfg, (DATE, DATE), 100, 2, None, cache_days=1).l3_model.topup_wait == 200
    del cfg["l3_topup_wait_ticks"]
    assert make_system_env(cfg, (DATE, DATE), 100, 2, None, cache_days=1).l3_model.topup_wait == 0


def test_immaterial_shortfall_never_triggers_a_taker_top_up():
    from types import SimpleNamespace
    from src.envs.lob_execution_env import ORDER_TYPE_HOLD
    env = SimpleNamespace(qty_total=100.0, qty_remaining=60.0, _tick_idx=299, _episode_start=0, horizon_ticks=3000,
                          l2_target_slice_ratio_override=None, l2_urgency=0.5, _resting=None, side=1)
    ex = RepegExecutor(env, fixed_checkpoint_ticks=300)       # t=299 is a checkpoint, target 300/3000 = 0.1
    env.qty_remaining = 100.0 - 10.0 + 0.0000001              # float dust behind target
    assert int(ex.act()[0]) == ORDER_TYPE_HOLD
    env.qty_remaining = 100.0 - 10.0 + 5.0                    # 5% of the order behind, but < 10% of the 95 left
    assert int(ex.act()[0]) == ORDER_TYPE_HOLD
    env.qty_remaining = 100.0                                 # 10 behind >= 0.1 * 100 left -> top up
    assert int(ex.act()[0]) == ORDER_TYPE_MARKET
