"""Our own market impact (R-013, src/envs/market_impact.py): price shift by the square-root law,
depth depletion with refill, both opt-in; off must leave the env exactly as it was."""
import math

import numpy as np
import pytest

from src.agents.scripted_l3 import RepegExecutor
from src.envs.lob_execution_env import (
    ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET, TICK_SIZE, TickView,
)
from src.envs.market_impact import ImpactParams, MarketImpact, parse_impact
from src.envs.reward import RewardWeights
from tests.test_l3_v2 import FLOW, _env, _in_interval
from tests.test_lob_execution_env_tape import _books

SIGMA = 0.05
HOLD = np.array([ORDER_TYPE_HOLD, 5, 0])
MKT_ALL = np.array([ORDER_TYPE_MARKET, 5, 4])
DENSE = dict(alpha=0.0, lam=0.0, beta=0.0, gamma=0.0, delta=0.0, kappa=1.0, zeta=0.0)


@pytest.fixture(autouse=True)
def _sigma(monkeypatch):
    # synthetic days are seconds long, so their own daily sigma is ~0: pin it
    monkeypatch.setattr("src.envs.lob_execution_env.day_sigma", lambda ts, mid: SIGMA)


def _tick(ts, bids, asks):
    bp, bs = np.array([p for p, _ in bids]), np.array([q for _, q in bids])
    ap, as_ = np.array([p for p, _ in asks]), np.array([q for _, q in asks])
    return TickView(ts=ts, best_bid=bp[0], best_ask=ap[0], mid_price=(bp[0] + ap[0]) / 2, spread=ap[0] - bp[0],
                    bid_prices=bp, bid_sizes=bs, ask_prices=ap, ask_sizes=as_)


BOOK = ([(100.0, 10.0), (99.9, 5.0), (99.8, 5.0)], [(100.1, 10.0), (100.2, 5.0), (100.3, 5.0)])
TRADES = FLOW + [(_in_interval(k), -1 if k % 3 else 1, 100.0 if k % 3 else 100.1, 15.0, 0) for k in range(40, 200)]


def _mk(tmp_path, impact, n=220, horizon=150, **kw):
    kw.setdefault("force_complete_at_horizon", True)
    return _env(tmp_path, _books(n=n), TRADES, horizon=horizon, impact=impact, **kw)


def _buy_seed(env):
    for seed in range(50):
        env.reset(seed=seed)
        if env.side == 1:
            return seed
    raise AssertionError("no buy episode")


# --- the impact state on its own ---------------------------------------------------------------
def test_parse_and_count_modes_and_decay():
    assert parse_impact(None) is None and parse_impact({}) is None
    for bad in ({"y": 0}, {"y": 1, "count": "maker"}, {"y": 1, "decay_half_life_s": -1}, {"y": 1, "foo": 1}):
        with pytest.raises(ValueError):
            parse_impact(bad)
    maker = [{"price": 100.0, "qty": 2.0, "is_maker": True}]
    taker = [{"price": 100.1, "qty": 3.0, "is_maker": False}]
    a = MarketImpact(ImpactParams(1.0, "all"), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0)
    t = MarketImpact(ImpactParams(1.0, "taker"), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0)
    for m in (a, t):
        m.on_fills(maker, 0)
        m.on_fills(taker, 0)
    assert a.q_eff == 5.0 and t.q_eff == 3.0
    # I = y sigma sqrt(Q/V); S = side * round(I * arrival / tick)
    assert a.impact_frac(0) == pytest.approx(SIGMA * math.sqrt(5 / 1000))
    assert a.shift_ticks(0) == round(SIGMA * math.sqrt(5 / 1000) * 100.0 / TICK_SIZE)
    s = MarketImpact(ImpactParams(1.0, "all"), SIGMA, 1000.0, -1, 100.0, TICK_SIZE, 0)
    s.on_fills(taker, 0)
    assert s.shift_ticks(0) < 0                                        # a seller pushes prices down
    d = MarketImpact(ImpactParams(1.0, "all", decay_half_life_s=2.0), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0)
    d.on_fills(taker, 0)
    assert d._q_at(2000) == pytest.approx(1.5) and d._q_at(0) == 3.0


def test_depletion_refills_and_never_empties_a_side():
    m = MarketImpact(ImpactParams(1.0, "taker", depletion_half_life_s=1.0), 0.0, 1000.0, 1, 100.05, TICK_SIZE, 0)
    t1 = _tick(100, *BOOK)
    m.on_fills([{"price": 100.1, "qty": 4.0, "is_maker": False}], 0)
    v = m.view(t1, TickView)
    assert v.ask_sizes[0] == pytest.approx(10.0 - 4.0 * 0.5 ** 0.1)
    assert m.view(_tick(1000, *BOOK), TickView).ask_sizes[0] == pytest.approx(8.0)      # half refilled
    assert np.allclose(v.bid_sizes, [10, 5, 5]) and v.mid_price == t1.mid_price         # mid not moved by depletion
    # take the whole touch: it disappears from the view, the next level becomes the touch
    m.on_fills([{"price": 100.1, "qty": 50.0, "is_maker": False}], 100)
    v = m.view(_tick(100, *BOOK), TickView)
    assert v.best_ask == pytest.approx(100.2) and len(v.ask_prices) == 2
    # emptying the whole side falls back to the undepleted side
    m.on_fills([{"price": 100.2, "qty": 50.0, "is_maker": False}, {"price": 100.3, "qty": 50.0, "is_maker": False}], 100)
    v = m.view(_tick(100, *BOOK), TickView)
    assert len(v.ask_prices) == 3 and v.ask_sizes[0] == 10.0


# --- the env -----------------------------------------------------------------------------------
def test_impact_off_is_the_old_env(tmp_path):
    a = _mk(tmp_path / "a", None)
    b = _env(tmp_path / "b", _books(n=220), TRADES, horizon=150, force_complete_at_horizon=True)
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
            out.append((rs, [(f["price"], f["qty"]) for f in env._episode_fills], info["implementation_shortfall"].is_total_bps))
        assert out[0] == out[1]
        assert a._impact is None and a._current_tick() is a._ticks[a._tick_idx]


def test_market_buy_shifts_the_book_and_the_sweep(tmp_path):
    env = _mk(tmp_path, {"y": 1.0})
    _buy_seed(env)
    hist0 = env._ticks[env._tick_idx]
    env.step(MKT_ALL)
    m = env._impact
    filled = env.qty_total - env.qty_remaining
    assert filled > 0 and m.q_eff == pytest.approx(filled)
    s = round(SIGMA * math.sqrt(filled / m.v_d) * env.arrival_price / TICK_SIZE)
    assert s >= 1 and m.shift_ticks(hist0.ts) == s
    hist = env._ticks[env._tick_idx]
    v = env._current_tick()
    assert v.mid_price == pytest.approx(hist.mid_price + s * TICK_SIZE)
    assert np.allclose(v.ask_prices, hist.ask_prices + s * TICK_SIZE)
    while True:
        _, _, term, trunc, info = env.step(HOLD)
        if term or trunc:
            break
    forced = [f for f in env._episode_fills if f.get("forced")]
    last = env._ticks[min(env._tick_idx, len(env._ticks) - 1)]
    assert forced and forced[0]["price"] == pytest.approx(last.ask_prices[0] + s * TICK_SIZE)
    assert info["impact_shift_ticks"] == s


def test_resting_order_is_matched_at_the_historical_level(tmp_path):
    on, off = _mk(tmp_path / "on", {"y": 1.0}), _mk(tmp_path / "off", None)
    seed = _buy_seed(on)
    off.reset(seed=seed)
    on._impact.q_eff = 30.0                       # some earlier buying: S > 0
    on._impact._cache.clear()
    from src.envs.matching_engine import QueueState
    st0 = QueueState(q_ahead=0.0, own_qty_remaining=5.0)
    # an interval where a bid at the historical touch (100.0) gets filled by taker sells
    k = next(i for i in range(on._episode_start + 1, len(on._ticks))
             if off._evolve_resting(st0, 100.0, "bid", i - 1, i).filled_qty > 0)
    s = on._impact.shift_ticks(on._ticks[k].ts)
    assert s >= 1
    for p in (100.0, 100.0 + s * TICK_SIZE, 99.9 + s * TICK_SIZE):
        st = QueueState(q_ahead=3.0, own_qty_remaining=5.0)
        got = on._evolve_resting(st, round(p, 1), "bid", k - 1, k)
        want = off._evolve_resting(st, round(p - s * TICK_SIZE, 1), "bid", k - 1, k)
        assert (got.q_ahead, got.filled_qty) == (want.q_ahead, want.filled_qty)
    # a bid left at the old touch (100.0) after the price ran away no longer gets the touch's fills
    assert on._evolve_resting(st0, 100.0, "bid", k - 1, k).filled_qty < off._evolve_resting(st0, 100.0, "bid", k - 1, k).filled_qty
    # ... while one re-pegged to the impacted touch does
    assert on._evolve_resting(st0, round(100.0 + s * TICK_SIZE, 1), "bid", k - 1, k).filled_qty > 0


@pytest.mark.parametrize("impact", [{"y": 1.0}, {"y": 2.0, "count": "taker", "depletion_half_life_s": 0.3},
                                    {"y": 1.0, "decay_half_life_s": 5.0, "depletion_half_life_s": 0.3}])
def test_dense_reward_still_telescopes_under_impact(tmp_path, impact):
    rw = RewardWeights(**DENSE, dense_mtm_is=True)
    env = _mk(tmp_path, impact, reward_weights=rw, maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark="touch",
              offset_mode="bps")
    rng = np.random.default_rng(1)
    moved = False
    for seed in range(6):
        env.reset(seed=seed)
        phi0, total = env._mtm_prev_phi, 0.0
        while True:
            _, r, term, trunc, info = env.step(np.array([rng.choice([0, 1, 2, 2, 3]), rng.integers(11), rng.integers(5)]))
            total += r
            if term or trunc:
                break
        moved |= env._impact.max_shift_ticks > 0
        assert total == pytest.approx(-info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)
    assert moved


def test_paired_neutral_reward_stays_exact_under_impact(tmp_path):
    from src.envs.l2_wrappers import NEUTRAL_L2, PairedNeutralReward
    from src.train.train_l2_system import make_system_env
    from tests.test_l2_wrappers import _cfg, _episode
    cfg, day = _cfg(tmp_path)
    cfg["env"]["impact"] = {"y": 1.0, "depletion_half_life_s": 0.3}
    plain = make_system_env(cfg, (day, day), 200, 2, None, cache_days=1)
    neutral = make_system_env(cfg, (day, day), 200, 2, None, cache_days=1)
    paired = PairedNeutralReward(make_system_env(cfg, (day, day), 200, 2, None, cache_days=1))
    acts = [(2.0, 0.9), (0.6, 0.1), (1.4, 0.5)]
    for seed in (0, 1):
        _, is_plain, f_plain = _episode(plain, acts, seed)
        _, is_neutral, _ = _episode(neutral, [tuple(NEUTRAL_L2)], seed)
        tot, is_p, f_p = _episode(paired, acts, seed)
        assert f_p == f_plain and is_p == is_plain
        assert tot == pytest.approx(-(is_plain - is_neutral), abs=1e-9)
        assert plain.unwrapped._impact.max_shift_ticks > 0


def test_guards(tmp_path):
    with pytest.raises(ValueError):
        _env(tmp_path / "a", _books(n=40), TRADES, horizon=20, impact={"y": 1.0},
             reward_weights=RewardWeights(subtract_twap_baseline=True))
    from src.envs.lob_execution_env import LOBExecutionEnv
    d = tmp_path / "a" / "l2"
    with pytest.raises(ValueError):
        LOBExecutionEnv(data_dir=d, horizon_ticks=20, lookback_ticks=2, date_range=("2024-01-01", "2024-01-01"),
                        impact={"y": 1.0})
    from src.envs.env_config import _validate_types
    with pytest.raises(ValueError):
        _validate_types({"env": {"impact": {"y": -1}, "trade_tape_dir": "x"}}, "cfg")
    with pytest.raises(ValueError):
        _validate_types({"env": {"impact": {"y": 1.0}}}, "cfg")


def test_repeg_executor_sees_the_impacted_touch(tmp_path):
    env = _mk(tmp_path, {"y": 1.0})
    _buy_seed(env)
    env.l2_target_slice_ratio_override, env.l2_urgency = 1.0, 0.0
    ex = RepegExecutor(env, fixed_checkpoint_ticks=100)
    a = ex.act()
    assert int(a[0]) == ORDER_TYPE_LIMIT
    env.step(a)
    assert env._resting is not None and env._resting_price == pytest.approx(100.0)
    assert int(ex.act()[0]) == ORDER_TYPE_HOLD                 # flat book, no impact yet: not stranded
    env._impact.q_eff = 30.0                                   # earlier buying moved the book up
    env._impact._cache.clear()
    assert env._current_tick().best_bid > 100.0
    assert int(ex.act()[0]) == ORDER_TYPE_CANCEL_REPLACE


def test_crossing_caused_by_impact_decay_trades_once(tmp_path):
    """A decaying impact moving the book back through our resting order trades with the orders
    at our price (queue ahead first, then us) -- once; crossing the historical market causes on
    its own is left to the tape, exactly as without impact; queue priority is never reset."""
    from src.envs.matching_engine import QueueState
    on = _mk(tmp_path, {"y": 1.0, "decay_half_life_s": 60.0})
    _buy_seed(on)
    on._impact.q_eff = 30.0
    on._impact._cache.clear()
    quiet = [i for i in range(on._episode_start + 1, len(on._ticks))
             if on._tape_bounds[i] == on._tape_bounds[i - 1]]               # no trades in (i-1, i]
    q1, q2 = quiet[0], quiet[1]
    s1 = on._impact.shift_ticks(on._ticks[q1].ts)
    assert s1 >= 3
    on._resting_placed_tick_idx = on._episode_start
    p = round(100.0 + s1 * TICK_SIZE, 1)            # historical level 100.0 at the current shift
    st = QueueState(q_ahead=8.0, own_qty_remaining=5.0)
    # placed under the same shift: nothing crossed, nothing happens
    on._impact_place_shift, on._impact_cross_seen = (on._episode_start, s1), (None, 0.0)
    same = on._evolve_resting(st, p, "bid", q1 - 1, q1)
    assert same.q_ahead == pytest.approx(8.0) and same.filled_qty == 0.0
    # placed under a shift 2 ticks larger, which has decayed since: the order now sits at
    # historical 100.2, above the ask -- 15 crossing (10 @ 100.1 + 5 @ 100.2), none of it at the
    # placement level 100.0: clears the 8 ahead, fills our 5
    p2 = round(100.2 + s1 * TICK_SIZE, 1)
    on._impact_place_shift, on._impact_cross_seen = (on._episode_start, s1 + 2), (None, 0.0)
    crossed = on._evolve_resting(st, p2, "bid", q1 - 1, q1)
    assert crossed.q_ahead == 0.0 and crossed.filled_qty == pytest.approx(5.0)
    # ... and the same standing liquidity is not counted again
    st2 = QueueState(q_ahead=20.0, own_qty_remaining=5.0)
    again = on._evolve_resting(st2, round(100.2 + on._impact.shift_ticks(on._ticks[q2].ts) * TICK_SIZE, 1),
                               "bid", q2 - 1, q2)
    assert again.q_ahead == pytest.approx(20.0) and again.filled_qty == 0.0
    # crossing that the historical market causes by itself (placed already crossed) never fills
    on._impact_place_shift, on._impact_cross_seen = (on._episode_start, s1), (None, 0.0)
    hist_cross = on._evolve_resting(st, p2, "bid", q1 - 1, q1)
    assert hist_cross.q_ahead == pytest.approx(8.0) and hist_cross.filled_qty == 0.0


# --- E2: integrated impact charge (charge="integrated") -----------------------------------------
def _closed_form(m, q_total):
    k = m.p.y * m.sigma_d / math.sqrt(m.v_d)
    return m.arrival * (2.0 / 3.0) * k * q_total ** 1.5


def _run_partition(m, parts, maker_every=0):
    """Feed `parts` (taker qty per step) through integrated_adjust + on_fills; returns total charged."""
    total = 0.0
    for i, q in enumerate(parts):
        fills = [{"price": 100.1, "qty": q, "is_maker": False}]
        if maker_every and i % maker_every == 0:
            fills.append({"price": 100.0, "qty": 0.7, "is_maker": True})
        adj, integral, embedded = m.integrated_adjust(fills, 0)
        assert adj == pytest.approx(integral - embedded)
        total += adj + embedded                                  # what the order pays for impact in total
        m.on_fills(fills, 0)
    return total


def test_parse_charge_mode():
    assert parse_impact({"y": 1.0}).charge == "shift"            # default keeps the original behaviour
    assert parse_impact({"y": 1.0, "charge": "integrated"}).charge == "integrated"
    with pytest.raises(ValueError):
        parse_impact({"y": 1.0, "charge": "continuous"})


@pytest.mark.parametrize("side", [1, -1])
def test_integrated_charge_formula_and_subdivision_invariance(side):
    rng = np.random.default_rng(7)
    q_total = 37.3
    partitions = [[q_total], [q_total / 50] * 50, [0.01, q_total - 0.01], [q_total - 0.01, 0.01]]
    for _ in range(20):
        cut = np.sort(rng.uniform(0, q_total, rng.integers(1, 200)))
        partitions.append([float(x) for x in np.diff(np.r_[0.0, cut, q_total]) if x > 0])
    totals = []
    for parts in partitions:
        m = MarketImpact(ImpactParams(1.0, "all", charge="integrated"), SIGMA, 1000.0, side, 100.0, TICK_SIZE, 0)
        totals.append(_run_partition(m, parts))
        assert m.q_eff == pytest.approx(q_total)
    ref = _closed_form(m, q_total)
    assert ref > 0 and np.allclose(totals, ref, rtol=1e-9, atol=1e-9)
    # one step from Q to Q + q: (2k/3) [(Q+q)^1.5 - Q^1.5] * arrival
    m = MarketImpact(ImpactParams(2.0, "all", charge="integrated"), SIGMA, 1000.0, side, 100.0, TICK_SIZE, 0)
    m.on_fills([{"price": 100.1, "qty": 9.0, "is_maker": False}], 0)
    _, integral, embedded = m.integrated_adjust([{"price": 100.1, "qty": 7.0, "is_maker": False}], 0)
    k = 2.0 * SIGMA / math.sqrt(1000.0)
    assert integral == pytest.approx(100.0 * 2 * k / 3 * (16.0 ** 1.5 - 9.0 ** 1.5))
    assert embedded == pytest.approx(side * m.shift_ticks(0) * TICK_SIZE * 7.0) and embedded > 0
    assert m.integrated_adjust([], 0) == (0.0, 0.0, 0.0)


def test_integrated_charge_counts_like_the_shift():
    """count="taker": maker fills add nothing to Q and get no adjust; the taker total is invariant."""
    totals = []
    for parts in ([20.0], [2.0] * 10, [0.5] * 40):
        m = MarketImpact(ImpactParams(1.0, "taker", charge="integrated"), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0)
        totals.append(_run_partition(m, parts, maker_every=3))
        assert m.q_eff == pytest.approx(20.0)
    assert np.allclose(totals, _closed_form(m, 20.0))
    m = MarketImpact(ImpactParams(1.0, "taker", charge="integrated"), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0)
    assert m.integrated_adjust([{"price": 100.0, "qty": 5.0, "is_maker": True}], 0) == (0.0, 0.0, 0.0)
    # decay: the step integral starts from the decayed Q
    d = MarketImpact(ImpactParams(1.0, "all", decay_half_life_s=2.0, charge="integrated"), SIGMA, 1000.0, 1, 100.0,
                     TICK_SIZE, 0)
    d.on_fills([{"price": 100.1, "qty": 8.0, "is_maker": False}], 0)
    _, integral, _ = d.integrated_adjust([{"price": 100.1, "qty": 1.0, "is_maker": False}], 2000)
    k = SIGMA / math.sqrt(1000.0)
    assert integral == pytest.approx(100.0 * 2 * k / 3 * (5.0 ** 1.5 - 4.0 ** 1.5))


@pytest.mark.parametrize("extra", [{}, {"count": "taker", "depletion_half_life_s": 0.3},
                                   {"decay_half_life_s": 5.0, "depletion_half_life_s": 0.3}])
def test_integrated_charge_changes_accounting_not_matching(tmp_path, extra):
    """Same seed and actions: identical fills (prices, quantities, maker flags) under "shift" and
    "integrated"; the IS differs by exactly impact_adj_bps; without decay the order pays the closed form."""
    sh = _mk(tmp_path / "s", {"y": 2.0, **extra}, maker_fee_bps=2.0, taker_fee_bps=5.5, offset_mode="bps")
    it = _mk(tmp_path / "i", {"y": 2.0, "charge": "integrated", **extra}, maker_fee_bps=2.0, taker_fee_bps=5.5,
             offset_mode="bps")
    rng = np.random.default_rng(3)
    forced_seen = adj_seen = 0
    for seed in range(8):
        acts = [np.array([rng.choice([0, 1, 2, 2, 3]), rng.integers(11), rng.integers(5)]) for _ in range(160)]
        if seed % 2:                                                # a small market order, then wait for the sweep
            acts = [np.array([ORDER_TYPE_MARKET, 5, 0])] + [HOLD] * 159
        out = []
        for env in (sh, it):
            env.reset(seed=seed)
            for x in acts:
                _, _, term, trunc, info = env.step(x)
                if term or trunc:
                    break
            out.append(([(f["price"], f["qty"], bool(f.get("is_maker")), bool(f.get("forced")))
                         for f in env._episode_fills], info))
        assert out[0][0] == out[1][0]                               # matching untouched
        i_sh, i_it = out[0][1]["implementation_shortfall"], out[1][1]["implementation_shortfall"]
        assert i_sh.impact_adj_bps == 0.0
        assert i_it.is_total_bps == pytest.approx(i_sh.is_total_bps + i_it.impact_adj_bps, abs=1e-9)
        acct = out[1][1]["impact_acct_bps"]
        assert acct["adj"] == pytest.approx(i_it.impact_adj_bps, abs=1e-12)
        assert acct["adj"] == pytest.approx(acct["integral"] - acct["embedded"], abs=1e-9)
        fills = it._episode_fills
        if "decay_half_life_s" not in extra:
            q = sum(f["qty"] for f in fills if extra.get("count", "all") == "all" or not f.get("is_maker"))
            cf = _closed_form(it._impact, q) / (it.arrival_price * it.qty_total) * 1e4 if q > 0 else 0.0
            assert acct["integral"] == pytest.approx(cf, rel=1e-9, abs=1e-12)
        forced_seen += any(f.get("forced") for f in fills) and acct["adj_forced"] != 0.0
        adj_seen += acct["adj"] > 0
    assert forced_seen and adj_seen


def test_dense_reward_telescopes_with_integrated_charge(tmp_path):
    rw = RewardWeights(**DENSE, dense_mtm_is=True)
    env = _mk(tmp_path, {"y": 2.0, "charge": "integrated", "depletion_half_life_s": 0.3}, reward_weights=rw,
              maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark="touch", offset_mode="bps")
    rng = np.random.default_rng(5)
    adj = 0.0
    for seed in range(6):
        env.reset(seed=seed)
        phi0, total = env._mtm_prev_phi, 0.0
        while True:
            _, r, term, trunc, info = env.step(np.array([rng.choice([0, 1, 2, 2, 3]), rng.integers(11), rng.integers(5)]))
            total += r
            if term or trunc:
                break
        adj += abs(info["implementation_shortfall"].impact_adj_bps)
        assert total == pytest.approx(-info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)
    assert adj > 0


@pytest.mark.parametrize("schedule", ["front", "sliced", "sweep_only"])
def test_integrated_charge_end_to_end_against_no_impact(tmp_path, schedule):
    """The claim of E2, end to end: MARKET orders only, no depletion or decay, order completed (forced sweep
    included). Fill quantities match the no-impact env, prices differ only by the shift, so
    IS(integrated) - IS(off) must equal the closed-form integral (2/3) k Q^1.5 for ANY schedule."""
    off = _mk(tmp_path / "o", None)
    it = _mk(tmp_path / "i", {"y": 2.0, "charge": "integrated"})
    small = np.array([ORDER_TYPE_MARKET, 5, 0])
    sides = set()
    for seed in range(6):
        out = []
        for env in (off, it):
            env.reset(seed=seed)
            k = 0
            while True:
                if schedule == "front":
                    a = MKT_ALL if k == 0 else HOLD
                elif schedule == "sliced":
                    a = small if k % 10 == 0 else HOLD
                else:
                    a = HOLD
                _, _, term, trunc, info = env.step(a)
                k += 1
                if term or trunc:
                    break
            out.append(([round(f["qty"], 12) for f in env._episode_fills], info["implementation_shortfall"]))
        assert out[0][0] == out[1][0] and out[1][1].fill_ratio == pytest.approx(1.0)
        sides.add(it.side)
        cf = _closed_form(it._impact, it.qty_total) / (it.arrival_price * it.qty_total) * 1e4
        assert cf > 0
        assert out[1][1].is_total_bps - out[0][1].is_total_bps == pytest.approx(cf, rel=1e-9, abs=1e-9)
    assert sides == {1, -1}


@pytest.mark.parametrize("mark", ["touch", "liquidation"])
def test_dense_potential_foresees_the_integrated_charge(tmp_path, mark):
    """Under E2 the completion mark includes the impact integral finishing would pay, so Phi(0) is
    lower by exactly that amount (Q0 = 0, no shift yet) and holding to the horizon has no extra jump."""
    rw = RewardWeights(**DENSE, dense_mtm_is=True)
    kw = dict(reward_weights=rw, maker_fee_bps=2.0, taker_fee_bps=5.5, mtm_completion_mark=mark)
    sh = _mk(tmp_path / "s", {"y": 2.0}, **kw)
    it = _mk(tmp_path / "i", {"y": 2.0, "charge": "integrated"}, **kw)
    for seed in range(3):
        sh.reset(seed=seed)
        it.reset(seed=seed)
        cf = _closed_form(it._impact, it.qty_total) / (it.arrival_price * it.qty_total) * 1e4
        assert sh._mtm_prev_phi - it._mtm_prev_phi == pytest.approx(rw.kappa * cf, rel=1e-9)
