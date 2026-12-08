"""T20 Step 2 impact options (src/envs/market_impact.py, src/envs/impact_state.py): causal sigma / V, the E3
level model (state multiplier, transient share), the participation term, historical-coordinate depletion,
the last-level sweep bracket and the fixed order size. Every option is opt-in; the defaults are tested to be
the old env in tests/test_market_impact.py."""
import json
import math

import numpy as np
import pytest

from src.envs import impact_state as IS
from src.envs.lob_execution_env import ORDER_TYPE_HOLD, ORDER_TYPE_MARKET, TICK_SIZE, TickView
from src.envs.market_impact import ImpactParams, MarketImpact, parse_impact
from src.envs.reward import RewardWeights
from tests.test_market_impact import BOOK, DENSE, HOLD, MKT_ALL, SIGMA, _mk, _tick

PART = {"a_bps": 1.0, "rho_ref": 0.1, "beta": 0.5, "half_life_s": 20.0, "floor_btc": 2.0}


@pytest.fixture(autouse=True)
def _sigma(monkeypatch):
    monkeypatch.setattr("src.envs.lob_execution_env.day_sigma", lambda ts, mid: SIGMA)


def _ctx(n=200, mult=None, vol=None):
    ts = np.arange(n, dtype=np.int64) * 100
    return {"ts": ts, "mult": np.ones(n) if mult is None else np.asarray(mult, float),
            "mkt_vol": np.zeros(n) if vol is None else np.asarray(vol, float)}


def _lvl(share=0.0, hl=None, **kw):
    return ImpactParams(1.0, "all", charge="integrated", state=True, transient_share=share,
                        transient_half_life_s=hl, **kw)


def _closed(k, q):
    return 100.0 * (2.0 / 3.0) * k * q ** 1.5


# --- parsing ---------------------------------------------------------------------------------------------------
def test_parse_step2_options(tmp_path):
    ok = parse_impact({"y": 1.0, "charge": "integrated", "sv": "causal", "calib": "x.json", "state": True,
                       "transient_share": 0.14, "transient_half_life_s": 60.0, "participation": PART,
                       "depletion_half_life_s": 0.3, "depletion_coords": "historical"})
    assert ok.level_model and ok.part == PART and ok.sv == "causal" and ok.depletion_coords == "historical"
    bad = [
        {"y": 1.0, "state": True, "calib": "x"},                                   # not integrated
        {"y": 1.0, "charge": "integrated", "state": True},                          # no calib
        {"y": 1.0, "charge": "integrated", "sv": "causal"},                          # no calib
        {"y": 1.0, "charge": "integrated", "transient_share": 0.2},                  # no half-life
        {"y": 1.0, "charge": "integrated", "transient_share": 0.2, "transient_half_life_s": 5, "decay_half_life_s": 9},
        {"y": 1.0, "charge": "integrated", "participation": {"a_bps": 1.0}},         # keys
        {"y": 1.0, "charge": "integrated", "participation": dict(PART, beta=0)},     # > 0
        {"y": 1.0, "charge": "integrated", "depletion_coords": "historical"},         # no depletion
        {"y": 1.0, "charge": "integrated", "sv": "yesterday", "calib": "x"},
    ]
    for d in bad:
        with pytest.raises(ValueError):
            parse_impact(d)


# --- the E3 level model -----------------------------------------------------------------------------------------
def test_level_model_with_neutral_state_is_e2():
    rng = np.random.default_rng(0)
    k = SIGMA / math.sqrt(1000.0)
    for parts in ([30.0], [1.0] * 30, list(rng.dirichlet(np.ones(17)) * 30.0)):
        lv = MarketImpact(_lvl(), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx())
        e2 = MarketImpact(ImpactParams(1.0, "all", charge="integrated"), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0)
        tot = 0.0
        for i, q in enumerate(parts):
            f = [{"price": 100.1, "qty": float(q), "is_maker": False}]
            a1, i1, e1 = lv.integrated_adjust(f, i * 100)
            a2, i2, e2_ = e2.integrated_adjust(f, i * 100)
            assert (i1, e1) == pytest.approx((i2, e2_), rel=1e-12, abs=1e-12)
            tot += i1
            lv.on_fills(f, i * 100)
            e2.on_fills(f, i * 100)
            assert lv.impact_frac(i * 100) == pytest.approx(e2.impact_frac(i * 100), rel=1e-12)
        assert tot == pytest.approx(_closed(k, 30.0), rel=1e-12)


def test_state_multiplier_prices_increments_and_never_moves_the_level_by_itself():
    mult = np.r_[np.ones(50), np.full(150, 2.0)]                    # the market gets "thin" at ts 5000
    m = MarketImpact(_lvl(), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(mult=mult))
    k = SIGMA / math.sqrt(1000.0)
    f = [{"price": 100.1, "qty": 4.0, "is_maker": False}]
    m.on_fills(f, 0)
    assert m.impact_frac(0) == pytest.approx(k * 2.0)
    assert m.impact_frac(9000) == pytest.approx(k * 2.0)            # state changed, no trade: level unchanged
    _, integral, _ = m.integrated_adjust(f, 9000)                    # the next 4 BTC pay k * 2
    assert integral == pytest.approx(100.0 * (k * 2.0 * 4.0 + 2.0 * k * ((2 / 3) * (8.0 ** 1.5 - 4.0 ** 1.5) - 2.0 * 4.0)))
    m.on_fills(f, 9000)
    assert m.impact_frac(9000) == pytest.approx(k * 2.0 + 2.0 * k * (math.sqrt(8.0) - 2.0))


def test_transient_share_decays_and_makes_speed_costly():
    k = SIGMA / math.sqrt(1000.0)
    p = _lvl(share=0.3, hl=10.0)
    one = MarketImpact(p, SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(n=2000))
    f = [{"price": 100.1, "qty": 9.0, "is_maker": False}]
    _, integral, _ = one.integrated_adjust(f, 0)
    assert integral == pytest.approx(_closed(k, 9.0))               # from zero: the share does not matter
    one.on_fills(f, 0)
    assert one.impact_frac(0) == pytest.approx(k * 3.0)
    assert one.impact_frac(150_000) == pytest.approx(0.7 * k * 3.0, rel=1e-4)   # 15 half-lives later
    costs = []
    for gap_ms in (0, 60_000):                                      # 2 x 4.5 BTC: at once vs 60 s apart
        m = MarketImpact(p, SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(n=2000))
        tot = 0.0
        for t in (0, gap_ms):
            g = [{"price": 100.1, "qty": 4.5, "is_maker": False}]
            tot += m.integrated_adjust(g, t)[1]
            m.on_fills(g, t)
        costs.append(tot)
    assert costs[0] == pytest.approx(_closed(k, 9.0)) and costs[1] < costs[0] - 1e-6


# --- participation ----------------------------------------------------------------------------------------------
def _part_ref(x0, m, q, pt, arrival=100.0, n=200_000):
    x = (np.arange(n) + 0.5) / n * q
    rho = (x0 + x) / (max(m, pt["floor_btc"]) + x0 + x)
    return pt["a_bps"] * 1e-4 * arrival * float(np.sum((rho / pt["rho_ref"]) ** pt["beta"]) * q / n)


def test_participation_charge_integrates_the_current_fill():
    vol = np.full(400, 0.5)
    p = ImpactParams(1.0, "all", charge="integrated", participation=tuple(sorted(PART.items())))
    m = MarketImpact(p, SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(n=400, vol=vol))
    # the market's decayed volume is the exponential sum of the per-tick tape volume
    lam = 0.5 ** (0.1 / PART["half_life_s"])
    assert m.market_volume_at(10_000) == pytest.approx(0.5 * sum(lam ** j for j in range(101)))
    big = [{"price": 100.1, "qty": 30.0, "is_maker": False}]
    c = m.participation_charge(big, 10_000)
    assert c > 0 and c == pytest.approx(_part_ref(0.0, m.market_volume_at(10_000), 30.0, PART), rel=1e-4)
    # maker fills are exempt; splitting a step's taker quantity at the same time is additive
    assert m.participation_charge([{"price": 100.0, "qty": 30.0, "is_maker": True}], 10_000) == 0.0
    a = m.participation_charge([{"price": 100.1, "qty": 10.0, "is_maker": False}], 10_000)
    m.on_fills([{"price": 100.1, "qty": 10.0, "is_maker": False}], 10_000)
    b = m.participation_charge([{"price": 100.1, "qty": 20.0, "is_maker": False}], 10_000)
    assert a + b == pytest.approx(c, rel=1e-4)                     # Gauss-Legendre accuracy at sqrt(x) near 0
    # our volume decays: long after, the same fill pays (almost) the first-fill price again
    far = MarketImpact(p, SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(n=400, vol=np.zeros(400)))
    far.on_fills(big, 0)
    assert far._px_at(39_900) == pytest.approx(30.0 * 0.5 ** (39.9 / 20.0))
    # the floor: no market volume at all -> rho uses floor_btc, and rho < 1 always
    assert far.participation_charge(big, 0) < PART["a_bps"] * 1e-4 * 100.0 * 30.0 * (1 / 0.1) ** 0.5


# --- historical-coordinate depletion ----------------------------------------------------------------------------
def test_historical_depletion_follows_the_shifted_book():
    for coords, depleted in (("absolute", False), ("historical", True)):
        p = ImpactParams(1.0, "taker", depletion_half_life_s=100.0, charge="integrated", depletion_coords=coords)
        m = MarketImpact(p, 1.0, 1000.0, 1, 100.0, TICK_SIZE, 0)
        t = _tick(0, *BOOK)
        v0 = m.view(t, TickView)
        m.on_fills([{"price": float(v0.ask_prices[0]), "qty": 4.0, "is_maker": False}], 0)
        s = m.shift_ticks(0)
        assert s > 0
        v = m.view(_tick(100, *BOOK), TickView)                     # the book has moved up by s ticks
        assert v.ask_prices[0] == pytest.approx(BOOK[1][0][0] + s * TICK_SIZE)
        assert (v.ask_sizes[0] < BOOK[1][0][1] - 1.0) == depleted


# --- the env ----------------------------------------------------------------------------------------------------
def _calib(tmp_path, env_probe, coef=(0.0, 0.0, 0.0, 0.0), sv=None):
    """A calibration file for the synthetic day; sv defaults to the same-day values (so causal == same-day)."""
    env_probe.reset(seed=0)
    date = next(iter(env_probe._impact_day_stats))
    s, v = env_probe._impact_day_stats[date] if sv is None else sv
    f = tmp_path / "calib.json"
    f.write_text(json.dumps({"frozen_params": {
        "causal_sv": {date: [s, v, 3]},
        "multiplier": {"z": list(IS.Z_NAMES), "coef": list(coef), "norm": 1.0, "lo": 0.75, "hi": 1.35,
                       "ref": {"depth5m": 10.0, "vol60": 0.5, "gross5m": 50.0, "tod": [1.0] * 24}}}}))
    return str(f)


def _run(env, seed, acts):
    env.reset(seed=seed)
    for a in acts:
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return [(f["price"], f["qty"], bool(f.get("is_maker"))) for f in env._episode_fills], info


def _acts(rng, n=160):
    return [np.array([rng.choice([0, 1, 2, 2, 3]), rng.integers(11), rng.integers(5)]) for _ in range(n)]


def test_env_neutral_e3_and_causal_inputs_equal_e2(tmp_path):
    base = {"y": 2.0, "charge": "integrated", "depletion_half_life_s": 0.3}
    e2 = _mk(tmp_path / "a", base, offset_mode="bps", maker_fee_bps=2.0, taker_fee_bps=5.5)
    cal = _calib(tmp_path, e2)
    e3 = _mk(tmp_path / "b", dict(base, state=True, sv="causal", calib=cal), offset_mode="bps", maker_fee_bps=2.0,
             taker_fee_bps=5.5)
    rng = np.random.default_rng(4)
    for seed in range(5):
        acts = _acts(rng)
        f2, i2 = _run(e2, seed, acts)
        f3, i3 = _run(e3, seed, acts)
        assert f2 == f3
        assert i3["implementation_shortfall"].is_total_bps == pytest.approx(i2["implementation_shortfall"].is_total_bps,
                                                                            abs=1e-9)
        assert e3._impact.sigma_d == e2._impact.sigma_d and e3._impact.p.level_model


def test_env_causal_inputs_are_used_and_state_varies(tmp_path, monkeypatch):
    monkeypatch.setattr(IS, "NEUTRAL_START", 0)                      # the synthetic day is shorter than 5 min
    base = {"y": 2.0, "charge": "integrated"}
    probe = _mk(tmp_path / "p", base)
    cal = _calib(tmp_path, probe, coef=(0.0, 0.0, 0.05, 0.0), sv=(0.07, 1234.0))  # gross5m varies
    env = _mk(tmp_path / "e", dict(base, state=True, sv="causal", calib=cal))
    env.reset(seed=0)
    assert (env._impact.sigma_d, env._impact.v_d) == (0.07, 1234.0)
    mult = env._impact._mult
    assert len(mult) == len(env._ticks) and np.all(mult >= 0.75) and np.all(mult <= 1.35)
    assert np.ptp(mult) > 0.01                                        # the state actually varies


def test_env_participation_is_pure_accounting(tmp_path):
    base = {"y": 2.0, "charge": "integrated"}
    e2 = _mk(tmp_path / "a", base, maker_fee_bps=2.0, taker_fee_bps=5.5)
    ep = _mk(tmp_path / "b", dict(base, participation=PART), maker_fee_bps=2.0, taker_fee_bps=5.5)
    rng = np.random.default_rng(6)
    seen = 0.0
    for seed in range(6):
        acts = _acts(rng) if seed % 2 else [np.array([ORDER_TYPE_MARKET, 5, 0])] + [HOLD] * 159
        f2, i2 = _run(e2, seed, acts)
        fp, ip = _run(ep, seed, acts)
        assert f2 == fp
        part = ip["impact_acct_bps"]["part"]
        assert ip["implementation_shortfall"].is_total_bps == pytest.approx(
            i2["implementation_shortfall"].is_total_bps + part, abs=1e-9)
        seen += part
    assert seen > 0


def test_env_fixed_qty_and_last_level_sweep(tmp_path):
    a = _mk(tmp_path / "a", None)
    tiny = {"y": 1e-9, "charge": "integrated"}                       # integrated charge, shift rounds to 0
    b = _mk(tmp_path / "b", tiny, fixed_qty_btc=123.0, sweep_beyond="last_level")
    for seed in range(4):
        a.reset(seed=seed)
        b.reset(seed=seed)
        assert (b.qty_total, b.side, b._episode_start, b._ticks[b._episode_start].ts) == \
            (123.0, a.side, a._episode_start, a._ticks[a._episode_start].ts)
        while True:
            _, _, term, trunc, info = b.step(HOLD)
            if term or trunc:
                break
        beyond = [f for f in b._episode_fills if f.get("beyond_depth")]
        assert beyond                                                # 123 BTC is far beyond the visible book
        last = b._view(min(b._tick_idx, len(b._ticks) - 1))
        deepest = last.ask_prices[-1] if b.side == 1 else last.bid_prices[-1]
        assert beyond[0]["price"] == pytest.approx(deepest)
    with pytest.raises(ValueError):
        _mk(tmp_path / "c", None, sweep_beyond="nearest")
    with pytest.raises(ValueError):
        _mk(tmp_path / "d", None, fixed_qty_btc=0.0)
    for i, bad in enumerate((True, float("inf"), float("nan"))):
        with pytest.raises(ValueError):
            _mk(tmp_path / f"q{i}", None, fixed_qty_btc=bad)
    for i, imp in enumerate((None, {"y": 2.0})):                     # last_level needs the integrated charge
        with pytest.raises(ValueError):
            _mk(tmp_path / f"l{i}", imp, sweep_beyond="last_level")


def test_dense_reward_telescopes_with_every_step2_option(tmp_path, monkeypatch):
    monkeypatch.setattr(IS, "NEUTRAL_START", 0)
    rw = RewardWeights(**DENSE, dense_mtm_is=True)
    probe = _mk(tmp_path / "p", {"y": 2.0, "charge": "integrated"})
    cal = _calib(tmp_path, probe, coef=(-0.3, 0.1, 0.1, 0.1))
    imp = {"y": 2.0, "charge": "integrated", "sv": "causal", "calib": cal, "state": True, "transient_share": 0.2,
           "transient_half_life_s": 5.0, "participation": PART, "depletion_half_life_s": 0.3,
           "depletion_coords": "historical"}
    env = _mk(tmp_path / "e", imp, reward_weights=rw, maker_fee_bps=2.0, taker_fee_bps=5.5,
              mtm_completion_mark="touch", offset_mode="bps", sweep_beyond="last_level")
    rng = np.random.default_rng(8)
    for seed in range(6):
        env.reset(seed=seed)
        phi0, total = env._mtm_prev_phi, 0.0
        while True:
            _, r, term, trunc, info = env.step(np.array([rng.choice([0, 1, 2, 2, 3]), rng.integers(11), rng.integers(5)]))
            total += r
            if term or trunc:
                break
        assert total == pytest.approx(-info["implementation_shortfall"].is_total_bps - phi0, abs=1e-9)


# --- review follow-ups (T20 blind review) -----------------------------------------------------------------------
def test_e3_split_fills_at_one_ts_give_the_same_integral():
    """A real invariant (not the formula restated): splitting one step's quantity into sub-fills at the same ts
    leaves the integral unchanged, with a transient share and a non-neutral multiplier."""
    rng = np.random.default_rng(3)
    mult = 0.8 + 0.5 * rng.random(400)
    for side in (1, -1):
        whole = MarketImpact(_lvl(share=0.3, hl=7.0), SIGMA, 1000.0, side, 100.0, TICK_SIZE, 0, ctx=_ctx(400, mult))
        split = MarketImpact(_lvl(share=0.3, hl=7.0), SIGMA, 1000.0, side, 100.0, TICK_SIZE, 0, ctx=_ctx(400, mult))
        for t in (0, 1300, 1300 + 9000, 30_000):
            q = float(rng.uniform(1, 6))
            parts = rng.dirichlet(np.ones(5)) * q
            i_whole = whole.integrated_adjust([{"price": 100.1, "qty": q, "is_maker": False}], t)[1]
            whole.on_fills([{"price": 100.1, "qty": q, "is_maker": False}], t)
            i_split = 0.0
            for x in parts:
                f = [{"price": 100.1, "qty": float(x), "is_maker": False}]
                i_split += split.integrated_adjust(f, t)[1]
                split.on_fills(f, t)
            assert i_split == pytest.approx(i_whole, rel=1e-10)
            assert split.impact_frac(t) == pytest.approx(whole.impact_frac(t), rel=1e-10)


def test_sell_side_mirrors_buy_for_e3_and_participation():
    mult = np.linspace(0.8, 1.3, 300)
    vol = np.full(300, 0.5)
    p = _lvl(share=0.2, hl=5.0, participation=tuple(sorted(PART.items())))
    buy = MarketImpact(p, SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(300, mult, vol))
    sell = MarketImpact(p, SIGMA, 1000.0, -1, 100.0, TICK_SIZE, 0, ctx=_ctx(300, mult, vol))
    for t, q in ((0, 3.0), (2500, 1.5), (9000, 4.0)):
        fb = [{"price": 100.1, "qty": q, "is_maker": False}]
        fs = [{"price": 99.9, "qty": q, "is_maker": False}]
        assert sell.integrated_adjust(fs, t) == pytest.approx(buy.integrated_adjust(fb, t), rel=1e-12)
        assert sell.participation_charge(fs, t) == pytest.approx(buy.participation_charge(fb, t), rel=1e-12)
        buy.on_fills(fb, t)
        sell.on_fills(fs, t)
        assert sell.shift_ticks(t) == -buy.shift_ticks(t) and buy.shift_ticks(t) > 0


def test_day_state_is_causal():
    rng = np.random.default_rng(1)
    n, k = 4000, 3200
    ts = np.arange(n, dtype=np.int64) * 100
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    b, a, v = rng.random((n, 20)), rng.random((n, 20)), rng.random(n)
    s0 = IS.day_state(ts, mid, b, a, v)
    mid2, b2, a2, v2 = mid.copy(), b.copy(), a.copy(), v.copy()
    mid2[k:] *= 1.01
    b2[k:] *= 3
    a2[k:] *= 3
    v2[k:] += 5
    s1 = IS.day_state(ts, mid2, b2, a2, v2)
    for key in ("depth5m", "vol60", "gross5m"):
        assert np.array_equal(s0[key][:k + 1], s1[key][:k + 1]), key
        assert not np.array_equal(s0[key][k + 1:], s1[key][k + 1:]), key


def test_day_start_multiplier_is_neutral(tmp_path, monkeypatch):
    monkeypatch.setattr(IS, "NEUTRAL_START", 100)
    probe = _mk(tmp_path / "p", {"y": 2.0, "charge": "integrated"})
    cal = _calib(tmp_path, probe, coef=(0.0, 0.0, 0.05, 0.0))
    env = _mk(tmp_path / "e", {"y": 2.0, "charge": "integrated", "state": True, "calib": cal})
    env.reset(seed=0)
    mult = next(iter(env._impact_state_cache.values()))[1]
    assert np.all(mult[:100] == 1.0) and np.ptp(mult[100:]) > 0.01


def test_env_market_volume_matches_the_tape_and_is_warmed_up(tmp_path):
    env = _mk(tmp_path / "e", {"y": 2.0, "charge": "integrated", "participation": PART})
    for seed in range(4):
        env.reset(seed=seed)
        ts = np.array([t.ts for t in env._ticks], dtype=np.int64)
        t01, size = np.asarray(env._tape["ts_01ms"]), np.asarray(env._tape["size"], dtype=float)
        before = t01 <= ts[0] * 10
        m0 = float(np.sum(size[before] * 0.5 ** ((ts[0] * 10 - t01[before]) / (PART["half_life_s"] * 1e4))))
        mk = env._impact._mkt
        assert mk[0] == pytest.approx(m0, rel=1e-12, abs=1e-12)
        per = IS.tape_per_interval(ts, t01, size)
        dec = 0.5 ** (np.diff(ts) / 1000.0 / PART["half_life_s"])
        assert np.allclose(mk[1:] - mk[:-1] * dec, per[1:], atol=1e-9)


def test_env_forced_sweep_pays_participation(tmp_path):
    env = _mk(tmp_path / "e", {"y": 2.0, "charge": "integrated", "participation": PART})
    _, info = _run(env, 1, [HOLD] * 400)
    acct = env._impact_acct
    assert acct["part"] > 0 and acct["adj_forced"] >= acct["part"] - 1e-12


def test_causal_sv_skips_unusable_and_stale_days():
    st = {"2025-01-01": (0.02, 100.0), "2025-01-02": (0.0, 100.0), "2025-01-03": (0.03, 0.0),
          "2025-01-04": (0.04, 200.0)}
    s, v, n = IS.causal_sv("2025-01-05", st)
    assert n == 2 and v == pytest.approx(150.0) and s == pytest.approx(math.sqrt((0.02 ** 2 + 0.04 ** 2) / 2))
    s, v, n = IS.causal_sv("2025-01-20", st)                         # nothing within 7 days: latest usable
    assert (s, v, n) == (0.04, 200.0, 1)
    with pytest.raises(ValueError):
        IS.causal_sv("2025-03-01", st)                               # stale (> 30 days)


def test_transient_level_factor_matches_the_simulator():
    """Uniform flow X over 300 s: the simulator's end level / (k sqrt X) equals the factor y is rescaled by."""
    share, hl = 0.3, 60.0
    m = MarketImpact(_lvl(share=share, hl=hl), SIGMA, 1000.0, 1, 100.0, TICK_SIZE, 0, ctx=_ctx(3001))
    n, x = 3000, 30.0
    for i in range(n):
        m.on_fills([{"price": 100.1, "qty": x / n, "is_maker": False}], i * 100)
    k = SIGMA / math.sqrt(1000.0)
    assert m.impact_frac(n * 100) / (k * math.sqrt(x)) == pytest.approx(IS.transient_level_factor(share, hl), rel=1e-9)
