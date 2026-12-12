"""A4 D2-T (prereg 5.34, user 2026-12-11) and O2 (docs/a4_addenda.md): matched intervention traces on D2's 2 FIT-a
smoke windows (A-2). Descriptive: the trace states what the simulator does, not whether it is realistic. Nothing
changes the dynamics; the harness controls below are recorded (A-15).

Per window, environments E0, E2, E3 with common random numbers (D2's window seed), a 20-BTC buy:
  (a) SWEEP at s0, then a passive 1-BTC bid at the touch held for 60 s; logged for 120 s from s0. Order size 22 BTC
      (1 BTC is never traded, so a passive fill does not complete the order and end the episode).
      Market orders (100% of remaining, capped at 20 BTC minus what is filled: the env's ceiling-cap hook set for the
      probe) repeat until 20 BTC are filled; then a LIMIT at offset 0 bps (the touch) for the remaining 1 BTC; HOLD;
      at 60 s the resting bid is removed (the env has no pure cancel); the horizon's end sweep is switched off.
      The number of market orders differs across environments (depletion), so the bid is placed at different times.
  (b) the 5-minute TWAP (as D2), logged until it completes (the episode ends there, before 300 s).
Logged at every 100-ms step: historical and view best bid / ask / mid, view spread, visible size at the best three
levels per side (view and historical), the shift S (ticks), the outstanding depletion by level, our resting order's
absolute and historical-equivalent price, queue ahead and fills, taker fills (price, size), the synthetic integrated
charge, IS split into the fill-price part and the synthetic part (no fees; bp of arrival per BTC executed), the observation
vector, and O2's counterfactual vector:
  indices 2-9 and 19-38 from the view's book (shift and outstanding depletion applied), with the env's own feature
  functions and the same (historical) normalisers; indices 12 and 40 with our taker fills added to the tape in the
  interval they execute in; every other index unchanged. Self-checks: without our trades the recomputed tape
  features equal the env's series; under E0 the book features equal the observation exactly.
Check table per environment: tape identical across environments; observation identical across environments (per
index); view spread vs history; time until the outstanding depletion < 10% of the size taken; passive fills and
queue position in (a); the cost split. O2 per feature, environment and probe: share of steps with |cf - hist| > 0.1
(the feature's own normalised units), p99 and max of |cf - hist|, and how long the difference lasts after each of
our taker fills (s until it is first <= 0.1, running through later fills and cut at the end of the trace; median and
max: not a per-fill persistence).
usage: d2t_trace.py <outdir> [figdir]
"""
import hashlib
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d2_intervention as D  # noqa: E402  (sets cwd and paths)

import numpy as np  # noqa: E402

ENVS = ("E0", "E2", "E3")
QTY, PASSIVE, IDLE = 20.0, 1.0, 1.0
HA, HOLD_TICKS = 1200, 600
THR = 0.1
BOOK_IDX = list(range(2, 10)) + list(range(19, 39))
TAPE_IDX = [12, 40]


def _sizes3(prices, sizes):
    s = np.zeros(3)
    k = min(3, len(sizes))
    s[:k] = sizes[:k]
    return s


def _log_row(env, new_fills, obs):
    i = env._tick_idx
    tk = env._ticks[i]
    vw = env._view(i)
    imp = env._impact
    S = imp.shift_ticks(tk.ts) if imp is not None else 0
    depl = {}
    if imp is not None:
        for k in list(imp.depl):
            a = imp._depl_at(k, tk.ts)
            if a > 1e-12:
                depl[int(k)] = float(a)
    rs = env._resting
    F = env._episode_fills
    arr = env.arrival_price
    q = max(sum(f["qty"] for f in F), 1e-12)               # per BTC executed so far
    fill_part = sum(env.side * (f["price"] - arr) * f["qty"] for f in F) / (arr * q) * 1e4
    acct = dict(env._impact_acct) if imp is not None else {}
    return {"tick": int(i - env._episode_start), "ts": int(tk.ts),
            "h_bid": float(tk.best_bid), "h_ask": float(tk.best_ask), "h_mid": float(tk.mid_price),
            "v_bid": float(vw.best_bid), "v_ask": float(vw.best_ask), "v_mid": float(vw.mid_price),
            "v_spread": float(vw.spread), "h_spread": float(tk.spread),
            "h_b3": _sizes3(tk.bid_prices, tk.bid_sizes), "h_a3": _sizes3(tk.ask_prices, tk.ask_sizes),
            "v_b3": _sizes3(vw.bid_prices, vw.bid_sizes), "v_a3": _sizes3(vw.ask_prices, vw.ask_sizes),
            "S": int(S), "depl": depl, "depl_total": float(sum(depl.values())),
            "rest_px": None if rs is None else float(env._resting_price),
            "rest_px_hist": None if rs is None else float(env._hist_price(env._resting_price, i)),
            "q_ahead": None if rs is None else float(rs.q_ahead),
            "rest_filled": None if rs is None else float(rs.filled_qty),
            "maker_qty": float(sum(f["qty"] for f in new_fills if f.get("is_maker"))),
            "taker": [(float(f["price"]), float(f["qty"])) for f in new_fills if not f.get("is_maker")],
            "charge_adj": float(acct.get("adj", 0.0)) / (arr * q) * 1e4,
            "is_fill_part": float(fill_part), "is_synth_part": float(acct.get("adj", 0.0)) / (arr * q) * 1e4,
            "obs": np.asarray(obs, np.float32), "qty_remaining": float(env.qty_remaining),
            "_vb": (np.asarray(vw.bid_prices, float).copy(), np.asarray(vw.ask_prices, float).copy(),
                    np.asarray(vw.bid_sizes, float).copy(), np.asarray(vw.ask_sizes, float).copy())}


def _wrap(env, rows):
    orig = env.step

    def step(a, _o=orig):
        n0 = len(env._episode_fills)
        r = _o(a)
        rows.append(_log_row(env, env._episode_fills[n0:], r[0]))
        rows[-1]["tick_before"] = rows[-1]["tick"] - 1
        return r

    env.step = step
    return orig


def probe_a(win, mem, ts_day):
    import t20_members as TM
    from src.envs.lob_execution_env import ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET
    w = D._fw("FITA", win["day"], HA)
    fw, env = w["fw"], w["fw"].unwrapped
    TM.set_member(env, mem)
    env.fixed_qty_btc = QTY + PASSIVE + IDLE               # IDLE never trades, so a passive fill does not end it
    env._pin, env._pin_rng = (win["s0"], 1), None
    fc = env.force_complete_at_horizon
    rows = []
    fw.reset(seed=win["seed"])
    assert int(env._ticks[env._episode_start].ts) == int(ts_day[win["s0"]]) and env.side == 1
    snap = _snapshot(env)
    _wrap(env, rows)
    env.force_complete_at_horizon = False
    try:
        env._ceiling_cap = lambda: max(0.0, QTY - (env.qty_total - env.qty_remaining))
        n_mkt = 0
        while env.qty_total - env.qty_remaining < QTY - 1e-9 and n_mkt < 100:
            _, _, term, trunc, _ = env.step(np.array([ORDER_TYPE_MARKET, 5, 4]))
            n_mkt += 1
            assert not (term or trunc)
        env._ceiling_cap = lambda: PASSIVE
        _, _, term, trunc, _ = env.step(np.array([ORDER_TYPE_LIMIT, 5, 4]))
        assert env._resting is not None and abs(env._resting.own_qty_remaining - PASSIVE) < 1e-9
        placed = len(rows)
        while len(rows) < HA - 1:
            if len(rows) == placed + HOLD_TICKS and env._resting is not None:
                env._resting = None
                env._resting_price = None
                env._resting_side = None
            _, _, term, trunc, _ = env.step(np.array([ORDER_TYPE_HOLD, 5, 0]))
            if term or trunc:
                break
    finally:
        del env.step
        del env._ceiling_cap
        env.force_complete_at_horizon = fc
    return {"rows": rows, "n_market_steps": n_mkt, "placed_step": placed, "snap": snap}


def probe_b(win, mem, ts_day):
    import t15_risk as T
    import t20_members as TM
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = D._fw("FITA", win["day"], 3000)
    env = w["fw"].unwrapped
    TM.set_member(env, mem)
    env.fixed_qty_btc = QTY
    env._pin, env._pin_rng = (win["s0"], 1), None
    rows = []
    _wrap(env, rows)
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    try:
        run_episode(env, T._TagPol(TWAPPolicy(n_slices=10)), seed=win["seed"], horizon_ticks=3000)
    finally:
        del env.step
    assert int(env._ticks[env._episode_start].ts) == int(ts_day[win["s0"]]) and env.side == 1
    return {"rows": rows, "snap": _snapshot(env)}


def _snapshot(env):
    """What O2 needs from the env after reset: the episode's ticks (historical), normalisers and the tape."""
    t = env._ticks
    return {"start": int(env._episode_start), "lookback": int(env.lookback_ticks),
            "mid": np.array([x.mid_price for x in t]), "ts": np.array([x.ts for x in t], np.int64),
            "spread_p95": float(env._spread_p95),
            "ret1s_rmean": env._ret1s_rmean.copy(), "ret1s_rstd": env._ret1s_rstd.copy(),
            "ret5s_rmean": env._ret5s_rmean.copy(), "ret5s_rstd": env._ret5s_rstd.copy(),
            "rv60s_rmean": env._rv60s_rmean.copy(), "rv60s_rstd": env._rv60s_rstd.copy(),
            "bdm": env._book_depth_mean.copy(), "bds": env._book_depth_std.copy(),
            "flow5": env._flow5s_series.copy(), "flow60": env._flow60s_series.copy(),
            "best_bid": np.array([x.best_bid for x in t]), "best_ask": np.array([x.best_ask for x in t]),
            "tape_side": env._tape["side"].copy(), "tape_size": env._tape["size"].copy(),
            "tape_bounds": np.asarray(env._tape_bounds).copy(), "tick_s": float(env.tick_interval_s),
            "tape_md5": hashlib.md5(np.ascontiguousarray(env._tape["size"]).tobytes()
                                    + np.ascontiguousarray(env._tape["side"]).tobytes()).hexdigest()}


def counterfactual(res, side=1):
    """O2: counterfactual obs per logged row; self-checks against the env's own series."""
    from src.data.features import obi, zscore
    from src.envs.lob_execution_env import TICK_SIZE, _rolling_return, _rolling_rms, _rolling_sum
    sn, rows = res["snap"], res["rows"]
    n, st = len(sn["mid"]), sn["start"]
    t5, t60 = max(1, round(5.0 / sn["tick_s"])), max(1, round(60.0 / sn["tick_s"]))
    # tape signed / absolute volume per interval, exactly as _precompute_feature_series (tape_flow_features)
    b = sn["tape_bounds"]
    lo, hi = int(b[0]), int(b[-1])
    k = np.searchsorted(b - lo, np.arange(hi - lo), side="right")
    ts_, sz_ = sn["tape_side"][lo:hi], sn["tape_size"][lo:hi]
    buy = np.bincount(k, weights=np.where(ts_ == 1, sz_, 0.0), minlength=n)[:n]
    sell = np.bincount(k, weights=np.where(ts_ == -1, sz_, 0.0), minlength=n)[:n]
    signed, absvol = buy - sell, buy + sell
    signed[0] = absvol[0] = 0.0
    f5 = np.clip(np.divide(_rolling_sum(signed, t5), _rolling_sum(absvol, t5) + 1e-9), -1.0, 1.0)
    f60 = np.clip(np.divide(_rolling_sum(signed, t60), _rolling_sum(absvol, t60) + 1e-9), -1.0, 1.0)
    chk_tape = float(max(np.max(np.abs(f5 - sn["flow5"])), np.max(np.abs(f60 - sn["flow60"]))))
    own_s, own_a = np.zeros(n), np.zeros(n)
    cf_mid = sn["mid"].copy()
    for r in rows:
        i = st + r["tick"]
        cf_mid[i] = r["v_mid"]
        q = sum(x[1] for x in r["taker"])
        if q > 0:
            j = st + r["tick_before"] + 1
            own_s[j] += side * q
            own_a[j] += q
    g5 = np.clip(np.divide(_rolling_sum(signed + own_s, t5), _rolling_sum(absvol + own_a, t5) + 1e-9), -1.0, 1.0)
    g60 = np.clip(np.divide(_rolling_sum(signed + own_s, t60), _rolling_sum(absvol + own_a, t60) + 1e-9),
                  -1.0, 1.0)
    r5 = _rolling_return(cf_mid, t5)
    rv = _rolling_rms(_rolling_return(cf_mid, 1), t60)
    out = []
    for r in rows:
        i = st + r["tick"]
        h = r["obs"].astype(float)
        c = h.copy()
        c[2] = float(np.clip(r["v_spread"] / sn["spread_p95"], 0.0, 1.0))
        pr = cf_mid[i - sn["lookback"]]
        c[3] = zscore((cf_mid[i] - pr) / pr if pr > 0 else 0.0, sn["ret1s_rmean"][i], sn["ret1s_rstd"][i])
        c[4] = zscore(r5[i], sn["ret5s_rmean"][i], sn["ret5s_rstd"][i])
        c[5] = zscore(rv[i], sn["rv60s_rmean"][i], sn["rv60s_rstd"][i])
        vb = r["_vb"]
        o1 = obi(*vb, k=1) if len(vb[0]) else 0.0
        o5 = obi(*vb, k=5) if len(vb[0]) >= 5 else o1
        o10 = obi(*vb, k=10) if len(vb[0]) >= 10 else o5
        c[6], c[7], c[8] = o1, o5, o10
        bp, ap, bs, as_ = vb
        if len(bs) and len(as_) and (bs[0] + as_[0]) > 0:
            micro = (bp[0] * as_[0] + ap[0] * bs[0]) / (bs[0] + as_[0])
        else:
            micro = r["v_mid"]
        c[9] = float(np.clip((micro - r["v_mid"]) / TICK_SIZE, -5.0, 5.0))
        s20 = np.zeros(20)
        s20[:min(10, len(bs))] = bs[:10]
        s20[10:10 + min(10, len(as_))] = as_[:10]
        c[19:39] = [zscore(float(s20[j]), sn["bdm"][i, j], sn["bds"][i, j]) for j in range(20)]
        c[12], c[40] = g5[i], g60[i]
        out.append(c)
    return np.array(out), chk_tape


def _o2_stats(cf, hist, rows):
    d = np.abs(cf - hist)
    ts = np.array([r["ts"] for r in rows])
    fills = [j for j, r in enumerate(rows) if r["taker"]]
    st = {}
    for f in BOOK_IDX + TAPE_IDX:
        x = d[:, f]
        pers = []
        for j in fills:
            k = j
            while k < len(x) and x[k] > THR:
                k += 1
            pers.append((ts[min(k, len(x) - 1)] - ts[j]) / 1000.0 if k > j else 0.0)
        st[str(f)] = {"share_gt_0.1": round(float(np.mean(x > THR)), 4), "p99": round(float(np.percentile(x, 99)), 4),
                      "max": round(float(x.max()), 4),
                      "persist_after_fill_s_median": round(float(np.median(pers)), 1) if pers else None,
                      "persist_after_fill_s_max": round(float(np.max(pers)), 1) if pers else None}
    return st


def main():
    outdir = sys.argv[1]
    figdir = sys.argv[2] if len(sys.argv) > 2 else outdir
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    from src.data.l2_numeric_format import read_day
    W = json.load(open(f"{D.OUTDIR.format(s='FITA')}/windows.json"))["windows"][:D.N_SMOKE]
    assert len(W) == 2 and all("2025-02-01" <= w["day"] <= "2025-04-30" for w in W)
    summary = {"rules": __doc__.split("usage:")[0], "windows": W, "config": D.CFG, "checks": {}, "o2": {},
               "o2_note": "index 2 (view spread) is clipped at 1, where a one-tick spread already sits, so it cannot "
                          "show a wider spread: read view_spread_ne_hist_share instead"}
    for win in W:
        ts_day = np.asarray(read_day(f"data/raw_l2_bybit_numeric/BTCUSDT/l2-BTCUSDT-{win['day']}.npzst")["ts"], np.int64)
        R = {}
        for probe, fn in (("a", probe_a), ("b", probe_b)):
            for mem in ENVS:
                R[(probe, mem)] = fn(win, mem, ts_day)
        for probe in ("a", "b"):
            key = f"{win['idx']}|{probe}"
            ch = {}
            for mem in ENVS:
                res = R[(probe, mem)]
                rows = res["rows"]
                cf, chk_tape = counterfactual(res)
                hist = np.array([r["obs"] for r in rows], float)
                if mem == "E0":
                    dd = np.abs(cf - hist)[:, BOOK_IDX].max()
                    assert dd < 1e-5, f"E0 book features differ: {dd}"
                assert chk_tape < 1e-12, chk_tape
                summary["o2"][f"{key}|{mem}"] = _o2_stats(cf, hist, rows)
                dep = np.array([r["depl_total"] for r in rows])
                taken = sum(q for r in rows for _, q in r["taker"])
                t_end_sweep = rows[res["n_market_steps"] - 1]["ts"] if probe == "a" else None
                below = [r["ts"] for r in rows if t_end_sweep and r["ts"] >= t_end_sweep and r["depl_total"]
                         < 0.1 * QTY]
                below0 = [r["ts"] for r in rows if probe == "a" and r["depl_total"] < 0.1 * QTY
                          and r["ts"] >= t_end_sweep]
                ch[mem] = {"tape_md5": res["snap"]["tape_md5"],
                           "view_spread_ne_hist_share": round(float(np.mean([abs(r["v_spread"] - r["h_spread"]) > 1e-6
                                                                             for r in rows])), 4),
                           "view_spread_mean_ticks": round(float(np.mean([r["v_spread"] for r in rows])) / 0.1, 3),
                           "hist_spread_mean_ticks": round(float(np.mean([r["h_spread"] for r in rows])) / 0.1, 3),
                           "max_depl_total_btc": round(float(dep.max()), 4), "taker_qty": round(taken, 6),
                           "s_until_depletion_below_10pct": None if not below or t_end_sweep is None
                           else round((below[0] - t_end_sweep) / 1000.0, 1),
                           "s_from_s0_until_depletion_below_10pct": None if not below0
                           else round((below0[0] - res["snap"]["ts"][res["snap"]["start"]]) / 1000.0, 1),
                           "n_rows": len(rows), "trace_s": round((rows[-1]["ts"] - rows[0]["ts"]) / 1000.0, 1),
                           "is_fill_part_bp": round(rows[-1]["is_fill_part"], 4),
                           "is_synth_part_bp": round(rows[-1]["is_synth_part"], 4),
                           "max_shift_ticks": int(max(abs(r["S"]) for r in rows)), "tape_check": chk_tape}
                if probe == "a":
                    pl = res["placed_step"] - 1                    # the row of the LIMIT step itself
                    qa = [r["q_ahead"] for r in rows[pl:pl + 1 + HOLD_TICKS] if r["q_ahead"] is not None]
                    ch[mem].update({"n_market_steps": res["n_market_steps"],
                                    "passive_filled_btc": round(float(sum(r["maker_qty"] for r in rows)), 6),
                                    "q_ahead_at_placement": None if not qa else round(qa[0], 4),
                                    "q_ahead_min": None if not qa else round(min(qa), 4),
                                    "first_passive_fill_s": next((round((r["ts"] - rows[pl]["ts"]) / 1000.0, 1)
                                                                  for r in rows[pl:] if r["maker_qty"] > 0), None)})
            hs = {m: np.array([r["obs"] for r in R[(probe, m)]["rows"]], float) for m in ENVS}
            L = min(len(v) for v in hs.values())
            ch["obs_identical_by_index"] = {str(j): bool(all(np.array_equal(hs["E0"][:L, j], hs[m][:L, j])
                                                             for m in ENVS)) for j in range(hs["E0"].shape[1])}
            ch["tape_identical"] = len({ch[m]["tape_md5"] for m in ENVS}) == 1
            summary["checks"][key] = ch
            with open(f"{outdir}/trace_{key.replace('|', '_')}.pkl", "wb") as fh:
                pickle.dump({m: R[(probe, m)]["rows"] for m in ENVS}, fh)
            _figure(R, probe, win, figdir)
    json.dump(summary, open(f"{outdir}/d2t_summary.json", "w"), indent=1, default=float)
    print("wrote", f"{outdir}/d2t_summary.json")


def _figure(R, probe, win, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"E0": "#6b6b6b", "E2": "#2a6fdb", "E3": "#d9480f"}
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for m in ENVS:
        rows = R[(probe, m)]["rows"]
        t = np.array([r["tick"] for r in rows]) / 10.0
        arr = R[(probe, m)]["snap"]["mid"][R[(probe, m)]["snap"]["start"]]
        ax[0].plot(t, [(r["v_mid"] / arr - 1) * 1e4 for r in rows], color=col[m], lw=1.2, label=f"{m} view mid")
        ax[1].plot(t, [r["S"] for r in rows], color=col[m], lw=1.2, label=m)
        ax[2].plot(t, [r["depl_total"] for r in rows], color=col[m], lw=2.2 if m == "E2" else 1.0,
                   ls="--" if m == "E3" else "-", label=m)
        ax[3].plot(t, [r["is_fill_part"] for r in rows], color=col[m], lw=1.2, label=f"{m} fill-price part")
        ax[3].plot(t, [r["is_synth_part"] for r in rows], color=col[m], lw=1.0, ls="--", label=f"{m} synthetic part")
    rows = R[(probe, "E0")]["rows"]
    t = np.array([r["tick"] for r in rows]) / 10.0
    ax[0].plot(t, [(r["h_mid"] / arr - 1) * 1e4 for r in rows], color="k", lw=0.8, ls=":",
               label="historical mid")
    ax[0].set_ylabel("mid vs arrival (bp)")
    ax[1].set_ylabel("shift S (ticks)")
    ax[2].set_ylabel("outstanding depletion (BTC)")
    ax[3].set_ylabel("IS so far, no fees\n(bp per BTC executed)")
    ax[3].set_xlabel("seconds from s0")
    for a in ax:
        a.grid(alpha=0.25)
        a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ttl = "SWEEP 20 BTC, then a 1-BTC bid at the touch for 60 s" if probe == "a" else "5-minute TWAP, 20 BTC"
    fig.suptitle(f"D2-T probe ({probe}): {ttl}; FIT-a {win['day']} s0={win['s0']} (smoke window {win['idx']})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{figdir}/d2t_w{win['idx']}_{probe}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
