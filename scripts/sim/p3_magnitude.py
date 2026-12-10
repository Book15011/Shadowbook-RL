"""Pillar 3 C5: economic magnitude table for the benchmark orders (user review 2026-12-10, item C5). Reads only FIT-a
(2025-02-01..04-30) calibration data: the F2 day extracts (sigma_D, V_D, 5-min buckets) and the raw Bybit BTCUSDT L2
snapshots of the same days (100 ms, 20 levels). No V1 / V2 days.

Orders: 5 / 20 / 50 BTC, buy and sell (averaged), started at sampled gap-free 5-min bucket starts s0 (every 12th
bucket, i.e. hourly; the 30-min window after s0 must be gap-free).
Schedules (all-taker, so every component is mechanical and comparable; passive strategies need the simulator):
  immediate  one sweep of Q at s0;
  5 min      TWAP of market child orders, Q/30 every 10 s (s0 + 100 k snapshots, k = 0..29);
  30 min     TWAP of market child orders, Q/180 every 10 s (k = 0..179).
Per order:
  sigma_D, V_D     the env's frozen causal values (results/t20_impact_calib.json, frozen_params.causal_sv; they
                   include the January history);
  window volume    tape gross taker volume in the execution window (5 min: the bucket; 30 min: six buckets;
                   immediate: the 5-min bucket, for reference); participation = Q / (Q + window volume);
  opposite side    20-level visible depth of the side we take at s0; Q / depth;
  half-spread      (best - mid) / mid, quantity-weighted over the child orders;
  mechanical       walk of the visible book beyond the touch, (VWAP - best) / mid, quantity-weighted; quantity
                   beyond the 20 levels is priced with the env's extrapolation (lob_execution_env._sweep_fills:
                   visible density continued, filled at the midpoint of the extension). Replay: no depletion
                   between child orders (the env's depletion would add a little for the immediate sweep only);
  fee              taker 5.5 bp (configs/system_v3.yaml);
  impact           E2: k = Y sigma_D / sqrt(V_D), Y = 1.396; peak = terminal = k sqrt(Q) (permanent), average cost
                   (2/3) k sqrt(Q) for any schedule. E3 (state multiplier m = 1, i.e. the FIT-a mean): y_sim from
                   F2, transient share 0.14 with 60-s half-life, the env's level recursion stepped at the child
                   times; peak = the maximum level, terminal = the level 30 min after the last child.
                   x0.33 = 0.33 x E2. P-weak / P-strong: the env's participation charge on taker fills
                   (a_bps 0.25 / 1.0, rho_ref 0.1, beta 0.5, half-life 20 s, floor 2 BTC). The market tape
                   volume M at each child order is computed as the env does: the decayed tape (20-s half-life)
                   of the real trades up to that time, trades after the episode start credited at the end of
                   their 100-ms interval (env convention; independent review 2026-12-10).
  total (E2)       half-spread + mechanical + fee + E2 average impact cost (all in bp of the arrival mid).
Liquidity terciles: depth5m at s0 (impact_state.day_state: one-side mean 20-level depth over the previous 5 min),
with the F2-frozen 5-minute cuts (results/sim/f2_frozen.json, cuts.A_5m.depth5m_terciles; also used by D2).
Talos comparison: an order of USD 1 million (Q = 1e6 / median FIT-a mid) over one hour, E2 and E3 (60-min TWAP).
usage: p3_magnitude.py <f2_extract_dir> <repo_root> <out_json>
"""
import glob
import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np

FITA = ("2025-02-01", "2025-04-30")
SIZES = (5.0, 20.0, 50.0)
SCHED = {"immediate": 1, "5min": 30, "30min": 180}
Y_E2 = 1.396
TAKER_FEE = 5.5
TICK = 0.1
PART = {"P-weak": 0.25, "P-strong": 1.0}
RHO_REF, BETA, P_HL, P_FLOOR = 0.1, 0.5, 20.0, 2.0
GLX, GLW = np.polynomial.legendre.leggauss(32)


def walk(prices, sizes, q, side):
    """VWAP of a market order of q against one side (20 levels); env extrapolation beyond the visible depth."""
    s = np.maximum(sizes, 0.0)
    cum = np.cumsum(s)
    take = np.clip(q - np.r_[0.0, cum[:-1]], 0.0, s)
    cost = float(np.sum(take * prices))
    filled = float(take.sum())
    rem = q - filled
    if rem > 1e-12:
        span = max(abs(prices[-1] - prices[0]), TICK)
        ext = span * (rem / cum[-1]) if cum[-1] > 0 else span
        cost += rem * (prices[-1] + side * ext / 2.0)
    return cost / q, max(rem, 0.0)


def e3_path(k, q_list, dt, phi_, hl):
    """Env level model (market_impact docstring) with m = 1: returns (average cost per unit, peak level, level 30 min
    after the last child). k in bp per sqrt(BTC)."""
    f = 0.5 ** (dt / hl) if dt > 0 else 1.0
    P = Tr = Qc = Qd = 0.0
    integ, peak = 0.0, 0.0

    def G(Q0, q):
        return (2.0 / 3.0) * ((Q0 + q) ** 1.5 - Q0 ** 1.5) - math.sqrt(Q0) * q
    for i, q in enumerate(q_list):
        if i:
            Tr *= f
            Qd *= f
        integ += (P + Tr) * q + (1 - phi_) * k * G(Qc, q) + phi_ * k * G(Qd, q)
        P += (1 - phi_) * k * (math.sqrt(Qc + q) - math.sqrt(Qc))
        Tr += phi_ * k * (math.sqrt(Qd + q) - math.sqrt(Qd))
        Qc += q
        Qd += q
        peak = max(peak, P + Tr)
    term = P + Tr * 0.5 ** (1800.0 / hl)
    return integ / sum(q_list), peak, term


def part_cost(a_bps, q_list, dt, m_list):
    """Env participation charge (taker fills), per unit, bp. m_list = the decayed market tape M (BTC) at each child."""
    f = 0.5 ** (dt / P_HL) if dt > 0 else 1.0
    X0, tot = 0.0, 0.0
    for i, q in enumerate(q_list):
        if i:
            X0 *= f
        M = max(float(m_list[i]), P_FLOOR)
        xs = (GLX + 1) / 2 * q
        rho = (X0 + xs) / (M + X0 + xs)
        tot += np.sum(GLW / 2 * q * a_bps * (rho / RHO_REF) ** BETA)
        X0 += q
    return float(tot / sum(q_list))


def main(d, root, outp):
    t_start = time.time()
    sys.path.insert(0, root)
    import importlib.util               # load the reader by path: src.data/__init__ pulls in network modules
    spec = importlib.util.spec_from_file_location("l2_numeric_format",
                                                  os.path.join(root, "src/data/l2_numeric_format.py"))
    l2f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(l2f)
    read_day = l2f.read_day
    with open(os.path.join(root, "results/sim/f2_frozen.json")) as fh:
        F2 = json.load(fh)
    E3 = F2["params"]["E3"]
    dcut = np.asarray(F2["cuts"]["A_5m"]["depth5m_terciles"], float)
    with open(os.path.join(root, "results/t20_impact_calib.json")) as fh:
        CSV = json.load(fh)["frozen_params"]["causal_sv"]
    recs = {}
    for f in sorted(glob.glob(os.path.join(d, "day_*.pkl"))):
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        assert r["day"] <= "2025-05-31"
        recs[r["day"]] = r
    rows = []
    mids = []
    for day, r in sorted(recs.items()):
        if not (FITA[0] <= day <= FITA[1]):
            continue
        if day not in CSV:
            continue
        sc, vc = float(CSV[day][0]), float(CSV[day][1])
        U = r["A"]["5m"]
        s0 = U["s0"].astype(np.int64)
        gap = U["gap"].astype(bool)
        pos = {int(s): j for j, s in enumerate(s0)}
        cand = []
        for j, s in enumerate(s0):
            if j % 12:
                continue
            js = [pos.get(int(s) + 3000 * i) for i in range(6)]
            if any(x is None or gap[x] for x in js):
                continue
            cand.append((j, js))
        if not cand:
            continue
        L = read_day(os.path.join(root, "data/raw_l2_bybit_numeric/BTCUSDT", f"l2-BTCUSDT-{day}.npzst"))
        n = len(L["ts"])
        ts = np.asarray(L["ts"], np.int64)                      # ms
        with np.load(os.path.join(root, "data/raw_trades_bybit/BTCUSDT", f"trades-{day}.npz")) as z:
            keep = z["rpi"] == 0
            tt = z["ts_01ms"][keep].astype(np.int64)            # 0.1 ms
            tsz = z["size"][keep].astype(float)
        o = np.argsort(tt, kind="stable")
        tt, tsz = tt[o], tsz[o]
        ktr = np.searchsorted(ts * 10, tt, "left")             # interval of each trade: ts[k-1] < t <= ts[k]
        tend = np.where(ktr < n, ts[np.minimum(ktr, n - 1)] * 10, tt)
        HL01 = P_HL * 1e4
        k_e2 = Y_E2 * sc / math.sqrt(vc) * 1e4
        k_e3 = E3["y_sim"] * sc / math.sqrt(vc) * 1e4
        for j, js in cand:
            s = int(s0[j])
            if s + 18000 >= n:
                continue
            mid0 = float(L["mid_price"][s])
            mids.append(mid0)
            g5, g30 = float(U["G"][j]), float(sum(U["G"][x] for x in js))
            kids = s + 100 * np.arange(180)
            Mk = np.empty(180)
            for i, kk in enumerate(kids):                     # env's decayed market tape at each child time
                T = ts[kk] * 10
                lo, hi = np.searchsorted(tt, T - 30 * HL01, "left"), np.searchsorted(tt, T, "right")
                te = np.where(tt[lo:hi] > ts[s] * 10, tend[lo:hi], tt[lo:hi])
                Mk[i] = float(np.sum(tsz[lo:hi] * 0.5 ** ((T - te) / HL01)))
            for q in SIZES:
                for sname, N in SCHED.items():
                    ks = s + 100 * np.arange(N)
                    rec = {"day": day, "s0": s, "Q": q, "sched": sname, "sigma_D": sc, "V_D": vc,
                           "depth5m": float(U["depth5m"][j]), "win_vol": g30 if sname == "30min" else g5}
                    rec["participation"] = q / (q + rec["win_vol"])
                    hs, mech, dep = [], [], []
                    for side in (1, -1):
                        P_, S_ = (L["ask_prices"], L["ask_sizes"]) if side == 1 else (L["bid_prices"], L["bid_sizes"])
                        best = (L["best_ask"] if side == 1 else L["best_bid"])
                        h_, m_ = 0.0, 0.0
                        for kk in ks:
                            mid = float(L["mid_price"][kk])
                            vw, _ = walk(np.asarray(P_[kk], float), np.asarray(S_[kk], float), q / N, side)
                            h_ += side * (float(best[kk]) - mid) / mid * 1e4 / N
                            m_ += side * (vw - float(best[kk])) / mid * 1e4 / N
                        hs.append(h_)
                        mech.append(m_)
                        dep.append(float(np.sum(np.maximum(S_[s], 0.0))))
                    rec["half_spread_bp"] = float(np.mean(hs))
                    rec["mechanical_bp"] = float(np.mean(mech))
                    rec["opp_depth20_btc"] = float(np.mean(dep))
                    rec["Q_over_depth20"] = q / rec["opp_depth20_btc"]
                    ql = [q / N] * N
                    rec["E2_peak_bp"] = rec["E2_terminal_bp"] = k_e2 * math.sqrt(q)
                    rec["E2_avg_bp"] = (2.0 / 3.0) * k_e2 * math.sqrt(q)
                    a3, p3, t3 = e3_path(k_e3, ql, 10.0, E3["phi"], E3["half_life_s"])
                    rec.update({"E3_avg_bp": a3, "E3_peak_bp": p3, "E3_terminal_bp": t3,
                                "x0.33_avg_bp": 0.33 * rec["E2_avg_bp"]})
                    rec["M_tape_btc_first_child"] = float(Mk[0])
                    for pk, a in PART.items():
                        rec[f"{pk}_extra_bp"] = part_cost(a, ql, 10.0, Mk[:N])
                    rec["fee_bp"] = TAKER_FEE
                    rec["total_E2_bp"] = rec["half_spread_bp"] + rec["mechanical_bp"] + TAKER_FEE + rec["E2_avg_bp"]
                    rows.append(rec)
        del L
        print(day, len(rows), f"{time.time() - t_start:.0f}s", flush=True)
    keys = ("sigma_D", "V_D", "win_vol", "participation", "opp_depth20_btc", "Q_over_depth20", "half_spread_bp",
            "mechanical_bp", "E2_peak_bp", "E2_terminal_bp", "E2_avg_bp", "E3_peak_bp", "E3_terminal_bp", "E3_avg_bp",
            "x0.33_avg_bp", "P-weak_extra_bp", "P-strong_extra_bp", "fee_bp", "total_E2_bp")
    out = {"definition": __doc__.split("usage:")[0].strip(), "n_orders_per_cell": None, "days": len({r["day"] for r in rows}),
           "depth5m_tercile_cuts_btc_F2_frozen": [float(c) for c in dcut],
           "sampled_bucket_depth5m_terciles_for_reference": [float(c) for c in np.quantile(
               [r["depth5m"] for r in rows if r["Q"] == SIZES[0] and r["sched"] == "immediate"], [1 / 3, 2 / 3])], "E3_params_used": E3 | {"m": 1.0},
           "median_mid_usd": float(np.median(mids)), "table": {}, "by_tercile_p50": {}, "code_md5": {}}
    for p_ in (__file__,):
        with open(p_, "rb") as fh:
            out["code_md5"][os.path.basename(p_)] = hashlib.md5(fh.read()).hexdigest()
    for q in SIZES:
        for sname in SCHED:
            sel = [r for r in rows if r["Q"] == q and r["sched"] == sname]
            out["n_orders_per_cell"] = len(sel)
            cell = {}
            for k in keys:
                v = np.array([r[k] for r in sel])
                cell[k] = {"p10": float(np.percentile(v, 10)), "p50": float(np.median(v)),
                           "p90": float(np.percentile(v, 90)), "mean": float(v.mean())}
            out["table"][f"{int(q)}BTC_{sname}"] = cell
            terc = np.searchsorted(dcut, [r["depth5m"] for r in sel], "right")
            out["by_tercile_p50"][f"{int(q)}BTC_{sname}"] = {
                f"tercile_{t}": {k: float(np.median([r[k] for r, tt in zip(sel, terc) if tt == t]))
                                 for k in ("participation", "Q_over_depth20", "mechanical_bp", "E2_avg_bp",
                                           "E3_avg_bp", "P-weak_extra_bp", "P-strong_extra_bp", "total_E2_bp")}
                for t in range(3)}
            out["by_tercile_n"] = {f"tercile_{t}": int(np.sum(terc == t)) for t in range(3)}
    # Talos order-of-magnitude comparison: USD 1 million over one hour (E2 is schedule-free; E3 60-min TWAP)
    qt = 1e6 / out["median_mid_usd"]
    ks2 = np.array([Y_E2 * r["sigma_D"] / math.sqrt(r["V_D"]) * 1e4 for r in rows if r["Q"] == 5 and r["sched"] == "immediate"])
    ks3 = ks2 * E3["y_sim"] / Y_E2
    e3t = [e3_path(k, [qt / 360] * 360, 10.0, E3["phi"], E3["half_life_s"])[0] for k in ks3]
    vd = np.array([r["V_D"] for r in rows if r["Q"] == 5 and r["sched"] == "immediate"])
    out["talos_usd1m_1h"] = {"Q_btc": qt, "E2_avg_bp_p50": float(np.median((2 / 3) * ks2 * math.sqrt(qt))),
                             "E3_avg_bp_p50": float(np.median(e3t)),
                             "participation_vs_bybit_hourly_avg_p50": float(np.median(qt / (qt + vd / 24)))}
    out["secs"] = round(time.time() - t_start, 1)
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: {kk: round(vv["p50"], 3) for kk, vv in v.items() if kk in (
        "participation", "Q_over_depth20", "mechanical_bp", "E2_avg_bp", "E3_avg_bp", "total_E2_bp")}
        for k, v in out["table"].items()}, indent=0))
    print("talos", out["talos_usd1m_1h"])
    print("EXIT 0", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
