"""A4 Pillar 4 (prereg section 7), latency: minimum-size taker orders under a delay, against Albers et al. (2025).
Values, matching and the reading rule were fixed in docs/f1_addendum_albers_2025.md (2026-12-12) before anything here was
computed. Replay of recorded quotes: no impact, no simulator change, nothing fitted to the paper.

Probes: at every 100-ms snapshot k whose interval (ts[k-1], ts[k]] holds more than 9,500 USD of taker volume (Bybit
  linear, RPI trades not counted), one buy and one sell of 0.001 BTC decided on the book of k and matched on the book of
  k + L. L = 0, 1, 2, 5 snapshots (0 / 100 / 200 / 500 ms); reference L = 1. The fill price is the best opposite quote at
  arrival: the probe never exceeds the best level (`envcheck` shows that the env's delayed orders fill there). Probes with
  a snapshot gap or a step outside 100 +- 50 ms before k + 20 are dropped and counted.
  Sensitivity `accumulating_trigger` (added after the review; the trigger above was fixed before any result and stays the
  reference): a probe at the first k at which 9,500 USD has traded since the last probe, as in the paper's Algorithm 1.
  The book of k already contains the trades that triggered the probe; the paper's last snapshot can be older than them.
slip (bp, negative = worse) = the paper's eq. 5; markout x (bp) = its eq. 7 at k + 11 (1.1 s; sensitivity 7 and 20).
fail: the price seen at submission is gone on arrival, by 0.17 bp or more (primary); by any tick; or on quotes rounded
  outwards to a 0.17-bp grid.
Fits as in the paper: bins of 0.184 bp (markout rounded to the nearest), bins with >= 10 probes, weights = counts;
  c on bins <= 0, alpha + beta x on bins > 0; slippage linear in x over all bins.
Volatility: SD of 500-ms log returns of the microprice in 10-minute windows from the day's start; correlation with the
  window's failure rate, same and previous window, pooled over days.
Verdicts at L = 1, x at 1.1 s, primary failure definition only: alpha - c > 0; beta > 0; slippage slope < 0;
  same-window correlation > 0. consistent: the 95% CI on the paper's side of 0; inconsistent: on the other side; else
  not demonstrated. Levels have no verdict.
  All four checks also pass on a pure random walk (independent review, 2026-12-12), so "consistent" here is not evidence
  for the simulator. What carries information is the size of the failure rate and the exploratory number below.
Exploratory: the same-side markout from ARRIVAL to 1.0 s later, for failed probes only (0 on a random walk). For filled
  probes it adds nothing: probes come in buy / sell pairs, so the two sum to nearly zero by construction.
CIs: 95% percentile day bootstrap, 2,000 resamples, seed 20261209 (p2_score's).
usage: p4_latency.py run <FITB|V1> <workers> <out json> | envcheck <out json>
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import a4_p2_extract as AX  # noqa: E402
import d2_intervention as D2  # noqa: E402  (chdir to the repo root)
import p2_extract as X  # noqa: E402
import p2_score as S  # noqa: E402
from src.envs import impact_state as IS  # noqa: E402

REF = "results/sim/f1_addendum_albers_2025.json"
LAT, HOR = (0, 1, 2, 5), (11, 7, 20)
USD, THR, BIN, NB, MINB = 9500.0, 0.17, 0.184, 400, 10
W10 = 6000
CODE = ("scripts/sim/p4_latency.py", "scripts/sim/p2_extract.py", "scripts/sim/a4_p2_extract.py",
        "src/envs/lob_execution_env.py", REF)
FK = ("thr", "any", "grid")


def triggers(usd):
    """First snapshot at which more than USD has traded since the last trigger (volume accumulates, then resets)."""
    c = np.cumsum(usd)
    out, base = [], 0.0
    while True:
        k = int(np.searchsorted(c, base + USD, side="right"))
        if k >= len(c):
            return np.array(out, np.int64)
        out.append(k)
        base = c[k]


def day_core(ts, bid, ask, bq, aq, vol, accumulate=False):
    """Sufficient statistics of one day. Arrays per snapshot; vol = taker volume (BTC) in (ts[k-1], ts[k]]."""
    n = len(ts)
    mid = (bid + ask) / 2
    top = max(HOR)
    k = triggers(vol * mid) if accumulate else np.where(vol * mid > USD)[0]
    k = k[(k >= 1) & (k + top < n)]
    bad = np.concatenate([[0], np.cumsum(np.abs(np.diff(ts) - 100) > 50)])
    ok = bad[k + top] == bad[k]
    out = {"probe_times": int(len(k)), "dropped_gap": int((~ok).sum())}
    k = k[ok]
    ga, gb = np.ceil(np.log(ask) * 1e4 / THR - 1e-7), np.floor(np.log(bid) * 1e4 / THR + 1e-7)
    # 10-minute volatility (500-ms microprice returns)
    mp = (ask * aq + bid * bq) / np.maximum(aq + bq, 1e-12)
    lr = np.diff(np.log(mp[::5]))
    nw = n // W10
    per = W10 // 5
    v = np.array([np.std(lr[w * per:(w + 1) * per], ddof=1) if len(lr) >= (w + 1) * per - 1 else np.nan for w in range(nw)])
    win = k // W10
    for L in LAT:
        slip = np.concatenate([(ask[k] - ask[k + L]) / ask[k], (bid[k + L] - bid[k]) / bid[k]]) * 1e4
        F = {"thr": slip <= -THR, "any": slip < -1e-9, "grid": np.concatenate([ga[k + L] > ga[k], gb[k + L] < gb[k]])}
        o = {"n": len(slip), "slip": float(slip.sum()), "better": float((slip > 1e-9).sum()),
             **{f"fail_{q}": float(F[q].sum()) for q in FK}}
        w2 = np.concatenate([win, win])
        m = w2 < nw
        cnt = np.bincount(w2[m], minlength=nw)
        rate = np.where(cnt > 0, np.bincount(w2[m], F["thr"][m], minlength=nw) / np.maximum(cnt, 1), np.nan)
        for lab, a, b in (("same", v, rate), ("prev", v[:-1], rate[1:])):
            g = np.isfinite(a) & np.isfinite(b)
            a, b = a[g] * 1e4, b[g]
            o[f"corr_{lab}"] = [len(a), a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum()]
        for H in HOR:
            x = np.concatenate([ask[k + H] / ask[k] - 1, bid[k] / bid[k + H] - 1]) * 1e4
            i = np.clip(np.rint(x / BIN), -NB, NB).astype(int) + NB
            bc = lambda w=None: np.bincount(i, w, minlength=2 * NB + 1).astype(float)  # noqa: E731,B023
            o[f"H{H}"] = {"n": bc(), "slip": bc(slip), **{q: bc(F[q].astype(float)) for q in FK}}
        a1 = k + L + 10                                    # 1.0 s after arrival (k + 15 at most, inside the gap check)
        post = np.concatenate([ask[a1] / ask[k + L] - 1, bid[k + L] / bid[a1] - 1]) * 1e4
        o["post_failed"] = float(post[F["thr"]].sum())
        out[L] = o
    return out


def _day(args):
    set_name, day = args
    assert AX.allowed(day)
    t0 = time.time()
    L, tt, side, size = X.load_day(*(p.format(d=day) for p in AX.PATHS[set_name]))
    ts = np.asarray(L["ts"], np.int64)
    g = lambda a: np.asarray(L[a], float)  # noqa: E731
    a = (ts, g("best_bid"), g("best_ask"), g("bid_sizes")[:, 0], g("ask_sizes")[:, 0], IS.tape_per_interval(ts, tt, size))
    r = day_core(*a)
    r["acc"] = day_core(*a, accumulate=True)
    r["day"], r["secs"] = day, round(time.time() - t0, 1)
    return r


def wls(x, y, w):
    """Weighted line y = a + b x per row of (y, w) (rows = resamples): a, b, R2."""
    sw, sx, sy = w.sum(1), (w * x).sum(1), (w * y).sum(1)
    sxx, sxy, syy = (w * x * x).sum(1), (w * x * y).sum(1), (w * y * y).sum(1)
    d = sw * sxx - sx ** 2
    b = (sw * sxy - sx * sy) / d
    a = (sy - b * sx) / sw
    sse = syy - a * sy - b * sxy
    return a, b, 1 - sse / (syy - sy ** 2 / sw)


def e5(v):
    v = np.asarray(v, float)
    if not np.all(np.isfinite(v)):
        return {"est": None, "ci": [None, None], "note": "not estimable in every resample"}
    return {"est": float(f"{v[0]:.5g}"), "ci": [float(f"{q:.5g}") for q in np.percentile(v[1:], [2.5, 97.5])]}


def num(v):
    return float(f"{v:.4g}") if np.isfinite(v) else None


def verdict(e, sign):
    lo, hi = e["ci"]
    if lo is None or lo <= 0 <= hi:
        return "not demonstrated"
    return "consistent" if (lo > 0) == (sign > 0) else "inconsistent"


def analyse(recs):
    nd = len(recs)
    rng = np.random.default_rng(S.SEED)
    C = np.vstack([np.ones(nd), np.stack([np.bincount(i, minlength=nd) for i in rng.integers(0, nd, (S.NB, nd))])])
    xb = (np.arange(2 * NB + 1) - NB) * BIN
    out = {}
    with np.errstate(all="ignore"):
        for L in LAT:
            T = lambda q: C @ np.array([r[L][q] for r in recs], float)  # noqa: E731,B023
            n = T("n")
            o = {"probes": int(n[0]), "mean_slippage_bp": e5(T("slip") / n), "share_better": e5(T("better") / n),
                 **{f"failure_rate_{q}": e5(T(f"fail_{q}") / n) for q in FK}}
            for lab in ("same", "prev"):
                m, a, b, aa, bb, ab = (C @ np.array([r[L][f"corr_{lab}"] for r in recs], float)).T
                o[f"corr_failure_vol_10min_{lab}"] = e5((m * ab - a * b) / np.sqrt((m * aa - a * a) * (m * bb - b * b)))
            for H in HOR:
                P = {q: np.array([r[L][f"H{H}"][q] for r in recs], float) for q in ("n", "slip", *FK)}
                N = C @ P["n"]
                use = P["n"].sum(0) >= MINB
                h = {"share_of_probes_in_used_bins": float(f"{P['n'].sum(0)[use].sum() / n[0]:.6g}")}
                for q in FK:
                    R = np.where(N > 0, (C @ P[q]) / np.where(N > 0, N, 1), 0.0)
                    le, gt = use & (xb <= 1e-9), use & (xb > 1e-9)
                    c = (N[:, le] * R[:, le]).sum(1) / N[:, le].sum(1)
                    a, b, r2 = wls(xb[gt], R[:, gt], N[:, gt])
                    h[f"failure_model_{q}"] = {"c": e5(c), "alpha": e5(a), "beta_per_bp": e5(b), "alpha_minus_c": e5(a - c),
                                               "r2": num(r2[0])}
                sl = np.where(N > 0, (C @ P["slip"]) / np.where(N > 0, N, 1), 0.0)
                a, b, r2 = wls(xb[use], sl[:, use], N[:, use])
                h["slippage_model"] = {"slope_bp_per_bp": e5(b), "intercept_bp": e5(a), "r2": num(r2[0])}
                o[f"markout_{H / 10:g}s"] = h
            o["EXPLORATORY_failed_probes_markout_1s_from_arrival_bp"] = e5(T("post_failed") / T("fail_thr"))
            out[f"{L * 100}ms"] = o
    z = out["100ms"]
    m = z["markout_1.1s"]
    out["verdicts_at_100ms"] = {
        "failure_jumps_at_markout_0": verdict(m["failure_model_thr"]["alpha_minus_c"], 1),
        "failure_rises_with_markout": verdict(m["failure_model_thr"]["beta_per_bp"], 1),
        "slippage_worsens_with_markout": verdict(m["slippage_model"]["slope_bp_per_bp"], -1),
        "failure_rises_with_volatility": verdict(z["corr_failure_vol_10min_same"], 1)}
    return out


def run(set_name, workers, outp):
    if set_name == "V1":
        days = sorted(d for b in json.load(open(AX.BLOCKS))["periods"]["V1"]["blocks"] for d in b["eval"])
        assert len(days) == 91
    else:
        days = AX.day_set(set_name)
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(_day, [(set_name, d) for d in days]))
    res = {"set": set_name, "days": len(days), "rules": __doc__.split("usage:")[0], "published": json.load(open(REF)),
           "code_md5": {p: S.md5(p) for p in CODE}, "probe_times": sum(r["probe_times"] for r in recs),
           "dropped_gap": sum(r["dropped_gap"] for r in recs), "results": analyse(recs),
           "accumulating_trigger": {"probe_times": sum(r["acc"]["probe_times"] for r in recs),
                                    "dropped_gap": sum(r["acc"]["dropped_gap"] for r in recs),
                                    "results": analyse([r["acc"] for r in recs])}}
    json.dump(res, open(outp, "w"), indent=1, allow_nan=False)
    print("wrote", outp, S.md5(outp), "secs per day", np.median([r["secs"] for r in recs]))
    print(json.dumps(res["results"]["verdicts_at_100ms"], indent=1))


def envcheck(outp, n_win=6, per=10):
    """The env's own delayed orders on FIT-a windows: a 0.001-BTC market order and the 0.1-bp capped immediate-or-cancel
    limit, decided at s0 under E0 and E2, must meet the best opposite quote of snapshot s0 + L."""
    import t20_members as TM
    from src.data.l2_numeric_format import read_day
    from src.envs.lob_execution_env import ORDER_TYPE_HOLD, ORDER_TYPE_LIMIT, ORDER_TYPE_MARKET
    W = json.load(open(D2.OUTDIR.format(s="FITA") + "/windows.json"))["windows"][:n_win]
    rows = []
    for w in W:
        Ld = read_day(f"data/raw_l2_bybit_numeric/BTCUSDT/l2-BTCUSDT-{w['day']}.npzst")
        bid, ask = np.asarray(Ld["best_bid"], float), np.asarray(Ld["best_ask"], float)
        w_ = D2._fw("FITA", w["day"], 3000)
        fw, env = w_["fw"], w_["fw"].unwrapped
        for j in range(per):
            s0 = int(w["s0"]) + 37 * j
            for L in LAT:
                for mem in ("E0", "E2"):
                    for side in (1, -1):
                        for kind, act in (("market", [ORDER_TYPE_MARKET, 5, 4]), ("ioc_0.1bp", [ORDER_TYPE_LIMIT, 6, 4])):
                            TM.set_member(env, mem)
                            env.fixed_qty_btc, env.latency_ticks = 0.001, L
                            env._pin, env._pin_rng = (s0, side), None
                            try:
                                fw.reset(seed=w["seed"])
                                env._ceiling_cap = lambda: 1.0
                                env.step(np.array(act))
                                for _ in range(L):
                                    if not env._episode_fills:
                                        env.step(np.array([ORDER_TYPE_HOLD, 5, 0]))
                                f = list(env._episode_fills)
                            finally:
                                env.latency_ticks = 0
                                env.__dict__.pop("_ceiling_cap", None)
                            opp = ask if side == 1 else bid
                            worse = side * (opp[s0 + L] - opp[s0])
                            cap = np.floor(0.1 * (bid[s0] + ask[s0]) / 2 / 1e4 / 0.1 + 1e-9) * 0.1
                            rows.append({"kind": kind, "L": L, "mem": mem, "filled": bool(f),
                                         "expected": bool(kind == "market" or worse <= cap + 0.05),
                                         "gap_usd": float(abs(f[0]["price"] - opp[s0 + L])) if f else None})
    miss = [r for r in rows if r["filled"] != r["expected"]]
    gap = max(r["gap_usd"] for r in rows if r["filled"])
    res = {"checks": len(rows), "unexpected_fill_status": len(miss), "max_price_gap_usd": gap,
           "ioc_not_filled": sum(r["kind"] != "market" and not r["filled"] for r in rows), "code_md5": {p: S.md5(p) for p in CODE}}
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps(res, indent=1), miss[:3])
    assert not miss and gap < 1e-6


if __name__ == "__main__":
    assert np.__version__ == "1.26.4"
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        envcheck(sys.argv[2])
