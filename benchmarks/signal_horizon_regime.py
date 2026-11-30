"""Signal-horizon / regime check (2026-11-30). Does our honest (leak-free) order-book signal get
good enough at some horizon, in some market condition, to be worth an adaptive horizon?

TRAIN-SPLIT DAYS ONLY. FIT = train days 2025-02-01 .. 2025-05-31 (100 days); CHECK = train days
2025-06-01 .. 2025-07-15 (43 days, the tune days). Val and test are never read (asserted).

Everything below is fixed BEFORE the first run (pre-registered); nothing is tuned on CHECK.

Samples: every 50 ticks (5 s) over whole days, from tick 3000 to n-1-3000. A sample is dropped if
the snapshots around it have a gap (any horizon or the 5-min look-back spanning more than 1.25x its
nominal 100 ms/tick duration), so every horizon uses the same sample set.

Signal = the same 14 causal features as signal_lab.py (qi1, qi5, micro_dev, ofi_10/50/300,
dimb5_50/300, flow5/60 from the trade tape, ret_10/50/300/600). Target = future mid move in bps
over h ticks, h in {50, 100, 300, 600, 1200, 3000} = {5 s, 10 s, 30 s, 60 s, 2 min, 5 min}.
  global  : one standardised OLS per horizon, fit on FIT days (all conditions pooled).
  refit   : a separate OLS per (horizon, cell), fit on FIT samples in that cell only (the
            "adaptive" version; more freedom, so it is only judged out of sample).
  qi1     : queue imbalance alone, no fitting at all (a sanity anchor).

Conditions, all causal (ticks <= t only):
  vol    : realised vol over the past 5 min (1 s returns)          -> terciles
  volume : taker volume traded over the past 5 min (tape)          -> terciles
  depth  : mean touch depth over the past 60 s                     -> terciles
  trend  : |mid move over the past 5 min| ("market already moving") -> terciles
  hour   : UTC 00-06 / 06-12 / 12-18 / 18-24                       -> 4 fixed buckets
Tercile edges come from FIT days only. (Spread is 1 tick 99.9% of the time, so it is not used.)
Cells = 6 horizons x 16 condition buckets = 96, plus the 6 unconditional ones.

Statistics on CHECK days: pooled correlation; day-clustered bootstrap (2000 resamples of days)
95% CI; share of days (with >= 50 samples in the cell) whose own correlation is > 0; and the same
cell's correlation on FIT days.

PASS RULE for a cell (signal variant global or refit; the 6 unconditional cells are judged the
same way with the global signal), all five required:
  1. CHECK corr >= 0.30            (the lowest level at which T5's pacing gain cleared 2 SE)
  2. CHECK bootstrap 95% lower bound >= 0.20
  3. FIT corr >= 0.25              (the effect is not specific to the check period)
  4. CHECK corr > 0 on >= 80% of days
  5. enough evidence: >= 20 CHECK days with >= 50 samples in the cell, and the cell holds >= 10%
     of CHECK samples (a smoke run on FIT days showed a placebo reaching 0.59 on 57 samples)
DECISION (T5 says what each level is worth):
  - no cell at h >= 30 s passes                         -> close the adaptive-horizon idea.
  - a cell at h = 2 or 5 min passes                     -> carry a regime-gated L2 pacing test
                                                           into T14 (tune days, then one val run).
  - a cell at h = 30 or 60 s passes with corr >= 0.45   -> revisit L3 tactics in that regime.
  - a cell at h = 30 or 60 s passes with 0.30 .. 0.45   -> report only (T5: too weak for tactics);
                                                           the idea is otherwise closed.
  Horizons of 5 and 10 s are reported but cannot drive a decision (T4: moves are smaller than the
  fee gap, so no taking rule can pay on them).
PLACEBOS (false-discovery checks): every day's targets are rolled (a) by half the day and (b) by
30 minutes (which keeps the volatility regime roughly aligned) before fitting and scoring. This
breaks any real link but keeps all distributions. The whole scan is rerun for each; its best
correlation shows how high luck alone gets. If any placebo cell (any horizon) passes the rule, the
verdict is INCONCLUSIVE and nothing is concluded. Rows with any non-finite value are dropped
(counted), never zero-filled.

usage: python -I benchmarks/signal_horizon_regime.py <workers> <out.json>
"""
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
TAPE_DIR = "data/raw_trades_bybit/BTCUSDT"
FIRST_DAY, SPLIT_DAY, LAST_DAY = "2025-02-01", "2025-06-01", "2025-07-15"
HORIZONS = (50, 100, 300, 600, 1200, 3000)
HLABEL = {50: "5s", 100: "10s", 300: "30s", 600: "60s", 1200: "2min", 3000: "5min"}
EVERY, LOOKBACK, TICK_MS, GAP_TOL = 50, 3000, 100.0, 1.25
TICK_SIZE = 0.1
FEATS = ["qi1", "qi5", "micro_dev", "ofi_10", "ofi_50", "ofi_300", "dimb5_50", "dimb5_300",
         "flow5", "flow60", "ret_10", "ret_50", "ret_300", "ret_600"]
CONDS = ["vol", "volume", "depth", "trend"]
HOUR_EDGES = (0, 6, 12, 18, 24)
MIN_DAY_N, N_BOOT = 50, 2000
RULE = {"corr": 0.30, "lo": 0.20, "fit": 0.25, "pos_days": 0.80, "min_days": 20, "min_share": 0.10,
        "tactics": 0.45}
PLACEBO_SHIFTS = {"half_day": None, "30min": 360}  # None = half the day's samples; 360 samples = 30 min


def _wsum(x, w):
    """Trailing sum over the last w values, including the current one (causal)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(0, i - w)]


def _lag(x, w):
    return np.concatenate([np.full(w, x[0]), x[:-w]])


def day_samples(day):
    """All samples of one day: features, targets, conditions, hour (float32 rows)."""
    from src.data.l2_numeric_format import read_day
    d = read_day(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst")
    ts = d["ts"].astype(np.int64)
    n = len(ts)
    pb, pa = d["best_bid"].astype(float), d["best_ask"].astype(float)
    qb, qa = d["bid_sizes"][:, 0].astype(float), d["ask_sizes"][:, 0].astype(float)
    b5, a5 = d["bid_sizes"][:, :5].sum(1), d["ask_sizes"][:, :5].sum(1)
    mid = d["mid_price"].astype(float)
    # tape: a trade at time x belongs to the tick interval (ts[k-1], ts[k]] (same rule as the env)
    with np.load(f"{TAPE_DIR}/trades-{day}.npz") as z:
        keep = z["rpi"] == 0
        tt, ts_side, tsz = z["ts_01ms"][keep], z["side"][keep], z["size"][keep]
    k = np.searchsorted(ts * 10, tt, side="left")
    ok = k < n
    buy = np.bincount(k[ok], weights=np.where(ts_side[ok] == 1, tsz[ok], 0.0), minlength=n)[:n]
    sell = np.bincount(k[ok], weights=np.where(ts_side[ok] == -1, tsz[ok], 0.0), minlength=n)[:n]
    signed, absvol = buy - sell, buy + sell

    e = np.zeros(n)
    e[1:] = ((pb[1:] >= pb[:-1]) * qb[1:] - (pb[1:] <= pb[:-1]) * qb[:-1]
             - (pa[1:] <= pa[:-1]) * qa[1:] + (pa[1:] >= pa[:-1]) * qa[:-1])
    depth = (qb + qa) / 2.0
    imb5 = b5 - a5
    f = {
        "qi1": (qb - qa) / np.maximum(qb + qa, 1e-12),
        "qi5": (b5 - a5) / np.maximum(b5 + a5, 1e-12),
        "micro_dev": ((pb * qa + pa * qb) / np.maximum(qb + qa, 1e-12) - mid) / TICK_SIZE,
        "flow5": np.clip(_wsum(signed, 50) / (_wsum(absvol, 50) + 1e-9), -1, 1),
        "flow60": np.clip(_wsum(signed, 600) / (_wsum(absvol, 600) + 1e-9), -1, 1),
    }
    for w in (10, 50, 300):
        f[f"ofi_{w}"] = _wsum(e, w) / np.maximum(_wsum(depth, w) / w, 1e-12)
    for w in (50, 300):
        f[f"dimb5_{w}"] = (imb5 - _lag(imb5, w)) / np.maximum(_wsum((b5 + a5) / 2.0, w) / w, 1e-12)
    for w in (10, 50, 300, 600):
        f[f"ret_{w}"] = (mid - _lag(mid, w)) / _lag(mid, w) * 1e4
    r10 = (mid - _lag(mid, 10)) / _lag(mid, 10) * 1e4
    cond = {
        "vol": np.sqrt(_wsum(r10 ** 2, LOOKBACK) / 10.0),
        "volume": _wsum(absvol, LOOKBACK),
        "depth": _wsum(qb + qa, 600) / 600.0,
        "trend": np.abs((mid - _lag(mid, LOOKBACK)) / _lag(mid, LOOKBACK) * 1e4),
    }
    idx = np.arange(LOOKBACK, n - 1 - max(HORIZONS), EVERY)
    good = (ts[idx] - ts[idx - LOOKBACK]) <= GAP_TOL * LOOKBACK * TICK_MS
    for h in HORIZONS:
        good &= (ts[idx + h] - ts[idx]) <= GAP_TOL * h * TICK_MS
    idx = idx[good]
    y = np.stack([(mid[idx + h] - mid[idx]) / mid[idx] * 1e4 for h in HORIZONS], 1)
    hour = ((ts[idx] // 1000) % 86400) / 3600.0
    X = np.stack([f[c][idx] for c in FEATS], 1)
    C = np.stack([cond[c][idx] for c in CONDS], 1)
    rows = np.concatenate([X, y, C, hour[:, None]], 1).astype(np.float32)
    fin = np.isfinite(rows).all(1)
    return day, rows[fin], int((~good).sum()), int((~fin).sum())


def _corr(a, b):
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _ols(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def _pred(beta, X):
    return beta[0] + X @ beta[1:]


def _day_stats(p, y, dayi, nd):
    """Per-day sufficient statistics for a correlation, so day-bootstrap is cheap."""
    p, y = p.astype(float), y.astype(float)
    S = np.zeros((nd, 6))
    for j, v in enumerate((np.ones_like(p), p, y, p * p, y * y, p * y)):
        S[:, j] = np.bincount(dayi, weights=v, minlength=nd)
    return S


def _corr_from(S):
    n, sx, sy, sxx, syy, sxy = S
    vx, vy = sxx - sx * sx / n, syy - sy * sy / n
    return (sxy - sx * sy / n) / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan


def _cell_stats(p, y, dayi, nd, rng):
    S = _day_stats(p, y, dayi, nd)
    c = _corr_from(S.sum(0))
    B = rng.integers(0, nd, size=(N_BOOT, nd))
    n_, sx, sy, sxx, syy, sxy = S[B].sum(1).T
    vx, vy = sxx - sx * sx / n_, syy - sy * sy / n_
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = np.where((vx > 0) & (vy > 0), (sxy - sx * sy / n_) / np.sqrt(np.abs(vx * vy)), np.nan)
    per_day = []
    for di in range(nd):
        if S[di, 0] >= MIN_DAY_N:
            per_day.append(_corr_from(S[di]))
    per_day = np.array([v for v in per_day if np.isfinite(v)])
    return {"corr": float(c), "lo": float(np.nanpercentile(boots, 2.5)), "hi": float(np.nanpercentile(boots, 97.5)),
            "pos_days": float((per_day > 0).mean()) if len(per_day) else float("nan"),
            "n_days": int(len(per_day)), "n": int(S[:, 0].sum())}


def _passes(s, fit_corr, share):
    return bool(s["corr"] >= RULE["corr"] and s["lo"] >= RULE["lo"] and fit_corr >= RULE["fit"]
                and s["pos_days"] >= RULE["pos_days"] and s["n_days"] >= RULE["min_days"]
                and share >= RULE["min_share"])


def scan(X, Y, C, hour, days, is_fit, rng):
    """The whole pre-registered scan. Returns a dict of cells."""
    nf = len(FEATS)
    mu, sd = X[is_fit].mean(0), X[is_fit].std(0) + 1e-12
    Xs = (X - mu) / sd
    te = ~is_fit
    uday_te = np.unique(days[te])
    dayi_te = np.searchsorted(uday_te, days[te])
    nd = len(uday_te)
    # condition buckets (edges from FIT only)
    buckets = {}
    for j, c in enumerate(CONDS):
        q1, q2 = np.quantile(C[is_fit, j], [1 / 3, 2 / 3])
        lab = np.where(C[:, j] <= q1, 0, np.where(C[:, j] <= q2, 1, 2))
        for b, name in enumerate(("low", "mid", "high")):
            buckets[f"{c}:{name}"] = (lab == b, {"edges": [float(q1), float(q2)]})
    for lo, hi in zip(HOUR_EDGES[:-1], HOUR_EDGES[1:]):
        buckets[f"hour:{lo:02d}-{hi:02d}"] = ((hour >= lo) & (hour < hi), {})
    out = {"all": {}, "cells": {}}
    for hj, h in enumerate(HORIZONS):
        y = Y[:, hj]
        beta = _ols(Xs[is_fit], y[is_fit])
        pg = _pred(beta, Xs)
        qi = Xs[:, 0]
        hl = HLABEL[h]
        g_all = {**_cell_stats(pg[te], y[te], dayi_te, nd, rng), "fit": _corr(pg[is_fit], y[is_fit])}
        g_all["pass"] = _passes(g_all, g_all["fit"], 1.0)
        out["all"][hl] = {
            "global": g_all,
            "qi1": {**_cell_stats(qi[te], y[te], dayi_te, nd, rng), "fit": _corr(qi[is_fit], y[is_fit])},
            "y_std_check": float(y[te].std()),
        }
        for name, (m, meta) in buckets.items():
            mf, mt = m & is_fit, m & te
            rec = {"meta": meta, "share_check": float(mt.sum() / te.sum())}
            for var in ("global", "refit"):
                if var == "global":
                    p = pg
                else:
                    p = _pred(_ols(Xs[mf], y[mf]), Xs)
                st = _cell_stats(p[mt], y[mt], np.searchsorted(uday_te, days[mt]), nd, rng)
                st["fit"] = _corr(p[mf], y[mf])
                st["pass"] = _passes(st, st["fit"], rec["share_check"])
                rec[var] = st
            out["cells"][f"{hl}|{name}"] = rec
    assert nf == Xs.shape[1]
    return out


def decide(res):
    passing = [(k, v, var) for k, v in res["cells"].items() for var in ("global", "refit") if v[var]["pass"]]
    passing += [(f"{hl}|all", {"global": v["global"]}, "global") for hl, v in res["all"].items()
                if v["global"]["pass"]]
    long_ = [p for p in passing if p[0].split("|")[0] in ("2min", "5min")]
    tac = [p for p in passing if p[0].split("|")[0] in ("30s", "60s")]
    tac_hi = [p for p in tac if p[1][p[2]]["corr"] >= RULE["tactics"]]
    short = [p for p in passing if p[0].split("|")[0] in ("5s", "10s")]
    if long_ or tac_hi:
        verdict = []
        if long_:
            verdict.append("carry a regime-gated L2 pacing test into T14")
        if tac_hi:
            verdict.append("revisit L3 tactics in the passing regime(s)")
        verdict = "; ".join(verdict)
    elif tac:
        verdict = "report only: 30/60 s cells pass below 0.45 (too weak for tactics); otherwise closed"
    else:
        verdict = "close the adaptive-horizon idea"
    fmt = lambda L: [f"{k} [{var}] corr {v[var]['corr']:.3f}" for k, v, var in L]  # noqa: E731
    return {"verdict": verdict, "pass_2_5min": fmt(long_), "pass_30_60s": fmt(tac),
            "pass_30_60s_ge_0.45": fmt(tac_hi), "pass_5_10s_report_only": fmt(short)}


def best_cells(res, k=8):
    rows = [(v[var]["corr"], key, var, v[var]) for key, v in res["cells"].items()
            for var in ("global", "refit") if key.split("|")[0] not in ("5s", "10s")]
    rows.sort(key=lambda r: -np.nan_to_num(r[0], nan=-9))
    return [{"cell": key, "var": var, **{q: st[q] for q in ("corr", "lo", "fit", "pos_days", "n_days", "pass")}}
            for _, key, var, st in rows[:k]]


def main(workers, out_path):
    from src.data.split import load_split
    train = [d.isoformat() for d in load_split("train")]
    held = {d.isoformat() for s in ("val", "test") for d in load_split(s)}
    days = [d for d in train if FIRST_DAY <= d <= LAST_DAY]
    assert not (set(days) & held), "val/test day in the sample"
    days = [d for d in days if os.path.exists(f"{TAPE_DIR}/trades-{d}.npz")
            and os.path.exists(f"{L2_DIR}/l2-BTCUSDT-{d}.npzst")]
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(day_samples, days, chunksize=1)
    nf, nh, nc = len(FEATS), len(HORIZONS), len(CONDS)
    res = [r for r in res if len(r[1])]
    R = np.vstack([r for _, r, _, _ in res])
    dcol = np.concatenate([np.array([d] * len(r)) for d, r, _, _ in res])
    dropped = {"fit": sum(g for d, _, g, _ in res if d < SPLIT_DAY),
               "check": sum(g for d, _, g, _ in res if d >= SPLIT_DAY)}
    nonfinite = sum(b for _, _, _, b in res)
    X, Y = R[:, :nf].astype(float), R[:, nf:nf + nh].astype(float)
    C, hour = R[:, nf + nh:nf + nh + nc].astype(float), R[:, -1].astype(float)
    is_fit = dcol < SPLIT_DAY
    print(f"{len(days)} days ({len(set(dcol[is_fit]))} fit / {len(set(dcol[~is_fit]))} check), "
          f"{len(R)} samples, dropped for gaps {dropped}, non-finite rows {nonfinite}, "
          f"load {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    real = scan(X, Y, C, hour, dcol, is_fit, rng)
    placebos = {}
    for pi, (pname, shift) in enumerate(PLACEBO_SHIFTS.items()):
        Yp = Y.copy()
        for d in np.unique(dcol):
            m = np.where(dcol == d)[0]
            Yp[m] = np.roll(Y[m], len(m) // 2 if shift is None else shift, axis=0)
        placebos[pname] = scan(X, Yp, C, hour, dcol, is_fit, np.random.default_rng(1 + pi))
    plac_dec = {k: decide(v) for k, v in placebos.items()}
    n_plac_pass = {k: sum(len(v[q]) for q in ("pass_2_5min", "pass_30_60s", "pass_5_10s_report_only"))
                   for k, v in plac_dec.items()}
    decision = decide(real)
    if any(n_plac_pass.values()):
        decision["verdict"] = "INCONCLUSIVE: a placebo cell passed the rule (" + decision["verdict"] + ")"
    out = {"rule": RULE, "days": {"fit": int(len(set(dcol[is_fit]))), "check": int(len(set(dcol[~is_fit])))},
           "n_samples": int(len(R)), "dropped_gap": dropped, "nonfinite_rows": int(nonfinite),
           "real": real, "placebo": placebos, "decision": decision, "placebo_decision": plac_dec,
           "placebo_pass_counts": n_plac_pass,
           "best_real": best_cells(real), "best_placebo": {k: best_cells(v) for k, v in placebos.items()}}
    json.dump(out, open(out_path, "w"), indent=1)

    print("\nUnconditional, CHECK days (corr [95% day CI], FIT corr):")
    for hl, v in real["all"].items():
        g, q = v["global"], v["qi1"]
        print(f"  {hl:>5}: global {g['corr']:+.3f} [{g['lo']:+.3f},{g['hi']:+.3f}] fit {g['fit']:+.3f}"
              f" | qi1 {q['corr']:+.3f} | move std {v['y_std_check']:.2f} bps")
    print("\nBest cells at h >= 30 s (real):")
    for r in out["best_real"]:
        print(f"  {r['cell']:<22} {r['var']:<6} corr {r['corr']:+.3f} lo {r['lo']:+.3f} fit {r['fit']:+.3f}"
              f" pos_days {r['pos_days']:.2f} days {r['n_days']} pass {r['pass']}")
    for pname, rows in out["best_placebo"].items():
        print(f"\nBest cells at h >= 30 s (PLACEBO {pname}):")
        for r in rows[:4]:
            print(f"  {r['cell']:<22} {r['var']:<6} corr {r['corr']:+.3f} lo {r['lo']:+.3f}"
                  f" days {r['n_days']} pass {r['pass']}")
    print("\nDECISION:", json.dumps(out["decision"], indent=1))
    print("PLACEBO passing cells:", out["placebo_pass_counts"])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
