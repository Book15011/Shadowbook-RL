"""Market-impact calibration (docs/REVIEW_PLAN.md, "Market impact"). TRAIN days only:
every 3rd available day in 2025-01-01..2025-05-31 (tune/val/test untouched).

Per day:  sigma_D = std of 1-min log mid returns * sqrt(1440);  V_D = non-RPI tape volume (BTC).
Y         pooled OLS through the origin of  dlogmid / sigma_D  on  sign(x) * sqrt(|x| / V_D)
          over non-overlapping 5-min windows (1-min reported alongside), x = net signed taker
          volume in the window. Day-bootstrap SE.
          Rule (fixed before running): use the 5-min Y if 0.3 <= Y <= 2.0, else 1.0 and flag.
tau_r     events = 100 ms intervals where taker volume AT the previous touch price is >= 50% of
          that level's size; deficit(L) = top-5 depth on that side before the interval minus
          top-5 depth L ticks after it; median deficit(L)/deficit(0) over events with
          deficit(0) > 0. Rule: tau_r = first lag where the median <= 0.5 (floor 0.1 s).
usage: python -I impact_calibrate.py <workers> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
TAPE_DIR = "data/raw_trades_bybit/BTCUSDT"
TICK = 0.1
LAGS = [0, 1, 2, 3, 5, 10, 20, 50, 100, 300]   # ticks (~100 ms each)


def _windows(ts_ms, logmid, tape_ts_ms, signed, width_ms):
    t0 = (ts_ms[0] // width_ms + 1) * width_ms
    edges = np.arange(t0, ts_ms[-1], width_ms)
    i = np.searchsorted(ts_ms, edges, side="right") - 1          # last snapshot at or before each edge
    dm = np.diff(logmid[i])
    c = np.concatenate([[0.0], np.cumsum(signed)])
    j = np.searchsorted(tape_ts_ms, edges, side="right")
    x = np.diff(c[j])
    return dm, x


def one_day(day):
    from src.data.l2_numeric_format import read_day
    from pathlib import Path
    d = read_day(Path(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst"))
    with np.load(f"{TAPE_DIR}/trades-{day}.npz") as z:
        keep = z["rpi"] == 0
        tts = z["ts_01ms"][keep] / 10.0
        side = z["side"][keep].astype(np.int64)
        pkey = z["pkey"][keep]
        size = z["size"][keep]
    ts = d["ts"].astype(np.int64)
    mid = d["mid_price"].astype(float)
    logmid = np.log(mid)
    # sigma_D, V_D
    m1, _ = _windows(ts, logmid, tts, side * size, 60_000)
    sigma_d = float(np.std(m1) * np.sqrt(1440))
    v_d = float(size.sum())
    out = {"day": day, "sigma_d": sigma_d, "v_d": v_d,
           "touch_depth_median": float(np.median(d["bid_sizes"][:, 0] + d["ask_sizes"][:, 0]))}
    for name, w in (("5m", 300_000), ("1m", 60_000)):
        dm, x = _windows(ts, logmid, tts, side * size, w)
        out[f"y_{name}"] = (dm / sigma_d).tolist()
        out[f"z_{name}"] = (np.sign(x) * np.sqrt(np.abs(x) / v_d)).tolist()
    # refill events
    bounds = np.searchsorted(tts, ts, side="right")
    ratios = {L: [] for L in LAGS}
    n = len(ts)
    a5 = d["ask_sizes"][:, :5].sum(1)
    b5 = d["bid_sizes"][:, :5].sum(1)
    pa = np.rint(d["ask_prices"][:, 0] / TICK).astype(np.int64)
    pb = np.rint(d["bid_prices"][:, 0] / TICK).astype(np.int64)
    qa, qb = d["ask_sizes"][:, 0], d["bid_sizes"][:, 0]
    n_ev = 0
    for k in range(1, n - LAGS[-1] - 1):
        lo, hi = bounds[k - 1], bounds[k]
        if hi <= lo:
            continue
        s, p, q = side[lo:hi], pkey[lo:hi], size[lo:hi]
        for sgn, pk, qk, depth in ((1, pa[k - 1], qa[k - 1], a5), (-1, pb[k - 1], qb[k - 1], b5)):
            v = q[(s == sgn) & (p == pk)].sum()
            if qk <= 0 or v < 0.5 * qk:
                continue
            d0 = depth[k - 1] - depth[k]
            if d0 <= 0:
                continue
            n_ev += 1
            for L in LAGS:
                ratios[L].append((depth[k - 1] - depth[k + L]) / d0)
    out["n_events"] = n_ev
    out["ratios"] = {str(L): ratios[L] for L in LAGS}
    out["tick_ms_median"] = float(np.median(np.diff(ts)))
    return out


def main(workers, path):
    import datetime as dt
    from src.data.split import load_split
    days = [x.isoformat() for x in load_split("train") if dt.date(2025, 1, 1) <= x <= dt.date(2025, 5, 31)]
    days = [x for x in days[::3] if os.path.exists(f"{TAPE_DIR}/trades-{x}.npz")]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(one_day, days, chunksize=1)
    res = {"days": days}
    rng = np.random.default_rng(0)
    for name in ("5m", "1m"):
        ys = [np.array(r[f"y_{name}"]) for r in rows]
        zs = [np.array(r[f"z_{name}"]) for r in rows]
        y, z = np.concatenate(ys), np.concatenate(zs)
        Y = float((y * z).sum() / (z * z).sum())
        boot = []
        for _ in range(1000):
            pick = rng.integers(0, len(rows), len(rows))
            yy, zz = np.concatenate([ys[i] for i in pick]), np.concatenate([zs[i] for i in pick])
            boot.append((yy * zz).sum() / (zz * zz).sum())
        r2 = 1 - ((y - Y * z) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res[f"Y_{name}"] = Y
        res[f"Y_{name}_se"] = float(np.std(boot))
        res[f"Y_{name}_r2"] = float(r2)
        res[f"n_windows_{name}"] = int(len(y))
    Y5 = res["Y_5m"]
    res["Y_main"] = Y5 if 0.3 <= Y5 <= 2.0 else 1.0
    res["Y_flag"] = not (0.3 <= Y5 <= 2.0)
    med = {}
    for L in LAGS:
        allr = np.concatenate([np.array(r["ratios"][str(L)]) for r in rows])
        med[L] = float(np.median(allr))
    res["deficit_median_by_lag_ticks"] = {str(k): v for k, v in med.items()}
    res["n_events"] = int(sum(r["n_events"] for r in rows))
    tick_ms = float(np.median([r["tick_ms_median"] for r in rows]))
    half = next((L for L in LAGS if L > 0 and med[L] <= 0.5), None)
    res["tau_r_s"] = max(0.1, half * tick_ms / 1000.0) if half is not None else None
    res["tau_r_flag"] = half is None
    sig = np.array([r["sigma_d"] for r in rows])
    vd = np.array([r["v_d"] for r in rows])
    td = np.array([r["touch_depth_median"] for r in rows])
    res.update(sigma_d_median=float(np.median(sig)), v_d_median=float(np.median(vd)),
               touch_depth_median=float(np.median(td)))
    # typical order: median of ref_depth * exp(U(log .5, log 8)) = 2 * touch depth
    for lab, mult in (("median_order", 2.0), ("max_order", 8.0)):
        q = mult * res["touch_depth_median"]
        res[f"implied_impact_bps_{lab}"] = float(res["Y_main"] * res["sigma_d_median"] * np.sqrt(q / res["v_d_median"]) * 1e4)
    res["per_day"] = [{k: r[k] for k in ("day", "sigma_d", "v_d", "touch_depth_median", "n_events")} for r in rows]
    json.dump(res, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_day", "days")}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
