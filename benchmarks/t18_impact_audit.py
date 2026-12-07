"""T18: what the historical order book and tape say about market impact (report only, FIT days).

Before choosing how to correct T17's impact-pricing artefact, measure what the data can identify. Nothing in src/
changes and no episodes are simulated: this reads the L2 snapshots (20 levels a side, 100 ms) and the Bybit trade tape
(RPI trades dropped, as in the env) for every available FIT day (2025-02-01 .. 05-31). FIT-a = Feb-Apr (fit),
FIT-b = May (held out). Tune, val and test days are never read.

Sections (all costs in bps of the mid, + = against the trader):
  B  book geometry: spread, touch and 20-level depth, the price span of the 20 visible levels; our order sizes
     (the env's rule: median touch depth bid+ask x exp(U[log 0.5, log 8])) vs depth and vs 5-min market volume.
  W  walk-the-book cost (analytic, no model): VWAP slippage vs mid, levels used and the chance the visible book
     holds Q, for Q in BTC, sampled once a minute.
  E  aggressive events: the net taker flow in one 100 ms snapshot interval. Signed mid response at +0 (the next
     snapshot), 1, 5, 30, 60, 300 s, by size relative to the touch; with the pre-event state (touch and 20-level
     depth on the hit side, 60 s volatility, touch imbalance, prior 5 s / 60 s signed flow, 60 s volume).
     Confound check: the size effect with and without prior-flow / imbalance controls, and the response of tiny
     events (the information in a trade's sign alone). Replenishment: hit-side top-5 depth and spread after events.
  L  limit-order events: a touch size change >= 2 BTC with the touch price unchanged and no trade on that side
     in the interval (add or cancel), signed by the pressure it signals.
  K  aggregated flow (1-min and 5-min buckets): mid change on net taker flow, the scale our orders live at; the
     coefficient by causal depth / volatility tercile (does the same flow move a thin book more?).
  M  model comparison, fit on FIT-a, scored on FIT-b: the current I1 form (daily sigma and volume), local
     square-root forms, a linear model with state interactions, and LightGBM; regressions of the signed response
     and classifiers for a move beyond 1 / 3 / 5 bps. The INCREMENTAL effect of size, pred(Q) - pred(Q -> 0),
     is reported separately from the state-only drift, which the replay already contains.

Everything here is observational: historical takers are partly informed and partly react to the price, so these
are conditional associations, not the causal response to OUR orders. Report only; no gate; nothing selected.

Usage: t18_impact_audit.py run <workers> | analyse.   T7_SMOKE=1 -> 2+2 days, scratch outputs.
"""
import json
import math
import os
import sys
import time

NJ = int(os.environ.get("T18_THREADS", "4"))   # LightGBM threads; oversubscription stalls OpenMP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from src.data.l2_numeric_format import read_day  # noqa: E402

SMOKE = os.environ.get("T7_SMOKE") == "1"
L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
TAPE_DIR = "data/raw_trades_bybit/BTCUSDT"
D = "/tmp/review_checks/t18" + ("_smoke" if SMOKE else "")
OUT = (D + "/t18_impact_audit.json") if SMOKE else "results/t18_impact_audit.json"
FIG = (D + "/fig") if SMOKE else "results/t18"
TICK = 0.1
H = (0, 10, 50, 300, 600, 3000)               # response horizons in snapshots (0 = the next snapshot)
HN = ("0", "1s", "5s", "30s", "60s", "300s")
QGRID = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)  # BTC, walk-the-book
SMALL_KEEP = 0.05                              # keep 5% of events below half the touch (weight 20)
LIM_KEEP = 0.25
LIM_MIN = 2.0                                  # BTC
FITA = ("2025-02-01", "2025-04-30")
Y_ENV = 1.29                                   # I1's calibrated y (REVIEW_PLAN R-013)
FITB = ("2025-05-01", "2025-05-31")


def fit_days():
    days = sorted(f[len("l2-BTCUSDT-"):-len(".npzst")] for f in os.listdir(L2_DIR) if f.endswith(".npzst"))
    days = [d for d in days if FITA[0] <= d <= FITB[1] and os.path.exists(f"{TAPE_DIR}/trades-{d}.npz")]
    assert all("2025-02-01" <= d <= "2025-05-31" for d in days)
    if SMOKE:
        a = [d for d in days if d <= FITA[1]][:2]
        b = [d for d in days if d >= FITB[0]][:2]
        return a + b
    return days


def split_of(day):
    return "a" if day <= FITA[1] else "b"


# ---------------------------------------------------------------------------------------------------------------
# per-day extraction
# ---------------------------------------------------------------------------------------------------------------
def _csum(x):
    return np.concatenate([[0.0], np.cumsum(x, dtype=float)])


def day_extract(day):
    t0 = time.time()
    rng = np.random.default_rng(int(day.replace("-", "")) + 18)
    L = read_day(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst")
    ts = L["ts"].astype(np.int64)
    mid = L["mid_price"].astype(float)
    bp, bs, ap, as_ = L["bid_prices"], L["bid_sizes"], L["ask_prices"], L["ask_sizes"]
    n = len(ts)
    with np.load(f"{TAPE_DIR}/trades-{day}.npz") as z:
        keep = z["rpi"] == 0
        tt, tside, tkey, tsz = z["ts_01ms"][keep], z["side"][keep].astype(int), z["pkey"][keep], z["size"][keep]
    assert np.all(np.diff(tt) >= 0)
    # trade -> interval k: (ts[k-1], ts[k]] (the env's rule)
    k_of = np.searchsorted(ts * 10, tt, side="left")
    ok = (k_of >= 1) & (k_of < n)
    k_of, tside, tkey, tsz = k_of[ok], tside[ok], tkey[ok], tsz[ok]
    buy = np.bincount(k_of[tside == 1], tsz[tside == 1], minlength=n)
    sell = np.bincount(k_of[tside == -1], tsz[tside == -1], minlength=n)
    maxbuy = np.full(n, -1, dtype=np.int64)
    np.maximum.at(maxbuy, k_of[tside == 1], tkey[tside == 1])
    minsell = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(minsell, k_of[tside == -1], tkey[tside == -1])
    net = buy - sell
    gross = buy + sell
    cs_net, cs_gross = _csum(net), _csum(gross)

    # 60 s volatility (bps per sqrt(1 s)): rms of overlapping 1 s log-mid returns over the previous 600 snapshots
    lm = np.log(mid)
    r1 = np.zeros(n)
    r1[10:] = (lm[10:] - lm[:-10]) * 1e4
    cs_r2 = _csum(r1 ** 2)
    idx = np.arange(n)
    lo = np.maximum(idx - 600, 10)
    cnt = np.maximum(idx - lo, 1)
    vol60 = np.sqrt(np.maximum(cs_r2[idx] - cs_r2[lo], 0) / cnt)        # uses r1 up to k-1 at index k

    b0, a0 = bs[:, 0], as_[:, 0]
    bd20, ad20 = bs.sum(1), as_.sum(1)
    bd5, ad5 = bs[:, :5].sum(1), as_[:, :5].sum(1)
    spread_t = np.rint((ap[:, 0] - bp[:, 0]) / TICK)
    cs_a0, cs_b0, cs_ad5, cs_bd5 = _csum(a0), _csum(b0), _csum(ad5), _csum(bd5)
    sigma_d = float(np.std(np.diff(lm[np.searchsorted(ts, np.arange((ts[0] // 60000 + 1) * 60000, ts[-1], 60000),
                                                       side="right") - 1])) * math.sqrt(1440))
    v_d = float(tsz.sum())

    out = {"day": day, "split": split_of(day), "sigma_d": sigma_d, "v_d": v_d, "n_snap": int(n),
           "n_trades": int(len(tsz))}

    # ---- B: book geometry, every 50 snapshots ----
    gi = np.arange(600, n - 3000, 50)
    ref = np.array([np.median((b0 + a0)[max(0, i - 3000):i]) for i in gi[::6]])  # env: median touch bid+ask, ~5 min
    ref = np.repeat(ref, 6)[:len(gi)]
    u = rng.uniform(math.log(0.5), math.log(8.0), len(gi))
    qty = ref * np.exp(u)
    fwd300 = cs_gross[np.minimum(gi + 3000, n)] - cs_gross[gi]
    out["B"] = {
        "spread_t": spread_t[gi].astype(np.float32), "touch": ((b0 + a0)[gi] / 2).astype(np.float32),
        "d20": ((bd20 + ad20)[gi] / 2).astype(np.float32),
        "span_bps": (((ap[gi, 19] - ap[gi, 0]) + (bp[gi, 0] - bp[gi, 19])) / 2 / mid[gi] * 1e4).astype(np.float32),
        "qty": qty.astype(np.float32), "ref": ref.astype(np.float32), "vol300": fwd300.astype(np.float32),
        "vol60": vol60[gi].astype(np.float32),
    }

    # ---- W: walk the book, once a minute, both sides ----
    wi = np.arange(600, n - 1, 600)
    rows = []
    for i in wi:
        for s, P, S in ((1, ap[i], as_[i]), (-1, bp[i], bs[i])):
            cum = np.cumsum(S)
            for q in QGRID:
                take = np.minimum(S, np.maximum(q - (cum - S), 0))
                got = take.sum()
                vw = (take * P).sum() / got if got > 0 else mid[i]
                rows.append((q, s * (vw - mid[i]) / mid[i] * 1e4, int((take > 0).sum()), got >= q - 1e-9,
                             got / q, cum[-1], S[0], vol60[i]))
    out["W"] = np.array(rows, dtype=np.float64)

    # ---- E: aggressive events ----
    k = np.where((net != 0))[0]
    k = k[(k >= 601) & (k + 3000 < n)]
    s = np.sign(net[k]).astype(int)
    q = np.abs(net[k])
    touch = np.where(s > 0, a0[k - 1], b0[k - 1])
    d20 = np.where(s > 0, ad20[k - 1], bd20[k - 1])
    rel = q / np.maximum(touch, 1e-9)
    big = rel >= 0.5
    pick = big | (rng.random(len(k)) < SMALL_KEEP)
    k, s, q, touch, d20, rel = k[pick], s[pick], q[pick], touch[pick], d20[pick], rel[pick]
    w = np.where(rel >= 0.5, 1.0, 1.0 / SMALL_KEEP)
    resp = np.stack([s * (mid[k + h] - mid[k - 1]) / mid[k - 1] * 1e4 for h in H], 1)
    # levels of the pre-event hit side reached by the deepest trade of the dominant side
    akey = np.rint(ap[k - 1] / TICK).astype(np.int64)
    bkey = np.rint(bp[k - 1] / TICK).astype(np.int64)
    lv = np.where(s > 0, (akey <= maxbuy[k][:, None]).sum(1), (bkey >= minsell[k][:, None]).sum(1))
    obi = (b0[k - 1] - a0[k - 1]) / np.maximum(b0[k - 1] + a0[k - 1], 1e-9)
    f5 = cs_net[k] - cs_net[k - 50]                 # intervals k-50 .. k-1 (strictly before k)
    f60 = cs_net[k] - cs_net[k - 600]
    g60 = cs_gross[k] - cs_gross[k - 600]
    d5pre = np.where(s > 0, ad5[k - 1], bd5[k - 1])
    # typical hit-side levels: mean over the 600 snapshots before the event (k-601 .. k-2, strictly pre-event)
    ttyp = np.where(s > 0, cs_a0[k - 1] - cs_a0[k - 601], cs_b0[k - 1] - cs_b0[k - 601]) / 600
    d5typ = np.where(s > 0, cs_ad5[k - 1] - cs_ad5[k - 601], cs_bd5[k - 1] - cs_bd5[k - 601]) / 600
    # replenishment: hit-side top-5 depth relative to its typical level, before (k-1) and after the event
    rep = np.stack([np.where(s > 0, ad5[k + j], bd5[k + j]) / np.maximum(d5typ, 1e-9) for j in (-1, 0, 1, 2, 5, 10, 50)], 1)
    spr = np.stack([spread_t[k + j] for j in (0, 1, 5, 10)], 1)
    out["E"] = {
        "q": q, "touch": touch, "ttyp": ttyp, "d20": d20, "w": w, "resp": resp.astype(np.float32), "lv": lv.astype(np.int16),
        "obi_s": (s * obi).astype(np.float32), "f5_s": (s * f5).astype(np.float32), "f60_s": (s * f60).astype(np.float32),
        "g60": g60.astype(np.float32), "vol60": vol60[k].astype(np.float32), "rep": rep.astype(np.float32),
        "spr": spr.astype(np.float32), "hour": ((ts[k] // 3_600_000) % 24).astype(np.int8),
        "spread_pre": spread_t[k - 1].astype(np.int16),
    }

    # ---- L: limit-order add / cancel at an unchanged touch, no trade on that side in the interval ----
    kk = np.arange(601, n - 3000)
    ev = []
    for side_sign, P, Sz, traded in ((1, bp[:, 0], b0, sell), (-1, ap[:, 0], a0, buy)):
        same = P[kk] == P[kk - 1]
        dsz = Sz[kk] - Sz[kk - 1]
        m = same & (traded[kk] == 0) & (np.abs(dsz) >= LIM_MIN)
        for j in kk[m]:
            ds = Sz[j] - Sz[j - 1]
            ev.append((j, side_sign * np.sign(ds), 1 if ds > 0 else 0, abs(ds), Sz[j - 1]))
    ev = np.array(ev, dtype=float).reshape(-1, 5)
    if len(ev):
        ev = ev[rng.random(len(ev)) < LIM_KEEP]
    j = ev[:, 0].astype(int)
    sg = ev[:, 1]
    lresp = np.stack([sg * (mid[j + h] - mid[j - 1]) / mid[j - 1] * 1e4 for h in H], 1) if len(j) else np.zeros((0, 6))
    out["L"] = {"add": ev[:, 2].astype(np.int8), "dq": ev[:, 3].astype(np.float32), "pre": ev[:, 4].astype(np.float32),
                "resp": lresp.astype(np.float32), "obi_s": (sg * ((b0[j - 1] - a0[j - 1]) /
                                                                 np.maximum(b0[j - 1] + a0[j - 1], 1e-9))).astype(np.float32)}

    # ---- K: aggregated buckets ----
    out["K"] = {}
    for name, B in (("1m", 600), ("5m", 3000)):
        st = np.arange(B, n - B - 1, B)                      # bucket [st, st+B), state from [st-B, st)
        N = cs_net[st + B + 1] - cs_net[st + 1]          # trades in (ts[st], ts[st+B]]
        G = cs_gross[st + B + 1] - cs_gross[st + 1]
        dm = (mid[np.minimum(st + B, n - 1)] - mid[st]) / mid[st] * 1e4
        dprev = np.array([((bd20 + ad20)[a - B:a:10]).mean() / 2 for a in st])
        tprev = np.array([((b0 + a0)[a - B:a:10]).mean() / 2 for a in st])
        vprev = vol60[st]
        nprev = cs_net[st] - cs_net[st - B]
        gprev = cs_gross[st] - cs_gross[st - B]
        out["K"][name] = np.stack([N, G, dm, dprev, tprev, vprev, nprev, gprev], 1).astype(np.float64)
    out["secs"] = round(time.time() - t0, 1)
    return out


def _worker(day):
    import pickle
    path = f"{D}/day_{day}.pkl"
    if os.path.exists(path):
        return day, "skip"
    o = day_extract(day)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(o, f)
    os.replace(path + ".tmp", path)
    return day, o["secs"]


def run(workers):
    from multiprocessing import Pool
    os.makedirs(D, exist_ok=True)
    days = fit_days()
    print(f"{len(days)} FIT days ({sum(split_of(d) == 'a' for d in days)} a / {sum(split_of(d) == 'b' for d in days)} b)",
          flush=True)
    with Pool(workers) as p:
        for i, (day, secs) in enumerate(p.imap_unordered(_worker, days), 1):
            print(f"[{i}/{len(days)}] {day} {secs}", flush=True)
    print("DONE", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------
def load_all():
    import pickle
    days = fit_days()
    return [pickle.load(open(f"{D}/day_{d}.pkl", "rb")) for d in days]


def _wmean(x, w):
    return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def _bse_mean(x, w, day, nb=200):
    """Day-clustered bootstrap SE of a weighted mean."""
    rng = np.random.default_rng(0)
    ud = np.unique(day)
    pos = {u: np.where(day == u)[0] for u in ud}
    sx = {u: float(np.sum(x[pos[u]] * w[pos[u]])) for u in ud}
    sw = {u: float(np.sum(w[pos[u]])) for u in ud}
    vals = []
    for _ in range(nb):
        c = rng.choice(ud, len(ud))
        vals.append(sum(sx[u] for u in c) / max(sum(sw[u] for u in c), 1e-12))
    return float(np.std(vals))


def _r2(y, p, w):
    return float(1 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - _wmean(y, w)) ** 2))


def _auc(y, p, w):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p, sample_weight=w)) if 0 < y.mean() < 1 else float("nan")


def _q(x, ps=(5, 25, 50, 75, 95)):
    return {f"p{p}": round(float(np.percentile(x, p)), 4) for p in ps}


def _stack(dd, sec):
    keys = dd[0][sec].keys()
    o = {k: np.concatenate([d[sec][k] for d in dd]) for k in keys}
    o["day"] = np.concatenate([np.full(len(d[sec][next(iter(keys))]), i) for i, d in enumerate(dd)])
    o["split"] = np.concatenate([np.full(len(d[sec][next(iter(keys))]), d["split"]) for d in dd])
    return o


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def analyse():
    dd = load_all()
    _log(f"loaded {len(dd)} days")
    res = {"days": {"a": sum(d["split"] == "a" for d in dd), "b": sum(d["split"] == "b" for d in dd)},
           "day_stats": {"sigma_d_bps": _q(np.array([d["sigma_d"] for d in dd]) * 1e4),
                         "v_d_btc": _q(np.array([d["v_d"] for d in dd]))}}

    # ---- B ----
    B = _stack(dd, "B")
    part = B["qty"] / np.maximum(B["vol300"], 1e-9)
    res["B"] = {"spread_ticks": _q(B["spread_t"]), "share_spread_1tick": float(np.mean(B["spread_t"] == 1)),
                "touch_btc": _q(B["touch"]), "depth20_btc": _q(B["d20"]), "span20_bps": _q(B["span_bps"]),
                "touch_share_of_depth20": _q(B["touch"] / np.maximum(B["d20"], 1e-9)),
                "order_qty_btc": _q(B["qty"]), "order_over_depth20": _q(B["qty"] / np.maximum(B["d20"], 1e-9)),
                "order_over_touch": _q(B["qty"] / np.maximum(B["touch"], 1e-9)),
                "participation_5min": _q(part), "share_part_gt_10pct": float(np.mean(part > 0.10)),
                "share_part_gt_30pct": float(np.mean(part > 0.30)), "vol_5min_btc": _q(B["vol300"])}

    # ---- W ----
    W = np.concatenate([d["W"] for d in dd])
    res["W"] = {}
    for q in QGRID:
        m = W[:, 0] == q
        h = m & (W[:, 3] > 0)          # review: VWAP over a partial fill understates cost -> only where the book holds Q
        res["W"][str(q)] = {"slip_bps_mean_if_held": round(float(W[h, 1].mean()), 4) if h.any() else None,
                            "slip_bps_p95_if_held": round(float(np.percentile(W[h, 1], 95)), 4) if h.any() else None,
                            "levels_mean": round(float(W[m, 2].mean()), 2), "p_book_holds": round(float(W[m, 3].mean()), 3),
                            "filled_share_mean": round(float(W[m, 4].mean()), 3)}

    # ---- E ----
    E = _stack(dd, "E")
    real = E["q"] > 5e-4               # review: buy - sell is a float difference; drop |net| ~ 1e-17 pseudo-events
    res_noise = int((~real).sum())
    E = {k_: v[real] for k_, v in E.items()}
    rel = E["q"] / np.maximum(E["touch"], 1e-9)
    bins = [0, 0.1, 0.3, 1, 3, 10, np.inf]
    bl = ["<0.1", "0.1-0.3", "0.3-1", "1-3", "3-10", ">10"]
    sig_e = np.array([d["sigma_d"] for d in dd])[E["day"]]
    vd_e = np.array([d["v_d"] for d in dd])[E["day"]]
    i1_env = Y_ENV * sig_e * np.sqrt(E["q"] / vd_e) * 1e4     # the env's I1 shift for this quantity (bps)
    reltyp = E["q"] / np.maximum(E["ttyp"], 1e-9)
    res["E"] = {"n_events_kept": int(len(rel)), "n_float_noise_dropped": res_noise, "by_rel": {}, "by_reltyp": {}}
    for key, rr in (("by_rel", rel), ("by_reltyp", reltyp)):
      for lo, hi, nm in zip(bins[:-1], bins[1:], bl):
        m = (rr >= lo) & (rr < hi)
        if m.sum() < 50:
            continue
        r = {"n": int(m.sum()), "w_share": round(float(E["w"][m].sum() / E["w"].sum()), 4),
             "q_btc_med": round(float(np.median(E["q"][m])), 3), "levels_med": float(np.median(E["lv"][m])),
             "levels_mean": round(float(np.mean(E["lv"][m])), 2),
             "touch_now_over_typ_med": round(float(np.median(E["touch"][m] / np.maximum(E["ttyp"][m], 1e-9))), 3),
             "I1_env_bps": round(_wmean(i1_env[m], E["w"][m]), 4)}
        for hi_, hn in enumerate(HN):
            r[hn] = round(_wmean(E["resp"][m, hi_], E["w"][m]), 4)
            r[hn + "_se"] = round(_bse_mean(E["resp"][m, hi_], E["w"][m], E["day"][m]), 4)
        for th in (1, 3, 5):
            r[f"p_gt{th}_60s"] = round(_wmean((E["resp"][m, 4] > th).astype(float), E["w"][m]), 4)
            r[f"p_gt{th}_0"] = round(_wmean((E["resp"][m, 0] > th).astype(float), E["w"][m]), 4)
        r["rep_top5"] = [round(_wmean(E["rep"][m, j], E["w"][m]), 3) for j in range(7)]
        r["spread_after"] = [round(_wmean(E["spr"][m, j], E["w"][m]), 3) for j in range(4)]
        res["E"][key][nm] = r
    # absolute size bins
    res["E"]["by_btc"] = {}
    for lo, hi in ((0, 0.1), (0.1, 1), (1, 3), (3, 10), (10, 30), (30, np.inf)):
        m = (E["q"] >= lo) & (E["q"] < hi)
        if m.sum() < 50:
            continue
        res["E"]["by_btc"][f"{lo}-{hi}"] = {"n": int(m.sum()), "I1_env_bps": round(_wmean(i1_env[m], E["w"][m]), 4),
                                            "levels_mean": round(float(np.mean(E["lv"][m])), 2),
                                            **{hn + "_se": round(_bse_mean(E["resp"][m, i], E["w"][m], E["day"][m]), 4)
                                               for i, hn in enumerate(HN)},
                                            **{hn: round(_wmean(E["resp"][m, i], E["w"][m]), 4)
                                                                 for i, hn in enumerate(HN)}}
    # confound check (OLS, weighted): resp_h ~ sqrt(rel) [+ controls]
    res["E"]["confound"] = {}
    g = np.maximum(E["g60"], 1e-6)
    ctrl = np.stack([E["obi_s"], E["f5_s"] / g * 10, E["f60_s"] / g], 1)
    x0 = np.sqrt(np.minimum(rel, 50))
    for hi_, hn in enumerate(HN):
        y = E["resp"][:, hi_]
        b1 = _wls(np.stack([np.ones_like(x0), x0], 1), y, E["w"])
        b2 = _wls(np.column_stack([np.ones_like(x0), x0, ctrl]), y, E["w"])
        res["E"]["confound"][hn] = {"size_coef_raw": round(b1[1], 4), "size_coef_ctrl": round(b2[1], 4),
                                    "const_raw": round(b1[0], 4), "ctrl_coefs_obi_f5_f60": [round(c, 4) for c in b2[2:]]}
    # state dependence within size bins: response by depth / vol tercile (terciles over all events)
    res["E"]["state"] = {}
    for var, nm in ((E["d20"], "depth20"), (E["vol60"], "vol60"), (E["touch"], "touch"), (E["obi_s"], "obi_s"),
                    (E["f60_s"] / g, "f60_s_norm")):
        cuts = np.percentile(var[E["split"] == "a"], [33.3, 66.7])     # cuts from FIT-a only
        ter = np.digitize(var, cuts)
        tab = {}
        for lo, hi, bn in ((0.3, 1, "0.3-1"), (1, 3, "1-3"), (3, np.inf, ">3")):
            m0 = (rel >= lo) & (rel < hi)
            tab[bn] = {f"T{t}": {hn: round(_wmean(E["resp"][m0 & (ter == t), i], E["w"][m0 & (ter == t)]), 3)
                                 for i, hn in enumerate(HN) if hn in ("0", "5s", "60s")} for t in range(3)}
            for t in range(3):
                tab[bn][f"T{t}"]["q_med"] = round(float(np.median(E["q"][m0 & (ter == t)])), 3) if (m0 & (ter == t)).any() else None
        res["E"]["state"][nm] = {"cuts": [round(float(c), 4) for c in cuts], "by_size": tab}

    # ---- L ----
    Ls = _stack(dd, "L")
    res["L"] = {}
    for add, nm in ((1, "add"), (0, "cancel")):
        m = Ls["add"] == add
        w1 = np.ones(m.sum())
        res["L"][nm] = {"n": int(m.sum()), "dq_med": round(float(np.median(Ls["dq"][m])), 3),
                        **{hn: round(_wmean(Ls["resp"][m, i], w1), 4) for i, hn in enumerate(HN)},
                        **{hn + "_se": round(_bse_mean(Ls["resp"][m, i], w1, Ls["day"][m]), 4) for i, hn in enumerate(HN)}}

    # ---- K ----
    res["K"] = {}
    for name in ("1m", "5m"):
        Kd = np.concatenate([d["K"][name] for d in dd])
        kday = np.concatenate([np.full(len(d["K"][name]), i) for i, d in enumerate(dd)])
        ksp = np.concatenate([np.full(len(d["K"][name]), d["split"]) for d in dd])
        sig = np.concatenate([np.full(len(d["K"][name]), d["sigma_d"]) for d in dd])
        vd = np.concatenate([np.full(len(d["K"][name]), d["v_d"]) for d in dd])
        N, G, dm, dprev, tprev, vprev, nprev, gprev = Kd.T
        ok = np.isfinite(dm) & (G > 0)
        r = {}
        # I1 form: dm = y * sigma_D * sign(N) sqrt(|N| / V_D) (bps)
        xi1 = sig * np.sign(N) * np.sqrt(np.abs(N) / vd) * 1e4
        xlin = N / np.maximum(dprev, 1e-9)                          # flow in units of the 20-level depth
        xsq = np.sign(N) * np.sqrt(np.abs(N) / np.maximum(dprev, 1e-9)) * np.maximum(vprev, 1e-3)
        for nm, xx in (("I1_daily", xi1), ("lin_depth", xlin), ("sqrt_depth_vol", xsq)):
            a = ok & (ksp == "a")
            b = ok & (ksp == "b")
            X2 = np.column_stack([np.ones_like(xx), xx])                 # review: with an intercept
            c0, beta = _wls(X2[a], dm[a], np.ones(a.sum()))
            r[nm] = {"beta_fitA": round(beta, 5), "const_fitA": round(c0, 4),
                     "R2_A": round(_r2(dm[a], c0 + beta * xx[a], np.ones(a.sum())), 4),
                     "R2_B_oos": round(_r2(dm[b], c0 + beta * xx[b], np.ones(b.sum())), 4),
                     "beta_fitB": round(_wls(X2[b], dm[b], np.ones(b.sum()))[1], 5)}
        # does the same flow move a thin book more? I1-form coefficient by causal depth / vol tercile
        for var, vn in ((dprev, "depth20_prev"), (tprev, "touch_prev"), (vprev, "vol60_prev")):
            cuts = np.percentile(var[ok & (ksp == "a")], [33.3, 66.7])    # cuts from FIT-a only
            ter = np.digitize(var, cuts)
            r["by_" + vn] = {"cuts": [round(float(c), 4) for c in cuts]}
            for t in range(3):
                for sp in ("a", "b"):
                    m = ok & (ter == t) & (ksp == sp)
                    r["by_" + vn][f"T{t}_{sp}"] = round(_wls(xi1[m][:, None], dm[m], np.ones(m.sum()))[0], 4)
        # prior-bucket flow (does the past flow predict this bucket's move? a drift the replay already has)
        a = ok & (ksp == "a")
        r["prev_flow_on_dm_corr"] = round(float(np.corrcoef(nprev[a] / np.maximum(gprev[a], 1e-9), dm[a])[0, 1]), 4)
        r["n"] = int(ok.sum())
        res["K"][name] = r

    # ---- M: model comparison on events (fit FIT-a, score FIT-b) ----
    _log("descriptive tables done; model_compare")
    res["M"] = model_compare(E, dd)
    _log("model_compare done")
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(_clean(res), open(OUT, "w"), indent=1)
    figures(res, E, B, dd)
    print(json.dumps(res, indent=1)[:20000])


def _clean(o):
    if isinstance(o, dict):
        return {k_: _clean(v) for k_, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _wls(X, y, w):
    X = np.asarray(X, float)
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return [float(v) for v in b]


def model_compare(E, dd):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    sig = np.array([d["sigma_d"] for d in dd])[E["day"]]
    vd = np.array([d["v_d"] for d in dd])[E["day"]]
    q, touch, d20 = E["q"], np.maximum(E["touch"], 1e-6), np.maximum(E["d20"], 1e-6)
    g = np.maximum(E["g60"], 1e-6)
    vol = np.maximum(E["vol60"], 1e-3)
    state = np.column_stack([np.log(touch), np.log(d20), np.log(vol), np.log(g), E["obi_s"], E["f5_s"] / g * 10,
                             E["f60_s"] / g, E["spread_pre"], E["hour"]])
    sname = ["log_touch", "log_d20", "log_vol60", "log_g60", "obi_s", "f5_s", "f60_s", "spread", "hour"]

    def feats(qq):
        rel = np.minimum(qq / touch, 50)
        return {
            "const_only": np.column_stack([np.ones_like(qq)]),         # trade-sign information alone
            "I1_daily": np.column_stack([np.ones_like(qq), sig * np.sqrt(qq / vd) * 1e4]),
            "sqrt_touch": np.column_stack([np.ones_like(qq), np.sqrt(rel)]),
            "sqrt_touch_vol": np.column_stack([np.ones_like(qq), np.sqrt(rel) * vol]),
            "sqrt_g60_vol": np.column_stack([np.ones_like(qq), np.sqrt(qq / g) * vol]),
            "lin_state": np.column_stack([np.ones_like(qq), np.sqrt(rel), np.sqrt(rel) * vol, np.sqrt(np.minimum(qq / d20, 50)),
                                          np.sqrt(rel)[:, None] * state[:, :7], state[:, :7]]),
        }
    A = E["split"] == "a"
    Bm = E["split"] == "b"
    w = E["w"]
    F = feats(q)
    F0 = feats(np.full_like(q, 1e-6))
    out = {"regression": {}, "classifier": {}}
    rs = np.random.default_rng(1)
    A_tr = A & (rs.random(len(A)) < min(1.0, 1.5e6 / max(A.sum(), 1)))     # LightGBM fits on <= 1.5M FIT-a rows
    for hi_, hn in enumerate(HN):
        if hn not in ("0", "5s", "60s"):
            continue
        y = E["resp"][:, hi_].astype(float)
        _log(f"model_compare horizon {hn}: regressions")
        r = {}
        for nm, X in F.items():
            b = _wls(X[A], y[A], w[A])
            p = X @ np.array(b)
            p0 = F0[nm] @ np.array(b)
            r[nm] = {"R2_A": round(_r2(y[A], p[A], w[A]), 4), "R2_B": round(_r2(y[Bm], p[Bm], w[Bm]), 4),
                     "inc_mean_B": round(_wmean((p - p0)[Bm], w[Bm]), 4)}
        Xg = np.column_stack([q, np.minimum(q / touch, 50), np.minimum(q / d20, 50), state])
        Xg0 = Xg.copy()
        Xg0[:, 0] = 1e-6
        Xg0[:, 1] = 1e-6 / touch
        Xg0[:, 2] = 1e-6 / d20
        mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=NJ)
        mdl.fit(Xg[A_tr], y[A_tr], sample_weight=w[A_tr])
        p = mdl.predict(Xg)
        p0 = mdl.predict(Xg0)
        r["lgbm"] = {"R2_Atrain": round(_r2(y[A_tr], p[A_tr], w[A_tr]), 4), "R2_B": round(_r2(y[Bm], p[Bm], w[Bm]), 4),
                     "inc_mean_B": round(_wmean((p - p0)[Bm], w[Bm]), 4),
                     "importance": dict(zip(["q", "q_touch", "q_d20"] + sname,
                                            [int(v) for v in mdl.feature_importances_]))}
        # binned calibration on FIT-b by size (realised vs predicted, lin_state and lgbm)
        rel = q / touch
        cal = {}
        bl = F["lin_state"] @ np.array(_wls(F["lin_state"][A], y[A], w[A]))
        for lo, hi in ((0, 0.3), (0.3, 1), (1, 3), (3, 10), (10, np.inf)):
            m = Bm & (rel >= lo) & (rel < hi)
            if m.sum() > 50:
                cal[f"{lo}-{hi}"] = {"real": round(_wmean(y[m], w[m]), 3), "lin_state": round(_wmean(bl[m], w[m]), 3),
                                     "lgbm": round(_wmean(p[m], w[m]), 3),
                                     "I1": round(_wmean((F["I1_daily"] @ np.array(_wls(F["I1_daily"][A], y[A], w[A])))[m], w[m]), 3)}
        r["calibration_B"] = cal
        out["regression"][hn] = r
        # classifiers: move against the trader beyond th bps
        _log(f"model_compare horizon {hn}: classifiers")
        c = {}
        for th in (1, 3, 5):
            yc = (y > th).astype(int)
            cc = {"base_rate_B": round(_wmean(yc[Bm].astype(float), w[Bm]), 4)}
            for nm, X in (("size_only", np.column_stack([np.sqrt(np.minimum(q / touch, 50)), np.log(q)])),
                          ("size_state", np.column_stack([np.sqrt(np.minimum(q / touch, 50)), np.log(q), state[:, :8]])),
                          ("state_only", state[:, :8])):
                mu, sd = X[A].mean(0), X[A].std(0) + 1e-9
                lr = LogisticRegression(max_iter=500, C=1.0)
                lr.fit((X[A] - mu) / sd, yc[A], sample_weight=w[A])
                cc[nm] = round(_auc(yc[Bm], lr.predict_proba((X[Bm] - mu) / sd)[:, 1], w[Bm]), 4)
            gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=NJ)
            gb.fit(Xg[A_tr], yc[A_tr], sample_weight=w[A_tr])
            cc["lgbm"] = round(_auc(yc[Bm], gb.predict_proba(Xg[Bm])[:, 1], w[Bm]), 4)
            c[f">{th}bps"] = cc
        out["classifier"][hn] = c
    return out


def figures(res, E, B, dd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    C = ["#2a6fdb", "#e0861a", "#2f9e6e", "#c2417a", "#7a5cc7", "#8a8a8a"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})

    # 1) our orders vs the visible book and market volume
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for v, lab, c in ((B["touch"], "touch depth (one side)", C[0]), (B["d20"], "20-level depth (one side)", C[1]),
                      (B["qty"], "our order size", C[3])):
        ax[0].hist(np.log10(np.maximum(v, 1e-3)), bins=80, histtype="step", lw=2, color=c, label=lab, density=True)
    ax[0].set_xlabel("BTC (log10)")
    ax[0].set_ylabel("density")
    ax[0].set_title("Our orders are larger than the visible book", loc="left")
    ax[0].legend(frameon=False, fontsize=8)
    part = B["qty"] / np.maximum(B["vol300"], 1e-9)
    ax[1].hist(np.log10(np.clip(part, 1e-3, 10)), bins=80, color=C[2], alpha=0.8)
    for x, t in ((0.1, "10%"), (0.3, "30%")):
        ax[1].axvline(np.log10(x), color="#444", lw=1, ls="--")
        ax[1].text(np.log10(x), ax[1].get_ylim()[1] * 0.92, " " + t, fontsize=8)
    ax[1].set_xlabel("our order / market volume in the same 5 minutes (log10)")
    ax[1].set_title("Participation rate", loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/book_vs_orders.png", dpi=130)
    plt.close(fig)

    # 2) response curves: by size vs the typical touch, and by absolute size
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    xs = np.arange(len(HN))
    for ax, key, lab in ((axs[0], "by_reltyp", "size / typical touch "), (axs[1], "by_btc", "BTC ")):
        items = list(res["E"][key].items())
        for i, (nm, r) in enumerate(items):
            y = [r[h] for h in HN]
            se = [r[h + "_se"] for h in HN]
            ax.errorbar(xs + (i - len(items) / 2) * 0.04, y, yerr=1.96 * np.array(se), color=C[i % 6], lw=2,
                        marker="o", ms=4, capsize=2, label=lab + nm)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_xticks(xs, ["next" + chr(10) + "snapshot", "1 s", "5 s", "30 s", "60 s", "300 s"])
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axs[0].set_ylabel("mid move in the trade's direction (bps)")
    axs[0].set_title("Price response after a 100 ms burst of taker flow (observed, FIT)", loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/event_response.png", dpi=130)
    plt.close(fig)

    # 3) replenishment
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    js = [-0.1, 0, 0.1, 0.2, 0.5, 1.0, 5.0]
    for i, (nm, r) in enumerate(res["E"]["by_reltyp"].items()):
        ax.plot(js, r["rep_top5"], marker="o", ms=4, lw=2, color=C[i % 6], label=f"size / typical touch {nm}")
    ax.axhline(1, color="#444", lw=0.8, ls="--")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("seconds after the burst")
    ax.set_ylabel("hit-side top-5 depth / its 60 s mean")
    ax.set_title("Liquidity refills within about a second", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(f"{FIG}/replenishment.png", dpi=130)
    plt.close(fig)

    # 4) 5-min impact coefficient by depth / vol tercile, FIT-a and FIT-b
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for j, vn in enumerate(("depth20_prev", "vol60_prev")):
        r = res["K"]["5m"]["by_" + vn]
        for k_, sp in enumerate(("a", "b")):
            ax[j].bar(np.arange(3) + (k_ - 0.5) * 0.36, [r[f"T{t}_{sp}"] for t in range(3)], width=0.34,
                      color=C[k_], label="FIT-a (Feb-Apr)" if sp == "a" else "FIT-b (May)")
        ax[j].set_xticks(range(3), ["low", "mid", "high"])
        ax[j].set_xlabel({"depth20_prev": "20-level depth in the previous 5 min",
                          "vol60_prev": "60 s volatility at the bucket start"}[vn])
    ax[0].set_ylabel("Y in Y*sigma_D*sqrt(flow/V_D)")
    ax[0].set_title("Same flow, different book: 5-min price response", loc="left")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/flow_impact_by_state.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]))
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(__doc__)
