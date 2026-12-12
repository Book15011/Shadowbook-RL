"""Pillar 3 calibration inputs that amendment 5.12 lists but that were never computed (documented deviation).

STATUS: computed AFTER the 5.12 freeze, as a deviation approved by the project owner, with three safeguards:
  (1) April-May 2026 only (asserted below: the metaorder table, the institutional flag and every raw file);
  (2) the originally frozen equations, calibration procedures, bucket definitions and fallback rules are followed;
  (3) wherever the frozen text forces a substantive new modelling decision, the item is marked EXPLORATORY here and
      in the output and listed in docs/p3_calib_inputs_notes.md (D1-D15).
This script reads no June-August data and no holdout result. It changes no existing file.

Specifications (sample x weights). Every item is computed under
  spec "i"   = the 5.9 text as written: the primary hidden-metaorder sample (51,188 rows, keep) with the floored
               noise weights w = 1 / max(b, b_floor) (table field wN, b_floor frozen = 0.41176 bp^2). SECONDARY.
  spec "iii" = the frozen primary estimand of 5.33 C1 / 5.36 ("the loss weights follow the estimand chosen in C1"):
               institutional regime (v2 flag, results/sim/p3_inst_v2.npz, 5,944 rows) with account-balanced noise
               weights, w = wN / W_master x W / M (p3_estimand.weights / p3_amp_transfer.balanced). PRIMARY.
  The roles are resolution A-16 (docs/a4_inventory.md), written after part 1's June-August results were known: 5.9
  settles the weights of the loss and of the V2 / SQ-cal / AL-cal refits; the sample of the cuts and the population
  and quantile weights of 5.19 are resolutions (the text is silent). The 5.20 regressions exist for spec i only.
Cut points are unweighted quantiles over the spec's April-May sample (the p3_calib.py convention for the drift
terciles and NE quintiles); buckets are half-open [lo, hi) via numpy searchsorted(side="right") (F2 rule).
Each spec uses its own sample's cuts (5.12 names no sample). Months are split by t0 (p3_calib.py).

ITEM A -- 5.12 "the duration-tercile cuts" (+ 5.11 "duration terciles (calibration cuts) x participation buckets
  (< 1%, 1-5%, 5-10%, 10-30%, > 30%)"). Also every other calibration cut the frozen text uses without a number:
  Q/V_D quintiles (5.20 "size quintile", 5.22), and the tercile cuts for 5.19 "coverage ... conditional on
  volatility, depth, duration and participation terciles" and 5.20 "the state terciles" (depth5m, vol60, gross5m
  at t0, the E3 state of 5.16; vol60 / gross5m recovered from z_hl and the frozen HL reference).
ITEM B -- 5.12 "the V2 scalars" and "the SQ-cal / NE fits": full April-May V2 amplitudes for every shape
  (5.8 V2: "one scalar multiplying the model's predicted cost (through-origin LS)"; 5.9: "The V2 amplitude refits use
  the same weights"); SQ-cal Y = (2/3) 1.396 lambda_E2 (5.9: E2 after an amplitude refit "is the same predictor as
  SQ-cal"); NE as implemented in p3_calib.py / p3_estimand.py (mean y by Q/V_D quintile, no fallback; here with the
  April-May cuts) AND as written in 5.7 ("Mean calibration cost
  per duration x participation bucket"); the two definitions conflict (flagged; both computed).
ITEM C -- 5.19 scaled conformal intervals:
  "u = (y - yhat) / sqrt(b), with b the schedule-aware background variance (5.20). The amplitude is fitted on April;
  quantiles of u are taken on May, per duration tercile x participation bucket. The fallback is pooling over
  participation when a cell's Kish n < 100, and over everything after that. The interval is yhat + q_tau(u) sqrt(b),
  for tau in {0.10, 0.90}, and for {0.95, 0.99} where the cell has at least 1,000 May metaorders (otherwise the
  pooled tail quantile is used and flagged). Frozen at 5.12." ... "For all models under V2."
  Implementation: models E0, E2 (= SQ-cal = SQ-pub under V2; = E2-taker / E2-noext for all-taker hidden
  metaorders), E3, AL-pub (V2 scalar), P-weak, P-strong, AL-cal (coefficients fitted on April), NE (both
  definitions, fitted on April); quantile = F2's weighted quantile (scripts/sim/f2_freeze.wq, no interpolation)
  with the spec weights (Kish n uses the same weights); spec i also unweighted (sensitivity). Tail quantiles come
  from the cell only if it has >= 1,000 May metaorders AND Kish n >= 100, else from the participation-pooled cell
  under the same two conditions, else from all May metaorders ("flagged"). Extra tail levels
  {0.005, 0.01, 0.025, 0.05, 0.975, 0.995} use the tail rule and are EXPLORATORY.
  Calibration checks (EXPLORATORY): in-sample May coverage, April coverage of the May quantiles, and a May
  odd / even-day split (quantiles from one half scored on the other).
ITEM D -- 5.20 flexible mean and background check:
  "Separating the mean model: the test is repeated with r from a flexible mean (NE over duration x participation x
  size quintile cells, fitted on April and scored on May)." "Background check: the same regression for E0, i.e.
  raw y^2 - b on the same covariates. This shows whether b is calibrated where impact is negligible (the smallest
  Q/V_D quintile)." "Regression: r^2 - b on predicted impact, Q/V_D, participation, duration, sigma_D and the state
  terciles, by WLS with weights 1/b^2. Two-way clustered."
  Implementation: 3 x 5 x 5 cells (spec cuts), spec-weighted means; cell fallback (EXPLORATORY, not in the text):
  Kish n < 100 -> pool over participation -> pool over duration (keep size) -> all. Fitted on April (the
  calibration check, scored on May) and on April-May (the version to apply out of sample). Calibration-check
  regressions on May (r from E2 under V2 with the April amplitude, and from the April flexible mean) and the E0
  background check on April-May, with two-way (cluster x day) CGM standard errors (EXPLORATORY reference values).
ITEM E -- 5.24 AL-cal: "the same form, its coefficients fitted on the calibration period (exponents as published,
  and separately free)" (sec. 3); "J = I/2 + eta sigma_D |Q/(V_D T_v)|^{3/5}" (5.7); "AL-cal: the temporary term
  uses clock duration in days (expected market volume V_D T), which is causal. The volume-time variant (actual
  market volume during execution) is secondary." "Same primary loss as 5.9 (noise-weighted)."
  Implementation: yhat = gamma * 0.5 sigma (Q/V)(Theta/V)^{1/4} 1e4 + eta * sigma (Q/(V T))^{0.6} 1e4, with
  T = max(T_sec, 10)/86400 days exactly as AL-pub in p3_calib.py (reproduced); (gamma, eta) by WLS without an
  intercept. Volume time: Q/(V_D T_v) = Q / V_exec = the participation eta of the table (computable).
  Free exponents (alpha on Q/V, beta on the temporary term) on F2's AL grid 0.20-1.50 step 0.01 (EXPLORATORY).
ITEM F -- 5.8 V3 "Full local refit | E2: y and the exponent; E3: y and the multiplier coefficients. The transient
  share and half-life stay from Bybit". E2: yhat = y sigma (Q/V)^delta 1e4 / (1 + delta) (the env's integrated
  charge, (2/3) y sigma sqrt(Q/V) at delta = 1/2, generalised), delta on F2's SQ-cal-d grid 0.20-1.00 step 0.01,
  y by WLS through the origin at each delta, the delta with the smallest weighted SSE (a wider grid 0.05-1.50 is
  also reported, EXPLORATORY). E3: yhat = A U clip(1 + z.c, 0.75, 1.35), U = pred_E3 / (y_sim m_hl) (the k = 1
  level recursion per unit amplitude), fitted (A, c) by minimising the weighted SSE (A profiled out; Nelder-Mead
  from 12 starts, the best kept; identification diagnostics reported); clip bounds, transient share and
  half-life from Bybit; y reported in the Bybit convention through norm(c) = the T20 flow-weighted mean multiplier
  over April-May 5-minute buckets (recomputed from raw April-May data exactly as p3_calib.py; reproduces the frozen
  norm_hl and HL references), y_sim = A norm, y_e3 = y_sim x transient_level_factor(0.14, 60 s).
  V3 is defined by 5.8 only for E2 and E3 (5.11's "V3 for all models" has no definition for the others; not done).
Loss and weights: the 5.9 primary loss in bp, sum w (y - yhat)^2 with the spec weights; for the fits in 5.8's
  normalised units this is the same objective (cost / (sigma_D 1e4) with weights w (sigma_D 1e4)^2).
usage: p3_calib_inputs.py <repo_root> <cal_table.npz> <cal_table.json> <p3_inst_v2.npz> <frozen_inputs.json>
       <hl_btc_dir> <out_dir>
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import glob  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402


def _ms(y_, m_, d_):
    return int(datetime(y_, m_, d_, tzinfo=timezone.utc).timestamp() * 1000)


S0, SCORE0, MAY1, CAL_END = _ms(2026, 4, 1), _ms(2026, 4, 2), _ms(2026, 5, 1), _ms(2026, 6, 1)
DAY_FIRST, DAY_LAST = SCORE0 // 86400000, CAL_END // 86400000 - 1          # 2026-04-02 .. 2026-05-31
E2_Y = 1.396
PART_EDGES = [0.01, 0.05, 0.10, 0.30]                                    # sec. 8 / 5.11; f2 cuts participation_edges
MIN_KISH, MIN_TAIL_N = 100.0, 1000
TAU_C = (0.10, 0.90)                                                     # frozen (5.19)
TAU_T = (0.95, 0.99)                                                     # frozen (5.19), tail rule
TAU_X = (0.005, 0.01, 0.025, 0.05, 0.975, 0.995)                         # EXPLORATORY extras, tail rule
GRID_E2 = np.round(np.arange(0.20, 1.001, 0.01), 2)                      # F2 SQ-cal-d grid
GRID_E2_WIDE = np.round(np.arange(0.05, 1.501, 0.01), 2)                 # EXPLORATORY wider grid, reported always
GRID_AL = np.round(np.arange(0.20, 1.501, 0.01), 2)                      # F2 AL-cal-a grid
SEED_STARTS = 20261211                                                   # random Nelder-Mead starts (E3 V3)
REVIEW_C = [46.6, 124.9, -49.2, 149.4]                                   # a lower-loss point found in review (spec i)
SHAPES = ("E2", "E3", "SQ-pub", "AL-pub", "P-weak", "P-strong", "E3-bybitref")
AMP_MODELS = ("E2", "E3", "AL-pub", "P-weak", "P-strong")                 # V2 amplitude models scored in 5.19
EST = None


# ------------------------------------------------------------------------------------------------- helpers
def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b_ in iter(lambda: fh.read(chunk), b""):
            h.update(b_)
    return h.hexdigest()


def kish(w):
    w = np.asarray(w, float)
    s = float(w.sum())
    return float(s * s / np.sum(w * w)) if len(w) and s > 0 else 0.0


def wq(x, w, ps):
    """F2's weighted quantile (scripts/sim/f2_freeze.py wq, verbatim): no interpolation."""
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(x[o][min(np.searchsorted(cw, p), len(x) - 1)]) for p in ps]


def slope0(x, yv, w):
    return float(np.sum(w * x * yv) / np.sum(w * x * x))


def wls(X, yv, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], yv * sw, rcond=None)[0]


def mean_wloss(yv, yh, w):
    """p3_calib.py's mean_loss convention: mean over rows of w (y - yhat)^2."""
    return float(np.mean(w * (yv - yh) ** 2))


def cgm(X, yv, w, g, h, names):
    """WLS with two-way cluster-robust SEs (Cameron, Gelbach & Miller 2011): V_G + V_H - V_GH, each with its
    C / (C - 1) factor; per coefficient, a variance below either one-way value is replaced by the larger one-way
    value (the max rule of 5.33 C1, applied to the diagonal). Covariates are scaled by their SD for the solve."""
    sc = np.array([1.0 if np.all(X[:, j] == X[0, j]) else float(np.std(X[:, j])) for j in range(X.shape[1])])
    sc[sc == 0] = 1.0
    Xs = X / sc
    beta = wls(Xs, yv, w)
    e = yv - Xs @ beta
    Binv = np.linalg.inv(Xs.T @ (Xs * w[:, None]))
    S = Xs * (w * e)[:, None]
    gi = np.unique(g, return_inverse=True)[1]
    hi = np.unique(h, return_inverse=True)[1]

    def V(key):
        u, inv_ = np.unique(key, return_inverse=True)
        C = len(u)
        Sg = np.stack([np.bincount(inv_, S[:, j], minlength=C) for j in range(S.shape[1])], 1)
        return C / (C - 1) * Binv @ (Sg.T @ Sg) @ Binv, C
    VG, G = V(gi)
    VH, Hn = V(hi)
    VGH, C = V(gi.astype(np.int64) * (hi.max() + 1) + hi)
    var = np.maximum(np.diag(VG) + np.diag(VH) - np.diag(VGH), np.maximum(np.diag(VG), np.diag(VH)))
    se = np.sqrt(var)
    return {"n": int(len(yv)), "clusters": int(G), "days": int(Hn),
            "coef_per_sd": {n_: float(b_) for n_, b_ in zip(names, beta)},
            "coef_raw_units": {n_: float(b_ / s_) for n_, b_, s_ in zip(names, beta, sc)},
            "se_2w_per_sd": {n_: float(s_) for n_, s_ in zip(names, se)},
            "se_2w_raw_units": {n_: float(s_ / c_) for n_, s_, c_ in zip(names, se, sc)},
            "t_2w": {n_: float(b_ / s_) if s_ > 0 else None for n_, b_, s_ in zip(names, beta, se)},
            "covariate_sd": {n_: float(s_) for n_, s_ in zip(names, sc)}}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else (None if math.isnan(f) else ("inf" if f > 0 else "-inf"))
    return o


def nelder_mead(f, x0, step=0.05, xtol=1e-8, ftol=1e-13, maxev=20000):
    """Plain Nelder-Mead (reflection 1, expansion 2, contraction 0.5, shrink 0.5)."""
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    fv = [f(p) for p in pts]
    nev = n + 1
    while nev < maxev:
        o = np.argsort(fv)
        pts, fv = [pts[i] for i in o], [fv[i] for i in o]
        if max(float(np.max(np.abs(p - pts[0]))) for p in pts[1:]) < xtol and \
                abs(fv[-1] - fv[0]) <= ftol * max(1.0, abs(fv[0])):
            break
        c = np.mean(pts[:-1], 0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        nev += 1
        if fr < fv[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            nev += 1
            pts[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fv[-2]:
            pts[-1], fv[-1] = xr, fr
        else:
            xc = c + 0.5 * (xr - c) if fr < fv[-1] else c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            nev += 1
            if fc < min(fr, fv[-1]):
                pts[-1], fv[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    fv[i] = f(pts[i])
                    nev += 1
    i = int(np.argmin(fv))
    return pts[i], float(fv[i]), nev


def bins(x, cuts):
    return np.searchsorted(np.asarray(cuts, float), x, "right")


def cell_table(dims, levels, train, w, stat, min_kish=MIN_KISH, min_n=0):
    """For every fine cell (levels[0]), the first level (fine -> coarse; the last level is () = everything) whose
    training rows meet Kish n >= min_kish and n >= min_n; the last level is used regardless and marked."""
    fine = levels[0]
    out, cache = {}, {}
    for combo in itertools.product(*[range(dims[d][1]) for d in fine]):
        cell = dict(zip(fine, combo))
        for li, lev in enumerate(levels):
            key = (li, tuple(cell[d] for d in lev))
            if key not in cache:
                m = train.copy()
                for d in lev:
                    m &= dims[d][0] == cell[d]
                n_ = int(m.sum())
                kn = kish(w[m]) if n_ else 0.0
                cache[key] = {"m": m, "n": n_, "kish": kn, "ok": bool(n_ > 0 and kn >= min_kish and n_ >= min_n)}
            c_ = cache[key]
            if c_["ok"] or li == len(levels) - 1:
                if "value" not in c_:
                    c_["value"] = stat(c_["m"]) if c_["n"] else None
                out[combo] = {"level": li, "pooled_over": [d for d in fine if d not in lev], "n": c_["n"],
                              "kish": c_["kish"], "meets_rule": c_["ok"], "value": c_["value"]}
                break
    return out


def lookup(tab, dims, fine, rows, default=np.nan):
    """Per-row value(s) of a cell table (rows: boolean mask); values may be scalars or equal-length lists."""
    idx = np.nonzero(rows)[0]
    keys = np.stack([dims[d][0][idx] for d in fine], 1)
    first = next(iter(tab.values()))["value"]
    width = len(first) if isinstance(first, (list, tuple, np.ndarray)) else None
    res = np.full((len(idx), width) if width else len(idx), default, dtype=float)
    for combo, v in tab.items():
        if v["value"] is None:
            continue
        m = np.all(keys == np.array(combo)[None, :], 1)
        res[m] = v["value"]
    return idx, res


def table_json(tab, fine, value_names=None):
    rows = []
    for combo, v in tab.items():
        r = {d: int(c) for d, c in zip(fine, combo)}
        r.update({"n": v["n"], "kish_n": v["kish"], "level": v["level"], "pooled_over": v["pooled_over"],
                  "meets_rule": v["meets_rule"]})
        if value_names is None:
            r["value"] = v["value"]
        else:
            r.update({nm: (None if v["value"] is None else v["value"][j]) for j, nm in enumerate(value_names)})
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- raw April-May 5-minute buckets
def bucket_states(fills, books, IS, day_sigma):
    """p3_calib.py's T20 bucket rule on HL April-May, verbatim in substance: 5-minute buckets from 2026-04-02 00:00
    to 2026-05-31 23:50; state at the bucket start (depth5m over the previous 5 min of 1-min books, vol60 from the
    1-s last-trade grid, gross5m from the taker tape, hour); flow weight X = sigma_c sqrt(|N| / V_c) with N the
    bucket's net taker flow and the causal sigma_D / V_D. Returns the states, X and the recomputed references."""
    import duckdb
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    con.execute("SET threads=4")
    T = con.execute(f"SELECT epoch_ms(timestamp) t, CASE WHEN side = 'buy' THEN 1 ELSE -1 END s, price::DOUBLE px, "
                    f"size::DOUBLE sz FROM read_parquet({fills!r}) WHERE crossed ORDER BY t, trade_id").fetchnumpy()
    BK = con.execute(f"""SELECT epoch_ms(time) t, (bids[1].px + asks[1].px) / 2 mid,
        (list_sum(list_transform(bids, x -> x.sz)) + list_sum(list_transform(asks, x -> x.sz))) / 2 dep
        FROM read_parquet({books!r}) ORDER BY t""").fetchnumpy()
    con.close()
    tt, ss = T["t"].astype(np.int64), T["s"].astype(np.int64)
    px, sz = T["px"].astype(float), T["sz"].astype(float)
    bt, bmid, bdep = BK["t"].astype(np.int64), BK["mid"].astype(float), BK["dep"].astype(float)
    assert tt.min() >= S0 and tt.max() < CAL_END and bt.min() >= S0 and bt.max() < CAL_END, "outside April-May"
    NS = (CAL_END - S0) // 1000
    dayi_t, dayi_b = tt // 86400000, bt // 86400000
    days = sorted(set(dayi_t.tolist()))
    dname = {k: datetime.fromtimestamp(k * 86400, timezone.utc).strftime("%Y-%m-%d") for k in days}
    ds = {dname[k]: (day_sigma(bt[dayi_b == k], bmid[dayi_b == k]), float(sz[dayi_t == k].sum())) for k in days}
    csv = {k: IS.causal_sv(dname[k], ds) for k in days if k > days[0]}
    edges = S0 + np.arange(NS + 1) * 1000
    ie = np.searchsorted(tt, edges, "right") - 1
    lp = np.where(ie >= 0, np.log(px[np.maximum(ie, 0)]), np.nan)
    r1 = np.nan_to_num(np.diff(lp))
    cs1 = np.r_[0.0, np.cumsum(r1 ** 2)]
    csz = np.r_[0.0, np.cumsum(sz)]
    csd = np.r_[0.0, np.cumsum(bdep)]
    csn = np.r_[0.0, np.cumsum(ss * sz)]

    def state(t):
        i1, i0 = np.searchsorted(bt, t, "left"), np.searchsorted(bt, t - 300000, "left")
        n = i1 - i0
        dep = np.where(n > 0, (csd[i1] - csd[i0]) / np.maximum(n, 1), bdep[np.maximum(i1 - 1, 0)])
        i = (t - S0) // 1000
        v60 = np.sqrt(np.maximum(cs1[i] - cs1[np.maximum(i - 60, 0)], 0) / 60.0) * 1e4
        g = csz[np.searchsorted(tt, t, "left")] - csz[np.searchsorted(tt, t - 300000, "left")]
        return {"depth5m": dep, "vol60": v60, "gross5m": g, "hour": ((t // 3600000) % 24).astype(int)}
    s0b = np.arange(S0 + 86400000, CAL_END - 300000, 300000)
    stb = state(s0b)
    hv = np.bincount(((tt // 3600000) % 24).astype(int), sz, minlength=24)
    ref = {"depth5m": float(np.median(stb["depth5m"])), "vol60": float(np.median(stb["vol60"])),
           "gross5m": float(np.median(stb["gross5m"])), "tod": [float(x) for x in hv / hv.mean()]}
    Nb = csn[np.searchsorted(tt, s0b + 300000, "left")] - csn[np.searchsorted(tt, s0b, "left")]
    svb = np.array([csv[k] for k in (s0b // 86400000)])
    Xb = svb[:, 0] * np.sqrt(np.abs(Nb) / svb[:, 1])
    return stb, Xb, ref, {"taker_fills": int(len(tt)), "book_snapshots": int(len(bt)), "buckets": int(len(s0b)),
                          "days": len(days)}


# ------------------------------------------------------------------------------------------------------ main
def main(root, tab_npz, tab_json, inst_npz, frozen_json, hl_dir, outdir):
    global EST
    t_start = time.time()
    root = os.path.abspath(root)
    me = os.path.abspath(__file__)
    for p_ in (tab_npz, tab_json, inst_npz, frozen_json, hl_dir, outdir):
        assert not os.path.basename(p_).startswith("ja_") and "hl_btc_confirm" not in p_ and \
            "raw_simval" not in p_, f"forbidden input {p_}"
    os.makedirs(outdir, exist_ok=True)
    paths = {"cal_table.npz": tab_npz, "cal_table.json": tab_json, "p3_inst_v2.npz": inst_npz,
             "frozen_inputs.json": frozen_json}
    for q in ("results/sim/f2_frozen.json", "results/sim/f1_values.json", "results/sim/p3_power.json",
              "results/sim/p3_estimand.json", "results/sim/p3_amp_transfer.json", "src/envs/impact_state.py",
              "src/envs/market_impact.py", "scripts/sim/p3_estimand.py"):
        paths[q] = f"{root}/{q}"
    paths["scripts/sim/p3_calib_inputs.py (this script)"] = me
    inputs_md5 = {k: md5(v) for k, v in paths.items()}
    # raw April-May files only (5.1 calibration window); every name is checked
    fills = sorted(glob.glob(f"{hl_dir}/fills/date=2026-0[45]-*.parquet"))
    books = sorted(glob.glob(f"{hl_dir}/books/date=2026-0[45]-*.parquet"))
    for f_ in fills + books:
        dt = re.search(r"date=(\d{4}-\d{2}-\d{2})\.parquet$", f_).group(1)
        assert "2026-04-01" <= dt < "2026-06-01", f_
    assert len(fills) == 61 and len(books) == 61, (len(fills), len(books))
    raw_md5 = {os.path.relpath(f_, hl_dir): md5(f_) for f_ in fills + books}
    inputs_md5["hl_btc_apr_may_raw_files_combined"] = hashlib.md5(
        json.dumps(raw_md5, sort_keys=True).encode()).hexdigest()
    print("md5 done", round(time.time() - t_start), "s", flush=True)

    sys.path.insert(0, root)
    from src.envs import impact_state as IS
    from src.envs.market_impact import day_sigma
    spec_ = importlib.util.spec_from_file_location("p3_estimand", f"{root}/scripts/sim/p3_estimand.py")
    EST = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(EST)
    F2 = json.load(open(paths["results/sim/f2_frozen.json"]))["params"]
    E3P = F2["E3"]
    AL = json.load(open(paths["results/sim/f1_values.json"]))["AL_pub"]
    FR = json.load(open(frozen_json))
    PW = json.load(open(paths["results/sim/p3_power.json"]))
    ES = json.load(open(paths["results/sim/p3_estimand.json"]))
    AT = json.load(open(paths["results/sim/p3_amp_transfer.json"]))
    TJ = json.load(open(tab_json))
    assert TJ["mode"] == "cal" and TJ["window_loaded"] == ["2026-04-01", "2026-05-31"], "not the April-May table"
    assert AT["inputs_md5"]["inst_v2b.npz"] == inputs_md5["p3_inst_v2.npz"], "not the frozen v2 institutional flag"
    assert ES["inputs_md5"]["p3_estimand.py"] == inputs_md5["scripts/sim/p3_estimand.py"]

    out = {"version": "p3_calib_inputs v2 (review 2026-12-12: NE_QV without fallback; roles and labels)", "definition": __doc__.split("usage:")[0].strip(),
           "status": "DEVIATION: computed after the 5.12 freeze on April-May 2026 only (owner-approved); see docs/p3_calib_inputs_notes.md",
           "window": ["2026-04-01 (history only)", "2026-05-31"], "inputs_md5": inputs_md5, "raw_files_md5": raw_md5,
           "numpy_version": np.__version__, "exploratory_items": []}
    chk = {}

    # ---- the April-May metaorder table (primary-cell runs; April-May only, asserted)
    z = np.load(tab_npz)
    keep_all, t0_all, t1_all = z["keep"], z["t0"], z["t1"]
    assert t0_all.min() >= S0 and t1_all.max() < CAL_END, "table outside April-May"
    K = np.nonzero(keep_all)[0]
    g_ = lambda k: z[k][K]                                   # noqa: E731
    t0, t1, Q, V, sig, y, b = (g_(k) for k in ("t0", "t1", "Q", "V", "sig", "y", "b"))
    Tsec, eta, gm, day, m_hl, s2, zhl, wN_tab, dep5 = (g_(k) for k in ("Tsec", "eta", "master", "day", "m_hl", "s2",
                                                                         "z_hl", "wN", "depth5m"))
    pred = {k: g_(f"pred_{k}") for k in ("E0",) + SHAPES}
    inst_v1 = g_("inst")
    zi = np.load(inst_npz)
    inst_all = zi["inst"]
    assert inst_all.shape == keep_all.shape and inst_all.dtype == bool and not np.any(inst_all & ~keep_all)
    inst = inst_all[K]
    del z, zi, keep_all, t0_all, t1_all, inst_all
    n = len(K)
    assert np.all(t0 >= SCORE0) and np.all(t1 < CAL_END) and day.min() >= DAY_FIRST and day.max() <= DAY_LAST
    assert np.all(np.isfinite(y)) and np.all(b > 0) and np.all(np.isfinite(sig)) and np.all(pred["E2"] > 0)
    mo = np.where(t0 < MAY1, 4, 5)
    QV = Q / V
    gcl = EST.clusters(np.arange(n), gm, t0, t1)
    chk["n_primary"] = {"value": n, "expected": PW["counts"]["final_with_p0"], "ok": n == PW["counts"]["final_with_p0"]}
    chk["masters_primary"] = {"value": int(len(np.unique(gm))), "expected": PW["counts"]["masters"],
                              "ok": int(len(np.unique(gm))) == PW["counts"]["masters"]}
    chk["clusters_primary"] = {"value": int(len(np.unique(gcl))), "expected": ES["clusters_primary"],
                               "ok": int(len(np.unique(gcl))) == ES["clusters_primary"]}
    chk["n_institutional_v2"] = {"value": int(inst.sum()), "expected": AT["inst_v2_report"]["n_v2"],
                                 "ok": int(inst.sum()) == AT["inst_v2_report"]["n_v2"],
                                 "note": "the table's own inst field is the v1 flag (5,962); the frozen v2 flag is used"}
    chk["n_institutional_v1_table_field"] = int(inst_v1.sum())
    b_floor = float(np.quantile(b, 0.05))
    chk["b_floor"] = {"value": b_floor, "frozen": FR["b_floor"], "ok": b_floor == FR["b_floor"]}
    wN = 1.0 / np.maximum(b, FR["b_floor"])
    chk["wN_equals_table"] = bool(np.allclose(wN, wN_tab, rtol=1e-12, atol=0))
    chk["kish_n_eff_primary"] = {"value": kish(wN), "expected": PW["weights"]["kish_n_eff_primary"],
                                 "ok": abs(kish(wN) - PW["weights"]["kish_n_eff_primary"]) < 1e-6}
    m_chk = IS.multiplier(zhl, E3P["coef"], FR["norm_hl"], E3P["lo"], E3P["hi"])
    chk["m_hl_recomputed_max_abs_diff"] = float(np.max(np.abs(m_chk - m_hl)))
    # fast reproduction checks of existing April-May fits (before the slow raw-data step)
    inst_bal = np.zeros(n)
    _mi = np.unique(gm[inst], return_inverse=True)[1]
    _Wm = np.bincount(_mi, wN[inst])
    inst_bal[inst] = wN[inst] / _Wm[_mi] * wN[inst].sum() / len(_Wm)
    lam_i = ES["i_current"]["lambda_all_Apr_May"]
    lam_iii = ES["iii_account_balanced_institutional"]["lambda_all_Apr_May"]
    rep = {}
    for k in ("E2", "E3"):
        rep[f"i_{k}"] = [slope0(pred[k], y, wN), lam_i[k]]
        rep[f"iii_{k}"] = [slope0(pred[k][inst], y[inst], inst_bal[inst]), lam_iii[k]]
    rep["ok"] = all(abs(a - b_) < 1e-9 * max(1.0, abs(b_)) for a, b_ in rep.values())
    chk["V2_lambda_AprMay_vs_p3_estimand"] = rep
    fold = PW["power_cost"]["noise_weighted"]["amplitudes_by_fold_Apr_May"]
    rep = {k: {"April": [slope0(pred[k][mo == 4], y[mo == 4], wN[mo == 4]), fold[k][0]],
               "May": [slope0(pred[k][mo == 5], y[mo == 5], wN[mo == 5]), fold[k][1]]} for k in fold}
    rep["ok"] = all(abs(v["April"][0] - v["April"][1]) < 1e-9 and abs(v["May"][0] - v["May"][1]) < 1e-9
                    for v in rep.values())
    chk["V2_fold_amplitudes_vs_p3_power"] = rep
    ne_rep = []
    for fo in PW["prefreeze_checks"]["C3_NE"]["primary"]["folds"]:
        tr = mo == fo["train_month"]
        cu = np.quantile(QV[tr], [0.2, 0.4, 0.6, 0.8])
        bb = bins(QV[tr], cu)
        mm = [float(np.sum(wN[tr][bb == k] * y[tr][bb == k]) / np.sum(wN[tr][bb == k])) for k in range(5)]
        ne_rep.append(float(max(np.max(np.abs(np.array(mm) - np.array(fo["bucket_means_bps"]))),
                                np.max(np.abs(cu - np.array(fo["cuts_Q_over_VD"])) / np.array(fo["cuts_Q_over_VD"])))))
    chk["NE_QV_fold_cuts_and_means_vs_p3_power_C3_max_diff"] = max(ne_rep)
    for c_ in [k for k, v in chk.items() if isinstance(v, dict) and "ok" in v]:
        assert chk[c_]["ok"], (c_, chk[c_])
    assert chk["wN_equals_table"] and chk["m_hl_recomputed_max_abs_diff"] < 1e-12
    assert chk["NE_QV_fold_cuts_and_means_vs_p3_power_C3_max_diff"] < 1e-9
    print("table", n, "rows; checks ok", round(time.time() - t_start), "s", flush=True)

    # ---- specs
    def balanced_w(sel):
        w = np.zeros(n)
        mi = np.unique(gm[sel], return_inverse=True)[1]
        Wm = np.bincount(mi, wN[sel])
        w[sel] = wN[sel] / Wm[mi] * wN[sel].sum() / len(Wm)
        return w
    SPECS = {"i": {"sel": np.ones(n, bool), "w": wN.copy(),
                   "label": "primary sample (51,188), w = 1/max(b, b_floor) (5.9's floored noise weights)",
                   "role": "secondary"},
             "iii": {"sel": inst.copy(), "w": balanced_w(inst),
                     "label": "estimand (iii): institutional v2 (5,944), account-balanced noise weights (5.33/5.36)",
                     "role": "primary"}}

    # ---- ITEM A: cuts (unweighted quantiles over the spec's April-May sample)
    vol60 = FR["ref_hl"]["vol60"] * np.exp(zhl[:, 1])          # = max(vol60, 1e-3) at t0 (5.16 state)
    gross5m = FR["ref_hl"]["gross5m"] * np.exp(zhl[:, 2])      # = max(gross5m, 1e-3)
    sig_s = np.sqrt(s2) * 1e4                                  # pre-start 60-min sigma_s, bp per sqrt(s)
    cuts = {}
    for sk, sp in SPECS.items():
        s = sp["sel"]
        cuts[sk] = {"duration_terciles_s": [float(v) for v in np.quantile(Tsec[s], [1 / 3, 2 / 3])],
                    "participation_edges": PART_EDGES,
                    "Q_over_VD_quintiles": [float(v) for v in np.quantile(QV[s], [0.2, 0.4, 0.6, 0.8])],
                    "participation_terciles": [float(v) for v in np.quantile(eta[s], [1 / 3, 2 / 3])],
                    "vol60_terciles_bp_per_sqrt_s": [float(v) for v in np.quantile(vol60[s], [1 / 3, 2 / 3])],
                    "depth5m_terciles_btc": [float(v) for v in np.quantile(dep5[s], [1 / 3, 2 / 3])],
                    "gross5m_terciles_btc": [float(v) for v in np.quantile(gross5m[s], [1 / 3, 2 / 3])],
                    "sigma_s_terciles_bp_per_sqrt_s": [float(v) for v in np.quantile(sig_s[s], [1 / 3, 2 / 3])],
                    "sigma_D_terciles": [float(v) for v in np.quantile(sig[s], [1 / 3, 2 / 3])],
                    "n": int(s.sum())}
    out["cuts"] = {"rule": "unweighted quantiles over the spec's April-May sample (numpy linear interpolation); bins "
                           "half-open [lo, hi), searchsorted side='right'; participation = Q / taker volume in "
                           "[t0, t_end] incl. own (table eta); vol60 / gross5m = ref_hl x exp(z_hl) (5.16 state at t0); "
                           "depth5m = table depth5m (5 one-minute books before t0); sigma_s = sqrt(s2) 1e4",
                   "duration_tercile_cuts_5_12_s": {sk: cuts[sk]["duration_terciles_s"] for sk in SPECS},
                   "by_spec": cuts,
                   "note": "each spec's results use its own cuts (resolution A-16; 5.12 names no sample). Out of "
                           "sample the cuts stay fixed at these values"}
    dimsS = {}
    for sk in SPECS:
        c = cuts[sk]
        dimsS[sk] = {"dur": (bins(Tsec, c["duration_terciles_s"]), 3), "part": (bins(eta, PART_EDGES), 5),
                     "size": (bins(QV, c["Q_over_VD_quintiles"]), 5)}
    d_i = dimsS["i"]
    tercs = {nm: bins(x, cuts["i"][ck]) for nm, x, ck in (("depth5m", dep5, "depth5m_terciles_btc"),
                                                          ("vol60", vol60, "vol60_terciles_bp_per_sqrt_s"),
                                                          ("gross5m", gross5m, "gross5m_terciles_btc"))}

    # ---- basic shapes: AL basis, E3 unit, E2 exponent family
    Theta = float(AL["Theta_BTC"])
    Tday = np.maximum(Tsec, 10.0) / 86400.0

    def xP(a=1.0):
        return 0.5 * sig * np.power(QV, a) * (Theta / V) ** 0.25 * 1e4

    def xT(beta=AL["beta_fixed"], vol_time=False):
        base_ = eta if vol_time else Q / (V * Tday)
        return sig * np.power(base_, beta) * 1e4
    al_rec = AL["gamma"] * xP() + AL["eta"] * xT()
    chk["AL_pub_reconstructed_max_rel_diff"] = float(np.max(np.abs(al_rec - pred["AL-pub"]) / np.abs(pred["AL-pub"])))
    assert chk["AL_pub_reconstructed_max_rel_diff"] < 1e-10
    U3 = pred["E3"] / (E3P["y_sim"] * m_hl)                    # level recursion per unit amplitude (k = sigma/sqrt(V))
    assert np.all(m_hl > 0) and np.all(np.isfinite(U3))
    lo_, hi_ = E3P["lo"], E3P["hi"]
    cB = np.array(E3P["coef"], float)
    v1chk = E3P["y_sim"] / FR["norm_hl"] * U3 * np.clip(1 + zhl @ cB, lo_, hi_)
    chk["E3_V1_reconstructed_max_rel_diff"] = float(np.max(np.abs(v1chk - pred["E3"]) / pred["E3"]))
    assert chk["E3_V1_reconstructed_max_rel_diff"] < 1e-10
    lvl_factor = IS.transient_level_factor(E3P["phi"], E3P["half_life_s"])
    chk["E3_transient_level_factor"] = {"value": lvl_factor, "y_e3_over_y_sim_frozen": E3P["y_e3"] / E3P["y_sim"],
                                        "ok": abs(lvl_factor - E3P["y_e3"] / E3P["y_sim"]) < 1e-3}

    def e2x(delta):
        return sig * np.power(QV, delta) * 1e4 / (1.0 + delta)
    assert np.allclose(e2x(0.5) * E2_Y, pred["E2"], rtol=1e-12)

    # ---- raw April-May 5-minute buckets for the E3 norm (T20 rule); reproduce the frozen references and norm
    stb, Xb, ref_re, rawinfo = bucket_states(fills, books, IS, day_sigma)
    refF = FR["ref_hl"]
    zb = IS.state_z(stb, np.arange(len(Xb)), refF)

    def norm_of(c):
        return float(np.sum(np.clip(1.0 + zb @ np.asarray(c, float), lo_, hi_) * Xb) / np.sum(Xb))
    chk["raw_buckets"] = rawinfo
    chk["ref_hl_recomputed_max_rel_diff"] = float(max(
        [abs(ref_re[k] - refF[k]) / abs(refF[k]) for k in ("depth5m", "vol60", "gross5m")] +
        [abs(a - b_) / abs(b_) for a, b_ in zip(ref_re["tod"], refF["tod"])]))
    chk["norm_hl_recomputed"] = {"value": norm_of(cB), "frozen": FR["norm_hl"],
                                 "ok": abs(norm_of(cB) - FR["norm_hl"]) < 1e-12 * FR["norm_hl"] * 10}
    assert chk["ref_hl_recomputed_max_rel_diff"] < 1e-12 and chk["norm_hl_recomputed"]["ok"], chk
    print("raw buckets ok", round(time.time() - t_start), "s", flush=True)

    # ======================================================================== fitting machinery (per spec)
    def fit_amp(train, w):
        return {k: slope0(pred[k][train], y[train], w[train]) for k in SHAPES}

    def fit_al(train, w, vol_time=False, beta=AL["beta_fixed"], alpha=1.0):
        X = np.c_[xP(alpha), xT(beta, vol_time)]
        cf = wls(X[train], y[train], w[train])
        res = {"gamma": float(cf[0]), "eta": float(cf[1]), "alpha": alpha, "beta": beta}
        if np.any(cf < 0):                                     # non-negative sensitivity (2 parameters: exact)
            best = None
            for j in range(2):
                sl = max(slope0(X[train, j], y[train], w[train]), 0.0)
                sse = float(np.sum(w[train] * (y[train] - sl * X[train, j]) ** 2))
                if best is None or sse < best[0]:
                    best = (sse, j, sl)
            res["nonnegative_fit"] = {"gamma": best[2] if best[1] == 0 else 0.0,
                                      "eta": best[2] if best[1] == 1 else 0.0}
        return res

    def pred_al(p, vol_time=False):
        return p["gamma"] * xP(p.get("alpha", 1.0)) + p["eta"] * xT(p.get("beta", AL["beta_fixed"]), vol_time)

    def fit_al_free(train, w, vol_time=False):
        """(gamma, eta) at every (alpha, beta) of F2's AL grid; the pair with the smallest weighted SSE."""
        ww, yy = w[train], y[train]
        XP = np.stack([xP(a)[train] for a in GRID_AL])
        XT = np.stack([xT(bb, vol_time)[train] for bb in GRID_AL])
        nP = np.sqrt((XP ** 2) @ ww)
        nT = np.sqrt((XT ** 2) @ ww)
        bP = (XP @ (ww * yy)) / nP
        bT = (XT @ (ww * yy)) / nT
        R = ((XP * ww) @ XT.T) / np.outer(nP, nT)
        expl = (bP[:, None] ** 2 + bT[None, :] ** 2 - 2 * R * bP[:, None] * bT[None, :]) / np.maximum(1 - R ** 2, 1e-12)
        ia, ib = np.unravel_index(np.argmax(expl), expl.shape)
        p = fit_al(train, w, vol_time, beta=float(GRID_AL[ib]), alpha=float(GRID_AL[ia]))
        p["on_grid_edge"] = bool(ia in (0, len(GRID_AL) - 1) or ib in (0, len(GRID_AL) - 1))
        p["grid"] = [0.20, 1.50, 0.01]
        p["collinearity_r_at_optimum"] = float(R[ia, ib])
        return p

    def fit_e2v3(train, w, grid=GRID_E2):
        ww, yy = w[train], y[train]
        best, prof = None, {}
        for dlt in grid:
            x = e2x(dlt)[train]
            yv = slope0(x, yy, ww)
            sse = float(np.sum(ww * (yy - yv * x) ** 2))
            prof[f"{dlt:.2f}"] = sse / len(yy)
            if best is None or sse < best[2]:
                best = (float(dlt), yv, sse)
        dlt, yv, sse = best
        return {"delta": dlt, "y": yv, "Y_sq_form": yv / (1 + dlt), "mean_wloss": sse / len(yy),
                "mean_wloss_at_delta_0.5": prof.get("0.50"), "negative_amplitude": bool(yv < 0),
                "on_grid_edge": bool(dlt in (float(grid[0]), float(grid[-1]))),
                "grid": [float(grid[0]), float(grid[-1]), 0.01], "mean_wloss_profile": prof}

    def fit_e3v3(train, w):
        ww, yy, UU, ZZ = w[train], y[train], U3[train], zhl[train]
        syy = float(np.sum(ww * yy * yy))

        def prof(c):
            gg = UU * np.clip(1.0 + ZZ @ c, lo_, hi_)
            den = float(np.sum(ww * gg * gg))
            if den <= 0:
                return syy
            return syy - float(np.sum(ww * yy * gg)) ** 2 / den

        def amp_of(c):
            gg = UU * np.clip(1.0 + ZZ @ c, lo_, hi_)
            return float(np.sum(ww * yy * gg) / np.sum(ww * gg * gg))
        starts = {"bybit_coef": cB.copy(), "zero": np.zeros(4)}
        bl = wls(np.c_[UU, UU[:, None] * ZZ], yy, ww)          # unclipped: y ~ U (A + z.(A c))
        if abs(bl[0]) > 1e-9:
            starts["unclipped_linear"] = bl[1:] / bl[0]
        c = cB.copy()                                           # regime iteration (clip regimes fixed per step)
        best_it = (prof(c), c.copy())
        for _ in range(60):
            s_ = 1.0 + ZZ @ c
            L_, H_ = s_ <= lo_, s_ >= hi_
            M_ = ~(L_ | H_)
            X = np.c_[UU * (lo_ * L_ + hi_ * H_ + M_), UU[:, None] * ZZ * M_[:, None]]
            th = wls(X, yy, ww)
            if abs(th[0]) < 1e-12:
                break
            c_new = th[1:] / th[0]
            f_new = prof(c_new)
            if f_new < best_it[0]:
                best_it = (f_new, c_new.copy())
            if np.allclose(c_new, c, rtol=0, atol=1e-12):
                break
            c = c_new
        starts["regime_iteration"] = best_it[1]
        rs = np.random.default_rng(SEED_STARTS)                 # the same 8 random starts for every fit
        for j in range(8):
            starts[f"random_{j}"] = cB + rs.normal(0.0, 0.5, 4)
        runs = {}
        for nm, c0 in starts.items():
            x_, f_, ne_ = nelder_mead(prof, c0)
            x_, f_, ne2 = nelder_mead(prof, x_, step=0.01)      # restart from the optimum
            runs[nm] = {"start": [float(v) for v in c0], "coef": [float(v) for v in x_], "sse": f_, "evals": ne_ + ne2}
        bn = min(runs, key=lambda k: runs[k]["sse"])
        cbest = np.array(runs[bn]["coef"])
        A = amp_of(cbest)
        nrm = norm_of(cbest)
        s_ = 1.0 + ZZ @ cbest
        atb = (s_ <= lo_) | (s_ >= hi_)
        near = sorted(runs.values(), key=lambda r: r["sse"])
        # does a finite minimiser exist? loss along the ray k * c_best (k = 1 is the fit)
        sp = {f"{k:g}": prof(k * cbest) / len(yy) for k in (0.25, 0.5, 1.0, 2.0, 4.0, 16.0, 64.0, 256.0, 1e3, 1e4)}
        # EXPLORATORY alternative with a closed form: the unclipped linear multiplier, y ~ A U (1 + z.c), WLS
        cu = bl[1:] / bl[0] if abs(bl[0]) > 1e-9 else np.full(4, np.nan)
        mu = 1.0 + ZZ @ cu
        mub = 1.0 + zb @ cu
        unc = {"A_effective": float(bl[0]), "coef": [float(v) for v in cu],
               "norm_unclipped": float(np.sum(mub * Xb) / np.sum(Xb)),
               "y_sim": float(bl[0] * np.sum(mub * Xb) / np.sum(Xb)),
               "mean_wloss_unclipped": float(np.sum(ww * (yy - bl[0] * UU * mu) ** 2) / len(yy)),
               "share_multiplier_outside_clip": float(np.mean((mu < lo_) | (mu > hi_))),
               "share_multiplier_negative": float(np.mean(mu < 0))}
        return {"coef": [float(v) for v in cbest], "A_effective_ysim_over_norm": A, "norm": nrm,
                "scale_profile_mean_wloss_along_k_times_coef": sp,
                "status": "best of 12 local starts, NOT the minimiser; weakly identified, do not interpret the coefficients",
                "stationary_along_own_ray": bool(all(sp["1"] <= v + 1e-12 for v in sp.values())),
                "review_point": {"coef": REVIEW_C, "sse": prof(np.array(REVIEW_C)),
                                 "lower_loss_than_fit": bool(prof(np.array(REVIEW_C)) < runs[bn]["sse"])},
                "random_starts": {"seed": SEED_STARTS, "n": 8, "centre": "bybit_coef", "normal_sd": 0.5},
                "unclipped_linear_EXPLORATORY": unc,
                "y_sim": A * nrm, "y_e3": A * nrm * lvl_factor, "best_start": bn,
                "sse_v3": runs[bn]["sse"], "sse_v2_bybit_coef": prof(cB),
                "mean_wloss_v3": runs[bn]["sse"] / len(yy), "mean_wloss_v2_bybit_coef": prof(cB) / len(yy),
                "flags": {"negative_amplitude": bool(A < 0), "clip_saturated_over_90pct": bool(atb.mean() > 0.9),
                          "max_abs_coef_over_10": bool(np.max(np.abs(cbest)) > 10),
                          "second_best_run_sse_gap": float(near[1]["sse"] - near[0]["sse"]),
                          "max_coef_spread_runs_within_1_sse": float(max(
                              np.max(np.abs(np.array(r["coef"]) - cbest)) for r in near if r["sse"] - near[0]["sse"] < 1.0))},
                "share_at_clip_bounds_train": float(np.mean(atb)),
                "weight_share_at_clip_bounds_train": float(np.sum(ww * atb) / np.sum(ww)),
                "share_at_clip_bounds_train_bybit_coef": float(np.mean(((1 + ZZ @ cB) <= lo_) | ((1 + ZZ @ cB) >= hi_))),
                "nelder_mead_runs": runs, "clip": [lo_, hi_], "phi": E3P["phi"], "half_life_s": E3P["half_life_s"]}

    def pred_e3v3(p):
        return p["A_effective_ysim_over_norm"] * U3 * np.clip(1.0 + zhl @ np.array(p["coef"]), lo_, hi_)

    def mean_table(dims, levels, train, w):
        return cell_table(dims, levels, train, w, lambda m: float(np.sum(w[m] * y[m]) / np.sum(w[m])))

    LV = {"NE_QV": [("size",)],                                # no fallback, as p3_calib / p3_estimand
          "NE_DP": [("dur", "part"), ("dur",), ()],
          "flexNE": [("dur", "part", "size"), ("dur", "size"), ("size",), ()]}

    def pred_mean(tab, dims, levels, rows=None):
        rows = np.ones(n, bool) if rows is None else rows
        idx, v = lookup(tab, dims, levels[0], rows)
        p = np.full(n, np.nan)
        p[idx] = v
        return p

    # ======================================================================== ITEMS B, E, F per spec
    v2, alc, v3, nef, xfit = {}, {}, {}, {}, {}
    for sk, sp in SPECS.items():
        sel, w = sp["sel"], sp["w"]
        dims = dimsS[sk]
        folds = {"AprMay": sel, "Apr": sel & (mo == 4), "May": sel & (mo == 5)}
        # B: V2 scalars and SQ-cal
        v2[sk] = {f: fit_amp(m, w) for f, m in folds.items()}
        v2[sk]["SQ_cal_Y"] = {f: (2 / 3) * E2_Y * v2[sk][f]["E2"] for f in folds}
        # B: NE fits (both definitions) on April-May (frozen) and by month
        nef[sk] = {}
        for nm in ("NE_QV", "NE_DP"):
            nef[sk][nm] = {f: table_json(mean_table(dims, LV[nm], m, w), LV[nm][0]) for f, m in folds.items()}
        # E: AL-cal
        alc[sk] = {"clock_time_published_exponents": {f: fit_al(m, w) for f, m in folds.items()},
                   "volume_time_published_exponents_secondary": {f: fit_al(m, w, vol_time=True) for f, m in folds.items()},
                   "clock_time_free_exponents_EXPLORATORY": fit_al_free(sel, w),
                   "volume_time_free_exponents_EXPLORATORY": fit_al_free(sel, w, vol_time=True),
                   "clock_floor_sensitivity_EXPLORATORY": {}}
        for fl_ in (1.0, 10.0, 60.0):
            xt_ = sig * np.power(Q / (V * np.maximum(Tsec, fl_) / 86400.0), AL["beta_fixed"]) * 1e4
            cf_ = wls(np.c_[xP(1.0), xt_][sel], y[sel], w[sel])
            alc[sk]["clock_floor_sensitivity_EXPLORATORY"][f"{fl_:g}s"] = {
                "gamma": float(cf_[0]), "eta": float(cf_[1]), "share_of_rows_below_floor": float(np.mean(Tsec[sel] < fl_))}
        a10, aref = alc[sk]["clock_floor_sensitivity_EXPLORATORY"]["10s"], fit_al(sel, w)
        assert abs(a10["gamma"] - aref["gamma"]) < 1e-9 and abs(a10["eta"] - aref["eta"]) < 1e-12
        # F: V3
        e2f = {f: fit_e2v3(m, w) for f, m in folds.items()}
        e2f["AprMay_wide_grid_EXPLORATORY"] = fit_e2v3(sel, w, GRID_E2_WIDE)     # reported always
        e3f = {f: fit_e3v3(m, w) for f, m in folds.items()}
        v3[sk] = {"E2": e2f, "E3": e3f}
        print("spec", sk, "fits done", round(time.time() - t_start), "s", flush=True)
        # cross-fit (April <-> May) mean losses: calibration check of every fitted model (EXPLORATORY)
        L_ = {}
        for a_, b_ in ((4, 5), (5, 4)):
            tr, te = sel & (mo == a_), sel & (mo == b_)
            P_ = {"E0": np.zeros(n)}
            am = fit_amp(tr, w)
            for k in ("E2", "E3", "AL-pub", "P-weak", "P-strong"):
                P_[f"{k}_V2"] = am[k] * pred[k]
            P_["AL-cal"] = pred_al(fit_al(tr, w))
            P_["AL-cal_volume_time"] = pred_al(fit_al(tr, w, vol_time=True), vol_time=True)
            e2p = fit_e2v3(tr, w)
            P_["E2_V3"] = e2p["y"] * e2x(e2p["delta"])
            P_["E3_V3"] = pred_e3v3(fit_e3v3(tr, w))
            for nm in ("NE_QV", "NE_DP", "flexNE"):
                P_[nm] = pred_mean(mean_table(dims, LV[nm], tr, w), dims, LV[nm])
            for k, p in P_.items():
                L_.setdefault(k, 0.0)
                L_[k] += float(np.sum(w[te] * (y[te] - p[te]) ** 2))
        ntot = int(sel.sum())
        xfit[sk] = {"mean_wloss_crossfit": {k: v / ntot for k, v in L_.items()},
                    "gain_over_E0": {k: (L_["E0"] - v) / ntot for k, v in L_.items()},
                    "note": "April -> May and May -> April test folds pooled; mean over rows of w (y - yhat)^2 "
                            "(p3_calib.py convention); a calibration check, not a frozen input"}
    # NE_QV's estimator (training-month cuts, no fallback) reproduces p3_estimand's P-3 differential under both specs
    rep = {}
    for sk, ek in (("i", "i_current"), ("iii", "iii_account_balanced_institutional")):
        sel, w, dd = SPECS[sk]["sel"], SPECS[sk]["w"], 0.0
        for a_, b_ in ((4, 5), (5, 4)):
            tr, te = sel & (mo == a_), sel & (mo == b_)
            dm = {"size": (bins(QV, np.quantile(QV[tr], [0.2, 0.4, 0.6, 0.8])), 5)}
            pn = pred_mean(mean_table(dm, LV["NE_QV"], tr, w), dm, LV["NE_QV"])
            pe = slope0(pred["E2"][tr], y[tr], w[tr]) * pred["E2"]
            dd += float(np.sum(w[te] * ((y[te] - pn[te]) ** 2 - (y[te] - pe[te]) ** 2)))
        rep[sk] = [dd / int(sel.sum()), float(ES[ek]["comparisons"]["P-3 E2 vs NE"]["theta"])]
    rep["ok"] = all(abs(a - b_) < 1e-9 for a, b_ in rep.values())
    chk["NE_QV_P3_differential_vs_p3_estimand"] = rep
    assert rep["ok"], rep
    xf_ref = PW["power_cost"]["noise_weighted"]["mean_loss_crossfit"]
    rep = {k: [xfit["i"]["mean_wloss_crossfit"]["E0" if k == "E0" else f"{k}_V2"], xf_ref[k]]
           for k in ("E0", "E2", "E3", "AL-pub", "P-weak", "P-strong")}
    rep["ok"] = all(abs(a - b_) < 1e-9 * b_ for a, b_ in rep.values())
    chk["crossfit_losses_vs_p3_power"] = rep
    assert rep["ok"], rep
    # leave-the-largest-cluster-out fits under spec i (cluster weight is concentrated; 5.32 C2)
    Wg =np.bincount(np.unique(gcl, return_inverse=True)[1], wN)
    big = np.unique(gcl)[np.argmax(Wg)]
    s_wo = gcl != big
    loo = {"largest_cluster_weight_share": float(Wg.max() / Wg.sum()), "n_without": int(s_wo.sum()),
           "V2": fit_amp(s_wo, wN), "AL_cal_clock": fit_al(s_wo, wN), "AL_cal_volume": fit_al(s_wo, wN, vol_time=True),
           "E2_V3": {k: v for k, v in fit_e2v3(s_wo, wN).items() if k != "mean_wloss_profile"},
           "E3_V3": {k: v for k, v in fit_e3v3(s_wo, wN).items() if k != "nelder_mead_runs"}}
    # reproduction checks on the fits
    assert abs(v2["iii"]["AprMay"]["E2"] - lam_iii["E2"]) < 1e-9 and abs(v2["i"]["AprMay"]["E3"] - lam_i["E3"]) < 1e-9
    e2a = v3["i"]["E2"]["AprMay"]["mean_wloss_profile"]
    x05 = e2x(0.5)
    chk["E2_V3_at_delta_0.5_equals_1.396_x_lambda"] = {
        "y_at_0.5": slope0(x05, y, wN), "1.396_lambda": E2_Y * lam_i["E2"],
        "ok": abs(slope0(x05, y, wN) - E2_Y * lam_i["E2"]) < 1e-9, "profile_has_0.50": "0.50" in e2a}
    A_v2 = slope0(U3 * np.clip(1 + zhl @ cB, lo_, hi_), y, wN)
    chk["E3_V3_machinery_at_bybit_coef_equals_V2"] = {
        "A_at_bybit_coef": A_v2, "lambda_E3_x_ysim_over_norm": lam_i["E3"] * E3P["y_sim"] / FR["norm_hl"],
        "ok": abs(A_v2 - lam_i["E3"] * E3P["y_sim"] / FR["norm_hl"]) < 1e-9}
    for c_ in ("E2_V3_at_delta_0.5_equals_1.396_x_lambda", "E3_V3_machinery_at_bybit_coef_equals_V2"):
        assert chk[c_]["ok"], (c_, chk[c_])

    out["V2_scalars_5_8"] = {
        "definition": "lambda_k = sum w x_k y / sum w x_k^2 (WLS through the origin), x_k the model's V1 prediction "
                      "(table pred_*), spec weights; AprMay = the 5.12 'V2 scalars'; Apr / May = fold values",
        "existing": "E2 and E3 under specs i and iii already in results/sim/p3_estimand.json lambda_all_Apr_May "
                    "(reproduced); the other shapes' full-period scalars were missing (only fold values in "
                    "p3_power.json amplitudes_by_fold_Apr_May, reproduced)",
        "by_spec": v2, "note_E3_bybitref": "V0 shape + scalar, reported for reference only (not a V2 model)"}
    out["SQ_cal"] = {"definition": "Y sigma_D sqrt(Q/V_D) with Y = (2/3) 1.396 lambda_E2 (identical predictor to E2 "
                                   "under V2, 5.9)", "Y": {sk: v2[sk]["SQ_cal_Y"] for sk in SPECS}}
    out["NE_fits"] = {
        "definitions": {"NE_QV": "weighted mean y per Q/V_D quintile, no fallback (the estimator of p3_calib.py / "
                                 "p3_estimand.py, reproduced under both specs; here with April-May cuts). Cells with "
                                 "Kish n < 100 have meets_rule = false: noisy, not pooled",
                        "NE_DP": "weighted mean y per duration tercile x participation bucket (as written in 5.7); "
                                 "fallback Kish n < 100 -> pool over participation -> all (EXPLORATORY: 5.7 gives no "
                                 "fallback; the 5.19 rule is borrowed)"},
        "conflict": "5.7 defines NE by duration x participation; the calibration code and 5.32 C3 use Q/V_D "
                    "quintiles. Resolution A-16: NE_QV is used, NE_DP is reported beside it",
        "weights": "spec weights (same y, weights and population as the loss, 5.32 C3)",
        "by_spec": nef}
    out["AL_cal_5_24"] = {
        "form": "yhat = gamma * [0.5 sigma (Q/V)^alpha (Theta/V)^0.25 1e4] + eta * [sigma (Q / (V T))^beta 1e4]; "
                "published alpha = 1, beta = 0.6, Theta = 2.1e7 BTC; clock time T = max(T_sec, 10) / 86400 days "
                "(AL-pub in p3_calib.py, reproduced); volume time: Q / (V_D T_v) = Q / V_exec = participation eta; "
                "AL-pub = gamma 0.314, eta 0.142. The 10-s floor on clock time is p3_calib.py's; 5.24 does not mention it "
                "and the fit is sensitive to it (clock_floor_sensitivity)",
        "fit": "WLS without intercept on y (half spread netted, fees excluded: 5.24 consistent cost treatment), spec "
               "weights (5.9 primary loss for spec i)",
        "by_spec": alc,
        "free_exponents_note": "EXPLORATORY: sec. 3 asks for a 'separately free' variant but 5.24 does not say which "
                               "exponents; both alpha and beta are freed on F2's AL grid"}
    out["V3_5_8"] = {
        "E2": "yhat = y sigma (Q/V)^delta 1e4 / (1 + delta); y in the integrated-charge convention of E2's 1.396 "
              "(Y_sq_form = y / (1 + delta) is the SQ-cal-d convention of F2); delta on F2's grid 0.20-1.00",
        "E3": "yhat = A U clip(1 + z.c, 0.75, 1.35); norm(c) by the T20 rule on April-May 5-min buckets; y_sim = A norm; "
              "y_e3 = y_sim x transient_level_factor (Bybit y_e3 = 1.3295, y_sim = 1.4775); z relative to the frozen "
              "HL reference (V1); transient share 0.14 and half-life 60 s from Bybit. Minimised by Nelder-Mead from 12 "
              "starts (Bybit coef, zero, unclipped WLS, clip-regime iteration, 8 seeded random starts); flags, the loss "
              "along k x coef and the spread of near-optimal runs are diagnostics. The stored fit is the best local run, "
              "not the minimiser: under spec i a lower loss exists with 99.8% of rows at a clip bound. The "
              "unclipped linear multiplier fit is an EXPLORATORY closed-form alternative",
        "loss": "the primary loss in bp (spec weights); identical to normalised units cost / (sigma_D 1e4) with "
                "weights w (sigma_D 1e4)^2",
        "by_spec": v3, "leave_largest_cluster_out_spec_i": loo}
    out["crossfit_check_EXPLORATORY"] = xfit
    out["exploratory_items"] += ["AL-cal free exponents", "NE_DP fallback",
                                 "cross-fit check", "leave-largest-cluster-out fits"]

    # ======================================================================== ITEM C: 5.19 conformal
    conf = {}
    for sk, sp in SPECS.items():
        sel, w = sp["sel"], sp["w"]
        dims = dimsS[sk]
        apr, may = sel & (mo == 4), sel & (mo == 5)
        am_apr = fit_amp(apr, w)
        al_apr = fit_al(apr, w)
        yh = {"E0": np.zeros(n)}
        for k in AMP_MODELS:
            yh[k] = am_apr[k] * pred[k]
        yh["AL-cal"] = pred_al(al_apr)
        for nm in ("NE_QV", "NE_DP"):
            yh[nm] = pred_mean(mean_table(dims, LV[nm], apr, w), dims, LV[nm])
        fit_info = {k: {"amplitude_April": am_apr[k], "V2_scalar_AprMay": v2[sk]["AprMay"][k]} for k in AMP_MODELS}
        fit_info["AL-cal"] = {"April_fit": al_apr, "AprMay_fit": alc[sk]["clock_time_published_exponents"]["AprMay"]}
        variants = {"weighted": w} if sk == "iii" else {"weighted": w, "unweighted_sensitivity": np.ones(n)}
        conf[sk] = {}
        for vn, wq_ in variants.items():
            res = {}
            for model, yhat in yh.items():
                assert np.all(np.isfinite(yhat[sel])), model
                u = (y - yhat) / np.sqrt(b)
                lv = [("dur", "part"), ("dur",), ()]

                def build(train):
                    cen = cell_table(dims, lv, train, wq_, lambda m: wq(u[m], wq_[m], TAU_C))
                    tl = cell_table(dims, lv, train, wq_, lambda m: wq(u[m], wq_[m], TAU_T + TAU_X), MIN_KISH, MIN_TAIL_N)
                    return cen, tl

                def cover(cen, tl, rows):
                    i1, qc = lookup(cen, dims, lv[0], rows)
                    _, qt = lookup(tl, dims, lv[0], rows)
                    yy, yy_h, sb = y[i1], yhat[i1], np.sqrt(b[i1])
                    ww_ = wq_[i1]
                    lo80, hi80 = yy_h + qc[:, 0] * sb, yy_h + qc[:, 1] * sb
                    c80 = (yy >= lo80) & (yy <= hi80)
                    c95, c99 = yy <= yy_h + qt[:, 0] * sb, yy <= yy_h + qt[:, 1] * sb
                    wm = lambda v: float(np.sum(ww_ * v) / np.sum(ww_))   # noqa: E731
                    return {"n": int(len(i1)), "cov80_weighted": wm(c80), "cov80_unweighted": float(np.mean(c80)),
                            "below_q10_weighted": wm(yy < lo80), "above_q90_weighted": wm(yy > hi80),
                            "cov_upper95_weighted": wm(c95), "cov_upper95_unweighted": float(np.mean(c95)),
                            "cov_upper99_weighted": wm(c99), "cov_upper99_unweighted": float(np.mean(c99)),
                            "mean_width80_bp_weighted": wm(hi80 - lo80), "median_width80_bp": float(np.median(hi80 - lo80))}
                cen, tl = build(may)
                # within-May split by day parity (quantiles from one half, coverage on the other)
                par = (day % 2)
                halves = []
                for pr in (0, 1):
                    c_h, t_h = build(may & (par == pr))
                    halves.append(cover(c_h, t_h, may & (par != pr)))
                tot = sum(h_["n"] for h_ in halves)
                split = {k: sum(h_[k] * h_["n"] for h_ in halves) / tot for k in halves[0] if k != "n"}
                split["n"] = tot
                split["note"] = "row-weighted average of the two halves' coverages"
                res[model] = {"cells_central": table_json(cen, lv[0], ["q10", "q90"]),
                              "cells_tail": table_json(tl, lv[0], [f"q{t:g}" for t in TAU_T + TAU_X]),
                              "check_May_in_sample": cover(cen, tl, may),
                              "check_April_out_of_sample_quantiles": cover(cen, tl, apr),
                              "check_May_split_by_day_parity": split}
                for cell in res[model]["cells_tail"]:
                    cell["flagged_pooled_tail"] = cell["level"] > 0
            conf[sk][vn] = res
        conf[sk]["fits_April"] = fit_info
        print("conformal", sk, "done", round(time.time() - t_start), "s", flush=True)
    out["conformal_5_19"] = {
        "rule": "u = (y - yhat)/sqrt(b); yhat with the model fitted on April (amplitude, AL-cal coefficients, NE cell "
                "means); quantiles of u on May per duration tercile x participation bucket (spec cuts); central "
                "tau 0.10 / 0.90: cell if Kish n >= 100, else pooled over participation (same duration tercile) if "
                "Kish n >= 100, else all May; tail tau (frozen 0.95, 0.99; EXPLORATORY 0.005, 0.01, 0.025, 0.05, "
                "0.975, 0.995): cell if >= 1,000 May metaorders and Kish n >= 100, else participation-pooled under the "
                "same rule, else all May (flagged_pooled_tail); F2's weighted quantile (no interpolation); interval "
                "= yhat + q_tau sqrt(b)",
        "which_amplitude_out_of_sample": "the APRIL fit (fits_April), not the April-May V2 scalar: 5.19 fits the "
                                         "amplitude on April and takes the quantiles of u on May (split conformal); the "
                                         "interval for a new metaorder is yhat_April + q_tau sqrt(b), and only that pairing "
                                         "has May as an out-of-sample calibration set. 'Frozen at 5.12' freezes both",
        "models": "E0; E2 (= SQ-cal = SQ-pub under V2; = E2-taker = E2-noext for all-taker hidden metaorders); E3; "
                  "AL-pub (V2 scalar); P-weak; P-strong; AL-cal; NE_QV; NE_DP",
        "levels": "level 0 = cell, 1 = pooled over participation, 2 = all May",
        "by_spec": conf}
    out["exploratory_items"] += ["5.19 tail levels beyond 0.95 / 0.99", "5.19 calibration checks",
                                 "5.19 unweighted sensitivity", "5.19 tail rule also requires Kish n >= 100"]

    # ======================================================================== ITEM D: 5.20
    f20 = {}
    for sk, sp in SPECS.items():
        sel, w = sp["sel"], sp["w"]
        dims = dimsS[sk]
        apr, may = sel & (mo == 4), sel & (mo == 5)
        tab_apr = mean_table(dims, LV["flexNE"], apr, w)
        tab_all = mean_table(dims, LV["flexNE"], sel, w)
        p_flex = pred_mean(tab_apr, dims, LV["flexNE"])
        am = fit_amp(apr, w)
        chk_l = {"flexNE_April": mean_wloss(y[may], p_flex[may], w[may]),
                 "NE_QV_April": mean_wloss(y[may], pred_mean(mean_table(dims, LV["NE_QV"], apr, w), dims,
                                                              LV["NE_QV"])[may], w[may]),
                 "NE_DP_April": mean_wloss(y[may], pred_mean(mean_table(dims, LV["NE_DP"], apr, w), dims,
                                                              LV["NE_DP"])[may], w[may]),
                 "E2_V2_April_amplitude": mean_wloss(y[may], am["E2"] * pred["E2"][may], w[may]),
                 "E0": mean_wloss(y[may], np.zeros(int(may.sum())), w[may])}
        lv_counts = {}
        for nm, tb in (("April", tab_apr), ("AprMay", tab_all)):
            lv_counts[nm] = {str(L): int(sum(1 for v in tb.values() if v["level"] == L)) for L in range(4)}
        f20[sk] = {"cells_fitted_April_calibration_check": table_json(tab_apr, LV["flexNE"][0]),
                   "cells_fitted_AprMay_for_out_of_sample_use": table_json(tab_all, LV["flexNE"][0]),
                   "fallback_level_counts": lv_counts,
                   "May_mean_wloss_check": chk_l,
                   "levels": "0 = cell, 1 = pooled over participation, 2 = pooled over participation and duration "
                             "(size kept), 3 = all"}
    # regressions (spec i): calibration check on May and the E0 background check on April-May
    am_i = fit_amp(mo == 4, wN)
    pimp = am_i["E2"] * pred["E2"]                               # predicted impact: E2 under V2, April amplitude
    names = ["const", "pred_impact_E2_V2_bp", "Q_over_VD", "participation", "duration_s", "sigma_D",
             "depth5m_T2", "depth5m_T3", "vol60_T2", "vol60_T3", "gross5m_T2", "gross5m_T3"]
    X20 = np.column_stack([np.ones(n), pimp, QV, eta, Tsec, sig] +
                          [(tercs[s_] == k).astype(float) for s_ in ("depth5m", "vol60", "gross5m") for k in (1, 2)])
    assert X20.shape == (n, len(names))
    p_flex_i = pred_mean(mean_table(d_i, LV["flexNE"], mo == 4, wN), d_i, LV["flexNE"])
    may_i = mo == 5
    w_b2 = 1.0 / b ** 2
    w_b2f = 1.0 / np.maximum(b, FR["b_floor"]) ** 2
    reg = {"design": names, "weights": "1/b^2 (5.20); floored 1/max(b, b_floor)^2 as a sensitivity",
           "clustering": "two-way: coordinated-account clusters x UTC days (CGM; max rule per coefficient)",
           "covariates": "levels as listed; state terciles = depth5m / vol60 / gross5m at t0 with spec-i cuts (T1 the "
                         "reference); predicted impact = E2 under V2 with the April amplitude in every regression"}
    r_e2 = y - pimp
    r_fx = y - p_flex_i
    reg["May_r_E2_V2_April"] = cgm(X20[may_i], r_e2[may_i] ** 2 - b[may_i], w_b2[may_i], gcl[may_i], day[may_i], names)
    reg["May_r_flexNE_April"] = cgm(X20[may_i], r_fx[may_i] ** 2 - b[may_i], w_b2[may_i], gcl[may_i], day[may_i], names)
    reg["background_E0_AprMay"] = cgm(X20, y ** 2 - b, w_b2, gcl, day, names)
    reg["background_E0_May"] = cgm(X20[may_i], y[may_i] ** 2 - b[may_i], w_b2[may_i], gcl[may_i], day[may_i], names)
    reg["background_E0_AprMay_floored_weights"] = cgm(X20, y ** 2 - b, w_b2f, gcl, day, names)
    # smallest-quintile background statistic (intercept-only WLS 1/b^2 of y^2 - b) by Q/V_D quintile, April-May
    qb = {}
    sz_i = d_i["size"][0]
    for k in range(5):
        m = sz_i == k
        om = w_b2[m] / np.mean(w_b2[m])
        dd = om * (y[m] ** 2 - b[m])
        tw = EST.TwoWay(gcl[m], day[m], om)
        th = tw.theta(dd)
        se3 = math.sqrt(tw.cv3(dd)["2W"])
        qb[str(k)] = {"n": int(m.sum()), "wls_mean_y2_minus_b_bp2": th, "se_cv3_2w": se3,
                      "ratio_sum_y2_over_sum_b_unweighted": float(np.sum(y[m] ** 2) / np.sum(b[m])),
                      "ratio_wls_y2_over_b": float(np.sum(w_b2[m] * y[m] ** 2) / np.sum(w_b2[m] * b[m])),
                      "median_b_bp2": float(np.median(b[m])),
                      "mean_u2_E0_unweighted": float(np.mean(y[m] ** 2 / b[m])),
                      "mean_u2_E0_weighted_wN": float(np.sum(wN[m] * y[m] ** 2 / b[m]) / np.sum(wN[m])),
                      "median_u2_E0": float(np.median(y[m] ** 2 / b[m])),
                      "median_u2_reference_chi2_1": 0.45493642311957283,
                      "share_abs_u_le_1.2816_E0": float(np.mean(np.abs(y[m]) <= 1.2815515655446004 * np.sqrt(b[m]))),
                      "mean_E2_V2_pred_bp": float(np.mean(pimp[m]))}
    out["flexible_mean_5_20"] = {
        "cells": "duration tercile (3) x participation bucket (5) x Q/V_D quintile (5), spec cuts; spec-weighted means "
                 "of y; fallback (EXPLORATORY): Kish n < 100 -> pool over participation -> pool over duration (size "
                 "kept) -> all",
        "use": "the April fit is the 5.20 calibration check (scored on May); the April-May fit is the version to apply "
               "out of sample (EXPLORATORY choice: the text names only the April -> May check)",
        "by_spec": f20,
        "regressions_spec_i_EXPLORATORY_reference": reg,
        "background_check_by_Q_over_VD_quintile_AprMay": qb,
        "background_check_note": "5.20: b is calibrated where impact is negligible if y^2 - b is ~0 in the smallest "
                                 "Q/V_D quintile (key '0'); SE = two-way CV3 jackknife (p3_estimand.TwoWay)"}
    out["exploratory_items"] += ["5.20 flexible-mean fallback", "5.20 April-May fit for out-of-sample use",
                                 "5.20 regressions on April-May (reference values)"]
    out["reproduction_checks"] = chk
    out["pointers_existing_5_12_items"] = {
        "exclusion_lists": "frozen_inputs.json mm_masters (1,358) and the vault rule; p3_power.json exclusion_lists",
        "mapping_coverage": "p3_power.json mapping (91.7% taker / 95.0% two-sided)",
        "duration_tercile_cuts": "MISSING before this run -> cuts.duration_tercile_cuts_5_12_s",
        "SQ_cal": "lambda_E2 in p3_estimand.json lambda_all_Apr_May (i 0.3919, iii -0.1254); Y here (SQ_cal)",
        "AL_cal": "MISSING -> AL_cal_5_24",
        "NE": "only cross-fit fold means existed (p3_power.json prefreeze_checks.C3_NE); full fits -> NE_fits",
        "V1_references": "frozen_inputs.json ref_hl, norm_hl (reproduced from raw April-May data here)",
        "V2_scalars": "E2 / E3: p3_estimand.json lambda_all_Apr_May; other shapes MISSING -> V2_scalars_5_8",
        "V3_refits": "MISSING -> V3_5_8",
        "MDEs": "p3_power.json power_cost, p3_estimand.json, p3_amp_transfer.json",
        "b_floor": "frozen_inputs.json b_floor = p3_power.json weights.b_floor_bps2 (0.41176 bp^2; reproduced)",
        "D2bc_c_g": "p3_power.json arrival_D2bc_primary and twap_intent.arrival_D2bc_twap",
        "taker_share_and_drift_cuts": "(0.2, 0.8); p3_power.json amplitude_diagnostics.pre30_drift_cuts_bps",
        "institutional_bounds_benchmark_MMI": "p3_amp_transfer.json inst_v2_report (benchmark v2 md5 98b8c665...), "
                                              "results/sim/p3_inst_v2.npz, p3_amp_mmi_bp.json",
        "conformal_5_19": "MISSING -> conformal_5_19", "flexible_mean_5_20": "MISSING -> flexible_mean_5_20",
        "other_cut_points_used_by_the_text": "5.18 volatility / depth terciles, 5.19 conditional-coverage terciles, "
                                             "5.20 state terciles, 5.22 Q/V_D quintile x duration tercile cells: "
                                             "never frozen numerically -> cuts.by_spec.i"}
    out["specs"] = {k: {"label": v["label"], "n": int(v["sel"].sum()), "masters": int(len(np.unique(gm[v["sel"]]))),
                        "kish_n": kish(v["w"][v["sel"]]), "role": v["role"]}
                    for k, v in SPECS.items()}
    with open(f"{outdir}/p3_calib_inputs.json", "w") as fh:
        json.dump(clean(out), fh, indent=1, allow_nan=False)
    with open(f"{outdir}/p3_calib_inputs_run_info.json", "w") as fh:
        json.dump({"run_utc": datetime.now(timezone.utc).isoformat(), "secs": round(time.time() - t_start, 1),
                   "argv": sys.argv, "output_md5": md5(f"{outdir}/p3_calib_inputs.json")}, fh, indent=1)
    print("EXIT 0", round(time.time() - t_start), "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:8])
