"""F2: freeze everything Pillar 2 (and Pillar 1's order sets) needs, from CALIBRATION data only (prereg §12).

FIT = 2025-02-01..05-31 (FIT-a Feb-Apr fits; FIT-b May gives conformal residuals). Reads no V1 / V2 / tune / val /
test day (asserted). Output: results/sim/f2_frozen.json (its md5 goes into the F2 amendment).

Frozen here:
  - bucket cuts: P2-A size quintiles of Q / V_D (FIT-a, per horizon); depth5m terciles (FIT-a, per study x horizon);
    the volatility cuts (prereg §8, fixed); P2-B size / typical-touch buckets (T18, fixed); participation buckets;
  - the pressure model (R-ctl): OLS of the UNALIGNED move on touch imbalance, prior 5 s and 60 s signed flow
    (each divided by the prior 60 s gross volume), with an intercept, FIT-a, per study x horizon;
  - SQ-cal, SQ-cal-d, AL-cal, AL-cal-a, NE: fitted on FIT-a, per study x horizon x target (R-raw, R-ctl),
    weighted least squares through the origin on sign-aligned responses (grids for the free exponents);
  - split-conformal quantiles: q10 / q90 of FIT-b residuals per model x study x horizon x target x
    (size bucket x volatility tercile); a cell with < 100 units falls back to its size bucket pooled over volatility;
  - the expected share of inconclusive buckets, P2-A and P2-B (Amendment 2.3 rule, E2 residuals, FIT, F2 cuts);
  - Pillar 1 order sets and all seeds; the gap rule; the headline candidate.
usage: f2_freeze.py extract <workers> | analyse
"""
import hashlib
import json
import os
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

import p2_extract as X  # noqa: E402
import p2_models as PM  # noqa: E402
from src.envs import impact_state as IS  # noqa: E402

L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
TAPE_DIR = "data/raw_trades_bybit/BTCUSDT"
D = "/tmp/review_checks/f2"
OUT = "results/sim/f2_frozen.json"
FITA = ("2025-02-01", "2025-04-30")
FITB = ("2025-05-01", "2025-05-31")
FORBIDDEN_FROM = "2025-06-01"          # tune, val, test and everything later are never read here
SEED = 20261209
PREREG_VOL_CUTS = [0.6461, 1.2913]     # prereg §8 as written: UNWEIGHTED T20 burst-event terciles; superseded below
REL_EDGES = [0.1, 0.3, 1.0, 3.0, 10.0]  # P2-B size / typical touch (T18)
BTC_EDGES = [0.3, 1.0, 3.0]             # P2-B secondary BTC buckets (T20): <0.3 is not a bucket
PART_EDGES = [0.01, 0.05, 0.10, 0.30]
EB_T = (0.1, 1.0, 5.0, 60.0, 300.0)     # P2-B horizons in seconds (next snapshot = 100 ms)
MIN_CELL = 100                          # Kish effective n
NV = {"V1": 91, "V2": 84}
SEED_P1 = 20261210                      # Pillar 1 order sets (separate stream from the bootstrap seed)
EPISODE_TICKS = 3000                    # the env's horizon_ticks default (5 min); Pillar 1 TWAP / CONST3 episodes
P1_MARGIN = 4000                        # starts leave >= 4000 snapshots (episode + CONST3's 100-tick extension + slack)
ZERO_FLOW = 1e-9                        # |N| <= this counts as zero net flow (float cancellation)
EXTRACT_CODE = ("scripts/sim/p2_extract.py", "src/envs/impact_state.py", "src/envs/market_impact.py",
                "src/data/l2_numeric_format.py")


def fit_days():
    out = sorted(f[len("l2-BTCUSDT-"):-len(".npzst")] for f in os.listdir(L2_DIR)
                 if re.fullmatch(r"l2-BTCUSDT-\d{4}-\d{2}-\d{2}\.npzst", f))
    out = [d for d in out if FITA[0] <= d <= FITB[1] and os.path.exists(f"{TAPE_DIR}/trades-{d}.npz")]
    assert all(d < FORBIDDEN_FROM for d in out)
    return out


def _one(day):
    assert day < FORBIDDEN_FROM
    t0 = time.time()
    L, tt, side, size = X.load_day(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst", f"{TAPE_DIR}/trades-{day}.npz")
    r = X.extract(L, tt, side, size, seed=int(day.replace("-", "")))
    r["day"] = day
    r["code_md5"] = {p: md5(p) for p in EXTRACT_CODE}
    r["secs"] = round(time.time() - t0, 1)
    return r


def extract(workers):
    os.makedirs(D, exist_ok=True)
    days = fit_days()
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(_one, days)):
            with open(f"{D}/day_{r['day']}.pkl", "wb") as fh:
                pickle.dump(r, fh)
            print(f"[{i + 1}/{len(days)}] {r['day']} {r['secs']}s gaps={r['n_gaps']}", flush=True)
    print("DONE", flush=True)


# ---------------------------------------------------------------------------------------------------- helpers
def wq(x, w, ps):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return [float(x[o][min(np.searchsorted(cw, p), len(x) - 1)]) for p in ps]


def wls0(xb, r, w):
    """Through-origin weighted LS slope and SSE."""
    b = float(np.sum(w * xb * r) / np.sum(w * xb * xb))
    return b, float(np.sum(w * (r - b * xb) ** 2))


def grid_fit(fn, Q, sig, V, r, w, grid):
    best = None
    for g in grid:
        xb = fn(Q, sig, V, g)
        b, sse = wls0(xb, r, w)
        if best is None or sse < best[2]:
            best = (float(g), b, sse)
    return best


def r3(x):
    return round(float(x), 6)


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def kish(w):
    return float(w.sum() ** 2 / np.sum(w ** 2)) if len(w) else 0.0


# ---------------------------------------------------------------------------------------------------- analyse
def analyse():
    t0 = time.time()
    t20 = json.load(open("results/t20_impact_calib.json"))["frozen_params"]
    f1 = json.load(open("results/sim/f1_values.json"))
    csv = t20["causal_sv"]
    days = fit_days()
    recs = []
    for d in days:
        with open(f"{D}/day_{d}.pkl", "rb") as fh:
            recs.append(pickle.load(fh))
    now = {p: md5(p) for p in EXTRACT_CODE}
    assert all(x["code_md5"] == now for x in recs), "stale extracts: re-run extract"
    e = t20["multiplier"]
    phi, hl = t20["transient"]["share"], t20["transient"]["half_life_s"]
    P = {"E2": {"y": t20["y_causal"]},
         "E3": {"y_e3": t20["y_e3"], "y_sim": t20["y_e3"] / IS.transient_level_factor(phi, hl, 300.0, 3000),
                "coef": e["coef"], "norm": e["norm"], "lo": e["lo"], "hi": e["hi"], "ref": e["ref"],
                "phi": phi, "half_life_s": hl},
         "SQ-pub": {"Y": f1["SQ_pub"]["Y"]},
         "AL-pub": {"gamma": f1["AL_pub"]["gamma"], "Theta_BTC": f1["AL_pub"]["Theta_BTC"]}}
    assert P["AL-pub"]["Theta_BTC"] == PM.THETA
    res = {"version": "F2 v1.0", "params": P,
           "days": {"fit_a": [d for d in days if d <= FITA[1]], "fit_b": [d for d in days if d >= FITB[0]]},
           "seeds": {"bootstrap": SEED, "bootstrap_resamples": 2000, "pillar1": SEED_P1,
                     "p2b_subsample": "per day: int(YYYYMMDD) of the day (p2_extract, keep 5% of events < 0.5 touch)"},
           "rules": {"gap": "exclude a unit if any snapshot gap > 1 s lies between 60 s before its start and the end "
                            "of its longest horizon (p2_extract.gapflag); applies to FIT and V1 alike",
                     "conformal_min_cell": MIN_CELL,
                     "conformal_fallback": "size bucket pooled over volatility terciles",
                     "headline_candidate": "E2 (E3 and the variants are reported; prereg §11)",
                     "targets": "R-raw = sign-aligned move; R-ctl = sign-aligned (move - pressure prediction)",
                     "fits": "FIT-a only; FIT-b only for conformal residuals",
                     "zero_flow": f"P2-A units with |N| <= {ZERO_FLOW} BTC are excluded (no direction); P2-B events "
                                  "need |net| > 5e-4 BTC (p2_extract)",
                     "buckets": "every cut defines half-open intervals [lo, hi) (numpy searchsorted side='right'); "
                                "P2-A size uses the CAUSAL V_D (impact_state.causal_sv)",
                     "causal_sv": "impact_state.causal_sv defaults: up to 3 earlier usable days within 7 calendar "
                                  "days, else the latest usable day within 30, else error",
                     "horizons_s": {"A_1m": 60.0, "A_5m": 300.0, **{f"B_{h}": t for h, t in zip(X.EHN, EB_T)}},
                     "horizon_note": "E3 transient level: P2-A = flow spread evenly over the bucket; P2-B = t seconds "
                                     "after the event (next snapshot = 0.1 s)",
                     "conformal": "interval [pred + q10, pred + q90] of FIT-b residuals (weighted quantile, no "
                                  "finite-sample correction; under-coverage <= 1/(n_eff + 1)); a cell needs Kish "
                                  f"effective n >= {MIN_CELL}, else its size bucket pooled over volatility; if that "
                                  "is also short (None), the unit gets the model's interval pooled over all cells "
                                  "of the study x horizon x target ('all')",
                     "pressure": "PARTIAL effect: the unaligned move is regressed on [1, obi, f5/g60, f60/g60] plus "
                                 "sign(flow) x size-bucket dummies (FIT-a); R-ctl subtracts only the obi / f5 / f60 "
                                 "terms (not the intercept, not the flow terms), so predictable impact of the unit's "
                                 "own flow is not removed (review R1). The reduced-form variant is recorded for "
                                 "comparison only.",
                     "power": "Amendment 2.3 rule with E2 residuals on R-raw; a FIT day counts for a bucket when "
                              "its Kish effective n >= 3; N = V1 (or V2) days x the share of FIT days that count; "
                              "SD = weighted SD of day means (weights = day weight sums, as a1_power_buckets.py). "
                              "These F2 shares (F2 cuts) replace Amendment 2.3's table as the reference for the "
                              "10-percentage-point deviation rule; A4 applies the same day filter."},
           "cuts": {"vol60_prereg_superseded": PREREG_VOL_CUTS,
                    "vol60_note": "prereg §8 quoted the unweighted T20 burst-event terciles; F2 uses each study's "
                                  "own FIT-a terciles (P2-A per horizon; P2-B weighted by the subsampling weight)",
                    "p2b_rel_edges": REL_EDGES, "p2b_btc_edges": BTC_EDGES, "participation_edges": PART_EDGES},
           "gaps": {d["day"]: {"n_gaps": d["n_gaps"], "max_gap_ms": d["max_gap_ms"]} for d in recs if d["n_gaps"]},
           "cells": {}, "pressure": {}, "conformal": {}, "counts": {}}

    studies = [("A", h, None) for h in X.HB] + [("B", hn, i) for i, hn in enumerate(X.EHN)]
    for study, hname, hi in studies:
        key = f"{study}_{hname}"
        rows = []
        for di, r in enumerate(recs):
            U = r["A"][hname] if study == "A" else r["B"]
            sc, vc, _ = csv[r["day"]]
            if study == "A":
                sg = np.where(np.abs(U["N"]) > ZERO_FLOW, np.sign(U["N"]), 0.0)
                Q, dm, w = np.abs(U["N"]), U["dm"], np.ones(len(U["N"]))
                size = Q / vc
            else:
                sg, Q, dm, w = U["s"].astype(float), U["q"], U["dm"][:, hi].astype(float), U["w"]
                size = U["q"] / np.maximum(U["ttyp"], 1e-9)
            g = np.maximum(U["g60"], 1e-9)
            keep = (~U["gap"]) & (sg != 0)
            n = int(keep.sum())
            rows.append({"di": np.full(n, di), "a": np.full(n, r["day"] <= FITA[1]), "sg": sg[keep], "Q": Q[keep],
                         "dm": dm[keep], "w": w[keep], "size": size[keep], "sig": np.full(n, sc), "V": np.full(n, vc),
                         "obi": U["obi"][keep], "f5n": U["f5"][keep] / g[keep], "f60n": U["f60"][keep] / g[keep],
                         "depth5m": U["depth5m"][keep], "vol60": U["vol60"][keep], "gross5m": U["gross5m"][keep],
                         "hour": U["hour"][keep].astype(int), "x_gap": int(U["gap"].sum()),
                         "x_zero": int(((~U["gap"]) & (sg == 0)).sum())})
        M = {k: np.concatenate([x[k] for x in rows]) for k in rows[0] if not k.startswith("x_")}
        A, Bm = M["a"], ~M["a"]
        res["counts"][key] = {"units_a": int(A.sum()), "units_b": int(Bm.sum()),
                              "excluded_gap": int(sum(x["x_gap"] for x in rows)),
                              "excluded_zero_flow": int(sum(x["x_zero"] for x in rows)),
                              "weighted_a": r3(M["w"][A].sum()), "weighted_b": r3(M["w"][Bm].sum())}
        # buckets
        if study == "A":
            scuts = [float(c) for c in np.quantile(M["size"][A], [0.2, 0.4, 0.6, 0.8])]
        else:
            scuts = REL_EDGES
        sb = np.searchsorted(scuts, M["size"], side="right")
        nsb = len(scuts) + 1
        vcuts = wq(M["vol60"][A], M["w"][A], [1 / 3, 2 / 3])
        vb = np.searchsorted(vcuts, M["vol60"], side="right")
        dcuts = wq(M["depth5m"][A], M["w"][A], [1 / 3, 2 / 3])
        res["cuts"][key] = {"size": scuts, "size_kind": "quintiles of Q/V_D (FIT-a)" if study == "A"
                            else "size / typical touch (T18)", "vol60_terciles": vcuts, "depth5m_terciles": dcuts}
        # pressure model (partial effect, review R1): controls for the unit's own flow by sign x size bucket
        sw = np.sqrt(M["w"][A])
        P3 = np.column_stack([M["obi"], M["f5n"], M["f60n"]])
        F = np.column_stack([M["sg"] * (sb == k) for k in range(nsb)])
        Xf = np.column_stack([np.ones(len(M["dm"])), P3, F])
        cf, *_ = np.linalg.lstsq(Xf[A] * sw[:, None], M["dm"][A] * sw, rcond=None)
        cpz = [r3(c) for c in cf[1:4]]                       # frozen pressure coefficients (obi, f5n, f60n)
        pp = P3 @ np.array(cpz)
        Xr = np.column_stack([np.ones(len(M["dm"])), P3])     # reduced form (no flow control), comparison only
        cr, *_ = np.linalg.lstsq(Xr[A] * sw[:, None], M["dm"][A] * sw, rcond=None)
        ppr = Xr @ cr
        wa = M["w"][A]
        res["pressure"][key] = {
            "terms": ["obi", "f5/g60", "f60/g60"], "coef": cpz, "intercept_not_subtracted": r3(cf[0]),
            "flow_terms_not_subtracted": [r3(c) for c in cf[4:]],
            "reduced_form_coef_const_obi_f5_f60": [r3(c) for c in cr],
            "mean_aligned_pressure_partial_a": r3(np.average((M["sg"] * pp)[A], weights=wa)),
            "mean_aligned_pressure_reduced_a": r3(np.average((M["sg"] * ppr)[A], weights=wa)),
            "mean_sign_a": r3(np.average(M["sg"][A], weights=wa))}
        targets = {"raw": M["sg"] * M["dm"], "ctl": M["sg"] * (M["dm"] - pp)}
        z = IS.state_z({"depth5m": M["depth5m"], "vol60": M["vol60"], "gross5m": M["gross5m"], "hour": M["hour"]},
                       np.arange(len(M["dm"])), P["E3"]["ref"])
        t_s = (X.HB[hname] / 10.0) if study == "A" else EB_T[hi]
        Q, sig, V, w = M["Q"], M["sig"], M["V"], M["w"]
        res["cells"][key] = {}
        res["conformal"][key] = {}
        for tg, rr in targets.items():
            cell = {}
            x0 = PM.base(Q, sig, V)
            cell["SQ-cal"] = {"Y": r3(wls0(x0[A], rr[A], w[A])[0])}
            g_, b_, _ = grid_fit(PM.base, Q[A], sig[A], V[A], rr[A], w[A], np.round(np.arange(0.20, 1.001, 0.01), 2))
            cell["SQ-cal-d"] = {"Y": r3(b_), "d": g_, "grid": [0.20, 1.00, 0.01], "on_grid_edge": g_ in (0.20, 1.00)}
            cell["AL-cal"] = {"gamma": r3(wls0(PM.al_base(Q[A], sig[A], V[A]), rr[A], w[A])[0])}
            g_, b_, _ = grid_fit(PM.al_base, Q[A], sig[A], V[A], rr[A], w[A], np.round(np.arange(0.20, 1.501, 0.01), 2))
            cell["AL-cal-a"] = {"gamma": r3(b_), "a": g_, "grid": [0.20, 1.50, 0.01], "on_grid_edge": g_ in (0.20, 1.50)}
            cell["NE"] = {"mean_by_size": [r3(np.average(rr[A & (sb == k)], weights=w[A & (sb == k)]))
                                           for k in range(nsb)],
                          "n_by_size_a": [int((A & (sb == k)).sum()) for k in range(nsb)]}
            res["cells"][key][tg] = cell
            conf = {}
            for model in PM.MODELS:
                pred = PM.predict(model, P, study, cell, Q, sig, V, z=z, t_s=t_s, sb=sb)
                res_b = (rr - pred)[Bm]
                wb, sbb, vbb = w[Bm], sb[Bm], vb[Bm]
                qa = wq(res_b, wb, [0.1, 0.9])
                q = {"all": {"q10": r3(qa[0]), "q90": r3(qa[1]), "n": int(len(res_b)), "n_eff": r3(kish(wb))}}
                for s_ in range(nsb):
                    pooled = sbb == s_
                    qp = wq(res_b[pooled], wb[pooled], [0.1, 0.9]) if kish(wb[pooled]) >= MIN_CELL else None
                    for v_ in range(3):
                        m_ = pooled & (vbb == v_)
                        if kish(wb[m_]) >= MIN_CELL:
                            q10, q90 = wq(res_b[m_], wb[m_], [0.1, 0.9])
                            q[f"{s_}|{v_}"] = {"q10": r3(q10), "q90": r3(q90), "n": int(m_.sum()),
                                               "n_eff": r3(kish(wb[m_])), "pooled": False}
                        elif qp is not None:
                            q[f"{s_}|{v_}"] = {"q10": r3(qp[0]), "q90": r3(qp[1]), "n": int(pooled.sum()),
                                               "n_eff": r3(kish(wb[pooled])), "pooled": True}
                        else:
                            q[f"{s_}|{v_}"] = None
                conf[model] = q
            res["conformal"][key][tg] = conf
        # expected inconclusive share (Amendment 2.3 rule, E2 residual on R-raw, all FIT days), both studies
        pred = PM.predict("E2", P, study, None, Q, sig, V)
        resid = targets["raw"] - pred
        fams = {"size": sb, "vol": vb, "size_x_vol": sb * 3 + vb}
        ndays = len(np.unique(M["di"]))
        pw = {}
        for fam, b in fams.items():
            rec = {}
            for k in range(int(b.max()) + 1):
                mm_, ww_ = [], []
                for d in np.unique(M["di"]):
                    sel = (M["di"] == d) & (b == k)
                    if kish(w[sel]) >= 3:
                        mm_.append(np.average(resid[sel], weights=w[sel]))
                        ww_.append(w[sel].sum())
                if len(mm_) < 10:
                    rec[str(k)] = {"note": "fewer than 10 FIT days with Kish n >= 3", "days_share": r3(len(mm_) / ndays),
                                   **{f"inconclusive_{lab}": True for lab in NV}}
                    continue
                mm_, ww_ = np.array(mm_), np.array(ww_)
                sd = float(np.sqrt(np.average((mm_ - np.average(mm_, weights=ww_)) ** 2, weights=ww_)))
                pmn = float(np.average(pred[b == k], weights=w[b == k]))
                T = max(0.25, 0.25 * pmn)
                share = len(mm_) / ndays
                Ne = {lab: max(1.0, N * share) for lab, N in NV.items()}
                rec[str(k)] = {"pred_mean_bps": r3(pmn), "threshold_bps": r3(T), "sd_day_mean_bps": r3(sd),
                               "days_share": r3(share),
                               **{f"MDB_{lab}": r3(2.8 * sd / np.sqrt(Ne[lab])) for lab in NV},
                               **{f"inconclusive_{lab}": bool(2.8 * sd / np.sqrt(Ne[lab]) > T) for lab in NV}}
            pw[fam] = {"buckets": rec, **{f"share_inconclusive_{lab}": r3(np.mean([v[f"inconclusive_{lab}"]
                                                                                       for v in rec.values()]))
                                              for lab in NV}}
            res.setdefault("power", {})[key] = pw
        print(f"{key}: units {res['counts'][key]}  {round(time.time() - t0)}s", flush=True)

    # Pillar 1 order sets (deterministic mechanics on FIT-a; prereg §4)
    rng = np.random.default_rng(SEED_P1)
    nsnap = {x["day"]: x["n_snap"] for x in recs}
    starts = []
    for d in res["days"]["fit_a"]:
        for k in np.sort(rng.integers(3000, nsnap[d] - P1_MARGIN, 4)):
            assert k + EPISODE_TICKS + 100 < nsnap[d]
            starts.append({"day": d, "k_start": int(k), "n_snap_day": int(nsnap[d]), "side": int(rng.choice([-1, 1]))})
    res["pillar1"] = {
        "starts": starts,
        "families": {"market": {"size_btc": [0.5, 2, 5, 10, 20]},
                     "passive_touch": {"size_btc": [1, 5], "hold_s": [10, 60, 300]},
                     "twap": {"parent_btc": [5, 20, 50], "episode_ticks": EPISODE_TICKS,
                              "note": "the env's scripted TWAP policy (10 slices) over one episode"},
                     "const3": {"parent_btc": [5, 20, 50], "episode_ticks": EPISODE_TICKS,
                                "note": "the env's CONST3 policy (configs/system_v3.yaml)"}},
        "latency_ms": [0, 100],
        "rule": "every start x every family configuration x latency; side from the start record; impact off",
        "size_basis": "T18 FIT: touch p50 5.1 BTC, order sizes p5 / p50 / p95 4.4 / 19.1 / 81.9 BTC"}
    res["code_md5"] = {p: md5(p) for p in (*EXTRACT_CODE, "scripts/sim/p2_models.py", "scripts/sim/f2_freeze.py",
                                           "results/t20_impact_calib.json", "results/sim/f1_values.json",
                                           "configs/system_v3.yaml")}
    res["numpy_version"] = np.__version__
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, allow_nan=False)
    with open("results/sim/f2_run_info.json", "w") as fh:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(time.time() - t0, 1),
                   "f2_frozen_md5": md5(OUT)}, fh, indent=1)
    print("wrote", OUT, md5(OUT))
    for k, v in res.get("power", {}).items():
        print("power", k, {f: (v[f]["share_inconclusive_V1"], v[f]["share_inconclusive_V2"]) for f in v})


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(int(sys.argv[2]))
    else:
        analyse()
