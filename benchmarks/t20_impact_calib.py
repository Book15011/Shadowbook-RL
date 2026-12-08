"""T20: calibrate the Step 2 impact environments on FIT-a, check them on FIT-b, then freeze them (report + params).

Uses src/envs/impact_state.py (the SAME state definitions the simulator uses) and T18's event data.
1. causal sigma_D / V_D per FIT day (trailing up to 3 earlier days within 7 calendar days; January 2025 (train
   split) supplies the early-February history). y refitted on 5-min flow buckets with causal vs same-day inputs.
2. E3 state multiplier on the flow -> price response: dm = a + sum d_j z_j + X (c0 + sum c_j z_j),
   X = sigma_c sqrt(|N| / V_c) sign(N), z = log ratios of depth5m / vol60 / gross5m / time-of-day volume to FIT-a
   references. Pre-stated selection rule: keep z_j only if its FIT-a interaction is > 2 day-clustered SE from 0
   AND the FIT-b refit has the same sign. m = clip(1 + z.c/c0, 0.75, 1.35), normalised to |X|-weighted mean 1 on
   FIT-a; FIT-b out-of-sample R2 with and without m.
3. E3 transient share and half-life, fitted to T18's event response decay (5 s peak -> 30 / 60 / 300 s).
4. Conditional event responses (research for the simulator AND the analyst; report only): by size x state
   terciles (FIT-a cuts) on FIT-a and FIT-b: mean, p10 / p50 / p90, P(> 1 / 3 bps) at 5 s and 60 s; and
   size x state interaction regressions with state main effects as controls (incremental impact, not drift).
Nothing here touches tune, val or test days. Usage: t20_impact_calib.py extract <workers> | analyse
"""
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from src.data.l2_numeric_format import read_day  # noqa: E402
from src.envs import impact_state as IS  # noqa: E402
from src.envs.market_impact import day_sigma  # noqa: E402

L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
TAPE_DIR = "data/raw_trades_bybit/BTCUSDT"
D = "/tmp/review_checks/t20"
OUT = "results/t20_impact_calib.json"
HIST = ("2025-01-01", "2025-01-31")          # train-split days: history for the causal sigma / V only
FITA = ("2025-02-01", "2025-04-30")
FITB = ("2025-05-01", "2025-05-31")
BOUNDS = (0.75, 1.35)
NB = 200


def days(lo, hi):
    out = sorted(f[len("l2-BTCUSDT-"):-len(".npzst")] for f in os.listdir(L2_DIR) if f.endswith(".npzst"))
    return [d for d in out if lo <= d <= hi and os.path.exists(f"{TAPE_DIR}/trades-{d}.npz")]


def _load(day):
    L = read_day(f"{L2_DIR}/l2-BTCUSDT-{day}.npzst")
    with np.load(f"{TAPE_DIR}/trades-{day}.npz") as z:
        keep = z["rpi"] == 0
        tt, side, size = z["ts_01ms"][keep], z["side"][keep].astype(int), z["size"][keep].astype(float)
    return L, tt, side, size


def extract_day(day):
    t0 = time.time()
    L, tt, side, size = _load(day)
    ts = L["ts"].astype(np.int64)
    mid = L["mid_price"].astype(float)
    out = {"day": day, "sigma_d": day_sigma(ts, mid), "v_d": float(size.sum())}
    if day < FITA[0]:
        return out
    n = len(ts)
    st = IS.day_state(ts, mid, L["bid_sizes"], L["ask_sizes"], IS.tape_per_interval(ts, tt, size))
    net = IS.tape_per_interval(ts, tt, size * side)
    cs = np.concatenate([[0.0], np.cumsum(net)])
    cg = np.concatenate([[0.0], np.cumsum(st["taker"])])
    out["K"] = {}
    for name, B in (("1m", 600), ("5m", 3000)):
        s0 = np.arange(B, n - B - 1, B)                       # bucket = intervals (s0, s0+B]; state at s0
        N = cs[s0 + B + 1] - cs[s0 + 1]
        G = cg[s0 + B + 1] - cg[s0 + 1]
        dm = (mid[s0 + B] - mid[s0]) / mid[s0] * 1e4
        out["K"][name] = {"N": N, "G": G, "dm": dm, "depth5m": st["depth5m"][s0], "vol60": st["vol60"][s0],
                          "gross5m": st["gross5m"][s0], "hour": st["hour"][s0]}
    # hourly volume for the time-of-day profile
    out["hour_vol"] = np.bincount(st["hour"].astype(int), st["taker"], minlength=24)
    out["secs"] = round(time.time() - t0, 1)
    return out


def extract(workers):
    os.makedirs(D, exist_ok=True)
    todo = days(HIST[0], FITB[1])
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(extract_day, todo)):
            pickle.dump(r, open(f"{D}/day_{r['day']}.pkl", "wb"))
            print(f"[{i + 1}/{len(todo)}] {r['day']} {r.get('secs', '')}", flush=True)
    print("DONE", flush=True)


# --------------------------------------------------------------------------------------------------- analysis
def _ols(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return b


def _r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def _boot(fn, dayidx, nb=NB):
    rng = np.random.default_rng(20)
    ud = np.unique(dayidx)
    pos = {u: np.where(dayidx == u)[0] for u in ud}
    vals = []
    for _ in range(nb):
        rows = np.concatenate([pos[u] for u in rng.choice(ud, len(ud))])
        vals.append(fn(rows))
    return np.std(np.array(vals), axis=0)


def analyse():
    t0 = time.time()
    recs = [pickle.load(open(f"{D}/day_{d}.pkl", "rb")) for d in days(HIST[0], FITB[1])]
    daystats = {r["day"]: (r["sigma_d"], r["v_d"]) for r in recs}
    fit = [r for r in recs if r["day"] >= FITA[0]]
    causal = {r["day"]: IS.causal_sv(r["day"], daystats) for r in fit}
    res = {"days": {"hist": sum(r["day"] < FITA[0] for r in recs), "a": sum(r["day"] <= FITA[1] for r in fit),
                    "b": sum(r["day"] >= FITB[0] for r in fit)}}
    ratio_s = np.array([causal[r["day"]][0] / r["sigma_d"] for r in fit])
    ratio_v = np.array([causal[r["day"]][1] / r["v_d"] for r in fit])
    res["causal_vs_same_day"] = {"sigma_ratio": {f"p{p}": round(float(np.percentile(ratio_s, p)), 3) for p in (5, 50, 95)},
                                 "v_ratio": {f"p{p}": round(float(np.percentile(ratio_v, p)), 3) for p in (5, 50, 95)}}
    # time-of-day profile (FIT-a): hourly volume share x 24
    hv = np.sum([r["hour_vol"] for r in fit if r["day"] <= FITA[1]], 0)
    tod = hv / hv.mean()
    # buckets
    out_K = {}
    frozen = {}
    for name in ("5m", "1m"):
        rows = []
        for i, r in enumerate(fit):
            k = r["K"][name]
            sc, vc, _ = causal[r["day"]]
            rows.append(np.column_stack([np.full(len(k["N"]), i), k["N"], k["G"], k["dm"], k["depth5m"], k["vol60"],
                                         k["gross5m"], k["hour"], np.full(len(k["N"]), r["sigma_d"]),
                                         np.full(len(k["N"]), r["v_d"]), np.full(len(k["N"]), sc),
                                         np.full(len(k["N"]), vc), np.full(len(k["N"]), r["day"] <= FITA[1])]))
        M = np.concatenate(rows)
        di, N, dm = M[:, 0].astype(int), M[:, 1], M[:, 3]
        A, Bm = M[:, 12] == 1, M[:, 12] == 0
        Xsame = M[:, 8] * np.sqrt(np.abs(N) / M[:, 9]) * np.sign(N) * 1e4
        Xc = M[:, 10] * np.sqrt(np.abs(N) / M[:, 11]) * np.sign(N) * 1e4
        o = {"n": int(len(N))}
        for lab, X in (("same_day", Xsame), ("causal", Xc)):
            D2 = np.column_stack([np.ones(len(X)), X])
            ba = _ols(D2[A], dm[A])
            bb = _ols(D2[Bm], dm[Bm])
            se = _boot(lambda rr: _ols(D2[A][rr], dm[A][rr]), di[A])
            o[lab] = {"y_fitA": round(float(ba[1]), 4), "y_se": round(float(se[1]), 4), "y_fitB": round(float(bb[1]), 4),
                      "R2_A": round(_r2(dm[A], D2[A] @ ba), 4), "R2_B_oos": round(_r2(dm[Bm], D2[Bm] @ ba), 4)}
        # multiplier (causal X)
        ref = {"depth5m": float(np.median(M[A, 4])), "vol60": float(np.median(M[A, 5])),
               "gross5m": float(np.median(M[A, 6])), "tod": [float(x) for x in tod]}
        st = {"depth5m": M[:, 4], "vol60": M[:, 5], "gross5m": M[:, 6], "hour": M[:, 7].astype(int)}
        Z = IS.state_z(st, np.arange(len(N)), ref)
        J = Z.shape[1]
        Dm = np.column_stack([np.ones(len(N)), Z, Xc, Xc[:, None] * Z])
        ba = _ols(Dm[A], dm[A])
        bb = _ols(Dm[Bm], dm[Bm])
        se = _boot(lambda rr: _ols(Dm[A][rr], dm[A][rr]), di[A])
        c0, cj = ba[1 + J], ba[2 + J:]
        keep = [j for j in range(J) if abs(cj[j]) > 2 * se[2 + J + j] and np.sign(cj[j]) == np.sign(bb[2 + J + j])]
        coef = np.array([cj[j] / c0 if j in keep else 0.0 for j in range(J)])
        mA = IS.multiplier(Z[A], coef, 1.0, *BOUNDS)
        wA = np.abs(Xc[A])
        norm = float(np.sum(mA * wA) / np.sum(wA))
        m = IS.multiplier(Z, coef, norm, *BOUNDS)
        # refit y on X*m (FIT-a), score FIT-b
        D3 = np.column_stack([np.ones(len(N)), Z, Xc * m])
        D3b = np.column_stack([np.ones(len(N)), Z, Xc])                          # same controls, no multiplier
        b3, b3b = _ols(D3[A], dm[A]), _ols(D3b[A], dm[A])
        o["multiplier"] = {
            "z": list(IS.Z_NAMES), "c0": round(float(c0), 4),
            "interaction_fitA": [round(float(x), 4) for x in cj], "interaction_se": [round(float(se[2 + J + j]), 4) for j in range(J)],
            "interaction_fitB": [round(float(x), 4) for x in bb[2 + J:]], "c0_fitB": round(float(bb[1 + J]), 4),
            "kept": [IS.Z_NAMES[j] for j in keep], "coef_rel": [round(float(x), 4) for x in coef],
            "norm": round(norm, 4), "share_clipped_A": round(float(np.mean((1 + Z[A] @ coef < BOUNDS[0]) | (1 + Z[A] @ coef > BOUNDS[1]))), 4),
            "m_quantiles_A": {f"p{p}": round(float(np.percentile(m[A], p)), 3) for p in (5, 25, 50, 75, 95)},
            "y_with_m": round(float(b3[-1]), 4),
            "R2_B_oos_with_m": round(_r2(dm[Bm], D3[Bm] @ b3), 4),
            "R2_B_oos_without_m": round(_r2(dm[Bm], D3b[Bm] @ b3b), 4),
        }
        # tercile check of the response coefficient under the causal X, by m tercile (FIT-a cuts)
        cuts = np.percentile(m[A], [100 / 3, 200 / 3])
        tb = {}
        for lab, mask in (("A", A), ("B", Bm)):
            for t, (lo, hi) in enumerate(((-np.inf, cuts[0]), (cuts[0], cuts[1]), (cuts[1], np.inf))):
                mm = mask & (m >= lo) & (m < hi)
                tb[f"T{t}_{lab}"] = round(float(_ols(np.column_stack([np.ones(mm.sum()), Xc[mm]]), dm[mm])[1]), 4)
        o["multiplier"]["y_by_m_tercile"] = tb
        out_K[name] = o
        if name == "5m":
            frozen = {"y_causal": o["causal"]["y_fitA"], "y_e3": round(float(b3[-1]), 4),
                      "multiplier": {"z": list(IS.Z_NAMES), "coef": [float(x) for x in coef], "ref": ref, "norm": norm,
                                     "lo": BOUNDS[0], "hi": BOUNDS[1]}}
    res["K"] = out_K

    # ---- 3. transient share / half-life from T18's event response curves ----
    t18 = json.load(open("results/t18_impact_audit.json"))
    curves = t18["E"]["by_reltyp"]
    hs = np.array([30.0, 60.0, 300.0])
    pts = []
    for g in ("0.3-1", "1-3", "3-10", ">10"):
        c = curves[g]
        pk = c["5s"]
        for h, lab in zip(hs, ("30s", "60s", "300s")):
            pts.append((h, c[lab] / pk, 1.0 / max(c[f"{lab}_se"] / pk, 1e-3) ** 2))
    pts = np.array(pts)
    best = None
    for phi in np.arange(0.0, 0.61, 0.01):
        for hl in (15, 30, 60, 90, 120, 180, 240, 300, 600):
            pred = 1 - phi * (1 - 0.5 ** ((pts[:, 0] - 5) / hl))
            err = float(np.sum(pts[:, 2] * (pts[:, 1] - pred) ** 2))
            if best is None or err < best[0]:
                best = (err, float(phi), hl)
    res["transient"] = {"points": [[float(a), round(float(b), 3)] for a, b, _ in pts], "share": round(best[1], 2),
                        "half_life_s": best[2],
                        "note": "fit to OBSERVED (confounded) decay of all taker flow; a sensitivity anchor"}
    frozen["transient"] = {"share": round(best[1], 2), "half_life_s": float(best[2])}

    # ---- 4. conditional event responses (T18 E data) ----
    res["conditional"] = conditional_events()
    frozen["causal_sv"] = {d: [round(v[0], 8), round(v[1], 3), v[2]] for d, v in causal.items()}
    res["frozen"] = {k: v for k, v in frozen.items() if k != "causal_sv"}
    res["secs"] = round(time.time() - t0, 1)
    json.dump(_clean(res | {"frozen_params": frozen}), open(OUT, "w"), indent=1)
    print(json.dumps(_clean(res), indent=1)[:12000])


def conditional_events():
    import t18_impact_audit as T18
    dd = T18.load_all()
    E = T18._stack(dd, "E")
    keep = E["q"] > 5e-4
    E = {k: v[keep] for k, v in E.items()}
    A, Bm = E["split"] == "a", E["split"] == "b"
    w = E["w"]
    rel = E["q"] / np.maximum(E["ttyp"], 1e-6)
    g = np.maximum(E["g60"], 1e-6)
    states = {"depth20": E["d20"], "vol60": E["vol60"], "imbalance": E["obi_s"], "flow60": E["f60_s"] / g,
              "volume60": E["g60"], "spread": E["spread_pre"].astype(float)}
    out = {"n": int(len(rel))}
    hz = {"5s": 2, "60s": 4}
    for sname, x in states.items():
        cuts = np.percentile(x[A], [100 / 3, 200 / 3])
        tab = {"cuts": [round(float(c), 4) for c in cuts]}
        for gname, (lo, hi) in (("0.3-1", (0.3, 1)), ("1-3", (1, 3)), (">=3", (3, np.inf))):
            for t in range(3):
                for lab, mask in (("A", A), ("B", Bm)):
                    m = mask & (rel >= lo) & (rel < hi) & (x >= (cuts[t - 1] if t else -np.inf)) & (x < (cuts[t] if t < 2 else np.inf))
                    if m.sum() < 200:
                        continue
                    cell = {"n": int(m.sum())}
                    for hn, hi_ in hz.items():
                        y = E["resp"][m, hi_].astype(float)
                        ww = w[m]
                        order = np.argsort(y)
                        cw = np.cumsum(ww[order]) / ww.sum()
                        q = {p: float(y[order][np.searchsorted(cw, p / 100)]) for p in (10, 50, 90)}
                        cell[hn] = {"mean": round(float(np.sum(y * ww) / ww.sum()), 3),
                                    "p10": round(q[10], 2), "p50": round(q[50], 2), "p90": round(q[90], 2),
                                    "P>1": round(float(np.sum(ww * (y > 1)) / ww.sum()), 3),
                                    "P>3": round(float(np.sum(ww * (y > 3)) / ww.sum()), 3)}
                    tab[f"{gname}|T{t}|{lab}"] = cell
        out[sname] = tab
    # interaction regressions: resp = a + b sqrt(rel) + sum_s [c_s z_s + d_s sqrt(rel) z_s]  (z standardised on A)
    Z = np.column_stack([(states[s] - states[s][A].mean()) / (states[s][A].std() + 1e-12) for s in states])
    sr = np.sqrt(np.minimum(rel, 50))
    Dm = np.column_stack([np.ones(len(sr)), sr, Z, sr[:, None] * Z])
    reg = {}
    for hn, hi_ in hz.items():
        y = E["resp"][:, hi_].astype(float)
        ba, bb = _ols(Dm[A], y[A], w[A]), _ols(Dm[Bm], y[Bm], w[Bm])
        reg[hn] = {"size": [round(float(ba[1]), 4), round(float(bb[1]), 4)],
                   "state_main_A_B": {s: [round(float(ba[2 + i]), 4), round(float(bb[2 + i]), 4)] for i, s in enumerate(states)},
                   "size_x_state_A_B": {s: [round(float(ba[2 + len(states) + i]), 4), round(float(bb[2 + len(states) + i]), 4)]
                                        for i, s in enumerate(states)}}
    out["interaction"] = reg
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(int(sys.argv[2]))
    else:
        analyse()
