"""A4 Pillar 4 (prereg section 7; references and their use fixed at F1, docs/sim_validation_literature.md sections 2-5
and results/sim/f1_values.json): comparison with published live evidence. Readings of the text are A-17 in
docs/a4_inventory.md. Descriptive: consistency with a published value is not validation. Nothing is tuned.

Reading rule (section 7): "consistent" = inside the published interval; where none is given, the same sign and shape
(the weaker check). For shapes read from a CI against a range: consistent = the CI inside it, inconsistent = the CI
entirely outside it, not demonstrated = overlap. Every comparison also lists its venue and period differences.

twap  (Talos; V1, or FITA for the smoke run). Simulated TWAP (the 10-slice TWAP of D2) maker share by participation.
  Windows: starts at 5-minute boundaries whose next 30 minutes are gap-free, uniformly at random (seed 20261213),
  at most 3 per day and >= 60 minutes apart (V1: all 91 days; smoke: 12 windows). Fixed sizes: 20 / 50 / 100 BTC over
  10 minutes and 50 / 100 / 200 BTC over 30 minutes (inside Talos's 10-60 minutes; chosen from FIT-b market volumes
  so that both Talos buckets fill), buy and sell, E2 (primary) and E0, episode seed 9,400,000 + window index.
  Sensitivity E2_cross_off: the same runs without the env's cross_fill: depth rule (a resting order that the market
  crosses also trades with the standing opposite size). The maker share depends strongly on that rule, so the level must
  not be read without it.
  Participation = Q / (Q + V), V = the tape's taker volume over the scheduled horizon (a live order is part of the
  market volume it is compared with); Q / V is a sensitivity. Buckets [5%, 10%) and [10%, 15%) (Talos).
  Statistic: the median over orders of the maker share of the filled quantity, per bucket, pooled over durations and
  per duration; day bootstrap. Talos gives medians and no interval, so the check is the shape: the share falls from
  the first bucket to the second. consistent: the 95% CI of the fall is above 0; inconsistent: below 0; else not
  demonstrated. Fewer than 10 days in a bucket: not estimable. Levels are reported beside Talos's, without a rule.
units (Donier & Bonart; Zarinelli et al.; V1, or FITB for the smoke run), P2 extracts, targets raw and ctl (as P2):
  exponent   P2-A 1 and 5 min: r = Y sigma (Q/V)^d, d on 0.05..1.50 (step 0.01), Y >= 0, weighted LS in bps.
             Donier & Bonart publish d about 0.5 without an interval: consistent = the 95% CI of d lies inside
             (0, 1), rising and concave; whether the CI holds 0.5 is reported. (Their 0.4 is the exponent on the
             trading rate, not on size, so it is not compared here.)
  size shape log form r = sigma a log10(1 + b Q/V), b on 10^0..10^7 (71 points), against the power law (two
             parameters each): the sign of SSE_power - SSE_log (Zarinelli et al.: log fits better). consistent: CI
             above 0.
  surface    r = Y sigma eta^d F^g, eta = |N| / G, F = G / V_D, d and g on 0.05..1.50 (step 0.01, then a quadratic
             step to the optimum between grid points), on their domain eta > 1e-3, F < 0.5. The comparison of section 7
             is the cell A_pooled|raw|surf: duration varies only when 1 and 5 min are pooled, and raw is P2-A's primary
             target. The other cells (per horizon, ctl, and eta < 0.3, their filter) are sensitivities.
             Published 0.52 +- 0.01 and 0.54 +- 0.01; F1 reads the +- as one standard error, so section 7's interval rule
             applies, with the interval value +- 1.96 SE: consistent = our point estimate inside it; inconsistent = our
             95% CI does not overlap it; else not demonstrated. Whether both CIs lie inside (0, 1) is reported as
             rising_and_concave; it is not the verdict.
  decay      P2-B: lambda(h) = sum w x r(h) / sum w x^2 with x = E2's 300-s prediction (as D1); ratios
             lambda(60 s) and lambda(300 s) over lambda(next snapshot), the burst's completion. Published: about 2/3 of
             the peak (equities, shape only). shape-consistent = the CI lies inside (0, 1), a partial decay; whether it
             holds 2/3 is reported. Sensitivity: over lambda(1 s). A burst is not a metaorder: more flow of the same
             sign usually follows it, so a ratio above 1 shows continued flow and response, not a causal absence of
             decay.
Elsewhere: Albers et al. (2025), latency of minimum-size taker orders: p4_latency.py.
Not done: external 1% depth, no citable source at F1 (and ob200 reaches 2 bps only, Amendment 1).
CIs: 95% percentile day bootstrap, 2,000 resamples, seed 20261209; fits are repeated in every resample.
usage: p4_compare.py windows <FITA|V1> | twap <FITA|V1> <workers> | units <FITB|V1> <workers> <out json>
       p4_compare.py twapstats <FITA|V1> <out json>
"""
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import d2_intervention as D2  # noqa: E402  (chdir to the repo root; pinned episodes, V1 sigma / V)
import p2_score as S  # noqa: E402

F1 = "results/sim/f1_values.json"
SEED_WIN, SEED_EP0 = 20261213, 9_400_000
MAX_PER_DAY, N_SMOKE = 3, 12
CELLS = ((6000, 20.0), (6000, 50.0), (6000, 100.0), (18000, 50.0), (18000, 100.0), (18000, 200.0))
ENVS = (("E2", "E2", "depth"), ("E0", "E0", "depth"), ("E2_cross_off", "E2", "off"))     # name, impact, cross_fill
PB = (0.05, 0.10, 0.15)
MIN_DAYS = 10
OUT = "/tmp/review_checks/a4/p4_{s}"
D_GRID = np.round(np.arange(0.05, 1.501, 0.01), 2)
B_GRID = np.logspace(0, 7, 71)
S_GRID = np.round(np.arange(0.05, 1.501, 0.01), 2)
CODE = ("scripts/sim/p4_compare.py", "scripts/sim/d2_intervention.py", "scripts/sim/p2_score.py", F1)


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def boot(n):
    rng = np.random.default_rng(S.SEED)
    idx = rng.integers(0, n, (S.NB, n))
    return np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)


def ci(b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    return [None, None] if len(b) < 0.9 * S.NB else [r4(np.percentile(b, 2.5)), r4(np.percentile(b, 97.5))]


# ------------------------------------------------------------------------------------------------ TWAP (Talos)
def windows(set_name):
    days, src = D2.day_list(set_name)
    rng = np.random.default_rng(SEED_WIN)
    W = []
    for d in days:
        with open(src.format(d=d), "rb") as fh:
            U = pickle.load(fh)["A"]["5m"]
        s0, gap, G = np.asarray(U["s0"], int), np.asarray(U["gap"], bool), np.asarray(U["G"], float)
        c = [i for i in range(len(s0) - D2.NUNITS + 1) if not gap[i:i + D2.NUNITS].any()
             and s0[i + D2.NUNITS - 1] == s0[i] + (D2.NUNITS - 1) * D2.UNIT and s0[i] >= D2.LB]
        acc = []
        for i in rng.permutation(c):
            if len(acc) == MAX_PER_DAY:
                break
            if all(abs(int(s0[i]) - int(s0[k])) >= D2.MIN_APART for k in acc):
                acc.append(int(i))
        W += [{"day": d, "s0": int(s0[i]), "vol_btc": {"6000": float(G[i:i + 2].sum()),
                                                        "18000": float(G[i:i + 6].sum())}} for i in sorted(acc)]
    if set_name == "FITA":
        W = [W[i] for i in sorted(np.random.default_rng(SEED_WIN + 1).permutation(len(W))[:N_SMOKE])]
    for i, w in enumerate(W):
        w["idx"], w["seed"] = i, SEED_EP0 + i
    os.makedirs(OUT.format(s=set_name), exist_ok=True)
    json.dump({"set": set_name, "windows": W}, open(f"{OUT.format(s=set_name)}/windows.json", "w"), indent=1)
    print(set_name, "windows", len(W), "days", len({w["day"] for w in W}))


def twap_window(args):
    set_name, win, sv_day = args
    from src.data.l2_numeric_format import read_day
    base = "data/raw_l2_bybit_numeric/BTCUSDT" if set_name == "FITA" else D2.DIRS["V1"]["data_dir"]
    ts_day = np.asarray(read_day(f"{base}/l2-BTCUSDT-{win['day']}.npzst")["ts"], np.int64)
    sv = None if sv_day is None else {win["day"]: sv_day}
    t0, rows = time.time(), []
    for nm, mem, cf in ENVS:
        for H, qty in CELLS:
            for side in D2.SIDES:
                env = D2._fw(set_name, win["day"], H)["fw"].unwrapped
                env.cross_fill = cf
                try:
                    o = D2.episode(set_name, win, mem, "TWAP", H, side, qty, ts_day, sv)
                finally:
                    env.cross_fill = "depth"
                rows.append({"env": nm, "H": H, "qty": qty, "side": side, "day": win["day"], "idx": win["idx"],
                             "vol": win["vol_btc"][str(H)], "q_m": o["q_m"], "q_f": o["q_f"], "is": o["is"],
                             "fill_ratio": o["fill_ratio"]})
    return {"idx": win["idx"], "rows": rows, "secs": round(time.time() - t0, 1)}


def twap(set_name, workers):
    od = OUT.format(s=set_name)
    W = json.load(open(f"{od}/windows.json"))["windows"]
    sv = D2.v1_causal_sv() if set_name == "V1" else None
    now = {p: D2.md5(p) for p in (*CODE, *D2.CODE)}
    cf = f"{od}/code_md5.json"
    if os.path.exists(cf):
        assert json.load(open(cf)) == now, "the code changed since this run started: use a fresh output folder"
    json.dump(now, open(cf, "w"), indent=1)
    os.makedirs(f"{od}/runs", exist_ok=True)
    done = {int(f.split(".")[0]) for f in os.listdir(f"{od}/runs")}
    todo = [w for w in W if w["idx"] not in done]
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(twap_window, (set_name, w, None if sv is None else sv[w["day"]])) for w in todo]
        for f in as_completed(futs):
            r = f.result()
            json.dump(r, open(f"{od}/runs/{r['idx']}.json", "w"))
            print("window", r["idx"], r["secs"], "s", flush=True)


def twap_cell(rows, days, C, own=True):
    """Median maker share in the two Talos buckets and its fall, day bootstrap."""
    di = {d: i for i, d in enumerate(days)}
    p = np.array([x["qty"] / (x["vol"] + (x["qty"] if own else 0.0)) for x in rows])
    q, d = np.array([x["q_m"] for x in rows]), np.array([di[x["day"]] for x in rows])
    out, med, bt = {}, [], []
    for lo, hi in zip(PB[:-1], PB[1:]):
        m = (p >= lo) & (p < hi)
        nd = len(set(d[m].tolist()))
        rec = {"orders": int(m.sum()), "days": nd}
        if nd < MIN_DAYS:
            med.append(None)
        else:
            o = np.argsort(q[m], kind="stable")
            qs, w = q[m][o], C[:, d[m][o]]                       # resampled day counts = order weights
            cw = np.cumsum(w, 1)
            tot = cw[:, -1]
            b = np.full(len(C), np.nan)
            ok = tot > 0
            b[ok] = qs[(cw[ok] >= 0.5 * tot[ok][:, None]).argmax(1)]
            med.append(float(np.median(q[m])))
            bt.append(b)
            rec.update({"median_maker_share": r4(med[-1]), "ci": ci(b), "mean_maker_share": r4(q[m].mean())})
        out[f"{lo:g}-{hi:g}"] = rec
    if None in med:
        out["fall"] = {"verdict": "not estimable (fewer than 10 days in a bucket)"}
    else:
        c = ci(bt[0] - bt[1])
        out["fall"] = {"estimate": r4(med[0] - med[1]), "ci": c, "verdict": "not demonstrated" if None in c or
                       c[0] <= 0 <= c[1] else ("consistent" if c[0] > 0 else "inconsistent")}
    return out


def twapstats(set_name, out):
    od = OUT.format(s=set_name)
    nW = len(json.load(open(f"{od}/windows.json"))["windows"])
    R = [json.load(open(f"{od}/runs/{f}")) for f in sorted(os.listdir(f"{od}/runs"), key=lambda s: int(s[:-5]))]
    assert len(R) == nW, f"{len(R)} of {nW} windows done"
    rows = [x for r in R for x in r["rows"]]
    days = sorted({x["day"] for x in rows})
    C = boot(len(days))
    ref = json.load(open(F1))["P4"]["talos_median_maker_rate"]
    code = json.load(open(f"{od}/code_md5.json"))
    assert code == {p: D2.md5(p) for p in (*CODE, *D2.CODE)}, "the code changed since the episodes were run"
    res = {"set": set_name, "rules": __doc__.split("usage:")[0], "code_md5": code,
           "windows": nW, "days": len(days), "talos": ref, "cells": {},
           "differences": "Talos: its own TWAP logic, multi-venue, multi-asset, spot and derivatives, 2023 Q1, "
                          "vendor-reported, order count not stated. Ours: one venue, BTC perpetual, 2025-26, the "
                          "simulator's queue model, a 10-slice TWAP that rests at the touch and crosses at slice end. The "
                          "maker share depends on the env's cross_fill rule (cells E2 and E2_cross_off). RPI trades are "
                          "not in the tape volume"}
    for mem, _, _ in ENVS:
        for nm, sel in (("pooled", lambda x: True), ("10min", lambda x: x["H"] == 6000),
                        ("30min", lambda x: x["H"] == 18000)):
            L = [x for x in rows if x["env"] == mem and sel(x)]
            res["cells"][f"{mem}|{nm}"] = twap_cell(L, days, C)
            res["cells"][f"{mem}|{nm}|Q_over_tape"] = twap_cell(L, days, C, own=False)
    json.dump(res, open(out, "w"), indent=1, allow_nan=False)
    print("wrote", out, D2.md5(out))


# ------------------------------------------------------------------------------------------------ units
def sums(X_, y, w):
    """Grid sums for through-origin weighted LS: X_ units x grid -> (Sxy, Sxx), plus Syy."""
    return (w * y) @ X_, w @ (X_ * X_), float(np.sum(w * y * y))


def unit_day(args):
    path, sc, vc, set_name, now = args
    with open(path, "rb") as fh:
        r = pickle.load(fh)
    S.check_extract(r, path, set_name, now)
    f2 = json.load(open(S.F2))
    out = {"day": r["day"]}
    for study, hname, hi in S.KEYS:
        key = f"{study}_{hname}"
        M, _, _ = S.units(r, study, hname, hi, sc, vc)
        pp = np.column_stack([M["obi"], M["f5n"], M["f60n"]]) @ np.array(f2["pressure"][key]["coef"])
        for tg, y in (("raw", M["sg"] * M["dm"]), ("ctl", M["sg"] * (M["dm"] - pp))):
            out[(key, tg)] = day_fits(study, M, y, sc, vc, f2)
    return out


def day_fits(study, M, y, sc, vc, f2):
    w, s = M["w"], sc * 1e4
    if study == "B":
        x = f2["params"]["E2"]["y"] * s * np.sqrt(M["Q"] / vc)
        return {"lam": (float(np.sum(w * x * y)), float(np.sum(w * x * x)))}
    pi = M["Q"] / vc
    o = {"pow": sums(s * np.exp(np.log(pi)[:, None] * D_GRID), y, w),
         "log": sums(s * np.log10(1.0 + pi[:, None] * B_GRID), y, w)}
    eta = M["part"]
    F = M["Q"] / eta / vc
    for nm, dom in (("surf", (eta > 1e-3) & (F < 0.5)), ("surf_eta03", (eta > 1e-3) & (eta < 0.3) & (F < 0.5))):
        le, lF = np.log(eta[dom]), np.log(F[dom])
        A, B = np.exp(le[:, None] * S_GRID), np.exp(lF[:, None] * S_GRID)
        wy, ww = (w * y)[dom] * s, w[dom] * s * s
        o[nm] = ((A * wy[:, None]).T @ B, ((A * A) * ww[:, None]).T @ (B * B), float(np.sum((w * y * y)[dom])),
                 int(dom.sum()))
    return o


def best(Sxy, Sxx, Syy):
    """Minimum SSE over the grid with a non-negative amplitude: (SSE, grid index, amplitude); rows = resamples."""
    g = np.where(Sxx > 0, np.maximum(Sxy, 0.0) ** 2 / np.where(Sxx > 0, Sxx, 1.0), 0.0)
    i = g.argmax(1)
    r = np.arange(len(g))
    return Syy - g[r, i], i, np.maximum(Sxy[r, i], 0) / np.where(Sxx[r, i] > 0, Sxx[r, i], 1.0)


def refine2(Sxy, Sxx, i):
    """Optimum of the surface fit between grid points: one Newton step from the best grid point of each row, with the
    gain's central differences; at the edge of the grid, or where the gain is not locally concave, the grid point."""
    n, r = len(S_GRID), np.arange(len(i))
    u, v = i // n, i % n
    inner = (u > 0) & (u < n - 1) & (v > 0) & (v < n - 1)

    def g(a, b):
        k = np.clip(u + a, 0, n - 1) * n + np.clip(v + b, 0, n - 1)
        return np.maximum(Sxy[r, k], 0.0) ** 2 / np.maximum(Sxx[r, k], 1e-300)
    g0 = g(0, 0)
    gu, gv = (g(1, 0) - g(-1, 0)) / 2, (g(0, 1) - g(0, -1)) / 2
    uu, vv = g(1, 0) + g(-1, 0) - 2 * g0, g(0, 1) + g(0, -1) - 2 * g0
    uv = (g(1, 1) + g(-1, -1) - g(1, -1) - g(-1, 1)) / 4
    det = uu * vv - uv ** 2
    ok = inner & (uu < 0) & (vv < 0) & (det > 1e-9 * uu * vv)
    det = np.where(ok, det, 1.0)
    du, dv = (np.where(ok, np.clip(x / det, -2, 2), 0.0) for x in (uv * gv - vv * gu, uv * gu - uu * gv))
    st = S_GRID[1] - S_GRID[0]
    return S_GRID[u] + st * du, S_GRID[v] + st * dv


def shape(*cs):
    """consistent: every CI inside (0, 1); inconsistent: some CI entirely outside it; else not demonstrated."""
    if any(c[0] is None for c in cs):
        return "not demonstrated"
    if all(c[0] > 0 and c[1] < 1 for c in cs):
        return "consistent"
    return "inconsistent" if any(c[1] <= 0 or c[0] >= 1 for c in cs) else "not demonstrated"


def interval(est, c, pub, se):
    """Section 7 where a published interval exists (pub +- 1.96 SE)."""
    lo, hi = pub - 1.96 * se, pub + 1.96 * se
    if lo <= est <= hi:
        return "consistent"
    return "inconsistent" if c[0] is not None and (c[1] < lo or c[0] > hi) else "not demonstrated"


def analyse_units(recs, C, f1):
    one = np.ones((1, len(recs)))
    z = f1["P4"]["zarinelli_surface_power"]
    res = {}

    def stk(key, tg, nm, j):
        return np.stack([np.asarray(r[(key, tg)][nm][j], float).ravel() for r in recs])

    for tg in S.TGS:
        for key in ("A_1m", "A_5m"):
            fit = {}
            for nm in ("pow", "log"):
                a, b, c = (stk(key, tg, nm, j) for j in range(3))
                fit[nm] = (best(one @ a, one @ b, (one @ c)[:, 0]), best(C @ a, C @ b, (C @ c)[:, 0]))
            (s0, i0, y0), (sb, ib, _) = fit["pow"]
            d, dci = float(D_GRID[i0[0]]), ci(D_GRID[ib])
            (l0, j0, a0), (lb, jb, _) = fit["log"]
            df, dfc = float(s0[0] - l0[0]), ci((sb - lb) / sb)
            res[f"{key}|{tg}|exponent"] = {
                "d": d, "d_ci": dci, "Y": r4(y0[0]), "grid_edge_share": r4(np.mean((ib == 0) | (ib == len(D_GRID) - 1))),
                "holds_0.5": bool(dci[0] is not None and dci[0] <= 0.5 <= dci[1]),
                "shape": shape(dci)}
            res[f"{key}|{tg}|size_shape"] = {
                "log_b": float(B_GRID[j0[0]]), "log_a": r4(a0[0]),
                "b_grid_edge_share": r4(np.mean((jb == 0) | (jb == len(B_GRID) - 1))),
                "rel_SSE_power_minus_log": float(f"{df / s0[0]:.4g}"),
                "ci": [float(f"{v:.4g}") for v in np.percentile((sb - lb) / sb, [2.5, 97.5])],
                "log_fits_better": "consistent" if np.percentile(sb - lb, 2.5) > 0 else
                ("inconsistent" if np.percentile(sb - lb, 97.5) < 0 else "not demonstrated")}
        for lab, keys in (("A_1m", ("A_1m",)), ("A_5m", ("A_5m",)), ("A_pooled", ("A_1m", "A_5m"))):
            for nm in ("surf", "surf_eta03"):
                a, b, c = (sum(stk(k, tg, nm, j) for k in keys) for j in range(3))
                fit = []
                for Z in (one, C):
                    xy, xx = Z @ a, Z @ b
                    _, i, y0 = best(xy, xx, (Z @ c)[:, 0])
                    fit.append((*refine2(xy, xx, i), y0))
                d0, g0, y0 = (float(v[0]) for v in fit[0])
                dc, gc = ci(fit[1][0]), ci(fit[1][1])
                res[f"{lab}|{tg}|{nm}"] = {
                    "role": "primary" if (lab, tg, nm) == ("A_pooled", "raw", "surf") else "sensitivity",
                    "delta": r4(d0), "delta_ci": dc, "gamma": r4(g0), "gamma_ci": gc, "Y_at_grid_point": r4(y0),
                    "units": int(sum(r[(k, tg)][nm][3] for r in recs for k in keys)),
                    "published_interval_verdict": {"delta": interval(d0, dc, *z["delta"]), "gamma": interval(g0, gc, *z["gamma1"])},
                    "rising_and_concave": {"consistent": "yes", "inconsistent": "no"}.get(shape(dc, gc), "undecided")}
        lam = {}
        for key in [f"B_{h}" for h in S.X.EHN]:
            a = np.array([r[(key, tg)]["lam"] for r in recs])
            lam[key] = (float(a[:, 0].sum() / a[:, 1].sum()), (C @ a[:, 0]) / (C @ a[:, 1]))
        ks = list(lam)
        for ref, rn in ((ks[0], "next_snapshot"), (ks[1], "1s")):
            for h in ks[3:]:
                c = ci(lam[h][1] / np.where(lam[ref][1] > 0, lam[ref][1], np.nan))
                res[f"{h}|{tg}|decay_over_{rn}"] = {
                    "ratio": r4(lam[h][0] / lam[ref][0]), "ci": c, "holds_two_thirds":
                    bool(c[0] is not None and c[0] <= 2 / 3 <= c[1]),
                    "shape": shape(c)}
    return res


def units_main(set_name, workers, out):
    t0 = time.time()
    assert S.md5(S.F2) == S.F2_MD5
    f2 = json.load(open(S.F2))
    ex_dir = f"/tmp/review_checks/a4/p2_{set_name}"
    if set_name == "FITB":
        days = sorted(f2["days"]["fit_b"])
        csv = json.load(open(S.T20))["frozen_params"]["causal_sv"]
        sv = {d: tuple(csv[d][:2]) for d in days}
    elif set_name == "V1":
        days, _ = D2.day_list("V1")
        sv = D2.v1_causal_sv()
    else:
        raise SystemExit("day set must be FITB or V1")
    now = {"frozen": {p: S.md5(p) for p in S.FROZEN_CODE[:4]}, "driver": S.md5(S.DRIVER)}
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(unit_day, [(f"{ex_dir}/day_{d}.pkl", *sv[d], set_name, now) for d in days]))
    assert [r["day"] for r in recs] == days
    f1 = json.load(open(F1))
    res = {"set": set_name, "days": len(days), "rules": __doc__.split("usage:")[0],
           "code_md5": {p: D2.md5(p) for p in CODE}, "published": f1["P4"],
           "differences": {
               "Donier & Bonart (2015)": "metaorders with known owners on MtGox BTC/USD, 2011-2013; ours is the "
                                         "response to net taker flow in fixed time buckets",
               "Zarinelli et al. (2015)": "institutional metaorders in US equities (Ancerno), 2007-2009, high-low "
                                          "volatility, peak at completion; ours is net flow in time buckets and single bursts"},
           "cells": analyse_units(recs, boot(len(days)), f1), "secs": round(time.time() - t0, 1)}
    json.dump(res, open(out, "w"), indent=1, allow_nan=False)
    print("wrote", out, D2.md5(out), res["secs"], "s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "windows":
        windows(sys.argv[2])
    elif cmd == "twap":
        twap(sys.argv[2], int(sys.argv[3]))
    elif cmd == "twapstats":
        twapstats(sys.argv[2], sys.argv[3])
    elif cmd == "units":
        units_main(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit(__doc__)
