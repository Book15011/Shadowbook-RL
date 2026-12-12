"""A4 P2-C (liquidity recovery after bursts) and P2-E (deep book beyond the visible 20 levels). Prereg §5, Amendment 1
(item 2: ob200 reach); resolutions A-13 (P2-C) and A-14 (P2-E) in docs/a4_inventory.md. Nothing is fitted.

P2-C (day sets FITB for the smoke run, V1 for A4; the P2-B events of the A4 extracts, gap rule applied, weights w):
  hit side = asks for a buy burst, bids for a sell burst; D5(j) = the hit side's top-5 visible size at snapshot j;
  q = |net flow| of the burst's interval, as in P2-B (not the hit side's gross volume).
  FROZEN COMPARISON (descriptive):
  Empirical relative depth at h in {0.1, 0.5, 1, 2, 5} s: R_emp(h) = sum w D5(k-1+10h) / sum w D5(k-1) (a ratio of
  weighted sums; the mean of per-event ratios is secondary). Horizons run from the pre-event snapshot k-1, the
  env's own timing (a fill on tick k-1's book is seen from tick k on), so h = 0.1 s is P2-B's next snapshot.
  Model (the depletion of the E2 member, benchmarks/t20_members.py: half-life 0.3 s, historical coordinates;
  src/envs/market_impact.py): walk the pre-event book at k-1 for q with the env's walk_market_fill; level j loses
  c_j 0.5^(h / 0.3); D5_model(h) = top-5 of the remaining STATIC pre-event book, i.e. 1 - min(q, D5)/D5 0.5^(h/0.3).
  R_mod(h) = sum w D5_model(h) / sum w D5(k-1). Delta = R_emp - R_mod, overall, by P2-B size bucket (q / typical
  touch, F2 edges) and by the burst's consumed share f = min(q, D5) / D5 (< 0.1, 0.1-0.3, 0.3-0.6, >= 0.6).
  Delta is NOT a clean refill test: bursts cluster (most have another large burst within 5 s), they hit books that
  are already thin, and depth mean-reverts; a static single-burst book has none of these.
  EXPLORATORY (A-13; not in the frozen text):
  - isolated events: no other large burst (q >= 0.5 x touch; P2-B keeps all of these) within 50 intervals either way;
  - control: up to 5,000 random snapshots per day (seed = the day's YYYYMMDD + 7) with no large burst within 50
    intervals either way, a random side; R_ctl(h) unmatched, and matched to the events' state: ten bins of
    D5(k-1) / its mean over the previous 600 snapshots (fixed edges CTL_EDGES), reweighted to the events' w D5(k-1)
    per bin. Delta_adj = Delta - (R_ctl matched - 1);
  - materiality flag: |Delta| >= 0.10 with Holm p < 0.05 within each horizon across the size buckets plus 'all'.
  Events need k >= 1, k - 1 + 50 inside the day and a positive pre-event D5 (dropped events are counted).
P2-E (V1 days; CAL = one calibration archive day, 2025-02-01..05-31, for the smoke run):
  per 1-s depth row (scripts/sim/ob_process.py: cumulative depth within 1 and 2 bps of the mid per side, edges
  inclusive; farthest stored level), the top-20 numeric snapshot at the same time (last row at or before;
  |dt| <= 100 ms). Env extrapolation (lob_execution_env._sweep_fills): beyond the visible levels the book continues
  at the visible density, V (top-20 size) over the span D = |p20 - p1|; so depth to a price distance x from the best
  level is V x / D. Predicted depth within X bps of the mid = V (X mid 1e-4 - |p1 - mid|) / D, used only where that
  distance exceeds D (the band lies beyond the visible levels) and the observed band is uncensored (farthest level
  > X; Amendment 1). This censoring selects sparser books. Used rows with observed depth below V (impossible if the
  two files match) are counted as mismatches.
  Reported per side and band: rows used / censored / inside-visible / mismatched; the ratio of sums obs / pred and
  the mean log ratio, overall and by visible-depth tercile (within-sample cuts; descriptive). Exploratory
  materiality flag (A-14): |mean log ratio| >= log 1.25 with its 95% CI excluding 0.
CIs: day bootstrap, 2,000 resamples, seed 20261209 (§10).
usage: p2ce.py p2c <FITB|V1> <workers> <out.json> [extract_dir]
       p2ce.py p2e <V1|CAL> <workers> <out.json> [cal_numeric cal_depth]
"""
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

import a4_p2_extract as AX  # noqa: E402
from src.data.l2_numeric_format import read_day  # noqa: E402

SEED, NB, ALPHA = 20261209, 2000, 0.05
HL_DEPL = 0.3
HS = (0.1, 0.5, 1.0, 2.0, 5.0)
OFF = tuple(int(round(h * 10)) for h in HS)           # snapshots after k-1
REL_EDGES = [0.1, 0.3, 1.0, 3.0, 10.0]
F_EDGES = [0.1, 0.3, 0.6]
NCTL = 5000
W50, W600 = 50, 600
CTL_EDGES = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.1, 1.5]      # D5(k-1) / trailing 60-s mean, ten bins
MAT_C, MAT_E = 0.10, float(np.log(1.25))
BANDS = (1.0, 2.0)
DEPTH_DIR = "data/raw_simval_bybit/depth/depth-BTCUSDT-{d}.npz"


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def walk(q, sizes):
    """Per-level consumption of a market order of q against sizes (best first), as walk_market_fill."""
    c = np.zeros(len(sizes))
    left = q
    for j, s in enumerate(sizes):
        if left <= 1e-12:
            break
        t = min(left, max(s, 0.0))
        c[j] = t
        left -= t
    return c


def top5_after(sizes, c, d):
    rem = sizes - c * d
    rem = rem[rem > 1e-12]
    return float(rem[:5].sum())


# ------------------------------------------------------------------------------------------------ P2-C
def p2c_day(args):
    path, set_name = args
    with open(path, "rb") as fh:
        r = pickle.load(fh)
    assert r["set"] == set_name and r["driver_md5"] == md5(AX.__file__)
    assert REL_EDGES == json.load(open(AX.F2))["cuts"]["p2b_rel_edges"]
    day = r["day"]
    assert AX.allowed(day)
    lp = AX.PATHS[set_name][0].format(d=day)
    L = read_day(lp)
    bs, as_ = np.asarray(L["bid_sizes"], float), np.asarray(L["ask_sizes"], float)
    n = len(bs)
    B = r["B"]
    k0 = B["k"]
    pre0 = np.where(B["s"] > 0, as_[np.maximum(k0 - 1, 0), :5].sum(1), bs[np.maximum(k0 - 1, 0), :5].sum(1))
    keep = ~B["gap"] & (k0 >= 1) & (k0 - 1 + OFF[-1] < n) & (pre0 > 0)
    k, s, q, w, ttyp = k0[keep], B["s"][keep], B["q"][keep], B["w"][keep], B["ttyp"][keep]
    pre = pre0[keep]
    post = np.stack([np.where(s > 0, as_[k - 1 + o, :5].sum(1), bs[k - 1 + o, :5].sum(1)) for o in OFF], 1)
    dec = np.array([0.5 ** (h / HL_DEPL) for h in HS])
    mod = np.zeros((len(k), len(HS)))
    for i in range(len(k)):
        sz = as_[k[i] - 1] if s[i] > 0 else bs[k[i] - 1]
        c = walk(q[i], sz)
        for j, d in enumerate(dec):
            mod[i, j] = top5_after(sz, c, d)
    f = np.minimum(q, pre) / np.maximum(pre, 1e-12)
    sb = np.searchsorted(REL_EDGES, q / np.maximum(ttyp, 1e-9), side="right")
    fb = np.searchsorted(F_EDGES, f, side="right")
    # large bursts (q >= 0.5 x touch; all retained by P2-B, weight 1), any gap flag: a complete, non-random list
    big = np.unique(B["k"][B["w"] == 1.0])
    near = np.searchsorted(big, k + W50, side="right") - np.searchsorted(big, k - W50, side="left")
    iso = (near - np.isin(k, big)) == 0
    # trailing 60-s mean of the side's D5 over snapshots j-600..j-1 (causal; state for the matched control)
    a5, b5 = as_[:, :5].sum(1), bs[:, :5].sum(1)
    ca, cb = np.r_[0.0, np.cumsum(a5)], np.r_[0.0, np.cumsum(b5)]

    def trail(c_, j_):
        lo = np.maximum(j_ - W600, 0)
        return (c_[j_] - c_[lo]) / np.maximum(j_ - lo, 1)

    st_e = pre / np.maximum(np.where(s > 0, trail(ca, k - 1), trail(cb, k - 1)), 1e-12)
    be = np.searchsorted(CTL_EDGES, st_e, side="right")
    # control: random snapshots with no large burst within 50 intervals either way
    rng = np.random.default_rng(int(day.replace("-", "")) + 7)
    cand = np.arange(2, n - OFF[-1])
    nb_ = np.searchsorted(big, cand + W50, side="right") - np.searchsorted(big, cand - W50, side="left")
    cand = cand[nb_ == 0]
    j = rng.choice(cand, min(NCTL, len(cand)), replace=False) if len(cand) else np.array([], int)
    sd = rng.integers(0, 2, len(j))
    cpre = np.where(sd == 1, as_[j - 1, :5].sum(1), bs[j - 1, :5].sum(1))
    cpost = np.stack([np.where(sd == 1, as_[j - 1 + o, :5].sum(1), bs[j - 1 + o, :5].sum(1)) for o in OFF], 1)
    st_c = cpre / np.maximum(np.where(sd == 1, trail(ca, j - 1), trail(cb, j - 1)), 1e-12)
    bc = np.searchsorted(CTL_EDGES, st_c, side="right")
    nbin = len(CTL_EDGES) + 1
    # per-day sums by group: 'all', size buckets, f buckets
    out = {"day": day, "n_events": int(len(k)), "n_dropped": int((~B["gap"]).sum() - len(k)),
           "n_control": int(len(j)), "g": {}}
    for gname, idx, ng in (("all", np.zeros(len(k), int), 1), ("size", sb, len(REL_EDGES) + 1),
                           ("f", fb, len(F_EDGES) + 1), ("isolated", np.where(iso, 1, 0), 2)):
        Wp = np.bincount(idx, weights=w * pre, minlength=ng)
        We = np.stack([np.bincount(idx, weights=w * post[:, h], minlength=ng) for h in range(len(HS))], 1)
        Wm = np.stack([np.bincount(idx, weights=w * mod[:, h], minlength=ng) for h in range(len(HS))], 1)
        Wr = np.stack([np.bincount(idx, weights=w * post[:, h] / np.maximum(pre, 1e-12), minlength=ng)
                       for h in range(len(HS))], 1)
        Ww = np.bincount(idx, weights=w, minlength=ng)
        out["g"][gname] = {"pre": Wp, "emp": We, "mod": Wm, "ratio_sum": Wr, "w": Ww,
                           "n": np.bincount(idx, minlength=ng),
                           "bin_w": np.stack([np.bincount(be[idx == g], weights=(w * pre)[idx == g], minlength=nbin)
                                              for g in range(ng)])}
    out["ctl"] = {"pre": float(cpre.sum()), "post": cpost.sum(0),
                  "bin_pre": np.bincount(bc, weights=cpre, minlength=nbin),
                  "bin_post": np.stack([np.bincount(bc, weights=cpost[:, h], minlength=nbin)
                                        for h in range(len(HS))], 1),
                  "bin_n": np.bincount(bc, minlength=nbin)}
    return out


def boot_counts(nd):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, nd, (NB, nd))
    return np.stack([np.bincount(r_, minlength=nd) for r_ in idx]).astype(float)


def ci(b):
    return float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def pboot(b):
    b = b[np.isfinite(b)]
    return float(min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)))) if len(b) else float("nan")


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    out = np.empty(len(p))
    run = 0.0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r_) * p[i]))
        out[i] = run
    return out


def r6(x):
    x = float(x)
    return round(x, 6) if np.isfinite(x) else None


def p2c(set_name, workers, outp, exdir):
    days = AX.day_set(set_name)
    if set_name == "V1":                                  # evaluation days only, as p2_score
        bl = json.load(open(AX.BLOCKS))["periods"]["V1"]["blocks"]
        ev = sorted(d for b in bl for d in b["eval"])
        assert set(ev) <= set(days)
        days = ev
    paths = [f"{exdir}/day_{d}.pkl" for d in days]
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(p2c_day, [(p, set_name) for p in paths]))
    C = boot_counts(len(recs))
    one = np.ones((1, len(recs)))
    res = {"set": set_name, "days": days, "rules": __doc__.split("usage:")[0],
           "code_md5": {p: md5(p) for p in ("scripts/sim/p2ce.py", "scripts/sim/a4_p2_extract.py",
                                            "scripts/sim/p2_extract.py", "src/envs/market_impact.py")},
           "horizons_s": HS, "n_events": int(sum(r["n_events"] for r in recs)),
           "n_control": int(sum(r["n_control"] for r in recs)),
           "n_dropped": int(sum(r["n_dropped"] for r in recs)), "groups": {}}
    cp = np.array([r["ctl"]["pre"] for r in recs])
    cq = np.stack([r["ctl"]["post"] for r in recs])
    Rc_pt = (one @ cq)[0] / (one @ cp)[0]
    Rc_bt = (C @ cq) / (C @ cp)[:, None]
    res["control_unmatched"] = [[r6(Rc_pt[h]), *map(r6, ci(Rc_bt[:, h]))] for h in range(len(HS))]
    bp = np.stack([r["ctl"]["bin_pre"] for r in recs])                       # day x bin
    bq = np.stack([r["ctl"]["bin_post"] for r in recs])                      # day x bin x h
    res["control_bin_n"] = np.sum([r["ctl"]["bin_n"] for r in recs], 0).tolist()

    def matched(M, bw):
        """Control R(h) reweighted to the events' w D5(k-1) per state bin (bins without controls dropped)."""
        cw, cpr = M @ bw, M @ bp                                             # resample x bin
        rb = np.einsum("rd,dbh->rbh", M, bq) / np.where(cpr > 0, cpr, np.nan)[:, :, None]
        ok = np.isfinite(rb[:, :, 0])
        cw = np.where(ok, cw, 0.0)
        return np.einsum("rb,rbh->rh", cw, np.where(ok[:, :, None], rb, 0.0)) / cw.sum(1)[:, None]

    for gname in ("all", "size", "f", "isolated"):
        G = {kk: np.stack([r["g"][gname][kk] for r in recs]) for kk in ("pre", "emp", "mod", "ratio_sum", "w", "n",
                                                                        "bin_w")}
        ng = G["pre"].shape[1]
        rows = {}
        pvals = np.full((ng, len(HS)), np.nan)
        for g in range(ng):
            pre_pt, pre_bt = (one @ G["pre"][:, g])[0], C @ G["pre"][:, g]
            rec = {"n": int(G["n"][:, g].sum()), "h": []}
            if rec["n"] == 0:
                rows[f"{gname}:{g}"] = rec
                continue
            mc_pt, mc_bt = matched(one, G["bin_w"][:, g])[0], matched(C, G["bin_w"][:, g])
            for h in range(len(HS)):
                e_pt = (one @ G["emp"][:, g, h])[0] / pre_pt
                m_pt = (one @ G["mod"][:, g, h])[0] / pre_pt
                e_bt = (C @ G["emp"][:, g, h]) / pre_bt
                m_bt = (C @ G["mod"][:, g, h]) / pre_bt
                d_pt, d_bt = e_pt - m_pt, e_bt - m_bt
                a_pt, a_bt = d_pt - (mc_pt[h] - 1), d_bt - (mc_bt[:, h] - 1)
                mr = (one @ G["ratio_sum"][:, g, h])[0] / (one @ G["w"][:, g])[0]
                pvals[g, h] = pboot(d_bt)
                rec["h"].append({"R_emp": [r6(e_pt), *map(r6, ci(e_bt))], "R_mod": [r6(m_pt), *map(r6, ci(m_bt))],
                                 "Delta": [r6(d_pt), *map(r6, ci(d_bt))],
                                 "exploratory_R_ctl_matched": [r6(mc_pt[h]), *map(r6, ci(mc_bt[:, h]))],
                                 "exploratory_Delta_adj": [r6(a_pt), *map(r6, ci(a_bt))],
                                 "mean_of_ratios_emp": r6(mr)})
            rows[f"{gname}:{g}"] = rec
        res["groups"][gname] = rows
        res["groups"][gname + "_p"] = pvals
    # exploratory materiality (A-13): Holm within horizon over size buckets + 'all'
    mat = []
    pa, ps = res["groups"].pop("all_p"), res["groups"].pop("size_p")
    res["groups"].pop("f_p")
    res["groups"].pop("isolated_p")
    res["isolated_labels"] = {"isolated:0": "another large burst within 5 s", "isolated:1": "isolated"}
    for h in range(len(HS)):
        p = np.r_[pa[:, h], ps[:, h]]
        hp = holm(np.where(np.isfinite(p), p, 1.0))
        labs = ["all:0"] + [f"size:{g}" for g in range(ps.shape[0])]
        for lab, ph in zip(labs, hp):
            grp = "all" if lab == "all:0" else "size"
            if not res["groups"][grp][lab]["h"]:
                continue
            dlt = res["groups"][grp][lab]["h"][h]["Delta"][0]
            res["groups"][grp][lab]["h"][h]["p_holm"] = r6(ph)
            if dlt is not None and abs(dlt) >= MAT_C and ph < ALPHA:
                mat.append({"bucket": lab, "h_s": HS[h], "Delta": dlt})
    res["exploratory_material"] = mat
    json.dump(res, open(outp, "w"), allow_nan=False)
    print("wrote", outp, md5(outp))


# ------------------------------------------------------------------------------------------------ P2-E
def p2e_core(L, z):
    """L: the numeric top-20 day (dict of arrays); z: the depth day (dict of arrays). Pure; unit-tested."""
    ts = np.asarray(L["ts"], np.int64)
    bands = list(z["bands_bps"])
    out = {}
    i = np.searchsorted(ts, z["ts"], side="right") - 1
    ok = (i >= 0) & (np.abs(z["ts"] - ts[np.maximum(i, 0)]) <= 100)
    i = i[ok]
    mid = np.asarray(L["mid_price"], float)[i]
    for side, pk, sk, ck, fk in (("bid", "bid_prices", "bid_sizes", "bid_cum", "bid_far_bps"),
                                 ("ask", "ask_prices", "ask_sizes", "ask_cum", "ask_far_bps")):
        P = np.asarray(L[pk], float)[i]
        Sz = np.asarray(L[sk], float)[i]
        V = np.maximum(Sz, 0).sum(1)
        D = np.maximum(np.abs(P[:, -1] - P[:, 0]), 0.1)
        h0 = np.abs(P[:, 0] - mid)
        far = z[fk][ok]
        for X in BANDS:
            col = bands.index(X)
            obs = z[ck][ok][:, col]
            dist = X * mid * 1e-4 - h0
            beyond = dist > D
            unc = far > X
            use = beyond & unc & (V > 0)
            pred = V * dist / D
            out[f"{side}_{X:g}"] = {"rows": int(len(obs)), "inside_visible": int((~beyond).sum()),
                                    "mismatched": int((use & (obs < V * (1 - 1e-9))).sum()),
                                    "censored": int((beyond & ~unc).sum()), "used": int(use.sum()),
                                    "obs": obs[use], "pred": pred[use], "V": V[use]}
    return out


def p2e_day(args):
    day, lp, dp = args
    z = np.load(dp)
    out = p2e_core(read_day(lp), {kk: z[kk] for kk in z.files})
    out["day"] = day
    return out


def p2e(set_name, workers, outp, cal=None):
    if set_name == "V1":
        bl = json.load(open(AX.BLOCKS))["periods"]["V1"]["blocks"]
        days = sorted(d for b in bl for d in b["eval"])
        assert set(days) <= set(AX.day_set("V1")) and all(AX.allowed(d) and d >= "2025-08-21" for d in days)
        args = [(d, AX.PATHS["V1"][0].format(d=d), DEPTH_DIR.format(d=d)) for d in days]
    elif set_name == "CAL":
        days = [os.path.basename(cal[0]).split("BTCUSDT-")[1][:10]]
        assert os.path.basename(cal[1]).split("BTCUSDT-")[1][:10] == days[0], "CAL files are of different days"
        assert "2025-02-01" <= days[0] <= "2025-05-31", "CAL must be a calibration day"
        assert not any("simval" in os.path.realpath(p_) for p_ in cal), "CAL files must not be held-out files"
        args = [(days[0], cal[0], cal[1])]
    else:
        raise SystemExit("p2e day set must be V1 or CAL")
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(p2e_day, args))
    res = {"set": set_name, "days": days, "rules": __doc__.split("usage:")[0],
           "code_md5": {p: md5(p) for p in ("scripts/sim/p2ce.py", "scripts/sim/ob_process.py",
                                            "src/envs/lob_execution_env.py")}, "cells": {}}
    C = boot_counts(len(recs)) if len(recs) > 1 else None
    for side in ("bid", "ask"):
        for X in BANDS:
            key = f"{side}_{X:g}"
            R = [r[key] for r in recs]
            Vall = np.concatenate([x["V"] for x in R]) if any(len(x["V"]) for x in R) else np.array([])
            cuts = list(np.quantile(Vall, [1 / 3, 2 / 3])) if len(Vall) else []
            cell = {k2: int(sum(x[k2] for x in R)) for k2 in ("rows", "inside_visible", "censored", "mismatched", "used")}
            for gname, sel in (("all", None), ("V_tercile", cuts)):
                ng = 1 if sel is None else 3
                for g in range(ng):
                    so, sp, sl, nn = [], [], [], []
                    for x in R:
                        m_ = np.ones(len(x["V"]), bool) if sel is None else \
                            np.searchsorted(cuts, x["V"], side="right") == g
                        so.append(x["obs"][m_].sum())
                        sp.append(x["pred"][m_].sum())
                        lr = np.log(np.maximum(x["obs"][m_], 1e-12) / np.maximum(x["pred"][m_], 1e-12))
                        sl.append(lr.sum())
                        nn.append(m_.sum())
                    so, sp, sl, nn = map(np.array, (so, sp, sl, nn))
                    rec = {"n": int(nn.sum()), "ratio_of_sums": None, "mean_log_ratio": None}
                    if nn.sum() > 0:
                        rec.update({"ratio_of_sums": r6(so.sum() / sp.sum()), "mean_log_ratio": r6(sl.sum() / nn.sum())})
                    if C is not None and nn.sum() > 0:
                        rb = (C @ so) / (C @ sp)
                        lb = (C @ sl) / np.maximum(C @ nn, 1)
                        rec["ratio_of_sums_ci"] = list(map(r6, ci(rb)))
                        rec["mean_log_ratio_ci"] = list(map(r6, ci(lb)))
                        lo, hi = ci(lb)
                        rec["exploratory_material"] = bool(abs(rec["mean_log_ratio"]) >= MAT_E and (lo > 0 or hi < 0))
                    cell[f"{gname}:{g}"] = rec
            cell["V_tercile_cuts"] = [r6(c) for c in cuts]
            res["cells"][key] = cell
    json.dump(res, open(outp, "w"), allow_nan=False)
    print("wrote", outp, md5(outp))


def main():
    mode, set_name, workers, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    assert np.__version__ == "1.26.4"
    if mode == "p2c":
        exdir = sys.argv[5] if len(sys.argv) > 5 else f"/tmp/review_checks/a4/p2_{set_name}"
        p2c(set_name, workers, outp, exdir)
    elif mode == "p2e":
        p2e(set_name, workers, outp, sys.argv[5:7] if set_name == "CAL" else None)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("secs", round(time.time() - t0, 1))
