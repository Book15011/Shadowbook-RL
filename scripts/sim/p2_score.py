"""A4 Pillar 2 scoring (P2-A, P2-B, P2-D) and D1 for Bybit. Frozen spec: prereg §5, §8-§11, Amendments 2 and 4,
5.34 D1; resolutions A-1..A-12 in docs/a4_inventory.md. Nothing is fitted here: every parameter, cut, pressure
coefficient and conformal quantile comes from results/sim/f2_frozen.json (md5 asserted); units come from the frozen
p2_extract definition via a4_p2_extract.py.

Day sets: FITB (smoke run S; FIT-b days, causal sigma / V from T20 as at F2) or V1 (the 91 evaluation days; causal
sigma / V from the V1 day statistics with impact_state.causal_sv, rounded as T20). Two analyses: ALL (every day of
the set) and RANDOM (V1 without the forced stress block 2026-01-29..02-04, Amendment 2.5; for FITB the same days).

Per study x horizon (A_1m, A_5m, B_0 .. B_300s) x target (raw, ctl) x model (p2_models.MODELS) x bucket:
  bias = weighted mean(r - p) (aligned, Amendment 2.1), MAE, RMSE, calibration slope and intercept (weighted OLS of r
  on p), skill vs C = 1 - MSE / MSE_C for C in {E0, SQ-pub, SQ-cal, AL-pub, AL-cal, NE, E2}, relative bucket-mean
  error = bias / predicted mean, conformal coverage, mean width and interval score (alpha = 0.2), IS - IS_NE and
  IS - IS_E2. Weights: 1 for P2-A, the subsample weight for P2-B (as F2).
Buckets (F2 cuts, half-open [lo, hi)): size; P2-B BTC size (0.3-1, 1-3, >= 3; smaller units are in no BTC bucket);
  vol60 and depth5m terciles; P2-A participation |N| / G; spread (1 tick, > 1 tick); size x {vol, depth, spread,
  participation (P2-A)}; all.
CIs: 95% percentile day bootstrap, 2,000 resamples, seed 20261209 (one resample matrix for every statistic, so
  differences across models, targets and horizons are paired).
Tests: bootstrap p = min(1, 2 min(share <= theta0, share >= theta0)). Holm (A-7), primary: within each study x horizon
  x target x model (x comparator) x bucket dimension across its buckets, plus the 'all' bucket as one extra member; the
  size family's bias test also holds the size trend and the DerSimonian-Laird mean (A-9). Sensitivity ('broad'): one
  family across every bucket of the study x horizon x target x model (+ the two pooled tests for bias). Every listed
  weakness says whether it survives the broad family (broad weaknesses are a subset).
Power (Amendment 2.3 / 4.9): per bucket, day means of the residual on days with Kish n >= 3; MDB = 2.8 SD / sqrt(N),
  SD weighted by day weight sums; fewer than 10 such days -> inconclusive. T = max(0.25, 0.25 |predicted mean|) with
  the model's own predicted mean (E2's for E0, and for baselines whose own mean is < 0.25; Amendment 2.2).
  Powered = MDB <= T.
Weakness (§11; candidates E2, E3, E2x0.5, E2x1.5; powered buckets only):
  (i) Holm p(bias = 0) < 0.05 AND |bias| >= 0.25 AND |bias| >= 0.25 |predicted mean|;
  (ii) Holm p(slope in [0.8, 1.25]) < 0.05 AND |intercept + (slope - 1) p_med| >= 0.25, p_med the bucket's weighted
       median prediction (log-histogram, 30 bins per decade, linear interpolation in log);
  (iii) coverage outside [0.75, 0.85] with Holm p(coverage = 0.8) < 0.05 AND IS - IS_NE > 0 with Holm p < 0.05;
  (iv) skill vs NE < 0 with Holm p < 0.05 AND RMSE - RMSE_NE >= 0.25.
"M better than C" in a bucket: Holm skill > 0 on raw AND ctl. Headline (A-8; E2, per study x horizon; Pillar 2's
  headline = both P2-A horizons): for EACH of SQ-cal, AL-cal and NE separately, E2 is better in a majority of the
  powered size buckets (powered for E2 on raw); no powered size bucket where E2 is significantly worse (Holm, raw and
  ctl) than all three; pooled ('all' bucket) IS - IS_NE not significantly > 0 (unadjusted 95%) on raw AND ctl; pooled
  coverage in [0.75, 0.85] on raw AND ctl. Sensitivities: the same-bucket reading (better than all three in a majority
  of buckets) and the broad Holm family. Rule (iv) reads "corresponds to >= 0.25 bps RMSE" as RMSE - RMSE_NE >= 0.25.
  rel_bias = bias / |predicted mean|, with E2's mean when the model's own is < 0.25 (Amendment 2.2; E0 included).
  "Agrees" (§1): the model's predicted bucket mean lies inside the realised mean's 95% CI, per target.
  Validity range (§9.8): per candidate, the powered buckets with no weakness, per target and on both.
Pooled (Amendment 2.4; A-9): (a) the 'all' bucket, tested like any bucket (power from day means); (b) size trend = OLS
  slope of size-bucket bias on the centred bucket index, reported with its MDB = 2.8 x bootstrap SD and Holm p
  (descriptive: no economic threshold per step is frozen); (c) DerSimonian-Laird across size buckets (bucket variances
  from the bootstrap, fixed; mu, tau and EB-shrunken biases recomputed in every resample). A DL weakness (candidates)
  needs Holm p < 0.05 in the size family, MDB = 2.8 x bootstrap SD of mu <= T, and |mu| >= T, with T = max(0.25, 0.25 x
  the predicted mean under the DL weights; E2's if the own is < 0.25); it enters the weakness list as 'pooled:DL_mu'.
  Inconclusive-share check against F2's expected shares (E2, raw; size, vol, size x vol): V1-all against F2's 91-day
  share, V1-random against F2's 84-day share ('V2' in F2, which has 84 days); a deviation if > 10 points above.
Periods (Amendment 2.6; 'all' bucket): coverage, width, interval score per block, stratum and quarter; bias and
  skill per stratum and quarter (descriptive); coverage heterogeneity across blocks (A-9): permutation test (2,000
  permutations of whole days across blocks, seed [20261209, 1]) of the weight-weighted between-block variance, with
  and without the stress block. DESCRIPTIVE (A-11, HET_MODE): daily coverage is serially dependent, so the p-values
  carry no significance claim (results/sim/a4_het_serial_check.json).
Decomposition (§3): SQ-cal vs SQ-pub, AL-cal vs AL-pub, E2 vs AL-cal, E2 vs NE, E3 vs E2 (skill with CIs).
Envelope: realised bucket mean inside [min(E2x0.5, E3), max(E2x1.5, E3)] (bucket means), and inside the expanded
  envelope of 5.33 C4, [min(0.33 x E2, E3), max(E2x1.5, E3)]. Reading rules for the flags: reading_rules (A-12).
D1 (A-4): P2-B lambda(h) = sum w x r(h) / sum w x^2 with x = E2's prediction (the same at every horizon); model paths
  scaled to lambda(300 s); D(h) = lambda(h) - scaled path; Dbar = mean over the four earlier horizons; per size bucket
  and pooled; P2-A lambda per participation bucket, D_p = lambda_p - lambda_all, D_scale = lambda_all(1m) -
  lambda_all(5m). Consistent if the CI lies within +-0.25; weakness if entirely outside; else inconclusive; not
  estimable if lambda(300 s) (P2-B) or lambda_all (P2-A) has a CI containing 0.
usage: p2_score.py <FITB|V1> <workers> <out.json> [extract_dir]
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

import p2_extract as X  # noqa: E402
import p2_models as PM  # noqa: E402
from src.envs import impact_state as IS  # noqa: E402

F2 = "results/sim/f2_frozen.json"
F2_MD5 = "9358a0152bdfc93cc42fc68540fb29d3"
T20 = "results/t20_impact_calib.json"
BLOCKS = "results/sim/a1_blocks.json"
FROZEN_CODE = ("scripts/sim/p2_extract.py", "src/envs/impact_state.py", "src/envs/market_impact.py",
               "src/data/l2_numeric_format.py", "scripts/sim/p2_models.py", "results/t20_impact_calib.json")
SEED, NB, NP, ALPHA, AIS = 20261209, 2000, 2000, 0.05, 0.2
ABS_T, REL_T, MIN_DAYS, MIN_KISH = 0.25, 0.25, 10, 3.0
STRESS_HISTORY = "2026-01-28"
E2X033 = 0.33                           # 5.33 C4 member (Y x 0.33 = 0.4607)
HET_MODE = "descriptive"                # A-11 (a4_het_serial_check.json): daily coverage on FIT-a has lag-1
                                        # autocorrelation 0.53-0.82; under that AR(1) null the day-permutation
                                        # test rejects 81-100% at nominal 5%, so its p-values carry no claim
EB_T = (0.1, 1.0, 5.0, 60.0, 300.0)
MODELS = PM.MODELS
NM = len(MODELS)
MI = {m: i for i, m in enumerate(MODELS)}
CANDIDATES = ("E2", "E3", "E2x0.5", "E2x1.5")
COMPARATORS = ("E0", "SQ-pub", "SQ-cal", "AL-pub", "AL-cal", "NE", "E2")
D1_MODELS = ("E2", "E3", "SQ-cal", "AL-cal", "NE")
HEADLINE_BASE = ("SQ-cal", "AL-cal", "NE")
DECOMP = {"calibration_SQ": ("SQ-cal", "SQ-pub"), "calibration_AL": ("AL-cal", "AL-pub"),
          "structure_E2_vs_ALcal": ("E2", "AL-cal"), "structure_E2_vs_NE": ("E2", "NE"),
          "state_information_E3_vs_E2": ("E3", "E2")}
KEYS = [("A", "1m", None), ("A", "5m", None)] + [("B", h, i) for i, h in enumerate(X.EHN)]
TGS = ("raw", "ctl")
# per-unit sums kept per day x bucket x model (index -> meaning)
ST = ("n", "w", "w2", "wr", "wp", "wrr", "wpp", "wrp", "wae", "wee", "wcov", "wwid", "wis", "wpx")
S_ = {s: i for i, s in enumerate(ST)}
NS = len(ST)
HBINS = np.concatenate([[-np.inf], np.logspace(-3, 3, 181), [np.inf]])   # prediction histogram (bps), 30 per decade


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


DRIVER = "scripts/sim/a4_p2_extract.py"


def check_extract(r, path, set_name, now):
    """Stale-extract and day-set checks for every pickle read (evaluation and history days)."""
    assert r["code_md5"] == now["frozen"], f"stale extract {path}"
    assert r["driver_md5"] == now["driver"], f"{path} was written by another version of {DRIVER}"
    assert r["set"] == set_name, f"{path} was extracted for {r['set']}"


# ------------------------------------------------------------------------------------------------ buckets
def families(study, cuts, U):
    """[(name, index array (-1 = in no bucket), n buckets)] for one study x horizon."""
    size = U["size"]
    sb = np.searchsorted(cuts["size"], size, side="right")
    nsb = len(cuts["size"]) + 1
    vb = np.searchsorted(cuts["vol60_terciles"], U["vol60"], side="right")
    db = np.searchsorted(cuts["depth5m_terciles"], U["depth5m"], side="right")
    spb = np.where(U["spread1"], 0, 1)
    out = [("all", np.zeros(len(size), int), 1), ("size", sb, nsb), ("vol", vb, 3), ("depth", db, 3),
           ("spread", spb, 2), ("size_x_vol", sb * 3 + vb, nsb * 3), ("size_x_depth", sb * 3 + db, nsb * 3),
           ("size_x_spread", sb * 2 + spb, nsb * 2)]
    if study == "A":
        pb = np.searchsorted(cuts["participation"], U["part"], side="right")
        out += [("part", pb, 5), ("size_x_part", sb * 5 + pb, nsb * 5)]
    else:
        bb = np.searchsorted(cuts["btc"], U["Q"], side="right") - 1          # < 0.3 BTC -> -1 (no BTC bucket)
        out += [("btc", bb, len(cuts["btc"]))]
    return out, sb, vb


def layout(study, nsb):
    names = [("all", 1), ("size", nsb), ("vol", 3), ("depth", 3), ("spread", 2), ("size_x_vol", nsb * 3),
             ("size_x_depth", nsb * 3), ("size_x_spread", nsb * 2)]
    names += [("part", 5), ("size_x_part", nsb * 5)] if study == "A" else [("btc", 3)]
    off, o = {}, 0
    for n, k in names:
        off[n] = (o, k)
        o += k
    return off, o            # o = number of real buckets; slot o collects units in no bucket (dropped)


# ------------------------------------------------------------------------------------------------ one day
def _ctx():
    f2 = json.load(open(F2))
    return f2


def units(r, study, hname, hi, sc, vc):
    U = r["A"][hname] if study == "A" else r["B"]
    if study == "A":
        sg = np.where(np.abs(U["N"]) > 1e-9, np.sign(U["N"]), 0.0)
        Q, dm, w = np.abs(U["N"]), U["dm"].astype(float), np.ones(len(U["N"]))
        size = Q / vc
    else:
        sg, Q, dm, w = U["s"].astype(float), U["q"], U["dm"][:, hi].astype(float), U["w"]
        size = U["q"] / np.maximum(U["ttyp"], 1e-9)
    g = np.maximum(U["g60"], 1e-9)
    keep = (~U["gap"]) & (sg != 0)
    M = {"sg": sg[keep], "Q": Q[keep], "dm": dm[keep], "w": w[keep], "size": size[keep],
         "obi": U["obi"][keep], "f5n": U["f5"][keep] / g[keep], "f60n": U["f60"][keep] / g[keep],
         "depth5m": U["depth5m"][keep], "vol60": U["vol60"][keep], "gross5m": U["gross5m"][keep],
         "hour": U["hour"][keep].astype(int), "spread1": U["spread1"][keep]}
    if study == "A":
        M["part"] = U["part"][keep]
    return M, int(U["gap"].sum()), int(((~U["gap"]) & (sg == 0)).sum())


def day_stats(args):
    """Per-day sums for every study x horizon x target x model x bucket, plus prediction histograms (candidates)."""
    path, sc, vc, set_name, now = args
    with open(path, "rb") as fh:
        r = pickle.load(fh)
    check_extract(r, path, set_name, now)
    f2 = _ctx()
    P = f2["params"]
    out = {"day": r["day"], "S": {}, "H": {}, "counts": {}}
    for study, hname, hi in KEYS:
        key = f"{study}_{hname}"
        M, xg, xz = units(r, study, hname, hi, sc, vc)
        n = len(M["w"])
        cuts = dict(f2["cuts"][key])
        cuts["participation"] = f2["cuts"]["participation_edges"]
        cuts["btc"] = f2["cuts"]["p2b_btc_edges"]
        fams, sb, vb = families(study, cuts, M)
        off, nbk = layout(study, len(cuts["size"]) + 1)
        I = np.empty((n, len(fams)), dtype=np.int64)
        for j, (nm, idx, k) in enumerate(fams):
            o, kk = off[nm]
            assert kk == k
            I[:, j] = np.where(idx >= 0, o + idx, nbk)
        Ir = I.ravel()
        nslot = nbk + 1
        pz = np.array(f2["pressure"][key]["coef"])
        pp = np.column_stack([M["obi"], M["f5n"], M["f60n"]]) @ pz
        targets = {"raw": M["sg"] * M["dm"], "ctl": M["sg"] * (M["dm"] - pp)}
        z = IS.state_z({"depth5m": M["depth5m"], "vol60": M["vol60"], "gross5m": M["gross5m"], "hour": M["hour"]},
                       np.arange(n), P["E3"]["ref"])
        t_s = (X.HB[hname] / 10.0) if study == "A" else EB_T[hi]
        sig, V = np.full(n, sc), np.full(n, vc)
        w = M["w"]
        nf = len(fams)
        S = np.zeros((2, NM, nslot, NS))
        H = np.zeros((2, len(CANDIDATES), nslot, len(HBINS) - 1), dtype=np.float32)
        x_e2 = PM.predict("E2", P, study, None, M["Q"], sig, V)
        for ti, tg in enumerate(TGS):
            rr = targets[tg]
            cell = f2["cells"][key][tg]
            for mi, model in enumerate(MODELS):
                p = PM.predict(model, P, study, cell, M["Q"], sig, V, z=z, t_s=t_s, sb=sb)
                q = f2["conformal"][key][tg][model]
                q10 = np.full(n, q["all"]["q10"])
                q90 = np.full(n, q["all"]["q90"])
                for s_ in range(len(cuts["size"]) + 1):
                    for v_ in range(3):
                        c = q.get(f"{s_}|{v_}")
                        if c is not None:
                            m_ = (sb == s_) & (vb == v_)
                            q10[m_], q90[m_] = c["q10"], c["q90"]
                lo, hi_ = p + q10, p + q90
                e = rr - p
                cov = ((rr >= lo) & (rr <= hi_)).astype(float)
                wid = hi_ - lo
                isc = wid + (2.0 / AIS) * (np.maximum(lo - rr, 0.0) + np.maximum(rr - hi_, 0.0))
                vals = (np.ones(n), w, w * w, w * rr, w * p, w * rr * rr, w * p * p, w * rr * p, w * np.abs(e),
                        w * e * e, w * cov, w * wid, w * isc, w * p * x_e2)
                for si, v in enumerate(vals):
                    S[ti, mi, :, si] = np.bincount(Ir, weights=np.repeat(v, nf), minlength=nslot)
                if model in CANDIDATES:
                    ci = CANDIDATES.index(model)
                    pb = np.clip(np.searchsorted(HBINS, p, side="right") - 1, 0, len(HBINS) - 2)
                    flat = Ir * (len(HBINS) - 1) + np.repeat(pb, nf)
                    H[ti, ci] = np.bincount(flat, weights=np.repeat(w, nf),
                                            minlength=nslot * (len(HBINS) - 1)).reshape(nslot, -1)
        out["S"][key] = S[:, :, :nbk]
        out["H"][key] = H[:, :, :nbk]
        out["counts"][key] = {"units": n, "excluded_gap": xg, "excluded_zero_flow": xz, "weight": float(w.sum())}
    out["n_snap"], out["share_spread1"] = r["n_snap"], r.get("share_spread1")
    return out


# ------------------------------------------------------------------------------------------------ statistics
def derive(X_):
    """X_[..., NS] sums -> dict of statistics (same leading shape)."""
    g = lambda s: X_[..., S_[s]]  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        w = g("w")
        o = {"w": w, "n": g("n"), "kish": w ** 2 / g("w2"), "real_mean": g("wr") / w, "pred_mean": g("wp") / w,
             "bias": (g("wr") - g("wp")) / w, "mae": g("wae") / w, "mse": g("wee") / w,
             "cov": g("wcov") / w, "width": g("wwid") / w, "iscore": g("wis") / w}
        o["rmse"] = np.sqrt(o["mse"])
        den = w * g("wpp") - g("wp") ** 2
        o["slope"] = np.where(np.abs(den) > 1e-12 * np.maximum(w * g("wpp"), 1e-300),
                              (w * g("wrp") - g("wp") * g("wr")) / den, np.nan)
        o["intercept"] = (g("wr") - o["slope"] * g("wp")) / w
        o["rel_bias"] = o["bias"] / np.abs(o["pred_mean"])
        o["lam_e2"] = g("wrp") / g("wpp")          # meaningful for the E2 slice: sum w x r / sum w x^2
        o["pathx"] = g("wpx")                      # sum w p_M x_E2 (D1 paths), divided later by sum w x^2
    return o


def ci(b):
    b = np.asarray(b, float)
    with np.errstate(all="ignore"):
        lo = np.nanpercentile(b, 2.5, axis=0)
        hi = np.nanpercentile(b, 97.5, axis=0)
    return lo, hi


def pboot(b, theta0=0.0):
    b = np.asarray(b, float)
    ok = np.isfinite(b)
    k = np.maximum(ok.sum(0), 1)
    le = np.where(ok, b <= theta0, False).sum(0) / k
    ge = np.where(ok, b >= theta0, False).sum(0) / k
    p = np.minimum(1.0, 2.0 * np.minimum(le, ge))
    return np.where(ok.sum(0) > 0, p, np.nan)


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out
    o = ok[np.argsort(p[ok])]
    m = len(o)
    run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (m - j) * p[i]))
        out[i] = run
    return out


def wmedian_hist(h):
    """Weighted median from a prediction histogram (HBINS), interpolated linearly in log10."""
    tot = h.sum()
    if tot <= 0:
        return np.nan
    c = np.cumsum(h) / tot
    j = int(np.searchsorted(c, 0.5))
    lo, hi = HBINS[j], HBINS[j + 1]
    if not np.isfinite(lo):
        return float(hi)
    if not np.isfinite(hi):
        return float(lo)
    c0 = c[j - 1] if j else 0.0
    f = (0.5 - c0) / max(c[j] - c0, 1e-300)
    return float(10 ** (np.log10(lo) + f * (np.log10(hi) - np.log10(lo))))


def r6(x):
    if x is None:
        return None
    x = float(x)
    return round(x, 6) if np.isfinite(x) else None


# ------------------------------------------------------------------------------------------------ main analysis
def load(set_name, workers, exdir):
    assert md5(F2) == F2_MD5, "f2_frozen.json changed"
    f2 = json.load(open(F2))
    now = {"frozen": {p: md5(p) for p in FROZEN_CODE[:4]}, "driver": md5(DRIVER)}
    for p in FROZEN_CODE:
        assert md5(p) == f2["code_md5"][p], f"{p} differs from the code frozen at F2"
    if set_name == "FITB":
        days = list(f2["days"]["fit_b"])
        csv = json.load(open(T20))["frozen_params"]["causal_sv"]
        sv = {d: (csv[d][0], csv[d][1]) for d in days}
        meta = {d: {"block": "FITB", "stratum": "FITB", "quarter": "2025-Q2", "random": True} for d in days}
        sv_note = "T20 causal_sv (as F2)"
    elif set_name == "V1":
        bl = json.load(open(BLOCKS))["periods"]["V1"]["blocks"]
        days, meta = [], {}
        for b in bl:
            for d in b["eval"]:
                q = f"{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}"
                meta[d] = {"block": b["history"], "stratum": str(b["stratum"]), "quarter": q,
                           "random": b["history"] != STRESS_HISTORY}
                days.append(d)
        allday = sorted({b["history"] for b in bl} | set(days))
        assert len(days) == 91 and all("2025-08-21" <= d <= "2026-02-28" for d in allday)
        ds = {}
        for d in allday:
            with open(f"{exdir}/day_{d}.pkl", "rb") as fh:
                r = pickle.load(fh)
            check_extract(r, f"{exdir}/day_{d}.pkl", set_name, now)
            ds[d] = (r["sigma_d"], r["v_d"])
        sv = {}
        for d in days:
            s, v, _ = IS.causal_sv(d, ds)
            sv[d] = (round(s, 8), round(v, 3))
        sv_note = "V1 day statistics (p2_extract sigma_d / v_d), impact_state.causal_sv defaults, T20 rounding"
    else:
        raise SystemExit("day set must be FITB or V1")
    days = sorted(days)
    paths = [f"{exdir}/day_{d}.pkl" for d in days]
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(day_stats, [(p, sv[d][0], sv[d][1], set_name, now) for p, d in zip(paths, days)]))
    assert [x["day"] for x in recs] == days
    return f2, days, meta, sv, sv_note, recs


def analyse(f2, days, meta, recs, mask, C, nlab):
    """One analysis (ALL or RANDOM) on the days where mask is True. C = bootstrap day counts (NB x n_selected)."""
    sel = np.where(mask)[0]
    res = {"n_days": int(len(sel)), "keys": {}}
    one = np.ones((1, len(sel)))
    lam_all_boot = {}
    for study, hname, hi in KEYS:
        key = f"{study}_{hname}"
        nsb = len(f2["cuts"][key]["size"]) + 1
        off, nbk = layout(study, nsb)
        Sd = np.stack([recs[i]["S"][key] for i in sel])               # days x 2 x NM x nbk x NS
        Hs = np.sum([recs[i]["H"][key] for i in sel], axis=0)          # 2 x ncand x nbk x bins
        kr = {"units": int(sum(recs[i]["counts"][key]["units"] for i in sel)),
              "excluded_gap": int(sum(recs[i]["counts"][key]["excluded_gap"] for i in sel)),
              "excluded_zero_flow": int(sum(recs[i]["counts"][key]["excluded_zero_flow"] for i in sel)),
              "targets": {}}
        for ti, tg in enumerate(TGS):
            T = Sd[:, ti]                                              # days x NM x nbk x NS
            flat = T.reshape(len(sel), -1)
            Xp = (one @ flat).reshape(NM, nbk, NS)
            Xb = (C @ flat).reshape(NB, NM, nbk, NS)
            pt = derive(Xp)
            bt = derive(Xb)
            dd = derive(T)                                             # per day
            tr = {"buckets": {}, "families": {}}
            # ---------- power per model x bucket
            mdb = np.full((NM, nbk), np.nan)
            ndays_b = np.zeros((NM, nbk), int)
            for mi in range(NM):
                for b in range(nbk):
                    ok = dd["kish"][:, mi, b] >= MIN_KISH
                    ndays_b[mi, b] = int(ok.sum())
                    if ok.sum() >= MIN_DAYS:
                        m_ = dd["bias"][ok, mi, b]
                        ww = dd["w"][ok, mi, b]
                        sd = np.sqrt(np.average((m_ - np.average(m_, weights=ww)) ** 2, weights=ww))
                        mdb[mi, b] = 2.8 * sd / np.sqrt(ok.sum())
            pm_e2 = pt["pred_mean"][MI["E2"]]
            pm_ref = np.where(np.abs(pt["pred_mean"]) < ABS_T, np.abs(pm_e2)[None, :], np.abs(pt["pred_mean"]))
            thr = np.maximum(ABS_T, REL_T * pm_ref)
            powered = np.isfinite(mdb) & (mdb <= thr)
            with np.errstate(divide="ignore", invalid="ignore"):
                rel_pt = pt["bias"] / pm_ref                       # Amendment 2.2: E2's mean when the own mean < 0.25
                rel_bt = bt["bias"] / pm_ref[None]
            # ---------- comparisons and tests (bootstrap arrays NB x NM x nbk)
            skill_pt, skill_bt = {}, {}
            for c in COMPARATORS:
                ci_ = MI[c]
                with np.errstate(divide="ignore", invalid="ignore"):
                    skill_pt[c] = 1.0 - pt["mse"] / pt["mse"][ci_][None, :]
                    skill_bt[c] = 1.0 - bt["mse"] / bt["mse"][:, ci_][:, None, :]
            dis_ne_pt = pt["iscore"] - pt["iscore"][MI["NE"]][None, :]
            dis_ne_bt = bt["iscore"] - bt["iscore"][:, MI["NE"]][:, None, :]
            dis_e2_pt = pt["iscore"] - pt["iscore"][MI["E2"]][None, :]
            dis_e2_bt = bt["iscore"] - bt["iscore"][:, MI["E2"]][:, None, :]
            p_bias = pboot(bt["bias"])
            p_cov = pboot(bt["cov"], 0.8)
            p_dis = pboot(dis_ne_bt)
            lo_s, hi_s = pboot(bt["slope"], 0.8), pboot(bt["slope"], 1.25)
            p_slope = np.where(pt["slope"] < 0.8, lo_s, np.where(pt["slope"] > 1.25, hi_s, 1.0))
            p_skill = {c: pboot(skill_bt[c]) for c in COMPARATORS}
            # ---------- pooled size-family statistics (Amendment 2.4; A-9): size trend and DerSimonian-Laird mean
            o, k = off["size"]
            a_all = off["all"][0]
            xs = np.arange(k) - (k - 1) / 2
            pool = {}
            p_trend, p_dl = np.full(NM, np.nan), np.full(NM, np.nan)
            for m in MODELS:
                mi = MI[m]
                bb = bt["bias"][:, mi, o:o + k]
                bp = pt["bias"][mi, o:o + k]
                ok_ = np.all(np.isfinite(bb), 1)
                if not np.all(np.isfinite(bp)) or ok_.sum() < 2:
                    pool[m] = None
                    continue
                trend_pt = float(np.sum(xs * bp) / np.sum(xs * xs))
                trend_bt = np.sum(xs[None, :] * bb[ok_], 1) / np.sum(xs * xs)
                v = np.maximum(np.var(bb[ok_], axis=0), 1e-12)
                wv = 1.0 / v
                cdl = wv.sum() - (wv ** 2).sum() / wv.sum()

                def dl(B_):                                   # B_: R x k bucket biases -> mu, tau, shrunken
                    mu0 = (B_ @ wv) / wv.sum()
                    Qs = ((B_ - mu0[:, None]) ** 2) @ wv
                    t2 = np.maximum(0.0, (Qs - (k - 1)) / cdl)
                    ws = 1.0 / (v[None, :] + t2[:, None])
                    mu = (ws * B_).sum(1) / ws.sum(1)
                    shr = mu[:, None] + (t2[:, None] / (t2[:, None] + v[None, :])) * (B_ - mu[:, None])
                    return mu, np.sqrt(t2), shr
                mu_p, tau_p, shr_p = (a[0] for a in dl(bp[None, :]))
                mus, taus, shs = dl(bb[ok_])
                ws_p = 1.0 / (v + tau_p ** 2)
                pm_dl = abs(float(np.sum(ws_p * pt["pred_mean"][mi, o:o + k]) / ws_p.sum()))
                pm_dl_src = "own"
                if pm_dl < ABS_T:                             # Amendment 2.2: E2's mean, weighted the same way
                    pm_dl = abs(float(np.sum(ws_p * pm_e2[o:o + k]) / ws_p.sum()))
                    pm_dl_src = "E2"
                thr_dl = max(ABS_T, REL_T * pm_dl)
                mdb_dl, mdb_tr = 2.8 * float(np.std(mus)), 2.8 * float(np.std(trend_bt))
                p_trend[mi], p_dl[mi] = float(pboot(trend_bt)), float(pboot(mus))
                pool[m] = {"trend": (trend_pt, *ci(trend_bt)), "mdb_trend": mdb_tr,
                           "mu": (mu_p, *ci(mus)), "tau": (tau_p, *ci(taus)), "mdb_dl": mdb_dl, "thr_dl": thr_dl,
                           "pm_dl": pm_dl, "pm_dl_src": pm_dl_src, "powered_dl": bool(mdb_dl <= thr_dl),
                           "shr": [(shr_p[j], *ci(shs[:, j])) for j in range(k)]}
            extra_b = np.column_stack([p_trend, p_dl])        # joins the size family's bias Holm (A-9)

            def holm_fam(p, extra=None):
                """A-7 primary: one family per bucket dimension (+ the 'all' bucket; + pooled tests in 'size')."""
                out = np.full_like(p, np.nan)
                ex = None if extra is None else np.full_like(extra, np.nan)
                for fam, (o_, k_) in off.items():
                    if fam == "all":
                        continue
                    for mi in range(NM):
                        pp_ = np.r_[p[mi, o_:o_ + k_], p[mi, a_all]]
                        if fam == "size" and extra is not None:
                            pp_ = np.r_[pp_, extra[mi]]
                        h = holm(pp_)
                        out[mi, o_:o_ + k_] = h[:k_]
                        if fam == "size":
                            out[mi, a_all] = h[k_]
                            if extra is not None:
                                ex[mi] = h[k_ + 1:]
                return out, ex

            def holm_broad(p, extra=None):
                """A-7 sensitivity: one family across every bucket of the study x horizon x target x model."""
                out = np.full_like(p, np.nan)
                ex = None if extra is None else np.full_like(extra, np.nan)
                for mi in range(NM):
                    pp_ = p[mi] if extra is None else np.r_[p[mi], extra[mi]]
                    h = holm(pp_)
                    out[mi] = h[:nbk]
                    if extra is not None:
                        ex[mi] = h[nbk:]
                return out, ex
            HM = {}
            for hn, fn in (("primary", holm_fam), ("broad", holm_broad)):
                hb_, hx_ = fn(p_bias, extra_b)
                HM[hn] = {"bias": hb_, "pooled": hx_, "cov": fn(p_cov)[0], "dis": fn(p_dis)[0],
                          "slope": fn(p_slope)[0], "skill": {c: fn(p_skill[c])[0] for c in COMPARATORS}}
            # slope rule's implied cost error at the weighted median prediction
            pmed = np.full((NM, nbk), np.nan)
            for ci_, m in enumerate(CANDIDATES):
                for b in range(nbk):
                    pmed[MI[m], b] = wmedian_hist(Hs[ti, ci_, b])
            cost_err = pt["intercept"] + (pt["slope"] - 1.0) * pmed

            # ---------- weaknesses (candidates, powered buckets)
            def weak_flags(h):
                wk = {}
                for m in CANDIDATES:
                    mi = MI[m]
                    pmn = np.abs(pt["pred_mean"][mi])
                    w1 = powered[mi] & (h["bias"][mi] < ALPHA) & (np.abs(pt["bias"][mi]) >= ABS_T) & \
                        (np.abs(pt["bias"][mi]) >= REL_T * pmn)
                    w2 = powered[mi] & (h["slope"][mi] < ALPHA) & (np.abs(cost_err[mi]) >= ABS_T)
                    w3 = powered[mi] & ((pt["cov"][mi] < 0.75) | (pt["cov"][mi] > 0.85)) & (h["cov"][mi] < ALPHA) & \
                        (dis_ne_pt[mi] > 0) & (h["dis"][mi] < ALPHA)
                    w4 = powered[mi] & (skill_pt["NE"][mi] < 0) & (h["skill"]["NE"][mi] < ALPHA) & \
                        (pt["rmse"][mi] - pt["rmse"][MI["NE"]] >= ABS_T)
                    wk[m] = {"i_bias": w1, "ii_slope": w2, "iii_intervals": w3, "iv_skill": w4}
                return wk
            weak, weak_b = weak_flags(HM["primary"]), weak_flags(HM["broad"])
            hb_, hc_, hs_, hd_ = (HM["primary"][x] for x in ("bias", "cov", "slope", "dis"))
            hk_ = HM["primary"]["skill"]
            # ---------- bucket table
            lab = {}
            for fam, (o_, k_) in off.items():
                for j in range(k_):
                    lab[o_ + j] = f"{fam}:{j}"
            ens_lo = np.minimum(pt["pred_mean"][MI["E2x0.5"]], pt["pred_mean"][MI["E3"]])
            ens_hi = np.maximum(pt["pred_mean"][MI["E2x1.5"]], pt["pred_mean"][MI["E3"]])
            # 5.33 C4: E2x0.33 = E2 with Y x 0.33; bucket means are linear in Y, so its mean is 0.33 x E2's
            ens_lo33 = np.minimum(E2X033 * pt["pred_mean"][MI["E2"]], pt["pred_mean"][MI["E3"]])
            rm_lo, rm_hi = ci(bt["real_mean"][:, 0])
            for b in range(nbk):
                rec = {"n": int(pt["n"][0, b]), "w": r6(pt["w"][0, b]), "kish": r6(pt["kish"][0, b]),
                       "real_mean": r6(pt["real_mean"][0, b]), "real_mean_ci": [r6(rm_lo[b]), r6(rm_hi[b])],
                       "envelope": [r6(ens_lo[b]), r6(ens_hi[b])],
                       "inside_envelope": bool(ens_lo[b] <= pt["real_mean"][0, b] <= ens_hi[b])
                       if np.isfinite(pt["real_mean"][0, b]) else None,
                       "envelope_expanded": [r6(ens_lo33[b]), r6(ens_hi[b])],
                       "inside_envelope_expanded": bool(ens_lo33[b] <= pt["real_mean"][0, b] <= ens_hi[b])
                       if np.isfinite(pt["real_mean"][0, b]) else None, "models": {}}
                for m in MODELS:
                    mi = MI[m]
                    q = {}
                    for s_ in ("pred_mean", "bias", "mae", "rmse", "slope", "intercept", "cov", "width", "iscore"):
                        lo, hi = ci(bt[s_][:, mi, b])
                        q[s_] = [r6(pt[s_][mi, b]), r6(lo), r6(hi)]
                    lo, hi = ci(rel_bt[:, mi, b])
                    q["rel_bias"] = [r6(rel_pt[mi, b]), r6(lo), r6(hi)]
                    q["rel_bias_ref"] = "own" if abs(pt["pred_mean"][mi, b]) >= ABS_T else "E2"
                    q["slope"] = q["slope"] if m not in ("E0",) else [None, None, None]
                    pmb = pt["pred_mean"][mi, b]
                    q["agrees"] = bool(rm_lo[b] <= pmb <= rm_hi[b]) if np.isfinite(rm_lo[b]) else None   # §1
                    q["p_holm"] = {"bias": r6(hb_[mi, b]), "cov": r6(hc_[mi, b]), "slope": r6(hs_[mi, b]),
                                   "is_vs_ne": r6(hd_[mi, b])}
                    q["skill"] = {}
                    for c in COMPARATORS:
                        if c == m:
                            continue
                        lo, hi = ci(skill_bt[c][:, mi, b])
                        q["skill"][c] = [r6(skill_pt[c][mi, b]), r6(lo), r6(hi), r6(hk_[c][mi, b])]
                    lo, hi = ci(dis_ne_bt[:, mi, b])
                    q["is_minus_ne"] = [r6(dis_ne_pt[mi, b]), r6(lo), r6(hi)]
                    lo, hi = ci(dis_e2_bt[:, mi, b])
                    q["is_minus_e2"] = [r6(dis_e2_pt[mi, b]), r6(lo), r6(hi)]
                    q["mdb"], q["threshold"], q["powered"] = r6(mdb[mi, b]), r6(thr[mi, b]), bool(powered[mi, b])
                    q["n_days_power"] = int(ndays_b[mi, b])
                    if m in CANDIDATES:
                        q["p_med"], q["cost_err_at_median"] = r6(pmed[mi, b]), r6(cost_err[mi, b])
                        q["weakness"] = [kk for kk, vv in weak[m].items() if vv[b]]
                        q["weakness_broad_holm"] = [kk for kk, vv in weak_b[m].items() if vv[b]]
                    rec["models"][m] = q
                tr["buckets"][lab[b]] = rec
            # ---------- inputs for the headline (E2, size family)
            tr["_internal"] = {"hk": {hn: HM[hn]["skill"] for hn in HM}, "skill_pt": skill_pt, "powered": powered,
                               "off": off, "dis_ne_pt": dis_ne_pt, "cov": pt["cov"], "p_dis_unadj": p_dis}
            # ---------- pooled (Amendment 2.4)
            pooled = {}
            for m in MODELS:
                mi = MI[m]
                lo, hi = ci(bt["bias"][:, mi, a_all])
                pmn = abs(pt["pred_mean"][mi, a_all])
                pw = {"all_bucket_bias": [r6(pt["bias"][mi, a_all]), r6(lo), r6(hi)],
                      "all_bucket_p_holm": r6(hb_[mi, a_all]), "all_bucket_pred_mean": r6(pmn),
                      "all_bucket_powered": bool(powered[mi, a_all])}
                P_ = pool[m]
                if P_ is not None:
                    pw.update({"size_trend_per_step": list(map(r6, P_["trend"])), "size_trend_mdb": r6(P_["mdb_trend"]),
                               "size_trend_p_holm": r6(HM["primary"]["pooled"][mi, 0]),
                               "dl_mu": list(map(r6, P_["mu"])), "dl_mu_p_holm": r6(HM["primary"]["pooled"][mi, 1]),
                               "dl_mu_p_holm_broad": r6(HM["broad"]["pooled"][mi, 1]),
                               "dl_mdb": r6(P_["mdb_dl"]), "dl_threshold": r6(P_["thr_dl"]),
                               "dl_pred_mean": r6(P_["pm_dl"]), "dl_pred_mean_source": P_["pm_dl_src"],
                               "dl_powered": P_["powered_dl"], "dl_tau": list(map(r6, P_["tau"])),
                               "dl_shrunken": [list(map(r6, x)) for x in P_["shr"]]})
                if m in CANDIDATES:
                    pw["pooled_weakness_all_bucket"] = bool("i_bias" in tr["buckets"]["all:0"]["models"][m]["weakness"])
                    for hn, tag in (("primary", ""), ("broad", "_broad_holm")):
                        pw["pooled_weakness_dl" + tag] = bool(
                            P_ is not None and P_["powered_dl"] and HM[hn]["pooled"][mi, 1] < ALPHA
                            and abs(P_["mu"][0]) >= P_["thr_dl"])
                pooled[m] = pw
            tr["pooled"] = pooled
            # ---------- inconclusive share vs F2 (E2, raw)
            if tg == "raw":
                inc = {}
                for fam in ("size", "vol", "size_x_vol"):
                    o2, k2 = off[fam]
                    share = float(np.mean(~powered[MI["E2"], o2:o2 + k2]))
                    exp_ = f2["power"][key][fam][f"share_inconclusive_{nlab}"]
                    inc[fam] = {"observed": r6(share), "expected_F2": exp_, "expected_F2_N": nlab,
                                "deviation_over_10pp": bool(share - exp_ > 0.10)}
                tr["inconclusive_share"] = inc
            # ---------- decomposition (bucket-level skill of a vs b, with CIs)
            dec = {}
            for nm, (a, b2) in DECOMP.items():
                ia, ib = MI[a], MI[b2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    s_pt = 1.0 - pt["mse"][ia] / pt["mse"][ib]
                    s_bt = 1.0 - bt["mse"][:, ia] / bt["mse"][:, ib]
                lo, hi = ci(s_bt)
                dec[nm] = {lab[b]: [r6(s_pt[b]), r6(lo[b]), r6(hi[b])] for b in range(nbk)
                           if lab[b].split(":")[0] in ("all", "size", "vol", "depth")}
            tr["decomposition"] = dec
            # ---------- D1 inputs kept for later (E2 slice)
            ie2 = MI["E2"]
            tr["_d1"] = {"off": off, "wrp_pt": Xp[ie2, :, S_["wrp"]], "wpp_pt": Xp[ie2, :, S_["wpp"]],
                         "wpx_pt": Xp[:, :, S_["wpx"]], "wrp_bt": Xb[:, ie2, :, S_["wrp"]].copy(),
                         "wpp_bt": Xb[:, ie2, :, S_["wpp"]].copy(), "wpx_bt": Xb[:, :, :, S_["wpx"]].copy()}
            del Xb
            kr["targets"][tg] = tr
        res["keys"][key] = kr
    # ---------- headline per study x horizon (A-8)
    head = {}
    for study, hname, hi in KEYS:
        key = f"{study}_{hname}"
        R_, C_ = res["keys"][key]["targets"]["raw"]["_internal"], res["keys"][key]["targets"]["ctl"]["_internal"]
        o, k = R_["off"]["size"]
        a_ = R_["off"]["all"][0]
        ie2 = MI["E2"]
        pw = R_["powered"][ie2, o:o + k]
        npw = int(pw.sum())
        is_ok = [not (T_["dis_ne_pt"][ie2, a_] > 0 and T_["p_dis_unadj"][ie2, a_] < ALPHA) for T_ in (R_, C_)]
        covs = [float(T_["cov"][ie2, a_]) for T_ in (R_, C_)]
        cov_ok = all(0.75 <= c_ <= 0.85 for c_ in covs)
        hd = {"powered_size_buckets": npw, "is_not_significantly_worse_than_ne_raw_ctl": is_ok,
              "pooled_coverage_raw_ctl": [r6(c_) for c_ in covs], "coverage_within_5pp_raw_ctl": bool(cov_ok)}
        for hn in ("primary", "broad"):
            better, worse, all3 = {}, np.ones(k, bool), np.ones(k, bool)
            for c in HEADLINE_BASE:
                sk_r, sk_c = R_["skill_pt"][c][ie2, o:o + k], C_["skill_pt"][c][ie2, o:o + k]
                hr, hc = R_["hk"][hn][c][ie2, o:o + k], C_["hk"][hn][c][ie2, o:o + k]
                ok_ = (sk_r > 0) & (hr < ALPHA) & (sk_c > 0) & (hc < ALPHA)
                better[c] = int((ok_ & pw).sum())
                all3 &= ok_
                worse &= (sk_r < 0) & (hr < ALPHA) & (sk_c < 0) & (hc < ALPHA)
            maj = bool(npw > 0 and all(v_ > npw / 2 for v_ in better.values()))
            nworse = int((worse & pw).sum())
            hd[hn] = {"better_than": better, "majority_each": maj,
                      "better_than_all_three_same_bucket": int((all3 & pw).sum()),
                      "majority_same_bucket": bool(npw > 0 and int((all3 & pw).sum()) > npw / 2),
                      "significantly_worse_than_all_three": nworse,
                      "claim_supported": bool(maj and nworse == 0 and all(is_ok) and cov_ok)}
        hd["claim_supported"] = hd["primary"]["claim_supported"]
        head[key] = hd
    head["pillar2_headline_P2A_both_horizons"] = bool(head["A_1m"]["claim_supported"] and
                                                      head["A_5m"]["claim_supported"])
    res["headline_E2"] = head
    # ---------- D1 (A-4)
    res["d1"] = d1(res)
    # ---------- weakness list
    wl = []
    for key, kr in res["keys"].items():
        for tg, tr in kr["targets"].items():
            for lab_, rec in tr["buckets"].items():
                for m in CANDIDATES:
                    for wk in rec["models"][m].get("weakness", []):
                        wl.append({"key": key, "target": tg, "bucket": lab_, "model": m, "rule": wk,
                                   "survives_broad_holm": wk in rec["models"][m]["weakness_broad_holm"],
                                   "bias": rec["models"][m]["bias"], "slope": rec["models"][m]["slope"],
                                   "cov": rec["models"][m]["cov"]})
            for m in CANDIDATES:
                pm_ = tr["pooled"][m]
                if pm_.get("pooled_weakness_dl"):
                    wl.append({"key": key, "target": tg, "bucket": "pooled:DL_mu", "model": m, "rule": "i_bias",
                               "survives_broad_holm": bool(pm_.get("pooled_weakness_dl_broad_holm")),
                               "bias": pm_["dl_mu"], "slope": None, "cov": None})
    res["weaknesses"] = wl
    vr = {}
    for m in CANDIDATES:
        vr[m] = {}
        for key, kr in res["keys"].items():
            ok = {tg: [b for b, rec in tr["buckets"].items()
                       if rec["models"][m]["powered"] and not rec["models"][m]["weakness"]]
                  for tg, tr in kr["targets"].items()}
            ok["both"] = [b for b in ok["raw"] if b in ok["ctl"]]
            vr[m][key] = ok
    res["validity_range"] = vr
    for kr in res["keys"].values():
        for tr in kr["targets"].values():
            tr.pop("_internal", None)
            tr.pop("_d1", None)
    return res


def verdict(lo, hi, est_ok=True):
    if not est_ok:
        return "not estimable"
    if lo is None or hi is None:
        return "inconclusive"
    if -ABS_T <= lo and hi <= ABS_T:
        return "consistent"
    if lo > ABS_T or hi < -ABS_T:
        return "weakness"
    return "inconclusive"


def d1(res):
    out = {"B": {}, "A": {}}
    bkeys = [f"B_{h}" for h in X.EHN]
    for tg in TGS:
        D = {k: res["keys"][k]["targets"][tg]["_d1"] for k in bkeys}
        off = D[bkeys[0]]["off"]
        assert all(D[kk]["off"] == off for kk in bkeys)
        o, k = off["size"]
        groups = {"pooled": [off["all"][0]], **{f"size:{j}": [o + j] for j in range(k)}}
        tb = {}
        for gname, idx in groups.items():
            j = idx[0]
            lam_pt = np.array([D[kk]["wrp_pt"][j] / D[kk]["wpp_pt"][j] for kk in bkeys])
            lam_bt = np.stack([D[kk]["wrp_bt"][:, j] / D[kk]["wpp_bt"][:, j] for kk in bkeys], 1)   # NB x 5
            l3lo, l3hi = ci(lam_bt[:, -1])
            est = bool(l3lo > 0 or l3hi < 0)
            g = {"lambda": [[r6(lam_pt[h]), *map(r6, (ci(lam_bt[:, h])[0], ci(lam_bt[:, h])[1]))]
                            for h in range(5)], "estimable": est, "models": {}}
            for m in D1_MODELS:
                mi = MI[m]
                path_pt = np.array([D[kk]["wpx_pt"][mi, j] / D[kk]["wpp_pt"][j] for kk in bkeys])
                path_bt = np.stack([D[kk]["wpx_bt"][:, mi, j] / D[kk]["wpp_bt"][:, j] for kk in bkeys], 1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    sc_pt = path_pt * lam_pt[-1] / path_pt[-1]
                    sc_bt = path_bt * (lam_bt[:, -1] / path_bt[:, -1])[:, None]
                Dh_pt, Dh_bt = lam_pt - sc_pt, lam_bt - sc_bt
                Db_pt, Db_bt = Dh_pt[:4].mean(), Dh_bt[:, :4].mean(1)
                lo, hi = ci(Db_bt)
                g["models"][m] = {"D_h": [[r6(Dh_pt[h]), r6(ci(Dh_bt[:, h])[0]), r6(ci(Dh_bt[:, h])[1])]
                                          for h in range(5)],
                                  "Dbar": [r6(Db_pt), r6(lo), r6(hi)],
                                  "verdict": verdict(r6(lo), r6(hi), est)}
            tb[gname] = g
        out["B"][tg] = tb
        # P2-A: participation profile and scale difference
        ta = {}
        lam_all = {}
        for hname in ("1m", "5m"):
            kk = f"A_{hname}"
            Dk = res["keys"][kk]["targets"][tg]["_d1"]
            offa = Dk["off"]
            a0 = offa["all"][0]
            la_pt = Dk["wrp_pt"][a0] / Dk["wpp_pt"][a0]
            la_bt = Dk["wrp_bt"][:, a0] / Dk["wpp_bt"][:, a0]
            lam_all[hname] = (la_pt, la_bt)
            llo, lhi = ci(la_bt)
            est = bool(llo > 0 or lhi < 0)
            op, kp = offa["part"]
            prof = {}
            for j in range(kp):
                lp_pt = Dk["wrp_pt"][op + j] / Dk["wpp_pt"][op + j]
                lp_bt = Dk["wrp_bt"][:, op + j] / Dk["wpp_bt"][:, op + j]
                lo, hi = ci(lp_bt - la_bt)
                prof[f"part:{j}"] = {"lambda": [r6(lp_pt), *map(r6, ci(lp_bt))],
                                     "D_p": [r6(lp_pt - la_pt), r6(lo), r6(hi)], "verdict": verdict(r6(lo), r6(hi), est)}
            ta[kk] = {"lambda_all": [r6(la_pt), r6(llo), r6(lhi)], "estimable": est, "participation": prof}
        dpt = lam_all["1m"][0] - lam_all["5m"][0]
        lo, hi = ci(lam_all["1m"][1] - lam_all["5m"][1])
        ta["D_scale_1m_minus_5m"] = {"D": [r6(dpt), r6(lo), r6(hi)],
                                     "verdict": verdict(r6(lo), r6(hi), ta["A_1m"]["estimable"] and
                                                        ta["A_5m"]["estimable"])}
        out["A"][tg] = ta
    return out


def het_stat(W_, C_):
    cb = C_ / W_
    cbar = C_.sum(-1) / W_.sum(-1)
    return (W_ * (cb - cbar[..., None]) ** 2).sum(-1) / W_.sum(-1)


def het_test(Sd, labels, blocks, rng_h):
    lab0 = np.array([blocks.index(x) for x in labels])
    perms = np.stack([rng_h.permutation(lab0) for _ in range(NP)])                       # NP x days
    oh = (perms[:, :, None] == np.arange(len(blocks))[None, None, :]).astype(float)     # NP x days x B
    oh0 = (lab0[:, None] == np.arange(len(blocks))[None, :]).astype(float)
    het = {"mode": HET_MODE, "blocks": blocks}
    for mname in MODELS:
        mi = MI[mname]
        wd, cd = Sd[:, mi, S_["w"]], Sd[:, mi, S_["wcov"]]
        T0 = float(het_stat(wd @ oh0, cd @ oh0))
        Tp = het_stat(np.einsum("d,pdb->pb", wd, oh), np.einsum("d,pdb->pb", cd, oh))
        het[mname] = {"stat": r6(T0), "p_perm": r6((1 + np.sum(Tp >= T0)) / (1 + NP)), "n_perm": NP,
                      "coverage_by_block": [r6(x) for x in (cd @ oh0) / (wd @ oh0)]}
    return het


def periods(f2, days, meta, recs, rng_h):
    """Amendment 2.6: per block / stratum / quarter on the 'all' bucket; coverage heterogeneity across blocks."""
    out = {}
    for key in [f"{s}_{h}" for s, h, _ in KEYS]:
        kout = {}
        for ti, tg in enumerate(TGS):
            Sd = np.stack([r["S"][key][ti, :, 0, :] for r in recs])      # days x NM x NS ('all' bucket = slot 0)
            tout = {}
            for dim in ("block", "stratum", "quarter"):
                labs = sorted({meta[d][dim] for d in days})
                dd = {}
                for L in labs:
                    m_ = np.array([meta[d][dim] == L for d in days])
                    st = derive(Sd[m_].sum(0))
                    rec = {"n_days": int(m_.sum())}
                    for mname in MODELS:
                        mi = MI[mname]
                        rec[mname] = {"cov": r6(st["cov"][mi]), "width": r6(st["width"][mi]),
                                      "iscore": r6(st["iscore"][mi])}
                        if dim != "block":
                            rec[mname]["bias"] = r6(st["bias"][mi])
                            with np.errstate(divide="ignore", invalid="ignore"):
                                rec[mname]["skill_vs_NE"] = r6(1 - st["mse"][mi] / st["mse"][MI["NE"]])
                                rec[mname]["skill_vs_E0"] = r6(1 - st["mse"][mi] / st["mse"][MI["E0"]])
                    dd[L] = rec
                tout[dim] = dd
            # heterogeneity of coverage across blocks (A-9, A-11): permutation test, whole days shuffled across blocks;
            # statistic = weight-weighted between-block variance; all blocks, and without the stress block
            for tag, keep_d in (("", [True] * len(days)),
                                ("_without_stress_block", [meta[d]["block"] != STRESS_HISTORY for d in days])):
                idx_d = np.where(keep_d)[0]
                blocks = sorted({meta[days[i]]["block"] for i in idx_d})
                if len(blocks) < 2:
                    continue
                tout["coverage_heterogeneity_blocks" + tag] = het_test(Sd[idx_d], [meta[days[i]]["block"]
                                                                                  for i in idx_d], blocks, rng_h)
            kout[tg] = tout
        out[key] = kout
    return out


REL_EDGES_B = [0.1, 0.3, 1.0, 3.0, 10.0]
READING = {   # A-12 (user, 2026-12-11): how the flags may be worded in the report
    "is_not_significantly_worse_than_ne_raw_ctl": "no statistically demonstrated deterioration in interval score; this is "
                                          "not demonstrated non-inferiority (no margin is tested)",
    "validity_range": "powered buckets with no demonstrated weakness; this is not positive evidence of accuracy",
    "agrees": "empirical consistency with the raw or pressure-controlled response; not causal validation",
    "coverage_heterogeneity_blocks": "descriptive (A-11): the permutation test assumes exchangeable days, and daily "
                                     "coverage is serially dependent; no significance claim",
    "coverage_heterogeneity_blocks_without_stress_block": "as coverage_heterogeneity_blocks",
    "pooled:DL_mu": "DerSimonian-Laird pooled bias across size buckets: assumes normal bucket effects around one mean, with "
             "bootstrap variances held fixed; read with the 'all' bucket, the bucket estimates and the size trend"}


def main():
    set_name, workers, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    assert np.__version__ == "1.26.4", f"numpy {np.__version__}: the frozen bootstrap draws need numpy 1.26.4"
    exdir = sys.argv[4] if len(sys.argv) > 4 else f"/tmp/review_checks/a4/p2_{set_name}"
    t0 = time.time()
    f2, days, meta, sv, sv_note, recs = load(set_name, workers, exdir)
    assert f2["cuts"]["p2b_rel_edges"] == REL_EDGES_B
    assert HET_MODE == json.load(open("results/sim/a4_het_serial_check.json"))["HET_MODE"] == "descriptive"
    assert f2["seeds"]["bootstrap"] == SEED and f2["seeds"]["bootstrap_resamples"] == NB
    rng = np.random.default_rng(SEED)
    rng_h = np.random.default_rng([SEED, 1])
    res = {"set": set_name, "days": days, "causal_sv": {d: list(sv[d]) for d in days}, "causal_sv_source": sv_note,
           "f2_md5": F2_MD5, "code_md5": {p: md5(p) for p in (*FROZEN_CODE, DRIVER, "scripts/sim/p2_score.py")},
           "numpy_version": np.__version__, "rules": __doc__.split("usage:")[0], "reading_rules": READING,
           "analyses": {}}
    for nm, mask in (("ALL", np.ones(len(days), bool)), ("RANDOM", np.array([meta[d]["random"] for d in days]))):
        n = int(mask.sum())
        idx = rng.integers(0, n, (NB, n))
        C = np.stack([np.bincount(r_, minlength=n) for r_ in idx]).astype(float)
        res["analyses"][nm] = analyse(f2, days, meta, recs, mask, C, "V1" if nm == "ALL" else "V2")
        if nm == "RANDOM":
            for kr in res["analyses"][nm]["keys"].values():
                for tr in kr["targets"].values():
                    tr["buckets"] = {b: v for b, v in tr["buckets"].items() if b.split(":")[0] in ("all", "size")}
        print(f"{nm}: {n} days, {round(time.time() - t0)}s", flush=True)
    res["periods"] = periods(f2, days, meta, recs, rng_h)
    res["counts_by_day"] = {r["day"]: {k: v for k, v in r["counts"].items()} for r in recs}
    res["share_spread1_by_day"] = {r["day"]: r["share_spread1"] for r in recs}
    res["secs"] = round(time.time() - t0, 1)
    with open(out, "w") as fh:
        json.dump(res, fh, allow_nan=False)
    print("wrote", out, md5(out), res["secs"], "s")


if __name__ == "__main__":
    main()
