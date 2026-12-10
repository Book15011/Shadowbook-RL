"""Pillar 3 pre-freeze checks C1-C3 (user review 2026-12-10, "Part A validation: decisions and open questions before
the Pillar 3 freeze"). Reads ONLY the April-May per-metaorder table written by scripts/sim/p3_calib.py v3
(meta_cal_final2.npz) and the bp conversion results/sim/p3_amp_mmi_bp.json. No June-or-later data.

Paired loss: d_i = w_i l_i, l_i = (y_i - base_i)^2 - (y_i - model_i)^2. The estimate is the weighted mean in v5 units,
theta = c * sum_i w_i l_i / sum_i w_i, with c = mean(w) on the estimand's full April-May sample (a fixed constant), so
on the full sample theta = mean_i d_i exactly as in p3_calib (> 0 favours the model). The ratio (Hajek) form matters
only for leave-out estimates and the jackknife / bootstrap: removing a cluster removes its weight from the
denominator, not its row count. Cross-fit exactly as p3_calib.power_cost: amplitudes fitted by WLS through the origin on one month with the
estimand's weights and applied to the other month; E0 = 0; NE = weighted size-quintile means of the training month;
SQ-cal = refit E2. "zero-refit" applies amplitude 1 (the Bybit-calibrated E2 / E3).

Estimands (C1):
  (i)    current: w = wN = 1 / max(b, b_floor), primary sample.
  (ii)   account-balanced: w_i = wN_i / W_m(i) * W / M, with W_m the sum of wN over master m's metaorders (both
         months), M the number of masters and W the total of wN: equal total weight per master, noise weights within
         a master, same total weight as (i).
  (iii)  account-balanced within the institutional regime (inst flag), normalised within that subset.
  (i-inst) current weights within the institutional regime (reference only).

Inference for theta (an intercept-only WLS of l on 1 with weights w; scores w_i (l_i - theta), all in v5 units):
  dimensions G = coordinated-account clusters (p3_calib's union-find: masters sharing an exact (t0, t1) >= 2 times),
  H = UTC days, GH = their intersection.
  with omega = w / c (sum omega = N on the full sample): CV1: V_C = C/(C-1) sum_c (sum_{i in c} (d_i - theta omega_i))^2
  / (sum omega)^2.  CV3 (delete-one-cluster jackknife centred at theta): (C-1)/C sum_c (theta_(c) - theta)^2 with
  theta_(c) = (sum d - sum_c d) / (sum omega - sum_c omega).  Two-way: V_G + V_H - V_GH; if that is below either one-way value it is
  replaced by the larger one-way value (MacKinnon, Nielsen & Webb, summclust paper, sec. 6, eq. 34).
  Jackknife CIs (95% and 90%): theta +- t_{min(G,H)-1} sqrt(two-way CV3).
  Wild cluster bootstrap: WCR (null imposed), Rademacher weights drawn at ONE dimension, t-statistic with the two-way
  CV1 (the recipe of MNW 2021, JBES, as summarised in the summclust paper, sec. 6); B = 9,999; CI by test
  inversion on a grid of +-12 SE (step 0.005 SE; widened to +-60 SE if needed, else reported unbounded); the bounds
  are the outermost accepted points. Run with the weights on days (the fewest clusters) and on account
  clusters (the most unbalanced); "the WCB interval" is the wider of the two. Flag `_degenerate`: a non-contiguous
  acceptance set, or a half-width below 0.8 x z x the two-way CV1 SE (the ratio is reported as `_hw_over_z_se_cv1`).
  Reported CI (amendment 5.33 C1, `ci95_conservative`): the outermost bounds of the jackknife CI and both WCR CIs.
  `se_conservative` (used only to scale the C2 / C3 projections) = max(CV3 two-way SE, WCB half-width / 1.96).

C1 adoption rule (user, 2026-12-10; thresholds as given):
  reliable(estimand) = effective clusters >= 30 (Kish over the clusters' total estimand weight)
                       AND the jackknife and WCB 95% CI widths within 25% (max / min <= 1.25)
                       AND |theta(without the 3 largest clusters) - theta| < half the 95% CI half-width
                       (evaluated on the primary comparison E2 vs E0 refit; the CI = the reported CI, i.e. the
                       outermost bounds of the jackknife and both WCR CIs).
  institutional coverage adequate = (iii) has >= 30 effective clusters and >= 100 masters.
  (ii) reliable and coverage adequate -> adopt (ii) as primary, (i) secondary.
  (ii) reliable, coverage inadequate  -> adopt (ii), state the limitation.
  (ii) not reliable                   -> keep (i) as primary and report the limitation ("no further metric changes").
  Robustness (reported): leave-largest and leave-three-largest estimates keep the sign AND lie inside the
  full-sample 95% CI.

C2 power (frozen-amplitude design): June-August predictions use lambda = the amplitude fitted on all of April-May.
  If the true June-August amplitude is a (E2 units), the expected gain over E0 is (2a - lambda) lambda S2 with
  S2 = mean(w x_E2^2). Meaningful effect: a* = max(lambda, 0.25) (the calibrated amplitude, or the 0.25 MMI if
  larger), delta* = (2a* - lambda) lambda S2. SE for K = 3 months: two-way CV3 variances of month 4, month 5 and
  both give A + B / K (A = max(2 v45 - v1, 0), B = max(v1 - A, 0), as p3_calib), scaled by (conservative SE / CV3 SE) on April-May, where
  the conservative SE = max(CV3 two-way SE, WCB 95% half-width / 1.96). Power = Phi(delta* / SE_K3 - 1.96).
C3 P-1 margin (EMA draft EMA/301654/2025: sec. 5, two-sided 95% CIs for non-inferiority and equivalence; sec. 8,
  margin pre-specified; symmetric +-m): m = 0.0625 S2, the squared-error penalty of a systematic cost error of 0.25 x E2 (the MMI); in bp
  0.25 x the E2 cost of the benchmark orders. Reported: the largest possible |d| if either model were exactly true,
  mean(w (p_E3 - p_SQ)^2) (cross-fit), so it is visible whether the margin is reachable at all.
Optional 4th argument (v6, user 2026-12-10 third review): an npz with `inst`, the institutional flag recomputed by
p3_inst_v2.py (same rule, Bybit benchmark with the env's frozen V_D); it replaces the table's flag.
usage: p3_estimand.py <meta_cal_final2.npz> <p3_amp_mmi_bp.json> <out_json> [inst_v2.npz]
"""
import collections
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np

SEED = 20261211
B = 9999
Z975, Z95, Z80 = 1.959964, 1.644854, 0.841621
MAY1 = int(datetime(2026, 5, 1, tzinfo=timezone.utc).timestamp() * 1000)
SH = ("E2", "E3")
COMPS = {"E2 vs E0 (refit)": ("E0", "E2", True), "E3 vs E0 (refit)": ("E0", "E3", True),
         "P-1 E3 vs SQ-cal": ("SQ-cal", "E3", True), "P-2 E3 vs NE": ("NE", "E3", True),
         "P-3 E2 vs NE": ("NE", "E2", True),
         "E2 vs E0 (zero-refit)": ("E0", "E2", False), "E3 vs E0 (zero-refit)": ("E0", "E3", False)}
PRIMARY = "E2 vs E0 (refit)"


def tq(df, z=Z975):
    assert df >= 3, df
    """Student-t quantile matching the normal quantile z (Cornish-Fisher expansion; error < 1e-4 for df >= 10, 4e-3 at df = 3)."""
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    g4 = (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def kish(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def clusters(K, gm, t0, t1):
    """p3_calib's coordinated-account clusters on the sample K (masters sharing an exact (t0, t1) >= 2 times)."""
    par = {}

    def root_(x):
        while par.get(x, x) != x:
            par[x] = par.get(par[x], par[x])
            x = par[x]
        return x
    oo = K[np.lexsort((t1[K], t0[K]))]
    brk = np.r_[True, (t0[oo][1:] != t0[oo][:-1]) | (t1[oo][1:] != t1[oo][:-1])]
    gst = np.nonzero(brk)[0]
    gen = np.r_[gst[1:], len(oo)]
    pc = collections.Counter()
    for a_, c_ in zip(gst, gen):
        ms = np.unique(gm[oo[a_:c_]])
        if len(ms) > 1:
            for i_ in range(len(ms)):
                for j_ in range(i_ + 1, len(ms)):
                    pc[(int(ms[i_]), int(ms[j_]))] += 1
    for (ma, mb), cnt in pc.items():
        if cnt >= 2:
            ra, rb = root_(ma), root_(mb)
            if ra != rb:
                par[max(ra, rb)] = min(ra, rb)
    return np.array([root_(int(m)) for m in gm], dtype=np.int64)


def crossfit(idx, y, w, x, xq, mo):
    """Cross-fit predictions on rows idx. Returns test-fold predictions per model and the fold amplitudes."""
    n = len(idx)
    pr = {k: np.zeros(n) for k in ("E0", "E2", "E3", "SQ-cal", "NE", "E2_z", "E3_z")}
    amps = {k: [] for k in SH}
    yk, wk, mk, qk = y[idx], w[idx], mo[idx], xq[idx]
    for a_, b_ in ((4, 5), (5, 4)):
        tr, te = mk == a_, mk == b_
        for k in SH:
            xs = x[k][idx]
            lam = np.sum(wk[tr] * xs[tr] * yk[tr]) / np.sum(wk[tr] * xs[tr] ** 2)
            amps[k].append(float(lam))
            pr[k][te] = lam * xs[te]
            pr[k + "_z"][te] = xs[te]
        cuts = np.quantile(qk[tr], [0.2, 0.4, 0.6, 0.8])
        btr, bte = np.searchsorted(cuts, qk[tr], "right"), np.searchsorted(cuts, qk[te], "right")
        means = np.array([np.sum(wk[tr][btr == j] * yk[tr][btr == j]) / np.sum(wk[tr][btr == j]) for j in range(5)])
        pr["NE"][te] = means[bte]
    pr["SQ-cal"] = pr["E2"]
    return pr, amps


def dvec(idx, y, w, pr, comp):
    bb, mm, refit = COMPS[comp]
    pm = pr[mm] if refit else pr[mm + "_z"]
    return w[idx] * ((y[idx] - pr[bb]) ** 2 - (y[idx] - pm) ** 2)


class TwoWay:
    """Cluster sums for an intercept-only statistic with two clustering dimensions (dense G x H cell matrices)."""

    def __init__(self, g, h, omega):
        self.gi = np.unique(g, return_inverse=True)[1]
        self.hi = np.unique(h, return_inverse=True)[1]
        self.G, self.H = int(self.gi.max() + 1), int(self.hi.max() + 1)
        self.om = np.asarray(omega, float)
        assert np.all(self.om > 0)
        self.N = float(self.om.sum())              # total weight (= row count when omega has mean 1)
        self.cell = self.gi * self.H + self.hi
        self.n_c = np.bincount(self.cell, self.om, minlength=self.G * self.H).reshape(self.G, self.H)
        self.cnt_c = np.bincount(self.cell, minlength=self.G * self.H).reshape(self.G, self.H)
        self.C = int(np.sum(self.cnt_c > 0))

    def sums(self, v):
        return np.bincount(self.cell, v, minlength=self.G * self.H).reshape(self.G, self.H)

    def theta(self, d):
        return float(d.sum() / self.N)

    def cv1(self, d):
        N, th = self.N, self.theta(d)
        U = self.sums(d - th * self.om)
        vg = self.G / (self.G - 1) * np.sum(U.sum(1) ** 2) / N ** 2
        vh = self.H / (self.H - 1) * np.sum(U.sum(0) ** 2) / N ** 2
        vgh = self.C / (self.C - 1) * np.sum(U ** 2) / N ** 2
        return {"G": float(vg), "H": float(vh), "GH": float(vgh), "2W": float(max(vg + vh - vgh, vg, vh))}

    def cv3(self, d):
        N, th = self.N, self.theta(d)
        S = self.sums(d)
        n = self.n_c
        out = {}
        for lab, Sc, nc, C in (("G", S.sum(1), n.sum(1), self.G), ("H", S.sum(0), n.sum(0), self.H),
                               ("GH", S[n > 0], n[n > 0], self.C)):
            tho = (d.sum() - Sc) / (N - nc)
            out[lab] = float((C - 1) / C * np.sum((tho - th) ** 2))
            if lab == "G":
                out["_theta_minus_g"] = tho
        out["2W"] = float(max(out["G"] + out["H"] - out["GH"], out["G"], out["H"]))
        return out

    def wcr(self, d, dim, rng, alpha_list=(0.05, 0.10), Bn=B, chunk=500):
        """WCR wild cluster bootstrap, Rademacher weights at dimension `dim` ('H' days or 'G' clusters), t with the
        two-way CV1, CI by test inversion. All bootstrap quantities are affine / quadratic in delta = theta - theta0,
        so each replication is stored as 11 coefficients (p, q and (Saa, Sab, Sbb) for G, H, GH)."""
        N, th = self.N, self.theta(d)
        U = self.sums(d - th * self.om)             # cell sums of unrestricted scores
        n = self.n_c
        fG, fH, fC = self.G / (self.G - 1), self.H / (self.H - 1), self.C / (self.C - 1)
        nD = self.H if dim == "H" else self.G
        coef = np.empty((Bn, 11))
        # per-D aggregates for the GH terms (Rademacher: v^2 = 1)
        ax = 0 if dim == "H" else 1
        UD, nD_ = U.sum(ax), n.sum(ax)
        Un_D, nn_D = (U * n).sum(ax), (n * n).sum(ax)
        sUU, sUn, snn = np.sum(U * U), np.sum(U * n), np.sum(n * n)
        ng, nh = n.sum(1), n.sum(0)
        for s in range(0, Bn, chunk):
            m = min(chunk, Bn - s)
            v = rng.choice(np.array([-1.0, 1.0]), size=(m, nD))
            p = v @ UD / N
            q = v @ nD_ / N
            if dim == "H":
                ag = v @ U.T - p[:, None] * ng[None, :]          # (m, G)
                bg = v @ n.T - q[:, None] * ng[None, :]
                ah = v * U.sum(0)[None, :] - p[:, None] * nh[None, :]
                bh = v * nh[None, :] - q[:, None] * nh[None, :]
            else:
                ag = v * U.sum(1)[None, :] - p[:, None] * ng[None, :]
                bg = v * ng[None, :] - q[:, None] * ng[None, :]
                ah = v @ U - p[:, None] * nh[None, :]
                bh = v @ n - q[:, None] * nh[None, :]
            vUn, vnn = v @ Un_D, v @ nn_D
            c = coef[s:s + m]
            c[:, 0], c[:, 1] = p, q
            c[:, 2], c[:, 3], c[:, 4] = (ag ** 2).sum(1), (ag * bg).sum(1), (bg ** 2).sum(1)
            c[:, 5], c[:, 6], c[:, 7] = (ah ** 2).sum(1), (ah * bh).sum(1), (bh ** 2).sum(1)
            c[:, 8] = sUU - 2 * p * vUn + p * p * snn
            c[:, 9] = sUn - q * vUn - p * vnn + p * q * snn
            c[:, 10] = snn - 2 * q * vnn + q * q * snn
        se_obs = math.sqrt(self.cv1(d)["2W"])

        def tstar(delta):
            p, q = coef[:, 0], coef[:, 1]
            vg = fG * (coef[:, 2] + 2 * delta * coef[:, 3] + delta ** 2 * coef[:, 4]) / N ** 2
            vh = fH * (coef[:, 5] + 2 * delta * coef[:, 6] + delta ** 2 * coef[:, 7]) / N ** 2
            vc = fC * (coef[:, 8] + 2 * delta * coef[:, 9] + delta ** 2 * coef[:, 10]) / N ** 2
            v2 = np.maximum(np.maximum(vg + vh - vc, vg), vh)
            return (p + delta * q) / np.sqrt(np.maximum(v2, 1e-300))

        out = {"dim": dim, "B": Bn, "se_cv1_2w": se_obs, "p_value_theta0_eq_0": float(np.mean(
            np.abs(tstar(th)) >= abs(th) / se_obs))}
        for al in alpha_list:
            for span, step in ((12.0, 0.005), (60.0, 0.02)):
                grid = np.arange(-span, span + 1e-9, step) * se_obs
                pv = np.array([np.mean(np.abs(tstar(dl)) >= abs(dl) / se_obs) for dl in grid])
                acc = np.nonzero(pv > al)[0]          # outermost accepted points (the set may be non-contiguous)
                lo_edge, hi_edge = acc[-1] == len(grid) - 1, acc[0] == 0
                edge = lo_edge or hi_edge
                if not edge:
                    break
            # theta0 = theta - delta: the largest accepted delta gives the lower bound
            out[f"ci_{1 - al:.2f}"] = [-math.inf if lo_edge else float(th - grid[acc[-1]]),
                                       math.inf if hi_edge else float(th - grid[acc[0]])]
            out[f"ci_{1 - al:.2f}_unbounded_at_60se"] = bool(edge)
            out[f"ci_{1 - al:.2f}_accept_set_contiguous"] = bool(np.all(np.diff(acc) == 1))
            hw_ = (out[f"ci_{1 - al:.2f}"][1] - out[f"ci_{1 - al:.2f}"][0]) / 2
            zq = Z975 if al == 0.05 else Z95
            # degenerate: a nearly discrete t* (few effective clusters in the bootstrap dimension)
            out[f"ci_{1 - al:.2f}_hw_over_z_se_cv1"] = float(hw_ / (zq * se_obs))
            out[f"ci_{1 - al:.2f}_degenerate"] = bool((not np.all(np.diff(acc) == 1)) or hw_ < 0.8 * zq * se_obs)
        out["_tstar"] = tstar
        return out


def selfcheck(tw, d):
    """Brute-force check of the coefficient algebra on a few replications and deltas."""
    N, th = tw.N, tw.theta(d)
    for dim in ("H", "G"):
        nD = tw.H if dim == "H" else tw.G
        r = tw.wcr(d, dim, np.random.default_rng(1), alpha_list=(), Bn=3, chunk=3)
        vv = np.random.default_rng(1).choice(np.array([-1.0, 1.0]), size=(3, nD))
        lab = tw.hi if dim == "H" else tw.gi
        for delta in (-0.3 * r["se_cv1_2w"], 0.0, 0.7 * r["se_cv1_2w"]):
            th0 = th - delta
            ts = r["_tstar"](delta)
            for b in range(3):
                ds = th0 * tw.om + vv[b][lab] * (d - th0 * tw.om)
                ref = (tw.theta(ds) - th0) / math.sqrt(tw.cv1(ds)["2W"])
                assert abs(ref - ts[b]) < 1e-7 * max(1, abs(ref)), (dim, delta, b, ref, ts[b])
    return True


def main(npz, mmi_json, outp, inst_npz=None):
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    z = np.load(npz)
    keep, t0, t1 = z["keep"], z["t0"], z["t1"]
    gm, gday, y, wN, inst = z["master"], z["day"], z["y"], z["wN"], z["inst"]
    if inst_npz is not None:
        inst = np.load(inst_npz)["inst"]
        assert inst.shape == z["inst"].shape and inst.dtype == bool
    x = {"E2": z["pred_E2"], "E3": z["pred_E3"]}
    xq = z["Q"] / z["V"]
    mo = np.where(t0 < MAY1, 4, 5)
    assert np.all(t0[keep] >= int(datetime(2026, 4, 1, tzinfo=timezone.utc).timestamp() * 1000))
    assert np.all(t1[keep] < int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)), "June data"
    K = np.nonzero(keep)[0]
    gcl = clusters(K, gm, t0, t1)
    with open(mmi_json) as fh:
        mmi = json.load(fh)
    e2bp = {q: mmi["by_parent_btc"][q]["E2_cost_bps_p10_p50_p90"][1] for q in ("5", "20", "50")}
    out = {"definition": __doc__.split("usage:")[0].strip(), "inputs_md5": {}, "seed": SEED, "B": B,
           "n_primary": int(len(K)), "clusters_primary": int(len(np.unique(gcl[K]))),
           "masters_primary": int(len(np.unique(gm[K]))), "e2_cost_bps_p50_300s": e2bp}
    for p_ in (npz, mmi_json, __file__) + ((inst_npz,) if inst_npz else ()):
        with open(p_, "rb") as fh:
            out["inputs_md5"][p_.split("/")[-1]] = hashlib.md5(fh.read()).hexdigest()

    def weights(sel, balanced):
        w = np.zeros(len(y))
        if not balanced:
            w[sel] = wN[sel]
            return w
        mi = np.unique(gm[sel], return_inverse=True)[1]
        Wm = np.bincount(mi, wN[sel])
        w[sel] = wN[sel] / Wm[mi] * wN[sel].sum() / len(Wm)
        return w

    I_ = keep & inst
    specs = {"i_current": (keep, False), "ii_account_balanced": (keep, True),
             "iii_account_balanced_institutional": (I_, True), "i_current_institutional": (I_, False)}

    def analyse(sel, balanced, drop_clusters=(), full=True):
        c_spec = float(np.mean(weights(sel, balanced)[sel]))      # fixed units: the full sample's mean weight
        sel = sel & ~np.isin(gcl, np.array(list(drop_clusters), dtype=np.int64))
        idx = np.nonzero(sel)[0]
        w = weights(sel, balanced)
        pr, amps = crossfit(idx, y, w, x, xq, mo)
        lam_all = {k: float(np.sum(w[idx] * x[k][idx] * y[idx]) / np.sum(w[idx] * x[k][idx] ** 2)) for k in SH}
        S2 = float(c_spec * np.sum(w[idx] * x["E2"][idx] ** 2) / np.sum(w[idx]))
        res = {"n": int(len(idx)), "masters": int(len(np.unique(gm[idx]))), "lambda_all_Apr_May": lam_all,
               "amplitudes_by_fold": amps, "S2_mean_w_xE2_sq": S2}
        tw = TwoWay(gcl[idx], gday[idx], w[idx] / c_spec)
        Wg = np.bincount(tw.gi, w[idx])
        # what drives the all-April-May E2 amplitude: masters' shares of the WLS numerator / denominator
        mi_ = np.unique(gm[idx], return_inverse=True)[1]
        num_m = np.bincount(mi_, w[idx] * x["E2"][idx] * y[idx])
        den_m = np.bincount(mi_, w[idx] * x["E2"][idx] ** 2)
        cnt_m = np.bincount(mi_)
        topm = np.argsort(-np.abs(num_m))[:5]
        res["lambda_E2_drivers_top5_masters"] = [
            {"signed_contribution_to_numerator": float(num_m[j] / num_m.sum()),
             "share_of_denominator": float(den_m[j] / den_m.sum()),
             "n_metaorders": int(cnt_m[j])} for j in topm]
        res["lambda_E2_without_top5_masters"] = float((num_m.sum() - num_m[topm].sum()) /
                                                      (den_m.sum() - den_m[topm].sum()))
        res["weight_share_masters_with_1_metaorder"] = float(np.sum(np.bincount(mi_, w[idx])[cnt_m == 1]) / w[idx].sum())
        res.update({"clusters": tw.G, "days": tw.H, "cells": tw.C,
                    "effective_clusters_kish_weight": kish(Wg),
                    "effective_clusters_kish_count": kish(np.bincount(tw.gi).astype(float)),
                    "effective_days_kish_weight": kish(np.bincount(tw.hi, w[idx])),
                    "top3_cluster_weight_share": [float(v) for v in np.sort(Wg)[::-1][:3] / Wg.sum()]})
        res["_largest_clusters_by_weight"] = [int(np.unique(gcl[idx])[j]) for j in np.argsort(-Wg)[:3]]
        res["attainable_P1_max_abs_d"] = float(c_spec * np.sum(w[idx] * (pr["E3"] - pr["SQ-cal"]) ** 2) / np.sum(w[idx]))
        res["comparisons"] = {}
        for comp in (COMPS if full else (PRIMARY, "P-1 E3 vs SQ-cal")):
            d = dvec(idx, y, w, pr, comp)
            th = tw.theta(d)
            c1, c3 = tw.cv1(d), tw.cv3(d)
            df = min(tw.G, tw.H) - 1
            tq_, tq9 = tq(df), tq(df, Z95)
            r = {"theta": th, "se_cv1": {k: math.sqrt(v) for k, v in c1.items()},
                 "se_cv3": {k: math.sqrt(v) for k, v in c3.items() if not k.startswith("_")},
                 "jackknife_df": df,
                 "ci95_jackknife_2w": [th - tq_ * math.sqrt(c3["2W"]), th + tq_ * math.sqrt(c3["2W"])],
                 "ci90_jackknife_2w": [th - tq9 * math.sqrt(c3["2W"]), th + tq9 * math.sqrt(c3["2W"])]}
            tho = c3["_theta_minus_g"]
            top = np.argsort(-np.abs(tho - th))[:5]
            r["influence_top5_leave_one_cluster_out"] = [
                {"shift": float(tho[j] - th), "weight_share": float(Wg[j] / Wg.sum()),
                 "n_metaorders": int(tw.cnt_c.sum(1)[j])} for j in top]
            if full:
                for dim in ("H", "G"):
                    wb = tw.wcr(d, dim, rng)
                    wb.pop("_tstar")
                    r[f"wcr_{dim}"] = wb
                ws = [r["wcr_H"].get("ci_0.95"), r["wcr_G"].get("ci_0.95")]
                r["wcb_unbounded"] = bool(r["wcr_H"]["ci_0.95_unbounded_at_60se"] or r["wcr_G"]["ci_0.95_unbounded_at_60se"])
                ok = [c for c in ws if c is not None]
                r["ci95_wcb"] = max(ok, key=lambda c: c[1] - c[0]) if ok else None
                w9 = [r["wcr_H"].get("ci_0.90"), r["wcr_G"].get("ci_0.90")]
                ok9 = [c for c in w9 if c is not None]
                r["ci90_wcb"] = max(ok9, key=lambda c: c[1] - c[0]) if ok9 else None
                wj = r["ci95_jackknife_2w"][1] - r["ci95_jackknife_2w"][0]
                if r["ci95_wcb"] is not None:
                    wb_ = r["ci95_wcb"][1] - r["ci95_wcb"][0]
                    r["ci95_width_ratio_max_over_min"] = float(max(wj, wb_) / min(wj, wb_))
                    cons = max((r["ci95_jackknife_2w"], r["ci95_wcb"]), key=lambda c: c[1] - c[0])
                    cons9 = max((r["ci90_jackknife_2w"], r["ci90_wcb"]), key=lambda c: c[1] - c[0])
                else:
                    r["ci95_width_ratio_max_over_min"] = None
                    cons, cons9 = r["ci95_jackknife_2w"], r["ci90_jackknife_2w"]
                r["ci95_wider_of_jk_and_wcb"], r["ci90_wider_of_jk_and_wcb"] = cons, cons9
                # reported CI (amendment 5.33 C1): outermost bounds of the jackknife CI and both WCR CIs
                def _union(cis):
                    cis = [c for c in cis if c is not None]
                    return [min(c[0] for c in cis), max(c[1] for c in cis)]
                r["ci95_conservative"] = _union([r["ci95_jackknife_2w"], r["wcr_H"].get("ci_0.95"), r["wcr_G"].get("ci_0.95")])
                r["ci90_conservative"] = _union([r["ci90_jackknife_2w"], r["wcr_H"].get("ci_0.90"), r["wcr_G"].get("ci_0.90")])
                r["se_conservative"] = max(math.sqrt(c3["2W"]), (r["ci95_wcb"][1] - r["ci95_wcb"][0]) / 2 / Z975
                                           if r["ci95_wcb"] is not None else 0.0)
                # month split for the K-month projection (two-way CV3)
                v_m = {}
                for mth in (4, 5):
                    sm = mo[idx] == mth
                    twm = TwoWay(gcl[idx][sm], gday[idx][sm], tw.om[sm])
                    v_m[mth] = twm.cv3(d[sm])["2W"]
                v45 = c3["2W"]
                v1 = (v_m[4] + v_m[5]) / 2
                A = max(2 * v45 - v1, 0.0)            # production rule (p3_calib.power_cost), no upper clamp
                Bc = max(v1 - A, 0.0)
                scale = r["se_conservative"] / math.sqrt(v45)
                r["projection"] = {"v_month4": v_m[4], "v_month5": v_m[5], "v_both": v45, "A": A, "B": Bc,
                                   "scale_conservative_over_cv3": scale,
                                   "se_K": {str(Kk): scale * math.sqrt(A + Bc / Kk) for Kk in (2, 3)},
                                   "se_K_cv3_only": {str(Kk): math.sqrt(A + Bc / Kk) for Kk in (2, 3)}}
                r["projection"]["MDE_K3_alpha05_power80"] = (Z975 + Z80) * r["projection"]["se_K"]["3"]
            res["comparisons"][comp] = r
        return res

    idx0 = np.nonzero(keep)[0]
    w0 = weights(keep, True)
    pr0, _ = crossfit(idx0, y, w0, x, xq, mo)
    out["selfcheck_wcb_algebra"] = selfcheck(TwoWay(gcl[idx0], gday[idx0], w0[idx0] / np.mean(w0[idx0])),
                                             dvec(idx0, y, w0, pr0, PRIMARY))
    t_ = time.time()
    for name, (sel, bal) in specs.items():
        res = analyse(sel, bal)
        prim = res["comparisons"][PRIMARY]
        drops = res.pop("_largest_clusters_by_weight")
        loo = {}
        for k_ in (1, 3):
            rr = analyse(sel, bal, drop_clusters=drops[:k_], full=False)
            loo[f"without_largest_{k_}"] = {
                c: {"theta": rr["comparisons"][c]["theta"], "ci95_jackknife_2w": rr["comparisons"][c]["ci95_jackknife_2w"],
                    "n": rr["n"], "masters": rr["masters"],
                    "lambda_all_Apr_May": rr["lambda_all_Apr_May"]} for c in rr["comparisons"]}
        res["leave_largest_clusters"] = loo
        for c in (PRIMARY, "P-1 E3 vs SQ-cal"):
            r = res["comparisons"][c]
            lo, hi = r["ci95_conservative"]
            r["robustness_rule"] = {f"without_largest_{k_}": {
                "same_sign": bool(np.sign(loo[f"without_largest_{k_}"][c]["theta"]) == np.sign(r["theta"])),
                "inside_full_ci95": bool(lo <= loo[f"without_largest_{k_}"][c]["theta"] <= hi)} for k_ in (1, 3)}
        hw = (prim["ci95_conservative"][1] - prim["ci95_conservative"][0]) / 2
        shift3 = abs(loo["without_largest_3"][PRIMARY]["theta"] - prim["theta"])
        res["reliability"] = {
            "effective_clusters_ge_30": res["effective_clusters_kish_weight"] >= 30,
            "ci_widths_within_25pct": (prim["ci95_width_ratio_max_over_min"] is not None and
                                       math.isfinite(prim["ci95_width_ratio_max_over_min"]) and
                                       prim["ci95_width_ratio_max_over_min"] <= 1.25),
            "leave3_shift_lt_half_halfwidth": shift3 < 0.5 * hw,
            "leave3_shift": shift3, "ci95_halfwidth": hw}
        res["reliability"]["reliable"] = all(res["reliability"][k] for k in (
            "effective_clusters_ge_30", "ci_widths_within_25pct", "leave3_shift_lt_half_halfwidth"))
        # C2 power and C3 margin under this estimand
        lam = res["lambda_all_Apr_May"]["E2"]
        S2 = res["S2_mean_w_xE2_sq"]
        a_star = max(lam, 0.25)
        dstar = (2 * a_star - lam) * lam * S2
        seK3 = prim["projection"]["se_K"]["3"]
        seK3c = prim["projection"]["se_K_cv3_only"]["3"]
        res["C2_power"] = {
            "se_K3_cv3_only": seK3c, "power_K3_cv3_only": phi(dstar / seK3c - Z975),
            "se_is_finite": math.isfinite(seK3),
            "lambda_E2": lam, "a_star": a_star, "delta_star": dstar,
            "a_star_bp_300s": {q: a_star * v for q, v in e2bp.items()},
            "se_K3": seK3, "power_K3": phi(dstar / seK3 - Z975),
            "MDE_K3": prim["projection"]["MDE_K3_alpha05_power80"],
            "MDE_K3_in_amplitude_if_lambda_equals_truth": math.sqrt(prim["projection"]["MDE_K3_alpha05_power80"] / S2),
            "power_curve_true_amplitude": {f"{a:.2f}": phi((2 * a - lam) * lam * S2 / seK3 - Z975)
                                           for a in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)},
            "zero_refit_expected_gain_if_a_equals_lambda": (2 * lam - 1) * S2}
        p1 = res["comparisons"]["P-1 E3 vs SQ-cal"]
        m = 0.0625 * S2
        se1 = p1["projection"]["se_K"]["3"]
        se1c = p1["projection"]["se_K_cv3_only"]["3"]
        res["C3_P1"] = {
            "power_equivalence_95ci_EMA_at_d0": max(0.0, 2 * phi(m / se1 - Z975) - 1),
            "power_NI_at_d0_cv3_only": phi(m / se1c - Z975),
            "power_equivalence_95ci_EMA_at_d0_cv3_only": max(0.0, 2 * phi(m / se1c - Z975) - 1),"margin_m": m, "margin_bp_300s": {q: 0.25 * v for q, v in e2bp.items()},
                        "max_possible_abs_d": res["attainable_P1_max_abs_d"],
                        "margin_exceeds_max_possible_abs_d": m > res["attainable_P1_max_abs_d"],
                        "se_K3": se1, "power_NI_at_d0": phi(m / se1 - Z975),
                        "power_TOST90_Schuirmann_at_d0": max(0.0, 2 * phi(m / se1 - Z95) - 1),
                        "power_superiority_at_attainable": phi(res["attainable_P1_max_abs_d"] / se1 - Z975),
                        "AprMay_ci95_conservative": p1["ci95_conservative"],
                        "AprMay_ci90_conservative": p1["ci90_conservative"]}
        out[name] = res
        print(name, f"{time.time() - t_:.0f}s", "theta", round(prim["theta"], 4), "eff_cl",
              round(res["effective_clusters_kish_weight"], 1), "reliable", res["reliability"]["reliable"], flush=True)

    # C1 decision (frozen rule)
    r2, r3 = out["ii_account_balanced"], out["iii_account_balanced_institutional"]
    cov = r3["effective_clusters_kish_weight"] >= 30 and r3["masters"] >= 100
    if r2["reliability"]["reliable"] and cov:
        dec = "adopt (ii) account-balanced as primary; (i) secondary"
    elif r2["reliability"]["reliable"]:
        dec = "adopt (ii) account-balanced as primary and state the institutional-coverage limitation"
    else:
        dec = "keep (i) as primary; report the limitation; no further metric changes"
    out["C1_decision"] = {"institutional_coverage_adequate": cov, "decision": dec,
                          "i_reliable": out["i_current"]["reliability"]["reliable"],
                          "ii_reliable": r2["reliability"]["reliable"]}
    out["secs"] = round(time.time() - t_start, 1)
    def clean(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o
    with open(outp, "w") as fh:
        json.dump(clean(out), fh, indent=1, allow_nan=False)
    print("EXIT 0", out["C1_decision"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
