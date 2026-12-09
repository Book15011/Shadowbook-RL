"""Pillar 3 CALIBRATION-ONLY pre-analysis for the amendment (user request 2026-12-09, item 3).
Builds the April-May metaorder table and the model cost predictions, then runs the power analysis that chooses the
holdout option. Reads only 2026-04-01..05-31 (asserted). Every horizon is truncated at 2026-06-01T00:00Z, so
nothing from June-August is read.

Population (primary cell, PROVISIONAL mapping):
  - hidden metaorders per MASTER: sub-accounts are mapped where the metadata pull already has the role; otherwise
    the address is its own master;
  - taker fills only; native-TWAP, liquidation and vault-transfer fills removed;
  - same master and side; split at a gap > 30 min or a side flip; >= 10 distinct orders; <= 24 h.
Excluded:
  - vault masters;
  - market-making masters (median active day: maker share >= 0.70 and |net| / gross <= 0.10);
  - starts on 2026-04-01 (history only);
  - metaorders within 60 min of a trading pause (> 60 s without trades and an unchanged book mid);
  - no trade within 10 s before the start.
Cost y = eps (VWAP / p0 - 1) 1e4 - s / 2 (bps):
  - p0 = the last trade strictly before the first fill (D2);
  - s = the causal quoted spread (median over the previous day's 1-min snapshots);
  - fees are reported separately.
Background variance b = sigma_s^2 sum_jk w_j w_k min(tau_j, tau_k) + e^2 (bps^2):
  - schedule-aware; tau = seconds from the p0 trade;
  - sigma_s^2 from the 60 min of 1-min trade-price returns before the start;
  - e^2 = the D2 error variance at starts (hl_arrival_bias).
Models (cost, bps; m(z) at the start; HL April-May state reference unless marked 'bybitref'):
  - E0 = 0; E2 = (2/3) 1.396 base; SQ-pub = (2/3) 0.9 base;
  - E3 = the simulator's integrated level recursion on the metaorder's own 1-s schedule (f2_frozen E3 params);
  - P-weak / P-strong = E2 + the simulator's participation charge on the 1-s schedule (market volume decayed per
    second, own volume excluded);
  - AL-pub = I/2 + eta sigma (Q / (V T))^0.6 (T in days, >= 10 s);
  - NE = mean y by Q/V quintile (fitted).
  - base = sigma_D sqrt(Q / V_D) 1e4, with the causal sigma_D / V_D of HL (day_sigma on 1-min book mids; taker BTC).
Power (rules written before the run):
  - Cross-fit: amplitudes (one multiplier per model, WLS through the origin) and NE are fitted on one month and
    scored on the other; both directions are pooled.
  - Losses: primary L = (y - yhat)^2 / b (noise-weighted); secondary (y - yhat)^2.
  - d = L(baseline) - L(model): P-1 = SQ-cal - E3, P-2 = NE - E3, P-3 = NE - E2. Under amplitude-only,
    SQ-cal == E2.
  - SE: two-way (master x day) bootstrap, 2000 resamples, seed 20261209. Months scaling: Var(K) = A + B / K, from
    the one-month and two-month variances.
  - MMI_cost = 0.25 x mean[L(E0) - L(E2)], a quarter of the current model's cross-fit gain over no impact.
  - Decay: r(h) = eps (p(t1 + h) / p0 - 1) 1e4 for h in 10 s (anchor), 5 min, 30 min, 2 h and 1 day.
    SE of R(h) by the delta method (two-way bootstrap of the linearised influence; v1 bootstrapped the ratio
    itself, which is unstable when the denominator is small).
    Retention R(h) = sum w r(h) / sum w r(10 s), with w = E2 peak level / (sigma_s^2 (t1 + h - t_p0) + e^2)
    (ex-ante), plus an unweighted version. MMI_decay = 0.15 (retention difference).
  - Option B iff
      (i) the Jun-Jul (K = 2) MDE of each of P-1..P-3 (alpha/3 two-sided, 80% power) <= MMI_cost, and
      (ii) the August (K = 1) MDE <= MMI_cost (alpha 0.05) and the 2-h retention MDE <= 0.15 (alpha 0.05).
    Otherwise Option A. If A also misses the targets, it is still chosen as the higher-power option, and the MDEs
    are reported.
usage: p3_calib.py <hl_btc_dir> <hl_meta_dir> <repo_root> <out_json> <table_npz>
"""
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone

import duckdb
import numpy as np

CAL0 = "2026-04-01"
S0 = int(datetime(2026, 4, 1, tzinfo=timezone.utc).timestamp() * 1000)
CAL_END = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
NS = (CAL_END - S0) // 1000
SEED = 20261209
E2_Y = 1.396
E_D2 = 0.3148 ** 2
H = (10, 300, 1800, 7200, 86400)
PRE = (300, 1800, 3600)
PART = {"P-weak": 0.25, "P-strong": 1.0}
RHO_REF, BETA, HL_P, FLOOR = 0.1, 0.5, 20.0, 2.0
Z = {"a05": 1.959964, "aH": 2.393980, "p80": 0.841621}     # two-sided 0.05, two-sided 0.05/3, 80% power
GLX, GLW = np.polynomial.legendre.leggauss(8)


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def gsum(x, st):
    return np.add.reduceat(x, st) if len(st) else np.zeros(0)


def main(d, meta, root, outp, tabp):
    t_start = time.time()
    sys.path.insert(0, root)
    from src.envs import impact_state as IS
    from src.envs.market_impact import day_sigma
    P = json.load(open(f"{root}/results/sim/f2_frozen.json"))["params"]
    E3 = P["E3"]
    AL = json.load(open(f"{root}/results/sim/f1_values.json"))["AL_pub"]
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    F = f"{d}/fills/date=2026-0[45]-*.parquet"
    B = f"{d}/books/date=2026-0[45]-*.parquet"
    lo_, hi_ = con.execute(f"SELECT min(epoch_ms(timestamp)), max(epoch_ms(timestamp)) FROM read_parquet('{F}')").fetchone()
    assert lo_ >= S0 and hi_ < CAL_END, (lo_, hi_)
    con.execute(f"""CREATE TABLE f AS SELECT epoch_ms(timestamp) t, CASE WHEN side = 'buy' THEN 1 ELSE -1 END s,
        price::DOUBLE px, size::DOUBLE sz, address, order_id oid, coalesce(twap_id, 0) tw,
        coalesce(is_liquidation, false) liq, coalesce(direction = 'Net Child Vaults', false) ncv,
        coalesce(fee::DOUBLE, 0) fee, crossed, trade_id FROM read_parquet('{F}')""")
    con.execute("CREATE TABLE ad AS SELECT address, (row_number() OVER (ORDER BY address) - 1)::INT aid "
                "FROM (SELECT DISTINCT address FROM f)")
    addr = con.execute("SELECT address FROM ad ORDER BY aid").fetchnumpy()["address"]
    T = con.execute("SELECT t, s, px, sz, aid, oid, tw, liq, ncv, fee FROM f JOIN ad USING (address) "
                    "WHERE crossed ORDER BY t, trade_id").fetchnumpy()
    MK = con.execute("SELECT aid, (t // 86400000)::INT di, sum(CASE WHEN crossed THEN 0 ELSE sz END) mk, "
                     "sum(CASE WHEN crossed THEN sz ELSE 0 END) tk, sum(s * sz) net FROM f JOIN ad USING (address) "
                     "GROUP BY 1, 2").fetchnumpy()
    BK = con.execute(f"""SELECT epoch_ms(time) t, (bids[1].px + asks[1].px) / 2 mid, asks[1].px - bids[1].px spr,
        (list_sum(list_transform(bids, x -> x.sz)) + list_sum(list_transform(asks, x -> x.sz))) / 2 dep
        FROM read_parquet('{B}') ORDER BY t""").fetchnumpy()
    con.close()
    bt = BK["t"].astype(np.int64)
    assert bt.min() >= S0 and bt.max() < CAL_END
    bmid, bspr, bdep = BK["mid"].astype(float), BK["spr"].astype(float), BK["dep"].astype(float)
    tt, ss = T["t"].astype(np.int64), T["s"].astype(np.int64)
    px, sz, aid = T["px"].astype(float), T["sz"].astype(float), T["aid"].astype(np.int64)
    oid, tw = T["oid"].astype(np.uint64), T["tw"].astype(np.uint64)
    liq, ncv, fee = T["liq"].astype(bool), T["ncv"].astype(bool), T["fee"].astype(float)
    n_tape = len(tt)
    out = {"version": "P3 calibration pre-analysis v1", "window": [CAL0, "2026-05-31"],
           "rules": __doc__.split("Population")[1], "n_taker_fills": int(n_tape)}
    print("loaded", n_tape, round(time.time() - t_start), "s", flush=True)

    # ---- roles, masters, vaults, mapping coverage
    role, master_of = {}, {}
    for line in open(f"{meta}/roles.jsonl"):
        r = json.loads(line)
        ro = r.get("role") or {}
        role[r["address"]] = ro.get("role")
        if ro.get("role") == "subAccount":
            master_of[r["address"]] = ro["data"]["master"]
    mstr = np.array([master_of.get(a, a) for a in addr], dtype=object)
    mnames, a2m = np.unique(mstr, return_inverse=True)
    known = np.array([a in role for a in addr])
    is_vault_m = np.zeros(len(mnames), bool)
    for i, a in enumerate(addr):
        if role.get(a) == "vault" or role.get(mstr[i]) == "vault":
            is_vault_m[a2m[i]] = True
    vol_a = np.bincount(aid, sz, minlength=len(addr))
    out["mapping"] = {"roles_fetched": len(role), "addresses_in_btc_apr_may": int(len(addr)),
                      "taker_volume_share_with_role": round(float(vol_a[known].sum() / vol_a.sum()), 4),
                      "subaccounts_mapped": int(sum(1 for a in addr if a in master_of)),
                      "vault_masters": int(is_vault_m.sum()), "note": "metadata pull still running: provisional"}
    mas = a2m[aid]

    # ---- market-making masters (calibration only)
    mm_m = a2m[MK["aid"].astype(np.int64)]
    key = mm_m * 100000 + MK["di"].astype(np.int64)          # di = days since epoch (< 1e5)
    uk, inv = np.unique(key, return_inverse=True)
    mk_ = np.bincount(inv, MK["mk"].astype(float)); tk_ = np.bincount(inv, MK["tk"].astype(float))
    net_ = np.bincount(inv, MK["net"].astype(float))
    um = uk // 100000
    ms_ = mk_ / np.maximum(mk_ + tk_, 1e-12)
    nr_ = np.abs(net_) / np.maximum(mk_ + tk_, 1e-12)
    is_mm = np.zeros(len(mnames), bool)
    o_ = np.argsort(um, kind="stable")
    st_ = np.r_[0, np.nonzero(np.diff(um[o_]))[0] + 1]
    for a, b in zip(st_, np.r_[st_[1:], len(o_)]):
        ii = o_[a:b]
        is_mm[um[ii[0]]] = (np.median(ms_[ii]) >= 0.70) and (np.median(nr_[ii]) <= 0.10)
    out["exclusion_lists"] = {"mm_masters": int(is_mm.sum()), "vault_masters": int(is_vault_m.sum())}

    # ---- day statistics (causal sigma_D / V_D, causal spread)
    dayi_t = tt // 86400000
    dayi_b = bt // 86400000
    days = sorted(set(dayi_t.tolist()))
    dname = {k: datetime.fromtimestamp(k * 86400, timezone.utc).strftime("%Y-%m-%d") for k in days}
    ds, sprd = {}, {}
    for k in days:
        mb = dayi_b == k
        ds[dname[k]] = (day_sigma(bt[mb], bmid[mb]), float(sz[dayi_t == k].sum()))
        sprd[k] = float(np.median(bspr[mb] / bmid[mb] * 1e4))
    csv = {k: IS.causal_sv(dname[k], ds) for k in days if k > days[0]}

    # ---- trading pauses (> 60 s without trades and the book mid unchanged inside)
    gi = np.nonzero(np.diff(tt) > 60000)[0]
    pauses = []
    for i in gi:
        a, b = np.searchsorted(bt, tt[i], "right"), np.searchsorted(bt, tt[i + 1], "left")
        if b - a == 0 or np.all(bmid[a:b] == bmid[a]):
            pauses.append((int(tt[i]), int(tt[i + 1])))
    out["pauses_apr_may"] = len(pauses)

    # ---- 1-s and 1-min trade-price grids; decayed market volume per second
    edges = S0 + np.arange(NS + 1) * 1000
    ie = np.searchsorted(tt, edges, "right") - 1
    lp = np.where(ie >= 0, np.log(px[np.maximum(ie, 0)]), np.nan)
    r1 = np.nan_to_num(np.diff(lp))
    cs1 = np.r_[0.0, np.cumsum(r1 ** 2)]
    lpm = lp[::60]
    rm = np.nan_to_num(np.diff(lpm))
    csm = np.r_[0.0, np.cumsum(rm ** 2)]
    secs = tt // 1000 - S0 // 1000
    vs = np.bincount(secs, sz, minlength=NS)
    EW = np.empty(NS)
    acc, fp = 0.0, 0.5 ** (1.0 / HL_P)
    for i in range(NS):
        acc = acc * fp + vs[i]
        EW[i] = acc
    csz = np.r_[0.0, np.cumsum(sz)]
    csd = np.r_[0.0, np.cumsum(bdep)]

    def p_at(t):          # last trade at or before t
        return px[np.searchsorted(tt, t, "right") - 1]

    def vol60(t):
        i = (t - S0) // 1000
        return np.sqrt(np.maximum(cs1[i] - cs1[np.maximum(i - 60, 0)], 0) / 60.0) * 1e4

    def sig_s2(t):        # per-second log variance from the previous 60 one-minute returns
        j = (t - S0) // 60000
        return np.maximum(csm[j] - csm[np.maximum(j - 60, 0)], 0) / (60.0 * 60.0)

    def state(t):
        i1, i0 = np.searchsorted(bt, t, "left"), np.searchsorted(bt, t - 300000, "left")
        n = i1 - i0
        dep = np.where(n > 0, (csd[i1] - csd[i0]) / np.maximum(n, 1), bdep[np.maximum(i1 - 1, 0)])
        g = csz[np.searchsorted(tt, t, "left")] - csz[np.searchsorted(tt, t - 300000, "left")]
        return {"depth5m": dep, "vol60": vol60(t), "gross5m": g, "hour": ((t // 3600000) % 24).astype(int)}

    # HL April-May state reference (T20 rule: medians over 5-min buckets; tod = hourly volume share x 24) and norm
    s0b = np.arange(S0 + 86400000, CAL_END - 300000, 300000)
    stb = state(s0b)
    hv = np.bincount(((tt // 3600000) % 24).astype(int), sz, minlength=24)
    ref_hl = {"depth5m": float(np.median(stb["depth5m"])), "vol60": float(np.median(stb["vol60"])),
              "gross5m": float(np.median(stb["gross5m"])), "tod": [float(x) for x in hv / hv.mean()]}
    csn = np.r_[0.0, np.cumsum(ss * sz)]
    Nb = csn[np.searchsorted(tt, s0b + 300000, "left")] - csn[np.searchsorted(tt, s0b, "left")]
    svb = np.array([csv[k] for k in (s0b // 86400000)])
    Xb = svb[:, 0] * np.sqrt(np.abs(Nb) / svb[:, 1])
    mraw = IS.multiplier(IS.state_z(stb, np.arange(len(s0b)), ref_hl), E3["coef"], 1.0, E3["lo"], E3["hi"])
    norm_hl = float(np.sum(mraw * Xb) / np.sum(Xb))
    mb_bb = IS.multiplier(IS.state_z(stb, np.arange(len(s0b)), E3["ref"]), E3["coef"], E3["norm"], E3["lo"], E3["hi"])
    out["e3_state_reference"] = {
        "hl_apr_may": {**{k: round(v, 4) for k, v in ref_hl.items() if k != "tod"}, "norm": round(norm_hl, 5)},
        "bybit_fit_a": {k: round(v, 4) for k, v in E3["ref"].items() if k != "tod"},
        "share_5min_buckets_at_clip_bounds_with_bybit_reference": round(float(np.mean(
            (mb_bb * E3["norm"] <= E3["lo"] + 1e-9) | (mb_bb * E3["norm"] >= E3["hi"] - 1e-9))), 4),
        "share_at_clip_bounds_with_hl_reference": round(float(np.mean(
            (mraw <= E3["lo"] + 1e-9) | (mraw >= E3["hi"] - 1e-9))), 4)}

    # ---- hidden metaorder reconstruction (timed: the shuffle diagnostic repeats this step)
    def reconstruct(ids):
        ih = np.nonzero((tw == 0) & (~liq) & (~ncv))[0]
        ih = ih[np.lexsort((ih, tt[ih], ids[ih]))]
        m_, s_, t_ = ids[ih], ss[ih], tt[ih]
        new = np.r_[True, (m_[1:] != m_[:-1]) | (s_[1:] != s_[:-1]) | (np.diff(t_) > 1800000)]
        gid = np.cumsum(new) - 1
        st = np.nonzero(new)[0]
        o2 = np.lexsort((oid[ih], gid))
        g2, o_2 = gid[o2], oid[ih][o2]
        nd = np.r_[True, (g2[1:] != g2[:-1]) | (o_2[1:] != o_2[:-1])]
        nord = np.bincount(g2[nd], minlength=len(st))
        t0, t1 = t_[st], t_[np.r_[st[1:], len(ih)] - 1]
        valid = (nord >= 10) & ((t1 - t0) <= 86400000)
        return ih, gid, st, nord, t0, t1, valid

    tr0 = time.time()
    ih, gid, st, nord, t0, t1, valid = reconstruct(mas)
    t_recon = time.time() - tr0
    ng = len(st)
    en = np.r_[st[1:], len(ih)]
    Q = gsum(sz[ih], st)
    notional = gsum((px * sz)[ih], st)
    feesum = gsum(fee[ih], st)
    eps = ss[ih][st].astype(float)
    gm = mas[ih][st]
    nfill = en - st
    out["reconstruction"] = {"hidden_runs": int(ng), "valid_primary_cell": int(valid.sum()),
                             "seconds_per_pass": round(t_recon, 1)}

    # child orders that walked more than one price level (sweep share)
    vf = valid[gid]
    o3 = np.lexsort((px[ih], oid[ih], gid))
    g3, o_3, p_3 = gid[o3], oid[ih][o3], px[ih][o3]
    neword = np.r_[True, (g3[1:] != g3[:-1]) | (o_3[1:] != o_3[:-1])]
    newpx = neword | np.r_[False, p_3[1:] != p_3[:-1]]
    ordid = np.cumsum(neword) - 1
    nlev = np.bincount(ordid, newpx.astype(float))
    ordq = np.bincount(ordid, sz[ih][o3])
    ordvalid = vf[o3][neword]
    out["child_orders_multi_level"] = {
        "share_of_orders": round(float(np.mean(nlev[ordvalid] > 1)), 4),
        "share_of_volume": round(float(ordq[ordvalid & (nlev > 1)].sum() / ordq[ordvalid].sum()), 4)}

    # ---- per-metaorder quantities
    i0 = np.searchsorted(tt, t0, "left") - 1                  # D2 trade strictly before the first fill
    ok_p0 = (i0 >= 0) & ((t0 - tt[np.maximum(i0, 0)]) <= 10000)
    tp0 = tt[np.maximum(i0, 0)]
    p0 = px[np.maximum(i0, 0)]
    vwap = notional / Q
    gday = t0 // 86400000
    half_s = np.array([sprd.get(k - 1, np.nan) for k in gday]) / 2
    y = eps * (vwap / p0 - 1) * 1e4 - half_s
    y_raw = eps * (vwap / p0 - 1) * 1e4
    fee_bps = feesum / notional * 1e4
    sv = np.array([csv.get(k, (np.nan, np.nan, 0))[:2] for k in gday])
    sig, V = sv[:, 0], sv[:, 1]
    base = sig * np.sqrt(Q / V) * 1e4
    Tsec = (t1 - t0) / 1000.0
    vexec = csz[np.searchsorted(tt, t1, "right")] - csz[np.searchsorted(tt, t0, "left")]
    eta = Q / np.maximum(vexec, 1e-12)
    st0 = state(t0)
    z_hl = IS.state_z(st0, np.arange(ng), ref_hl)
    m_hl = IS.multiplier(z_hl, E3["coef"], norm_hl, E3["lo"], E3["hi"])
    m_bb = IS.multiplier(IS.state_z(st0, np.arange(ng), E3["ref"]), E3["coef"], E3["norm"], E3["lo"], E3["hi"])
    s2 = sig_s2(t0)
    # schedule-aware background variance
    w_f = sz[ih] / Q[gid]
    tau = (tt[ih] - tp0[gid]) / 1000.0
    cw = np.cumsum(w_f)
    cw_in = cw - np.r_[0.0, cw[en - 1]][:-1][gid] if ng else cw
    S2 = gsum(w_f * tau * (w_f + 2 * (1 - cw_in)), st)
    b = s2 * S2 * 1e8 + E_D2
    # pause exclusion
    near_pause = np.zeros(ng, bool)
    for a, c in pauses:
        near_pause |= (t1 >= a - 3600000) & (t0 <= c + 3600000)

    # ---- E3 level recursion (k = 1; linear in k) and participation charge on the 1-s schedule (valid runs)
    gv = np.nonzero(valid)[0]
    fsel = valid[gid]
    fi = np.nonzero(fsel)[0]
    sec_f = tt[ih][fi] // 1000
    g_f = gid[fi]
    nb_ = np.r_[True, (g_f[1:] != g_f[:-1]) | (sec_f[1:] != sec_f[:-1])]
    bst = np.nonzero(nb_)[0]
    qb, bsec, bg = gsum(sz[ih][fi], bst), sec_f[bst], g_f[bst]
    gfirst = np.r_[0, np.nonzero(np.diff(bg))[0] + 1]
    L = np.diff(np.r_[gfirst, len(bg)])
    order = np.argsort(-L, kind="stable")
    gs, Ls = gfirst[order], L[order]
    gid_sorted = bg[gs]
    nmax = int(Ls.max())
    cnt = np.searchsorted(-Ls, -np.arange(nmax), "left")          # groups with more than j bins
    phi, fe = E3["phi"], 0.5 ** (1.0 / E3["half_life_s"])
    nG = len(gs)
    Pp, Tr, Qc, Qd, C1 = (np.zeros(nG) for _ in range(5))
    X, last = np.zeros(nG), np.zeros(nG, np.int64)
    CP = {k: np.zeros(nG) for k in PART}

    def G(Qx, q):
        return (2.0 / 3.0) * ((Qx + q) ** 1.5 - Qx ** 1.5) - np.sqrt(Qx) * q

    for j in range(nmax):
        n = int(cnt[j])
        idx = gs[:n] + j
        q, sc = qb[idx], bsec[idx]
        if j:
            dt = (sc - last[:n]).astype(float)
            f1 = fe ** dt
            Tr[:n] *= f1
            Qd[:n] *= f1
            X[:n] *= fp ** dt
        C1[:n] += (Pp[:n] + Tr[:n]) * q + (1 - phi) * G(Qc[:n], q) + phi * G(Qd[:n], q)
        Pp[:n] += (1 - phi) * (np.sqrt(Qc[:n] + q) - np.sqrt(Qc[:n]))
        Tr[:n] += phi * (np.sqrt(Qd[:n] + q) - np.sqrt(Qd[:n]))
        Qc[:n] += q
        Qd[:n] += q
        X0 = X[:n]
        M = np.maximum(EW[sc - S0 // 1000] - (X0 + q), 0.0)
        Cm = np.maximum(M, FLOOR)
        xg = q[:, None] * (1 + GLX[None, :]) / 2
        rho = (X0[:, None] + xg) / (Cm[:, None] + X0[:, None] + xg)
        integ = (q / 2) * np.sum(GLW[None, :] * (rho / RHO_REF) ** BETA, 1)
        for k, a in PART.items():
            CP[k][:n] += a * 1e-4 * integ
        X[:n] = X0 + q
        last[:n] = sc
    e3_unit = np.full(ng, np.nan)
    e3_unit[gid_sorted] = C1 / Qc                     # cost per unit with k = 1 (BTC^0.5)
    lvl_P, lvl_T = np.full(ng, np.nan), np.full(ng, np.nan)
    lvl_P[gid_sorted], lvl_T[gid_sorted] = Pp, Tr
    part = {k: np.full(ng, np.nan) for k in PART}
    for k in PART:
        part[k][gid_sorted] = CP[k] / Qc * 1e4
    kk = E3["y_sim"] * sig / np.sqrt(V) * 1e4
    pred = {"E0": np.zeros(ng), "E2": (2 / 3) * E2_Y * base, "SQ-pub": (2 / 3) * P["SQ-pub"]["Y"] * base,
            "E3": kk * m_hl * e3_unit, "E3-bybitref": kk * m_bb * e3_unit,
            "AL-pub": (0.5 * AL["gamma"] * sig * (Q / V) * (AL["Theta_BTC"] / V) ** 0.25
                       + AL["eta"] * sig * (Q / (V * np.maximum(Tsec, 10.0) / 86400.0)) ** AL["beta_fixed"]) * 1e4}
    for k in PART:
        pred[k] = pred["E2"] + part[k]
    out["recursion_steps_max"] = nmax

    # ---- responses, drift, isolation, overlap
    resp = {}
    for h in H:
        th = t1 + h * 1000
        okh = th < CAL_END
        resp[h] = np.where(okh, eps * (p_at(np.minimum(th, CAL_END - 1)) / p0 - 1) * 1e4, np.nan)
    pre = {h: eps * (p0 / p_at(t0 - h * 1000) - 1) * 1e4 for h in PRE}
    keyall = mas.astype(np.int64) * (1 << 41) + tt
    ko = np.sort(keyall)
    qk = gm.astype(np.int64) * (1 << 41) + t1
    jn = np.searchsorted(ko, qk, "right")
    nxt = np.where(jn < len(ko), ko[np.minimum(jn, len(ko) - 1)], -1)
    dnext = np.where((nxt >> 41) == gm, ((nxt & ((1 << 41) - 1)) - t1) / 1000.0, np.inf)
    fv = np.nonzero(valid[gid])[0]
    otf = np.argsort(tt[ih][fv], kind="stable")
    tmo = tt[ih][fv][otf]
    csmo = np.r_[0.0, np.cumsum((ss * sz)[ih][fv][otf])]
    others = csmo[np.searchsorted(tmo, t1, "right")] - csmo[np.searchsorted(tmo, t0, "left")] - eps * Q
    omega = eps * others / np.maximum(vexec, 1e-12)
    e3_lvl = {h: kk * m_hl * (lvl_P + lvl_T * fe ** h) for h in H}

    # ---- sample definition
    keep = valid & ok_p0 & (gday > days[0]) & (~is_vault_m[gm]) & (~is_mm[gm]) & (~near_pause) & np.isfinite(sig)
    out["counts"] = {"valid_primary_cell": int(valid.sum()),
                     "minus_day_2026_04_01": int((valid & (gday > days[0])).sum()),
                     "minus_vault_masters": int((valid & (gday > days[0]) & ~is_vault_m[gm]).sum()),
                     "minus_mm_masters": int((valid & (gday > days[0]) & ~is_vault_m[gm] & ~is_mm[gm]).sum()),
                     "minus_pause_windows": int((valid & (gday > days[0]) & ~is_vault_m[gm] & ~is_mm[gm]
                                                 & ~near_pause).sum()),
                     "final_with_p0": int(keep.sum()), "masters": int(len(np.unique(gm[keep]))),
                     "liquidation_or_vault_fills_removed": int((liq | ncv).sum())}
    K_ = np.nonzero(keep)[0]
    month = np.where(t0 < int(datetime(2026, 5, 1, tzinfo=timezone.utc).timestamp() * 1000), 4, 5)
    qd = lambda x: [round(float(v), 4) for v in np.nanpercentile(x[K_], [10, 50, 90])]
    out["descriptive_p10_p50_p90"] = {
        "Q_btc": qd(Q), "Q_over_VD": qd(Q / V), "duration_s": qd(Tsec), "participation": qd(eta),
        "n_orders": qd(nord.astype(float)), "E2_pred_bps": qd(pred["E2"]), "E3_pred_bps": qd(pred["E3"]),
        "half_spread_bps": qd(half_s), "fee_bps": qd(fee_bps), "sqrt_b_bps": qd(np.sqrt(b)),
        "cost_y_bps": qd(y), "m_hl": qd(m_hl), "m_bybitref": qd(m_bb)}
    out["signal_to_noise"] = {"mean_E2_pred_sq_over_mean_b": round(float(np.mean(pred["E2"][K_] ** 2) /
                                                                         np.mean(b[K_])), 5),
                              "mean_y": round(float(np.mean(y[K_])), 4),
                              "mean_E2_pred": round(float(np.mean(pred["E2"][K_])), 4),
                              "mean_y_over_b_weighted": round(float(np.sum(y[K_] / b[K_]) / np.sum(1 / b[K_])), 4),
                              "mean_E2_over_b_weighted": round(float(np.sum(pred["E2"][K_] / b[K_]) /
                                                                     np.sum(1 / b[K_])), 4)}

    # ---- power: cross-fit losses
    rng = np.random.default_rng(SEED)
    yk, bk_, mk_m, dk = y[K_], b[K_], gm[K_], gday[K_]
    mo = month[K_]
    xq = (Q / V)[K_]
    shapes = {k: pred[k][K_] for k in ("E2", "E3", "AL-pub", "P-weak", "P-strong", "SQ-pub", "E3-bybitref")}

    def fold(tr_, te_, w):
        pr = {"E0": np.zeros(te_.sum())}
        for k, x in shapes.items():
            a = np.sum(w[tr_] * x[tr_] * yk[tr_]) / np.sum(w[tr_] * x[tr_] ** 2)
            pr[k] = a * x[te_]
        cuts = np.quantile(xq[tr_], [0.2, 0.4, 0.6, 0.8])
        btr, bte = np.searchsorted(cuts, xq[tr_], "right"), np.searchsorted(cuts, xq[te_], "right")
        means = np.array([np.sum(w[tr_][btr == k] * yk[tr_][btr == k]) / np.sum(w[tr_][btr == k]) for k in range(5)])
        pr["NE"] = means[bte]
        pr["SQ-cal"] = pr["E2"]
        return pr

    comps = {"P-1 E3 vs SQ-cal": ("SQ-cal", "E3"), "P-2 E3 vs NE": ("NE", "E3"), "P-3 E2 vs NE": ("NE", "E2"),
             "E2 vs E0 (MMI reference)": ("E0", "E2"), "E3 vs AL-pub(amp)": ("AL-pub", "E3"),
             "P-weak vs E2": ("E2", "P-weak"), "P-strong vs E2": ("E2", "P-strong")}
    res_p = {}
    for lname, wfun in (("noise_weighted", lambda: 1.0 / bk_), ("unweighted_bps2", lambda: np.ones(len(K_)))):
        w = wfun()
        Dm = np.zeros((len(K_), len(comps)))
        Lsum = {}
        for a_, b_ in ((4, 5), (5, 4)):
            tr_, te_ = mo == a_, mo == b_
            pr = fold(tr_, te_, w)
            Lf = {k: (yk[te_] - v) ** 2 * (w[te_] if lname == "noise_weighted" else 1.0) for k, v in pr.items()}
            for j, (cn, (bb, mm)) in enumerate(comps.items()):
                Dm[te_, j] = Lf[bb] - Lf[mm]
            for k, v in Lf.items():
                Lsum[k] = Lsum.get(k, 0.0) + float(v.sum())
        ug, gi_ = np.unique(mk_m, return_inverse=True)
        ud, di_ = np.unique(dk, return_inverse=True)

        def boot(sel, R=2000):
            g_, d_ = gi_[sel], di_[sel]
            ugs, gg = np.unique(g_, return_inverse=True)
            uds, dd = np.unique(d_, return_inverse=True)
            Dsel = Dm[sel]
            reps = np.empty((R, Dm.shape[1]))
            for r in range(R):
                cg = np.bincount(rng.integers(0, len(ugs), len(ugs)), minlength=len(ugs))
                cd = np.bincount(rng.integers(0, len(uds), len(uds)), minlength=len(uds))
                wt = cg[gg] * cd[dd]
                reps[r] = wt @ Dsel / max(wt.sum(), 1)
            return reps.var(0, ddof=1)
        v4, v5, v45 = boot(mo == 4), boot(mo == 5), boot(np.ones(len(K_), bool))
        v1 = (v4 + v5) / 2
        A = np.maximum(2 * v45 - v1, 0.0)
        Bc = np.maximum(v1 - A, 0.0)
        mean_d = Dm.mean(0)
        mmi = 0.25 * mean_d[list(comps).index("E2 vs E0 (MMI reference)")]
        rec = {"mean_loss_crossfit": {k: v / len(K_) for k, v in Lsum.items()}, "MMI_cost": float(mmi),
               "comparisons": {}}
        for j, cn in enumerate(comps):
            seK = {K: float(np.sqrt(A[j] + Bc[j] / K)) for K in (1, 2, 3, 3.5)}
            rec["comparisons"][cn] = {
                "cal_crossfit_mean_d": float(mean_d[j]), "se_2months": float(np.sqrt(v45[j])),
                "se_by_months": {str(K): v for K, v in seK.items()},
                "MDE_alphaH_80": {str(K): (Z["aH"] + Z["p80"]) * v for K, v in seK.items()},
                "MDE_alpha05_80": {str(K): (Z["a05"] + Z["p80"]) * v for K, v in seK.items()}}
        rec["n"] = int(len(K_))
        res_p[lname] = rec
    out["power_cost"] = res_p

    # ---- power: decay retention
    ugm, gim = np.unique(gm[K_], return_inverse=True)
    udd, dim = np.unique(gday[K_], return_inverse=True)
    dec = {}
    peak = E2_Y * base[K_]
    for h in H[1:]:
        r0, rh = resp[10][K_], resp[h][K_]
        okh = np.isfinite(r0) & np.isfinite(rh)
        Vh = sig_s2(t0[K_]) * ((t1[K_] + h * 1000 - tp0[K_]) / 1000.0) * 1e8 + E_D2
        w = peak / Vh
        rec = {}
        for lab, ww in (("weighted", w), ("unweighted", np.ones(len(K_)))):
            def ratio(sel):
                return np.sum(ww[sel] * rh[sel]) / np.sum(ww[sel] * r0[sel])

            def lin_var(sel, R=2000):
                """Variance of R(h) by the delta method: two-way bootstrap of the mean of the linearised
                influence u = w (r_h - R r_0), divided by mean(w r_0)^2 (stable when the denominator is small)."""
                Rh = ratio(sel)
                u = ww[sel] * (rh[sel] - Rh * r0[sel])
                den = np.mean(ww[sel] * r0[sel])
                gg = np.unique(gim[sel], return_inverse=True)[1]
                dd = np.unique(dim[sel], return_inverse=True)[1]
                ng_, nd_ = gg.max() + 1, dd.max() + 1
                reps = np.empty(R)
                reps2 = np.empty(R)
                wr = ww[sel] * rh[sel]
                for r in range(R):
                    cg = np.bincount(rng.integers(0, ng_, ng_), minlength=ng_)
                    cd = np.bincount(rng.integers(0, nd_, nd_), minlength=nd_)
                    m_ = cg[gg] * cd[dd]
                    reps[r] = m_ @ u / max(m_.sum(), 1)
                    reps2[r] = (m_ @ wr) / max(m_ @ ww[sel], 1e-300)
                return float(np.var(reps, ddof=1) / den ** 2), float(np.var(reps2, ddof=1))
            s4, s5, sa = okh & (mo == 4), okh & (mo == 5), okh
            (v4, m4), (v5, m5), (v2, mv2) = lin_var(s4), lin_var(s5), lin_var(sa)
            v1 = (v4 + v5) / 2
            A = max(2 * v2 - v1, 0.0)
            Bc = max(v1 - A, 0.0)
            seK = {K: float(np.sqrt(A + Bc / K)) for K in (1, 2, 3, 3.5)}
            mv1 = (m4 + m5) / 2
            Am = max(2 * mv2 - mv1, 0.0)
            Bm = max(mv1 - Am, 0.0)
            iso = sa & (dnext[K_] > h)
            rec[lab] = {"n": int(sa.sum()), "R_cal": float(ratio(sa)), "se_R_2months_delta": float(np.sqrt(v2)),
                        "mean_r_anchor_bps": float(np.sum(ww[sa] * r0[sa]) / np.sum(ww[sa])),
                        "mean_r_h_bps": float(np.sum(ww[sa] * rh[sa]) / np.sum(ww[sa])),
                        "se_mean_r_h_bps_2months": float(np.sqrt(mv2)),
                        "se_mean_r_h_bps_by_months": {str(K): float(np.sqrt(Am + Bm / K)) for K in (1, 2, 3, 3.5)},
                        "R_E3_pred": float(np.sum(ww[sa] * e3_lvl[h][K_][sa]) / np.sum(ww[sa] * e3_lvl[10][K_][sa])),
                        "n_isolated": int(iso.sum()), "R_cal_isolated": float(ratio(iso)) if iso.sum() > 50 else None,
                        "MDE_R_alpha05_80": {str(K): (Z["a05"] + Z["p80"]) * v for K, v in seK.items()},
                        "power_for_0.15": {str(K): float(0.5 * (1 + math.erf((0.15 / v - Z["a05"]) / np.sqrt(2))))
                                           if v > 0 else None for K, v in seK.items()}}
        dec[str(h)] = rec
    out["power_decay"] = dec

    # ---- holdout decision (rule in the docstring)
    pw = res_p["noise_weighted"]
    mmi = pw["MMI_cost"]
    prim = ["P-1 E3 vs SQ-cal", "P-2 E3 vs NE", "P-3 E2 vs NE"]
    c1 = all(pw["comparisons"][c]["MDE_alphaH_80"]["2"] <= mmi for c in prim)
    c2 = all(pw["comparisons"][c]["MDE_alpha05_80"]["1"] <= mmi for c in prim) and \
        dec["7200"]["weighted"]["MDE_R_alpha05_80"]["1"] <= 0.15
    a1 = all(pw["comparisons"][c]["MDE_alphaH_80"]["3"] <= mmi for c in prim)
    a2 = all(pw["comparisons"][c]["MDE_alpha05_80"]["3.5"] <= mmi for c in prim) and \
        dec["7200"]["weighted"]["MDE_R_alpha05_80"]["3.5"] <= 0.15
    out["holdout_decision"] = {"B_jun_jul_primary_power": c1, "B_august_confirmation_power": c2,
                               "A_jun_aug_primary_power": a1, "A_dec_mar_confirmation_power": a2,
                               "choice": "B" if (c1 and c2) else "A",
                               "note": "assumes holdout months carry as many qualifying metaorders as Apr-May"}

    # ---- liquidations (descriptive; all are taker fills in this mirror)
    li = np.nonzero(liq)[0]
    ev = np.r_[True, (aid[li][1:] != aid[li][:-1]) | (np.diff(tt[li]) > 1000)] if len(li) else np.zeros(0, bool)
    evt = tt[li][ev]
    evs = np.sort(evt)
    casc = np.r_[True, np.diff(evs) > 60000] if len(evs) else np.zeros(0, bool)
    out["liquidations"] = {"fills": int(len(li)), "btc": round(float(sz[li].sum()), 2),
                           "share_taker_btc": round(float(sz[li].sum() / sz.sum()), 4),
                           "events_same_address_1s": int(ev.sum()), "cascade_clusters_60s": int(casc.sum())}

    # ---- identity-shuffle cost estimate
    out["shuffle_estimate"] = {"reconstruction_s": round(t_recon, 1),
                               "est_minutes_50_shuffles_x_2_specs": round(100 * (t_recon + 30) / 60, 0)}
    out["inputs_md5"] = {p: md5(f"{root}/{p}") for p in ("results/sim/f2_frozen.json", "results/sim/f1_values.json",
                                                          "src/envs/impact_state.py", "src/envs/market_impact.py",
                                                          "scripts/sim/p3_calib.py")}
    out["secs"] = round(time.time() - t_start, 1)
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=True, default=float)
    np.savez_compressed(tabp, keep=keep, t0=t0, t1=t1, eps=eps, Q=Q, V=V, sig=sig, y=y, y_raw=y_raw, b=b,
                        fee_bps=fee_bps, Tsec=Tsec, eta=eta, nord=nord, nfill=nfill, master=gm, day=gday,
                        m_hl=m_hl, m_bb=m_bb, omega=omega, dnext=dnext, s2=s2,
                        **{f"pred_{k}": v for k, v in pred.items()}, **{f"r_{h}": v for h, v in resp.items()},
                        **{f"pre_{h}": v for h, v in pre.items()}, **{f"e3lvl_{h}": v for h, v in e3_lvl.items()},
                        z_hl=z_hl, valid=valid, near_pause=near_pause)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rules", "power_cost", "power_decay")}, indent=1,
                     default=float)[:5000])


if __name__ == "__main__":
    main(*sys.argv[1:6])
