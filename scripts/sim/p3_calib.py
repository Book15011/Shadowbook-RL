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
v2 additions (user decisions 2026-12-09, before the final run): P-1 is the sole primary test (full alpha); P-2 /
P-3 secondary with Holm over two; weights w = 1 / max(b, b_floor) with b_floor the 5% quantile of b on April-May;
Kish effective n; unweighted MAE / RMSE / bias; exclusion sensitivity samples; amplitude by taker share and
pre-start drift; representativeness vs the Bybit benchmark and an institutional-regime stratum with its own power;
TWAPs with intent: Perold implementation shortfall against the intended size (completed, incomplete / failed and
missing-intent populations; opportunity cost on the unfilled part at the planned end).
The A/B rule above is applied mechanically; its check under the new testing structure is reported alongside.
usage: p3_calib.py <hl_btc_dir> <hl_meta_dir> <repo_root> <out_json> <table_npz> <bybit_benchmark_npz>
"""
import collections
import glob
import hashlib
import json
import math
import os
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
Z = {"a05": 1.959964, "aH2": 2.241403, "aH": 2.393980, "p80": 0.841621}  # 2-sided 0.05, 0.05/2, 0.05/3; 80%
AMP_MMI = 0.25                          # proposed: smallest amplitude deviation (E2 amplitude units) worth detecting
B_FLOOR_Q = 0.05                        # variance floor: the 5% quantile of b on the April-May primary sample
GLX, GLW = np.polynomial.legendre.leggauss(8)


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def kish(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if len(w) else 0.0


def gsum(x, st):
    return np.add.reduceat(x, st) if len(st) else np.zeros(0)


def main(d, meta, root, outp, tabp, benchp):
    t_start = time.time()
    inputs_md5 = {q: md5(f"{root}/{q}") for q in ("results/sim/f2_frozen.json", "results/sim/f1_values.json",
                                                   "src/envs/impact_state.py", "src/envs/market_impact.py",
                                                   "scripts/sim/p3_calib.py")}
    inputs_md5["bybit_benchmark_npz"] = md5(benchp)
    for q in ("roles.jsonl", "subaccounts.jsonl", "vaults.jsonl"):
        inputs_md5[f"hl_meta/{q}"] = md5(f"{meta}/{q}") if os.path.exists(f"{meta}/{q}") else None
    hh = hashlib.md5()
    for q in sorted(glob.glob(f"{meta}/twap/*.json")):
        hh.update(os.path.basename(q).encode())
        with open(q, "rb") as fh:
            hh.update(fh.read())
    inputs_md5["hl_meta/twap_dir"] = hh.hexdigest()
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
    MF = con.execute("SELECT t, aid, sz FROM f JOIN ad USING (address) WHERE NOT crossed").fetchnumpy()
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
    # expansion (5.4): every sub-account listed by subAccounts for a master found above, including addresses that
    # were not in the userRole list
    n_exp = 0
    if os.path.exists(f"{meta}/subaccounts.jsonl"):
        for line in open(f"{meta}/subaccounts.jsonl"):
            r = json.loads(line)
            for x in r.get("subs") or []:
                u = (x or {}).get("subAccountUser")
                if u and u not in master_of:
                    master_of[u] = r["master"]
                    n_exp += 1
    mstr = np.array([master_of.get(a, a) for a in addr], dtype=object)
    plog = f"{meta}/progress.log"
    plog_s = open(plog).read() if os.path.exists(plog) else ""
    pull_done = "phase2 done" in plog_s           # roles + sub-account expansion complete (the mapping)
    twap_done = "phase3 done" in plog_s           # twapHistory complete
    mnames, a2m = np.unique(mstr, return_inverse=True)
    known = np.array([(a in role) or (a in master_of) for a in addr])
    is_vault_m = np.zeros(len(mnames), bool)
    for i, a in enumerate(addr):
        if role.get(a) == "vault" or role.get(mstr[i]) == "vault":
            is_vault_m[a2m[i]] = True
    vol_a = np.bincount(aid, sz, minlength=len(addr))
    vol2 = np.bincount(MK["aid"].astype(np.int64), MK["mk"].astype(float) + MK["tk"].astype(float),
                       minlength=len(addr))
    assert pull_done or os.environ.get("P3_ALLOW_PARTIAL") == "1", "account mapping incomplete (5.31)"
    out["mapping"] = {"roles_fetched": len(role), "addresses_in_btc_apr_may": int(len(addr)),
                      "taker_volume_share_with_role": round(float(vol_a[known].sum() / vol_a.sum()), 4),
                      "two_sided_volume_share_with_role": round(float(vol2[known].sum() / vol2.sum()), 4),
                      "subaccounts_mapped": int(sum(1 for a in addr if a in master_of)),
                      "vault_masters": int(is_vault_m.sum()), "subaccounts_added_by_expansion": n_exp,
                      "mapping_complete": pull_done, "twap_history_complete": twap_done,
                      "note": "final" if pull_done else "metadata pull still running: provisional"}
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
    # the master's maker volume during [t0, t_end] -> the metaorder's taker share
    mkey = a2m[MF["aid"].astype(np.int64)].astype(np.int64) * (1 << 41) + MF["t"].astype(np.int64)
    om = np.argsort(mkey, kind="stable")
    mkey = mkey[om]
    mcs = np.r_[0.0, np.cumsum(MF["sz"].astype(float)[om])]
    k1 = np.searchsorted(mkey, gm.astype(np.int64) * (1 << 41) + t1, "right")
    k0 = np.searchsorted(mkey, gm.astype(np.int64) * (1 << 41) + t0, "left")
    maker_in = mcs[k1] - mcs[k0]
    taker_share = Q / (Q + maker_in)
    del MF, mkey, mcs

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
    # coordinated accounts: masters sharing an exact (t0, t1) with another master at least twice are one
    # bootstrap cluster (union-find); exclusions stay at master level
    par = {}

    def root_(x):
        while par.get(x, x) != x:
            par[x] = par.get(par[x], par[x])
            x = par[x]
        return x
    oo = K_[np.lexsort((t1[K_], t0[K_]))]
    brk = np.r_[True, (t0[oo][1:] != t0[oo][:-1]) | (t1[oo][1:] != t1[oo][:-1])]
    gst = np.nonzero(brk)[0]
    gen = np.r_[gst[1:], len(oo)]
    pc = collections.Counter()
    n_shared_groups, n_shared_mo = 0, 0
    for a_, c_ in zip(gst, gen):
        ms = np.unique(gm[oo[a_:c_]])
        if len(ms) > 1:
            n_shared_groups += 1
            n_shared_mo += c_ - a_
            for i_ in range(len(ms)):
                for j_ in range(i_ + 1, len(ms)):
                    pc[(int(ms[i_]), int(ms[j_]))] += 1
    for (ma, mb), cnt in pc.items():
        if cnt >= 2:
            ra, rb = root_(ma), root_(mb)
            if ra != rb:
                par[max(ra, rb)] = min(ra, rb)
    gcl = np.array([root_(int(m)) for m in gm], dtype=np.int64)
    out["clusters"] = {"rule": "masters sharing an exact (t0, t1) with another master >= 2 times form one cluster",
                       "metaorders_in_shared_exact_groups": int(n_shared_mo), "shared_exact_groups": int(n_shared_groups),
                       "masters_primary": int(len(np.unique(gm[K_]))), "clusters_primary": int(len(np.unique(gcl[K_])))}
    ucl, ccl = np.unique(gcl[K_], return_counts=True)
    big_cl = ucl[np.argsort(-ccl)[:3]]
    out["clusters"]["largest3"] = [{"metaorders": int(np.sum(gcl[K_] == c)), "masters": int(len(np.unique(gm[K_][gcl[K_] == c])))}
                                   for c in big_cl]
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

    # ---- D2-bc corrections c_g on the primary sample (master level, exclusions applied; review finding 7)
    csf = np.r_[0.0, np.cumsum(ss * sz)]

    def arr_groups(tstart, eps_):
        """Mean signed D2 error vs the book mid at the last snapshot <= 10 s before each start, by last-trade
        aggressor x 60-s net taker flow (both relative to the side); fallback for flow == 0: the pooled mean."""
        jb_ = np.searchsorted(bt, tstart, "left") - 1
        ok_ = (jb_ >= 0) & ((tstart - bt[np.maximum(jb_, 0)]) <= 10000)
        Tb, bm_, ee = bt[jb_[ok_]], bmid[jb_[ok_]], eps_[ok_]
        it_ = np.searchsorted(tt, Tb, "left") - 1
        ok2 = (it_ >= 0) & ((Tb - tt[np.maximum(it_, 0)]) <= 10000)
        Tb, bm_, ee, it_ = Tb[ok2], bm_[ok2], ee[ok2], it_[ok2]
        err = ee * (px[it_] / bm_ - 1) * 1e4
        agg = ss[it_] * ee
        fl = np.sign(csf[np.searchsorted(tt, Tb, "left")] - csf[np.searchsorted(tt, Tb - 60000, "left")]) * ee
        dd = Tb // 86400000

        def st(m):
            if m.sum() < 2:
                return {"n": int(m.sum())}
            u = np.unique(dd[m])
            dm = np.array([err[m][dd[m] == k].mean() for k in u])
            return {"n": int(m.sum()), "c_bps": float(err[m].mean()),
                    "se_day": float(dm.std(ddof=1) / np.sqrt(len(u))) if len(u) > 1 else None}
        res = {"pooled_fallback": st(np.ones(len(err), bool)), "share_flow_zero": float(np.mean(fl == 0))
               if len(fl) else None}
        for la, lm in (("with", agg > 0), ("against", agg < 0)):
            for fa, fm in (("with", fl > 0), ("against", fl < 0)):
                res[f"lt_{la}_flow_{fa}"] = st(lm & fm)
        return res
    out["arrival_D2bc_primary"] = arr_groups(t0[K_], eps[K_])

    # ---- power: cross-fit losses. Testing structure (user, 2026-12-09): P-1 is the sole primary test at full
    #      alpha; P-2 / P-3 are secondary with Holm over the two. Weights: w = 1 / max(b, b_floor), identical for
    #      every model; b_floor fixed here on April-May.
    rng = np.random.default_rng(SEED)
    mo_all = month
    b_floor = float(np.quantile(b[K_], B_FLOOR_Q))
    wN = 1.0 / np.maximum(b, b_floor)
    out["weights"] = {"rule": f"w = 1 / max(b, b_floor); b_floor = the {B_FLOOR_Q} quantile of b on the April-May "
                              "primary sample; the same weights for every model",
                      "b_floor_bps2": b_floor, "share_of_sample_at_floor": float(np.mean(b[K_] <= b_floor)),
                      "kish_n_eff_primary": kish(wN[K_]), "n_primary": int(len(K_)),
                      "kish_n_eff_unfloored": kish(1.0 / b[K_])}
    comps = {"P-1 E3 vs SQ-cal": ("SQ-cal", "E3"), "P-2 E3 vs NE": ("NE", "E3"), "P-3 E2 vs NE": ("NE", "E2"),
             "E2 vs E0 (MMI reference)": ("E0", "E2"), "E3 vs AL-pub(amp)": ("AL-pub", "E3"),
             "P-weak vs E2": ("E2", "P-weak"), "P-strong vs E2": ("E2", "P-strong"),
             "P-weak vs AL-pub(amp)": ("AL-pub", "P-weak"), "P-strong vs AL-pub(amp)": ("AL-pub", "P-strong")}
    SH = ("E2", "E3", "AL-pub", "P-weak", "P-strong", "SQ-pub", "E3-bybitref")

    def power_cost(sel, weighted=True, R=2000, huber_c=None):
        idx = np.nonzero(sel)[0]
        yk, mk_m, dk, mo = y[idx], gcl[idx], gday[idx], mo_all[idx]
        xq = (Q / V)[idx]
        w = wN[idx] if weighted else np.ones(len(idx))
        shapes = {k: pred[k][idx] for k in SH}
        Dm = np.zeros((len(idx), len(comps)))
        Lsum, res_ = {}, {}
        amps = {}
        for a_, b_ in ((4, 5), (5, 4)):
            tr_, te_ = mo == a_, mo == b_
            pr = {"E0": np.zeros(te_.sum())}
            for k, x in shapes.items():
                a = np.sum(w[tr_] * x[tr_] * yk[tr_]) / np.sum(w[tr_] * x[tr_] ** 2)
                amps.setdefault(k, []).append(float(a))
                pr[k] = a * x[te_]
            cuts = np.quantile(xq[tr_], [0.2, 0.4, 0.6, 0.8])
            btr, bte = np.searchsorted(cuts, xq[tr_], "right"), np.searchsorted(cuts, xq[te_], "right")
            means = np.array([np.sum(w[tr_][btr == k] * yk[tr_][btr == k]) / np.sum(w[tr_][btr == k])
                              for k in range(5)])
            pr["NE"] = means[bte]
            pr["SQ-cal"] = pr["E2"]
            if huber_c is None:
                Lf = {k: (yk[te_] - v) ** 2 * w[te_] for k, v in pr.items()}
            else:                                   # Huber loss on the standardised residual u = (y - yhat) sqrt(w)
                Lf = {}
                for k, v in pr.items():
                    u_ = np.abs(yk[te_] - v) * np.sqrt(w[te_])
                    Lf[k] = np.where(u_ <= huber_c, u_ ** 2, 2 * huber_c * u_ - huber_c ** 2)
            for j, (cn, (bb, mm)) in enumerate(comps.items()):
                Dm[te_, j] = Lf[bb] - Lf[mm]
            for k, v in Lf.items():
                Lsum[k] = Lsum.get(k, 0.0) + float(v.sum())
            for k, v in pr.items():
                res_.setdefault(k, np.zeros(len(idx)))[te_] = yk[te_] - v
        gi_ = np.unique(mk_m, return_inverse=True)[1]
        di_ = np.unique(dk, return_inverse=True)[1]

        def boot(sub):
            gg = np.unique(gi_[sub], return_inverse=True)[1]
            dd = np.unique(di_[sub], return_inverse=True)[1]
            ng_, nd_ = gg.max() + 1, dd.max() + 1
            Dsel = Dm[sub]
            reps = np.empty((R, Dm.shape[1]))
            for r in range(R):
                cg = np.bincount(rng.integers(0, ng_, ng_), minlength=ng_)
                cd = np.bincount(rng.integers(0, nd_, nd_), minlength=nd_)
                wt = cg[gg] * cd[dd]
                reps[r] = wt @ Dsel / max(wt.sum(), 1)
            return reps.var(0, ddof=1)
        v4, v5, v45 = boot(mo == 4), boot(mo == 5), boot(np.ones(len(idx), bool))
        v1 = (v4 + v5) / 2
        A = np.maximum(2 * v45 - v1, 0.0)
        Bc = np.maximum(v1 - A, 0.0)
        mean_d = Dm.mean(0)
        mmi = 0.25 * mean_d[list(comps).index("E2 vs E0 (MMI reference)")]
        # leave-one-cluster-out influence on mean d, and the equal-weight per-cluster mean (5.9 per-master report)
        ncl = gi_.max() + 1
        n_g = np.bincount(gi_, minlength=ncl).astype(float)
        infl = {}
        for j, cn in enumerate(comps):
            S_g = np.bincount(gi_, Dm[:, j], minlength=ncl)
            d_wo = (Dm[:, j].sum() - S_g) / np.maximum(len(idx) - n_g, 1)
            dlt = d_wo - mean_d[j]
            top = np.argsort(-np.abs(dlt))[:3]
            infl[cn] = {"equal_weight_per_cluster_mean_d": float(np.mean(S_g / np.maximum(n_g, 1))),
                        "top3_leave_one_cluster_out_shift": [float(dlt[t]) for t in top],
                        "top3_cluster_n": [int(n_g[t]) for t in top]}
        u0 = (yk ** 2) * w
        o_ = np.sort(u0)[::-1]
        tail = {"share_of_sum_w_y2_top1pct": float(o_[:max(1, len(o_) // 100)].sum() / o_.sum()),
                "n_abs_u_gt_10": int(np.sum(np.sqrt(u0) > 10))}
        rec = {"influence": infl, "tail_concentration_E0": tail, "n": int(len(idx)), "clusters": int(gi_.max() + 1), "masters": int(len(np.unique(gm[idx]))),
               "days": int(di_.max() + 1),
               "kish_n_eff_eval": kish(w), "MMI_cost": float(mmi),
               "amplitudes_by_fold_Apr_May": {k: v for k, v in amps.items()},
               "mean_loss_crossfit": {k: v / len(idx) for k, v in Lsum.items()},
               "unweighted_metrics_bps": {k: {"MAE": float(np.mean(np.abs(v))), "RMSE": float(np.sqrt(np.mean(v ** 2))),
                                              "bias_mean_y_minus_pred": float(np.mean(v))} for k, v in res_.items()},
               "comparisons": {}}
        for j, cn in enumerate(comps):
            seK = {K: float(np.sqrt(A[j] + Bc[j] / K)) for K in (1, 2, 3, 3.5)}
            rec["comparisons"][cn] = {
                "cal_crossfit_mean_d": float(mean_d[j]), "se_2months": float(np.sqrt(v45[j])),
                "se_by_months": {str(K): v for K, v in seK.items()},
                "MDE_alpha05_80": {str(K): (Z["a05"] + Z["p80"]) * v for K, v in seK.items()},
                "MDE_holm2_80": {str(K): (Z["aH2"] + Z["p80"]) * v for K, v in seK.items()},
                "MDE_alphaH_80": {str(K): (Z["aH"] + Z["p80"]) * v for K, v in seK.items()}}
        return rec

    base_ok = valid & ok_p0 & (gday > days[0]) & (~near_pause) & np.isfinite(sig)
    samples = {"primary": keep, "mm_kept": base_ok & (~is_vault_m[gm]), "vault_kept": base_ok & (~is_mm[gm]),
               "mm_and_vault_kept": base_ok}
    res_p = {"noise_weighted": power_cost(keep), "unweighted_bps2": power_cost(keep, weighted=False)}
    # robustness variant for the user's decision (not adopted): Huber loss on u = (y - yhat) sqrt(w), with c the 99%
    # quantile of |u| under E0 on the April-May primary sample
    huber_c = float(np.quantile(np.abs(y[K_]) * np.sqrt(wN[K_]), 0.99))
    res_p["noise_weighted_huber99_proposal"] = power_cost(keep, huber_c=huber_c)
    res_p["noise_weighted_huber99_proposal"]["huber_c"] = huber_c
    res_p["sensitivity_exclusions"] = {k: power_cost(v, R=1000) for k, v in samples.items() if k != "primary"}

    # ---- amplitude discrepancy diagnostics (user item 5; descriptive, not causal): noise-weighted E2 amplitude
    def amp(sel, R=1000):
        idx = np.nonzero(sel)[0]
        if len(idx) < 50:
            return {"n": int(len(idx))}
        x, yy, ww = pred["E2"][idx], y[idx], wN[idx]
        gg = np.unique(gcl[idx], return_inverse=True)[1]
        dd = np.unique(gday[idx], return_inverse=True)[1]
        ng_, nd_ = gg.max() + 1, dd.max() + 1
        reps = np.empty(R)
        for r in range(R):
            m_ = np.bincount(rng.integers(0, ng_, ng_), minlength=ng_)[gg] * \
                np.bincount(rng.integers(0, nd_, nd_), minlength=nd_)[dd]
            reps[r] = np.sum(m_ * ww * x * yy) / np.sum(m_ * ww * x * x)
        return {"n": int(len(idx)), "masters": int(ng_), "amplitude": float(np.sum(ww * x * yy) / np.sum(ww * x * x)),
                "se_two_way": float(reps.std(ddof=1)), "kish_n_eff": kish(ww)}
    pre30 = pre[1800]
    dcut = np.quantile(pre30[K_], [1 / 3, 2 / 3])
    dterc = np.searchsorted(dcut, pre30, "right")
    tsb = np.where(taker_share >= 0.8, "aggressive_ge_0.8", np.where(taker_share >= 0.2, "mixed_0.2_0.8", "passive_lt_0.2"))
    ad = {"all": amp(keep), "pre30_drift_cuts_bps": [float(c) for c in dcut]}
    for t_ in ("aggressive_ge_0.8", "mixed_0.2_0.8", "passive_lt_0.2"):
        ad[f"taker_share_{t_}"] = amp(keep & (tsb == t_))
    for j in range(3):
        ad[f"pre30_tercile_{j}"] = amp(keep & (dterc == j))
        ad[f"aggressive_x_pre30_tercile_{j}"] = amp(keep & (tsb == "aggressive_ge_0.8") & (dterc == j))
    ad["taker_share_p10_p50_p90"] = [float(v) for v in np.percentile(taker_share[K_], [10, 50, 90])]
    out["amplitude_diagnostics"] = ad

    def amp_power(sel, R=1000):
        """MDE of the noise-weighted E2 amplitude for K holdout months, two-way bootstrap, A + B / K scaling."""
        idx = np.nonzero(sel)[0]
        if len(idx) < 200:
            return {"n": int(len(idx))}
        x, yy, ww, mo = pred["E2"][idx], y[idx], wN[idx], mo_all[idx]
        gg0 = np.unique(gcl[idx], return_inverse=True)[1]
        dd0 = np.unique(gday[idx], return_inverse=True)[1]

        def bv(sub):
            gg = np.unique(gg0[sub], return_inverse=True)[1]
            dd = np.unique(dd0[sub], return_inverse=True)[1]
            ng_, nd_ = gg.max() + 1, dd.max() + 1
            xs, ys, ws = x[sub], yy[sub], ww[sub]
            reps = np.empty(R)
            for r in range(R):
                m_ = np.bincount(rng.integers(0, ng_, ng_), minlength=ng_)[gg] *                     np.bincount(rng.integers(0, nd_, nd_), minlength=nd_)[dd]
                reps[r] = np.sum(m_ * ws * xs * ys) / np.sum(m_ * ws * xs * xs)
            return reps.var(ddof=1)
        v4, v5, v45 = bv(mo == 4), bv(mo == 5), bv(np.ones(len(idx), bool))
        v1 = (v4 + v5) / 2
        A = max(2 * v45 - v1, 0.0)
        Bc = max(v1 - A, 0.0)
        return {"n": int(len(idx)), "se_2months": float(np.sqrt(v45)),
                "MDE_alpha05_80": {str(K): float((Z["a05"] + Z["p80"]) * np.sqrt(A + Bc / K)) for K in (1, 2, 3, 3.5)}}

    # ---- representativeness vs the Bybit benchmark regime; institutional stratum (user item 6)
    BM = np.load(benchp)
    bqv, bet, bqd = BM["qv"], BM["eta"], BM["qdep"]
    qv_lo, qv_hi = np.percentile(bqv, [5, 95])
    et_lo, et_hi = np.percentile(bet, [5, 95])
    qv_k = Q / V
    qdep_hl = Q / np.maximum(st0["depth5m"], 1e-6)
    inst = keep & (qv_k >= qv_lo) & (qv_k <= qv_hi) & (eta >= et_lo) & (eta <= et_hi) & (Tsec >= 60) & (Tsec <= 1800)
    pc = lambda x: [float(v) for v in np.percentile(x, [5, 25, 50, 75, 95])]
    dq = np.quantile(np.log10(bqv), np.linspace(0, 1, 11))
    de = np.quantile(np.log10(bet), np.linspace(0, 1, 11))
    cell_b = np.clip(np.searchsorted(dq, np.log10(bqv), "right") - 1, 0, 9) * 10 + \
        np.clip(np.searchsorted(de, np.log10(bet), "right") - 1, 0, 9)
    lq, le = np.log10(np.maximum(qv_k[K_], 1e-12)), np.log10(np.maximum(eta[K_], 1e-12))
    inbox = (lq >= dq[0]) & (lq <= dq[-1]) & (le >= de[0]) & (le <= de[-1])
    cell_h = np.clip(np.searchsorted(dq, lq, "right") - 1, 0, 9) * 10 + np.clip(np.searchsorted(de, le, "right") - 1, 0, 9)
    hcnt = np.bincount(cell_h[inbox], minlength=100)
    out["representativeness"] = {
        "benchmark": "Bybit FIT-a, parents of 5 / 20 / 50 BTC over one 300-s episode at every gap-free 5-min bucket "
                     "(scripts/sim/p3_bybit_benchmark.py)",
        "benchmark_p5_25_50_75_95": {"Q_over_VD": pc(bqv), "participation": pc(bet), "Q_over_depth20": pc(bqd),
                                     "duration_s": [300.0] * 5},
        "hl_primary_p5_25_50_75_95": {"Q_over_VD": pc(qv_k[K_]), "participation": pc(eta[K_]),
                                      "Q_over_depth20": pc(qdep_hl[K_]), "duration_s": pc(Tsec[K_]),
                                      "taker_share": pc(taker_share[K_])},
        "depth_note": "20 levels span about 2 bps on Bybit (tick 0.1) and about 20 bps on HL (tick 1): Q / depth is "
                      "not comparable across venues",
        "maker_taker_note": "HL hidden metaorders are taker runs by construction; taker_share = Q / (Q + the master's "
                            "maker BTC in [t0, t_end]). The benchmark's maker share is policy-dependent (Pillar 1).",
        "share_of_benchmark_mass_in_cells_with_ge20_hl": float(np.mean(hcnt[cell_b] >= 20)),
        "share_of_hl_inside_benchmark_range_joint": float(np.mean(inbox)),
        "stratum_rule": "institutional regime: Q/V_D and participation within the benchmark's [p5, p95], duration "
                        "in [60, 1800] s",
        "stratum_bounds": {"Q_over_VD": [float(qv_lo), float(qv_hi)], "participation": [float(et_lo), float(et_hi)],
                           "duration_s": [60, 1800]},
        "stratum_n": int(inst.sum()), "stratum_masters": int(len(np.unique(gm[inst]))),
        "stratum_amplitude": amp(inst), "stratum_amplitude_power": amp_power(inst),
        "amplitude_power_all": amp_power(keep),
        "amplitude_MMI_proposed": AMP_MMI,
        "reading": "the stratum is powered for amplitude if the Jun-Aug (K = 3) amplitude MDE at alpha 0.05 is <= "
                   "AMP_MMI; otherwise Pillar 3 cannot validate amplitude for the simulator's regime (user, 2026-12-09)"}
    out["power_institutional"] = power_cost(inst) if inst.sum() >= 200 else {"n": int(inst.sum()),
                                                                            "note": "too few for a power analysis"}
    out["power_cost"] = res_p
    mo = mo_all[K_]

    # ---- power: decay retention
    ugm, gim = np.unique(gcl[K_], return_inverse=True)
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

    # ---- TWAPs with intent (user item 5): Perold (1988) implementation shortfall against the INTENDED size
    def amp_arr(x, yy, ww, g, d, R=1000):
        if len(x) < 50:
            return {"n": int(len(x))}
        gg = np.unique(g, return_inverse=True)[1]
        dd = np.unique(d, return_inverse=True)[1]
        ng_, nd_ = gg.max() + 1, dd.max() + 1
        reps = np.empty(R)
        for r in range(R):
            m_ = np.bincount(rng.integers(0, ng_, ng_), minlength=ng_)[gg] * \
                np.bincount(rng.integers(0, nd_, nd_), minlength=nd_)[dd]
            reps[r] = np.sum(m_ * ww * x * yy) / np.sum(m_ * ww * x * x)
        return {"n": int(len(x)), "masters": int(ng_), "amplitude": float(np.sum(ww * x * yy) / np.sum(ww * x * x)),
                "se_two_way": float(reps.std(ddof=1)), "kish_n_eff": kish(ww)}

    recs_tw, nfiles = {}, 0
    PRIO = {"finished": 3, "terminated": 3, "error": 3, "stopped": 3, "activated": 1, "waitingForTrigger": 0}
    n_unreadable, n_trigger = 0, 0
    for fpath in glob.glob(f"{meta}/twap/*.json"):
        nfiles += 1
        try:
            with open(fpath) as fh:
                L_ = json.load(fh)
        except (OSError, ValueError):
            n_unreadable += 1
            continue
        if not isinstance(L_, list):
            n_unreadable += 1
            continue
        for x in L_:
            if not isinstance(x, dict):
                continue
            st_ = x.get("state") or {}
            if not (S0 - 86400000 <= int(st_.get("timestamp") or 0) < CAL_END):
                continue                           # only TWAPs announced in (or just before) April-May are kept
            if st_.get("coin") == "BTC" and x.get("twapId") is not None:
                k_ = int(x["twapId"])
                # several records per TWAP are possible (status changes): keep the terminal one
                pr_new = PRIO.get(str((x.get("status") or {}).get("status")), 0)
                pr_old = PRIO.get(str((recs_tw.get(k_, {}).get("status") or {}).get("status")), -1)
                if pr_new >= pr_old:
                    recs_tw[k_] = x
    itw = np.nonzero(tw > 0)[0]
    itw = itw[np.lexsort((tt[itw], tw[itw]))]
    idv = tw[itw]
    stt = np.r_[0, np.nonzero(np.diff(idv.astype(np.int64)))[0] + 1] if len(itw) else np.zeros(0, int)
    ent = np.r_[stt[1:], len(itw)]
    T_ = {k: [] for k in ("pop", "y", "pred", "b", "master", "day", "fill_ratio", "fee_bps", "status", "ta", "eps")}
    status_counts = {}
    for a_, c_ in zip(stt, ent):
        ii = itw[a_:c_]
        tid = int(idv[a_])
        m_ = int(mas[ii[0]])
        if is_vault_m[m_] or is_mm[m_]:
            continue
        side = float(ss[ii[0]])
        r_ = recs_tw.get(tid)
        tf = tt[ii]
        if r_ is None:
            pop, ta, S_int, te = "missing_intent", int(tf[0]), float(sz[ii].sum()), int(tf[-1])
            stat = "missing"
        else:
            stt_ = r_["state"]
            stat = str((r_.get("status") or {}).get("status"))
            pop = ("completed" if stat == "finished" else
                   "incomplete_failed" if stat in ("terminated", "error", "stopped") else "status_other")
            if stt_.get("trigger") is not None:      # triggered TWAPs: the timestamp is creation, not the start
                n_trigger += 1
                status_counts["excluded_triggered"] = status_counts.get("excluded_triggered", 0) + 1
                continue
            ta = int(stt_.get("timestamp", tf[0]))
            if tf[0] - ta > 60000:                   # first fill > 60 s after the announcement: start unclear
                status_counts["excluded_late_first_fill"] = status_counts.get("excluded_late_first_fill", 0) + 1
                continue
            S_int = float(stt_["sz"])
            te = ta + int(float(stt_.get("minutes", 0)) * 60000)
        status_counts[stat] = status_counts.get(stat, 0) + 1
        if ta < S0 + 86400000 or te >= CAL_END or S_int <= 0:
            continue
        if any((te + 3600000 >= pa) and (ta - 3600000 <= pb) for pa, pb in pauses):
            continue
        j0 = np.searchsorted(tt, ta, "left") - 1
        if j0 < 0 or ta - tt[j0] > 10000:
            continue
        pd_ = px[j0]
        Se = float(sz[ii].sum())
        Su = max(S_int - Se, 0.0) if pop != "missing_intent" else 0.0
        pe = p_at(te) if Su > 0 else pd_
        cost = np.sum(side * (px[ii] - pd_) * sz[ii]) + side * (pe - pd_) * Su
        k_ = ta // 86400000
        sgc, vcc = csv[k_][0], csv[k_][1]
        tau_ = np.r_[(tf - tt[j0]) / 1000.0, [(te - tt[j0]) / 1000.0] if Su > 0 else []]
        w_ = np.r_[sz[ii], [Su] if Su > 0 else []] / S_int
        o_ = np.argsort(tau_, kind="stable")
        tau_, w_ = tau_[o_], w_[o_]
        cwt = np.cumsum(w_)
        S2_ = float(np.sum(w_ * tau_ * (w_ + 2 * (cwt[-1] - cwt))))
        T_["pop"].append(pop)
        T_["y"].append(cost / (pd_ * S_int) * 1e4 - sprd.get(k_ - 1, np.nan) / 2 * (Se / S_int))
        T_["pred"].append((2 / 3) * E2_Y * sgc * np.sqrt(S_int / vcc) * 1e4)
        T_["b"].append(float(sig_s2(np.array([ta]))[0]) * S2_ * 1e8 + E_D2)
        T_["master"].append(m_)
        T_["day"].append(int(k_))
        T_["fill_ratio"].append(Se / S_int)
        T_["fee_bps"].append(float(fee[ii].sum() / np.sum(px[ii] * sz[ii]) * 1e4))
        T_["status"].append(stat)
        T_["ta"].append(ta)
        T_["eps"].append(side)
    T_ = {k: np.array(v) for k, v in T_.items()}
    twr = {"twap_history_files": nfiles, "twap_history_complete": twap_done, "unreadable_files": n_unreadable,
           "triggered_excluded": n_trigger, "btc_twap_records": len(recs_tw), "status_counts_apr_may_ids": status_counts,
           "definition": "IS = [sum eps (p_k - p_d) q_k + eps (p(t_end_planned) - p_d) (S_int - S_exec)] / (p_d S_int), "
                         "p_d = the last trade before the announcement (<= 10 s); minus half the causal spread on the "
                         "executed share; fees separate. Missing intent: execution-only, against the first fill."}
    if not twap_done:
        twr["note"] = "twapHistory pull incomplete: TWAP results not reported in this run"
    elif len(T_["y"]):
        wT = 1.0 / np.maximum(T_["b"], b_floor)
        twr["arrival_D2bc_twap"] = arr_groups(np.array(T_["ta"]), np.array(T_["eps"]))
        for pop in ("completed", "incomplete_failed", "status_other", "missing_intent"):
            mm_ = T_["pop"] == pop
            twr[pop] = {"n": int(mm_.sum()),
                        "fill_ratio_p10_p50_p90": [float(v) for v in np.percentile(T_["fill_ratio"][mm_], [10, 50, 90])]
                        if mm_.sum() else None,
                        "IS_bps_p10_p50_p90": [float(v) for v in np.percentile(T_["y"][mm_], [10, 50, 90])]
                        if mm_.sum() else None,
                        "fee_bps_p50": float(np.median(T_["fee_bps"][mm_])) if mm_.sum() else None,
                        "E2_amplitude": amp_arr(T_["pred"][mm_], T_["y"][mm_], wT[mm_], T_["master"][mm_],
                                                T_["day"][mm_])}
        both = np.isin(T_["pop"], ["completed", "incomplete_failed"])
        twr["completed_plus_incomplete_E2_amplitude"] = amp_arr(T_["pred"][both], T_["y"][both], wT[both],
                                                                T_["master"][both], T_["day"][both])
    out["twap_intent"] = twr

    # ---- holdout decision: the PRE-SET rule (docstring), applied mechanically (user item 8); the same check
    #      under the new testing structure is reported alongside
    pw = res_p["noise_weighted"]
    mmi = pw["MMI_cost"]
    prim = ["P-1 E3 vs SQ-cal", "P-2 E3 vs NE", "P-3 E2 vs NE"]
    c1 = all(pw["comparisons"][c]["MDE_alphaH_80"]["2"] <= mmi for c in prim)
    c2 = all(pw["comparisons"][c]["MDE_alpha05_80"]["1"] <= mmi for c in prim) and \
        dec["7200"]["weighted"]["MDE_R_alpha05_80"]["1"] <= 0.15
    a1 = all(pw["comparisons"][c]["MDE_alphaH_80"]["3"] <= mmi for c in prim)
    a2 = all(pw["comparisons"][c]["MDE_alpha05_80"]["3.5"] <= mmi for c in prim) and \
        dec["7200"]["weighted"]["MDE_R_alpha05_80"]["3.5"] <= 0.15
    cmp_ = pw["comparisons"]
    n1 = cmp_[prim[0]]["MDE_alpha05_80"]["2"] <= mmi and all(cmp_[c]["MDE_holm2_80"]["2"] <= mmi for c in prim[1:])
    n2 = cmp_[prim[0]]["MDE_alpha05_80"]["1"] <= mmi and all(cmp_[c]["MDE_holm2_80"]["1"] <= mmi for c in prim[1:]) and \
        dec["7200"]["weighted"]["MDE_R_alpha05_80"]["1"] <= 0.15
    out["holdout_decision"] = {"B_jun_jul_primary_power": c1, "B_august_confirmation_power": c2,
                               "A_jun_aug_primary_power": a1, "A_dec_mar_confirmation_power": a2,
                               "choice": "B" if (c1 and c2) else "A",
                               "new_structure_check": {"B_jun_jul": bool(n1), "B_august": bool(n2),
                                                       "would_choose": "B" if (n1 and n2) else "A"},
                               "note": "pre-set rule applied mechanically; assumes holdout months carry as many "
                                       "qualifying metaorders as Apr-May"}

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
    out["inputs_md5"] = inputs_md5                 # hashed at the start of the run
    out["secs"] = round(time.time() - t_start, 1)
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=True, default=float)
    np.savez_compressed(tabp, keep=keep, t0=t0, t1=t1, eps=eps, Q=Q, V=V, sig=sig, y=y, y_raw=y_raw, b=b,
                        fee_bps=fee_bps, Tsec=Tsec, eta=eta, nord=nord, nfill=nfill, master=gm, day=gday,
                        m_hl=m_hl, m_bb=m_bb, omega=omega, dnext=dnext, s2=s2,
                        **{f"pred_{k}": v for k, v in pred.items()}, **{f"r_{h}": v for h, v in resp.items()},
                        **{f"pre_{h}": v for h, v in pre.items()}, **{f"e3lvl_{h}": v for h, v in e3_lvl.items()},
                        z_hl=z_hl, valid=valid, near_pause=near_pause, taker_share=taker_share, inst=inst,
                        wN=wN, depth5m=st0["depth5m"])
    print(json.dumps({k: v for k, v in out.items() if k not in ("rules", "power_cost", "power_decay",
                                                                "power_institutional", "representativeness",
                                                                "amplitude_diagnostics", "twap_intent")}, indent=1,
                     default=float)[:5000])


if __name__ == "__main__":
    main(*sys.argv[1:7])
