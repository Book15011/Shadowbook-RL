"""Pillar 3 metaorder table for a WINDOW (amendment 5.36, "Code for June-August": "The table is built by
p3_calib.py's table code, changed only in its date window. It uses the frozen exclusion lists, mapping, b_floor,
D2-bc corrections, benchmark v2 and 5.28 rule"). This file is p3_calib.py lines 1-555 (the table code) with
asserted edits only (make_holdout_table.py); the power analysis and the pre-freeze checks are removed.
Modes:
  cal  2026-04-01..05-31, scoring from 04-02 (04-01 history only), exactly as p3_calib.py. It reproduces the stored
       April-May table and WRITES the frozen inputs (market-making masters, the HL state reference and norm,
       b_floor) to <frozen_json>.
  ja   loads 2026-05-22..08-31 (May 22-31 = history for the causal sigma_D / V_D, the previous day's spread, the
       60-min pre-start windows and the run reconstruction); scores metaorders starting 2026-06-01..08-31; READS
       <frozen_json>; asserts that nothing at or after 2026-09-01 is read. No cost statistic is computed or
       printed (blind gate, 5.36).
Population (primary cell, PROVISIONAL mapping):
  - hidden metaorders per MASTER: sub-accounts are mapped where the metadata pull already has the role; otherwise
    the address is its own master;
  - taker fills only; native-TWAP, liquidation and vault-transfer fills removed;
  - same master and side; split at a gap > 30 min or a side flip; >= 10 distinct orders; <= 24 h.
Excluded:
  - vault masters;
  - market-making masters (median active day: maker share >= 0.70 and |net| / gross <= 0.10);
  - starts on a history day (cal: 2026-04-01; ja: 2026-05-22..31);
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
Power (p3_calib.py's rules, kept verbatim for reference; this file does not run the power analysis):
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
v3 additions (user review 2026-12-10, before the freeze; calibration only, separate RNG so every value above is
unchanged): C1 primary-loss candidates (raw, noise-weighted unfloored, floored) judged on power and stability only;
C2 cluster diagnostics (threshold sensitivity, day-shift baseline, counterparty shares, leave-large-clusters-out);
C3 NE diagnostics; C4 conditional response regression for decay; C5 TWAP cost decomposition and regime; C6 every
impact model against E0, amplitude refit and zero refit.
usage: p3_holdout_table.py <cal|ja> <hl_btc_dir> <hl_meta_dir> <repo_root> <out_json> <table_npz> <bybit_benchmark_npz> <frozen_json>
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

def _ms(y_, m_, d_):
    return int(datetime(y_, m_, d_, tzinfo=timezone.utc).timestamp() * 1000)


# mode -> (first loaded day, first scored day, end of window (exclusive), month globs)
WINDOWS = {"cal": ("2026-04-01", _ms(2026, 4, 2), _ms(2026, 6, 1), ("2026-04-*", "2026-05-*")),
           "ja": ("2026-05-22", _ms(2026, 6, 1), _ms(2026, 9, 1),
                  ("2026-05-2[2-9]", "2026-05-3[01]", "2026-06-*", "2026-07-*", "2026-08-*"))}
CAL0 = S0 = CAL_END = NS = SCORE0 = None
BENCH_V2_MD5 = "98b8c665718b71db0b13756d0faba07e"     # results/sim/p3_bybit_benchmark.npz (v2, 5.36)
B_FLOOR_FROZEN = 0.4117619145045019                   # p3_power.json weights.b_floor_bps2 (April-May)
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


def main(mode, d, meta, root, outp, tabp, benchp, frozenp):
    global CAL0, S0, CAL_END, NS, SCORE0
    t_start = time.time()
    CAL0, SCORE0, CAL_END, globs_ = WINDOWS[mode]
    S0 = _ms(*[int(v) for v in CAL0.split("-")])
    NS = (CAL_END - S0) // 1000
    assert CAL_END <= _ms(2026, 9, 1), "2026-09-01 onward is untouched"
    FROZEN = json.load(open(frozenp)) if mode == "ja" else {}
    inputs_md5 = {q: md5(f"{root}/{q}") for q in ("results/sim/f2_frozen.json", "results/sim/f1_values.json",
                                                   "src/envs/impact_state.py", "src/envs/market_impact.py",
                                                   "scripts/sim/p3_calib.py")}
    inputs_md5["p3_holdout_table.py"] = md5(__file__)
    inputs_md5["bybit_benchmark_npz"] = md5(benchp)
    for q in ("roles.jsonl", "subaccounts.jsonl", "vaults.jsonl"):
        inputs_md5[f"hl_meta/{q}"] = md5(f"{meta}/{q}") if os.path.exists(f"{meta}/{q}") else None
    hh = hashlib.md5()
    for q in sorted(glob.glob(f"{meta}/twap/*.json")):
        hh.update(os.path.basename(q).encode())
        with open(q, "rb") as fh:
            hh.update(fh.read())
    inputs_md5["hl_meta/twap_dir"] = hh.hexdigest()
    meta_md5 = {k: v for k, v in inputs_md5.items() if k.startswith("hl_meta/")}
    if mode == "ja":       # the frozen mapping, vault list and benchmark v2 (5.36)
        assert meta_md5 == FROZEN["hl_meta_md5"], "address metadata differ from the April-May run"
        assert inputs_md5["bybit_benchmark_npz"] == BENCH_V2_MD5, "not benchmark v2"
        assert float(FROZEN["b_floor"]) == B_FLOOR_FROZEN
    else:
        FROZEN["hl_meta_md5"] = meta_md5
    sys.path.insert(0, root)
    from src.envs import impact_state as IS
    from src.envs.market_impact import day_sigma
    P = json.load(open(f"{root}/results/sim/f2_frozen.json"))["params"]
    E3 = P["E3"]
    AL = json.load(open(f"{root}/results/sim/f1_values.json"))["AL_pub"]
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    Fl = sorted(q for g_ in globs_ for q in glob.glob(f"{d}/fills/date={g_}.parquet"))
    Bl = sorted(q for g_ in globs_ for q in glob.glob(f"{d}/books/date={g_}.parquet"))
    assert len(Fl) == len(Bl) == (CAL_END - S0) // 86400000, (len(Fl), len(Bl))
    F = "[" + ", ".join(f"'{q}'" for q in Fl) + "]"
    B = "[" + ", ".join(f"'{q}'" for q in Bl) + "]"
    lo_, hi_ = con.execute(f"SELECT min(epoch_ms(timestamp)), max(epoch_ms(timestamp)) FROM read_parquet({F})").fetchone()
    assert lo_ >= S0 and hi_ < CAL_END, (lo_, hi_)
    con.execute(f"""CREATE TABLE f AS SELECT epoch_ms(timestamp) t, CASE WHEN side = 'buy' THEN 1 ELSE -1 END s,
        price::DOUBLE px, size::DOUBLE sz, address, order_id oid, coalesce(twap_id, 0) tw,
        coalesce(is_liquidation, false) liq, coalesce(direction = 'Net Child Vaults', false) ncv,
        coalesce(fee::DOUBLE, 0) fee, crossed, trade_id FROM read_parquet({F})""")
    con.execute("CREATE TABLE ad AS SELECT address, (row_number() OVER (ORDER BY address) - 1)::INT aid "
                "FROM (SELECT DISTINCT address FROM f)")
    addr = con.execute("SELECT address FROM ad ORDER BY aid").fetchnumpy()["address"]
    T = con.execute("SELECT t, s, px, sz, aid, oid, tw, liq, ncv, fee FROM f JOIN ad USING (address) "
                    "WHERE crossed ORDER BY t, trade_id").fetchnumpy()
    MK = con.execute("SELECT aid, (t // 86400000)::INT di, "
                     "sum(CASE WHEN crossed THEN 0 ELSE round(sz * 1e5)::BIGINT END) mk, "
                     "sum(CASE WHEN crossed THEN round(sz * 1e5)::BIGINT ELSE 0 END) tk, "
                     "sum(s * round(sz * 1e5)::BIGINT) net FROM f JOIN ad USING (address) GROUP BY 1, 2").fetchnumpy()
    BK = con.execute(f"""SELECT epoch_ms(time) t, (bids[1].px + asks[1].px) / 2 mid, asks[1].px - bids[1].px spr,
        (list_sum(list_transform(bids, x -> x.sz)) + list_sum(list_transform(asks, x -> x.sz))) / 2 dep
        FROM read_parquet({B}) ORDER BY t""").fetchnumpy()
    MF = con.execute("SELECT t, aid, sz FROM f JOIN ad USING (address) WHERE NOT crossed").fetchnumpy()
    TIDq = con.execute("SELECT t, trade_id FROM f JOIN ad USING (address) WHERE crossed ORDER BY t, trade_id").fetchnumpy()
    MTq = con.execute("SELECT trade_id, aid FROM f JOIN ad USING (address) WHERE NOT crossed ORDER BY trade_id").fetchnumpy()
    TWM = con.execute("SELECT sum(CASE WHEN crossed THEN 0 ELSE 1 END), sum(CASE WHEN crossed THEN 1 ELSE 0 END) "
                      "FROM f WHERE tw > 0").fetchone()
    MS = con.execute("SELECT m.t, am.aid, m.s * m.sz AS ssz, k.taid FROM f m JOIN ad am ON m.address = am.address "
                     "JOIN (SELECT f2.trade_id, a2.aid AS taid FROM f f2 JOIN ad a2 ON f2.address = a2.address "
                     "WHERE f2.crossed) k ON m.trade_id = k.trade_id WHERE NOT m.crossed").fetchnumpy()
    n_mk_rows = con.execute("SELECT count(*) FROM f WHERE NOT crossed").fetchone()[0]
    assert len(MS["t"]) == n_mk_rows                                  # every maker row has its taker row
    con.close()
    bt = BK["t"].astype(np.int64)
    assert bt.min() >= S0 and bt.max() < CAL_END
    bmid, bspr, bdep = BK["mid"].astype(float), BK["spr"].astype(float), BK["dep"].astype(float)
    tt, ss = T["t"].astype(np.int64), T["s"].astype(np.int64)
    px, sz, aid = T["px"].astype(float), T["sz"].astype(float), T["aid"].astype(np.int64)
    oid, tw = T["oid"].astype(np.uint64), T["tw"].astype(np.uint64)
    liq, ncv, fee = T["liq"].astype(bool), T["ncv"].astype(bool), T["fee"].astype(float)
    n_tape = len(tt)
    assert np.array_equal(TIDq["t"].astype(np.int64), tt)          # taker trade ids aligned with the T rows
    TID = TIDq["trade_id"].astype(np.uint64)
    MT_tid, MT_aid = MTq["trade_id"].astype(np.uint64), MTq["aid"].astype(np.int64)
    assert np.all(MT_tid[1:] >= MT_tid[:-1])                        # maker rows sorted by trade id (review finding 6)
    del TIDq, MTq
    out = {"version": "P3 metaorder table (p3_calib.py table code)", "mode": mode,
           "window_loaded": [CAL0, datetime.fromtimestamp(CAL_END / 1000 - 86400, timezone.utc).strftime("%Y-%m-%d")],
           "first_scored_day": datetime.fromtimestamp(SCORE0 / 1000, timezone.utc).strftime("%Y-%m-%d"),
           "rules": __doc__.split("usage:")[0], "n_taker_fills": int(n_tape)}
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
    out["mapping"] = {"roles_fetched": len(role), "addresses_in_btc_window": int(len(addr)),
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
    if mode == "ja":       # 5.3: market makers decided on calibration days only, frozen as a list
        mm_set = set(FROZEN["mm_masters"])
        is_mm = np.array([str(v) in mm_set for v in mnames], dtype=bool)
    else:
        FROZEN["mm_masters"] = sorted(str(v) for v in mnames[is_mm])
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
    out["pauses_window"] = len(pauses)
    # report-only (review 2026-12-11; not applied, as in p3_calib): 5.13's day rule (>= 1,430 book snapshots) and
    # gaps > 60 s without trades in which the book mid moved (not pauses)
    nb_day = collections.Counter((bt // 86400000).tolist())
    out["report_only_data_checks"] = {
        "days_below_1430_book_snapshots": {datetime.fromtimestamp(k_ * 86400, timezone.utc).strftime("%Y-%m-%d"):
                                           int(v_) for k_, v_ in sorted(nb_day.items()) if v_ < 1430},
        "trade_gaps_over_60s_with_mid_change": int(len(gi) - len(pauses))}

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
    if mode == "ja":       # 5.8 V1: the HL state reference is the calibration medians (frozen)
        ref_hl = FROZEN["ref_hl"]
    csn = np.r_[0.0, np.cumsum(ss * sz)]
    Nb = csn[np.searchsorted(tt, s0b + 300000, "left")] - csn[np.searchsorted(tt, s0b, "left")]
    svb = np.array([csv[k] for k in (s0b // 86400000)])
    Xb = svb[:, 0] * np.sqrt(np.abs(Nb) / svb[:, 1])
    mraw = IS.multiplier(IS.state_z(stb, np.arange(len(s0b)), ref_hl), E3["coef"], 1.0, E3["lo"], E3["hi"])
    norm_hl = float(np.sum(mraw * Xb) / np.sum(Xb))
    if mode == "ja":
        norm_hl = float(FROZEN["norm_hl"])
    else:
        FROZEN["ref_hl"], FROZEN["norm_hl"] = ref_hl, norm_hl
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
    keep = valid & ok_p0 & (gday >= SCORE0 // 86400000) & (~is_vault_m[gm]) & (~is_mm[gm]) & (~near_pause) & \
        np.isfinite(sig)
    assert np.all(t1[keep] < CAL_END)
    out["kept_ending_in_last_30_min_of_window"] = int(np.sum(keep & (t1 >= CAL_END - 1800000)))
    sc_ = gday >= SCORE0 // 86400000
    out["counts"] = {"valid_primary_cell": int(valid.sum()),
                     "minus_history_days": int((valid & sc_).sum()),
                     "minus_vault_masters": int((valid & sc_ & ~is_vault_m[gm]).sum()),
                     "minus_mm_masters": int((valid & sc_ & ~is_vault_m[gm] & ~is_mm[gm]).sum()),
                     "minus_pause_windows": int((valid & sc_ & ~is_vault_m[gm] & ~is_mm[gm]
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
    qd = lambda x: [round(float(v), 4) for v in np.nanpercentile(x[K_], [10, 50, 90])]
    out["descriptive_p10_p50_p90"] = {     # membership and predictions only: no realised cost (blind, 5.36)
        "Q_btc": qd(Q), "Q_over_VD": qd(Q / V), "duration_s": qd(Tsec), "participation": qd(eta),
        "n_orders": qd(nord.astype(float)), "E2_pred_bps": qd(pred["E2"]), "E3_pred_bps": qd(pred["E3"]),
        "half_spread_bps": qd(half_s), "sqrt_b_bps": qd(np.sqrt(b)), "m_hl": qd(m_hl), "m_bybitref": qd(m_bb)}

    # ---- weights (b_floor frozen on April-May) and the institutional regime (5.28 rule, benchmark v2)
    if mode == "ja":
        b_floor = float(FROZEN["b_floor"])
    else:
        b_floor = float(np.quantile(b[K_], B_FLOOR_Q))
        FROZEN["b_floor"] = b_floor
    wN = 1.0 / np.maximum(b, b_floor)
    BM = np.load(benchp)
    qv_lo, qv_hi = np.percentile(BM["qv"], [5, 95])
    et_lo, et_hi = np.percentile(BM["eta"], [5, 95])
    inst = keep & (Q / V >= qv_lo) & (Q / V <= qv_hi) & (eta >= et_lo) & (eta <= et_hi) & (Tsec >= 60) & (Tsec <= 1800)
    out["institutional"] = {"bounds": {"Q_over_VD": [float(qv_lo), float(qv_hi)],
                                       "participation": [float(et_lo), float(et_hi)], "duration_s": [60, 1800]},
                            "n": int(inst.sum()), "masters": int(len(np.unique(gm[inst])))}
    out["b_floor_bps2"] = b_floor
    out["inputs_md5"] = inputs_md5
    out["secs"] = round(time.time() - t_start, 1)
    if mode == "cal":
        FROZEN["source"] = "p3_holdout_table.py cal mode (April-May); amendment 5.3, 5.8 V1, 5.9"
        with open(frozenp, "w") as fh:
            json.dump(FROZEN, fh, indent=1)
    out["frozen_inputs_md5"] = md5(frozenp)
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=True, default=float)
    np.savez_compressed(tabp, keep=keep, t0=t0, t1=t1, eps=eps, Q=Q, V=V, sig=sig, y=y, y_raw=y_raw, b=b,
                        fee_bps=fee_bps, Tsec=Tsec, eta=eta, nord=nord, nfill=nfill, master=gm, day=gday,
                        m_hl=m_hl, m_bb=m_bb, omega=omega, dnext=dnext, s2=s2,
                        **{f"pred_{k}": v for k, v in pred.items()}, **{f"r_{h}": v for h, v in resp.items()},
                        **{f"pre_{h}": v for h, v in pre.items()}, **{f"e3lvl_{h}": v for h, v in e3_lvl.items()},
                        z_hl=z_hl, valid=valid, near_pause=near_pause, taker_share=taker_share, inst=inst,
                        wN=wN, depth5m=st0["depth5m"], master_name=mnames[gm].astype(str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rules",)}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:9])
