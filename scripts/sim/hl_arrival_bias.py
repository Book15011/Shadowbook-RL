"""Pillar 3, before the amendment is frozen (user request 2026-12-09, item 2): DIRECTIONAL bias of the trade-based
arrival-price estimators, on CALIBRATION days only (2026-04-01..05-31; asserted). No cost, drift or price path after
any start is computed; the median E2-PREDICTED cost (from causal sigma_D / V_D and size only) sets the scale.

Where a 1-min book snapshot T lies in (t0 - 10 s, t0] before a metaorder start t0, each estimator is evaluated AT T
(trades strictly before T) and compared with the book mid at T. Signed error (bps) = eps * (estimate / mid - 1), with
eps = +1 for a buy metaorder: a positive value means the arrival price is biased in the metaorder's direction, which
UNDERSTATES its cost by the same amount.
Estimators:
  D1  mean of the last buyer- and last seller-initiated trade prices (both <= 10 s old)
  D2  last trade, either side (<= 10 s old)                       [proposed primary]
  D3  D1 if both sides <= 2 s old, else D2
  D4  D2 minus its aggressor sign x half the quoted spread at the previous snapshot (bounce-corrected last trade)
Groups: metaorder side; pre-start flow (sign of net taker volume in the 60 s before T, relative to eps: with /
against / none); the last trade's aggressor relative to eps.
2x2 groups (added 2026-12-09, after the first run): last trade with / against x flow with / against; their D2
means are frozen as the per-group correction of the bias-corrected last trade (a sensitivity estimator).
Decision rule (written before the first run): the D2 directional bias is economically meaningful if, in the pooled sample
or in any group with n >= 500, |mean signed error| >= min(0.25 bp, 10% of the median E2-predicted cost of the same
starts). Inference: SE of the mean from day means (days as clusters).
usage: hl_arrival_bias.py <hl_btc_dir> <repo_root> <out_json>
"""
import json
import sys

import duckdb
import numpy as np

LAST = "2026-05-31"


def main(d, root, outp):
    sys.path.insert(0, root)
    from src.envs import impact_state as IS
    from src.envs.market_impact import day_sigma
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    files = f"{d}/fills/date=2026-0[45]-*.parquet"
    days = [r[0] for r in con.execute(f"SELECT DISTINCT timestamp::DATE::VARCHAR FROM read_parquet('{files}')").fetchall()]
    assert max(days) <= LAST and min(days) >= "2026-04-01", days
    tr = con.execute(f"""SELECT epoch_ms(timestamp) t, side, price::DOUBLE px, size::DOUBLE sz, address, order_id,
                         twap_id, is_liquidation liq, timestamp::DATE::VARCHAR AS day
                         FROM read_parquet('{files}') WHERE crossed ORDER BY t, trade_id""").df()
    bk = con.execute(f"""SELECT epoch_ms(time) t, (bids[1].px + asks[1].px) / 2 AS mid, asks[1].px - bids[1].px AS spr,
                         time::DATE::VARCHAR AS day FROM read_parquet('{d}/books/date=2026-0[45]-*.parquet') ORDER BY t""").df()
    assert bk.day.max() <= LAST
    # causal sigma_D / V_D (HL: sigma from the 1-min book mids, the env's day_sigma; V = taker volume)
    ds = {}
    for day in sorted(set(days)):
        b = bk[bk.day == day]
        ds[day] = (day_sigma(b.t.values, b.mid.values), float(tr.sz.values[tr.day.values == day].sum()))
    sgn = np.where(tr.side.values == "buy", 1.0, -1.0)
    tt, px = tr.t.values.astype(np.int64), tr.px.values
    tb, pb = tt[sgn > 0], px[sgn > 0]
    ts_, ps = tt[sgn < 0], px[sgn < 0]
    csf = np.r_[0.0, np.cumsum(sgn * tr.sz.values)]

    h = tr[(tr.twap_id.fillna(0) == 0) & (~tr.liq.fillna(False))].sort_values(["address", "t"], kind="stable")
    a, s, t = h.address.values, h.side.values, h.t.values.astype(np.int64)
    same = np.r_[False, (a[1:] == a[:-1]) & (s[1:] == s[:-1])]
    gap = np.r_[np.inf, np.diff(t)] / 60000.0
    g = h.assign(m=np.cumsum(~(same & (gap <= 30)))).groupby("m").agg(
        t0=("t", "min"), t1=("t", "max"), n_orders=("order_id", "nunique"), side=("side", "first"),
        Q=("sz", "sum"), day=("day", "first"))
    g = g[(g.n_orders >= 10) & ((g.t1 - g.t0) <= 86400000)]
    tw = tr[tr.twap_id.fillna(0) > 0].groupby("twap_id").agg(t0=("t", "min"), side=("side", "first"),
                                                             Q=("sz", "sum"), day=("day", "first"))
    out = {"days": [min(days), max(days), len(days)], "note": "address-level hidden metaorders (primary cell); "
           "calibration days only; no realised costs", "rule": __doc__.split("Decision rule")[1].strip()}
    for lab, G in (("hidden_primary", g), ("twap", tw)):
        G = G[G.day > "2026-04-01"]                      # 04-01 is history only (no causal sigma / V)
        sv = np.array([IS.causal_sv(x, ds) for x in G.day.values])
        pred = (2 / 3) * 1.396 * sv[:, 0] * np.sqrt(G.Q.values / sv[:, 1]) * 1e4
        t0 = G.t0.values.astype(np.int64)
        eps = np.where(G.side.values == "buy", 1.0, -1.0)
        j = np.searchsorted(bk.t.values, t0, side="left") - 1
        near = (j >= 1) & ((t0 - bk.t.values[np.maximum(j, 0)]) <= 10000)
        j, t0n, eps, pred_n, dayn = j[near], t0[near], eps[near], pred[near], G.day.values[near]
        T, bm = bk.t.values[j].astype(np.int64), bk.mid.values[j]
        sprev = bk.spr.values[j - 1]
        jb = np.searchsorted(tb, T, side="left") - 1
        js = np.searchsorted(ts_, T, side="left") - 1
        ok = (jb >= 0) & (js >= 0)
        T, bm, sprev, eps, pred_n, dayn, jb, js = T[ok], bm[ok], sprev[ok], eps[ok], pred_n[ok], dayn[ok], jb[ok], js[ok]
        ab, as2 = (T - tb[jb]) / 1000.0, (T - ts_[js]) / 1000.0
        d1 = (pb[jb] + ps[js]) / 2
        lastbuy = ab <= as2
        d2 = np.where(lastbuy, pb[jb], ps[js])
        agg = np.where(lastbuy, 1.0, -1.0)
        d3 = np.where(np.maximum(ab, as2) <= 2, d1, d2)
        d4 = d2 - agg * sprev / 2
        iT = np.searchsorted(tt, T, side="left")
        i60 = np.searchsorted(tt, T - 60000, side="left")
        flow = np.sign(csf[iT] - csf[i60]) * eps
        okk = {"D1": np.maximum(ab, as2) <= 10, "D2": np.minimum(ab, as2) <= 10}
        okk["D3"] = okk["D2"]; okk["D4"] = okk["D2"]
        est = {"D1": d1, "D2": d2, "D3": d3, "D4": d4}
        groups = {"all": np.ones(len(T), bool), "buy": eps > 0, "sell": eps < 0, "flow_with": flow > 0,
                  "flow_against": flow < 0, "flow_none": flow == 0, "last_trade_with": agg * eps > 0,
                  "last_trade_against": agg * eps < 0}
        for la, lm in (("with", agg * eps > 0), ("against", agg * eps < 0)):
            for fa, fm in (("with", flow > 0), ("against", flow < 0)):
                groups[f"lt_{la}_flow_{fa}"] = lm & fm

        def stat(x, dd):
            if len(x) < 2:
                return None
            u = np.unique(dd)
            dm = np.array([x[dd == k].mean() for k in u])
            return {"n": int(len(x)), "mean_signed_bps": round(float(x.mean()), 4),
                    "se_day_clustered": round(float(dm.std(ddof=1) / np.sqrt(len(u))), 4) if len(u) > 1 else None,
                    "mean_abs_bps": round(float(np.abs(x).mean()), 4),
                    "rmse_bps": round(float(np.sqrt(np.mean(x ** 2))), 4)}
        thr = min(0.25, 0.1 * float(np.median(pred_n)))
        rec = {"n_snapshots_within_10s": int(len(T)), "median_E2_pred_cost_bps": round(float(np.median(pred_n)), 3),
               "threshold_bps": round(thr, 4),
               "share_flow_with_against_none": [round(float(np.mean(flow > 0)), 4), round(float(np.mean(flow < 0)), 4),
                                                round(float(np.mean(flow == 0)), 4)],
               "share_last_trade_with": round(float(np.mean(agg * eps > 0)), 4)}
        for k, e in est.items():
            err = eps * (e / bm - 1) * 1e4
            rec[k] = {"available": round(float(okk[k].mean()), 4),
                      **{gname: stat(err[okk[k] & gm], dayn[okk[k] & gm]) for gname, gm in groups.items()}}
        big = [v for gname, v in rec["D2"].items()          # the pre-set family only (the 2x2 cells came later)
               if isinstance(v, dict) and v["n"] >= 500 and not gname.startswith("lt_")]
        rec["D2_meaningful_bias"] = bool(any(abs(v["mean_signed_bps"]) >= thr for v in big))
        # address-level 2x2 check of the bias-corrected last trade (D2-bc): mid = D2 / (1 + eps * c_g * 1e-4).
        # The FROZEN c_g come from scripts/sim/p3_calib.py on the analysis populations (master level, exclusions
        # applied; independent review 2026-12-09); these address-level values are a cross-check.
        rec["D2_correction_2x2_bps"] = {g: rec["D2"][g]["mean_signed_bps"] for g in groups if g.startswith("lt_")}
        out[lab] = rec
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps({k: (v if k != "rule" else "...") for k, v in out.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:4])
