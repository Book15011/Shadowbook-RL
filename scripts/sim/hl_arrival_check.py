"""Pillar 3, before the amendment is frozen: availability and accuracy of the trade-based arrival mid AT METAORDER
START TIMES, on CALIBRATION days only (2026-04-01..05-31; asserted). No cost, drift, impact or price path is computed:
only prices in the 60 s before each start and the book at the last 1-min snapshot before it.

Populations:
  hidden: primary cell (per ADDRESS, master mapping not yet available): taker fills (crossed), native TWAP and
          liquidation fills removed; same address and side; split at a gap > 30 min or a side flip; >= 10 distinct
          orders; finished within 24 h. Start t0 = time of the first fill.
  twap:   native TWAPs, t0 = the first taker fill with that twap_id.
Trade-based mid at t0: mean of the last buyer-initiated and the last seller-initiated trade prices with timestamps
strictly before t0, each at most 10 s old (primary definition). Reported: availability at 1 / 10 / 30 / 60 s,
the implied spread |p_buy - p_sell|, and |trade mid - book mid| for the last snapshot before t0, overall and
where that snapshot is at most 5 s old (the accuracy check).
usage: hl_arrival_check.py <hl_btc_dir> <out_json>
"""
import json
import sys

import duckdb
import numpy as np

LAST = "2026-05-31"


def main(d, outp):
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    files = f"{d}/fills/date=2026-0[45]-*.parquet"
    days = [r[0] for r in con.execute(f"SELECT DISTINCT timestamp::DATE::VARCHAR FROM read_parquet('{files}')").fetchall()]
    assert max(days) <= LAST and min(days) >= "2026-04-01", days
    tr = con.execute(f"""SELECT epoch_ms(timestamp) t, side, price::DOUBLE px, address, order_id, twap_id,
                         is_liquidation liq FROM read_parquet('{files}') WHERE crossed ORDER BY t, trade_id""").df()
    bk = con.execute(f"""SELECT epoch_ms(time) t, (bids[1].px + asks[1].px) / 2 AS mid
                         FROM read_parquet('{d}/books/date=2026-0[45]-*.parquet') ORDER BY t""").df()
    tb = tr.t.values[tr.side.values == "buy"]; pb = tr.px.values[tr.side.values == "buy"]
    ts_ = tr.t.values[tr.side.values == "sell"]; ps = tr.px.values[tr.side.values == "sell"]

    # hidden metaorders, primary cell
    h = tr[(tr.twap_id.fillna(0) == 0) & (~tr.liq.fillna(False))].sort_values(["address", "t"], kind="stable")
    a, s, t = h.address.values, h.side.values, h.t.values.astype(np.int64)
    same = np.r_[False, (a[1:] == a[:-1]) & (s[1:] == s[:-1])]
    gap = np.r_[np.inf, np.diff(t)] / 60000.0
    mid_ = np.cumsum(~(same & (gap <= 30)))
    g = h.assign(m=mid_).groupby("m").agg(t0=("t", "min"), t1=("t", "max"), n_orders=("order_id", "nunique"))
    g = g[(g.n_orders >= 10) & ((g.t1 - g.t0) <= 86400000)]
    tw = tr[tr.twap_id.fillna(0) > 0].groupby("twap_id").t.min()
    out = {"days": [min(days), max(days), len(days)],
           "note": "address-level grouping (master mapping pending); calibration days only; no costs"}
    for lab, t0 in (("hidden_primary", g.t0.values.astype(np.int64)), ("twap", tw.values.astype(np.int64))):
        ib = np.searchsorted(tb, t0, side="left") - 1
        is_ = np.searchsorted(ts_, t0, side="left") - 1
        ok = (ib >= 0) & (is_ >= 0)
        ib, is_, t0 = ib[ok], is_[ok], t0[ok]
        age = np.maximum(t0 - tb[ib], t0 - ts_[is_]) / 1000.0
        tmid = (pb[ib] + ps[is_]) / 2
        spr = np.abs(pb[ib] - ps[is_]) / tmid * 1e4
        j = np.searchsorted(bk.t.values, t0, side="left") - 1
        okb = j >= 0
        bage = (t0 - bk.t.values[np.maximum(j, 0)]) / 1000.0
        diff = np.abs(tmid / bk.mid.values[np.maximum(j, 0)] - 1) * 1e4
        p10 = age <= 10
        fresh = p10 & okb & (bage <= 5)
        q = lambda x: [round(float(v), 4) for v in np.percentile(x, [50, 90, 99])] if len(x) else None
        out[lab] = {"n_starts": int(len(ok)), "n_with_both_sides_ever": int(ok.sum()),
                    "share_both_sides_within_s": {str(w): round(float(np.mean(age <= w)), 4) for w in (1, 10, 30, 60)},
                    "implied_spread_bps_p50_p90_p99_within10s": q(spr[p10]),
                    "abs_trade_mid_minus_book_mid_bps_p50_p90_p99_all": q(diff[p10 & okb]),
                    "book_snapshot_age_s_p50_p90": [round(float(v), 1) for v in np.percentile(bage[okb], [50, 90])],
                    "n_book_snapshot_within_5s": int(fresh.sum()),
                    "abs_trade_mid_minus_book_mid_bps_p50_p90_p99_snapshot_le5s": q(diff[fresh])}
        # exact accuracy near starts: where a snapshot T lies in (t0 - 10 s, t0], evaluate each estimator AT T
        # (trades strictly before T) against the book mid at T.
        near = okb & (bage <= 10)
        T = bk.t.values[j[near]]; bm = bk.mid.values[j[near]]
        jb = np.searchsorted(tb, T, side="left") - 1; js = np.searchsorted(ts_, T, side="left") - 1
        okk = (jb >= 0) & (js >= 0)
        T, bm, jb, js = T[okk], bm[okk], jb[okk], js[okk]
        ab, as2 = (T - tb[jb]) / 1000.0, (T - ts_[js]) / 1000.0
        d1 = (pb[jb] + ps[js]) / 2
        d2 = np.where(ab <= as2, pb[jb], ps[js])                     # the last trade, either side
        d1ok = np.maximum(ab, as2) <= 10
        d2ok = np.minimum(ab, as2) <= 10
        d3 = np.where(np.maximum(ab, as2) <= 2, d1, d2)              # D1 if both sides <= 2 s old, else D2
        e = lambda x: np.abs(x / bm - 1) * 1e4
        out[lab]["exact_check_at_snapshots_near_starts"] = {
            "n": int(len(T)),
            "D1_mean_last_buy_sell_le10s": {"available": round(float(d1ok.mean()), 4), "abs_err_bps_p50_p90_p99": q(e(d1)[d1ok])},
            "D2_last_trade_le10s": {"available": round(float(d2ok.mean()), 4), "abs_err_bps_p50_p90_p99": q(e(d2)[d2ok])},
            "D3_D1_if_both_le2s_else_D2": {"available": round(float(d2ok.mean()), 4), "abs_err_bps_p50_p90_p99": q(e(d3)[d2ok])},
            "D2_age_s_p50_p90_p99": q(np.minimum(ab, as2)), "D1_age_s_p50_p90_p99": q(np.maximum(ab, as2))}
    json.dump(out, open(outp, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
