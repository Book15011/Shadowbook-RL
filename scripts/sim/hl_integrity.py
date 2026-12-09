"""Integrity check of the stored Hyperliquid BTC days (counts and timestamps only).

No prices, costs or impact are computed. Checks per UTC day:
  fills: rows, crossed rows == rows/2, unique trade_ids == crossed rows,
         all timestamps inside the UTC day, largest gap between consecutive trades,
         TWAP / liquidation row counts;
  books: snapshot count, time range inside the day, largest gap, empty sides.
Guard: refuses any file dated after 2026-08-31.
Usage: python -I hl_integrity.py <data_dir> <out_json>
"""
import datetime as dt
import json
import pathlib
import sys

import duckdb

LAST_ALLOWED = dt.date(2026, 8, 31)


def main(data_dir, out_json):
    d = pathlib.Path(data_dir)
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    days = sorted(p.name[5:15] for p in (d / "fills").glob("date=*.parquet"))
    rep = {"days": {}, "problems": []}
    for day in days:
        if dt.date.fromisoformat(day) > LAST_ALLOWED:
            raise SystemExit(f"refusing {day}: after {LAST_ALLOWED}")
        f = str(d / "fills" / f"date={day}.parquet")
        b = str(d / "books" / f"date={day}.parquet")
        r = con.execute(f"""
            WITH t AS (SELECT timestamp AS ts, crossed, trade_id, twap_id, is_liquidation
                       FROM read_parquet('{f}'))
            SELECT count(*), sum(crossed::INT), count(DISTINCT trade_id),
                   count(DISTINCT CASE WHEN crossed THEN trade_id END),
                   min(ts)::VARCHAR, max(ts)::VARCHAR,
                   sum((twap_id IS NOT NULL AND twap_id <> 0)::INT),
                   sum(is_liquidation::INT),
                   sum((ts::DATE <> DATE '{day}')::INT)
            FROM t""").fetchone()
        gap = con.execute(f"""
            SELECT max(g) FROM (SELECT epoch(ts) - epoch(lag(ts) OVER (ORDER BY ts)) AS g
            FROM (SELECT DISTINCT timestamp AS ts FROM read_parquet('{f}') WHERE crossed))""").fetchone()[0]
        bk = con.execute(f"""
            SELECT count(*), min(time)::VARCHAR, max(time)::VARCHAR,
                   sum((time::DATE <> DATE '{day}')::INT),
                   sum((len(bids) = 0 OR len(asks) = 0)::INT),
                   min(len(bids)), min(len(asks))
            FROM read_parquet('{b}')""").fetchone()
        bgap = con.execute(f"""
            SELECT max(g) FROM (SELECT epoch(time) - epoch(lag(time) OVER (ORDER BY time)) AS g
            FROM read_parquet('{b}'))""").fetchone()[0]
        row = dict(fill_rows=r[0], crossed_rows=r[1], trade_ids=r[2], crossed_trade_ids=r[3],
                   first_ts=r[4], last_ts=r[5], twap_rows=r[6], liq_rows=r[7],
                   rows_outside_day=r[8], max_trade_gap_s=round(gap, 1) if gap else None,
                   book_rows=bk[0], book_first=bk[1], book_last=bk[2], book_outside_day=bk[3],
                   book_empty_side=bk[4], book_min_bid_levels=bk[5], book_min_ask_levels=bk[6],
                   book_max_gap_s=round(bgap, 1) if bgap else None)
        rep["days"][day] = row
        probs = []
        if r[1] * 2 != r[0]:
            probs.append("crossed rows != rows/2")
        if r[3] != r[1]:
            probs.append("crossed trade_ids not unique")
        if r[8]:
            probs.append("fill rows outside UTC day")
        if bk[3]:
            probs.append("book rows outside UTC day")
        if bk[0] != 1440:
            probs.append(f"book rows {bk[0]} != 1440")
        if bk[4]:
            probs.append("empty book side")
        if gap and gap > 300:
            probs.append(f"trade gap {gap:.0f}s > 300s")
        if bgap and bgap > 120:
            probs.append(f"book gap {bgap:.0f}s > 120s")
        if probs:
            rep["problems"].append({"day": day, "issues": probs})
        print(day, r[1], bk[0], probs or "ok", flush=True)
    rep["n_days"] = len(days)
    rep["first_day"], rep["last_day"] = days[0], days[-1]
    expected = [(dt.date(2026, 4, 1) + dt.timedelta(i)).isoformat() for i in range(153)]
    rep["missing_days"] = sorted(set(expected) - set(days))
    rep["total_crossed_trades"] = sum(v["crossed_rows"] for v in rep["days"].values())
    pathlib.Path(out_json).write_text(json.dumps(rep, indent=1))
    print("days", len(days), "missing", rep["missing_days"], "problem days", len(rep["problems"]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
