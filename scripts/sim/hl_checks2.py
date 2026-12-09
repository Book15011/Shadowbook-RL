"""Second data-quality check of the Hyperliquid BTC store (no impact or cost values).

1. Trade-ID pairing: every trade_id should have exactly two rows, one crossed and one not,
   same price and size, opposite sides. Also counts self-trades (same address on both sides).
2. Gaps over 60 s between consecutive trades (whole Apr-Aug, across midnight), with the last
   trade price before and first after, and the book mid at the last snapshot before the gap and
   the first after it (bps change).
3. Book spread and the trade-based mid proxy: at each 1-min snapshot, mid_trade = mean of the
   last buyer-initiated and last seller-initiated trade prices in the previous 10 s;
   report |mid_trade - book mid| in bps, and the share of snapshots where both exist.
Usage: python -I hl_checks2.py <data_dir> <out_json>
"""
import json
import pathlib
import sys

import duckdb


def q(con, sql):
    return con.execute(sql).fetchall()


def main(data_dir, out_json):
    d = pathlib.Path(data_dir)
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    con.execute(f"""CREATE VIEW f AS SELECT timestamp::TIMESTAMP AS ts, address, side, price::DOUBLE AS px,
                    size::DOUBLE AS sz, crossed, trade_id FROM read_parquet('{d}/fills/*.parquet')""")
    con.execute(f"""CREATE TABLE b AS SELECT time AS t, bids[1].px AS bid, asks[1].px AS ask,
                    bids[2].px AS bid2, asks[2].px AS ask2, block_number AS blk, block_time_ms AS bms
                    FROM read_parquet('{d}/books/*.parquet')""")
    out = {}

    # 1. pairing
    r = q(con, """
        SELECT count(*), sum((n = 2)::INT), sum((nc = 1)::INT), sum(px_eq::INT), sum(sz_eq::INT),
               sum(opp::INT), sum(ts_eq::INT), sum((n = 2 AND nc = 1 AND px_eq AND sz_eq AND opp AND ts_eq)::INT),
               sum(self::INT)
        FROM (SELECT trade_id, count(*) n, sum(crossed::INT) nc, min(px) = max(px) px_eq,
                     min(sz) = max(sz) sz_eq, count(DISTINCT side) = 2 opp, min(ts) = max(ts) ts_eq,
                     count(DISTINCT address) = 1 self
              FROM f GROUP BY trade_id)""")[0]
    out["pairing"] = dict(zip(["trade_ids", "two_rows", "one_crossed", "same_price", "same_size",
                               "opposite_sides", "same_timestamp", "all_conditions", "self_trades"], r))
    out["pairing"]["rows"] = q(con, "SELECT count(*) FROM f")[0][0]
    out["pairing"]["side_values"] = q(con, "SELECT side, crossed, count(*) FROM f GROUP BY 1, 2 ORDER BY 1, 2")
    out["book_order_ok"] = q(con, "SELECT sum((bid > bid2 AND ask < ask2 AND bid < ask)::INT), count(*) FROM b")[0]

    # 2. gaps > 60 s
    con.execute("""CREATE TABLE tr AS SELECT ts, px, side FROM f WHERE crossed""")
    con.execute("""CREATE TABLE g AS SELECT * FROM (
        SELECT lag(ts) OVER w AS t0, ts AS t1, lag(px) OVER w AS p0, px AS p1,
               epoch(ts) - epoch(lag(ts) OVER w) AS gap
        FROM (SELECT ts, last(px ORDER BY ts) AS px FROM tr GROUP BY ts) WINDOW w AS (ORDER BY ts))
        WHERE gap > 60""")
    rows = q(con, """
        SELECT g.t0::VARCHAR, g.t1::VARCHAR, round(g.gap, 1),
               round(1e4 * (g.p1 / g.p0 - 1), 2) AS trade_move_bps,
               (SELECT max(t) FROM b WHERE t <= g.t0)::VARCHAR AS b0_t,
               (SELECT min(t) FROM b WHERE t >= g.t1)::VARCHAR AS b1_t,
               round(1e4 * ((SELECT (bid + ask) / 2 FROM b WHERE t = (SELECT min(t) FROM b WHERE t >= g.t1)) /
                            (SELECT (bid + ask) / 2 FROM b WHERE t = (SELECT max(t) FROM b WHERE t <= g.t0)) - 1), 2)
                 AS book_move_bps,
               (SELECT count(*) FROM b WHERE t > g.t0 AND t < g.t1) AS snapshots_inside,
               (SELECT round(1e4 * (max((bid + ask) / 2) / min((bid + ask) / 2) - 1), 2) FROM b
                 WHERE t > g.t0 AND t < g.t1) AS book_range_inside_bps,
               (SELECT count(DISTINCT blk) FROM b WHERE t > g.t0 AND t < g.t1) AS distinct_blocks_inside,
               (SELECT max(blk) - min(blk) FROM b WHERE t >= (SELECT max(t) FROM b WHERE t <= g.t0)
                  AND t <= (SELECT min(t) FROM b WHERE t >= g.t1)) AS block_advance_across,
               (SELECT round((max(bms) - min(bms)) / 1000.0, 1) FROM b
                  WHERE t >= (SELECT max(t) FROM b WHERE t <= g.t0)
                  AND t <= (SELECT min(t) FROM b WHERE t >= g.t1)) AS block_time_advance_s,
               dayname(g.t0) AS weekday
        FROM g ORDER BY g.gap DESC""")
    out["gaps_over_60s"] = [dict(zip(["t0", "t1", "gap_s", "trade_move_bps", "book_t0", "book_t1",
                                      "book_move_bps", "snapshots_inside", "book_range_inside_bps",
                                      "distinct_blocks_inside", "block_advance_across",
                                      "block_time_advance_s", "weekday"], x))
                            for x in rows]

    # 3. spread and trade-based mid proxy
    r = q(con, """
        SELECT count(*), quantile_cont(1e4 * (ask - bid) / ((ask + bid) / 2), [0.5, 0.9, 0.99]),
               avg((ask - bid <= 1.0)::INT)
        FROM b""")[0]
    out["book_spread"] = {"snapshots": r[0], "spread_bps_p50_p90_p99": r[1], "share_spread_le_1usd": r[2]}
    con.execute("CREATE TABLE buys AS SELECT ts, px FROM tr WHERE side = 'buy' ORDER BY ts")
    con.execute("CREATE TABLE sells AS SELECT ts, px FROM tr WHERE side = 'sell' ORDER BY ts")
    r = q(con, """
        WITH m AS (
          SELECT b.t, (b.bid + b.ask) / 2 AS mid, x.ts AS tb, x.px AS pb, y.ts AS ts_, y.px AS ps
          FROM b ASOF LEFT JOIN buys x ON x.ts <= b.t ASOF LEFT JOIN sells y ON y.ts <= b.t),
        k AS (SELECT *, (pb + ps) / 2 AS tmid,
                     (epoch(t) - epoch(tb) <= 10 AND epoch(t) - epoch(ts_) <= 10) AS both10 FROM m)
        SELECT count(*), avg(both10::INT),
               quantile_cont(abs(1e4 * (tmid / mid - 1)), [0.5, 0.9, 0.99]) FILTER (WHERE both10),
               avg(1e4 * (tmid / mid - 1)) FILTER (WHERE both10)
        FROM k""")[0]
    out["trade_mid_vs_book_mid"] = {"snapshots": r[0], "share_both_sides_within_10s": r[1],
                                    "abs_diff_bps_p50_p90_p99": r[2], "mean_signed_diff_bps": r[3]}
    pathlib.Path(out_json).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "gaps_over_60s"}, default=str, indent=1))
    print("gaps over 60 s:", len(out["gaps_over_60s"]))
    for x in out["gaps_over_60s"]:
        print(x)


if __name__ == "__main__":
    main(*sys.argv[1:3])
