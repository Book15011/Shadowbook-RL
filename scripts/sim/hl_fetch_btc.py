"""Pillar 3 data: Hydromancer Reservoir (Hugging Face mirror, anonymous) -> BTC-only daily Parquet on the server.

Per day (resumable; one output per day; temp file deleted):
  fills: download fills_perp/hyperliquid/fills_perp_hyperliquid_<day>.parquet (no coin statistics in the row
         groups, so no remote pruning), keep coin = 'BTC' and the needed columns, zstd Parquet, delete the temp file.
  books: remote query of orderbooks_perps/orderbooks_perps_<day>.parquet (coin statistics allow row-group pruning),
         keep coin = 'BTC', cast px / sz from text to DOUBLE.
Logs COUNTS ONLY (rows, bytes, seconds, distinct addresses, crossed rows, TWAP rows, liquidation rows).
No prices, returns or costs are computed (A3/A4 pre-registration).
usage: hl_fetch_btc.py <first_day> <last_day> <out_dir>   (run with ~/test/hlenv/bin/python -I)
"""
import datetime as dt, json, os, subprocess, sys, time
from pathlib import Path
import duckdb

REPO = "https://huggingface.co/datasets/Hydromancer/hyperliquid-reservoir/resolve/main/"
HF = "hf://datasets/Hydromancer/hyperliquid-reservoir/"
FORBIDDEN_FROM = "2026-09-01"     # Sep-Dec 2026 stays untouched
COLS = ["timestamp", "address", "coin", "side", "direction", "price", "size", "crossed", "trade_id", "order_id",
        "tx_hash", "twap_id", "fee", "fee_token", "start_position", "is_liquidation"]
a, b, out = dt.date.fromisoformat(sys.argv[1]), dt.date.fromisoformat(sys.argv[2]), Path(sys.argv[3])
assert b.isoformat() < FORBIDDEN_FROM, "Sep-Dec 2026 is untouched"
for sub in ("fills", "books", "tmp"):
    (out / sub).mkdir(parents=True, exist_ok=True)
log = open(out / "fetch_log.jsonl", "a")
con = duckdb.connect(); con.execute("INSTALL httpfs; LOAD httpfs; SET threads=4;")
d = a
while d <= b:
    day = d.isoformat(); d += dt.timedelta(days=1)
    rec = {"day": day}
    fo, bo = out / "fills" / f"date={day}.parquet", out / "books" / f"date={day}.parquet"
    try:
        if not fo.exists():
            tmp = out / "tmp" / f"fills-{day}.parquet"
            t0 = time.time()
            r = subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "20", "-m", "3600", "-o", str(tmp),
                                REPO + f"fills_perp/hyperliquid/fills_perp_hyperliquid_{day}.parquet"], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("download: " + r.stderr[-300:])
            rec["fills_dl_bytes"] = tmp.stat().st_size; rec["fills_dl_secs"] = round(time.time() - t0, 1)
            t1 = time.time()
            part = fo.with_suffix(".part.parquet")
            con.execute(f"COPY (SELECT {', '.join(COLS)} FROM read_parquet('{tmp}', union_by_name=true) WHERE coin = 'BTC' "
                        f"ORDER BY timestamp, trade_id) TO '{part}' (FORMAT parquet, COMPRESSION zstd)")
            os.replace(part, fo); tmp.unlink()
            rec["fills_filter_secs"] = round(time.time() - t1, 1)
        q = con.execute(f"""SELECT count(*), count(DISTINCT address), count(*) FILTER (WHERE crossed),
                 count(*) FILTER (WHERE twap_id IS NOT NULL AND twap_id > 0), count(*) FILTER (WHERE is_liquidation),
                 count(DISTINCT trade_id), min(timestamp)::VARCHAR, max(timestamp)::VARCHAR FROM read_parquet('{fo}')""").fetchone()
        rec.update(btc_fill_rows=q[0], btc_addresses=q[1], btc_crossed_rows=q[2], btc_twap_rows=q[3], btc_liq_rows=q[4],
                   btc_trade_ids=q[5], first_ts=q[6], last_ts=q[7], fills_out_bytes=fo.stat().st_size)
        if not bo.exists():
            t2 = time.time(); part = bo.with_suffix(".part.parquet")
            con.execute(f"""COPY (SELECT coin, time, block_time_ms, block_number,
                     list_transform(bids, x -> {{'px': CAST(x.px AS DOUBLE), 'sz': CAST(x.sz AS DOUBLE), 'n': x.n}}) AS bids,
                     list_transform(asks, x -> {{'px': CAST(x.px AS DOUBLE), 'sz': CAST(x.sz AS DOUBLE), 'n': x.n}}) AS asks
                     FROM read_parquet('{HF}orderbooks_perps/orderbooks_perps_{day}.parquet') WHERE coin = 'BTC' ORDER BY time)
                     TO '{part}' (FORMAT parquet, COMPRESSION zstd)""")
            os.replace(part, bo); rec["books_secs"] = round(time.time() - t2, 1)
        qb = con.execute(f"SELECT count(*), min(len(bids)), min(len(asks)) FROM read_parquet('{bo}')").fetchone()
        rec.update(btc_book_rows=qb[0], book_min_levels=[qb[1], qb[2]], books_out_bytes=bo.stat().st_size)
    except Exception as e:  # keep going; the day is retried on the next run
        rec["error"] = str(e)[:400]
    log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
print("HL_DONE")
