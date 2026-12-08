"""A1: fetch hourly Bybit BTCUSDT liquidation files (CryptoHFTData, free tier) for the selected days.

Files are stored as delivered (zstd-compressed Parquet). HTTP 404 = no file for that hour (recorded).
Rate: one request per 1.1 s (provider limit without a key is 60 files/min).  Already-fetched hours skipped.
usage: a1_fetch_liq.py <days_file> <out_dir>
"""
import json, sys, time, urllib.error, urllib.request
from pathlib import Path

days = [l.strip() for l in open(sys.argv[1]) if l.strip()]
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
man_path = out / "manifest.jsonl"
done = set()
if man_path.exists():
    for l in open(man_path):
        r = json.loads(l)
        if r["status"] in (200, 404):
            done.add((r["day"], r["hour"]))
man = open(man_path, "a")
for d in days:
    for h in range(24):
        if (d, h) in done:
            continue
        url = f"https://api.cryptohftdata.com/download?file=bybit/{d}/{h:02d}/BTCUSDT_liquidations.parquet"
        rec = {"day": d, "hour": h}
        for attempt in range(5):
            t0 = time.time()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60) as r:
                    b = r.read()
                f = out / f"liq-BTCUSDT-{d}-{h:02d}.parquet.zst"
                f.write_bytes(b)
                rec.update(status=200, bytes=len(b))
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    rec.update(status=404); break
                rec.update(status=e.code)
                time.sleep(30 if e.code == 429 else 10)
            except Exception as e:  # network error
                rec.update(status=-1, err=str(e)[:200]); time.sleep(10)
        man.write(json.dumps(rec) + "\n"); man.flush()
        time.sleep(max(0.0, 1.1 - (time.time() - t0)))
print("LIQ_DONE")
