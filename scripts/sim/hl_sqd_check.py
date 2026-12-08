"""Pillar 3 pilot: completeness cross-check of the Hugging Face BTC fills against SQD for one UTC hour.
Reads trade ids / users / crossed flags only (no prices). Bounded evaluation on the public SQD portal.
usage: hl_sqd_check.py <day> <hour_utc> <hf_fills_dir> <out_json>
"""
import datetime as dt, json, sys, time, urllib.request, urllib.error
import duckdb

P = "https://portal.sqd.dev/datasets/hyperliquid-fills"
day, hour, hfdir, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
t0 = dt.datetime.fromisoformat(day).replace(hour=hour, tzinfo=dt.timezone.utc); t1 = t0 + dt.timedelta(hours=1)

def get(url, body=None, tries=120):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503, 529):
                time.sleep(int(e.headers.get("Retry-After") or 10)); continue
            raise
    raise RuntimeError("SQD overloaded: gave up")

b0 = json.loads(get(f"{P}/timestamps/{int(t0.timestamp())}/block")[1])["block_number"]
b1 = json.loads(get(f"{P}/timestamps/{int(t1.timestamp())}/block")[1])["block_number"] - 1
rows, frm = [], b0
while frm <= b1:
    st, txt = get(f"{P}/stream", {"type": "hyperliquidFills", "fromBlock": frm, "toBlock": b1, "fills": [{"coin": ["BTC"]}],
                                  "fields": {"fill": {"user": True, "tid": True, "crossed": True, "side": True}, "block": {"number": True}}})
    if st == 204 or not txt.strip():
        break
    last = frm
    for line in txt.splitlines():
        o = json.loads(line); last = o["header"]["number"]
        for f in o.get("fills", []):
            rows.append((f["tid"], f["user"], f["crossed"]))
    frm = last + 1
con = duckdb.connect()
hf = con.execute(f"""SELECT trade_id, lower(address), crossed FROM read_parquet('{hfdir}/date={day}.parquet')
    WHERE timestamp >= '{t0.isoformat()}' AND timestamp < '{t1.isoformat()}'""").fetchall()
s_sqd = {(int(t), u.lower(), bool(c)) for t, u, c in rows}; s_hf = {(int(t), u, bool(c)) for t, u, c in hf}
out = {"day": day, "hour_utc": hour, "blocks": [b0, b1], "sqd_rows": len(rows), "sqd_unique": len(s_sqd), "hf_rows": len(hf),
       "hf_unique": len(s_hf), "in_both": len(s_sqd & s_hf), "only_sqd": len(s_sqd - s_hf), "only_hf": len(s_hf - s_sqd),
       "sqd_trade_ids": len({r[0] for r in s_sqd}), "hf_trade_ids": len({r[0] for r in s_hf}),
       "examples_only_sqd": [list(x) for x in list(s_sqd - s_hf)[:3]], "examples_only_hf": [list(x) for x in list(s_hf - s_sqd)[:3]]}
json.dump(out, open(outp, "w"), indent=1); print(json.dumps(out, indent=1))
