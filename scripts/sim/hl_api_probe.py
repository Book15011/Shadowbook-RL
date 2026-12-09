"""A3 follow-up probe (2026-12-09): userRole / vaultDetails / twapHistory on 12 addresses from early-April BTC fills.
Public Hyperliquid info API, about 15 requests. Prints only truncated addresses. No prices or costs."""
import duckdb, json, time, urllib.request
F = "/home/ubuntu/test/lob-execution-hma/data/hl_btc/fills/date=2026-04-0*.parquet"
c = duckdb.connect()
makers = [r[0] for r in c.sql(f"SELECT address FROM read_parquet(\x27{F}\x27) WHERE NOT crossed GROUP BY 1 ORDER BY sum(size) DESC LIMIT 5").fetchall()]
takers = [r[0] for r in c.sql(f"SELECT address FROM read_parquet(\x27{F}\x27) WHERE crossed AND (twap_id IS NULL OR twap_id=0) GROUP BY 1 ORDER BY sum(size) DESC LIMIT 4").fetchall()]
twaps = [r[0] for r in c.sql(f"SELECT address FROM read_parquet(\x27{F}\x27) WHERE twap_id>0 GROUP BY 1 ORDER BY count(DISTINCT twap_id) DESC LIMIT 3").fetchall()]
def info(body):
    req = urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r: return json.loads(r.read())
out = {}
for grp, addrs in [("top_makers", makers), ("top_takers", takers), ("twap_users", twaps)]:
    for a in addrs:
        role = info({"type": "userRole", "user": a}); time.sleep(4)
        rec = {"group": grp, "role": role}
        if role.get("role") == "vault":
            v = info({"type": "vaultDetails", "vaultAddress": a}); time.sleep(2)
            rec["vault"] = {k: v.get(k) for k in ("name", "leader", "relationships")}
        out[a[:10]] = rec
        print(a[:10], json.dumps(rec)[:300], flush=True)
a = twaps[0]
h = info({"type": "twapHistory", "user": a})
print("twapHistory type", type(h).__name__, "len", len(h))
if h:
    print("keys", json.dumps(h[0])[:600])
    ts = [x.get("time") for x in h if isinstance(x, dict)]
    print("time range", min(ts), max(ts))
