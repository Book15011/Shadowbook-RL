"""HEAD-only probe: content-length of Bybit's daily ob200 archive per day (no download)."""
import concurrent.futures as cf, subprocess, sys
days = [l.strip() for l in open(sys.argv[1]) if l.strip()]
def head(d):
    u = f"https://quote-saver.bycsi.com/orderbook/linear/BTCUSDT/{d}_BTCUSDT_ob200.data.zip"
    for _ in range(2):
        try:
            out = subprocess.run(["curl", "-sS", "-I", "-m", "25", u], capture_output=True, text=True, timeout=30).stdout
        except Exception:
            continue
        code = [l for l in out.splitlines() if l.startswith("HTTP/2")]
        cl = [l.split(":", 1)[1].strip() for l in out.splitlines() if l.lower().startswith("content-length")]
        if code:
            return d, code[-1].split()[1], (cl[-1] if cl else "NA")
    return d, "ERR", "NA"
with cf.ThreadPoolExecutor(8) as ex:
    res = sorted(ex.map(head, days))
with open(sys.argv[2], "w") as f:
    for r in res:
        f.write(" ".join(r) + "\n")
ok = [int(r[2]) for r in res if r[1] == "200" and r[2] != "NA"]
print(len(res), "ok", len(ok), "missing", [r[0] for r in res if r[1] != "200"][:20], "mean MB", round(sum(ok) / max(len(ok), 1) / 1e6, 1), "total GB", round(sum(ok) / 1e9, 1))
