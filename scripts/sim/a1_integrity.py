"""A1 DL step: integrity of the downloaded V1 / V2 files. Timestamps, presence and structure only;
no prices, returns, flows or liquidation contents are examined (prereg §2 day-inclusion rule, §12 DL).

For each day: L2 snapshot count and coverage (rows x 100 ms / 86,400 s), first/last timestamp vs the UTC day,
largest internal gap, monotonicity, complete top-20 rows; depth-file presence and the reach of the 200 levels;
trade-file presence, count and time span; liquidation hours fetched (200 = file, 404 = no file).
Inclusion (§2): L2 and trades present and >= 95% of the expected 100 ms snapshots.
usage: a1_integrity.py <days_file> <data_dir> <out_json>
"""
import json, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.l2_numeric_format import read_day  # noqa: E402

FORBIDDEN = ("2025-06-01", "2025-08-20")  # tune .. test (val inside): never read
days = [l.strip() for l in open(sys.argv[1]) if l.strip()]
D = Path(sys.argv[2])
assert not any(FORBIDDEN[0] <= d <= FORBIDDEN[1] for d in days), "split guard"
liq = {}
mp = D / "liquidations" / "manifest.jsonl"
if mp.exists():
    for l in open(mp):
        r = json.loads(l)
        liq.setdefault(r["day"], {})[r["hour"]] = r["status"]
out = {}
for d in days:
    t0 = int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)
    r = {}
    fn = D / "l2_numeric" / f"l2-BTCUSDT-{d}.npzst"
    if fn.exists():
        a = read_day(fn)
        ts = a["ts"].astype(np.int64)
        dt = np.diff(ts)
        full = ~(np.isnan(a["bid_prices"]).any(1) | np.isnan(a["ask_prices"]).any(1))
        r.update(rows=int(len(ts)), coverage=round(len(ts) / 864000, 4),
                 first_s=round((ts[0] - t0) / 1000, 1), last_s=round((ts[-1] - t0) / 1000, 1),
                 max_gap_s=round(float(dt.max()) / 1000, 2) if len(dt) else None,
                 gaps_over_1s=int((dt > 1000).sum()), monotone=bool((dt >= 0).all()),
                 share_full_top20=round(float(full.mean()), 5))
    fd = D / "depth" / f"depth-BTCUSDT-{d}.npz"
    if fd.exists():
        z = np.load(fd)
        r.update(depth_secs=int(len(z["ts"])),
                 far_bps_p5=[round(float(np.percentile(z["bid_far_bps"], 5)), 3), round(float(np.percentile(z["ask_far_bps"], 5)), 3)])
    ft = D / "trades" / f"trades-{d}.npz"
    if ft.exists():
        tt = np.load(ft)["ts_01ms"].astype(np.int64) // 10
        r.update(trades=int(len(tt)), trade_first_s=round((tt.min() - t0) / 1000, 1), trade_last_s=round((tt.max() - t0) / 1000, 1))
    h = liq.get(d, {})
    r.update(liq_hours_file=sum(v == 200 for v in h.values()), liq_hours_none=sum(v == 404 for v in h.values()),
             liq_hours_missing=24 - sum(v in (200, 404) for v in h.values()))
    r["include"] = bool("rows" in r and "trades" in r and r["coverage"] >= 0.95 and r["monotone"])
    out[d] = r
summary = {"n_days": len(days), "n_include": sum(v["include"] for v in out.values()),
           "excluded": {d: {k: v.get(k) for k in ("rows", "coverage", "trades", "first_s")} for d, v in out.items() if not v["include"]},
           "max_gap_s_max": max((v.get("max_gap_s") or 0) for v in out.values()),
           "far_bps_p5_min": min((min(v["far_bps_p5"]) for v in out.values() if "far_bps_p5" in v), default=None),
           "liq_hours_missing_total": sum(v["liq_hours_missing"] for v in out.values())}
json.dump({"summary": summary, "days": out}, open(sys.argv[3], "w"), indent=1)
print(json.dumps(summary, indent=1))
