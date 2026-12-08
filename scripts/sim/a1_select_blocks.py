"""A1: pre-registered selection of validation blocks from post-calibration Bybit days, using ONLY the daily ob200
archive size (an activity proxy from HEAD requests; no prices, no outcomes). Block = 8 consecutive days: day 1 is
causal-history only (sigma/V), days 2-8 are evaluation days. Blocks with a missing day are dropped.
Strata = terciles of the block's mean archive size within each period; 4 blocks per stratum per period, drawn
with a fixed seed, PLUS the period's single highest-activity block (stress coverage) if not already drawn. Periods: V1 2025-08-21..2026-02-28, V2 2026-03-01..2026-08-31; 2026-09-01 onward untouched."""
import datetime as dt, json, sys
import numpy as np
SEED, BLOCK, PER_STRATUM = 20261208, 8, 4
size = {}
for line in open(sys.argv[1]):
    d, code, cl = line.split()
    if code == "200" and cl != "NA":
        size[d] = int(cl)
PER = {"V1": ("2025-08-21", "2026-02-28"), "V2": ("2026-03-01", "2026-08-31")}
out = {"seed": SEED, "block_days": BLOCK, "per_stratum": PER_STRATUM, "periods": {}}
rng = np.random.default_rng(SEED)
for p, (a, b) in PER.items():
    d0, d1 = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    blocks = []
    s = d0
    while s + dt.timedelta(BLOCK - 1) <= d1:
        days = [str(s + dt.timedelta(i)) for i in range(BLOCK)]
        if all(x in size for x in days):
            blocks.append({"days": days, "act": float(np.mean([size[x] for x in days[1:]]))})
        s += dt.timedelta(BLOCK)
    acts = np.array([x["act"] for x in blocks])
    cuts = np.quantile(acts, [1 / 3, 2 / 3])
    strata = np.searchsorted(cuts, acts)
    chosen = []
    for k in range(3):
        idx = np.where(strata == k)[0]
        pick = sorted(rng.choice(idx, PER_STRATUM, replace=False).tolist())
        chosen += [(i, k) for i in pick]
    top = int(np.argmax(acts))
    if top not in [i for i, _ in chosen]:
        chosen.append((top, 3))                              # stratum 3 = the stress block
    chosen.sort()
    sel = [{"stratum": int(k), "history": blocks[i]["days"][0], "eval": blocks[i]["days"][1:],
            "mean_archive_MB": round(blocks[i]["act"] / 1e6, 1)} for i, k in chosen]
    dl = [x for i, _ in chosen for x in blocks[i]["days"]]
    out["periods"][p] = {"window": [a, b], "n_blocks_available": len(blocks), "strata_cuts_MB": [round(c / 1e6, 1) for c in cuts],
                         "blocks": sel, "n_download_days": len(dl), "n_eval_days": len(dl) - len(sel),
                         "download_GB": round(sum(size[x] for x in dl) / 1e9, 1)}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for p, v in out["periods"].items():
    print(p, v["window"], "blocks avail", v["n_blocks_available"], "cuts MB", v["strata_cuts_MB"], "download days", v["n_download_days"],
          "eval days", v["n_eval_days"], "GB", v["download_GB"])
    for b in v["blocks"]:
        print("   S%d %s..%s  %.0f MB/day" % (b["stratum"], b["history"], b["eval"][-1], b["mean_archive_MB"]))
