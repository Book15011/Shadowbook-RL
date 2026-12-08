"""Pillar 3 pilot, COUNTING ONLY: how many hidden BTC metaorders the pilot week yields under the reconstruction rules
reported for Barone & Lillo (2026) (A3): drop native TWAP fills; per address, consecutive same-side TAKER fills
(crossed = true); split when the gap between consecutive taker fills exceeds G minutes (30; 5 / 15 / 60 as
robustness) or the side flips; keep runs with >= 10 children that finish within 24 h. Children counted two ways:
distinct order_id, and fills. No prices, sizes-to-price ratios, returns or costs are read or computed.
Per-address mapping to master accounts is NOT applied here (needs a separate source; noted).
usage: hl_count_metaorders.py <fills_dir> <out_json>
"""
import json, sys
import duckdb, numpy as np

con = duckdb.connect()
df = con.execute(f"""SELECT address, side, epoch_ms(timestamp) AS t, order_id, trade_id, twap_id, is_liquidation, size
    FROM read_parquet('{sys.argv[1]}/date=*.parquet') WHERE crossed ORDER BY address, t, trade_id""").df()
sides = sorted(df.side.unique().tolist())
out = {"days": sorted(con.execute(f"SELECT DISTINCT CAST(timestamp AT TIME ZONE 'UTC' AS DATE)::VARCHAR FROM read_parquet('{sys.argv[1]}/date=*.parquet')").df().iloc[:, 0].tolist()),
       "side_values": sides, "taker_fills": int(len(df)),
       "taker_fills_twap": int((df.twap_id.fillna(0) > 0).sum()), "taker_fills_liq": int(df.is_liquidation.fillna(False).sum())}
twap = df[df.twap_id.fillna(0) > 0]
out["native_twaps_with_taker_fills"] = int(twap.twap_id.nunique())
h = df[df.twap_id.fillna(0) == 0].reset_index(drop=True)
addr = h.address.values; side = h.side.values; t = h.t.values.astype(np.int64)
same = np.r_[False, (addr[1:] == addr[:-1]) & (side[1:] == side[:-1])]
gap = np.r_[np.inf, np.diff(t)] / 60000.0
vol = h.groupby("address")["size"].sum().astype(float).sort_values(ascending=False)
out["addresses_with_taker_fills"] = int(len(vol))
out["top1pct_address_share_of_taker_volume"] = round(float(vol.iloc[: max(1, len(vol) // 100)].sum() / vol.sum()), 3)
res = {}
for G in (5, 15, 30, 60):
    new = ~(same & (gap <= G))
    mid = np.cumsum(new)
    g = h.assign(mid=mid).groupby("mid").agg(address=("address", "first"), n_fills=("trade_id", "size"),
                                             n_orders=("order_id", "nunique"), t0=("t", "min"), t1=("t", "max"),
                                             liq=("is_liquidation", "max"))
    dur_ok = (g.t1 - g.t0) <= 24 * 3600 * 1000
    r = {}
    for lab, col in (("orders", "n_orders"), ("fills", "n_fills")):
        k = g[(g[col] >= 10) & dur_ok]
        day = (k.t0 // 86400000)
        r[lab] = {"metaorders": int(len(k)), "addresses": int(k.address.nunique()),
                  "address_x_day_clusters": int(len(set(zip(k.address, day)))),
                  "per_day": round(len(k) / len(out["days"]), 1),
                  "containing_liquidation_fill": int(k.liq.fillna(False).sum()),
                  "median_children": float(k[col].median()) if len(k) else None,
                  "top10_address_share": round(float(k.address.value_counts().iloc[:10].sum() / len(k)), 3) if len(k) else None}
    res[f"gap_{G}min"] = r
out["hidden_metaorders"] = res
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))
