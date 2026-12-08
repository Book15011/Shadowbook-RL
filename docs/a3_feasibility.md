# A3: Data feasibility spike for Pillar 3 (Hyperliquid BTC-perp metaorders)

All sources were accessed on 2026-12-08 unless noted otherwise. "Unverified" means I could not confirm the item from a primary source or a measurement of my own.

## Compliance log (pre-registration hygiene)

- **What I measured:** HTTP status of anonymous requests to S3 (no data returned); `Content-Range` sizes of Tardis free daily files; one Hyperliquid info-API call (`metaAndAssetCtxs`), from which I read only the BTC `dayNtlVlm` and the all-perp sum. Price fields in that response were not printed or inspected.
- **Sample files downloaded:**
  - One data file: `https://datasets.tardis.dev/v1/hyperliquid/trades/2026/12/01/BTC.csv.gz`, 7,395,859 bytes (about 7.4 MB). I read only the header, counted rows, distinct trade ids and buy/sell labels, and took min/max timestamps. I did not read the price or amount columns.
  - Two documentation files (16 kB and 5 kB): `SCHEMA.md` and `README.md` from Zenodo record 18184441.
  - A probe during size discovery streamed a few hundred bytes of the gzip file `trades/2026/11/01/BTC.csv.gz`, which were discarded.
- **Possible contamination (please log it):**
  - One `WebSearch` result summary showed headline impact numbers from Barone & Lillo: a TWAP impact exponent and average completion impact in bps for hidden versus visible orders.
  - I did not request these numbers. They are **not** reproduced in this report and I did not use them. Whoever transcribes the paper's estimates should know that this agent saw them.
- **Paper reading:** In the arXiv HTML I asked only for data, methods and sample-size content, and I recorded only section, table and figure locators for the estimates.
- **Accounts and terms:** I used no AWS credentials, created no accounts and accepted no terms.

---

## 1. Data sources for Hyperliquid BTC-perp trades with addresses

| Source | Access / cost | Coverage | Granularity / format | Address | Side / aggressor | Size / price / time | oid / tid | Maker-taker | Fee | Liquidation flag | TWAP id | Approx. size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Hyperliquid `hl-mainnet-node-data` / `node_fills_by_block`** (official) | AWS S3, **requester-pays**; anonymous GET is refused (measured: `AccessDenied ... Requester Pays`). Region ap-northeast-1 (measured via `x-amz-bucket-region`). Egress $0.114/GB after a 100 GB/month global free tier (AWS price list). | 2025-07-27 → present [D1, B1]. Older generations: `node_fills` 2025-05-25→2025-07-27 and `node_trades` 2025-03-22→2025-05-25 [D1]. bond-labs reports `node_trades` "returns empty files" [B1], which conflicts with D1. | Hourly LZ4, JSON lines, one block per line with an `events` list. **All coins in one stream**; no per-coin files. | yes (`[user, fill]`) | `side` B/A | `px`, `sz`, `time` (ms) | `oid`, `tid`, `hash`, `cloid` | `crossed` (bool) | `fee`, `builderFee`, `feeToken` | **No field in the node fill schema** [H3]; liquidations come from `misc_events` | `twapId` | 294.58 GB total and 25.98 GB/month compressed [D1]. Another source measured 0.820 GiB/day (June 2026 sample) [B1]. All coins, not BTC-only. |
| **Hydromancer Reservoir** (what Barone & Lillo used) | S3 `hydromancer-reservoir`, requester-pays, ap-northeast-1 [R1, R2]. Free; you pay AWS egress ($0.114/GB). Needs an AWS account. | "Complete data from" 2025-07-28 [R3]; the overview page says "data cutoff is August 2025" [R2]. Updated daily. | Daily Parquet, `by_dex/hyperliquid/fills/perp/all/date=YYYY-MM-DD/`. Also has `liquidations/`, `adl/`, `twap_fills/` subsets [R3]. All coins per day. | `address` | `side` buy/sell, `direction` | `price`, `size`, `timestamp` (ms) | `order_id`, `trade_id`, `tx_hash`, `client_order_id` | `crossed` | `fee`, `builder_fee` | **`is_liquidation`, `liquidation_mark_px`, `liquidation_method`** | `twap_id` | **Not published.** Unverified; likely below the node LZ4 size, since Parquet is columnar. |
| **Hyperliquid info API** (`api.hyperliquid.xyz/info`) | Free. 1200 weight/min/IP; fills endpoints cost extra weight per 20 items [H4]. | `userFills` returns ≤2000 most recent; `userFillsByTime` reaches only the **10,000 most recent fills per address** [H2]. `recentTrades` and the WS `trades` channel (with `users:[buyer,seller]`) are live only [H5]. | JSON | per-user queries, or users in the trade stream | yes | yes | `oid`, `tid` | `crossed` | yes | `liquidation{liquidatedUser,markPx,method}` on WS fills [H5] | separate `userTwapSliceFills` | n/a |
| **Albers et al. Zenodo dataset** (doi:10.5281/zenodo.18184441) | Free download, **CC BY 4.0** [Z1] | Trades for **all coins Oct 2025–Jan 2026**. Gaps: Oct 29/31 complete days, Nov 25/30, Dec 31/31, Jan 30/31 [Z1 README]. | Hourly gzip JSONL, node_trades-like schema | `side_info[].user` (both sides) | `side` = aggressor | `px`, `sz`, `time` (ns) | `side_info[].oid`, `hash`, `cloid` (no `tid`) | implicit (aggressor side) | **no** | **no** | `side_info[].twap_id` | trades: 10.0 / 8.8 / 6.7 / 3.8 GB per month (Oct, Nov, Dec, Jan), 29.3 GB total, all coins |
| **Tardis.dev** | Paid ($350–3,000/month for perps per a third-party comparison [DW2]; the Tardis pricing page returned 404, so unverified). The first day of each month is free as CSV. | From 2024-10-29. Trades carry `users` since **2024-12-01** [T1, T2] | Normalized CSV has **no address column** (measured: `exchange,symbol,timestamp,local_timestamp,id,side,price,amount`). Addresses are only in raw replay messages (paid API). | raw only | yes | yes | trade id only | no | no | no | no | BTC trades CSV 2026-12-01 = 7.4 MB gz (measured) |
| **Allium** | Paid warehouse share (Snowflake, etc.); price not published | `raw.trades` from 2023-02-27; `raw.fills` from 2023-11-24, except ~4,000 high-volume traders whose pre-March-2025 fills are capped at 10k; `raw.orders` from 2023-04-13 [A1, A2] | tables | yes (fills) | yes | yes | `oid`, `tid` | unverified | `fee` | via `misc_events` | unverified | n/a |
| **Dwellir** (mirror of node data) | Paid, quoted per dataset [D1] | Same prefixes as the official bucket, **plus** order statuses and book diffs (see §2) | Hourly LZ4 | yes | yes | yes | yes | yes | yes | — | yes | as in row 1 |
| **0xArchive** | $49 / $199 / $799 per month; Parquet exports $0.50–4 per GB [DW2] | Trades from 2023-04-15 [DW2]. Fills "~100%" complete per one audit [G1]. | REST / Parquet | unverified for trades | — | — | — | — | — | liquidations from 2025-12-22 | — | — |
| **Dune** | Free/paid SQL | "from January 2025 (decoded actions and node fills)" [DU1] (search-result title only; unverified) | SQL | yes | — | — | — | — | — | — | — | — |
| **Kaiko, CoinAPI, CryptoHFTData** | Kaiko: not published. CoinAPI trades flat files cost $24/GiB on a falling scale. CryptoHFTData: free hourly Parquet. [DW2] | Kaiko from 2025-12-04; CoinAPI from 2024-09-27; CryptoHFTData L2 from 2025-09-29 | — | **Not established for any of them** | | | | | | | | |

**Bottom line for §1:**
- Reservoir has the most complete fill schema for this purpose: address, `crossed`, liquidation flag and `twap_id` all on one row. It is also free apart from egress, and it is the source Barone & Lillo validated fill-by-fill against node records [BL v2 §data].
- The official `node_fills_by_block` is a fallback. It lacks the liquidation flag, which would have to be joined from `misc_events`.

## 2. Order-level events (placement, cancel, modify) with addresses

Order-level data exists, but it is **not** in Hyperliquid's own public buckets [H1, D1]. Sources:

| Source | Content | BTC? | Coverage | Access |
|---|---|---|---|---|
| Node output `node_order_statuses` and `node_raw_book_diffs` (schema [H3]) | Statuses: `user`, `status` (open / filled / canceled / … / rejected), order fields (`oid`, `side`, `limitPx`, `sz`, `origSz`, `tif`, `orderType`, `reduceOnly`, `cloid`). Diffs: `user`, `oid`, `side`, `px`, `new` / `update` / `remove` | yes | Forward-only from when a node is started [D1, NODE] | Run your own non-validating node (Apache-2.0 [NODE]). Default output is about 100 GB of logs per day [NODE]. |
| **Dwellir archive** `node_order_statuses_by_block` and `node_raw_book_diffs_by_block` | as above | yes (all coins in one stream) | **from 2026-01-22**. Snapshot seeds for book replay from 2026-04-14. TWAP statuses from 2026-07-01. `misc_events` from 2026-06-29 [D1] | Paid, quoted. Sizes: statuses 18.56 TB total, 2.19 TB/month; diffs 3.50 TB total, 458.8 GB/month [D1] |
| **Zenodo (Albers et al.)** | Order statuses (54-byte binary, `userId` mapped to address, `oid`, status, `tif`, `orderType`, `origSz` / `sz`, `timestampDiff`), including rejected orders; raw book diffs with `user` and `oid` | **BTC, ETH, SOL only** | **December 2025 only**, "no gaps" [Z1] | Free, CC BY 4.0. BTC files: `btc_orders_202512.tar.xz` 19.3 GB, `btc_rejected_202512.tar.xz` 46.0 GB; `book_diffs_202512.tar` 49.6 GB (3 coins) |
| 0xArchive L4 | L4 book (checkpoints + diffs) and order events | yes | From 2026-03-11 [DW2], or "from ~Feb 2026" [G1] (conflict) | Paid; L4 exports $4/GB [DW2] |
| CoinAPI L4 | L4 | yes | From 2026-04-30 [DW2] | Paid |
| Allium `raw.orders` | order status changes | yes | from 2023-04-13; reportedly **missing placements before 2025-06-08** [DW2] (not shown on Allium's own page [A2]) | Paid |
| Artemis | raw node order statuses and fills | yes | from ~Aug 2025, completeness unaudited, ~30 GB/day of statuses [G1] | Requester-pays (unverified) |
| Hyperliquid API `historicalOrders` / `orderStatus` / WS `orderUpdates` | per-user, ≤2000 most recent | — | live / recent only [H2, H5] | Free |

**Implication:** Metaorder reconstruction à la Barone & Lillo needs **fills only**. Order events are needed only if Pillar 3 also wants passive child orders or cancel behaviour. Free order-level BTC data exists for exactly one month (Dec 2025, Zenodo).

## 3. Order-book data for BTC (spread and depth state variables)

| Source | Depth | Cadence | Coverage | Access |
|---|---|---|---|---|
| `hyperliquid-archive` `market_data/[date]/[hour]/l2Book/BTC.lz4` [H1] | API `l2Book` gives ≤20 levels per side with `px`, `sz`, `n` [H2]. Archive depth unverified ("full depth" per [B1]). | Event-driven, ~550 ms [B1] | Docs example 2023-09-16. Uploaded "approximately once a month"; "data may be missing" [H1]. **End date and gaps unverified**: requester-pays blocks anonymous listing (measured). | Requester-pays, us-east-1 (measured), $0.09/GB. Per-file size unknown. |
| Hydromancer Reservoir orderbook | 20 levels | **1 min** [R2] | Start date not stated; "updated weekly" (search snippet, unverified) | Free + egress |
| 0xArchive L2 | 20 levels (B&L v2 used 10 levels at ~2/s, about 6.3 billion snapshots) | ~5 s [G1]; B&L reports ~2/s | from 2023-04-15 [DW2]; book completeness ~73% in one audit [G1] | Paid |
| Tardis `book_snapshot_25` / `incremental_book_L2` | 20 levels (`l2Book` ~5 s; `fastBook` 5 levels at 500 ms from 2026-06-17) [T2] | — | from 2024-10-29 | Paid. BTC 2026-11-01: book_snapshot_25 3.97 MB gz, incremental_book_L2 8.15 MB gz, quotes 2.17 MB gz (measured sizes, free days) |
| Dwellir `orderbook_snapshots` + diffs (full L4 replay) | full | per block | from 2026-04-14 [D1] | Paid |

## 4. Barone & Lillo (2026) and other address-level papers

**Citation:** Davide Barone and Fabrizio Lillo, "Trading in the Sunshine or in the Shade: Market Impact and Adverse Selection on Hyperliquid," arXiv:2606.15715 [q-fin.TR], DOI 10.48550/arXiv.2606.15715. Version 1 is dated 2026-06-14; v2 (current), 2026-11-30. 31 pages, licensed CC BY 4.0 [BL-abs].

**Code:** **No public code repository was found.**
- The arXiv abstract page has no code or data link [BL-abs].
- The v1 and v2 full texts contain no repository or data-availability statement [BL v1, BL v2].
- GitHub repository searches for "hyperliquid metaorder", "barone hyperliquid", "hyperliquid twap impact" and "hyperliquid square-root" returned 0 hits.
- The brief's assumption that public code exists is **not confirmed**.

**Data used:**
- **Fills:** Hydromancer Reservoir (one row per side of each fill, with address, oid, maker/taker, liquidation flag and TWAP flag). Validated fill-by-fill against node data on 6 random days.
- **Order book:** 0xArchive. v2: ~6.3 billion snapshots, ~2/s, 10 levels, validated on 12 random hours. v1: 1-minute snapshots, 20 levels, Dec 15 2025 → Mar 23 2026 only.
- **Other inputs:** on-chain TWAP records and Hyperliquid docs.
- **Sample:** **2025-07-28 to 2026-03-23**, 199 USDC-margined perp markets (201 in v1).
- **BTC:** never named; **no per-market or BTC counts reported.**
- **Grouping:** sub-accounts are mapped to their master account; vaults are identified via the protocol role field [BL v2].

**Reconstruction method (hidden or "statistical" metaorders):**
1. Remove child fills of native TWAPs, which are identified by `twapId`.
2. Group consecutive **same-sign market (taker) trades** by the **same address** (master account) in the **same market**.
3. Split when the inter-trade gap is **> 30 minutes**.
4. Keep runs with **≥ 10 child orders**.
5. Keep executions that complete **within 24 h**. This drops 28,904 orders (0.7% by count, 1.5% by notional).
6. Start time is the first child trade. Liquidations and vaults stay in the main sample; robustness checks exclude them (App. A.4, B).

**Robustness variants:**
- Gap of 5, 15 or 60 min (App. C.1).
- All-fills runs including limit fills, after Moro et al. (2009), keeping runs with market-order notional share > 0.8 (App. C.2).
- Sizes are normalized by 24 h volume from the start; prices are midquotes.

**Visible metaorders:** native TWAPs. Children are submitted ~every 30 s, durations 5 min–24 h, 3% max slippage per slice, catch-up ≤3× normal suborder size; ≥5 children kept.

**Headline sample sizes** (counts only):

| Item | Count |
|---|---|
| Fills | > 641 million |
| Market orders | ~365 million |
| Volume | ~USD 1.93 trillion |
| Addresses trading | ~550,000 |
| Top 1% share of market-order volume | 86% |
| Hidden metaorders, by gap | 3,822,299 (5 min), 4,181,883 (15 min), **4,271,097 (30 min, main)**, 4,320,027 (60 min) |
| Addresses with hidden metaorders | ~50,000 (9% of market-order addresses, 80% of market-order volume) |
| Entities with any metaorder | 48,398 |
| Visible TWAPs | ~465,000 (51% completed, 34% cancelled by trader, 15% stopped by protocol) |
| All-fills runs kept | 3,131,916 |
| HLP strategies' share of hidden metaorders | ~16% |
| Main regression samples (cost comparison) | 2,243,704 hidden, 179,660 visible |
| Permanent-impact regression | ~2.66 M observations, **225 day clusters** |

**Where the impact estimates are** (values deliberately not copied):
- §5.1.1 and Fig. 2: impact vs traded fraction, and the participation × duration surface (includes the fitted exponents).
- §5.2.1, Table 1: cost regressions and separable fits.
- §5.2.2, Table 2: permanent impact.
- §5.2.3: costs for nonannouncers.
- App. A.1: propagator benchmark.
- App. A.2, Table A1: impact by duration × participation.

**Other papers using Hyperliquid address-level or order-level data:**
- Albers, Cucuringu, Howison and Shestopaloff (2026a), "An open book: level 4 order book data from the Hyperliquid exchange," SSRN, doi:10.2139/ssrn.6465720. Dataset: doi:10.5281/zenodo.18184441.
- Albers et al. (2026b), "The 'Neutrinos' of the order book: pervasive, weakly interacting order flow and its consequences," SSRN, doi:10.2139/ssrn.6250738.
- Neither is an impact or metaorder study as far as I can verify (the SSRN page returned 403).
- I found no other peer-reviewed metaorder study on Hyperliquid. A Substack post, "Does the Square-Root Law Hold on Hyperliquid?", exists but was not opened, to avoid outcome contamination.

## 5. Licence and terms of use

| Source | Licence / terms | Research use and publishing results | Redistribution of raw data |
|---|---|---|---|
| Hyperliquid S3 buckets and API | Docs give no explicit licence; only the requester-pays and "no guarantee" notes [H1]. Hyperliquid's Terms of Use page (`app.hyperliquid.xyz/terms`) is a JS app and could not be read; the gitbook terms URL returns "Page Not Found". **Unverified.** | Commonly done (B&L, Albers et al. publish) but no explicit grant found | Unclear |
| Hyperliquid node software | Apache-2.0 [NODE] | yes | n/a |
| Hydromancer Reservoir | Hydromancer ToS (last updated 2026-10-31): limited, non-exclusive right to use; Hyperliquid blockchain data "is public". **No resale, sublicensing or redistribution "as a standalone data product"** without consent. Silent on publishing derived results [R4]. Reservoir "may be subject to additional terms" (none found). A third-party blog calls Reservoir "CC BY 4.0" [DW2], but **Hydromancer's own pages do not say this**. | Derived results appear fine (not addressed). B&L published using it. | No (as a standalone product) |
| Zenodo / Albers et al. | **CC BY 4.0** [Z1] | yes, with attribution | yes, with attribution |
| Barone & Lillo paper | CC BY 4.0 [BL-abs] | — | — |
| Tardis | Terms page returned 404; unverified | Unverified | Typically not (unverified) |
| Allium, 0xArchive, Dwellir, CoinAPI, Kaiko | Commercial contracts; not reviewed | Contract-dependent | Generally no |
| AWS | Requester-pays: the requester pays request and transfer costs [AWS] | — | — |

## 6. Volume and power sanity checks

**Measured (2026-12-08 ~15:23 UTC):**
- BTC perp trailing-24 h notional volume from `metaAndAssetCtxs` `dayNtlVlm`: **USD 3.46 billion**.
- All 235 first-dex perps together: USD 5.48 billion, so BTC is about 63% of notional on that day. This is a single snapshot.

**Measured (one-day sample):**
- **435,762 BTC trades** on 2026-12-01 (Tardis normalized trades; one row per match, all ids distinct; buy-aggressor 221,867 / sell 213,895).
- Each trade produces 2 fills, one per side.
- Using file size as a proxy at 16.97 bytes/trade (**estimate only**), first-of-month days range from about 170k trades (2026-11-01, a Sunday) to about 737k (2025-12-01). Compressed file sizes for the first day of each month span 0.84 MB (2024-12-01) to 12.5 MB (2025-12-01), so activity varies by roughly 5× across days.

**Published (B&L, all 199 markets, 239 days):** about 2.68 M fills/day, about USD 8.1 B/day, ~550k addresses over the sample (my arithmetic from their totals).

**Metaorders per month (from published counts only):**
- B&L's 4,271,097 hidden metaorders over 239 days come to **~544k per month, all markets**.
- Native TWAPs come to **~59k per month**.
- **BTC-specific counts are not published.** The BTC share is unknown. If it matched BTC's notional share (~40–65%), that would give roughly 200k–350k BTC metaorders per month; if counts are spread more evenly across markets, far fewer.
- Treat this as an **order-of-magnitude guess only**. The true BTC count should be the first thing measured in the pilot (a count, not an outcome).

**Effective sample size warning:**
- The top 1% of addresses carry 86% of market-order volume.
- ~50k addresses generate all hidden metaorders.
- HLP accounts for ~16% of hidden metaorders.
- B&L's permanent-impact regression has **225 day clusters**.
- Power is therefore governed by address and day clusters, not by the raw metaorder count.

## 7. Hostnames the server must reach

| Purpose | Hostname(s) |
|---|---|
| Hydromancer Reservoir (fills, L2 1-min) | `hydromancer-reservoir.s3.ap-northeast-1.amazonaws.com` (or `s3.ap-northeast-1.amazonaws.com`) |
| Official node data | `hl-mainnet-node-data.s3.ap-northeast-1.amazonaws.com` |
| Official L2 / asset-ctx archive | `hyperliquid-archive.s3.amazonaws.com`, `s3.us-east-1.amazonaws.com` |
| AWS auth (only if using STS / SSO profiles) | `sts.amazonaws.com` / `sts.ap-northeast-1.amazonaws.com` (unverified need) |
| Hyperliquid info API (metadata, recent data) | `api.hyperliquid.xyz` (HTTPS + WSS) |
| Zenodo (L4 Dec 2025, trades Oct 2025–Jan 2026) | `zenodo.org` (files served directly; 206 on range request, measured) |
| Tardis (if used) | `datasets.tardis.dev`, `api.tardis.dev`, and redirect target `s3.us-east-1.wasabisys.com` (measured) |
| Papers | `arxiv.org` |

An AWS account with credentials is required for every requester-pays bucket. Per Hydromancer docs, newer AWS accounts may need ap-northeast-1 enabled [R2].

## 8. Recommendation

**Verdict: CONDITIONAL GO.**

Address-level BTC fills with `crossed`, liquidation and TWAP flags are available for free (plus egress) from 2025-07-28 onward. The reconstruction method is fully specified in a published paper, and the expected sample is large. The conditions are listed below.

**Conditions:**
1. An AWS account with requester-pays access, to be set up by the user. I created nothing.
2. A licence check:
   - Use of Reservoir for publishing derived results looks permitted but is not explicit.
   - Raw-data redistribution is **not** allowed.
   - If a fully open replication package is needed, use Zenodo (CC BY 4.0) for the shared subset.
3. A mid-quote and book source chosen and pre-registered. Reservoir's 1-min L2 is coarse; options are the official `l2Book` archive, which has unverified gaps, or a paid source.
4. A pilot that **counts** BTC metaorders before the amendment is frozen.

**Minimal download plan:**

| Item | Choice | Est. size | Est. cost |
|---|---|---|---|
| Fills | Reservoir `by_dex/hyperliquid/fills/perp/all/` (all coins per day; filter `coin='BTC'` locally, or push the filter down via DuckDB / Parquet if row-group stats allow — unverified) | Unknown for Parquet. Upper proxy from node LZ4: ~26 GB/month, ~208 GB for 8 months | ≤ $24 at $0.114/GB for 8 months; ~$12 if 100 GB falls under the free tier |
| Liquidation / ADL / TWAP subsets | Reservoir subset folders | small (subsets of `all`) | negligible |
| Book state | Official `hyperliquid-archive` `l2Book/BTC` hourly (us-east-1, $0.09/GB). First list the bucket (one LIST call) to check coverage. | unknown; must be measured by listing | likely < $10 (unverified) |
| Optional L4 validation | Zenodo BTC Dec 2025 order statuses (19.3 GB) + book diffs (49.6 GB) | 69 GB | free |
| Optional cross-check | Zenodo trades Oct 2025–Jan 2026 (29.3 GB, all coins) | 29 GB | free |

- **Suggested window:** 2026-04-01 → 2026-11-30 (8 months).
  - It is **disjoint from B&L's sample** (ends 2026-03-23), so B&L's parameters are an external prior and our data is fresh out-of-sample.
  - It overlaps the paid Dwellir order-level coverage (from 2026-01-22) and book-replay coverage (from 2026-04-14), in case those are bought later.
- **Alternative:** reuse B&L's window for a direct replication benchmark. In that case the B&L estimates are not independent of our scoring data, and this must be declared.

**Risks:**
- **Address ≠ trader.** Sub-accounts need to be mapped to the master account (B&L do this via the role field; our method for doing so must be specified). Market makers and bots run many strategies per address. Vaults pool many depositors.
- **HLP and vaults:** ~16% of B&L hidden metaorders come from HLP strategies. Pre-specify exclusion or a separate stratum.
- **Liquidations and ADL:** these are forced flow and not discretionary metaorders. The flag exists in Reservoir; pre-specify exclusion.
- **Taker-only reconstruction:**
  - Passive child orders are invisible without order events. In B&L, 40.3% of metaorders had same-side maker fills.
  - Cancels and modifies are unavailable except Dec 2025 (Zenodo) or through paid sources.
  - Native TWAPs are explicitly labelled and can be separated or used as a clean "true metaorder" subsample.
- **Concentration:** top-1% addresses dominate, so clustered inference is essential.
- **Data quality:**
  - Reservoir is unaudited by us; B&L's 6-day validation is the only evidence.
  - The `hyperliquid-archive` book has documented possible gaps.
  - Sources conflict on Reservoir's start date (2025-07-28 vs "cutoff August 2025").
  - Tardis has an incident record (2026-08-13, 3-minute gap).
- **Regime drift:** BTC trade counts vary ~5× across sampled days; volume in late 2026 appears lower than in B&L's window. This is a file-size proxy only.
- **No public B&L code:** we must implement from the text, which risks small definitional differences (e.g. how a "child order" is defined: per oid or per fill).

**What a pre-registered amendment must fix:**
1. **Reconstruction parameters:**
   - Master-account mapping rule.
   - Same market (BTC only), same sign, taker fills only.
   - Child definition: unique `order_id`, not per fill.
   - Gap 30 min (primary), with 5, 15 and 60 min as sensitivity checks.
   - ≥10 children; ≤24 h duration.
   - TWAP children removed (or analysed as a separate arm).
   - Treatment of liquidation, ADL, HLP and vault flow.
   - Minimum notional, if any.
2. **Chronological split:** exact calibration and holdout dates (e.g. Apr–Jul 2026 calibration, Aug–Nov 2026 holdout), with no tuning on the holdout.
3. **Cost definition:**
   - Arrival mid source and its staleness tolerance.
   - Benchmark (arrival mid at first child).
   - Sign convention; fees included or excluded.
   - Normalization: size relative to 24 h volume from start (as in B&L) or trailing.
   - Volatility estimator and its window.
   - End-of-metaorder versus post-completion (permanent) horizon.
4. **Inference:** two-way clustering by address and day, or block bootstrap; a minimum number of clusters; and handling of the top-1% addresses (cap, stratum or weights).
5. **Minimum detectable effect:** to be computed from cluster counts and between-cluster variance measured in a **counts-only pilot** (number of metaorders, addresses and days per bin), not from outcome variance in the scoring window. If an outcome variance is needed, take it from a disjoint pre-window or from published standard errors.
6. **Data-quality gates:**
   - Fill completeness check against the official `node_fills_by_block` on N random days.
   - Book-gap thresholds; days failing either check are excluded under a pre-stated rule.

**Open questions:**
- Reservoir Parquet size per day, and whether the BTC filter can be pushed down to cut egress. This needs one LIST call with credentials.
- `hyperliquid-archive` `l2Book` coverage and gaps after 2026-03.
- Hyperliquid's own terms of use on data, which I could not read.
- Whether "public code" for B&L exists somewhere not indexed. Ask the authors.
- The BTC share of metaorders. Count it in the pilot.

---

## Sources (accessed 2026-12-08)

**Hyperliquid documentation and software**
- [H1] Hyperliquid docs, Historical data: https://hyperliquid.gitbook.io/hyperliquid-docs/historical-data
- [H2] Info endpoint: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint
- [H3] L1 data schemas: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/nodes/l1-data-schemas
- [H4] Rate limits: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/rate-limits-and-user-limits
- [H5] WebSocket subscriptions: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions
- [NODE] https://github.com/hyperliquid-dex/node

**Hydromancer**
- [R1] Fills schema: https://hydromancer.xyz/docs/reservoir/schema-reference/fills
- [R2] Reservoir overview: https://hydromancer.xyz/docs/reservoir
- [R3] Hyperliquid dataset page: https://hydromancer.xyz/docs/reservoir/hyperliquid
- [R4] Terms of service: https://hydromancer.xyz/terms
- Pricing via https://hydromancer.xyz/llms.txt

**Third-party archives and catalogues**
- [D1] Dwellir historical data: https://www.dwellir.com/docs/hyperliquid/historical-data (fetched as .md)
- [DW2] Dwellir provider comparison (checked by its author 2026-11-11; competitor's blog): https://www.dwellir.com/blog/best-hyperliquid-historical-data-providers
- [B1] bond-labs hyperliquid-data README: https://github.com/bond-labs-dev/hyperliquid-data
- [G1] Gist (last active 2026-08-17): https://gist.github.com/jonthnoz/9e18a5469ecd7759b435c8493c31c2f8
- [T1] Tardis docs: https://docs.tardis.dev/historical-data-details/hyperliquid
- [T2] Tardis API metadata: https://api.tardis.dev/v1/exchanges/hyperliquid
- [A1] Allium data guide: https://docs.allium.so/historical-data/supported-blockchains/hyperliquid/data-guide
- [A2] Allium earliest dates: https://docs.allium.so/historical-data/supported-blockchains/hyperliquid/dataset-earliest
- [DU1] Dune catalog (search title only): https://docs.dune.com/data-catalog/community/hyperliquid/overview

**Papers and datasets**
- [Z1] Zenodo record (and its README.md / SCHEMA.md): https://zenodo.org/records/18184441
- [BL-abs] https://arxiv.org/abs/2606.15715
- [BL v1] https://arxiv.org/html/2606.15715v1
- [BL v2] https://arxiv.org/html/2606.15715v2

**AWS pricing**
- [AWS] S3 pricing: https://aws.amazon.com/s3/pricing/
- AWS Data Transfer price list (version 20261119105841, us-east-1 and ap-northeast-1): https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSDataTransfer/current/region_index.json

**My measurements**
- Anonymous S3 probes of `hyperliquid-archive` and `hl-mainnet-node-data` (403 requester-pays; regions us-east-1 and ap-northeast-1).
- Tardis `Content-Range` sizes; Tardis BTC trades file 2026-12-01 row count.
- `api.hyperliquid.xyz/info` `metaAndAssetCtxs` (`dayNtlVlm` only).

---

## Addendum (2026-12-09): free Hugging Face mirror, access test and one-week counting pilot

The user pointed to the free Hugging Face mirror of Hydromancer Reservoir. It needs no AWS account and no egress
cost. Everything below was measured on the project server; only counts were read.

**Access and layout** (`Hydromancer/hyperliquid-reservoir`; the old ID `realjojo/hyperliquid-reservoir` redirects to
it):
- The server reaches the Hub anonymously.
- The layout **differs from the S3 docs:**
  - main-dex fills are in `fills_perp/hyperliquid/fills_perp_hyperliquid_<date>.parquet`;
  - books are in `orderbooks_perps/orderbooks_perps_<date>.parquet`, one file per day with all perps, 1-minute,
    20 levels, `px` / `sz` as text;
  - 1-minute candles are in `candles_1m/`;
  - **there is no separate TWAP-fills file.** TWAP fills are identified by `twap_id` in the fills.
- **Coverage:** fills 2025-11-18..2026-11-17 (365 files), books 2025-12-15..2026-11-17 (338).
  **All 153 days of 2026-04-01..08-31 are present** for fills, books and candles.
  - Size for those 153 days: fills 47.2 GB (median 288 MB per day), books 9.6 GB.
- **Schema:** 28 columns, identical on 2026-04-15 and 2026-08-15. They include `address`, `side` (buy / sell),
  `price`, `size`, `timestamp`, `crossed`, `trade_id`, `order_id`, `tx_hash`, `twap_id`, `fee`, `fee_token`,
  `start_position`, `is_liquidation`, `liquidation_mark_px` and `liquidation_method`.
- **Row groups:**
  - Fills have no `coin` statistics (5 row groups on 2026-04-15), so a remote BTC-only query cannot skip data.
    Hence a download → filter → delete loop.
  - Books have `coin` statistics, and BTC sits in row group 0 of 3, so the books are queried remotely.

**Pipeline** (`scripts/sim/hl_fetch_btc.py`, separate venv `~/test/hlenv` with DuckDB):
- Per day: download the fills file (about 287 MB), keep BTC rows and the needed columns, write zstd Parquet, delete
  the temporary file. Books are fetched remotely for BTC only, with `px` / `sz` cast to DOUBLE.
- It is resumable, with one file per day, and asserts nothing after 2026-08-31 is fetched.
- **Measured over 7 days:**
  - about 32 s download per day (about 8–9 MB/s) plus about 1 s filtering;
  - **kept: 26.6 MB of fills + 0.34 MB of books per day.**
  - Extrapolated to 153 days: about 4.1 GB stored, about 44 GB transferred, about 1.5 h.

**Pilot week 2026-04-15..21 (counts only, `results/sim/hl_pilot_counts.json`):**
- **Fills:**
  - BTC fill rows: 0.70–1.25 M per day.
  - On every day, crossed rows = distinct trade ids, consistent with every trade appearing twice, once per account.
  - Full UTC days with 1,440 book rows per day, all with 20 levels per side.
- **Taker fills in the week:** 3,665,402, of which 380,801 are native TWAP fills (2,148 TWAPs) and 22,965 are
  liquidation fills.
  - 40,178 addresses took liquidity. The top 1% of them carry 77.9% of taker volume.
- **Hidden metaorders,** using the rules reported for Barone & Lillo:
  - native TWAP fills dropped;
  - per address, consecutive same-side taker fills;
  - a split when the gap exceeds G or the side flips;
  - ≥ 10 children, finishing within 24 h.

| Gap G | Children = distinct orders: metaorders (addresses, address×day clusters) | Children = fills: metaorders (addresses, clusters) |
|---|---|---|
| 5 min | 10,678 (638, 1,204) | 63,793 (9,539, 16,819) |
| 15 min | 11,464 (998, 1,719) | 63,325 (9,894, 17,446) |
| **30 min** | **13,214 (1,314, 2,939)** | **64,703 (10,189, 18,733)** |
| 60 min | 14,457 (1,420, 3,940) | 65,645 (10,298, 19,760) |

- The child definition changes the count about 5×, because one aggressive order that sweeps levels produces several
  fills.
- Concentration: with children = orders and G = 30 min, the top 10 addresses hold 53% of metaorders.
- **The Pillar 3 amendment must fix the child definition from the paper text, not from these counts.**
- **Not applied:** mapping sub-accounts to master accounts. The fills carry only the trading address, so a separate
  source is needed; open.

**Completeness cross-check against SQD** (`scripts/sim/hl_sqd_check.py`, `results/sim/hl_pilot_sqd_check.json`):
- For 2026-04-15 12:00–13:00 UTC (blocks 959,658,309–959,710,754), SQD returned 40,356 BTC fill rows and the
  Hugging Face file has 40,356.
- **They are identical** on (trade_id, address, crossed): 0 rows only in SQD and 0 only in Hugging Face; 20,178
  trade ids in each.
- The public SQD portal was often overloaded (HTTP 529), so the check was kept to one hour.

**Consequence for A3:** **go without AWS.** Hugging Face is the single fills source; SQD is used only as the
cross-check above.
