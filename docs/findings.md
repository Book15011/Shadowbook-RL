# Findings registry

One entry per finding. **Status:**
- **confirmed:** shown by the cited analysis or test;
- **tentative:** confounded, small-n, single-period, or depending on an assumption;
- **superseded:** replaced by a later finding;
- **external, unverified here:** an outside reference, not checked against a source in this repo.

All numbers are copied from the cited source; none are new. FIT = 2025-02-01..05-31 (FIT-a Feb–Apr, FIT-b May).
Unless a source says otherwise, "orders" are the env's depth-scaled parent orders over a 5-minute horizon.

Abbreviations:
- **IA** = `docs/IMPACT_AUDIT.md` (copy in `docs/reports/`);
- **RP** = `docs/REVIEW_PLAN.md`;
- **IS** = implementation shortfall.

## Impact model and simulator mechanics

**F-01 · T17 · Step-pricing artefact.** Every fill in one env step was matched on the book shifted by the impact
before the step. As a result:
- step pricing undercharged impact by **6–16%** of the continuous charge (0.19–0.49 of about 3.06 bps);
- this favours lumpy and front-loaded fills;
- R4's mean gain under impact in T16 came mostly from this discretisation.

*Source:* RP "T17" (2026-12-07), `results/t17_impact_fills.json`, `benchmarks/t17_impact_fills.py`.
*Status:* **confirmed.** It is addressed by E2 (F-14).

**F-02 · I1 property.** Under I1 without decay, the continuous impact charge does not depend on the schedule. The
total is arrival·(2/3)·y·σ_D·Q^{3/2}/√V_D, in price × quantity units.
- With decaying impact (I5L0) this no longer holds: R4 +0.11 vs CONST3 (RP T17).

*Source:* IA §3.6 and §5.1; end-to-end test in `tests/test_market_impact.py`.
*Status:* **confirmed** (a property of the model, verified exactly in tests).

**F-03 · T18 · Walking the visible book costs < 0.1 bps** whenever the book holds the order (Q 0.5–50 BTC; mean
slippage beyond the touch 0.03–0.14 bps). The spread is one tick 99.7% of the time, and the 20 levels span a median
0.67 bps.
*Source:* IA §2.1. *Status:* **confirmed** (FIT).

**F-04 · T18 · Order size vs visible depth:**
- the median order is **2.3×** the one-side 20-level depth (p5 0.54, p95 9.6);
- order size p5 / median / p95 is 4.4 / 19.1 / 81.9 BTC.

*Source:* IA §2.1. *Status:* **confirmed** (for the env's depth-scaled sizes).

**F-05 · T18 · Participation:**
- our order ÷ the 5-minute market volume: p5 0.8%, **median 9.6%**, **p95 88%**;
- 49% of orders exceed 10%, and **21% exceed 30%**.
- For comparison, T20 computed fixed sizes from day statistics: 8 BTC over 5 min has a median of 3.5% (p10 1.1%,
  p90 8.8%); 20 BTC over 30 min, 1.4% (p10 0.4%, p90 3.6%) (IA §6.6).

*Source:* IA §2.1, §6.6. *Status:* **confirmed** (sizes as stated).

**F-06 · T18 · Price response to taker bursts:**
- **concave in size:** a 43 BTC burst moves the mid about 3.4 bps at 5 s; a 0.7 BTC burst about 0.7 bps;
- **mostly persistent:** 70–95% of the 5 s peak remains at 300 s;
- I1 applied to a single burst overstates it about 2–3× (8.1 vs 3.4 bps for the largest), but I1 was calibrated on
  5-minute aggregated flow.

*Source:* IA §2.2, `results/t18_impact_audit.json`, `results/t18/event_response.png`.
*Status:* **confirmed** (observational, FIT).

**F-07 · T18 · Transient share about 20–25% of the peak, decaying over 1–5 minutes.**
- T20 fitted share 0.14 and half-life 60 s to the observed (confounded) decay of all taker flow (IA §6.1).

*Source:* IA §2.2 (item 3), §6.1. *Status:* **tentative** (confounded; two estimates differ).

**F-08 · T18 · Visible liquidity refills to its typical level within about 1–2 s**; a 0.3 s depletion half-life
fits.
*Source:* IA §2.3, §5.2. *Status:* **confirmed** (observational).

**F-09 · T18 · State dependence:** the same flow moves the price about **+20–25%** more in a thin book and about
**+25–35%** more at high intraday volatility.
- Both replicated on May (FIT-b).
- T20's multiplier refit is in F-18.

*Source:* IA §2.4. *Status:* **tentative** (confounded; FIT-b since reused, see F-18).

**F-10 · T18 · About half of the persistent response is explained by pressure that existed before the trade:**
- the size coefficient at 5 s is 0.32 raw vs 0.19 with controls;
- book imbalance alone has a coefficient of about 0.6–0.7;
- **plausible causal range about 0.5–1.0× I1.**

*Source:* IA §2.5. *Status:* **tentative** (the data cannot narrow the range).

**F-11 · T18 · Passive impact.** Large touch adds and cancels (≥ 2 BTC) are followed by mid moves of about
0.17 bps at 1 s and 0.24 bps at 60 s. That gives an **upper bound of about 0.2–0.25 bps** per resting clip. I1
(all fills) vs I4 (taker only) brackets it.
*Source:* IA §2.6. *Status:* **tentative** (an upper bound from other traders' quotes).

**F-12 · T18 · Model class.** Beyond the next snapshot, a **linear model with state matches or beats LightGBM**.
LightGBM wins only on the immediate, mechanical move.
*Source:* IA §2.7. *Status:* **confirmed** (FIT-a fit, FIT-b check).

**F-13 · T18 · Classifiers learn state (drift), not impact.** For a move above 3 bps, AUC is 0.77 from state only
vs 0.78 from size + state.
*Source:* IA §2.7. *Status:* **confirmed.**

**F-14 · T19 · The E2 integrated charge is exact:**
- invariant under 24 random subdivisions, both sides;
- end to end, IS(E2) − IS(off) = (2/3)·k·Q^{3/2} to 1e-9;
- the independent blind review found no accounting bug.

*Source:* IA §5.1, RP "T19", `tests/test_market_impact.py`, commit d3c2a4f. *Status:* **confirmed.**

**F-15 · T19 · R4 − CONST3 rises by +0.17 bps under E2** (smoke, n = 6). T17's 300 orders gave +0.25.
*Source:* IA §5.1. *Status:* **tentative** (n = 6). It points the same way as F-16.

## Strategies (Part B record; R4 = "rest 20% of the order ahead of schedule", from T9 / T15)

**F-16 · R4:**
- **The mean edge is not established.** Under corrected impact accounting (FIT, n = 300): Δmean +0.17 (SE 0.16)
  vs CONST3.
- **The tail cut survived:** ΔCVaR95 −4.84 (0.72), so only criterion (a) of Stage B holds.
- T15 Stage B (tune days, n = 2000) had passed it as a risk reducer before the T17 correction.
- **The tail cut is not verified against liquidity assumptions:** no impact member prices passive speed (F-20).
  R4 verification moves to Part B, B1.

*Source:* IA §3.8, RP "T15: results", "T16: results", "T17".
*Status:* **tentative** (mean: superseded by the T17 correction; tail: unverified).

**F-17 · T9 · Opportunity study null.**
- Reassessment every 5 s with five alternative actions; 3000 FIT orders.
- **Gate 3 and Gate 3b both fail.** The hindsight oracle was symmetric (noise); resting ahead netted zero within
  noise.
- The null is economic and structural, not a lack of prediction.

*Source:* RP "T9" and "T9 diagnostics", `results/t9_headroom.json`, `results/t9_construles.json`,
`results/t9_diag.json`. *Status:* **confirmed** (under the T9 simulator settings).

## T20 (Step 2)

**F-18 · T20 · Calibration:**
- causal y = 1.396 (SE 0.046) vs same-day 1.419;
- FIT-b R² is equal (0.476);
- the state multiplier raises the FIT-b R² from 0.4762 to 0.4837.
- **FIT-b was used for the multiplier's sign check (feature selection), so FIT-b is contaminated for final
  claims.** FIT-b was also the check set in T9, T18 and earlier steps.

*Source:* IA §6.1, `results/t20_impact_calib.json`.
*Status:* **confirmed** as fitted. The out-of-sample claim is **superseded:** it needs an untouched period (A1).

**F-19 · T20 · Conditional response distributions:**
- volatility moves the tails, not the mean;
- book imbalance has a large main effect (0.35–0.46 bps per SD at 5 s and 60 s) but almost no size interaction, so it is drift
  and is kept out of the simulator;
- recent same-direction flow lowers the incremental response;
- the 60 s p10 / p90 ranges from −4.7 / +6.7 bps (calm tercile, FIT-b) to −29.3 / +33.4 bps (volatile tercile,
  FIT-a, ≥ 3 BTC), around means of about 1–2 bps.

*Source:* IA §6.2, `results/t20_impact_calib.json` ("conditional"). *Status:* **tentative** (FIT; FIT-b reused).

**F-20 · T20 · Speed penalty** (40 FIT orders; SWEEP − TWAP vs E2):
- E3 +0.67, P-weak +0.33, **P-strong +1.33** bps. P-strong covers E3 + P-weak for taker speed.
- **No member penalises passive speed:** R4 − CONST3 moves by ≤ 0.06 bps in every member.
- E3 raises TWAP's maker share from 0.64 to 0.76 (a mechanism to check).
- Sweep extrapolation beyond 20 levels: 0.92 ± 0.33 bps, on the SWEEP arm only.

*Source:* IA §6.4, `results/t20_speed.json`. *Status:* **tentative** (n = 40).

**F-21 · T20 · Statistical power at 5 min:** the paired per-order SD under E2 is 2.2 bps (R4 − CONST3 and
TWAP − CONST3).
*Source:* IA §6.4. *Status:* **tentative** (n = 40).

## External market references

**F-22 · Bybit BTC 1% depth (Kaiko) vs the env's extrapolated visible density:** possibly a several-fold
overstatement of deep liquidity by linear extrapolation.
*Source:* the user's T20 instructions. The Kaiko figure and its date are not recorded in this repo.
*Status:* **external, unverified here.** Partly checked 2026-12-08: the files are hourly zstd Parquet with 13
columns (Bybit liquidation-order fields), and hours without a file return HTTP 404 (prereg Amendment 1). To check in A3/A4. Our history has 20 levels only.

**F-23 · Talos TWAP maker share about 88% at 5–10% participation.** Our TWAP: 0.64 under E2 (40 FIT orders,
depth-scaled sizes, IA §6.4).
*Source:* the user's T20 instructions; now cited in `docs/sim_validation_literature.md` §4 (Talos, "Evaluating
the Talos TWAP Algorithm": median maker rate 88% at 5–10% and 69% at 10–15% participation, 10–60 min TWAPs, Q1
2023, vendor-reported, no CI).
*Status:* **external, unverified here.** A like-for-like comparison needs participation buckets (A4, Pillar 4).

## Data usage (affects what counts as untouched)

**F-24 · Splits.** 441 days.
- **Train:** 405 days up to 2025-07-15; its last 43 days (2025-06-01..07-15) are the **tune** set.
- **Val:** 18 days (2025-07-16..08-02). **Test:** the rest, never used.
- **Val was used in earlier phases,** once per evaluation: `results/impact_val500.json`, `latency_val500.json`,
  `system_val500*.json`, `t5_eval.json`, `t6_w20_val.json`, `t7_val.json`, `t14_val.json`.
- **Tune** was used, e.g. by T15 Stage B; one confirmation remains reserved.

*Source:* README "Methodology" (Splits), the `results/` file names, RP. *Status:* **confirmed** (record).

## Data sources for simulator validation (A1, 2026-12-08)

**F-25 · Bybit order-book archive after our data:**
- From 2025-08-21 the archive at quote-saver.bycsi.com publishes **200 levels** (`ob200`); up to 2025-08-20 it
  was 500 levels (`ob500`).
- 471 of 473 days 2025-08-21..2026-12-06 are available (missing: 2025-12-23, 2026-02-06).
- Mean archive 197 MB per day, 92.8 GB in total.
- It is reachable from the server directly. public.bybit.com (trades) is not, so trades go through the
  `bybit-btcusdt-trades-packed` GitHub Actions workflow.

*Source:* HEAD probes, `scripts/sim/a1_archive_heads.py`, `results/sim/a1_ob200_sizes.txt`.
*Status:* **confirmed** (availability and sizes only; contents not yet read).

**F-26 · Power on calibration data** (FIT, E2 residuals, day-clustered):
- **0.25 bps bucket bias:** detectable at the 1-minute scale with 12–48 days per size quintile (118 in the
  high-volatility tercile). At the 5-minute scale it needs 141–760 days per size quintile (2,367 in the
  high-volatility tercile), i.e. it is not detectable.
- **5-minute slope SE:** 0.071 / 0.047 / 0.043 / 0.032 at 20 / 40 / 60 / 100 days.
- **25% amplitude error:** detectable with about 75 days at 5 minutes and 17 at 1 minute.

*Source:* `scripts/sim/a1_power.py`, `results/sim/a1_power.json`. *Status:* **confirmed** (on FIT), **but superseded
for the decision rule:** those residuals were not sign-aligned and power was judged against the 0.25 bps floor
alone. With aligned residuals and the relative AND rule, 0 of 5 size buckets are inconclusive at 1 and 5 min, and
1 / 3 of the 15 size × volatility buckets (1 / 5 min) are (`results/sim/a1_power_buckets.json`, prereg
Amendment 2.3).

**F-27 · CryptoHFTData** (provider pages, read 2026-12-08):
- free; Bybit futures order book, trades and liquidations, hourly Zstd Parquet, from 2025-06-28;
- liquidations carry Bybit's bankruptcy price, not an execution price;
- completeness of Bybit's liquidation feed is not stated; order-book depth levels are not stated.

*Status:* **external, unverified here.**

**F-28 · How far the ob200 book reaches** (download pilot, 2026-12-08):
- On 2025-08-21..23 the 200 levels reach a median of 2.7 bps from the mid on each side (5th percentile 2.3 bps).
- The top 20 levels reach a median of 0.6 bps (2025-08-21).
- The ob500 archive reached a median of 8.9–9.2 bps (5th percentile 7.4–7.8) on 2025-02-04.
- Consequence: after 2025-08-20, depth beyond about 2.3 bps is not observed. Depth bands from 5 bps outward are
  censored.

- Over all 200 downloaded days, the per-day 5th-percentile reach runs from 2.15 to 4.23 bps (median 3.32).

*Source:* `scripts/sim/ob_process.py` output, `results/sim/a1_integrity.json`, prereg Amendments 1 and 1b.
*Status:* **confirmed**.

**F-31 · Integrity of the A1 download:**
- 200 / 200 days present for the order book, depth bands and trades. 4,800 / 4,800 liquidation hours answered.
- 199 days pass the 95% coverage rule. 2025-08-21 (90.6%) is used as history only, by the user's decision.
- 17 days have gaps over 1 s; the largest is 59.5 s, on 2026-07-30.

*Status:* **confirmed** (`results/sim/a1_integrity.json`).

**F-29 · The new processor reproduces the old pipeline:**
- `scripts/sim/ob_process.py` on the FIT-a day 2025-02-04 (ob500) gives a numeric file identical to the existing
  one (9 arrays, 864,000 rows).

*Status:* **confirmed**.

**F-30 · Download speeds from the server** (2026-12-08):
- Bybit archive, direct: 1.1–1.9 MB/s per connection with 4 connections, about 2.3 MB/s per connection with 8.
- GitHub release download: about 7.6 MB/s in bulk (994 MB in 131 s). A single 4.3 MB file took 4.6 s, mostly
  API overhead.
- Trades still need the GitHub workflow, because public.bybit.com is blocked from the server.

*Status:* **confirmed** (one day's measurements; network speeds vary).

**F-32 · Hyperliquid BTC fills (Pillar 3 pilot, 2026-12-09):**
- The free Hugging Face mirror of Hydromancer Reservoir covers all of 2026-04..08. Fills carry addresses,
  `crossed`, `twap_id` and `is_liquidation`.
- The BTC-only extract is about 27 MB per day.
- One hour matches SQD exactly (40,356 rows).
- Pilot week 2026-04-15..21 (30-minute gap, ≥ 10 children): 13,214 hidden metaorders from 1,314 addresses and
  2,939 address×day clusters with children = orders; 64,703 with children = fills.
- The top 1% of taking addresses carry 77.9% of taker volume.

*Source:* `docs/a3_feasibility.md` addendum, `results/sim/hl_pilot_*.json`. *Status:* **confirmed** (counts only;
no prices read).

## Pillar 3 calibration (Hyperliquid, April–May 2026 only; complete account mapping)

**F-33 · Background noise dominates per-metaorder cost.** Mean E2² / mean b = 0.010; median E2 cost 0.33 bp
against median √b 5.4 bp. Under unweighted bps² loss E2 does not beat zero impact (cross-fit d = −0.17 bps², SE
1.29), and the naive baseline wins through selection. Under the noise-weighted loss E2 beats zero impact (d =
+0.140, SE 0.057; floored weights, complete mapping). The weighted loss is itself tail-sensitive: 1% of
metaorders carry 50% of Σ w y², because b has no jump term. Settled by the user's C1 rule (amendment 5.32): no
candidate loss met all three criteria, so the floored loss stays primary and the tail is reported as a limitation.
No loss that scores the mean meets the 20% tail criterion on this data (unweighted squared error: 35%).
*Source:* `results/sim/p3_power.json`.
*Status:* **confirmed** on calibration (it motivated deviation D-2).

**F-34 · Post-completion retention is below E3's prediction at 5–30 min in the full sample, but the gap is
consistent with the master's own later trading.** Weighted retention R(5 min) = 0.70 (SE 0.09) and R(30 min) =
0.59 (SE 0.15), against E3's 0.92–0.93. Where the master does not trade again within the horizon: 0.81 and 0.95.
In the conditional response regression (amendment 5.32 C4), with the master's own later flow set to 0, the
adjusted retention is 0.96 (SE 0.17) and 0.91 (SE 0.29). The June–August MDE of the difference from E3 is 0.44
and 0.76, so the comparison is not powered for the 0.15 threshold. Re-trading after completion is mostly opposite
or mixed in direction. E3 has no slow-decay component.
*Source:* `p3_power.json` (`power_decay`, `prefreeze_checks.C4_decay_regression`). *Status:* **tentative**
(calibration only, observational; tested on the holdout under the 5.32 C4 rule).

**F-35 · The noise-weighted E2 amplitude on HL is well below 1, and rises with pre-start drift.** 0.39 (SE 0.11)
overall; 0.34 (SE 0.10) in aggressive-dominant metaorders (taker share ≥ 0.8); 0.29 / 0.34 / 0.52 by 30-min
pre-start drift tercile. In the institutional-regime stratum: 0.70 (SE 0.20). Native TWAPs scored against their
intended size give the same picture (F-39), so survivorship does not explain the low amplitude.
*Source:* `p3_power.json` (`amplitude_diagnostics`, `representativeness`, `twap_intent`). *Status:* **tentative.**
It is descriptive, not causal.

**F-36 · HL metaorders are much smaller than the simulator's target orders.** Median Q / V_D 3.9 × 10⁻⁶ against
2.1 × 10⁻⁴ for the Bybit benchmark (5 / 20 / 50 BTC over 300 s); median participation 0.26% against 7.9%. 31% of
HL metaorders lie inside the benchmark's joint range. The institutional-regime stratum holds 5,962 metaorders
from 314 masters (Kish n_eff 758). Its amplitude MDE for June–August is 0.52, so Pillar 3 cannot validate the
amplitude for the simulator's regime (under the amplitude MMI of 0.25, accepted provisionally by the user on
2026-12-10). In bp of execution cost for the benchmark orders, 0.25 is about 0.43 / 0.85 / 1.35 bp (5 / 20 /
50 BTC), and the stratum's MDE is about 0.89 / 1.77 / 2.80 bp (`p3_amp_mmi_bp.json` v2, with the env's frozen
causal σ_D / V_D; v1 gave 0.42 / 0.85 / 1.34 and 0.88 / 1.76 / 2.79).
*Source:* `scripts/sim/p3_bybit_benchmark.py`, `p3_power.json` (`representativeness`),
`results/sim/p3_amp_mmi_bp.json`. *Status:* **confirmed** (calibration power).

**F-37 · The last trade is the best arrival-price estimate, with a small directional bias.** Address-level: D2
pooled +0.019 bp (SE 0.005); largest one-way group +0.038 bp. Its RMSE is 0.31 bp, the lowest of four estimators.
On the master-level analysis population: pooled +0.037 bp (SE 0.009), with 2 × 2 cells from −0.027 to +0.072 bp.
*Source:* `results/sim/hl_arrival_bias.json`, `p3_power.json` (`arrival_D2bc_primary`). *Status:* **confirmed** (deviation D-1).

**F-38 · Hyperliquid liquidations in the mirror are all taker fills.** 141,576 liquidation trades (1.06% of taker
BTC volume); 95,755 events; 1,655 cascade clusters (60 s); no backstop transfer is identifiable.
*Source:* `p3_power.json` (`liquidations`). *Status:* **confirmed** (April–May).

**F-39 · Native TWAPs: half are not completed, and including them barely moves the amplitude.** BTC TWAPs filled
in April–May, with intent from `twapHistory` (vaults and market makers excluded):
- 5,374 completed: E2 amplitude 0.28 (SE 0.11);
- 5,266 terminated or failed, median fill ratio 0.20: 0.36 (SE 0.22), with the unfilled part charged its
  opportunity cost at the planned end (Perold 1988);
- the two pooled (10,640 TWAPs, 1,229 masters): 0.31 (SE 0.09).

4,536 TWAPs (64 masters) have no intent record: 97 accounts hit the API's 2,000-record limit before reaching
April. The TWAP D2 arrival bias is small pooled (+0.007 bp, SE 0.004); its 2 × 2 cells run from −0.034 to +0.053 bp.
All BTC TWAP fills are taker fills. The TWAP amplitude shows no rise with pre-start drift (0.28 / 0.36 / 0.24 by
tercile), unlike hidden metaorders. Only 9% of TWAPs fall inside the institutional bounds; there the amplitude is
0.22 (SE 0.21).
*Source:* `p3_power.json` (`twap_intent`, `prefreeze_checks.C5_twap`). *Status:* **confirmed** (April–May;
descriptive).

**F-40 · P-1 cannot discriminate E3 from SQ-cal at the effect E3 could produce.** Under V2 the two models' predictions
are very close (rms of √w Δŷ 0.075; mean absolute difference 0.06 bp). If either were the true mean, P-1's expected
d would be 0.0056 (institutional stratum 0.013), against MDEs of 0.017 and 0.040: about 15% power. P-1 reaches its
MDE only if the true state effect is about twice E3's adjustment.
*Source:* `p3_power.json` (`prefreeze_checks.C1_loss`, `C3_NE`). *Status:* **confirmed** (calibration power).

**F-41 · Three masters carry 73% of the primary weight.** The largest cluster (2 masters, 16,413 metaorders) has
44.8% of Σw and the second (1 master, 5,798) 28.2%. The Kish effective number of clusters by weight is 3.6 of
3,447. Without the largest cluster, P-1 stays near 0 (+0.007, SE 0.007), and E2 vs E0 falls from +0.140 to +0.087
(SE 0.051). The clusters are genuine: within-cluster counterparty trades are 0.19% of volume, and the largest is two
very active masters joined by one weak link.
*Source:* `p3_power.json` (`prefreeze_checks.C2_clusters`). *Status:* **confirmed** (April–May); its handling is
open for the user (amendment 5.32 C2).

**F-42 · NE's large MDE is noise, not a bug.** NE's bucket means (−0.79 to +1.39 bp, two-way SEs 0.34–1.34 bp) are
far from E3's predictions (median 0.14 bp). The spread of a squared-loss differential scales with the prediction gap:
NE's gap from E3 is 5.1 × P-1's, and the spread of d is 6.0 ×. No bucket is sparse and no fallback is used.
*Source:* `p3_power.json` (`prefreeze_checks.C3_NE`). *Status:* **confirmed.**

**F-43 · Without an amplitude refit, an impact model beats zero impact only if its fitted amplitude exceeds 0.5.**
For prediction x and truth a·x, the gain over E0 is (2a − 1) mean(w x²). On April–May, E2, E3, P-weak and P-strong
(a = 0.29–0.43) lose to E0 at their published scale; SQ-pub (a ≈ 0.6) does slightly better than E0; AL-pub
(a ≈ 0.02) loses badly. With the refit, every model beats E0 (z ≈ 2.5). "E2 does not beat zero" referred to the
unweighted bps² loss.
*Source:* `p3_power.json` (`prefreeze_checks.C6_E0`). *Status:* **confirmed** (April–May).

**F-44 · The HL amplitude depends on whose metaorders carry the weight.** The refit amplitude (E2 units) is 0.39 under
the noise weights (3.6 effective clusters), 0.28 without its five largest masters, 0.70 in the institutional
regime under the noise weights (one account holds 82%; cluster-jackknife SE 0.34), −0.10 (two-way SE 0.23; 95% CI
[−0.55, 0.36]) account-balanced within the institutional regime (310 effective clusters), and −0.96 (two-way SE 0.46)
account-balanced over all accounts.
*Source:* `results/sim/p3_estimand.json`, `results/sim/p3_estimand_sizes.json`. *Status:* **confirmed** (April–May;
descriptive). With the v2 institutional flag (benchmark with the env's frozen V_D; F-50), the account-balanced
institutional value is −0.13 (reported 95% CI [−0.61, 0.36]) and the noise-weighted institutional value 0.70.

**F-45 · Account-balancing over all accounts changes the population, not only the weights.** Weighted median 0.026
BTC over 23 minutes; 61% of the weight on masters with at most three metaorders; 4% institutional; negative refit
amplitude. Within the institutional regime it gives a median of 4.7 BTC over 6.2 minutes and Q / V_D 1.7 × 10⁻⁴,
close to the 20-BTC benchmark (2.1 × 10⁻⁴), with 310 effective clusters and jackknife / bootstrap CI widths within
2%.
*Source:* `p3_estimand_sizes.json`, `p3_estimand.json`. *Status:* **confirmed** (April–May).

**F-46 · The primary E2-vs-E0 comparison cannot reach 80% power under any candidate estimand.** Projected power at
the pre-specified effect over June–August: 40% (noise-weighted), 0% (account-balanced), 0.4% (account-balanced
institutional; the frozen refit is negative), 18% (noise-weighted institutional). By the user's rule this comparison
is descriptive only. (The user's third review makes amplitude transfer the primary question instead; F-52.)
*Source:* `p3_estimand.json` (`C2_power`). *Status:* **confirmed** (calibration power).

**F-47 · P-1's economic margin is about 9–10 × the largest difference E3 and SQ-cal can produce.** m = 0.0625 S2 (a
cost error of 25% of E2's prediction; 0.43 / 0.85 / 1.35 bp for 5 / 20 / 50 BTC over 300 s) against an attainable
|d| of 0.0085 (institutional, account-balanced) or 0.0056 (noise-weighted). Equivalence at m is expected and says
nothing about structure. Under the institutional account-balanced estimand its power is 22% (95% CI rule); 10%
with the v2 institutional flag, whose projected SE is slightly larger (0.037 vs 0.035).
*Source:* `p3_estimand.json` (`C3_P1`). *Status:* **confirmed** (calibration power).

**F-48 · For all-taker schedules on Bybit, fees dominate cost and impact comes second.** FIT-a medians, bp: E2
impact 1.70 / 3.41 / 5.38 for 5 / 20 / 50 BTC (any schedule); mechanical slippage 0.22 / 1.25 / 3.25 for an
immediate sweep (p90 1.09 / 4.60 / 11.57) and below 0.1 when sliced over 5 or 30 minutes; half-spread 0.006; taker
fee 5.5. Total over 5 minutes 7.2 / 8.9 / 11.0. The amplitude MMI (0.25) is about 6–12% of total cost.
*Source:* `results/sim/p3_magnitude.json`. *Status:* **confirmed** (FIT-a; replay without depletion between child
orders).

**F-49 · Talos's published BTC example is about 0.7 × E2.** For USD 1 million over one hour, Talos gives a liquidity
cost (spread + impact) of 1.8 bp (total 4.4 bp with time risk). The same order on Bybit (11.65 BTC, 0.30% of
hourly volume) costs 2.60 bp under E2, 2.41 bp under E3 and 0.86 bp under E2×0.33.
*Source:* `p3_magnitude.json` (`talos_usd1m_1h`); Talos's "Before the First Fill" page (references.md). *Status:*
**tentative** (qualitative; one pre-trade model example across many venues, not a measurement). Talos's figure
includes spread and impact with liquidity from a consolidated view of more than 50 venues (rechecked 2026-12-10), so
the ratio is a plausibility comparison, not a comparable amplitude estimate (user, third review).

**F-50 · The earlier positive HL amplitudes rest on one coordinated cluster; account balancing drives the change.**
From (i) 0.39 to (iii) −0.13 (v2 institutional flag), the Shapley split is account balancing −1.09 and the
institutional filter +0.57 (balance first: −1.35 then +0.83; filter first: +0.31 then −0.83). One cluster holds 42%
of λ's weight under (i) (λ 0.34 without it) and 75% under (i)-institutional (0.70; 0.36 without it). Under (iii)
the largest holds 1.4%. Two masters hold 78% of (iii)'s rows. The v2 flag (benchmark with the env's frozen V_D)
removes 19 metaorders and adds 1 (5,944, 313 masters, 311 clusters).
*Source:* `results/sim/p3_amp_transfer.json` (`decomposition`, `inst_v2_report`). *Status:* **confirmed**
(April–May).

**F-51 · Within (iii), λ stays below 1 for aggressive executions in middle-drift conditions; the negative overall
value comes partly from mixed taker share and contrarian timing.** λ: aggressive-dominant (taker share ≥ 0.8, 85% of
λ's weight) +0.09, CI [−0.33, 0.52]; mixed −1.37, CI [−3.20, 0.46]; drift terciles −0.59 / +0.06 / +0.13; reference
cell (aggressive × middle drift) +0.26, CI [−0.28, 0.81]; aggressive × with-trade drift +0.54. No difference
between strata is significant (aggressive − rest +1.47, CI [−0.40, 3.33]; drift tercile 3 − 1 +0.72, CI [−0.46,
1.91]). Selection on the price path is consistent with the rise by drift.
*Source:* `p3_amp_transfer.json` (`diagnostics_within_iii`). *Status:* **confirmed** (April–May; descriptive, not
causal).

**F-52 · Amplitude transfer (H₁: λ ≥ 1) is testable on June–August; the lower thresholds are not.** Projected SE
0.216 (two-way CV3, three months; the simple √(60/92) scaling gives 0.194). Power to reject H₁, analytic / the
conservative pigeonhole Monte Carlo of the actual procedure (bias-centred): 99.6% / 97.6% at λ = 0, 96% / 85% at
0.2, 87% / 64% at 0.33, 63% / 31% at 0.5. For H₀.₅: 63% / 31% at λ = 0; for H₀.₃₃: 32% / 8%. The interval's upper
bound misses the truth in 0.2% of resamples (conservative), the lower bound in 3.9% (anti-conservative). Day-block
resampling understates the variance (SD 0.12, against a projected SE of 0.19–0.22): re-balancing gives each master
the same total weight, so a day drawn twice adds nothing. It is not a valid power model here. The pigeonhole is
pessimistic (SD 0.25); in the reference cell its miss asymmetry reverses (upper 1.2%, lower 0.3%).
*Source:* `p3_amp_transfer.json` (`power_analytic`, `power_monte_carlo`, `projection_June_August`). *Status:*
**confirmed** (calibration power).

**F-53 · λ under (iii) depends on the share of one-day masters, so it depends on the window's length.** 178 of
313 masters trade on one April–May day only; they hold 57% of the weight and have λ = −0.49 (CI [−1.34, 0.34]),
against +0.34 (CI [0.03, 0.66]) for multi-day masters (difference −0.83, CI [−1.69, 0.03]). A 92-day window will hold
fewer one-day masters, so λ_JA can rise with no change in behaviour. Found by the independent review; reported, not
corrected. (Direction corrected by F-54: on April–May, longer windows gave lower values.)
*Source:* `p3_amp_transfer.json` (`window_composition`). *Status:* **confirmed** (April–May).

**F-54 · Estimand (iii) depends on the window's length; master-day balancing depends on it less.** Over every
window of L consecutive April–May days, the mean λ under (iii) is 0.18 (10 days), 0.15 (30) and −0.13 (all 60).
The one-day masters' share of λ's weight stays at 56–57% from 30 days on, because new occasional masters keep
arriving (190 masters at 30 days, 313 at 60). Under master-day balancing (each master × active day gets equal
weight) the means are 0.22, 0.23 and 0.13. Full-sample λ_md = 0.13, CI [−0.27, 0.53], SE 0.20 (vs 0.24), but
with 43 effective clusters by estimand weight (vs 309) and a largest master at 5.9% of the weight.
*Source:* `results/sim/p3_window_check.json`. *Status:* **confirmed** (April–May; descriptive).

**F-55 · On Bybit's calibration data the E2-form amplitude depends on the aggregation level.** F2's frozen SQ-cal
fits (FIT-a) give Y = 1.40 (R-raw) / 1.43 (R-ctl) for 5-minute aggregate flow (E2's own calibration) but
0.40–0.76 for single aggressive bursts across horizons, and 0.60 / 0.51 at 300 s. Relative to E2, the burst
response at 300 s is 0.43 × (R-raw) / 0.36 × (R-ctl). Neither level is a causal coefficient (prereg §1).
*Source:* `results/sim/f2_frozen.json` (`cells`). *Status:* **confirmed** (calibration data; read for 5.37).

**F-56 · June–August: E2's amplitude transfer is rejected under the primary estimand (rule R1), but not under
window-invariant weighting.**
- Under (iii) (6,937 metaorders, 440 masters, 92 days): λ = 0.310, reported 95% CI [−0.224, 0.877]. The result is
  reliable and robust to leaving out the largest clusters.
- H₁ (λ ≥ 1) is rejected. H₀.₅ and H₀.₃₃ are not, and L > 0 is not shown. HL institutional metaorders are more
  consistent with amplitudes of 0.5, 0.33 or 0 than with E2's.
- Reference cell: U_ref = 0.817; D_ref [−0.69, 1.00]. Rule **R1**: a scalar amplitude candidate for A5, with
  k_R1 = 0.364 (≤ U_ref, so no conflict).
- Master-day sensitivity: λ 0.633, CI [0.270, 1.008]. H₁ is not rejected there. Frozen wording: "not robust to
  window-invariant weighting".
- Multi-day masters: λ 0.227, CI [−0.24, 0.70].
- *Source:* `results/sim/p3_holdout.json`; `docs/p3_holdout_results.md`. *Status:* **confirmed** (the
  pre-registered holdout; one venue).

**F-57 · HL realised costs depend on pre-start drift.**
- June–August, (iii): λ is −0.49 for metaorders started against the 30-min drift and +0.89 for those started with
  it.
- The difference is 1.38, CI [0.17, 2.58]; on April–May it was 0.72, CI [−0.46, 1.91]. The reference cell (middle
  drift, aggressive) gives 0.43.
- This fits exogenous drift and selection in realised costs. It is a further reason why HL's λ is not a causal
  level and does not support a universal scalar.
- *Source:* `results/sim/p3_holdout.json` (`strata`). *Status:* **confirmed** (descriptive, as pre-registered).

**F-58 · λ under (iii) moved between windows and months; April–May's window-length decline did not recur.**
- λ was −0.125 on April–May and +0.310 on June–August; the intervals overlap.
- By month: June 0.54, July −0.29, August 0.23.
- On June–August, mean λ over sub-windows is 0.30 at 10 days, 0.17–0.22 at 20–60 days and 0.31 at 92. Master-day
  balancing gives 0.72 → 0.63.
- The one-day masters' share of λ's weight is 0.54–0.66, as on April–May.
- *Source:* `results/sim/p3_holdout.json` (`composition`). *Status:* **confirmed**.

## A4 (2026-12-13; full reading in `docs/a4_results.md`)

**F-59 · The simulator's fills agree with hftbacktest in the primary comparison.**
- The largest difference in cost is −0.033 bp [−0.075, −0.007] (CONST3, 5 BTC, 0 ms); the threshold is 0.10 bp.
- Material differences appear with the most pessimistic queue (our maker share is up to 2.1 points higher), with orders sent
  with their true 100 ms delay (2.3 to 3.2 points lower), and for 20 BTC market orders priced beyond the visible book.
- *Source:* `results/sim/a4_p1.json`. *Status:* **confirmed** (FIT-a, calibration data).

**F-60 · E2 does not beat the fitted benchmarks on Bybit V1. It has the right size for large 5-minute flows and is about
three times too strong for large bursts (net taker flow in 100 ms).**
- Realised / predicted: 1.00 for the largest 5-minute flows, 0.65 for all 1-minute flows, 0.35 for the largest bursts after
  300 s (R-raw).
- Flows grow faster with size than the square root and bursts more slowly, so no single exponent fixes both.
- *Source:* `results/sim/a4_p2_score.json.gz`, `a4_p2_weakness.json`. *Status:* **confirmed**.

**F-61 · During a Hyperliquid metaorder the price moves late; E2 and E3 expect it early.**
- At half the executed quantity the move is 0.05 of E2's final value (E2: 0.79); at completion 1.03 [0.27, 1.79].
- Mean deviation −0.62 [−0.95, −0.30] under (iii): a demonstrated weakness. Estimand (i): inconclusive.
- Runs end at a pause or a change of side, so the end point may follow the price. This is not shown to be impact.
- *Source:* `results/sim/a4_p3_part2.json` (`J_trajectory_D1_HL_T`). *Status:* **confirmed** as a description; its cause is
  open.

**F-62 · No slow decay or extra dispersion was found on Hyperliquid; cost intervals are calibrated overall.**
- Adjusted retention 0.99 [0.81, 1.17] at 5 minutes and 1.06 [0.74, 1.39] at 30 (all 60,653 metaorders). Only differences above 0.44 and 0.76 were
  detectable.
- E2's 80% intervals cover 0.812 [0.776, 0.847] under (iii), but 0.727 [0.667, 0.787] at low and 0.894 [0.849, 0.937] at high
  participation.
- *Source:* `results/sim/a4_p3_part2.json`. *Status:* **tentative** for decay (low power); **confirmed** for overall coverage.

**F-63 · Hyperliquid's amplitude depends on how fills are grouped into metaorders.**
- Grouped by orders, λ is 0.31 to 0.45; grouped by fills, 0.53 to 0.57 (estimand (iii)). All upper ends are below 1. The
  fill-based intervals also exclude 0.364.
- *Source:* `results/sim/a4_p3_part2.json` (`L_grid_and_exclusions`). *Status:* **confirmed**.

**F-64 · The simulator's refill after a burst is wrong in both directions.**
- Over all bursts the Bybit book refills above its earlier level (1.19 after 5 s; model 1.00).
- After the largest bursts it stays thin (0.65 after 5 s; gap −0.35 [−0.41, −0.27]; −0.24 adjusted), while at 0.1 s the model is
  too thin (0.29 against 0.61).
- *Source:* `results/sim/a4_p2c.json`. *Status:* **tentative** (descriptive; events meet a book that is already thin).

**F-65 · The simulator's depth beyond the visible book is too low when that book is thin and too high when it is thick.**
- Real / modelled depth within 2 bp: 1.24 (bid) and 1.25 (ask) overall, about 3.5 in the thinnest third and 0.87 in the thickest.
  Within 1 bp: 0.91 and 0.92 overall, about 1.5 and 0.80.
- *Source:* `results/sim/a4_p2e.json`. *Status:* **confirmed**.

**F-66 · Only one strategy ranking depends on the impact model: R4 against CONST3.**
- R4 is cheaper in E0, E2, the pressure variants and E2 × 0.33, and dearer in E3. E2's amplitude (× 1 or × 0.33) changes no
  ranking among the 24 comparisons.
- *Source:* `results/sim/a4_d2.json`. *Status:* **confirmed** (self-injection: it does not say which model is right).

**F-67 · The simulated TWAPs' maker share matches Talos's level only because of one simulator rule.**
- 0.92 with the crossing rule and 0.75 without it, at 5–10% participation (Talos: 0.88). The fall with participation has the
  published sign in both.
- *Source:* `results/sim/a4_p4_twapstats.json`. *Status:* **confirmed**.

**F-68 · On Hyperliquid, a reduced E2 predicts costs better than no impact in 9 of 12 groupings, but not in the primary one.**
- The models are E2 times the April–May amplitude of each grouping. That amplitude is negative in three groupings, the primary
  one included (−0.125; θ = −0.19 [−0.44, 0.07]), and 0.14 to 0.66 in the other nine (θ +0.17 to +0.41, all significant). In one
  of the three (60 minutes, 10 orders) the reduced model is significantly worse than no impact (−0.13 [−0.27, −0.00]).
- The groupings reuse the same fills, so they are not independent confirmations.
- *Source:* `results/sim/a4_p3_part2.json` (`L_grid_and_exclusions`, `rule_5_10`). *Status:* **confirmed** as a sensitivity
  result; the frozen primary result stands.

**F-69 · The rejection of E2's full amplitude also depends on the arrival price.**
- With the book mid as arrival price λ is 0.45 [−0.12, 1.08] under (iii). The other two variants keep the upper end below 1.
- *Source:* `results/sim/a4_p3_part2.json` (`M_arrival_variants`). *Status:* **confirmed**.

**F-70 · Our own trading mainly changes the agent's return, volatility and flow features; book features only briefly (O2).**
- Descriptive, 2 FIT-a windows, 2 probes of 20 BTC, E2 and E3 at full amplitude (`results/sim/a4_d2t_o2.json`). A step counts if
  the feature would differ by more than 0.1 in its normalised units had it followed the impacted book and our trades.
- Worst cases: 60-s volatility 91% of steps, 1-minute taker ratio 50%, 5-s return 19%, 5-s flow 8%, 1-s return 5%. Level sizes,
  imbalance and microprice about 1%, with large spikes for about a second.
- It says what the simulator's observations do, not whether they are realistic.
- *Source:* `results/sim/a4_d2t_o2.json`. *Status:* **confirmed** for these two windows only.

**F-71 · E3 raises passive fills above the no-impact level (D2, V1).**
- Passive share at 5 minutes and 5 BTC, E0 / E2 × 0.33 / E2 / E3: TWAP 0.707 / 0.693 / 0.689 / 0.780; CONST3 0.946 / 0.943 /
  0.942 / 0.980; R4 0.980 / 0.976 / 0.975 / 0.993.
- A weaker impact does not explain it. In the code only E3's temporary part can move the book back onto our resting order.
  The audit saw the same on FIT days (§6.4). The size of the effect has never been checked against data.
- Hypothesis, not tested: this is why R4 and CONST3 swap places in E3 (`docs/a5_protocol.md`, M3).
- *Source:* `results/sim/a4_d2.json` (`strategy_stats`, `passive_share`). *Status:* **confirmed** (the shares); the cause of the swap
  is open.

**F-72 · E2 × 0.364 is not confirmed as the central impact amplitude (A5-C, sealed data, scored once).**
- Bybit V2: no slope weakness in 32 powered burst buckets at 300 s, on both targets (passed). Hyperliquid, 2025-12-16 to
  2026-03-31: λ = 0.304 [−0.094, 0.695] against a limit of 0.682 (**not passed**). Both were required.
- The miss is narrow. Two of the three interval methods give 0.680 and 0.678; the frozen rule takes the largest. The chance of passing
  was put at about 1 in 5 to 1 in 2 beforehand, even for a correct candidate.
- 69.5% of taker volume has a mapped account (target 90%). The effect on λ is unknown.
- *Source:* `docs/a5c_results.md`, `results/sim/a5c_p2.json.gz`, `results/sim/a5c_hl.json`. *Status:* **confirmed** (the test result).

**F-73 · Two sealed data sets also speak against E2 at full amplitude.**
- Bybit V2 bursts at 300 s: slope weaknesses in 21 (R-raw) and 20 (R-ctl) of 51 powered buckets, as on V1 (25 and 24 of 49).
- Hyperliquid reserved window: the interval of λ excludes 1, under the primary estimand and with master-day weighting
  (0.325 [−0.164, 0.805]).
- For 5-minute aggregate flow on V2 (R-raw), E2 still fits the largest size bucket (15.15 bp predicted, 14.64 realised) and predicts
  too much over all sizes (7.34 against 5.76). E2 × 0.364 predicts 5.51 and 2.67.
- *Source:* as F-72. *Status:* **confirmed**. It says that E2 is too large for bursts and metaorders, not which amplitude is right.
