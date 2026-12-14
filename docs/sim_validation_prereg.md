# Simulator validation: pre-registration (Part A, A1)

**Status: DRAFT v0.2, for the user's review. No validation run may start before the user approves this document.**
After approval, changes are allowed only as dated amendments (§14), committed before the data they concern are read.

**Changes from v0.1, after the user's comments:**
- the validation periods are now post-calibration, forward in time (§2), with 2024 kept as an optional
  cross-regime check;
- both targets are described as empirical consistency, not bounds (§1), and there is an explicit
  no-double-counting rule;
- published models are scored with original **and** recalibrated parameters, with a decomposition (§3);
- the bias rule's AND/OR is defined, and a weakness needs both statistical and economic significance (§11);
- interval width is scored (§9);
- prediction intervals for deterministic models are defined (§9);
- thresholds come from a power analysis (§10);
- empirical claims are made on independent data only (§4, §5);
- Hyperliquid is a priority (§6).

Hard rules that apply here (CLAUDE.md):
- val, test and the tune confirmation untouched;
- FIT-b contaminated for claims;
- fitted parameters frozen;
- no simulator change motivated by strategy performance;
- no invented numbers;
- claims are worded "more consistent with independent evidence";
- exogenous drift is never counted as our own impact.

Abbreviations: **IA** = `docs/IMPACT_AUDIT.md`; **F-nn** = `docs/findings.md`; **bps** = basis points of the
reference mid.

---

## 0. Decisions this draft asks the user to make

| # | Decision | Proposal |
|---|---|---|
| D1 | Validation periods | **V1** = 13 blocks (91 evaluation days) from 2025-08-21..2026-02-28. **V2** = 12 blocks (84 evaluation days) from 2026-03-01..08-31, reserved for the A5 confirmation. 2026-09-01 onward is left untouched. Selection in §2. |
| D2 | 2024 | Kept as an optional cross-regime check (**V-2024**, already on disk), reported separately. It cannot support or block the headline claim. |
| D3 | Parameters | Frozen as fitted in T20 (`results/t20_impact_calib.json`, FIT-a). No refit. |
| D4 | Thresholds | §11, sized by the power analysis in §10 |
| D5 | Multiplicity | Holm within each pillar × metric family. Every comparison reported. |
| D6 | Pillar 1 | Deterministic mechanics on FIT-a. Empirical claims (fill rates, refill, execution accuracy) on V1 / P3 only. |
| D7 | Downloads (needed for D1) | About 38.8 GB of Bybit ob200 archives (200 days; each deleted after processing), trades for the same days via the `bybit-btcusdt-trades-packed` workflow, and liquidations from CryptoHFTData. **A pilot of one day comes first.** |

---

## 1. Estimands and the no-double-counting rule

**Target claim (docs/plan.md):** across held-out Bybit market events and real Hyperliquid metaorders, our impact
model predicts realised responses and costs better than zero-impact replay, published square-root models and a
naive empirical baseline, with calibrated uncertainty.

**Historical Bybit data contain no metaorders of ours.** What can be measured is the price response to *market*
flow, which mixes any causal effect of the trades with information, momentum and other traders' reactions (F-10).
Two targets are scored:

- **R-raw:** the realised signed mid move after the flow.
- **R-ctl:** the realised move minus the part predicted by pressure that existed before the flow, i.e. book
  imbalance and the signed flow in the previous 5 s and 60 s.
  - The pressure model is linear, fitted on the calibration period only, frozen at F2, then applied unchanged.

**Neither target is a bound on the true causal impact:**
- R-ctl can still contain unobserved information effects;
- R-raw can be smaller than the causal effect where other flow offsets it.

**Agreement with either target is reported as empirical consistency with that target, never as proof of causal
accuracy.** A model "agrees" with a bucket when its predicted bucket mean lies within the bucket's 95% CI for that
target. The two targets are reported side by side, and a skill claim (§11) needs both.

**No double counting:**
1. **Pillar 2 compares; it never adds.** A model's prediction for a historical flow is compared with the realised
   move. The realised move is never replayed with predicted impact added on top.
2. **Simulator evaluations** (Pillar 4, e.g. simulated TWAP) replay historical prices, which already contain the
   market's own responses to its own flow. Synthetic impact is applied only to **our counterfactual fills**, the
   flow that is not in the history. Historical moves are never relabelled as our impact.
3. **Pillar 3:** realised metaorder cost is observed. A model's predicted cost is its impact cost plus the spread
   and fees computed from the book at the time. No model is given the realised drift during execution.
4. **Scripts assert 1–3.** The code paths that score predictions take no replay-with-impact input.

---

## 2. Data periods

- **Calibration (fitting):** FIT = train days 2025-02-01..05-31 (FIT-a Feb–Apr, FIT-b May). 2025-01 supplies only
  the causal σ_D / V_D history. FIT-b may be used for fitting and for building prediction intervals (§9), never
  for claims.
- **Off limits for Part A:** val (2025-07-16..08-02), test (2025-08-03..08-20) and tune (2025-06-01..07-15). They are
  preserved for the agent project, and the scripts assert that they are never read.

**Validation: forward in time.** Bybit's daily order-book archive continues after our data, reachable from the
server. Since 2025-08-21 it publishes **200 levels** (`ob200`); before that it published 500 levels (`ob500`).
- Days 2025-08-21..2026-12-06: 471 of 473 are available (2025-12-23 and 2026-02-06 are missing).
- Average archive: 197 MB per day; 92.8 GB in total (HEAD requests, `results/sim/a1_ob200_sizes.txt`).
- **We do not download all of it.**

**Selection rule** (`scripts/sim/a1_select_blocks.py`, seed 20261208; output `results/sim/a1_blocks.json`):
- **Blocks:** 8 consecutive days. Day 1 is history only (it feeds causal σ / V); days 2–8 are evaluation days.
  Blocks containing a missing day are dropped.
- **Activity proxy:** the block's mean archive size. It uses only file sizes, no prices and no outcomes.
- **Sampling:** within each period, blocks are split into activity terciles, and 4 blocks are drawn per tercile.
  The period's single most active block is always included (stress coverage).
- **Causal σ / V with one history day:** evaluation day 2 uses 1 prior day, day 3 uses 2, and days 4–8 use 3. This
  is the frozen T20 definition (up to 3 days within 7). Calibration days mostly had 3; this is disclosed.

| Period | Window | Blocks available | Tercile cuts (MB / day) | Selected | Downloaded days | Evaluation days | Archive GB |
|---|---|---|---|---|---|---|---|
| **V1** (A4) | 2025-08-21..2026-02-28 | 22 | 171.6 / 215.7 | 4 + 4 + 4 + stress block 2026-01-28..02-04 | 104 | **91** | 21.2 |
| **V2** (reserved for A5) | 2026-03-01..08-31 | 23 | 154.5 / 195.2 | 4 + 4 + 4 (the most active block was already drawn) | 96 | **84** | 17.6 |
| Untouched | 2026-09-01..12-06 | — | — | — | 0 | — | (20.5 not downloaded) |

- **Why these sizes:** the power analysis (§10) shows that about 75 evaluation days detect a 25% amplitude error
  at the 5-minute scale. That is the binding case. V1 has 91 and V2 has 84.
- **V-2024 (optional, D2):** untouched 2024 train days (102 days, 2024-04-22..09-29, as in v0.1). Reported as a
  cross-regime robustness check only.
- **Day inclusion** (timestamps and file presence only): the L2 archive, the trade tape and at least 95% of the
  expected 100 ms snapshots are present. Days that fail are listed, not replaced.

**What is kept from each ob200 day:**
- the top 20 levels, at 100 ms, in the env's numeric format (as now);
- **deep-book summaries:** at 1 s, cumulative depth at 1, 2, 5, 10, 25, 50 and 100 bps from the mid, plus the
  price span of the 200 levels, per side.
- The raw archive is deleted after processing.
- How far 200 levels reach is measured in the pilot; nothing is assumed.

**Liquidations:** CryptoHFTData (free; Bybit futures from 2025-06-28; hourly Parquet; Bybit publishes the
bankruptcy price, not the execution price). It is used **only as a state descriptor** (liquidation flow before an
event) and for event selection in P2. It is not a simulator input. Its completeness is not stated by the provider.

---

## 3. Models and the fair-comparison design

| Model | Definition | Parameters (frozen) |
|---|---|---|
| **E0** | No own impact | — |
| **E2** (controlled baseline) | Integrated square-root law, causal σ_D / V_D | y = 1.396 (T20, FIT-a) |
| E2 ×0.5 / ×1.5 | Amplitude brackets | — |
| E2-taker | Counts taker fills only | — |
| **E3** | E2 + bounded state multiplier + transient share 0.14, half-life 60 s | y = 1.330 / 0.900 (IA §6.1) |
| **P-weak / P-strong** | E2 + participation charge | a_bps 0.25 / 1.0, ρ_ref 0.1, β 0.5, half-life 20 s, floor 2 BTC |
| E2-noext | E2 with the sweep beyond the visible book priced at the last visible level | — |
| **SQ-pub** | Published square-root model, original specification | From F1 |
| **SQ-cal** | The same functional form, with its free parameters fitted on the calibration period | Fitted at F2 (FIT-a) |
| **AL-pub** | Almgren et al. (2005), original specification | From F1 |
| **AL-cal** | The same form, its coefficients fitted on the calibration period (exponents as published, and separately free) | Fitted at F2 |
| **NE** | Naive empirical: the mean realised response by size bucket × horizon | Fitted at F2 |

**Decomposition** (reported per bucket, with CIs; nothing is pooled into one score):
- **Calibration effect** = SQ-cal vs SQ-pub, and AL-cal vs AL-pub: the same structure with Bybit-fitted parameters.
- **Structure effect** = E2 vs AL-cal, and E2 vs NE, on the same calibration data.
  - E2 and SQ-cal share the square-root form. Their difference isolates E2's inputs (causal daily σ / V) and its
    integrated charging.
- **State-information effect** = E3 vs E2: the same data, plus the state multiplier and the transient.

**Honest limits of the comparison:**
- **In Pillar 2 (price responses):** P-weak, P-strong and E2-noext equal E2, because their extra terms are cost
  accounting and move no price. They are scored on **cost**, in Pillar 3.
- E2 and SQ-cal differ only in inputs, so a large E2–SQ-cal gap is not expected.
- **"Beating E0 alone proves nothing"** (§11).

---

## 4. Pillar 1: mechanics (hftbacktest cross-check, impact off)

- **Deterministic verification on FIT-a (D6):**
  - book walk, queue position, passive fills from the trade tape, latency, fees;
  - pre-generated order sets, with seeds fixed at F2: market orders of fixed sizes, passive orders at the touch
    held for fixed times, TWAP and CONST3 schedules; latency 0 and 100 ms;
  - hftbacktest uses its own queue models (probabilistic, with the risk-averse model as a bracket), the same fees,
    and data converted from our snapshots and tape.
- **Metrics:** per-order IS difference, maker-share difference, fill-time difference, and queue position at fill,
  by order type and size.
- **Interpretation:** a difference is a finding about **both** simulators, and is investigated.
- **Empirical claims** about fill probabilities, liquidity recovery or execution accuracy are **not** made from
  FIT-a. They need independent data:
  - P2-C (refill) on V1;
  - P3 (Hyperliquid) for parent-order execution;
  - Pillar 4 for published fill and latency evidence.

---

## 5. Pillar 2: historical responses (Bybit V1)

Event definitions are those of T18 / T20, imported from the same code (`benchmarks/t20_impact_calib.py`,
`benchmarks/t18_impact_audit.py`, `src/envs/impact_state.py`).

| Study | Unit | Horizons | Role |
|---|---|---|---|
| **P2-A** (primary) | Non-overlapping 1-min and 5-min buckets; the bucket covers intervals (s0, s0+B], state at s0, s0 ≥ 3000 | End of bucket | The scale of our parent orders |
| P2-B | Burst events: net taker flow in one 100 ms interval | Next snapshot, 1 s, 5 s, 60 s, 300 s | Shape and decay |
| P2-C | Hit-side top-5 depth relative to its pre-event level after bursts (empirical refill vs the 0.3 s depletion model) | 0.1, 0.5, 1, 2, 5 s | Liquidity recovery, on independent data |
| P2-D | P2-A / P2-B by state tercile (E3 vs E2's flat response) | As above | State dependence |
| P2-E | Deep book from ob200: depth at 1–100 bps vs the env's linear extrapolation from 20 levels | — | Liquidity beyond the visible 20 levels (F-22) |

- **Predictions:** each model predicts the response to the flow, treated as one parent order. It uses causal
  σ_D / V_D, plus the state at s0 and the transient decay for E3. No intercept or drift term is added (§1).

---

## 6. Pillar 3: real metaorders (Hyperliquid), a priority

- **This is the only pillar that scores parent-order impact and execution cost directly,** and the only one where
  P-weak, P-strong, E2-taker and E2-noext differ from E2. It is a priority.
- **A3** establishes access, volume, licence and whether address-level reconstruction (Barone & Lillo 2026, public
  code) and order-level events exist. **A3 may count and check coverage, but may not look at costs or price
  paths.**
- **If A3 says go:** an amendment, committed before any outcome is read, fixes:
  - the reconstruction parameters;
  - a chronological split (the earlier part fits SQ-cal, AL-cal, NE and the σ / V inputs; the later part is held
    out and read once);
  - the cost definition (VWAP vs arrival mid, plus the post-execution path at fixed horizons);
  - the address × day clustering;
  - the minimum detectable effects.
- **Normalised parameters** (exponent, amplitude, decay) are compared with Bybit using the same code.
- **If A3 says no-go:** Pillars 1, 2 and 4 only, with a weaker claim stated.

---

## 7. Pillar 4: published live evidence

- **Values:** each published value is transcribed at F1 with its citation (paper, table or figure, page) and its
  stated uncertainty. **No value appears in this draft.**
- **Comparisons:**

| Source | Our quantity compared |
|---|---|
| Talos TWAP statistics | Simulated TWAP maker share on V1, by participation bucket matched to Talos's buckets (fixed sizes) |
| Albers et al. 2025 (Bybit fills, latency) | Simulated passive fill rates and latency sensitivity under matched conditions, where the paper allows matching |
| Donier & Bonart 2015 | The impact exponent estimated on V1 (P2-A) |
| Zarinelli et al. 2015 | The shape of impact vs participation and duration, and decay (P2-A / P2-B; P3 if available) |
| External 1% depth (e.g. Kaiko), if citable | P2-E deep-book measure and the env's extrapolation (F-22) |

- **"Consistent"** means inside the published interval. Where none is given, it means the same sign and shape,
  stated as the weaker check.
- **Venue and period differences** are listed with every comparison.

---

## 8. Buckets (fixed at F2, from calibration data only)

| Dimension | Buckets |
|---|---|
| Size (P2-B) | Size / typical touch: < 0.1, 0.1–0.3, 0.3–1, 1–3, 3–10, > 10 (T18). Also BTC: 0.3–1, 1–3, ≥ 3 (T20). |
| Size (P2-A) | Quintiles of \|N\| / V_D on FIT-a |
| Participation | P2-A: \|N\| / G. P3 and Pillar 4: Q / market volume during execution. Buckets < 1%, 1–5%, 5–10%, 10–30%, > 30%. |
| Spread | 1 tick vs > 1 tick (> 1 tick only if powered) |
| Volatility | Terciles of `vol60`, FIT-a cuts 0.6461 / 1.2913 bps per √s (`results/t20_impact_calib.json`) |
| Depth | Terciles of `depth5m` on FIT-a |
| Horizon | P2-A: 1 min, 5 min. P2-B: next snapshot, 1 s, 5 s, 60 s, 300 s. P2-C: 0.1–5 s. |

Each dimension is reported on its own, plus size × one other dimension. There is no combined score.

---

## 9. Metrics

**Per bucket × model × target:**
1. **Bias** = mean(realised − predicted), bps.
2. **MAE and RMSE** (event level).
3. **Calibration slope:** the OLS slope of realised on predicted, with an intercept. 1 is ideal.
4. **Skill vs B:** S = 1 − MSE_model / MSE_B, for B ∈ {E0, SQ-pub, SQ-cal, AL-pub, AL-cal, NE}.
5. **Bucket-mean error.**
6. **Prediction intervals.** These are defined for deterministic mean models by split-conformal residual
   quantiles:
   - The models are fitted on FIT-a.
   - Their residuals on **FIT-b** (not used for fitting the parameters) give the empirical 10% and 90% quantiles,
     separately per volatility tercile × size bucket.
   - The interval is [prediction + q10, prediction + q90], nominal 80%. The quantiles are frozen at F2.
   - Each model gets intervals built the same way. The ensemble envelope [E2×0.5, E2×1.5] ∪ {E3} is also reported
     for bucket means.
7. **Interval quality:** coverage, **mean width**, and the **interval score** of Gneiting & Raftery (2007) for
   central 80% intervals: width + (2/α)·(distance outside), with α = 0.2.
   - The interval score is a proper scoring rule, so wide intervals cannot score well just by covering.
   - It is compared across models with day-clustered CIs.
8. **Validity range:** the buckets with no weakness (§11) in which the power condition (§10) holds.

---

## 10. Statistics and power

- **CIs:** 95% percentile bootstrap resampling **days** (P3: address × day clusters, fixed in its amendment).
  2,000 resamples, seed fixed at F2.
- **Power analysis on calibration data** (`scripts/sim/a1_power.py`, `results/sim/a1_power.json`): FIT, 100 days;
  E2 residuals; SE from per-day bucket means.

| Scale | Units per day | Days for SE ≤ 0.089 bps (80% power for a 0.25 bps bias), by size quintile 1→5 | High-volatility tercile | Slope SE at 20 / 40 / 60 / 100 days | Days to detect a 25% amplitude error (ΔMSE at 2.8 SE) |
|---|---|---|---|---|---|
| 1 min | 1,438 | 12 / 13 / 17 / 26 / 48 | 118 | 0.045 / 0.030 / 0.028 / 0.021 | 17 |
| 5 min | 286 | 141 / 163 / 264 / 368 / 760 | 2,367 | 0.071 / 0.047 / 0.043 / 0.032 | 75 |

**What this means:**
1. **A fixed 0.25 bps bias is detectable at 1 minute** in every size quintile with about 50 days. At 5 minutes it
   is **not detectable** with any feasible number of days, because day-level price noise dominates.
2. **So the bias rule (§11) is applied with a power condition.** In each bucket the minimum detectable bias
   MDB = 2.8·SE is reported.
   - A bucket where MDB exceeds the economic threshold is **inconclusive**.
   - An inconclusive bucket cannot be declared a weakness or put in the validity range.
3. **About 75 evaluation days are needed** to detect a 25% amplitude error at 5 minutes, and about 40 to pin the
   5-minute slope to ±0.1 (SE ≤ 0.051). V1 (91) and V2 (84) meet both.

- **Multiplicity (D5):** Holm within each pillar × metric family across buckets.

---

## 11. Decision rules (D4)

**"Model M predicts better than baseline B" in a bucket:**
- Holm-adjusted skill S > 0 on **both** R-raw and R-ctl (P2), or on realised cost (P3).

**Headline claim for a pillar.** The chosen model (E2, or a candidate named at F2):
- beats SQ-cal, AL-cal **and** NE in the majority of powered size buckets, with no powered bucket where it is
  significantly worse than all three;
- and its interval score is no worse than NE's, with coverage within ±5 percentage points of nominal.
- The comparison with SQ-pub / AL-pub is reported, but it cannot carry the claim alone (§3).
- Otherwise the claim is not supported, or is restricted to the validity range.

**Weakness (the only trigger for A5).** A powered bucket where **statistical AND economic significance** both
hold for at least one of the following:
- **(i) Bias.** The Holm-adjusted CI excludes 0 **AND** |bias| ≥ 0.25 bps **AND** |bias| ≥ 25% of
  |predicted bucket mean|.
  - **AND throughout.** The relative condition uses the *predicted* mean, which is never near zero for non-zero
    flow, rather than the realised mean, which can be near zero or change sign.
  - Where the predicted mean is small, the 0.25 bps floor is the binding condition. This stops tiny biases from
    counting as weaknesses.
- **(ii) Slope.** The 95% CI lies entirely outside [0.8, 1.25] **AND** the implied cost error at the bucket's
  median size is ≥ 0.25 bps.
- **(iii) Intervals.** Coverage lies outside [75%, 85%] with its CI excluding 80%, **AND** the interval score is
  significantly worse than NE's.
- **(iv) Skill.** Skill vs NE is significantly < 0 after Holm, **AND** the MSE difference corresponds to ≥ 0.25 bps
  RMSE.

**A5 rule:**
- a fix is designed on calibration data only;
- the fixed and unfixed models are scored once on **V2**;
- V1 is never re-run as fresh.

**Pillar 1 materiality:** |mean per-order IS difference| ≥ 0.10 bps with its CI excluding 0, or a maker-share
difference ≥ 2 percentage points, gets a mechanism investigation.

---

## 12. Procedure (in order; each step committed before the next)

| Step | What | Data read |
|---|---|---|
| **DL** | Pilot one day, then download and process the selected V1 / V2 days (D7). Only file integrity and timestamps are checked. | V1 / V2 files, without analysis |
| **F1** | Published specifications, parameters and evidence, with citations (`docs/sim_validation_literature.md`) | Papers |
| **F2** | On calibration data: bucket cuts, SQ-cal / AL-cal / NE fits, the pressure model, conformal quantiles (FIT-b residuals), Pillar 1 order sets, seeds. Frozen JSON; md5 recorded in an amendment. | FIT (+ Jan 2025) |
| **S** | Smoke run of every pipeline on calibration days only | FIT |
| **R** | Independent blind review of the scripts. The reviewers see no results. | — |
| **C** | Commit the scripts. They assert the day sets (V1 only; V2, tune, val and test refused). | — |
| **A4** | One run per pillar | V1 (P2, P4), FIT-a (P1), P3 held-out part, V-2024 (optional) |
| **A5** | Only for weaknesses: fix on calibration data; confirm on V2 once | FIT, then V2 |

**Compute** is measured in the pilot and in S, and reported before A4.

---

## 13. Reported regardless of outcome

- every metric × model × bucket table;
- inconclusive (underpowered) buckets;
- negative and null results;
- day-inclusion failures;
- every deviation from this document.

---

## 14. Amendments

- An amendment is a dated section appended here, committed **before** reading the data it concerns, with its
  reason.
- Expected amendments: DL pilot results, F1 values, the F2 hash, the Pillar 3 protocol (after A3), and the
  hftbacktest conversion.
- An amendment after a data read is labelled post hoc and cannot support a claim.

### Amendment 1 (2026-12-08): download pilot (DL), written before any V1 / V2 analysis

**What has been read from V1 / V2 so far:** file integrity, timestamps, and how far the 200 levels reach. No
prices, returns, flows, liquidation contents or model outputs from V1 / V2 have been examined.

1. **The new processor reproduces the old pipeline.**
   - `scripts/sim/ob_process.py` rebuilds the book with the collector's rules (`scripts/collect_l2_bybit.py`).
   - Check: on the FIT-a day 2025-02-04 (ob500 archive downloaded again; nothing fitted) it reproduces the
     existing numeric file exactly: all 9 arrays identical, 864,000 rows.
2. **How far the book reaches.** On 2025-08-21..23 the 200 levels reach a median of 2.7 bps from the mid on each
   side (5th percentile 2.3 bps). The top 20 levels reach a median of 0.6 bps (2025-08-21). For comparison, the
   500-level archive reached a median of 8.9–9.2 bps (5th percentile 7.4–7.8) on 2025-02-04.
   - **Consequence for P2-E:** depth is observed only within about 2.3 bps of the mid.
   - The 1 and 2 bps bands are used, each only at seconds where the farthest stored level lies beyond the band
     (`bid_far_bps` / `ask_far_bps` are stored for every second).
   - Bands of 5 bps and more are censored (they equal the depth of all 200 levels). They are not used as depth
     estimates.
   - So P2-E tests the env's extrapolation beyond 20 levels (about 0.6 bps) out to 2 bps only. Depth at 1% of the
     mid cannot be measured from this archive; it is left to Pillar 4 (external 1% depth), if a citable source
     exists.
3. **Coverage.**
   - Full days have about 863,300 snapshots at 100 ms (99.9% of 864,000).
   - The first ob200 day, 2025-08-21, starts at 02:14:17 UTC and has 782,930 snapshots (90.6%). It fails the 95%
     inclusion rule of §2. It is the history-only day of the first V1 block.
   - `causal_sv` requires a usable earlier day within 30 days. For 2025-08-22 the only permitted one is
     2025-08-21; earlier days are in the test split and are never read.
   - **Decided by the user (2026-12-08): use it.** 2025-08-21 is kept as a history-only day. σ_D / V_D are
     computed as on any other day, from the data available: the trade file covers the full day; the order book
     starts at 02:14:17 UTC. It is never an evaluation day. V1 keeps 91 evaluation days. This is the only
     exception to the 95% rule, and it applies to a history day only.
4. **Download routes, measured on this server.**
   - **ob200:** directly from the archive, at 1.1–1.9 MB/s per connection, using 8 parallel connections. Raw zips
     are deleted after processing, and each zip's md5 is logged.
   - **Trades:** the `bybit-btcusdt-trades-packed` GitHub workflow (run 48028256270: 200 of 200 days, no failures).
     Pulled with `gh release download` at about 7.6 MB/s (994 MB in 131 s). Every file matches the workflow's md5
     manifest.
   - **Liquidations:** CryptoHFTData hourly files, one request per 1.1 s. HTTP 404 means there is no file for that
     hour; it is recorded in `manifest.jsonl`.
5. **Liquidation files:** zstd-compressed Parquet with 13 columns:
   - times: `received_time` (ns), `event_time` (ms), `trade_time`;
   - order fields: `symbol`, `side`, `order_type`, `time_in_force`, `order_status`;
   - sizes and prices: `quantity`, `price`, `average_price`, `last_filled_quantity`, `filled_quantity`.
   The use is unchanged: a state descriptor and event selection only.
6. **Data location** (gitignored): `data/raw_simval_bybit/{l2_numeric,depth,trades,liquidations,logs}` in the
   main checkout, symlinked from the worktree. It is kept separate from the agent's data.
7. **Integrity of the full download:** Amendment 1b below.

### Amendment 1b (2026-12-08): integrity of the 200 downloaded days

Timestamps, presence and structure only (`scripts/sim/a1_integrity.py`, `results/sim/a1_integrity.json`).
- **Files:** the order book, depth bands and trades are present for 200 of 200 days. Every trade file matches the
  workflow's md5. Liquidations: all 4,800 day-hours were answered (3,925 files; 875 hours with no file).
- **Coverage:** median 99.91% of the expected 100 ms snapshots. Apart from 2025-08-21 (90.6%, history-only, used
  by the user's decision, Amendment 1), the minimum is 98.9%. **199 days pass the 95% rule.**
  - Every file starts within 1.8 s of 00:00 UTC (except 2025-08-21) and ends at 24:00. Timestamps are monotone.
  - All rows have 20 levels on both sides.
- **Gaps:** 17 days have internal gaps over 1 s (22 gaps in all). All are under 14 s, except 2026-07-30 (V2) with
  a 59.5 s gap.
  - These days are included under the §2 rule. Gaps are reported, not repaired.
  - Whether an evaluation window that overlaps a gap is used is decided at F2, before any outcome is read.
- **How far the 200 levels reach,** per day as the 5th percentile across seconds on the shallower side:
  minimum 2.15 bps, quartiles 2.87 / 3.32 / 3.88 bps, maximum 4.23 bps. The observed bands are 1 and 2 bps
  (Amendment 1, item 2).
- **Download retries:** 16 interrupted downloads across 13 days (TLS / HTTP-2 resets at the archive). All
  succeeded on a later try; each zip passed `unzip -t`, and its md5 is logged.


### Amendment 2 (2026-12-08): clarifications requested by the user before F1 / F2; no V1 / V2 data read

The user approved proceeding to F1 and F2 subject to these clarifications (message of 2026-12-08, relayed from
the parent session).

**2.1 Sign alignment (makes §11 (i) precise).** In Pillar 2 every response, prediction and residual is multiplied
by sign(N), the direction of the flow. So a bucket's predicted mean is the expected move *in the direction of the
flow*. It is ≥ 0 for every impact model and positive for non-zero flow, as §11 assumed. Bias, MAE, slope,
intervals and skill are all computed on aligned quantities.

**2.2 How E0 is scored.** E0 predicts 0 for every event, so its predicted bucket mean is 0. The relative condition
in §11 (i) would then hold for any bias at all, and its calibration slope is undefined.
- E0 is a **baseline, not a candidate**. Its role is the denominator of "skill vs E0" (§9, item 4). "Beating E0
  alone proves nothing" (§3).
- E0's metrics are reported as follows:
  - bias, with the relative condition taken against **E2's** predicted mean in the same bucket, a common
    reference scale;
  - MAE and RMSE;
  - its split-conformal intervals, built like every other model's;
  - the interval score.
- Its slope is reported as undefined.
- Weakness rules (i)–(iv) and the A5 trigger apply only to candidate models (E2, E3 and the variants of §3).
  Published and naive baselines are scored on the same metrics for comparison. For them too, the relative
  condition uses E2's predicted mean whenever their own predicted mean is below 0.25 bps.

**2.3 Expected share of inconclusive buckets** (from the power analysis on calibration data, recomputed on aligned
residuals; `scripts/sim/a1_power_buckets.py`, `results/sim/a1_power_buckets.json`):
- **Rule:** MDB = 2.8·SE_N, with day-clustered SE_N = (SD of the per-day bucket mean residual) / √N. A bucket is
  inconclusive when MDB > T = max(0.25 bps, 25% of the predicted mean).

| Horizon | Size quintiles | Volatility terciles | Size × volatility (15) | N |
|---|---|---|---|---|
| 1 min | 0 of 5 inconclusive | 0 of 3 | 1 of 15 (6.7%): smallest size × high volatility | V1 = 91 days |
| 5 min | 0 of 5 | 0 of 3 | 3 of 15 (20%): two smallest sizes × high volatility, smallest size × middle volatility | V1 = 91 days |

- V2 (84 days) gives the same shares.
- **Correction to F-26 / §10:** §10's table used residuals that were *not* sign-aligned and judged power against the
  0.25 bps floor alone. That is what made a 5-minute bias look undetectable.
  - With aligned residuals and the AND rule of §11 (i), the binding threshold is the relative condition in all but
    the smallest buckets.
  - The 5-minute size buckets then have MDB of 0.32–1.50 bps against thresholds of 0.73–4.32 bps.
  - §10's table stays as the record of the absolute-floor case.
- **P2-B horizons** (next snapshot to 300 s, burst events) use another event set. Their expected inconclusive share
  is computed the same way at F2, on FIT, and recorded in the F2 amendment before V1 is read.
- **If the observed share of inconclusive buckets in V1 exceeds the expected share by more than 10 percentage
  points,** that is reported as a deviation.

**2.4 Pooled metrics, which recover power at longer horizons** (in addition to the per-bucket analysis, not
instead of it):
- **(a) All-bucket pooled bias** per horizon and target. MDB at V1: 0.19 bps (1 min) and 0.47 bps (5 min), against
  thresholds of 1.17 and 2.21 bps.
- **(b) A 1-df size trend in bias:** the slope of bucket bias on the size-quintile index. MDB at V1 is 0.12 / 0.37
  bps per quintile step at 1 / 5 min.
- **(c) Hierarchical pooling across buckets:**
  - a random-effects model (DerSimonian–Laird) for the size buckets within each horizon × target × model;
  - it gives a pooled mean, the heterogeneity τ, and empirically-Bayes shrunken bucket biases with intervals;
  - expected MDB of the pooled mean at V1 is 0.59 / 0.54 bps (τ ≈ 0.46 / 0.37 bps on FIT). This ignores the
    correlation of bucket means within a day, so it is optimistic;
  - **in A4, all uncertainty for (a)–(c) comes from a day bootstrap of the whole procedure** (2,000 resamples).
- **How pooled results are used:**
  - A pooled weakness is a **weakness** under §11 (statistical AND economic significance, with the threshold
    computed from the pooled predicted mean).
  - Shrunken bucket estimates **describe where** a pooled weakness sits.
  - An inconclusive bucket does not become conclusive through shrinkage alone.
  - Pooled metrics enter the Holm families as one extra test per family.

**2.5 V1 with and without the forced most-active block.**
- V1 includes one block that was not randomly drawn: the stress block 2026-01-28..02-04. V2 has none.
- Every headline metric (§11 headline claim, the weakness list, interval coverage) is reported for both:
  - **V1-all**: 13 blocks, 91 evaluation days, the primary analysis;
  - **V1-random**: the 12 randomly drawn blocks, 84 evaluation days, the representative sample.
- If a headline conclusion differs between them, both are stated and the claim is restricted accordingly.

**2.6 Answers to the open questions** (from the code; no data read):
- **Trailing σ / V.** σ_D comes from the **order book**: the SD of 1-minute log mid returns, times √1440
  (`benchmarks/impact_calibrate.py`). V_D comes from the **trades**: the day's non-RPI tape volume. `causal_sv`
  combines up to 3 earlier days within 7.
  - For 2025-08-21 (Amendment 1), σ_D uses 21.8 h of mids and V_D the full day's trades.
- **Does Train exclude Tune?** No, not by definition. Tune is the last 43 days (2025-06-01..07-15) of the
  405-day Train range (README "Methodology", F-24).
  - Agent training stopped at 2025-05-31 and used Tune only as held-out days (`src/train/train_l2_system.py`,
    `--train-end 2025-05-31`, enforced to come before `--eval-start`).
  - For Part A: FIT (2025-02-01..05-31) does not overlap Tune, and Part A never reads 2025-06-01..08-20.
- **Is coverage reported by period, given the regime shift?** Yes, from now on.
  - Interval coverage, mean width and the interval score are reported per period: FIT-b (where the quantiles were
    built), V1 per block, per activity stratum, per calendar quarter (2025-Q3 / Q4 / 2026-Q1), and V2 in A5.
  - A heterogeneity test (coverage by block, day-clustered) is reported.
  - The conformal quantiles stay frozen from FIT-b. Under-coverage after the regime shift is a **finding**
    (weakness iii), not a reason to refit on V1.
  - Bias and skill are also reported per stratum and per quarter, descriptively, with no extra tests.

**2.7 Process (user instruction).** `sim-v1` is pushed after every commit. All amendments and the frozen F1 values
are committed and pushed before any V1 scoring.


### Amendment 3 (2026-12-08): F1 values frozen (before F2 and before any V1 scoring)

- `docs/sim_validation_literature.md` (F1 v1.0) and `results/sim/f1_values.json` fix the published baselines and
  the Pillar 4 references, each with a page reference.
- **AL-pub** = Almgren et al. (2005), p. 21:
  - Pillar 2 uses the permanent component γ σ_D (|N|/V_D)(Θ/V_D)^{1/4}, with γ = 0.314, which is **linear** in flow.
  - Pillar 3 uses J = I/2 + η σ_D |X/(V_D T)|^{3/5}, with η = 0.142.
  - Θ = 2.1·10⁷ BTC (adapted; sensitivity with the factor = 1).
- **SQ-pub** = Donier & Bonart (2015): Y = 0.9, δ = 1/2, on causal σ_D / V_D. This is E2's form with the published
  Bitcoin prefactor; no CI is published.
- **Pillar 4 references:**
  - the Bitcoin exponents δ ≈ 0.5 and δ′ ≈ 0.4 (no CI);
  - the Zarinelli et al. shape (log vs power; surface exponents 0.52 / 0.54) and decay to about 2/3 (shape only);
  - the Talos median maker rate: 88% at 5–10% and 69% at 10–15% participation (10–60 min TWAPs, Q1 2023; no CI).
- **Not available:**
  - Albers et al. (2025): full text not accessed. Its Pillar 4 comparison is pending; it is dropped if the text is
    not available before A4;
  - a citable 1%-depth source.
- **Barone & Lillo (2026)** values are added in an F1 addendum after A3, before the Pillar 3 amendment.

---

## 15. Known limitations

- There is no live trading (no ground truth for our own fills or our own impact).
- Pillar 2 scores responses to market flow, which agree or disagree empirically with impact models but do not
  identify causal impact.
- The ob200 archive's 200 levels reach only about 2–4 bps from the mid (Amendments 1 and 1b). Depth beyond that is not
  observed.
- Liquidation completeness is not documented by the provider.
- The V1 / V2 blocks begin with only 1 history day (§2).
- Pillar 3 depends on A3.


### Amendment 4 (2026-12-09): F2 frozen (calibration data only; before any V1 scoring)

**Frozen file:** `results/sim/f2_frozen.json`, **md5 `9358a0152bdfc93cc42fc68540fb29d3`**.
- Produced by `scripts/sim/f2_freeze.py`, from `scripts/sim/p2_extract.py` (unit extraction) and
  `scripts/sim/p2_models.py` (predictions). The same code is reused at A4; only the file paths change.
- The JSON records the md5 of every code and input file, and numpy 1.26.4. The P2-B subsample draws depend on the
  numpy version.
- Run date and time are in `results/sim/f2_run_info.json` (kept out of the frozen file so its md5 can be
  reproduced).

**Data read:** FIT 2025-02-01..05-31 (100 days; FIT-a 79, FIT-b 21) and the T20 causal σ_D / V_D (January supplies
history). Nothing from 2025-06-01 onward (asserted).

**Units:**

| Study | FIT-a units | FIT-b units | Excluded (gap rule) | Excluded (zero flow) |
|---|---|---|---|---|
| P2-A, 1 min | 113,278 | 30,112 | 12 | 4 |
| P2-A, 5 min | 22,596 | 6,005 | 6 | 0 |
| P2-B (all horizons) | 4,474,971 events (19.7M weighted) | 804,183 events | 1,095 | — |

- The 5-minute units reproduce T20's exactly (checked on 2025-02-04).

**What is frozen:**
1. **Bucket cuts:**
   - P2-A size quintiles of Q / causal V_D (FIT-a, per horizon);
   - depth5m terciles;
   - volatility terciles (item 7);
   - P2-B size / typical touch {0.1, 0.3, 1, 3, 10} (T18);
   - participation buckets.
   - All buckets are half-open [lo, hi).
2. **Fits** (FIT-a, weighted LS through the origin on sign-aligned targets, per study × horizon × target):
   - SQ-cal (Y, δ = 1/2) and SQ-cal-d (Y, δ on a grid of 0.20–1.00);
   - AL-cal (γ, published exponents) and AL-cal-a (γ, α on a grid of 0.20–1.50);
   - NE (mean per size bucket).
   - No exponent fit lies on a grid edge.
   - Check: SQ-cal on 5-minute R-raw gives Y = 1.3955, matching E2's y = 1.396.
3. **Pressure model (R-ctl): partial effect** (item 8).
4. **Split-conformal 10% / 90% quantiles** of FIT-b residuals:
   - for all 12 models × study × horizon × target × (size bucket × volatility tercile);
   - each cell needs a Kish effective n ≥ 100, with a pooled fallback;
   - no cell needed the fallback.
   - Caveat carried from IA §6.1: T20 used FIT-b for E3's sign check, so E3's FIT-b residuals are not perfectly
     out of sample.
5. **Expected share of inconclusive buckets** with F2's cuts (Amendment 2.3 rule; refinements in item 9):

| Study / horizon | Size | Volatility | Size × volatility (V1 / V2) |
|---|---|---|---|
| P2-A 1 min | 0 | 0 | 0 / 0 of 15 |
| P2-A 5 min | 0 | 0 | 1 / 1 of 15 |
| P2-B next snapshot, 1 s, 5 s, 60 s | 0 | 0 | 0 / 0 of 18 |
| P2-B 300 s | 0 | 0 | 1 / 2 of 18 |

   - **These shares replace Amendment 2.3's table** as the reference for the 10-percentage-point deviation rule.
     Amendment 2.3 used the superseded volatility cuts, and gave 1 / 15 and 3 / 15 for P2-A.
6. **Pillar 1:**
   - 316 starts (4 per FIT-a day, within each day's snapshot range, seed 20261210);
   - market orders of {0.5, 2, 5, 10, 20} BTC;
   - passive orders at the touch, {1, 5} BTC, held {10, 60, 300} s;
   - TWAP and CONST3 parents of {5, 20, 50} BTC over the env's 3,000-tick episode;
   - latency of 0 and 100 ms; impact off.
   - **Seeds:** bootstrap 20261209 (2,000 resamples); P2-B subsample = the day's YYYYMMDD.
7. **Deviation: volatility cuts.**
   - §8 quoted 0.6461 / 1.2913 bps per √s. These are the **unweighted terciles of T20's burst events**. They match
     neither the P2-A units (FIT-a terciles 0.336 / 0.634 at 5 min) nor the weighted P2-B events (0.520 / 1.023).
   - With them, 1,082 / 102 / 6 FIT-b units would fall in the low / middle / high tercile of the smallest 5-minute
     size bucket.
   - F2 uses each study's own FIT-a terciles (P2-A per horizon; P2-B weighted).
   - **Found at F2, before any V1 data were read.**
8. **Deviation: definition of the pressure control (from the independent review).**
   - As first coded, the regression of the move on prior imbalance and flow omitted the unit's own flow. Because
     order flow is persistent, the coefficients absorbed part of the impact of predictable flow.
   - Frozen definition: the unaligned move is regressed on [1, imbalance, f5 / g60, f60 / g60] **plus sign(flow) ×
     size-bucket dummies** (FIT-a). R-ctl subtracts only the imbalance and prior-flow terms.
   - Mean aligned pressure on FIT-a, partial effect (reduced form): P2-A 1 min −0.12 (+0.04) bps; 5 min −0.24
     (−0.00); P2-B 0.03–0.12 (0.04–0.13). Both are recorded.
   - This reads §1 ("the part predicted by pressure that existed before the flow") as a partial effect.
9. **Other rules made explicit:**
   - **Gap rule:** a unit is excluded if any snapshot gap > 1 s lies between 60 s before its start and the end of
     its longest horizon. This settles Amendment 1b's open item. On FIT, 5 days have such gaps.
   - **Zero flow:** |N| ≤ 1e-9 BTC counts as zero and is excluded.
   - **Power:** a FIT day counts toward a bucket when its Kish n ≥ 3, and N is scaled by the share of days that
     count.
   - **Conformal:** a unit whose cell is empty uses the model's interval pooled over all cells. Quantiles carry no
     finite-sample correction (under-coverage ≤ 1 / (n_eff + 1)).
   - **E3 horizons:** a P2-A bucket's flow is treated as spread evenly over the bucket; a P2-B event at the next
     snapshot = 0.1 s.
10. **Headline candidate:** E2 (§11). E3 and the variants are reported.

**Independent review** (two fresh reviewers, read-only, without results; scopes: statistics, and wiring /
reproducibility):
- **Confirmed and fixed:**
  - a crash when a bucket had fewer than 10 days;
  - the pressure model absorbing impact (item 8);
  - the power N ignoring day coverage, and the minimum cell size counting events unweighted (both moved to Kish n);
  - stale cached extracts not detected (the code md5 is now stored per day and asserted);
  - missing md5s and numpy version;
  - a run date inside the frozen file;
  - frozen pressure coefficients differing from those used (now rounded before use);
  - zero-flow sign noise;
  - Pillar 1 starts not checked against day length, and no explicit episode length;
  - rules A4 needs that were not recorded.
- **Kept as is:**
  - the weighted SD of day means, the same as `a1_power_buckets.py`;
  - the P2-A gap window being 100 ms wider on the left (conservative);
  - no finite-sample conformal correction (disclosed).


### Amendment 5 (frozen 2026-12-11): Pillar 3 protocol (Hyperliquid); written before any Jun–Aug 2026 outcome

**Status:** **FROZEN** on 2026-12-11 (v7; tag `p3-freeze-v7`). The user approved v7 subject to the conditions in
5.37, which are met. 5.37 adds the window-invariance sensitivity, the source of R1's amplitude level and its
confirmation, the D2 trace (D2-T) and memo E4. v7 added the user's third review of 2026-12-10 (5.36):
- estimand (iii) is accepted;
- amplitude transfer (H₁: λ ≥ 1, read from one interval with the lower thresholds) is the primary question;
- the institutional bounds use the env's frozen V_D;
- the power curve, the decomposition, the window composition, the taker-share / drift diagnostics and if–then
  rules R0–R4 are added.
Where 5.36 and earlier sections disagree, 5.36 governs.
v6 added the user's second review of 2026-12-10 (5.33): the decisions, the checks C1–C5 with their April–May
results, and every rule and threshold frozen for June–August. It also specified D1 / D2 for A4 (5.34) and three
memos (5.35).
v5 added the pre-freeze checks C1–C7 that the user asked for on
2026-12-10, with their rules, thresholds and April–May results (5.32), and the open decisions they raise (5.31).
The decisions of 2026-12-09 are included (testing structure, loss, arrival price, amplitude diagnostics,
representativeness, decay horizons, retained experiments). Freeze conditions 1–4 in 5.31 are met; the final
calibration values are in `results/sim/p3_power.json`. It was appended to the prereg, committed and pushed
before any June–August cost was computed. Until then nothing in Jun–Aug was computed beyond what
`docs/decisions.md` (2026-12-09, "holdout information already examined") lists.

**Approvals (user, 2026-12-09):** the methodology of the data-checks proposal, with the refinements below. No
further market-data downloads, except Dec 2025–Mar 2026 if the pre-set rule selects Option A (5.21). The rule
selected A; that download is complete (107 days, unread). The metadata API pull (account roles, sub-accounts,
vault details, TWAP intent) is approved; it is complete.

#### 5.1 Data and split
- **Source:** Hydromancer's Hugging Face mirror of Reservoir. Hyperliquid main-dex BTC perp fills (both rows of
  every trade), and 1-minute books (20 levels a side). Stored BTC-only in `data/hl_btc/` (A3 addendum,
  `results/sim/hl_integrity.json`, `results/sim/hl_checks2.json`).
- **Calibration:** 2026-04-01..05-31 (61 days). All fits, cut points, exclusion lists and the power analysis
  come from here.
- **Holdout:** 2026-06-01..08-31 (92 days). Scored once, after the Pillar 3 calibration values are frozen.
- **Untouched:** 2026-09-01 onward. Scripts assert both bounds.
- **History day:** 2026-04-01 has no earlier day, so it is history-only for the causal σ_D / V_D. Metaorders that
  start on it are not scored.

#### 5.2 Day-level inputs
- **σ_D:** SD of 1-minute log book-mid returns × √1440 per UTC day. This is the Bybit definition, and the
  1-minute books give exactly this sampling. Missing snapshots are skipped.
- **V_D:** BTC taker volume (crossed rows) per UTC day.
- **Causal values:** `impact_state.causal_sv` (up to 3 earlier days within 7).

#### 5.3 Mechanical exclusions (fixed now, independent of later price moves)
- **Trading pause:** an interval of more than 60 s with no BTC trade, **and** the book mid identical across
  every 1-minute snapshot strictly inside it (at least one snapshot inside).
  - A gap of more than 60 s whose inside mid changes counts as **missing data**. It is treated the same way, and
    reported separately.
  - A metaorder is excluded if its window overlaps a pause or such a gap. The window runs from 60 min before
    its first fill (the longest pre-start drift window) to 60 min after its last fill (the longest post horizon).
  - All 25 gaps over 60 s in Apr–Aug meet the pause definition (`hl_checks2.json`).
- **Liquidations and non-standard flows:** removed before grouping. These are fills with `is_liquidation`, and
  fills whose `direction` is a liquidation type, `Auto-Deleveraging` or `Net Child Vaults`. Liquidation flow is
  reported separately, descriptively.
- **Vaults:** addresses whose `userRole` is `vault` are excluded. This includes HLP and its child vaults
  (`vaultDetails` relationships).
- **Market-making masters:** decided at master level on calibration days only, and frozen as a list. A master is a
  market maker if both hold on its median active day: maker share of its BTC volume ≥ 70%, and |net| / gross
  ≤ 10%.
- **Sensitivity:** the primary analysis is rerun with (a) vaults kept, (b) market makers kept, and (c) both kept.
  Their calibration power is in `p3_power.json` (`power_cost.sensitivity_exclusions`); all three are kept in the
  holdout report.

#### 5.4 Account mapping
- **Source:** `userRole` (sub-account → master), expanded with `subAccounts` for every master found
  (`scripts/sim/hl_meta_pull.py`). Addresses not mapped count as their own master.
- **Coverage:** reported as the share of BTC two-sided volume and of taker volume (both in `p3_power.json`). **Target ≥ 90%.** A shortfall
  is reported as a deviation (5.30). **Final:** 91.7% of taker volume and 95.0% of two-sided volume, from 6,614
  roles and 1,381 sub-accounts added by the expansion (`p3_power.json`, `mapping`).

#### 5.5 Metaorders
- **Hidden metaorders:** built per **master**, from taker fills (crossed) with native-TWAP and excluded fills
  removed. A run is all same-side fills.
  - It ends at a gap of more than G between consecutive fills, or at an opposite-side taker fill by the same
    master.
  - Children are counted as distinct `order_id` (or as fills; see the grid). A run is kept with at least c
    children, finished within 24 h.
- **Grid (12 cells):** G ∈ {15, 30, 60} min × c ∈ {5, 10} × child ∈ {orders, fills}.
  - **Primary cell:** G = 30 min, c = 10, child = orders.
  - Differences from Barone & Lillo's reconstruction are listed against the F1 addendum's methods file.
- **Explicit TWAPs (native, by `twap_id`):** analysed separately from hidden metaorders. Intent comes from
  `twapHistory`: intended size, planned minutes, randomize flag, final status. Three populations, each reported on
  its own:
  - **completed:** status finished;
  - **incomplete / failed:** terminated or error. Kept as a separate population to avoid survivorship bias;
  - **missing intent:** not returned, e.g. beyond the 2,000-record limit.
  - The size test for TWAPs uses **intended** size and planned duration, which are fixed at the start.
  - **Cost against intent (implementation shortfall; Perold 1988):** IS = [Σ_k ε (p_k − p_d) q_k + ε (p(t_end,plan)
    − p_d) (S_int − S_exec)] / (p_d S_int) × 10⁴ bps. p_d is the last trade before the announcement (≤ 10 s);
    the unfilled part is charged its opportunity cost at the planned end. Half the causal spread is subtracted on
    the executed share; fees are reported separately. All populations, not only completed TWAPs, enter (5.27).
  - TWAPs of excluded masters (vaults, market makers) are excluded in the primary TWAP analysis, as in 5.3.
  - **Status mapping (checked on the pulled records):** finished → completed; terminated, error and stopped →
    incomplete / failed; anything else → other status, reported separately. When a TWAP has several records, the
    terminal one is used.
  - **Excluded and counted:** triggered TWAPs (their timestamp is the creation time, not the start), and TWAPs whose
    first fill comes more than 60 s after the announcement.
  - Only records announced in April–May (and the day before) are read; no holdout-period records are used.

#### 5.6 Prices, cost and timing
- **Arrival price (primary):** the last BTC trade price strictly before the first fill, at most 10 s old.
  - **Calibration check** (`results/sim/hl_arrival_check.json`, Apr–May only, at metaorder starts): evaluated at
    book snapshots within 10 s before starts, against the book mid.
    - The last trade has |error| p50 / p90 / p99 = 0.07 / 0.27 / 1.27 bps, and is available 100% of the time.
    - The mean of the last buy and last sell (each ≤ 10 s) has 0.00 / 0.70 / 1.87 bps, available 99.0%.
  - The last trade is both more accurate and more often available. It differs from the mid by at most half a
    spread (median spread 0.15 bps).
  - **Secondary:** the buy/sell mean. **Sensitivity:** the last 1-minute book mid, which is up to 60 s old
    (|diff| from the trade mid p50 / p90 = 2.3 / 10.2 bps at starts).
  - A metaorder with no trade in the 10 s before its first fill is excluded from the primary analysis, and
    counted.
  - **Bias-corrected last trade (sensitivity, D2-bc):** p̂₀ = D2 / (1 + ε c_g × 10⁻⁴), where c_g is the
    April–May mean signed D2 error of the start's group (5.17). Groups: the last trade's aggressor × the sign of
    the 60-s net taker flow before t₀, both relative to the metaorder's side. Both are known at t₀. The c_g are
    frozen (5.17 table).
- **Execution cost:** I = ε (VWAP of the metaorder's fills − p₀) / p₀ × 10⁴ bps, with ε = +1 for buys and −1 for
  sells.
  - **Fees** are excluded from I and reported separately, in bps of notional, from the `fee` column.
- **Pre-start drift (reported):** ε (p₀ − p(t₀ − h)) / p(t₀ − h), for h ∈ {5, 30, 60} min, with the same
  trade-based price.
- **Post-execution path (reported):** ε (p(t_end + h) − p₀) / p₀, for h ∈ {1, 5, 30, 60} min.
- **Duration** T = t_end − t₀.
- **Participation:** Q / (BTC taker volume in [t₀, t_end]), the metaorder's own volume included.
- **Endogeneity caveat (stated with every hidden-metaorder result):** for hidden metaorders only the executed
  quantity is observed. Whether and when a trader stops depends on the price path, so Q is endogenous. Results are
  reported by **duration × participation** buckets, with size alone only as a secondary cut. The cleaner size test
  uses TWAP intent (5.5).

#### 5.7 Model predictions (no model sees the realised drift)
Each model's predicted cost uses only:
- the observed child-fill schedule (times and sizes);
- the causal σ_D / V_D;
- for E3, the state at each fill, computed from information before it;
- plus half the book spread at the last snapshot before t₀.

| Model | Predicted cost |
|---|---|
| **E2** | The env's integrated charge over the schedule: (2/3) y σ_D √(Q/V_D) for any schedule (no decay). |
| **E3** | The env's level model (state multiplier, transient share and half-life), integrated over the actual schedule. Depends on timing. |
| **P-weak / P-strong, E2-taker** | As in the env (taker fills only; the market volume M comes from the tape). |
| **SQ-pub** | 0.9 σ_D √(Q/V_D) |
| **SQ-cal** | Y σ_D √(Q/V_D), with Y fitted on calibration |
| **AL-pub / AL-cal** | J = I/2 + η σ_D \|Q/(V_D T_v)\|^{3/5}, with T_v = market volume during execution / V_D (F1); AL-cal fitted on calibration |
| **NE** | Mean calibration cost per duration × participation bucket |

- The scripts that compute these share code with the env's charge functions, and are unit-tested against the env.

#### 5.8 Cross-exchange variants
All in normalised units: cost / (σ_D · 10⁴) against Q / V_D, and duration in days.

| Variant | What changes | Fitted on calibration |
|---|---|---|
| **(V0) Strict zero refit** | Nothing: Bybit parameters, including E3's Bybit state reference values | nothing |
| **(V1) State normalisation only** | E3's reference values (depth5m, vol60, gross5m, time-of-day profile) → Hyperliquid calibration medians | references only |
| **(V2) Amplitude-only** | V1, plus one scalar multiplying the model's predicted cost (through-origin LS); shape, multiplier coefficients and transient from Bybit | 1 scalar |
| **(V3) Full local refit** | E2: y and the exponent; E3: y and the multiplier coefficients. The transient share and half-life stay from Bybit (not identified from costs alone; stated) | all listed |

- **Hyperliquid state inputs:**
  - **depth5m:** the one-side 20-level depth averaged over the five 1-minute snapshots before t₀. Bybit samples
    many more snapshots, so this is noisier; the 15-minute version is a sensitivity.
  - **vol60:** from 1 s trade-based prices.
  - **gross5m:** from the tape.

#### 5.9 Primary comparison (one family; everything else is secondary or exploratory)
**Degeneracy found while drafting:**
- E2's cost for any schedule is (2/3) y σ_D √(Q/V_D). After an amplitude-only refit (V2) it is therefore the same
  predictor as SQ-cal, Y σ_D √(Q/V_D), fitted on the same data.
- **E2 vs SQ-cal under V2 is identical by construction** (skill exactly 0). It cannot be a test.

**Superseded by 5.33 (user, 2026-12-10, second review):** the primary test became E2 (refit) vs E0 (C2). Its power
is below 80% under every candidate estimand, so it is descriptive only and Pillar 3 makes no primary confirmatory
claim. P-1 is a key secondary result, read for non-inferiority, superiority and equivalence (C3). The loss weights
follow the estimand chosen in C1; the inference is 5.33 C1's (D-13 to D-15).

**Testing structure (user decision, 2026-12-09)** (hidden metaorders, primary cell, primary exclusions, V2,
holdout as chosen in 5.21):
- **P-1, the sole primary confirmatory test:** E3 vs SQ-cal, two-sided, at the full α = 0.05. Does state and
  transient information add to a locally calibrated square-root law?
- **Secondary, reported as supporting evidence:** P-2 (E3 vs NE) and P-3 (E2 vs NE: does the square-root structure
  beat a calibrated naive baseline?), with **Holm (1979) over these two**.
  - **Pre-registered expectation:** P-2 and P-3 are underpowered. Their calibration MDEs are about 9 × MMI_cost
    (5.21).
  - **A non-significant P-2 or P-3 does not show equivalence** to NE.

**Loss (calibration-stage amendment, 2026-12-09; deviation D-2 in 5.30):**
- **Primary loss:** L = (y − ŷ)² · w with w = 1 / max(b, b_floor). b is the metaorder's ex-ante background
  variance (5.20).
- **Why:** the noise is strongly heteroskedastic. Median √b is 5.4 bp against a median E2 cost of 0.33 bp, and b
  varies by orders of magnitude across metaorders. Inverse-variance weighting is the standard response to known,
  unequal error variances (NIST/SEMATECH e-Handbook, §4.1.4.3, weighted least squares). Under the unweighted bps²
  loss the calibration comparison is dominated by background noise and selection (5.21).
- **Variance floor:** b_floor = the 5% quantile of b on the April–May primary sample. It caps any one metaorder's
  weight. The value is in `p3_power.json` (`weights`) and is frozen at 5.12.
- **Weights depend only on b**, and are identical for every model. b uses the pre-start σ_s², the metaorder's own
  fill schedule and the D2 error variance. It does not use realised prices after t₀. The schedule itself is
  realised, as it is for every model's prediction.
- **Effective sample size:** the Kish n_eff = (Σw)² / Σw² of the weighted evaluation is reported.
- **Also reported, per model:** unweighted MAE, RMSE and bias (mean y − ŷ), in bps.
- **The V2 amplitude refits use the same weights** (weighted least squares through the origin).
- **Clarification:** the earlier statement "E2 does not beat zero impact" refers to the **unweighted** bps² loss,
  with an unweighted amplitude refit (cross-fit April ↔ May). Under the noise-weighted loss E2 beats E0 on
  calibration (5.21).

**Test details:**
- **Metric:** mean loss differential d = L_baseline − L_model (positive favours the model), and skill
  S = 1 − Σ L_model / Σ L_baseline, both under the primary loss.
- **Inference:** two-way block bootstrap clustered by master and by day. Masters and days are resampled
  independently; a metaorder's multiplicity is the product of the two. 2,000 resamples, seed 20261209.
  - **Coordinated accounts:** masters that share an exact (t₀, t_end) with another master at least twice form one
    cluster (union-find, on calibration). Exclusions stay at master level. Found by the independent review: some
    exact-start groups span hundreds of masters, almost all on one side.
  - **Result on April–May:** 441 shared-exact groups (4,434 metaorders); the 3,986 primary masters form 3,447
    clusters. The three largest clusters hold 16,413 metaorders (2 masters), 5,798 (1 master) and 4,112
    (502 masters). Merging treats coordinated masters as one resampling unit, so it does not count them as
    independent evidence.
- **Influence (reported with every primary and secondary result):** the leave-one-cluster-out shift of the mean
  differential (the three largest), and the equal-weight per-cluster mean.
- **Open for the user (found by the independent review):** the noise model b has no jump or regime-shift term.
  On April–May 1% of metaorders carry 50% of Σ w y² (487 have |u| > 10). One cluster of 442 metaorders shifts
  P-2's calibration mean by 0.08 (from −0.02 to −0.10), and the equal-weight per-cluster mean of P-2 is +0.10,
  the opposite sign (`p3_power.json`, `influence`, `tail_concentration_E0`). P-1 is barely affected (largest
  shift 0.006). Its MDE is below MMI_cost, but its power at the effect E3 could actually produce is about 15%
  (5.32 C1a).
  - **Option (a), current:** keep the noise-weighted squared loss as primary, and report the influence diagnostics.
  - **Option (b), proposed as a sensitivity or as the primary:** a Huber loss on the standardised residual
    u = (y − ŷ) √w, with c = the 99% quantile of |u| under E0 on April–May (c = 9.49 in units of the
    background-noise SD, not bp; frozen). Calibration:
    MMI_cost 0.032; P-1 MDE (α = 0.05, June–August) 0.017; P-2 / P-3 MDE (Holm's α/2) 0.24; E2 vs E0
    d = +0.129 (SE 0.051). It moderates the tail (the 442-metaorder cluster's shift on P-2 falls from 0.080 to
    0.060) but does not remove it (`noise_weighted_huber99_proposal`).
  - **Resolved by the user's rule (5.32 C1, 2026-12-10):** no candidate loss meets all three of the user's
    criteria, so the floored noise-weighted loss stays primary, the tail concentration is reported as a
    limitation, and the loss is not tuned further. Huber stays a pre-registered sensitivity: it is not consistent
    for the mean (Gneiting 2011).
  - **Earlier recommendation (2026-12-09):** (a), with the Huber loss as a pre-registered sensitivity. P-1 is robust either way, and
    a smaller c would change the estimand further from mean cost.
- E2 vs SQ-cal is reported under **V0** (Bybit's y vs locally fitted Y: the calibration-transfer effect),
  as a secondary.
- **Reporting:** per metaorder (primary), and **per master** (each master's mean loss differential, averaged with
  equal weights across masters), so a few heavy masters cannot drive the result.

#### 5.10 Robustness across the grouping grid
A conclusion holds only if all three are true:
- it is significant in the primary cell (P-1 at α = 0.05; P-2 / P-3 after Holm over the two);
- it has the same sign in at least 10 of the 12 cells;
- no cell shows a significant opposite sign (bootstrap 95% CI excluding 0).

#### 5.11 Secondary and exploratory (reported regardless of outcome; no claim rests on them alone)
- **TWAP populations:**
  - completed, incomplete / failed, and missing intent, separately;
  - the size test on intended size and planned duration.
- **Variants:** V0, V1 and V3 for all models.
- **Exclusions:** with and without vaults and market makers (5.3).
- **Arrival price:** D1, D2-bc (the bias-corrected last trade, 5.6) and the 1-minute book mid.
- **Cost against intent for TWAPs** (implementation shortfall, 5.5), in all populations (5.27).
- **Costs by bucket:** duration terciles (calibration cuts) × participation buckets (< 1%, 1–5%, 5–10%, 10–30%,
  > 30%).
- **Drift and decay:** pre-start drift, and post-execution decay at fixed horizons.
- **Normalised parameters** (exponent, amplitude, decay) compared with Bybit (Pillar 2, same code) and with
  Barone & Lillo (F1 addendum).
- **Other cost models:** P-weak, P-strong, E2-taker and E2-noext costs.
- **Liquidation flow:** descriptive only.
- **A Barone & Lillo-compatible variant** (5.15), for comparing normalised parameters with theirs:
  - per address, with no vault, market-maker or liquidation exclusion;
  - impact = ε (p(t_end) − p₀) / (p₀ σ), with σ the Parkinson high-low range of trade prices over [t₀, t₀ + 24 h)
    (their forward window; ours otherwise stays causal);
  - their φ = Q / V_24h, η and F;
  - TWAPs with at least 5 children, started at the announcement time where `twapHistory` gives it.

#### 5.12 Calibration freeze before the holdout (a Pillar 3 analogue of F2)
On Apr–May only, and committed with md5 before any Jun–Aug cost is computed:
- the exclusion lists (vaults, market-making masters);
- the mapping coverage;
- the duration-tercile cuts;
- the SQ-cal / AL-cal / NE fits;
- the V1 references, the V2 scalars and the V3 refits;
- the expected **minimum detectable effect** of P-1..P-3 (5.21);
- the variance floor b_floor (5.9) and the D2-bc group corrections c_g (5.17);
- the taker-share cut points (0.2, 0.8) and the 30-min pre-start drift tercile cuts (5.27);
- the institutional-stratum bounds, the Bybit benchmark file and its md5, and the amplitude MMI (5.28);
- the pre-freeze rules of 5.32: the C4 decay rule, the C5 TWAP rule and its specification, the C2 robustness
  requirement, the C6 and C7 readings, and, if the user adopts it, the P-1 non-inferiority margin (C1a);
- everything listed under "Frozen by 5.33", and the D1 / D2 specifications of 5.34;
- everything listed under "Frozen by 5.36": the λ definition, the hypotheses, the blind gate, the reference cell,
  rules R0–R4, and benchmark v2 with the v2 institutional flag.

#### 5.13 Data-quality gates
- **Day:** fills present; trade pairing passes; at least 1,430 book snapshots.
- **Metaorder:**
  - an arrival price within 10 s;
  - causal σ_D / V_D available;
  - no overlap with a pause or a gap over 60 s (5.3);
  - not starting on the history day.
- Counts of each exclusion are reported.

#### 5.14 Contamination controls
- **Holdout information already examined** is listed in `docs/decisions.md` (2026-12-09). It contains no
  metaorder cost, drift or impact.
- **Barone & Lillo (2026)** values are transcribed by a separate agent into the F1 addendum:
  - methods file: `docs/f1_addendum_barone_lillo_methods.md`;
  - values: `results/sim/f1_addendum_barone_lillo.json`.
  - The main session reads only the methods file before the 5.12 freeze.
  - The A3 contamination note (f80cac5) still applies.

#### 5.15 Differences from Barone & Lillo (2026), from the methods file only
Their paper (v2, 30 Nov 2026): 199 Hyperliquid perps, 2025-07-28..2026-03-23. Their sample does not overlap
Apr–Aug 2026.

| Item | Barone & Lillo (main specification) | This protocol (primary) |
|---|---|---|
| Grouping unit | Address (entities used only for fixed effects) | Master account (sub-accounts mapped) |
| Gap / children / duration | 30 min (5 / 15 / 60 robustness), ≥ 10 children, ≤ 24 h | The same core values; the grid adds c = 5 and child = fills |
| Child | Taker market trades; order vs fill not stated | Distinct order_id (fills in the grid) |
| Vaults, liquidations, market makers | Kept (robustness drops vaults and liquidations; market makers only via an all-fills f_mo rule) | Excluded (5.3), with sensitivity runs |
| Cost | Last midquote at completion vs the last midquote before the start, divided by σ | VWAP of the fills vs the last trade before the start, in bps (normalised separately) |
| σ, volume | Forward-looking: Parkinson σ and volume over [t₀, t₀ + 24 h) | Causal σ_D / V_D from earlier days |
| TWAP start | Announcement block | First fill (primary); announcement in the compatible variant |
| Inference | Day-clustered SEs, start-hour / day / market fixed effects | Two-way master × day block bootstrap |

- The **compatible variant** (5.11) reproduces their main specification as far as our BTC-only data allow.
  - Our books are 1-minute, against their roughly 2 per second, so their midquote is replaced by the trade-based
    price.
  - Normalised parameters are compared only within this variant.

#### 5.16 State normalisation used by the primary tests (E3)
- **Primary (V2, and therefore P-1..P-3): the Hyperliquid April–May reference.**
  - E3's state inputs are log ratios to reference values: z = log(depth5m / ref), log(vol60 / ref),
    log(gross5m / ref), log tod(hour).
  - The multiplier is clip(1 + z·coef, 0.75, 1.35) / norm. It is additive in z and clipped, not a power law, so
    a level shift between venues is **not** absorbed by the amplitude refit.
  - The HL references follow T20's rule on HL April–May: medians over 5-minute buckets for depth5m, vol60 and
    gross5m; tod = the hourly share of taker volume × 24. norm makes the flow-weighted mean multiplier 1 on HL
    April–May, using the same weights as T20 (|causal σ√(N/V)| per 5-minute bucket).
  - The values are recorded in `results/sim/p3_power.json` and frozen at 5.12.
- **Why not the Bybit reference:**
  - depth5m sums 20 levels a side. Bybit's tick is 0.1 USD and HL's is 1 USD, so the same 20 levels span about
    ten times the price range on HL. Raw HL depth is therefore not on Bybit's scale.
  - With the Bybit reference, a large share of 5-minute buckets sit at the clip bounds (share in
    `p3_power.json`).
- **The Bybit reference is used only in V0** (strict zero refit), where it is reported as specified.
- **The ladder is nested:** V0 (Bybit everything) → V1 (+ HL state reference and norm) → V2 (+ one amplitude) →
  V3 (+ local refit). The P-1..P-3 results therefore sit on V1's normalisation.
- **E3's state is evaluated at the start (t₀) and held for the whole metaorder.** This replaces 5.7's "state at
  each fill": during execution, vol60 and gross5m would include the metaorder's own trades. The transient
  recursion uses the metaorder's own 1-s schedule, as in the env's integrated charge.

#### 5.17 Arrival-price directional check (done; Apr–May only; `results/sim/hl_arrival_bias.json`)
- **Method:** signed error = ε (estimate / book mid − 1), at book snapshots within 10 s before starts.
- **Rule fixed before the run:** a bias is economically meaningful if |mean| ≥ min(0.25 bp, 10% of the median
  E2-predicted cost) in the pooled sample or in any group with n ≥ 500.
- **Threshold:** the median E2-predicted cost is 0.34 bp, so the threshold is 0.034 bp.
- **Result for the last trade (D2), hidden metaorders, n = 18,124:**
  - pooled mean signed error +0.019 bp (day-clustered SE 0.005);
  - groups from +0.002 to +0.038 bp (largest: last trade in the metaorder's direction).
  - So D2 **exceeds the threshold in one group, by 0.004 bp**.
- **Alternatives compared** (largest |group mean| / RMSE, bp):

| Estimator | Largest group bias | RMSE |
|---|---|---|
| D1 buy/sell mean | 0.177 | 0.52 |
| D2 last trade | **0.038** | **0.31** |
| D3 hybrid | 0.119 | 0.47 |
| D4 bounce-corrected last trade | 0.078 | 0.35 |

  - D4 has the lowest mean absolute error (0.105 vs 0.143) but twice D2's directional bias.
- **TWAPs** (n = 2,444): D2 pooled +0.005 bp; groups up to ±0.039 bp.
- **Decision:** **D2 stays primary** (confirmed by the user, 2026-12-09). It has the smallest directional bias and
  the lowest RMSE of all four.
  - Its residual bias (about +0.02 bp, understating cost) is reported next to every cost result.
  - **The threshold breach is logged as deviation D-1** (5.30): 0.038 bp against the pre-set 0.034 bp.
  - D1, D4, D2-bc and the book mid are sensitivity estimators.
- **Frozen D2-bc corrections c_g** (mean signed D2 error, bp; day-clustered SE), estimated on April–May after the
  first run. The 2 × 2 groups were added then, so they are not part of the pre-set rule.
  - **Population (changed after the independent review):** the corrections are estimated on the analysis
    populations themselves, in `p3_calib.py`: the master-level primary hidden sample with all exclusions, at the
    9,881 starts that have a book snapshot within 10 s, and the primary TWAP sample. The address-level values in
    `hl_arrival_bias.json` are a cross-check.
  - **Fallback:** the pooled mean, for a start whose 60-s net flow is exactly zero (none on April–May).
  - **On the analysis population the bias is larger** than on the address-level check: pooled +0.037 bp (SE
    0.009), above the 0.034 bp threshold. This is reported with D-1.

| Last trade × 60-s flow (relative to the metaorder side) | Hidden: n | Hidden: c_g (SE) | TWAPs: n | TWAPs: c_g (SE) |
|---|---|---|---|---|
| with × with | 2,101 | +0.035 (0.008) | 758 | +0.030 (0.009) |
| with × against | 2,412 | +0.072 (0.009) | 586 | +0.053 (0.011) |
| against × with | 1,974 | −0.027 (0.007) | 607 | −0.027 (0.009) |
| against × against | 3,394 | +0.049 (0.019) | 562 | −0.034 (0.008) |
| pooled (fallback) | 9,881 | +0.037 (0.009) | 2,513 | +0.007 (0.004) |

  - Exact values: `p3_power.json` (`arrival_D2bc_primary`; `twap_intent.arrival_D2bc_twap`). For TWAPs the
    pooled bias is small (+0.007 bp) because the cells offset; the cell corrections are still applied in D2-bc.
- **Pillar 2 targets:** both R-raw and R-ctl remain available after the pressure-model correction. Every F2 cell
  has a `raw` and a `ctl` entry (`f2_frozen.json`), and A4 scores both.

#### 5.18 Post-completion decay (priority diagnostic)
- **Why:** E3 has only a short-timescale transient (14% of the impact, 60 s half-life), so it predicts that about
  86% of impact is permanent. **It has no slow-decay component.** Nothing in T20 tested decay beyond minutes.
- **Response:** r(h) = ε (p(t_end + h) / p₀ − 1) × 10⁴ bps, with the trade-based price.
  - **Anchor:** h = 10 s after the last fill. The last fill itself sits on the metaorder's side of the spread.
  - **Horizons (user decision, 2026-12-09):** claims rest on **5 min and 30 min** only. 2 h is reported with its
    MDE, as supporting evidence. 1 day is dropped: its calibration MDE is 1.9–3.6 retention units, which is not
    informative.
  - **Long-run permanence is not validated by Pillar 3.** It stays bracketed in the simulator's impact ensemble.
  - **Truncation:** a horizon must end before the split boundary. Calibration ends 06-01 00:00; under Option B
    (5.21) validation ends 08-01 and confirmation 09-01. Metaorders whose horizon crosses the boundary are dropped
    for that horizon and counted.
- **Reported:**
  - absolute sign-aligned curves (mean r(h), bps);
  - normalised retention R(h) = Σ w r(h) / Σ w r(10 s), a ratio of averages within each group, never an average
    of individual ratios.
  - **Weights:** primary w = E2 peak level / Var_h, where Var_h = σ_s² (t_end + h − t_p0) + e² is ex-ante
    background variance; also unweighted.
  - E3's predicted retention on the same sample with the same weights, from its recursion state at completion;
    E2 predicts 1.
- **Groups:** duration terciles × participation buckets; volatility terciles; depth terciles.
- **Controls:**
  - **(a) Same-account trading:** the "isolated" subset, where the master has no BTC taker fill in
    (t_end, t_end + h].
  - **(b) Background movement:** two-way clustering absorbs common shocks. Signs are mixed, so background moves
    add variance, not bias, unless signs are correlated across masters. That correlation is reported: the share
    of same-direction metaorders by day.
  - **(c) Overlapping metaorders:** ω, the aligned net flow of other masters' metaorders during [t₀, t_end] / V_exec.
    Retention is reported within ω terciles, and as a regression of r(h) on r(10 s), r(10 s)·ω and ω. Post-completion
    flow of others is post-treatment and is shown descriptively only.
  - **(d) Pre-start drift:** 30-minute signed drift terciles.
- **Inference:** two-way master × day bootstrap CIs. MDEs per horizon from April–May (5.21).
- **Superseded (user, 2026-12-10):** the trigger below is replaced by the conditional response regression rule
  of 5.32 C4 (adjusted retention with own flow set to 0, against E3, with power checked first). The isolated
  subset (control (a)) and the Donier & Bonart subset are kept as descriptive results only.
- **Former trigger for the A5 candidate "slow decay"** (5.25), restricted to the claim horizons (moved there with
  decision D-5; proposed, for the user to confirm):
  - R(5 min) or R(30 min) is below E3's predicted retention by more than 0.15;
  - the two-way 95% CI excludes E3's value;
  - the same direction holds in the isolated subset.
- **Not adopted from the literature:** a two-thirds permanent share, or near-complete relaxation. Donier & Bonart
  (2015) report a qualitative picture: for about 3% of metaorders, selected as "isolated", impact relaxes toward
  zero within the roughly 30 minutes shown. They give no error bands and no fitted asymptote, and their isolation
  rule uses the post-execution window. It is cited only as such (`docs/references.md`).

#### 5.19 Hyperliquid cost intervals and probabilistic calibration (secondary)
- **Separate calibration:** F2's intervals were calibrated on Bybit flow responses, a different target. Pillar 3
  calibrates its own.
- **Scaled conformal intervals:**
  - u = (y − ŷ) / √b, with b the schedule-aware background variance (5.20).
  - The amplitude is fitted on April; quantiles of u are taken on May, per duration tercile × participation
    bucket. The fallback is pooling over participation when a cell's Kish n < 100, and over everything after that.
  - The interval is ŷ + q_τ(u) √b, for τ ∈ {0.10, 0.90}, and for {0.95, 0.99} where the cell has at least 1,000
    May metaorders (otherwise the pooled tail quantile is used and flagged).
  - Frozen at 5.12.
- **Scored on the holdout:**
  - coverage overall and conditional on volatility, depth, duration and participation terciles;
  - mean width;
  - pinball loss ρ_τ(y − q_τ) = (y − q_τ)(τ − 1{y < q_τ}), averaged over τ;
  - the interval score for the 80% interval: IS = (u − l) + (2/α)(l − y)1{y < l} + (2/α)(y − u)1{y > u},
    α = 0.2 (Gneiting & Raftery 2007);
  - residual autocorrelation within master and within day;
  - tail coverage at 95% / 99%.
- **For all models** under V2. Comparisons use the same two-way bootstrap. No claim rests on these alone.

#### 5.20 Excess-dispersion test (potential trigger for stochastic own-impact)
- **Definitions:**
  - r = y − ŷ (V2 prediction);
  - b = σ_s² Σ_jk w_j w_k min(τ_j, τ_k) + e² (bps²), where w = the child's share of Q and τ = seconds from the p₀
    trade. This is the variance of the VWAP-minus-arrival difference under a driftless background on the
    metaorder's own schedule.
  - σ_s² comes from the 60 one-minute trade-price returns before t₀. e² is the D2 error variance (5.17).
- **Regression:** r² − b on predicted impact, Q/V_D, participation, duration, σ_D and the state terciles, by WLS with
  weights 1/b². Two-way clustered.
- **Separating the mean model:** the test is repeated with r from a flexible mean (NE over duration × participation
  × size quintile cells, fitted on April and scored on May). A size or state slope that survives this is not mean
  misspecification.
- **Background check:** the same regression for E0, i.e. raw y² − b on the same covariates. This shows whether b
  is calibrated where impact is negligible (the smallest Q/V_D quintile).
- **Reading:**
  - A positive, significant size or state slope after both checks is evidence of unexplained dispersion. It
    motivates (does not establish) stochastic own-impact.
  - A flat slope does not show that stochastic impact is absent.
- **No double counting:** historical replay already contains the background randomness that b represents. Any
  stochastic own-impact term considered in A5 would add only the excess r² − b attributable to size or state.

#### 5.21 Holdout protocol and power analysis (calibration only)
- **Power analysis** (`scripts/sim/p3_calib.py` → `results/sim/p3_power.json`, Apr–May only; rules written in the
  script before the run):
  - cross-fit April ↔ May; per-metaorder loss differentials for P-1..P-3;
  - two-way master × day bootstrap;
  - variance scaled to K months as A + B / K, from the one-month and two-month variances (the master component
    does not shrink with more months);
  - MDE = (z_{α/2} + z_{0.80}) × SE.
- **Minimum meaningful improvements (fixed in the script before the run):**
  - **cost:** MMI_cost = a quarter of the mean cross-fit loss reduction that E2 achieves over E0;
  - **decay:** a retention difference of 0.15 at the 2-hour horizon.
- **Decision rule:**
  - **Option B** (June–July: validation and weakness discovery; August: one-shot confirmation) if both hold:
    - June–July gives 80% power for MMI_cost in each of P-1..P-3 at Holm's strictest α (0.05/3);
    - August alone gives 80% power at α = 0.05 for MMI_cost and for the decay MMI.
  - **Option A** otherwise: all of June–August for frozen-model validation; any A5 improvement confirmed once on
    Hyperliquid BTC 2025-12-15..2026-03-31.
    - About 2.5 GB more data, permitted because it serves this specific validation requirement.
    - Disclosed as backward-in-time, cross-regime confirmation, overlapping Barone & Lillo's sample period.
- **First run** (`p3_power.json` v1: weights 1 / b without a floor, earlier testing structure; n = 50,614 hidden
  metaorders, 4,037 masters; provisional mapping at 88.9% of taker volume):
  - Impact explains about 1% of cost variance: mean E2² / mean b = 0.010; median E2 cost 0.33 bp; median √b 5.4 bp.
  - **Noise-weighted loss is required.** With unweighted bps² loss, E2 does not beat E0 and NE wins through
    selection. Adopted primary loss: 5.9 (with the variance floor).
  - **Cost, noise-weighted:** MMI_cost = 0.027.
    - P-1 MDE (Holm α): 0.010 for June–July, 0.008 for June–August. **Powered.**
    - P-2 / P-3 MDE: 0.088 for June–July, 0.073–0.076 for June–August, 0.059–0.062 for Dec–Mar. **Not powered.**
  - **Decay, weighted retention, MDE at α = 0.05:**
    - 5 min: 0.28 for one month, 0.19 for 3.5 months;
    - 30 min: 0.46 / 0.31;
    - 2 h: 0.79 / 0.52;
    - 1 day: 3.5 / 1.9.
    - The 0.15 MMI at 2 h is not reachable in any option.
  - **Calibration estimates (exploratory):**
    - R(5 min) = 0.70 ± 0.08, R(30 min) = 0.59 ± 0.13 and R(2 h) = 0.59 ± 0.22, against E3's 0.92–0.94;
    - noise-weighted amplitude of E2 = 0.31;
    - realised cost rises with the 30-min pre-start drift (−0.02 / 0.29 / 0.68 bp by tercile), a selection
      signature.
- **Choice by the rule (provisional mapping): Option A.** Neither option meets the targets; A gives about 15%
  smaller primary MDEs and about 40% smaller confirmation MDEs.
- **The choice is conditional on the final power analysis** (user, 2026-12-09):
  - it is rerun after the account mapping is complete, with paired model-loss differences clustered by day and
    master;
  - the pre-set rule above is applied **mechanically** to the new result. It was written for the earlier testing
    structure (P-1..P-3 at α/3), and it is not rewritten. The same check under the new structure (P-1 at α, P-2 /
    P-3 at Holm's α/2) is reported alongside, for information only;
  - **Dec 2025–Mar 2026 is downloaded only if the rule selects A.** It did (below). The download of
    2025-12-15..2026-03-31 started on 2026-12-09 into `data/hl_btc_confirm/` (`scripts/sim/hl_fetch_btc.py`,
    counts-only log). Nothing in it is read until an A5 candidate is confirmed (5.25).
- **Final power analysis** (complete mapping: 91.7% of taker volume, 95.0% of two-sided volume; n = 51,188
  hidden metaorders, 3,986 masters in 3,447 bootstrap clusters; Kish n_eff 10,863; b_floor 0.41 bp²; MMI_cost
  0.035):
  - P-1: calibration d = +0.003 (SE 0.007). MDE at α = 0.05: 0.018 for June–July, 0.017 for June–August.
    **Powered against MMI_cost.** Two caveats found by the pre-freeze checks (5.32):
    - if either E3 or SQ-cal were the true mean, P-1's expected d would be 0.0056; power at that effect is about
      15% (C1a);
    - three masters carry 73% of the primary weight (Kish effective clusters 3.6), so the bootstrap SEs and MDEs
      may be optimistic (C2).
  - P-2 / P-3: d = −0.100 / −0.103 (SE 0.10). MDE at Holm's α/2: 0.31–0.32 for June–July, 0.31 for June–August.
    **Underpowered, as pre-registered in 5.9** (about 9 × MMI_cost; the tail sensitivity is in 5.9).
  - E2 vs E0: d = +0.140 (SE 0.057). Under the unweighted bps² loss: d = −0.14 (SE 1.59).
  - **Decay** (weighted retention; E3 predicts 0.92 / 0.93 / 0.94):
    - R(5 min) = 0.70 (SE 0.09); isolated subset 0.81. MDE (α = 0.05): 0.31 for one month, 0.21 for three.
    - R(30 min) = 0.59 (SE 0.15); isolated subset 0.95. MDE: 0.51 / 0.37.
    - R(2 h) = 0.59 (SE 0.23); isolated subset 0.81. MDE: 0.82 / 0.57.
  - **The pre-set rule, applied mechanically, selects Option A.** The new-structure check also gives A: P-1 is
    powered in both legs, but P-2 / P-3 and the 2-h decay criterion are not.
  - The market-maker and vault sensitivity runs are in `power_cost.sensitivity_exclusions`. Keeping market makers
    nearly doubles n (92,817), and P-1 stays powered (MDE 0.035 against MMI 0.061).
- **Fixed once frozen:** the choice is part of this amendment and does not change after any June–August outcome.

#### 5.22 Identity-shuffle diagnostic (April–May only; secondary)
- **Retained (user, 2026-12-09; 5.29).**
- **Methods source:** Maitrier, Loeper, Kanazawa & Bouchaud (2026), transcribed methods-only
  (`docs/tse_shuffle_methods.md`). Their values file stays sealed until this diagnostic has run.
- **Their protocol, as transcribed:**
  - all market orders of one stock-session; only the trader-ID column permuted (Fisher–Yates);
  - stratified only by stock × session; per order; nothing else changed;
  - metaorders rebuilt with the same rule;
  - impact at completion compared, binned by Q/V_D and coloured by duration class;
  - number of shuffles not stated; no inference.
- **Our replication:**
  - **Primary shuffle:** the master label permuted across all taker **orders** (not fills; all fills of an order
    keep one label) within each UTC day ("session"). Everything else is unchanged.
  - **Sensitivity:** the same within each UTC day × side, so each label keeps its daily buy/sell counts.
  - **Reconstruction:** the same primary-cell rules and exclusions as the real data. Vault and market-maker
    orders are removed **before** shuffling, so labels are permuted only among eligible flow.
  - **Paper-compatible variant:** no gap rule; a run ends only at a side flip or the day's end. This is reported
    because their rule has no inactivity gap.
  - **Shuffles:** 50 per specification, seeds 20261209 + i. Monte Carlo SE is reported. The run is extended to
    200 if the Monte Carlo SE of Δ exceeds a fifth of its bootstrap SE.
- **Quantity:** Δ(h) = I_real(h) − I_shuffled(h):
  - during execution (at 25 / 50 / 75% of executed quantity);
  - at completion (the 10 s anchor);
  - at the 5.18 decay horizons, with I(h) = ε (p(t) − p₀) / (p₀ σ_D) in σ units.
- **Comparability:** Δ is computed within Q/V_D quintile × duration tercile cells (calibration cuts from the real
  metaorders), and also reweighted so that the shuffled cell weights equal the real ones. Cell counts are
  reported.
- **Reading:**
  - Square-root dependence in shuffled metaorders is evidence consistent with a mechanical interpretation.
  - A real-minus-shuffled difference may reflect information in coherent programmes, or differences in trading
    pattern (shuffled runs have random timing).
  - Complementary evidence only; not causal identification, and not a bound on the information component.
- **Interpretation rule (user, 2026-12-10; 5.32 C7), frozen:**
  - if real metaorders show significantly higher cost or retention than shuffled ones (the two-way 95% CI of Δ
    excludes 0 at completion, 5 min or 30 min), this is consistent with an information component, or with
    coherent trading patterns;
  - otherwise it is consistent with mechanical impact, but it is not causal proof.
  - The diagnostic runs in parallel and does not block the freeze.
- **Compute:** one reconstruction pass takes the time recorded in `p3_power.json` (shuffle_estimate). 50 shuffles
  × 2 specifications is estimated there, before running.

#### 5.23 Liquidation responses (secondary, quasi-experimental)
- **Fields checked on Apr–May:**
  - `is_liquidation` marks the liquidated side.
  - All 141,576 liquidation trades have exactly two rows, and the liquidated side is always the taker (crossed).
    So every recorded liquidation interacts with the book.
  - Directions are only Close Long / Close Short. One `Net Child Vaults` transfer exists, and is excluded.
  - No backstop (HLP liquidator) transfer is identifiable in this mirror: there is no non-book liquidation row and
    no single dominant liquidator counterparty. If the metadata identifies an HLP liquidator vault among the
    counterparties, its fills are excluded from the impact analysis.
- **Units:**
  - **Event:** consecutive liquidation fills of one address with gaps ≤ 1 s.
  - **Cascade cluster:** events chained within 60 s. Clusters are the bootstrap unit, with day clustering on top.
- **Response:** r(h) after the event, at the 5.18 horizons plus 10 s and 1 min, against the arrival price before
  its first fill.
- **Controls:** 5- and 30-minute pre-event return, vol60, depth5m, and E2's prediction from the event size.
- **Reading:** less discretionary flow, but not random. Liquidations follow adverse price moves (selection on the
  pre-event path), so the pre-event return is a control and the results are descriptive.

#### 5.24 Almgren and participation-sensitive models (secondary comparisons, all under V2)
- **Retained (user, 2026-12-09; 5.29).** Same primary loss as 5.9 (noise-weighted).
- **Comparisons:**
  - E3 vs AL-cal;
  - P-weak vs E2 and P-strong vs E2;
  - P-weak / P-strong vs AL-cal.
- **Same metric and bootstrap** as 5.9, Holm within this secondary family (the five comparisons above).
- **Consistent cost treatment:**
  - every model predicts mid impact (charge), and the same half causal spread is subtracted from every realised
    cost;
  - fees are excluded from both;
  - background drift is not modelled by any model (the pre-start drift is reported);
  - the share of child orders that walked more than one price level is reported. Within-order sweep cost is
    counted in the realised cost, which the simulator would produce from the replayed book rather than from the
    charge.
- **AL-cal:** the temporary term uses clock duration in days (expected market volume V_D·T), which is causal. The
  volume-time variant (actual market volume during execution) is secondary.
- **P-weak / P-strong:** the env's participation charge on the 1-s schedule. Market volume is the decayed tape with
  the metaorder's own fills removed (half-life 20 s, floor 2 BTC).

#### 5.25 Candidate A5 improvements (documented now; implemented only if triggered)
| Candidate | Trigger (all on June–July under Option B, or June–August under Option A) |
|---|---|
| Slow decay component (exponential, power-law / propagator, or two timescales) | 5.32 C4: at 5 min or 30 min the adjusted retention (own flow = 0) differs from E3's by more than its MDE and by ≥ 0.15, the CI excludes 0, and the same holds with external flow also set to 0 |
| Stochastic or distributional own-impact | Coverage or pinball loss poorly calibrated (5.19) **and** a significant size or state slope of r² − b surviving both checks (5.20) |
| Directional state-dependent sensitivity k(z) | P2 or P3 residual bias concentrated in directional-flow, opposite-side-withdrawal or same-side-crowding states; incremental out-of-sample value over E3's inputs |
| Rolling or adaptive amplitude | A systematic residual trend across V1 quarters (Pillar 2) or across holdout months (Pillar 3) |
| Queue-reactive models, Hawkes kernels, reactive agents | Future research; not identified by the current data (snapshots show net liquidity changes, not individual cancel and replenish events) |

- **Added by 5.36 (user, third review):**
  - **Amplitude level (scalar reduction):** triggered by R1 (U < 1 and U_ref < 1). The level is not HL's λ̂. It is
    chosen from causal-response evidence (Pillar 2, D1), with HL's upper bounds as constraints. **5.37 freezes the
    source:** k_R1 = 0.364 from Bybit FIT-a burst responses (F2), checked against U_ref, confirmed on Bybit V2
    and on HL 2025-12-15..2026-03-31.
  - **Conditional amplitude (execution style or state):** triggered by R2 (U < 1, U_ref ≥ 1 and the reference
    cell's λ significantly above the rest's). Under R3 (mechanism unresolved), both variants are evaluated side
    by side.
  - Neither is selected automatically. Both need the confirmation below.
- **At most one or two** substantive changes, ranked by the size and economic importance of the demonstrated
  weakness.
- **Directional sensitivity: no double counting.**
  - The model would be R = a·g(z) + k₀ σ_D √(Q/V_D) [1 + β f(z)] + ε.
  - Only the quantity-dependent term is applied as synthetic own-impact. The independent pressure term a·g(z) is
    already in the replayed prices.
- **Adaptive parameters:** the update rule, lookback and hyperparameters are frozen before evaluation, and every
  update uses only information available at the time.
- **Confirmation:** a candidate passes A5 only on the reserved data (Bybit V2; HL August under Option B, or
  2025-12-15..2026-03-31 under Option A), scored once.

#### 5.26 Scope of claims
- **Three distinct targets:**
  - **empirical response prediction:** Pillar 2 price responses;
  - **execution-cost prediction:** Pillar 3 costs;
  - **causal identification of own impact:** none of these establishes it.
- **The claim is consistency across imperfect evidence:** raw and pressure-controlled responses, TWAP intent and
  outcomes, hidden metaorders, identity shuffling, liquidations, cross-exchange transfer, and sensitivity to
  plausible impact assumptions.
- **Not in scope:** a fully generative simulator, and RL-based market participants.

#### 5.27 Amplitude discrepancy: diagnostics before any recalibration (user, 2026-12-09)
- **The discrepancy:** on April–May the noise-weighted E2 amplitude (the V2 scalar) is well below 1 (0.39,
  two-way SE 0.11, clustered). No recalibration of the simulator follows from it before these diagnostics
  are reported.
- **(a) Taker share.** taker_share = Q / (Q + the master's maker BTC volume during [t₀, t_end]). Strata:
  aggressive-dominant (≥ 0.8), mixed (0.2–0.8), passive (< 0.2). The amplitude is estimated in each, and the
  aggressive-dominant stratum is the reference, because there the master's own passive fills cannot offset the
  measured cost.
- **(b) Pre-start drift.** Amplitude by 30-min pre-start drift tercile (calibration cuts), in all metaorders and
  within the aggressive-dominant stratum.
- **(c) Survivorship (TWAPs with intent).** Completed, incomplete / failed, other-status and missing-intent TWAPs
  are all included. The cost is the implementation shortfall against the **intended** size, with the opportunity
  cost of the unfilled part at the planned end (5.5; Perold 1988). The E2 amplitude uses the intended size, for
  each population and for completed + incomplete pooled.
- **Values** (complete mapping; `p3_power.json`, `amplitude_diagnostics`; SEs two-way, by cluster and day):

| Stratum | n | Clusters | Amplitude (SE) |
|---|---|---|---|
| All | 51,188 | 3,447 | 0.39 (0.11) |
| Aggressive-dominant (taker share ≥ 0.8) | 34,732 | 2,877 | 0.34 (0.10) |
| Mixed (0.2–0.8) | 14,344 | 880 | 1.09 (0.87) |
| Passive (< 0.2) | 2,112 | 48 | 1.9 (6.6) |
| Pre-drift tercile 1 / 2 / 3, all | about 17,060 each | — | 0.29 (0.09) / 0.34 (0.10) / 0.52 (0.14) |
| Pre-drift tercile 1 / 2 / 3, aggressive-dominant | 12,074 / 11,930 / 10,728 | — | 0.25 (0.09) / 0.31 (0.11) / 0.44 (0.13) |

- **TWAPs with intent** (complete `twapHistory` pull; `p3_power.json`, `twap_intent`). Cost is the implementation
  shortfall against the intended size (5.5); the E2 amplitude uses the intended size and planned duration:

| TWAP population | n | Masters | Fill ratio p50 (p10–p90) | IS, bp: p50 (p10, p90) | Fee p50, bp | E2 amplitude (SE) | Kish n_eff |
|---|---|---|---|---|---|---|---|
| Completed (finished) | 5,374 | 911 | 1.00 (1.00–1.00) | +0.12 (−19.0, +18.6) | 4.3 | 0.28 (0.11) | 1,173 |
| Incomplete / failed (terminated, error) | 5,266 | 796 | 0.20 (0.02–0.74) | +1.03 (−40.8, +45.3) | 4.3 | 0.36 (0.22) | 878 |
| Completed + incomplete, pooled | 10,640 | 1,229 | — | — | — | **0.31 (0.09)** | 1,866 |
| Missing intent (execution only, against the first fill) | 4,536 | 64 | not defined | +0.26 (−13.7, +15.0) | 3.8 | 0.20 (0.21) | 361 |
| Other status | 0 | — | — | — | — | — | — |

  - **Counts** (BTC TWAP ids filled in April–May, after the vault and market-maker exclusions): finished 5,560,
    terminated 4,415, error 1,082, no record 4,670. 12 were excluded for a first fill more than 60 s after the
    announcement; none were triggered. The rest of the drop to the n above is the shared sample rules: the
    first calibration day (spread lookback), a planned end after May, the venue-pause windows, and no last trade
    within 10 s before the announcement.
  - **Missing intent** is concentrated: 4,536 TWAPs from 64 masters. Of the 2,560 pulled accounts, 219 hit the
    API's 2,000-record limit, and 97 of them have their oldest returned record after 1 April 2026, so their
    April–May records were cut off. Their intended size is unknown, so they are scored on executed size.
- **Reading:** these analyses help explain the discrepancy. **They do not isolate causal impact.**
  - The amplitude is not higher in the aggressive-dominant stratum.
  - It rises with pre-start drift, which is consistent with selection on the price path.
  - **Survivorship does not explain it:** charging incomplete TWAPs the opportunity cost of their unfilled part
    gives 0.36 (SE 0.22), and pooling them with completed TWAPs gives 0.31 (SE 0.09). Both are close to the
    completed-only 0.28 and to the hidden-metaorder 0.39.

#### 5.28 Representativeness and the institutional-regime stratum (user, 2026-12-09)
- **Why:** impact depends jointly on size and participation (Zarinelli et al. 2015), so the Hyperliquid sample is
  compared with the simulator's target regime on **joint** distributions, not on Q alone.
- **Bybit benchmark** (`scripts/sim/p3_bybit_benchmark.py`, FIT-a only; output `results/sim/p3_bybit_benchmark.npz`,
  md5 b6f270f1558c0487c88383dd2d382b52, also hashed in `p3_power.json` `inputs_md5`):
  - parent orders of 5, 20 and 50 BTC executed over one 300-s episode;
  - started at every gap-free 5-minute bucket of every FIT-a day (66,930 orders, 78 days).
- **Compared:** Q / V_D, duration, participation, Q / one-side 20-level depth, and maker / taker share.
  - Depth is not comparable across venues: 20 levels span about 2 bp on Bybit (tick 0.1) and about 20 bp on HL
    (tick 1). It is reported with that caveat.
  - HL hidden metaorders are taker runs by construction. Their maker share is measured in the window (5.27). The
    benchmark's maker share depends on the execution policy (Pillar 1).
- **Comparison** (medians; `p3_power.json`, `representativeness`):
  - Q / V_D: 3.9 × 10⁻⁶ on HL against 2.1 × 10⁻⁴ for the benchmark;
  - participation: 0.26% against 7.9%;
  - 31% of HL metaorders lie inside the benchmark's joint range.
- **Institutional-regime stratum (fixed now, before the holdout):** Q / V_D and participation inside the
  benchmark's 5th–95th percentiles ([3.16 × 10⁻⁵, 7.80 × 10⁻⁴] and [0.0077, 0.416]), and duration 60–1,800 s.
  - n = 5,962 metaorders, 314 masters, Kish n_eff 758.
- **Power inside the stratum** (same method as 5.21):
  - P-1: MDE (α = 0.05, June–August) 0.040 against the stratum's MMI_cost 0.081. **Powered against MMI_cost**;
    at the attainable effect (0.013) power is about 15% (5.32 C1a).
  - P-2 / P-3 (Holm's α/2): 0.150 / 0.118. Underpowered.
  - Amplitude: 0.70 (SE 0.20). MDE (α = 0.05, June–August) **0.52**; for the full sample 0.27.
- **Rule:** the stratum is powered for amplitude if its June–August amplitude MDE (α = 0.05, 80% power) is at
  most **0.25** (amplitude MMI, in E2-amplitude units; accepted provisionally by the user on 2026-12-10). For the
  benchmark orders 0.25 is about 0.43 / 0.85 / 1.35 bp of execution cost for 5 / 20 / 50 BTC over 300 s, and the
  stratum's MDE of 0.52 is about 0.89 / 1.77 / 2.80 bp (5.32; values updated in v6, see there).
  - **If it is not powered, we state that Pillar 3 cannot validate amplitude for the simulator's regime.**
  - **Result on calibration:** 0.52 > 0.25, so under the proposed MMI **the stratum is not powered for
    amplitude.** Pillar 3 cannot validate the amplitude for the simulator's regime. It can still test P-1 there.
  - Stratum results are secondary. They are reported with their MDEs, and are not a second primary test.

#### 5.29 Retained experiments (user, 2026-12-09)
They are kept in this amendment explicitly, because they address the core questions on mechanical impact and
execution speed:
- the identity-shuffling diagnostic, on April–May only (5.22);
- the Almgren comparisons (5.24);
- the participation-sensitive variants P-weak and P-strong (5.24).

#### 5.30 Deviations from the pre-registered plan (logged before any holdout outcome)
| # | Deviation | Decided |
|---|---|---|
| D-1 | The arrival-price check: D2 exceeds the pre-set 0.034 bp threshold in one group (0.038 bp, address-level). On the master-level analysis population the pooled bias is +0.037 bp and the 2 × 2 cells reach +0.072 bp. D2 stays primary; D2-bc added as a sensitivity (5.6, 5.17) | user, 2026-12-09 |
| D-2 | The primary loss is noise-weighted, (y − ŷ)² / max(b, b_floor), instead of unweighted bps² (5.9) | calibration stage; user, 2026-12-09 |
| D-3 | Testing structure: P-1 is the sole primary test at full α; P-2 / P-3 are secondary with Holm over the two (previously Holm across P-1..P-3) | user, 2026-12-09 |
| D-4 | E3's state is evaluated at t₀ and held, instead of at each fill (5.16) | calibration stage, 2026-12-09 |
| D-5 | Decay claims are limited to 5–30 min; 2 h is reported with its power; 1 day is dropped (5.18) | user, 2026-12-09 |
| D-6 | The pre-set holdout rule (5.21) was written for the earlier testing structure. It is applied as written; the new-structure check (P-1 at α, P-2 / P-3 at Holm's α/2, in both legs) is reported alongside | user, 2026-12-09 |
| D-7 | Mapping coverage: not needed. The final mapping covers 91.7% of taker volume and 95.0% of two-sided volume | 2026-12-09 |
| D-8 | Bootstrap clusters: coordinated masters (sharing exact starts and ends at least twice) are merged into one cluster (5.9) | independent review, 2026-12-09 |
| D-9 | The slow-decay trigger (5.18) is replaced by the conditional response regression rule (5.32 C4) | user, 2026-12-10 |
| D-10 | Robustness requirement: a result is robust only if, with the largest and with the three largest clusters left out, it keeps its sign and stays inside the full-sample 95% CI; effective clusters, leave-out and equal-master results are reported with every result (5.33 C1; it replaces the 5.32 C2 proposal) | user, 2026-12-10 (second review) |
| D-11 | The market-making classification sums fill sizes in exact integer units of 1e-5 BTC (sizes are exact multiples). Parallel floating-point sums are not order-deterministic, and the count flipped between runs (1,354 or 1,355). With exact sums it is 1,358: four masters lie exactly on the 0.70 or 0.10 boundary. None has a metaorder in any sample, so no other value changed | reproducibility fix, 2026-12-10 |
| D-12 | P-1's 95% CI is read for non-inferiority, then superiority (fixed sequence), and equivalence, with the margin m = 0.0625 S2 (5.33 C3) | user, 2026-12-10 (second review) |
| D-13 | The primary test changes from P-1 to E2 (refit) vs E0. Its projected power is below 80% under every candidate estimand, so it is descriptive only. P-1 is a key secondary result (5.33 C2, C3). D-3 is superseded. "No primary confirmatory claim" is superseded by D-17 | user's rule, 2026-12-10 (second review) |
| D-14 | The estimand: (iii), account-balanced within the institutional regime (5.33 C1, 5.36) | user, 2026-12-10 (third review) |
| D-15 | Inference: the two-way block bootstrap of 5.9 is replaced by the two-way CV3 jackknife and the wild cluster restricted bootstrap; the reported CI is their outermost bounds (5.33 C1) | user, 2026-12-10 (second review) |
| D-16 | The × 0.33 E2-amplitude member is added now as a stress scenario; the 5.32 C5 TWAP rule no longer changes the ensemble, and the June–August TWAP amplitude is reported only (5.33 C4) | user, 2026-12-10 (second review) |
| D-17 | Primary question: amplitude transfer under (iii), H₁: λ ≥ 1, rejected iff the reported 95% CI's upper bound U < 1; H₀.₅, H₀.₃₃ and L > 0 are secondary readings of the same interval; E2 (refit) vs E0 and P-1 stay secondary; blind gate, reliability rule, reference cell and rules R0–R4 (5.36) | user, 2026-12-10 (third review), provisional until approval of v7 |
| D-18 | The institutional-stratum bounds use the env's frozen causal V_D on every FIT-a day (benchmark v2); (iii) loses 19 metaorders and gains 1 (5.36) | user, 2026-12-10 (third review) |
| D-19 | The nested amplitude thresholds are read from one interval (family-wise error ≤ 2.5% one-sided, no adjustment) instead of separate Holm-adjusted tests (5.36) | user's question, 2026-12-10 (third review) |

#### 5.31 Freeze conditions (user, 2026-12-09)
The amendment is frozen only after all of these:
1. The metadata pull is complete. The account mapping reaches at least 90% of taker volume, or the shortfall is
   logged as D-7. **Met:** the pull is complete, with no failed item (roles, sub-accounts, vaults, and
   `twapHistory` for all 2,560 TWAP accounts); 91.7% of taker volume.
2. `scripts/sim/p3_calib.py` is rerun on the full mapping (the final power analysis). The pre-set rule is applied
   mechanically, and Dec 2025–Mar 2026 is downloaded only if it selects A. **Met:** the final run
   (`results/sim/p3_power.json`, inputs hashed in `inputs_md5`) reproduces the check run's power values exactly
   and adds the TWAP section. The rule selects A; the 107 days are downloaded and unread. Rerun on 2026-12-10 with
   the pre-freeze checks (5.32): every earlier value is unchanged except the market-maker count (1,358 instead of 1,354; D-11), which affects no sample.
3. The market-maker and vault with / without sensitivity runs are reported. **Met** (5.3, 5.21).
4. An independent code review has been run, and its findings are resolved or recorded.
   - **2026-12-09** (`docs/decisions.md`): no result-changing bug. Fixed: the TWAP status mapping and triggered
     TWAPs, the holdout-period TWAP records, input hashing at the start of the run, coordinated-account clusters,
     the new-structure check's August leg, the arrival-check family and the D2-bc population, and pull
     robustness. Open then: the loss's tail sensitivity (5.9), now settled by C1.
   - **2026-12-10, the pre-freeze checks** (`docs/decisions.md`): no bug that changed an existing number. The
     findings on the decay ratio's SE, own versus external flow, the day-shift baseline, the stored rules text and
     robustness were fixed before the final run. The changes made after that review were reviewed separately.
   - **2026-12-10, the third review's code** (`docs/decisions.md`): no error in λ, its SEs, the decomposition,
     the strata or the benchmark fix. Fixed before the results were used: the Monte Carlo's resampling bias
     (bias-centred; one set of resamples for the whole curve), the statement of which power curve governs (the
     conservative Monte Carlo), and an assert for missing benchmark days. Recorded: the CI's lower bound is
     anti-conservative, and λ depends on the share of one-day masters (5.36).
5. The user reviews the final amendment. On approval it is appended to `docs/sim_validation_prereg.md`, and
   committed and pushed **before any June–August outcome is computed**. **Pending.** The 2026-12-09 open points
   are settled: the loss by the user's C1 rule (floored noise-weighted, 5.32 C1); the amplitude MMI of 0.25,
   accepted provisionally and converted to bp (5.32); the slow-decay trigger, replaced by C4. **Open for the user
   (2026-12-10):**
   - **P-1's reading (5.32 C1a):** (a) as decided; (b) recommended, the same test with a pre-registered
     non-inferiority margin δ = MMI_cost read from the same CI; or (c) E3 vs E0 as the sole primary test.
   - **Weight concentration (5.32 C2):** the recommended robustness requirement (D-10), or a cap on any cluster's
     weight share.
   - **C1 criterion (ii):** keep the 20% tail-share criterion as a reported diagnostic only (recommended), since
     no mean-consistent loss can meet it on this data.
   - **C5:** apply the TWAP rule once, to June–August institutional-bound TWAPs only (recommended).
   - **Settled by the user's second review (2026-12-10; 5.33):** P-1's reading (C3), the weight concentration
     (C1, estimand), and the C5 rule (superseded by C4). The C1 tail criterion stays a reported diagnostic, as
     recommended.
   - **Settled by the user's third review (2026-12-10; 5.36):** the C1 estimand, (iii).
   - **Open (v7):** the user's approval of v7 as the frozen amendment, after the team's challenge in 5.36.
6. Not blocking: the identity-shuffle diagnostic (5.22) runs on April–May in parallel.

#### 5.32 Pre-freeze checks: rules, thresholds and April–May results (user review, 2026-12-10)
- **Scope:** the user's review of 2026-12-10 asked for checks C1–C7 before the freeze. Each has a measurable rule.
  Everything below uses April–May only.
- **Code:** `scripts/sim/p3_calib.py` v3 writes the section `prefreeze_checks` of `results/sim/p3_power.json`. It
  uses a separate random stream (seed 20261210), so every value reported before is unchanged; the run was
  compared key by key with the previous final run (the only change is the market-maker count, D-11, which
  affects no sample). The code was independently reviewed twice before the final run (`docs/decisions.md`,
  2026-12-10).
- **Where April–May settles a question, it is decided here** (user, process item E). Rules that need June–August
  are frozen here and applied once, after the freeze.

##### C1. Primary loss
- **Candidates:** raw squared error in bps²; noise-weighted without a floor (w = 1/b); noise-weighted with the
  floor (w = 1/max(b, b_floor); current, D-2). The choice may use only power and stability metrics.
- **Criteria (user):** (i) P-1 MDE (α = 0.05, June–August) ≤ 0.035; (ii) the top 1% of metaorders carry ≤ 20% of
  the loss; (iii) no single cluster shifts P-1's mean differential by more than half its MDE.
- **Units:** 0.035 is in floored-loss units, and each loss has its own units. Criterion (i) is therefore also
  checked against each loss's own **ex-ante MMI**: a quarter of mean(w ŷ_E2²), the expected gain of E2 over E0 if
  E2 were the true mean. It uses predictions only, not outcomes.
- **Results** (`prefreeze_checks.C1_loss`):

| | Raw bps² | Weighted, no floor | Weighted, floor (current) |
|---|---|---|---|
| P-1 MDE (α = 0.05, June–August) | 0.458 | 0.0185 | 0.0172 |
| Own ex-ante MMI | 0.241 | 0.040 | 0.038 |
| (i) power: MDE ≤ own MMI (literal ≤ 0.035) | fails (fails) | passes (passes) | passes (passes) |
| Kish n_eff (share of n) | 51,188 (100%) | 6,893 (13%) | 10,863 (21%) |
| (ii) top-1% share of E0 loss / of P-1 abs(d) | 35% / 35% | 54% / 48% | 50% / 45% |
| (iii) largest leave-one-cluster-out shift / MDE | 0.45 | 0.38 | 0.36 |
| Institutional stratum: top-1% share | 19% | 19% | 17% |

- **Outcome: no candidate meets all three criteria.** All fail (ii); raw also fails (i). The rule's "neither"
  branch applies:
  - **the floored noise-weighted loss stays primary (D-2);**
  - the tail concentration is reported as a limitation with every result;
  - no further tuning of the loss.
  - Floored is better than unfloored on every stability metric (MDE, n_eff, tail share, leave-one-cluster-out).
- **Challenge: criterion (ii) cannot be met by any loss that scores the mean on this data.**
  - The unweighted squared error already puts 35% in the top 1%. The tail comes from the price noise (jumps), not
    from the weights.
  - Only a bounded-influence loss (for example Huber) reduces it. The scoring functions consistent for the mean
    are exactly the Bregman functions (Gneiting 2011), and Huber is not one of them, so it does not score mean
    cost.
  - **Recommendation:** keep (ii) as a reported diagnostic, not a criterion. In the institutional stratum all
    three losses meet it (17–19%).
- **Huber threshold units:** c = 9.49 applies to the standardised residual u = (y − ŷ)√w, i.e. in units of the
  background-noise SD, not to raw bp errors. Huber stays a pre-registered sensitivity (5.9), not the primary loss.
- **Estimated weights (NIST §4.1.4.3):** weighted least squares assumes the weights are known, or well estimated.
  Ours are ex-ante and model-based (pre-start σ_s², the fill schedule, D2's error variance), never fitted to
  residuals. The floor limits the damage from an underestimated b; the unfloored loss is the sensitivity, and it
  is less stable.

##### C1a. P-1's attainable effect (a challenge to "P-1 is powered")
- **Finding:** E3 and SQ-cal (both under V2) make very similar predictions. The rms of √w (ŷ_E3 − ŷ_SQcal) is
  0.075; the mean absolute difference is 0.06 bp.
- If either model were the true mean, P-1's expected differential would be **mean(w (ŷ_E3 − ŷ_SQcal)²) = 0.0056**
  (institutional stratum 0.0131). P-1's MDE is 0.0172 (stratum 0.040).
- **Power at that effect is about 15%** (stratum also about 15%).
- More generally, if the truth is SQ-cal + k × (E3 − SQ-cal), the expected d is (2k − 1) × 0.0056. **P-1 reaches
  its MDE only if the true state effect is about twice E3's adjustment (k ≈ 2).**
- So "P-1 is powered" holds only against MMI_cost = 0.035. That MMI is a quarter of the E2 vs E0 contrast, and
  it is about six times P-1's expected differential if either model were true. A non-significant P-1 is the expected
  outcome even if E3 is right.
- **Options (open for the user):**
  - **(a)** keep P-1 as decided, and state the attainable effect and its power in 5.9 and 5.21;
  - **(b), recommended:** keep P-1 as the sole primary test at α = 0.05, two-sided (unchanged), and pre-register
    how its 95% CI is read, with a **non-inferiority margin δ = MMI_cost = 0.035** fixed now:
    - lower bound > −δ: E3 is not materially worse than SQ-cal;
    - lower bound > 0: E3 is better (superiority);
    - upper bound < 0: SQ-cal is better; upper bound < −δ: E3 is materially worse.
    - Reading non-inferiority and then superiority from one 95% CI needs no multiplicity adjustment: it is a
      simple closed test (CPMP 2000, §IV.1). The margin must be fixed before the data are seen (§III); it is
      fixed here.
    - Power: if the true d is 0, non-inferiority at δ = 0.035 is shown with probability > 99%. The reading fails
      only if the true state effect runs opposite to E3's adjustment and is larger than it (k below about −1.5).
      It is a weak test, but it gives P-1 a conclusion in both directions.
  - **(c)** make E3 vs E0 (frozen amplitude) the sole primary test and move P-1 to secondary. It has an
    attainable effect (calibration d = +0.142, MDE 0.150, about 75% power), but it tests only that the
    calibrated model predicts better than zero impact, not the state structure.

##### C2. The large clusters
- **Checks:** within-cluster counterparty share; chaining and size distribution; the cluster-threshold
  sensitivity; a day-shift baseline; equal-master weighting; leaving out the largest cluster, and the three
  largest together.
- **Rules (user):** an artefact → fix the clustering and rerun the power analysis; genuine → keep it and account
  for the dependence; a high within-cluster counterparty share → a sensitivity run without within-cluster
  matched trades.
- **Results** (`prefreeze_checks.C2_clusters`):
  - **Threshold sensitivity** (masters linked when they share an exact (t₀, t_end) at least k times): k = 2 gives
    3,447 clusters, the largest with 16,413 metaorders (2 masters); k = 3 gives 3,517, the largest 8,387 (1 master);
    k = 5 gives 3,650; k = 10 gives 3,897.
  - **Largest cluster:** 2 masters with 8,387 and 8,026 metaorders. They are joined by one link: exactly 2 shared
    exact groups (3 in all, all on the same side, none a single-block metaorder). There is no chaining. The two
    split at k = 3, and each would then be the largest cluster on its own. Merging them is conservative: one
    resampling unit instead of two.
  - **Third cluster:** 502 masters, 4,112 metaorders, 48,549 linked pairs. One pair shares up to 18 groups, and one
    master links to up to 363 others. All shared groups are on one side. This is coordination, or a common reaction
    at sub-second precision. It carries 0.07% of the primary weight.
  - **Day-shift baseline** (20 draws; pairs that drew the same shift are dropped and the count rescaled): 0 linked
    pairs, against 48,636 observed. The links are not chance. Whole-day shifts break any coincidence at
    millisecond precision, so this does not separate coordination from a shared reaction.
  - **Same-second comparison:** 568 groups and 50,085 linked pairs at 1-s resolution, against 441 and 48,636 at
    exact timestamps. The coincidences are almost all exact.
  - **Counterparties** (maker side found for 100% of kept taker volume): trades against the same master 0.05%;
    other masters of the same cluster 0.19% (0.8% in the largest cluster). Low, so the rule needs no sensitivity
    run.
  - **Cluster sizes:** median 2 metaorders per cluster, p90 12, p99 88, maximum 16,413. 3,429 of the 3,447 clusters
    are single masters.
  - **Weight concentration (new finding):** the largest cluster carries 44.8% of the primary weight. The second (one
    master, 5,798 metaorders) carries 28.2%. **Three masters carry 73% of the weight.** The Kish effective number
    of clusters by primary weight is **3.6** (8.1 by metaorder count), out of 3,447.
  - **Leaving out large clusters** (primary loss; d with SE over two months):

| | All | Without the largest | Without the largest three |
|---|---|---|---|
| n | 51,188 | 34,775 | 24,865 |
| P-1 d (SE); MDE, June–August | +0.003 (0.007); 0.017 | +0.007 (0.007); 0.018 | +0.010 (0.009); 0.023 |
| E2 vs E0 d (SE) | +0.140 (0.057) | +0.087 (0.051) | +0.124 (0.062) |
| MMI_cost (realised) | 0.035 | 0.022 | 0.031 |

  - **Equal weights:** per master, P-1 −0.0006 and E2 vs E0 +0.019; per cluster, −0.0005 and +0.025.
- **Decision:** the clusters are genuine, so they are kept as they are (no artefact; the one weak link merges
  two masters, which is conservative). The counterparty share is low, so no sensitivity run is needed, and the
  deferred counterparty-network baseline is not justified.
  - **Accounting for the dependence:** the inference is already clustered by master and day. But with about 3.6
    effective clusters, cluster-robust inference can be unreliable when a few clusters dominate (MacKinnon,
    Nielsen & Webb 2023). The bootstrap SEs and MDEs of the primary loss may be optimistic, and the primary
    evidence comes mostly from three accounts.
  - **Pre-registered (recommended):**
    - the Kish effective number of clusters by weight is reported with every result;
    - the leave-largest-cluster-out and equal-weight-per-master results are reported with every primary and
      secondary result;
    - **a significant P-1 is stated as robust only if, with the largest cluster left out, d has the same sign.**
      Otherwise it is reported as driven by one cluster.
  - **Option (user):** cap any cluster's share of the total weight (for example at 5%). It would reduce the
    concentration, but weights would no longer depend only on b, and it is further loss tuning, which C1's rule
    stops. Not recommended now.

##### C3. NE (naive empirical) diagnostics
- **Question (user):** NE's MDE is about 18 × P-1's. Is this an implementation problem?
- **Checks** (`prefreeze_checks.C3_NE`):
  - **Buckets:** every Q/V_D quintile is populated by construction; training buckets hold 4,281–5,950 metaorders
    (Kish n_eff 580–2,200), test buckets 2,384–10,128. No fallback is used.
  - **Predictions:** NE uses the same y, weights and population as the loss. Its bucket means are −0.79 to
    +1.39 bp, with two-way SEs of 0.34–1.34 bp. E3's predictions have a median of 0.14 bp. The largest jump
    between adjacent buckets (1.5–1.7 bp) is about 1.1–1.3 SE of the difference.
  - **Paired differences (Diebold–Mariano logic):** for a squared loss, d_i = w (ŷ_A − ŷ_B)(2y − ŷ_A − ŷ_B), so
    the spread of d scales with the size of the prediction gap. NE's gap from E3 is 5.1 × P-1's (rms of √w Δŷ:
    0.38 against 0.075). The spread of d is 6.0 × P-1's. The remaining factor of about 3 in the MDE ratio
    (18) comes from stronger clustering of P-2's differences by master and day, and from Holm's α/2 (a factor of
    1.1).
  - The calibration amplitudes inside the NE comparison are the same as in the power analysis.
- **Decision (rule):** no bug, sparsity or fallback; the noise is inherent. **NE is kept, and P-2 / P-3 are
  classified as underpowered** (as pre-registered in 5.9).

##### C4. Decay: conditional response regression (replaces the isolated-only trigger)
- **Specification** (user; `prefreeze_checks.C4_decay_regression`):
  - **Population:** primary metaorders with r(10 s), r(5 min), r(30 min), pre-start drift and σ available, and
    t_end + 30 min before the split boundary.
  - **Regression**, one per horizon h ∈ {10 s (the completion anchor), 5 min, 30 min}: sign-aligned r(h) on a
    constant; E2's predicted completion impact; the master's own subsequent signed flow in (t_end, t_end + h],
    as taker and as maker separately; the external flow (the market's net taker flow without any trade that
    involves the master; a self-trade between two of the master's accounts is removed once); log Q/V_D; log duration; log participation; σ; and the 30-min pre-start drift.
    Flows enter on the square-root scale: sign(f) σ √(abs(f)/V_D) × 10⁴.
  - **Weights:** regression 1/max(V_h, its 5% quantile), with V_h the ex-ante background variance to t_end + h;
    averaging E2 peak / V_h, the same in numerator and denominator (as R(h), 5.18).
  - **Adjusted retention:** the ratio of average predicted responses on the common population, with own flow set
    to 0 and external flow as observed. **Sensitivity:** external flow set to 0 as well.
  - **Inference:** two-way master × day bootstrap with the regressions refitted in every resample (1,000). The SE
    is that of the linearised ratio (N_r − R D_r)/D, because bootstrapping the ratio itself is unstable when the
    denominator is small in a resample (the first version gave SEs in the thousands; fixed before this run).
  - The ratio of averaged predictions, not an average of per-metaorder ratios, follows Mooldijk et al. (2025).
- **Own-flow construction (from the independent review):** a same-side hidden taker fill within 30 min would
  extend the metaorder, because runs are split only at a side flip or a gap over 30 min. So same-direction own
  taker flow after t_end can come only from TWAP, liquidation or vault fills, or after a flip. The master's
  passive fills are own flow (maker column), and the takers who hit them are not external flow.
- **Results:**
  - **Population:** 51,175 metaorders, 3,986 masters.
  - **Re-trading direction** (the master's taker fills after t_end): at 5 min, 43% have none, 5% are in the same
    direction, 19% opposite, 33% mixed; 52% have maker fills. At 30 min: 35% none, 4% same, 12% opposite, 49% mixed;
    61% have maker fills. The mean aligned own net flow, as a multiple of Q, is −4.0 (taker) and +2.0 (maker) at
    5 min, and −18 and +20 at 30 min. These means are dominated by a few very active accounts.
  - **Retention** (SE over two months):

| Horizon | Raw R(h) | Adjusted, own flow = 0 | Adjusted, own = external = 0 | E3 predicted | Adjusted − E3 (SE) | MDE of the difference, June–August |
|---|---|---|---|---|---|---|
| 5 min | 0.70 (0.09) | 0.96 (0.17) | 0.98 (0.20) | 0.92 | +0.03 (0.17) | 0.44 |
| 30 min | 0.59 (0.14) | 0.91 (0.29) | 0.93 (0.34) | 0.93 | −0.02 (0.29) | 0.76 |

  - With external flow also set to 0, the differences are +0.06 (MDE 0.52) and −0.01 (MDE 0.90).
  - **Coefficients:** own taker flow +0.75 at 5 min and +1.00 at 30 min (bp of response per bp of
    square-root-scaled flow); external flow +0.74 and +0.95. Own maker flow −1.0 and −1.3: the master's passive
    fills are trades that others initiate against its quotes, so they carry those traders' price pressure. Setting
    own flow to 0 removes those trades as well; the external-flow sensitivity brackets this.
  - **Donier & Bonart isolation** (descriptive): 1.2% of the population qualify (610 metaorders, 132 masters). Raw
    retention there is 0.24 (SE 0.25) at 5 min and −0.28 (SE 0.43) at 30 min, against E3's 0.91 / 0.92 on the same
    subset. Selecting on the post-execution market flow makes this subset's retention low by construction. Only
    its SEs are cited: its two-month variance exceeds the one-month average, so the A + B / K scaling gives no
    useful MDE.
  - **Power (checked first, as the user asked):** the June–August MDE of the difference is 0.44 at 5 min and 0.76
    at 30 min, about 3–5 times the 0.15 threshold. **The decay comparison is not powered for 0.15.**
  - **Reading:** the fall in raw retention (0.70 / 0.59) is consistent with the master's own later trading. With
    own flow set to 0, the adjusted retention (0.96 / 0.91) matches E3 (0.92 / 0.93), but the CIs are wide
    ([0.62, 1.29] and [0.35, 1.48]).
  - **Decision on April–May:** E3 is not falsified at detectable effect sizes, and slow decay is not an A5
    candidate on calibration evidence.
- **Rule for June–August (frozen), replacing the 5.18 trigger:** slow decay stays an A5 candidate only if, at
  5 min or 30 min, all of these hold:
  - the adjusted retention (own flow = 0) differs from E3's predicted retention by more than its June–August MDE
    and by at least 0.15;
  - the two-way 95% CI of the difference excludes 0;
  - the same direction, with a difference of at least 0.15, holds with external flow also set to 0.
  - Otherwise E3 is kept, and the result is stated as "not falsified at detectable effect sizes".
- **Reading:** observational. Subsequent trading is endogenous, so the adjusted retention is not an isolated
  causal retention. The Donier & Bonart isolation subset is descriptive only.

##### C5. TWAP evidence
- **Reported separately** (`prefreeze_checks.C5_twap`): completed, incomplete / failed, missing intent, and
  completed + incomplete pooled. For each: intended against executed quantity and duration; implementation
  shortfall split into execution and opportunity cost (Perold 1988); pre-start drift; maker / taker.
- **Results (April–May):**
  - All 2,935,820 BTC TWAP fills in April–May are taker fills (no maker rows), so the master's passive fills
    cannot offset a TWAP's measured cost.
  - Completed (5,374): executed duration / planned 1.00 (p10–p90 1.00–1.01); opportunity cost 0 by
    construction; weighted mean IS +0.21 bp.
  - Incomplete / failed (5,266): executed duration / planned 0.18 (median; p10–p90 0.003–0.74); weighted mean IS
    +0.24 bp, of which opportunity cost +0.22 bp.
  - Pooled amplitude 0.31 (SE 0.09), 95% CI [0.13, 0.49].
  - **Pre-start drift:** amplitude 0.28 / 0.36 / 0.24 by tercile (SEs 0.29 / 0.13 / 0.20). There is no rising
    pattern, unlike hidden metaorders (0.29 / 0.34 / 0.52, 5.27).
  - **Comparability with the simulator's targets:** only 9% of TWAPs fall inside the institutional bounds (5.28).
    Their median participation is below 0.1%. Inside the bounds: n = 966, 220 masters, amplitude **0.22
    (SE 0.21), 95% CI [−0.18, 0.62]**.
- **Rule (user):** if the CI lies entirely below 0.5 with comparable targets, add a × 0.33 E2-amplitude member to
  the Part B impact ensemble as a sensitivity scenario; otherwise keep the ensemble.
- **Frozen specification:**
  - comparable targets = TWAPs inside the institutional bounds of 5.28: Q/V_D on the intended size, executed
    participation, and planned duration 60–1,800 s;
  - completed + incomplete pooled, implementation shortfall against intended size;
  - noise-weighted WLS amplitude through the origin, two-way bootstrap SE (2,000 resamples), normal 95% CI.
- **April–May:** the pooled CI lies below 0.5, but the targets are not comparable. In the comparable subset the
  CI includes 0.5. **The rule does not fire on April–May; the ensemble stays as it is.**
- **June–August (recommended):** apply the frozen rule once to June–August institutional-bound TWAPs only (out
  of sample). With three months the CI half-width is expected to be at least about 0.3, so the rule fires only
  if the amplitude is about 0.2 or lower.

##### C6. E0 comparisons
- **Clarification:** "E2 does not beat zero" referred to the amplitude-refit cross-fit under the unweighted bps²
  loss (d = −0.14, SE 1.64).
- **Results** (`prefreeze_checks.C6_E0`; d > 0 favours the model; SE over two months):

| Model vs E0 | Amplitude refit, all | Amplitude refit, institutional | Published amplitude (no refit), all |
|---|---|---|---|
| E2 / SQ-cal | +0.140 (0.056) | +0.324 (0.197) | −0.200 (0.218) |
| E3 | +0.142 (0.056) | +0.309 (0.191) | −0.295 (0.219) |
| E3, Bybit reference | +0.137 (0.054) | +0.320 (0.188) | +0.023 (0.102) |
| SQ-pub | +0.140 (0.056) | +0.324 (0.197) | +0.083 (0.084) |
| AL-pub | +0.068 (0.027) | +0.301 (0.152) | −112 (52) |
| P-weak | +0.143 (0.058) | +0.326 (0.193) | −0.299 (0.262) |
| P-strong | +0.149 (0.060) | +0.324 (0.184) | −0.711 (0.427) |

- **Reading:**
  - With the amplitude refit, every model beats E0 on calibration (z ≈ 2.5).
  - Without a refit, a model beats E0 in expectation only if its fitted amplitude a exceeds 0.5. With prediction
    x and truth a x, the gain over E0 is (2a − 1) mean(w x²).
  - Observed: E2, E3, P-weak and P-strong (a = 0.29–0.43) lose; E3 with the Bybit reference (0.49–0.58) ties;
    SQ-pub (0.58–0.66) does slightly better (not significant); AL-pub (0.02) loses badly. **Zero-refit failure is the amplitude
    discrepancy (5.27), not a new problem.**
- **Rule (user, frozen):**
  - calibration stage: if amplitude-refit models had failed to beat E0, we would investigate before the freeze.
    They do not fail, so nothing is triggered.
  - holdout: any failure against E0 is reported as it is; follow-up is exploratory only.
- **Total-cost targets:** wherever a target includes non-impact components (half spread, fees), E0 keeps those
  same components and sets only impact to zero.

##### C7. Identity shuffle: interpretation (frozen in 5.22)
- If real metaorders show significantly higher cost or retention than shuffled ones (the two-way 95% CI of Δ
  excludes 0 at completion, 5 min or 30 min): consistent with an information component (or with coherent
  trading patterns). Otherwise: consistent with mechanical impact, but not causal proof.
- It runs on April–May in parallel and does not block the freeze.

##### Amplitude MMI in bp (user item B5; `results/sim/p3_amp_mmi_bp.json`)
- The amplitude MMI of 0.25 (E2-amplitude units), converted to bp of execution cost for the benchmark orders. The
  orders are parent orders executed over one 300-s episode on FIT-a days, with E2 cost = (2/3) × 1.396 × σ_D
  √(Q/V_D) × 10⁴. Values are day medians (p10–p90 across the 79 days). **Updated in v6:** σ_D and V_D are now the
  env's frozen causal values (`results/t20_impact_calib.json`, which include the January history), as the
  independent review of 2026-12-10 (evening) found; v5 recomputed them from the F2 extracts alone (78 days,
  costs 0.3–0.7% lower):

| Parent order | E2 cost, bp | MMI 0.25, bp | Stratum amplitude MDE 0.52, bp | Full-sample amplitude MDE 0.27, bp |
|---|---|---|---|---|
| 5 BTC | 1.70 (1.33–2.20) | 0.43 (0.33–0.55) | 0.89 | 0.46 |
| 20 BTC | 3.41 (2.67–4.41) | 0.85 (0.67–1.10) | 1.77 | 0.92 |
| 50 BTC | 5.38 (4.22–6.97) | 1.35 (1.05–1.74) | 2.80 | 1.45 |

- The MMI is kept at 0.25: a quarter of E2's predicted cost, about 0.4–1.3 bp for these orders. The stratum
  cannot detect less than about 0.9–2.8 bp, so it is not powered for amplitude (5.28).

##### Deferred (user, item D)
- A counterparty-network or randomisation baseline: only if C2 justified it. **It did not** (see C2).
- A propagator model: an A5 candidate only if C4 leaves a weakness.
- Alternative decay forms: A5, only if triggered.
- Before any RL training on a changed impact model: a check for profitable round trips (Gatheral 2010).
- Hawkes models: future work (Bacry & Muzy 2014; Bacry, Mastromatteo & Muzy 2015).

#### 5.33 Part A review of 2026-12-10 (second): decisions, checks C1–C5 and frozen rules
- **Scope:** the user's review "Part A validation: decisions and open questions before the Pillar 3 freeze"
  (2026-12-10). One iteration on C1–C5. C1–C3 use April–May only; C5 uses Bybit FIT-a only. Where April–May
  settles a question it is decided here. Where it does not, the uncertainty is stated and nothing is added.
- **Code** (independently reviewed before the results were used; `docs/decisions.md`, 2026-12-10 evening):
  - `scripts/sim/p3_estimand.py` (C1–C3) → `results/sim/p3_estimand.json`. It reads only the April–May primary
    table built by `p3_calib.py` and `results/sim/p3_amp_mmi_bp.json` (md5s in `inputs_md5`). Seed 20261211,
    9,999 bootstrap replications.
  - `scripts/sim/p3_estimand_sizes.py` → `results/sim/p3_estimand_sizes.json`: who carries the weight under each
    estimand, and a cluster-robust SE of the refit amplitude.
  - `scripts/sim/p3_magnitude.py` (C5) → `results/sim/p3_magnitude.json`. Bybit FIT-a days only.
  - `scripts/sim/p3_amp_mmi_bp.py` v2 → `results/sim/p3_amp_mmi_bp.json`: σ_D / V_D are now the env's frozen causal
    values (review finding); the bp conversions in 5.28, 5.32 and here use it.

**What changed in our understanding (user, 2026-12-10):**
- Pillar 3 cannot discriminate model structures (F-40). State-dependent structure is studied mainly on Bybit
  (Pillar 2).
- The concentration of weight in three accounts (73%) is a structural design problem, not only a limitation to
  report.
- Decay is uninformative (5.32 C4). E3's decay is retained, not validated.
- The TWAP institutional subset cannot resolve the amplitude (5.32 C5).
- Pillar 3 cannot validate the amplitude at our order sizes (5.28).
- "Realism" means backtesting execution strategies more realistically than replay does. Conditional response
  curves and strategy-level evidence are added (D1 and D2, 5.34).

**Decisions (user, 2026-12-10):**

| Item | Decision |
|---|---|
| Estimand | Account-balanced weighting is evaluated once on April–May (C1) and adopted if it meets the criteria |
| Primary test | E2 (amplitude refit on April–May) vs E0, out of sample on June–August, subject to power and inference (C2). E2 because it is the deciding environment |
| P-1 | Key secondary: superiority plus a non-inferiority / equivalence analysis (C3). It is no longer the sole primary test (D-3 superseded; D-13) |
| P-2 / P-3 | Secondary and underpowered (unchanged) |
| × 0.33 member | Added now, as a stress scenario (C4) |
| E3 decay | Retained; the evidence cannot show a weakness |
| Simulator changes before A4 | None |

##### C1. The estimand
- **Note (v7):** the (iii) and (i)-institutional values in 5.33 use the v1 institutional flag. 5.36 gives them
  with the v2 flag (benchmark with the env's frozen V_D).
- **Candidates.** Each keeps the amplitude refit inside the April ↔ May cross-fit, as in `p3_calib.py`.
  d > 0 favours the model.
  - (i) **current:** the floored noise weight w (5.9);
  - (ii) **account-balanced:** noise weights within each master, and equal total weight per master
    (w′ = w / W_master × W / M);
  - (iii) **account-balanced within the institutional regime** (5.28);
  - also reported: (i) within the institutional regime.
- **Estimates** are in ratio form, θ = c Σ w l / Σ w, with c fixed on the full sample. Leave-out estimates are
  therefore on the same scale as the full estimate.
- **Inference (frozen; it also applies to June–August, D-15):**
  - two-way (cluster × day) CV3 jackknife, V_G + V_H − V_GH with the maximum fallback (summclust eq. 34;
    MacKinnon, Nielsen & Webb 2023b), t with min(G, H) − 1 df;
  - wild cluster restricted bootstrap (WCR): Rademacher weights, one dimension at a time (clusters, then days),
    two-way CV1 t-statistic, CI by test inversion, B = 9,999 (MacKinnon, Nielsen & Webb 2021; 2023a);
  - **reported CI:** the outermost bounds of the jackknife CI and both bootstrap CIs;
  - **agreement:** the ratio of the wider to the narrower of the jackknife CI and the wider bootstrap CI;
  - a bootstrap CI narrower than 0.8 × z × the CV1 SE, or with a non-contiguous acceptance set, is flagged (too
    few effective clusters in that dimension). On April–May it flags 13 of 112 intervals, all under (i), (i)-
    institutional or (ii), none under (iii). The reported CI uses the outermost bounds, so a collapsed bootstrap
    CI cannot narrow it.
- **Results, E2 vs E0 (refit)** (`p3_estimand.json`):

| Estimand | Metaorders / masters | Effective clusters (Kish, by weight) | Largest cluster's weight | θ | Jackknife 95% CI | WCR 95% CI, clusters / days | Width ratio | Without largest 1 / 3 | Reliable |
|---|---|---|---|---|---|---|---|---|---|
| (i) current | 51,188 / 3,986 | 3.6 | 44.8% | +0.140 | [−0.004, 0.283] | [0.009, 0.364] / [0.049, 0.240] | 1.24 | +0.107 / +0.160 | **No** (clusters) |
| (ii) account-balanced | 51,188 / 3,986 | 62.1 | 12.6% | −1.239 | [−3.12, 0.64] | [−2.94, 0.51] / [−3.08, 0.50] | 1.05 | −1.286 / −1.303 | Yes |
| (iii) account-balanced, institutional | 5,962 / 314 | 310.1 | 0.6% | −0.153 | [−0.395, 0.089] | [−0.375, 0.071] / [−0.385, 0.087] | 1.02 | −0.152 / −0.153 | Yes |
| (i), institutional | 5,962 / 314 | 1.5 | 81.7% | +0.324 | [−0.34, 0.99] | [−0.20, 1.02] / [0.20, 0.45] | 1.08 | +0.126 / +0.087 | **No** (clusters) |

- **The user's rule, applied:** (ii) and (iii) meet every reliability criterion: at least 30 effective clusters,
  widths within 25%, and a leave-three-largest shift below half the CI half-width. (i) fails on effective
  clusters (3.6). The institutional regime has adequate master coverage (314 masters, 310 effective). So the
  rule says: **adopt account-balanced weighting as primary, and keep (i) as secondary.**
- **Which account-balanced variant (a challenge: the rule does not say).** Who carries the weight
  (`p3_estimand_sizes.json`; weighted medians):

| Estimand | Q (BTC) | Duration | Q / V_D | Weight on Q ≥ 5 BTC | Weight on institutional | Weight on masters with ≤ 3 metaorders | Refit amplitude λ (SE) |
|---|---|---|---|---|---|---|---|
| (i) | 0.16 | 15 s | 5.4 × 10⁻⁶ | 8% | 6% | 4% | 0.39 (0.07–0.10; unreliable: 3.6 effective clusters) |
| (ii) | 0.026 | 23 min | 9.3 × 10⁻⁷ | 7% | 4% | 61% | −0.96 (0.37–0.46) |
| (iii) | 4.7 | 6.2 min | 1.7 × 10⁻⁴ | 48% | 100% | 79% | −0.10 (0.22–0.23) |
| (i), institutional | 2.4 | 2.9 min | 8.9 × 10⁻⁵ | 26% | 100% | 4% | 0.70 (0.09–0.34; one account holds 82%) |

  SEs: clustered as the inference above (coordinated-account clusters and days); the range gives the cluster
  jackknife and the two-way CV1.

  - **(ii) changes the population**, not just the weighting. Its median metaorder is 0.026 BTC, and
    61% of its weight sits on masters with at most three metaorders. Its refit amplitude is
    negative: across small accounts, realised costs run against the square-root prediction. That is the
    selection and pre-start drift of 5.27, not impact. It is not an estimand about orders like ours.
  - **(iii) matches the benchmark orders.** Its median Q / V_D of 1.7 × 10⁻⁴ is close to the 20-BTC benchmark's
    2.1 × 10⁻⁴ (C5), and its p10–p90 (4.2 × 10⁻⁵ to 5.9 × 10⁻⁴) spans the 5–50 BTC range.
- **Recommendation, open for the user (5.31):** **(iii) as the primary estimand**, (i) secondary (continuity with
  5.9), (ii) reported as descriptive. This applies the user's rule (account-balanced, reliable, adequate
  institutional coverage) and picks the variant whose population matches the simulator's target orders. The
  alternative is (ii), the rule read literally. The choice was made after seeing April–May results for all
  candidates; its stated reason, the population, is a design property and does not depend on June–August.
- **Robustness (the user's definition; frozen; replaces the proposal in D-10):** a result is robust if, with the
  largest and with the three largest clusters (by weight) left out, it keeps its sign and stays inside the
  full-sample 95% CI. Magnitude and uncertainty are always reported. On April–May, E2 vs E0 (refit) and P-1 are
  robust under (i), (ii) and (iii). P-1 under (i)-institutional changes sign.
- **Finding (F-44):** the HL amplitude depends on whose metaorders carry the weight: 0.39 (i), 0.28 without its five
  largest masters, 0.70 in the institutional regime under (i) (one account), −0.10 under (iii), −0.96 under (ii).
  The weight concentration is therefore not just a precision problem. It decides what the amplitude means.

##### C2. Primary test: E2 (refit) vs E0, out of sample
- **Meaningful effect (frozen):** the out-of-sample gain of the frozen April–May refit when the true amplitude is
  a* = max(λ, 0.25), with 0.25 the amplitude MMI: δ* = (2a* − λ) λ S2, where S2 = mean(w x²) for E2's prediction
  shape x. In bp, a* is E2's cost at amplitude a* for the 300-s benchmark orders.
- **Projection:** three June–August months, the production projection of `p3_calib.py` (5.21), scaled to the
  conservative SE (the larger of the CV3 SE and the wider bootstrap half-width / 1.96).

| Estimand | λ (April–May) | a* | a* in bp, 5 / 20 / 50 BTC | δ* | Projected SE | Power at δ* (CV3-only SE) | MDE (amplitude) |
|---|---|---|---|---|---|---|---|
| (i) | 0.392 | 0.392 | 0.67 / 1.33 / 2.11 | +0.142 | 0.084 | **40%** (57%) | 0.23 (0.50) |
| (ii) | −0.958 | 0.25 | 0.43 / 0.85 / 1.35 | −1.44 | 0.886 | 0% | 2.48 (1.55) |
| (iii) | −0.095 | 0.25 | 0.43 / 0.85 / 1.35 | −0.071 | 0.102 | 0.4% | 0.29 (0.48) |
| (i), institutional | 0.702 | 0.702 | 1.20 / 2.39 / 3.78 | +0.344 | 0.327 | 18% | 0.92 (1.15) |

  - Under (iii) and (ii) the frozen refit is negative, so it is expected to lose to E0 even if the true amplitude
    is 0.25.
  - Under (i), power reaches 80% only if the true amplitude is about 0.55 (0.5: 75%; 0.6: 94%).
- **Rule (user), applied:** power is below 80% under every candidate estimand. **The E2-vs-E0 comparison is
  descriptive only** (D-13). E3 vs E0 is also descriptive. (Superseded in part by 5.36: amplitude transfer is now
  the primary question, D-17.)
- **Zero-refit variant** (Bybit's amplitude, no refit; expected to fail, F-43): (i) −0.200, CI [−1.80, 0.49];
  (iii) −1.49, CI [−2.67, −0.31].
- **What a refit success would show:** that the model form and the local calibration procedure work on HL. It
  says nothing about Bybit's parameters.
- **Frozen descriptive output for June–August** (replaces a test), under the primary estimand:
  - θ (the frozen-refit E2 vs E0) with the reported CI;
  - the June–August amplitude λ_JA (WLS through the origin, same weights) with its two-way 95% CI, read against
    the ensemble amplitudes 1.5, 1 (E2), 0.5, 0.33 and 0 (E0). A member is "consistent" if its amplitude lies
    inside the CI. Statements are limited to "HL institutional metaorders are more consistent with …". There is
    no Bybit claim.
  - For reference, April–May under (iii): λ = −0.10, two-way 95% CI [−0.55, 0.36]. That is consistent with 0 and
    0.33, and not with 0.5, 1 or 1.5. (With the v2 institutional flag and the reported-CI procedure, 5.36: λ = −0.13,
    CI [−0.61, 0.36].)

##### C3. P-1: margin, non-inferiority and equivalence
- **Margin (frozen):** m = 0.0625 S2. This is the squared-error penalty, in the primary loss, of a cost error
  equal to 25% of E2's prediction (the amplitude MMI). In bp of execution cost for 300-s benchmark orders it is
  0.43 / 0.85 / 1.35 for 5 / 20 / 50 BTC. Under (iii) m = 0.078; under (i) m = 0.058.
- **Economic justification:**
  - **Tolerable for ranking strategies.** A uniform 25% amplitude error shifts every strategy's cost by about
    0.8 bp. E2's impact increment over E0 is 3.08–3.28 bp for SWEEP, TWAP, CONST3 and R4 (IMPACT_AUDIT §6.4), so
    the strategies' differences move by at most 0.05 bp (25% of the 0.20 bp spread). That is about one SE of a
    large Part B ranking comparison (an SE of 0.05 bp needs about 1,900 orders).
  - **Not tolerable for absolute cost forecasts.** 0.85 bp is about 10% of the total cost of a 20-BTC order over
    5 minutes (8.9 bp, C5).
  - So P-1 at m can support "E3 and a calibrated square-root law rank strategies alike". It never supports
    "accurate absolute cost".
- **Reading (frozen):** both non-inferiority and equivalence, read from one two-sided 95% CI (EMA/301654/2025
  draft: section 5, both comparisons use the two-sided 95% CI; section 8, the margin is pre-specified).
  - non-inferiority: the lower bound exceeds −m;
  - then superiority, in a fixed sequence at the same α: the lower bound exceeds 0 (CPMP 2000 §IV.1; EMA draft
    section 10: reducing the margin to zero only as a pre-specified, type-1-error-controlled step);
  - equivalence: the CI lies within ±m. Reported from the same CI; Schuirmann's 90% TOST is reported as the
    conventional variant.
- **Power** (three months, d = 0, conservative SE):

| Estimand | m | Largest attainable d | Non-inferiority | Equivalence (95% CI) | 90% TOST | Superiority at the attainable d | April–May CI |
|---|---|---|---|---|---|---|---|
| (iii) | 0.078 | 0.0085 | 61% | 22% | 45% | 4% | [−0.120, 0.048] |
| (i) | 0.058 | 0.0056 | 90% | 80% | 89% | 5% | [−0.038, 0.038] |

- **Pre-registered interpretation (a challenge to "probable equivalence"):**
  - The largest |d| that E3 and SQ-cal can produce, if either is the true mean, is about 9–10 × smaller than m.
    Equivalence at m is therefore expected whenever the CI is narrow enough. It says that E3's state and
    transient structure makes no practical difference to HL cost prediction relative to a calibrated square-root
    law. **It does not validate E3**, and it does not show that the two structures are equal.
  - Under (iii), equivalence has 22% power. Failing to show it would most likely mean the CI is too wide, not that
    the models differ by m.
  - P-1 is a key secondary result; no confirmatory claim rests on it.

##### C4. The × 0.33 ensemble member (frozen now, before A4 and Part B)
- **Definition:** E2×0.33. E2 with amplitude Y × 0.33 = 0.4607 (Y = 1.396, `results/sim/f2_frozen.json`);
  everything else as E2 (integrated charge, causal σ_D / V_D, depletion 0.3 s).
- **Implementation:** one new entry in `MEMBERS` of `benchmarks/t20_members.py` (the existing E2 code with a scaled
  amplitude). No new mechanism and no simulator change.
- **Status:** a stress scenario, not a validated coefficient.
- **Evidence behind it:**
  - pooled TWAP amplitude 0.31, 95% CI [0.13, 0.49] (5.32 C5);
  - hidden metaorders: 0.39 under (i), −0.10 [−0.55, 0.36] under (iii) (C1–C2);
  - Talos's published example is about 0.7 × E2 (C5). The member is a lower stress case, not a central estimate.
- **Ensembles:**
  - **original** = E2, E2×0.5, E2×1.5, E2T, E3, P-weak, P-strong, E2NX (IMPACT_AUDIT §5.5);
  - **expanded** = original + E2×0.33.
- **Part B reporting:** every Part B conclusion is reported under both. "Robust" requires the sign in every member
  of the expanded ensemble. A conclusion that keeps its sign in the original ensemble but not in E2×0.33 is
  reported as "holds only if the impact amplitude is at least 0.5 × E2".
- **Part A envelope (prereg §9):** [E2×0.5, E2×1.5] ∪ {E3} stays the reported envelope. [E2×0.33, E2×1.5] ∪ {E3}
  is reported alongside it.
- **Effect on 5.32 C5:** the TWAP rule no longer changes the ensemble, because the member is added now. The
  June–August institutional-bound TWAP amplitude is reported only (D-16).

##### C5. Economic magnitude (Bybit FIT-a; `results/sim/p3_magnitude.json`)
- **Design:**
  - parent orders of 5, 20 and 50 BTC, buy and sell averaged;
  - started at sampled gap-free 5-minute buckets (hourly; 79 days; 1,892 orders per cell);
  - three all-taker schedules: immediate (one sweep); TWAP of market child orders every 10 s over 5 minutes
    (30 children) or 30 minutes (180 children). All-taker keeps every component mechanical and comparable;
    passive strategies need the simulator (D2);
  - σ_D and V_D are the env's frozen causal values; the participation charge uses the env's decayed market tape at
    each child order (both corrected after the independent review; `docs/decisions.md`).
  - The `definition` field of the output gives every formula.
- **Market context (medians):**
  - σ_D 2.45% per day; V_D 94,290 BTC per day;
  - tape volume 216 BTC per 5 minutes and 1,365 BTC per 30 minutes;
  - opposite-side 20-level depth 7.95 BTC;
  - mid USD 85,811.
- **Table** (medians over orders, bp of the arrival mid). E2's average cost is (2/3) of its peak for every
  schedule; E2's peak equals its terminal (permanent).

| Order | Schedule | Participation | Q / depth | Half-spread | Mechanical | Fee | E2 peak = terminal | E2 average | E3 peak / terminal / average | E2×0.33 average | P-weak / P-strong extra | Total (E2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 BTC | immediate | 2.3% | 0.63 | 0.006 | 0.22 | 5.5 | 2.55 | 1.70 | 2.70 / 2.32 / 1.80 | 0.56 | 0.26 / 1.05 | 7.45 |
| 5 BTC | 5 min | 2.3% | 0.63 | 0.006 | 0.010 | 5.5 | 2.55 | 1.70 | 2.44 / 2.32 / 1.66 | 0.56 | 0.13 / 0.50 | 7.22 |
| 5 BTC | 30 min | 0.36% | 0.63 | 0.006 | 0.002 | 5.5 | 2.55 | 1.70 | 2.37 / 2.32 / 1.59 | 0.56 | 0.06 / 0.23 | 7.21 |
| 20 BTC | immediate | 8.5% | 2.5 | 0.006 | 1.25 | 5.5 | 5.11 | 3.41 | 5.41 / 4.65 / 3.60 | 1.12 | 0.44 / 1.76 | 10.23 |
| 20 BTC | 5 min | 8.5% | 2.5 | 0.006 | 0.037 | 5.5 | 5.11 | 3.41 | 4.88 / 4.65 / 3.32 | 1.12 | 0.24 / 0.96 | 8.95 |
| 20 BTC | 30 min | 1.4% | 2.5 | 0.006 | 0.007 | 5.5 | 5.11 | 3.41 | 4.74 / 4.65 / 3.18 | 1.12 | 0.11 / 0.46 | 8.92 |
| 50 BTC | immediate | 18.8% | 6.3 | 0.006 | 3.25 | 5.5 | 8.08 | 5.38 | 8.55 / 7.35 / 5.70 | 1.78 | 0.56 / 2.24 | 14.30 |
| 50 BTC | 5 min | 18.8% | 6.3 | 0.006 | 0.093 | 5.5 | 8.08 | 5.38 | 7.71 / 7.35 / 5.25 | 1.78 | 0.35 / 1.40 | 11.00 |
| 50 BTC | 30 min | 3.5% | 6.3 | 0.006 | 0.017 | 5.5 | 8.08 | 5.38 | 7.49 / 7.35 / 5.03 | 1.78 | 0.18 / 0.71 | 10.91 |

  - Participation = Q / (Q + tape volume in the window); for "immediate" it uses the 5-minute bucket, for
    reference. Total = half-spread + mechanical + fee + E2 average, per order; the column is the median of the
    per-order totals.
  - The mechanical cost of an immediate sweep has a heavy tail: p90 1.09 / 4.60 / 11.57 bp for 5 / 20 / 50 BTC.
- **Check:** 0.85 bp ÷ 0.25 = 3.4 bp for 20 BTC over 300 s. Confirmed: E2's average cost is 3.41 bp here and as a
  day median (`p3_amp_mmi_bp.json`).
- **By liquidity tercile** (depth5m at the start, with F2's frozen 5-minute cuts 7.66 / 9.99 BTC, also used by D2;
  637 / 621 / 634 orders), 20 BTC over 5 minutes, thin / middle / thick: E2 average 4.18 / 3.38 / 3.02 bp; total
  9.74 / 8.93 / 8.55 bp. Immediate: mechanical 1.99 / 1.16 / 0.80 bp.
- **What the table says:**
  - For all-taker schedules, the taker fee (5.5 bp) is the largest component; E2's impact is second (1.70 / 3.41 /
    5.38 bp); the spread is negligible (one tick is about 0.012 bp).
  - Mechanical slippage matters only for immediate sweeps (0.22 / 1.25 / 3.25 bp). Sliced, it is below 0.1 bp.
  - The amplitude MMI (0.43 / 0.85 / 1.35 bp) is about 6–12% of the total cost of a 5-minute order.
  - P-weak and P-strong add 0.06–2.2 bp, mostly for immediate execution.
- **Talos comparison (qualitative; F1 found no Talos parameters):**
  - Talos's "Crypto Market Impact Model" page: 50,000+ parent and 50M+ child orders, top-60 spot and perpetual
    assets, 50+ venues, June 2024 – July 2025. Cost = spread + impact (a square-root law in participation,
    adjusted by a sigmoid, scaled by σ) + time risk. A journal version is planned.
  - Talos's "Before the First Fill" page gives one BTC example: USD 1 million over one hour (VWAP), total 4.4 bp
    = liquidity cost (spread + impact) 1.8 bp + time risk 2.6 bp, at a participation well under 1%.
  - The same order on Bybit (11.65 BTC at the FIT-a median mid, one-hour TWAP): participation 0.30% of hourly
    volume; E2 average impact 2.60 bp, E3 2.41 bp, E2×0.33 0.86 bp.
  - Reading: E2 is about 1.4 × Talos's liquidity cost; Talos's figure lies between E2×0.5 (1.30 bp) and E2. That
    is no contradiction with the ensemble's range.
  - Talos's figure is a pre-trade model estimate across many venues and order types, not a Bybit measurement, and
    it is one example.
  - Its 1.8 bp includes spread and impact, with liquidity consolidated across more than 50 venues (user, third
    review). So the ratio (Talos ≈ 0.69 × E2) is a plausibility comparison, not a comparable amplitude estimate.
  - It does not make E2×0.33 a central case.

##### Frozen by 5.33 (summary)
- The C1 inference method, the robustness definition and the reported CI (outermost bounds), for every
  June–August Pillar 3 result.
- The estimand: (iii) (user, 2026-12-10, third review; 5.36).
- C2: descriptive only; the June–August output and its reading against the ensemble amplitudes.
- C3: m = 0.0625 S2 under the chosen estimand; NI → superiority in a fixed sequence, equivalence from the same 95%
  CI, the 90% TOST as a variant; the pre-registered interpretation.
- C4: E2×0.33 (Y = 0.4607) and the two-ensemble reporting rule.
- C5: the table, and F2's depth5m tercile cuts (7.66 / 9.99 BTC) for D2.

#### 5.34 Specified now, run in A4: conditional response curves (D1) and a controlled intervention (D2)
Nothing here is run before the freeze, and nothing changes the simulator. June–August HL data are used only
after the freeze. D2 uses Bybit V1 days only. Part B's val and test stay untouched.

##### D1. Conditional response-curve calibration
- **What the existing pillars already cover:**

| D1 element | Covered by | What D1 adds |
|---|---|---|
| Bybit event-response curves by size (T18-style) | Pillar 2: P2-B (bursts; next snapshot, 1, 5, 60 and 300 s; size / touch buckets) and P2-D (state terciles), V1 | The curve read as a whole with the D1 rule below, per bucket; size scaling across buckets |
| Bybit participation and duration dependence | P2-A (1- and 5-minute buckets; participation buckets of §8) | The D1 rule across participation buckets and between the 1- and 5-minute scales |
| HL recovery after completion | 5.18 and 5.32 C4 (5–30 min) | Reported in the D1 format only |
| HL trajectory during execution: impact against fraction executed (Donier & Bonart 2015; Zarinelli et al. 2015) | **Not covered** | **New** (D1-HL-T) |
| HL size scaling | A4's exponent comparison (plan) | Nothing |

- **D1-HL-T (new; descriptive; June–August after the freeze):**
  - population: the primary sample's hidden metaorders (5.5) with duration ≥ 60 s and at least 5 fills, under
    the primary estimand's weights;
  - grid: fraction executed u = 0.1, 0.2, …, 1.0 (by executed quantity), then 5, 15 and 30 minutes after
    completion;
  - empirical amplitude path λ(u) = Σ w x y(u) / Σ w x². Here y(u) is the signed mid-price change (bp) from the
    primary arrival price (5.6) to the time fraction u is reached, and x is E2's terminal prediction (the primary
    loss's shape). A ratio of weighted sums, as in 5.32 C4 (Mooldijk et al. 2025);
  - model paths: each model's predicted path for each metaorder's actual fills (E2: permanent, concave in
    executed quantity; E3: with its transient share and 60-s half-life), aggregated the same way and scaled by
    the empirical λ(1). The shape is compared, not the amplitude (the amplitude is C2's output);
  - bands: two-way (cluster × day) CV3 jackknife 95% CIs.
- **Rule (the user's, made measurable; frozen).** D(u) = empirical λ(u) − the model's path at u, in amplitude
  units, so 0.25 is the MMI. D̄_exec is the weighted mean of D(u) over u = 0.1–0.9; D̄_post is the mean over the
  three post-completion points. Each has a jackknife 95% CI.
  - **"Consistent with empirical average behaviour":** both CIs lie within ±0.25.
  - **Demonstrated weakness (an A5 candidate):** either CI lies entirely outside ±0.25.
  - **Inconclusive:** otherwise. Reported as such.
  - **Not estimable:** if λ(1)'s 95% CI contains 0, the shape is not estimable and is reported as such (on
    April–May this would be the case under (iii)).
- **Bybit:** the same statistics per P2-B size bucket and pooled, with the models' frozen Bybit parameters (no
  refit). Deviations are expressed as a fraction of E2's predicted response at 300 s, so 0.25 is again the MMI.

##### D2. Controlled intervention (Balch et al. 2019, §§2.2–4)
- **Purpose:** whether the choice of impact model changes what a backtest concludes about strategies. It is
  self-injection, so it is **not evidence that any impact model is right** (plan: "self-injection as validation:
  circular").
- **Data:** Bybit V1 evaluation days only (91 days, 2025-08-21..2026-02-28, prereg §2). Prerequisite: daily σ_D
  and V_D for the V1 days, so that `impact_state.causal_sv` runs on them with the frozen T20 definition (a data
  table; no parameter is refitted on V1).
- **Windows:**
  - start s0 at a 5-minute bucket boundary with the next 30 minutes gap-free;
  - stratified by depth5m tercile at s0 (F2's frozen 5-minute cuts, 7.66 / 9.99 BTC; C5);
  - 100 windows per tercile, 300 in total, drawn at random (seed 20261212), at most 2 per day per tercile and at
    least 60 minutes apart within a day. If a tercile has fewer eligible windows, all are taken and the shortfall
    is reported.
- **Grid per window:**
  - sizes 5, 20 and 50 BTC; buy and sell;
  - environments E0, E2, E3, P-weak, P-strong and E2×0.33;
  - schedules: SWEEP at s0 (immediate); TWAP, CONST3 and R4 with a 5-minute horizon; the same three with a
    30-minute horizon;
  - strategies are fixed as in `benchmarks/t20_members.py` (no tuning). Seeds are fixed per window and shared
    across environments (common random numbers);
  - 252 episodes per window, 75,600 in total.
- **Control and impact path:**
  - control = the replay without our order (the historical mid);
  - I(t) = 10⁴ · side · (P_treat(t) − P_ctrl(t)) / P_ctrl(t), at 1-s resolution during execution, and from the
    env's own impact state and decay functions up to 30 minutes after completion;
  - for E2, E3 and E2×0.33, I(t) is an implementation check only: it must equal the model's formula (to
    10⁻⁹ bp); a mismatch is a bug;
  - P-weak and P-strong charge fills and move no price, so they are assessed through costs only. E0's I(t) is 0
    by construction.
- **Evidence:**
  - (i) the env's average I(t) for TWAP orders, by size and horizon, against the D1 curves, with D1's D̄
    statistics (reported; no separate rule);
  - (ii) strategy consequences per (size, horizon, environment): mean IS (bp of the arrival mid, fees included),
    p10 / p50 / p90 / p99, passive-fill share, forced-sweep share, and rankings.
- **Ranking pairs (24 per environment):** within each (size, horizon) cell, TWAP vs CONST3, R4 vs CONST3, R4 vs
  TWAP, and SWEEP vs CONST3.
- **Inference:** paired differences per window (buy and sell averaged), SEs clustered by day, two-sided 5%, Holm
  over the 24 pairs within each comparison.
- **Rules (frozen):**
  - a pair's ranking **differs** between two environments if the point estimates have opposite signs and the
    paired difference-in-differences is significant (Holm);
  - **decision-relevant:** some pair's ranking differs between E0 and E2 or E3. Then impact-aware backtesting
    matters for that decision;
  - **robust:** a pair has the same sign in all six environments, including E2×0.33, and is significant (Holm)
    in E2;
  - **sensitive:** a pair's sign differs among E2, E3, P-weak, P-strong and E2×0.33. It is reported, and no
    Part B claim can rest on it (claims keep their sign in every member).
- **Power and window count:**
  - IMPACT_AUDIT §6.4 (40 FIT orders, 300-s episodes): within an environment, the paired per-order SD of
    R4 − CONST3 and TWAP − CONST3 is 2.2 bp; between environments for the same strategy (E3 − E2) it is
    0.6–1.3 bp;
  - with 300 windows: pair SE about 0.09–0.13 bp, so an MDE (80% power) of about 0.36 bp unadjusted and 0.50 bp
    under the worst Holm step. Difference-in-differences SE about 0.075 bp, so an MDE of about 0.21–0.29 bp;
  - on FIT, E2 moved TWAP − CONST3 from 0.22 to 0.34 bp and R4 − CONST3 from −0.27 to −0.23 bp. Ranking changes at
    5 minutes are therefore not expected;
  - 30-minute SDs are unknown. The smoke run measures them. If the 30-minute pair SD exceeds 4.4 bp (SE above
    0.25 bp with 300 windows), the 30-minute cells are reported descriptively, without ranking claims.
- **Compute:** from T9's timing (about 1.3 s per 300-s episode per worker, about 7.8 s per 30-minute episode),
  about 1,000 CPU-seconds per window. 300 windows take about 83 CPU-hours, about 6.4 hours on 13 workers.
- **D2-T, a matched intervention trace (user, 2026-12-11; part of the smoke run, no separate programme):**
  - **Purpose:** to document how each environment's impact interacts with the replay, beyond costs. Do book
    and trade prices move consistently? Does consumed liquidity persist? Do passive fills, queue position, the
    spread and the agent's observations change?
  - **Design:** the smoke run's 2 windows; a 20-BTC buy; E0, E2 and E3 with common random numbers. Two probes per
    window:
    - (a) SWEEP at s0, then a passive 1-BTC bid at the touch, held for 60 s;
    - (b) the 5-minute TWAP.
  - **Logged at every 100-ms step** (120 s from s0 for probe (a); the TWAP's 300 s for probe (b)):
    - the historical and the view's best bid, best ask and mid; the view's spread;
    - visible size at the best three levels on each side, view and historical;
    - the shift S (ticks) and the outstanding depletion by level;
    - our resting order's absolute and historical-equivalent prices, its queue ahead and its fills;
    - taker fills (price, size) and the synthetic integrated charge;
    - implementation shortfall, split into the fill-price part and the synthetic-charge part;
    - the observation vector.
  - **Reported (descriptive; no rule):** the traces as figures, and a table of checks per environment:
    - whether the tape (other traders' trades) is identical across environments;
    - whether the observation vector is identical (expected, because the features stay historical:
      `src/envs/market_impact.py`, "Known limit");
    - the view's spread against history;
    - the time until the outstanding depletion falls below 10% of the size taken;
    - passive fills and queue position in probe (a);
    - the cost split.
  - The trace states what the simulator does. It is not evidence that it is realistic.
- **Process:** a smoke run (2 windows, with D2-T), an independent review, then the long run.

#### 5.35 Memos (no implementation)

##### E1. Noble, Rosenbaum & Souilmi (2026), arXiv:2603.24137 (§§2.8, 4, 5; App. E)
- **What they do:** a queue-reactive (QR) model for large-tick assets, tested on one US stock (PFE, Databento
  MBP-10); no crypto.
  - §4.1 adds an impact state φ_t = Σ_k G(t − t_k) ε_k √V_k with a power-law kernel G(t) = (1 + t/τ)^(−3/2),
    τ = 50 s. It biases the probabilities of trade sides by e^(m [φ]₊).
  - m is set by matching a published average metaorder profile (TWAP, 10% of hourly volume, 10 minutes): 0.036
    in §4.1 (100,000 paths) and 0.035 in App. D (50,000 paths), a small inconsistency in v1.
  - App. E: maximum likelihood for (τ, β, m) on trade data.
  - §5.2: strategies evaluated with and without self-impact (ε_k = 0 for the strategy's own trades).
- **Validation methods we can adopt now:**
  - the average path over many simulated metaorders against an empirical profile (their Fig. 15). This is D1 and
    D2 evidence (i);
  - the with / without self-impact evaluation. It maps directly onto D2: our E0 is "without", E2 and E3 are
    "with". One difference: in their model impact feeds back into other traders' order flow; in ours it is a
    price offset on a replayed book. D2 therefore measures the cost consequences of an offset model, not of a
    reactive market.
- **A simplified signed-flow feedback with power-law decay on our architecture:**
  - computing φ_t from our own flow is easy. It is a propagator for own impact, i.e. the propagator already
    deferred as an A5 candidate (5.32, "Deferred");
  - their mechanism, biasing other traders' event probabilities, needs an event-level generative model. Our
    replay has none.
- **Obstacle on Bybit BTCUSDT:** the asset suits QR (large tick: the spread is one tick 99.7% of the time).
  Calibration needs event-level order-book messages with queue sizes at each event. We have 100-ms top-20
  snapshots and trades; event timing and cancellations are not observed.
- **Conclusion:** A5 or future work only. The own-flow propagator variant is considered only if D1 or 5.32 C4
  shows a decay weakness.

##### E2. Li et al. (2022), arXiv:2205.13423: can trajectory data improve HL amplitude estimation?
- **What it shows:** a Fisher-information argument that prices during execution, not only the final cost, can
  make impact parameters more efficiently estimable, under Almgren–Chriss and propagator models. It is
  asymptotic, with conditions (Theorem 1), and has no empirical application.
- **Caveats:**
  - the gain comes from the assumed model's structure. Under misspecification, extra efficiency can become bias;
  - the schedule must be exogenous to prices (their Remark 1). HL metaorders are not: 5.27 found pre-start drift
    and selection, and early prices on the path are the most exposed to them.
- **Conclusion:** optional and exploratory. We recommend not adding it to A4: its efficiency gain rests on the
  exogeneity that 5.27 shows is violated. D1-HL-T reports the same trajectories descriptively.

##### E3. An ABIDES-style interactive comparison (later; a Part B robustness benchmark)
- **Why:** Balch et al. (2019) show that replay and interactive agent-based simulation disagree after an order. In
  their event study the replay reverts and the interactive market does not. Our simulator is a replay with
  impact models on top.
- **What it would be:** Part B's final strategies run in an ABIDES-style market (Byrd, Hybinette & Balch 2020)
  with background agents, as a check that rankings hold in an interactive market.
- **Limits:** the background agents are not calibrated to Bybit, so outcomes depend on an arbitrary agent mix. It
  is not validation of our simulator.
- **Conclusion:** Part B robustness only, after Part B's claims are frozen. No Part A role.

##### E4. Hybrid reactive replay: Man AHL (2021) and our data (user, 2026-12-11; assessment, no implementation)
- **What Man AHL describe** ("Simulating Financial Markets at the Atomic Level", Man Group Insights, 16
  September 2021; no author named):
  - historical **market-by-order (L3) messages** replayed through an artificial matching engine (price-time or
    pro-rata priority). Mechanical impact then comes from matching, because simulated orders meet the real
    queue;
  - indirect impact from "simple probabilistic models" of other traders' reactions. The models are not
    specified;
  - a log-log figure in which impact against order size is "well described by a square root", with the formula
    not imposed. The page gives no asset, period, exponent, sample or validation method, labels the figure "for
    illustrative purposes only", and does not discuss double counting.
- **How our replay differs** (`src/envs/market_impact.py`, `src/envs/lob_execution_env.py`):
  - we replay **L2 snapshots** (Bybit: top 20 levels every 100 ms; HL: 20 levels every minute) and trades, not
    messages. Queue position is estimated from depth changes and the tape; cancels are inferred;
  - E0: our taker fills walk the visible book within a step, and the next historical snapshot restores the
    depth. Consumed liquidity does not persist;
  - E2 / E3: the whole book view is shifted against us by S ticks (permanent in E2; in E3, 14% transient with a
    60-s half-life and a state multiplier). Taken liquidity is depleted at its historical price level and refills
    with a 0.3-s half-life. Resting orders are matched against the historical book and tape at p − S, so passive
    fills fall when the price moves away. The integrated charge makes the booked cost equal the square-root
    integral;
  - other traders' flow (volume, timing, direction) is replayed unchanged, and the observation features stay
    historical. It is an impact-adjusted replay, not an interactive market.
- **What a hybrid would add, and what our data can identify:**

| Component | What it does | Identifiable from our data? |
|---|---|---|
| Persistent consumption with state-dependent refill | Liquidity we take stays gone until a refill model restores it | Partly. The net recovery of depth after others' bursts is observable in Bybit's 100-ms snapshots (P2-C measures it on V1). Individual orders and cancels are not |
| Counterfactual price formation | The touch and mid follow the depleted book, so mechanical impact emerges instead of being imposed | Yes, mechanically, given a refill model. But in data the persistent part of impact is mostly indirect (quote revisions, information), which mechanics alone do not produce |
| Incremental reaction kernel | Other participants' extra quote revisions and follow-on flow caused by our orders | Weakly. Calibration would use reactions to others' bursts (Bybit), which mix reaction with information, the same confound as the amplitude. HL's address-level fills show other addresses' follow-on trades, but its 1-minute books cannot show quote dynamics |
| Observations on the counterfactual book | The agent sees the impacted book | Yes; engineering only. It matters for Part B agents that condition on book features |

- **Double counting:** the historical path already contains other traders' reactions to historical flow and
  information. A reactive layer may act only on the difference between the world with our orders and the
  historical one: reactions keyed to our own footprint, never to historical flow (hard rule 9). Joint
  non-linear effects (our order plus a historical burst exhausting a level together) would be handled by the
  mechanical layer only.
- **Validation targets:** the D1 conditional response curves (P2-B by size and horizon, with recovery) and HL
  realised costs. A square-root law that emerges would be tested against them, not assumed. LOB-Bench's point
  applies: a replay matches unconditional statistics trivially, so only conditional responses to injected
  orders are informative. Balch et al. (2019): replay reverts and an interactive market does not, so a hybrid's
  post-trade path must be checked against D1's recovery curves.
- **Challenges (the team's):**
  1. The page shows plausibility, not superior calibration: no asset, period, exponent or validation is given.
  2. Its enabler is message-level data. We have no MBO data for Bybit or HL, so queue position and refill would
     be modelled, not replayed.
  3. A square-root law that emerges from a reaction layer calibrated on others' trades can still mix information
     with impact. Emergence is not causal validity.
  4. More parameters (refill, reaction) against the same empirical targets risks fitting the D1 curves as well
     as E3 does without being more causal.
  5. Man AHL can presumably calibrate reactions to their own orders. We cannot (no live trading; hard rule 1).
- **Verdict:**
  - feasible in pieces on our data, in this order of identifiability: observations on the counterfactual book,
    a state-dependent net refill calibrated on Bybit calibration snapshots, counterfactual price formation, and
    last an incremental reaction kernel;
  - none is on the A4 path, and A4's scope is unchanged. A component is considered only under the research
    priorities after A4 (`docs/plan.md`): if D1 / D2 demonstrate a structural weakness that E2 / E3 cannot
    represent (e.g. post-trade recovery outside D1's rule, or decision-relevant passive-fill effects), the
    identifiable pieces come first. Otherwise hybrid reactive replay stays a future extension, with E2 / E3 as
    interpretable baselines.

#### 5.36 Part A review of 2026-12-10 (third): amplitude transfer as the primary question
- **Scope:** the user's third review (2026-12-10). The user accepts estimand (iii) and provisionally makes
  amplitude transfer the primary confirmatory question, subject to the checks below and to the team's challenge.
  There are no simulator changes and no further broad research rounds; Part A moves on to A4. April–May and Bybit
  FIT-a only. Where 5.36 and earlier sections disagree, 5.36 governs.
- **Code** (independently reviewed before the results were used; `docs/decisions.md`, 2026-12-10, third review):
  - `scripts/sim/p3_bybit_benchmark.py` v2 → `results/sim/p3_bybit_benchmark.npz`: Q / V_D now uses the env's
    frozen causal V_D on every FIT-a day (79 days; v1 recomputed V_D from the extracts alone, dropped 2025-02-01
    and changed 02-02 and 02-03).
  - `scripts/sim/p3_inst_v2.py` → `results/sim/p3_inst_v2.npz`: the institutional flag under the unchanged 5.28
    rule with the v2 benchmark. It checks that the v1 benchmark reproduces the stored flag exactly.
  - `scripts/sim/p3_estimand.py` and `p3_estimand_sizes.py` take the v2 flag as an optional input; the reruns
    replace `results/sim/p3_estimand.json` and `p3_estimand_sizes.json`. (i) and (ii) are bit-identical.
  - `scripts/sim/p3_amp_transfer.py` → `results/sim/p3_amp_transfer.json`: λ with the reported-CI procedure, the
    June–August projection and power curve, a Monte Carlo of the actual procedure, the decomposition, the window
    composition and the diagnostics below. Seed 20261212; 9,999 bootstrap replications (999 inside the Monte
    Carlo).

**Decisions (user, 2026-12-10, third review):**

| Item | Decision |
|---|---|
| Estimand | (iii), account-balanced within the institutional regime (D-14 settled) |
| Primary question | Amplitude transfer under (iii): whether E2's Bybit-calibrated amplitude transfers to HL realised costs. Lower thresholds are secondary readings (D-17) |
| Secondary | E2 (refit) vs E0 and P-1 (5.33 C2, C3), unchanged |
| Institutional bounds | Recomputed with the env's frozen V_D (D-18); no other metric tuning |
| A5 | Amplitude level is the leading candidate, but it is not selected before independent validation (5.25) |
| × 0.33 | An empirically motivated stress scenario, not the central causal estimate |
| Simulator changes | None. No further broad research rounds |

**What the amplitude evidence supports (user):**
- It justifies prioritising the amplitude in A5. It does not identify the causal coefficient.
- The sources are not independent, and none is a causal measurement at our sizes:
  - the HL institutional metaorders and the HL TWAPs share one venue and one period;
  - T18's response range (Pillar 2) is an empirical range, not a demonstrated causal bound;
  - Donier & Bonart (2015) studied a different, historical BTC/USD market, with a different response definition;
  - Talos's 1.8 bp is a pre-trade model estimate of spread plus impact, with liquidity consolidated across more
    than 50 venues (5.33 C5). E2's 2.60 bp for the same order makes a plausibility comparison (Talos ≈ 0.69 × E2),
    not an amplitude estimate.

##### What λ measures (frozen)
- **Definition:** λ = Σ w x y / Σ w x² (weighted least squares through the origin) over the (iii) sample.
- **y, the target:** the realised cost of an HL hidden metaorder, in bp, before fees: ε (VWAP / p₀ − 1) × 10⁴ − s / 2.
  - VWAP is over the metaorder's **taker fills only**. Metaorders are taker runs (5.2); the master's maker fills
    during [t₀, t_end] are in neither Q nor y. Their share is the taker share, Q / (Q + maker BTC).
  - p₀ is the last trade strictly before the first fill (D2, 5.17); s is the causal quoted spread.
  - **Background price movement is not removed.** y contains the market's move during execution, whatever its
    cause, including the traders' own timing and information.
- **x, the prediction:** E2's predicted average cost for the same order, (2/3) × 1.396 σ_D √(Q / V_D) × 10⁴, with
  HL's causal σ_D and V_D. λ = 1 means E2's Bybit-calibrated amplitude transfers; λ = 0 means no cost related to
  E2's prediction.
- **w, the weights:** the noise weights 1 / max(b, b_floor) (5.9, b_floor = 0.4118 bp², frozen), rescaled so that
  every master has the same total weight within the institutional regime (5.28 rule, v2 bounds).
- **Scale in bp:** λ × 1.70 / 3.41 / 5.38 bp is E2's average cost at amplitude λ for 5 / 20 / 50 BTC over 300 s
  on Bybit (5.32). For example, λ = 0.5 is 1.70 bp for 20 BTC.
- **What it is not:** λ is a realised-cost amplitude for HL institutional-regime taker metaorders. **It is not the
  causal Bybit impact coefficient.** Realised costs include selection (when and why traders trade), and the venue
  is Hyperliquid. Allowed claim: "E2's amplitude does not transfer to the realised taker costs of HL
  institutional-regime metaorders." Not allowed: "Bybit's impact is lower than E2", or "E2 is wrong".

##### The primary test (frozen)
- **Data:** June–August, estimand (iii). The reported 95% CI for λ uses 5.33 C1's procedure (two-way CV3
  jackknife t-interval; WCR on days and on account clusters; outermost bounds). U and L are its bounds.
- **Primary hypothesis:** H₁: λ ≥ 1, i.e. E2's amplitude transfers. Rejected iff U < 1.
- **Secondary readings of the same interval:**
  - H₀.₅: λ ≥ 0.5, the previous ensemble's lower member. Rejected iff U < 0.5;
  - H₀.₃₃: λ ≥ 0.33, the current stress member. Rejected iff U < 0.33;
  - L > 0: a positive realised amplitude.
- **One interval, not Holm (user's question):**
  - The nulls are nested: H₁ ⊂ H₀.₅ ⊂ H₀.₃₃.
  - A true H_c can be rejected only if U < c ≤ λ, which requires U < λ. That has probability at most 2.5%
    (one-sided), whichever c are true.
  - So one interval controls the family-wise error at 2.5% for all three readings without adjustment. It gives
    the same decisions as a fixed-sequence test (1, then 0.5, then 0.33, each at 2.5%).
  - Holm would test the first hypothesis at α/3, losing power with no gain in error control.
- **What a rejection challenges:**
  - rejecting H₀.₅ challenges the previous ensemble's lower member, not the current ensemble, which contains × 0.33;
  - only rejecting H₀.₃₃ puts the whole current ensemble above the data, and then only for HL realised costs.
- **Blind gate:** before any June–August cost statistic is looked at, (iii) must have at least 30 effective
  clusters and at least 100 masters, computed from membership and weights only.
- **Reliability:** 5.33 C1's rule, applied to λ (the width ratio of the jackknife and bootstrap intervals at most
  1.25, and the leave-three-largest-clusters shift below half the CI half-width).
- **If the gate or reliability fails:** Pillar 3 is estimation-only (R0 below).
- **Code for June–August:**
  - The table is built by `p3_calib.py`'s table code, changed only in its date window. It uses the frozen
    exclusion lists, mapping, b_floor, D2-bc corrections, benchmark v2 and 5.28 rule.
  - λ, U, the reference cell and the rule outcome come from `p3_amp_transfer.py`'s functions with the constants
    frozen here.
  - Any code change needed to read the new window is independently reviewed and logged before the first
    June–August cost is computed.

##### Sample after the volume fix (the checks the user asked for)
- **Benchmark v2:** 67,788 orders on 79 days (v1: 66,930 on 78). Bounds: Q / V_D 3.16 × 10⁻⁵ to 7.74 × 10⁻⁴ (v1
  upper 7.80 × 10⁻⁴); participation 0.00773 to 0.418 (v1 0.00768 to 0.416); duration 60–1,800 s.
- **Membership:** 5,944 metaorders, 313 masters, 311 account clusters, 60 days (v1: 5,962 / 314 / 312). 19 rows
  left (14 at the new participation floor, 5 at the new Q / V_D cap) and 1 entered; one master left.
- **Effective clusters (Kish):** 309 on the estimand's weights, 176 on λ's weights (w x²). Effective days: 41.
  The largest cluster has 1.4% of λ's weight.
- **Account / day dependence:** the two-way variance equals the day-clustered one. V_G = 0.85 V_H and
  V_GH = 0.85 V_H, so V_G + V_H − V_GH falls below V_H and the max rule applies. Day-level dependence dominates;
  account clustering adds little beyond it.
- **λ on April–May:** −0.125, reported 95% CI [−0.61, 0.36].
  - Jackknife [−0.61, 0.36]; WCR on days [−0.61, 0.36]; on clusters [−0.59, 0.33]. No degenerate flag.
  - Without the largest / three largest clusters: −0.131 / −0.132 (robust). Reliable under the C1 rule.
  - April −0.31, May +0.16.
- **5.33's (iii) results with the v2 flag** (`p3_estimand.json`; they replace the (iii) values in 5.33, which used
  the v1 flag):
  - E2 vs E0 (refit): θ −0.187, CI [−0.47, 0.10] (5.33: −0.153, CI [−0.39, 0.09]);
  - P-1: −0.045, CI [−0.136, 0.045];
  - zero-refit: −1.55, CI [−2.78, −0.32];
  - C2 power 0.3%;
  - C3: m = 0.077; power for non-inferiority 55%, equivalence 10%, TOST90 34% (5.33: 61 / 22 / 45%; the projected
    SE rose from 0.035 to 0.037, and equivalence power is very sensitive to it near the margin);
  - reliable; 309 effective clusters. The C1 decision string is unchanged.

##### Power curve (user)
- **Analytic projection.**
  - SE_JA = 0.216: the two-way CV3 SE projected to three months by p3_calib's rule. A = 0, i.e. the
    month-to-month variation is not persistent. The result is scaled by the reported interval's upper reach
    (× 1.01). t on 91 df.
  - The user's 0.19 is the simple √(60 / 92) scaling of the two-month SE. The production rule gives more because
    May's single-month variance is 2.5 × April's.
- **Monte Carlo of the actual procedure** (revised after the independent review).
  - **Design:** 1,000 pigeonhole resamples. Each draws account clusters (311 draws) × days (92 draws, the
    June–August length) from April–May, recomputes the weights, and computes the reported CI (jackknife + WCR with
    B = 999 on both dimensions, outermost bounds).
  - **One set of resamples gives the whole curve.** The procedure is translation-equivariant: replacing y by
    y + δx moves λ̂ and both bounds by exactly δ.
  - **Bias-centring:** re-balancing on a resample under-represents the masters that trade on only one day, so the
    resampled λ̂ averages 0.046 above λ̂. The curve is centred on the true λ.
  - **Results:** the SD of λ̂ is 0.25. The mean jackknife SE inside resamples is 0.30, and it is correlated −0.60
    with λ̂: a low λ̂ comes with a wide interval.
  - **Interval misses:** the upper bound falls below the truth in 0.2% of resamples (nominal 2.5%), so the tests
    of H_c are conservative. The lower bound lies above the truth in 3.9%, so the L > 0 reading is
    anti-conservative.
  - **Day-block resamples** (days drawn, clusters kept) give an SD of only 0.12, against the projected SE of
    0.19–0.22 and the pigeonhole's 0.25. Drawing days does redraw the one-day masters inside them, but
    re-balancing then cancels the effect: every master gets the same total weight, so a day drawn twice adds
    nothing to its masters. Each master is simply present or absent, and the scheme understates even the
    day-clustered variance (mechanism confirmed by the independent review's rebuild). It is reported as a
    rejected diagnostic, not a power model.
- **Which curve governs:**
  - the pigeonhole Monte Carlo is the pre-registered power statement, and it is pessimistic. It counts both
    dimensions' variance without subtracting their intersection, so its SD of λ̂ (0.25) exceeds the projected SE
    (0.19–0.22), and the interval inside resamples is wider still (mean SE 0.30);
  - the analytic projection is the optimistic reference. It assumes a fixed SE and April–May's composition.

| True λ | Reject H₁ (λ ≥ 1): analytic / MC | Reject H₀.₅: analytic / MC | Reject H₀.₃₃: analytic / MC |
|---|---|---|---|
| −0.10 | 99.9% / 98.9% | 79% / 50% | 50% / 19% |
| 0.00 | 99.6% / 97.6% | 63% / 31% | 32% / 8% |
| 0.10 | 98.5% / 94% | 45% / 16% | 18% / 3% |
| 0.20 | 96% / 85% | 28% / 7% | 8% / 1% |
| 0.33 | 87% / 64% | 12% / 2% | 2.3% (size) / 0.2% |
| 0.50 | 63% / 31% | 2.3% (size) / 0.2% | 0.3% / 0% |
| 1.00 | 2.3% (size) / 0.2% | 0% / 0% | 0% / 0% |

  - For comparison, the user's H₀.₅ figures (SE 0.19, normal) are 88 / 56 / 35 / 14% at −0.10 / 0.10 / 0.20 /
    0.33.
  - **Reading:** H₁ is well powered if the true λ is at most about 0.2 (at least 85% even in the conservative
    Monte Carlo). At the stress member (0.33) it is 64–87%. H₀.₅ and H₀.₃₃ are underpowered unless λ ≤ 0. They
    are secondary readings, as the user proposed.

##### Window composition: λ depends on the share of one-day masters (found by the independent review)
- In (iii), 178 masters trade on only one April–May day; they hold 57% of the weight and have λ = −0.49, CI
  [−1.34, 0.34]. The 135 multi-day masters hold 43% and have λ = +0.34, CI [0.03, 0.66]. Difference −0.83, CI
  [−1.69, 0.03].
- Because (iii) gives every master equal weight, λ depends on the mix of occasional and repeat traders. That mix
  depends on the window's length: a master who trades once a month is a one-day master in a one-month window but
  not over three months. λ_JA can therefore move without any change in behaviour. (5.37: on April–May, longer
  windows gave lower values, so the direction is not established; a window-invariant sensitivity is added.)
- This does not change the test. Both groups lie below 1 on April–May. It is reported, not corrected (no metric
  tuning): June–August reports the two groups' λ and CIs descriptively, and H₁'s reading for multi-day masters as
  a sensitivity.

##### Decomposition of the change from (i) 0.39 to (iii) −0.13 (user)

| Change | Balance first | Filter first | Shapley average |
|---|---|---|---|
| Account balancing | −1.35 | −0.83 | **−1.09** |
| Institutional filter | +0.83 | +0.31 | **+0.57** |
| Total | −0.52 | −0.52 | −0.52 |

- Account balancing drives the change. The institutional filter moves λ up.
- The earlier positive estimates rest on one coordinated cluster:
  - under (i) it holds 42% of λ's weight (λ 0.34 without it);
  - under (i)-institutional it holds 75% (0.70, or 0.36 without it).
  - Under (iii) the largest cluster holds 1.4%.
- Two masters hold 78% of (iii)'s rows (2,545 and 2,067 metaorders). Balancing gives each 1/313 of the weight.

##### Diagnostics within (iii): taker share and pre-start drift (5.27's frozen cuts; April–May; descriptive)

| Stratum | n | Masters | Share of λ's weight | λ | Reported 95% CI |
|---|---|---|---|---|---|
| Aggressive-dominant (taker share ≥ 0.8) | 3,023 | 284 | 85% | +0.09 | [−0.33, 0.52] |
| Mixed (0.2–0.8) | 2,693 | 60 | 15% | −1.37 | [−3.20, 0.46] |
| Passive (< 0.2) | 228 | 3 | 0% | not estimable (2 clusters) | — |
| Drift tercile 1, against the trade (median −29 bp) | 2,050 | 171 | 32% | −0.59 | [−1.54, 0.35] |
| Drift tercile 2, middle (−1.4 bp) | 2,110 | 165 | 29% | +0.06 | [−0.64, 0.74] |
| Drift tercile 3, with the trade (+25 bp) | 1,784 | 163 | 38% | +0.13 | [−0.68, 0.94] |
| Aggressive × drift tercile 1 | 1,063 | 154 | 29% | −0.53 | [−1.61, 0.54] |
| **Aggressive × drift tercile 2 (reference cell)** | 1,087 | 152 | 26% | **+0.26** | **[−0.28, 0.81]** |
| Aggressive × drift tercile 3 | 873 | 146 | 31% | +0.54 | [0.01, 1.08] |

- **Differences** (two-way delete-one-cluster jackknife): aggressive − rest +1.47, CI [−0.40, 3.33]; drift
  tercile 3 − tercile 1 +0.72, CI [−0.46, 1.91]; reference cell − rest +0.52, CI [−0.33, 1.38]. None is
  significant.
- **Reading:**
  - The negative overall estimate comes partly from mixed-taker-share metaorders and partly from contrarian
    timing (drift against the trade). Neither difference is significant.
  - In the reference cell (aggressive-dominant, middle drift), λ = 0.26 with upper bound 0.81, still below E2's
    amplitude. On April–May, the discrepancy against H₁ survives the execution-style and state checks. It does
    not survive them against H₀.₅.
  - Within the aggressive stratum, λ rises with drift (−0.53 / 0.26 / 0.54), as in 5.27. That is consistent
    with selection on the price path.
  - **Taker share, by construction:** y covers taker fills only, so passive fills cannot lower y directly. They
    enter through masters who also quote during the metaorder (taker share < 0.8), whose crossings may be
    opportunistic. That is what the taker-share split tests.
  - Selection and endogeneity caveats apply to every conditional comparison. The strata are defined by the
    traders' own choices and by the price path.
  - The lower bound of the reported interval is anti-conservative (Monte Carlo above). The aggressive × tercile 3
    interval [0.01, 1.08] should not be read as evidence of a positive amplitude.
- **Projected power in the reference cell** (P(U_ref < 1); SE_JA 0.230 analytic):
  - analytic 90% if the cell's true λ is 0.25, 85% at 0.30, 57% at 0.50;
  - conservative Monte Carlo 61% / 56% / 35%.
  - In the cell the interval's asymmetry reverses: the upper bound misses the truth in 1.2% of pigeonhole
    resamples and the lower bound in 0.3%, with the SE correlated +0.29 with λ̂. Both are within 2.5% plus
    Monte Carlo error, but U_ref is less conservative than U (0.2%).
  - So a true R1 situation like April–May's (0.26) is read as "U_ref ≥ 1" 10–40% of the time. The rules below
    therefore do not treat U_ref ≥ 1 alone as evidence of a conditional mechanism.

##### If–then decision rules (frozen; user, refined after the April–May data)
Inputs, all on June–August under (iii) with the reported 95% CI:
- U, for all metaorders;
- U_ref, for the reference cell (taker share ≥ 0.8 and the middle 30-min drift tercile, 5.27's cuts);
- D_ref, the 95% CI of the reference cell's λ minus the rest's (two-way delete-one-cluster jackknife).

- **R0, uninformative:** the blind gate or the reliability rule fails.
  - Pillar 3 is estimation-only: λ_JA and its CI are read against the ensemble amplitudes (5.33 C2), with no
    confirmatory claim.
  - No other hypothesis is substituted.
- **R1, scalar amplitude candidate:** U < 1 and U_ref < 1. Amplitude level becomes the A5 priority (a scalar
  reduction).
  - The level is not set to HL's λ̂. That is a realised-cost amplitude that includes selection, and it may be at
    or below 0, which no causal impact level can be.
  - Candidate levels are chosen in A5 from evidence on the causal response (Pillar 2's Bybit responses, D1), with
    HL's upper bounds (U, U_ref) as constraints. **Made specific by 5.37:** k_R1 = 0.364 (Bybit FIT-a bursts at
    300 s, R-ctl), the U_ref consistency check, and the confirmation on Bybit V2 and HL's reserved period.
  - A candidate passes only on the reserved data (5.25).
- **R2, conditional mechanism:** U < 1, U_ref ≥ 1, and D_ref lies entirely above 0. The discrepancy is
  demonstrably concentrated outside aggressive executions in comparable conditions. A5 investigates the
  conditional mechanism (execution style, taker share, pre-start state), not a global reduction.
- **R3, transfer rejected, mechanism unresolved:** U < 1, U_ref ≥ 1, and D_ref includes 0. H₁'s rejection
  stands, but the data cannot say whether the discrepancy is general or conditional.
  - The expanded ensemble is kept and the uncertainty is reported.
  - A5 may take up the amplitude, but only by evaluating a scalar and a conditional variant side by side.
- **R4, not rejected:** U ≥ 1. E2's amplitude transfer is not rejected. The expanded ensemble is kept and λ_JA is
  reported with its CI.
- **In every case:**
  - × 0.33 stays a stress member;
  - venue differences cannot be tested inside Pillar 3 (one venue), so they stay a caveat in every reading;
  - H₀.₅, H₀.₃₃, L > 0, the multi-day-master reading and λ by month are reported. They shape the A5 constraints,
    but they do not change which rule applies.
- **For reference (April–May, not a test):** U = 0.36 and U_ref = 0.81, which would read as R1.

##### Challenge to the proposed test and rules (the team's, from the data)
1. **Primary threshold.** Prioritising H₁ (λ ≥ 1) is right. It is the only threshold with adequate power. 0.5
   and 0.33 are useful readings of the same interval, not tests that can carry the decision.
2. **A negative realised amplitude cannot be a causal level.** On April–May, (iii)'s λ is −0.13. R1 therefore
   never takes its level from HL's estimate. It uses HL only as an upper constraint.
3. **"Passive execution" needs reframing.** y has no maker fills, so the relevant mechanism is concurrent quoting
   by the same master. The reference cell excludes it (taker share ≥ 0.8).
4. **"Survives the diagnostics" needs a power check.**
   - The reference cell has about a quarter of λ's weight, so P(U_ref < 1) is 57–90% analytic and 35–61%
     conservative for a cell λ of 0.25–0.50.
   - A missing rejection in the cell is weak evidence. So "driven by composition" (R2) needs a significant
     difference, and the in-between case is R3 (inconclusive: keep the ensemble), as the user's rules intend.
   - The cell cannot resolve 0.5 at all: P(U_ref < 0.5) is 17% (analytic) at a cell λ of 0.26.
5. **The estimand depends on window length.** One-day masters (57% of the weight, λ −0.49) and multi-day masters
   (λ +0.34) differ, so λ_JA can move without any behavioural change (5.37: on April–May, longer windows gave
   lower values; the one-day share stayed at 56–57%). This does not threaten H₁ (both groups are below 1), but it is a property of (iii) to state, not a
   result.
6. **The power statement must be conservative.**
   - The analytic SE (0.216) ignores that the interval widens when λ̂ is low (correlation −0.60), and it assumes
     April–May's composition.
   - The conservative Monte Carlo is lower: for H₁ at λ = 0.33 it gives 64% against 87%.
   - The user's 0.19 is optimistic for both reasons.
7. **Venue.** No Pillar 3 analysis can separate venue differences from selection. Every reading keeps the caveat,
   and R1's A5 candidate must also pass on Bybit's reserved data.
8. **Composition across months.** April and May already differ (−0.31 vs +0.16; May's variance is 2.5 ×
   April's). The CI absorbs this; λ by month is reported descriptively.

##### Part B (user)
- Fees will probably stay a major driver of Part B. But an impact uncertainty of 1–3 bp can still change strategy
  rankings when earlier improvements were fractions of a basis point.
- Passive fill probability, adverse selection, deadline risk and maker / taker fees therefore stay central. Part B
  is reported under both ensembles (5.33 C4).

##### Frozen by 5.36 (summary)
- The λ definition; H₁ as the primary hypothesis; H₀.₅, H₀.₃₃ and L > 0 as secondary readings of one interval.
- The blind gate, the reliability rule for λ, the reference cell, D_ref, and rules R0–R4.
- Benchmark v2 and the v2 institutional flag (md5s in `results/sim/p3_amp_transfer.json`).
- The reporting of λ by month, the strata and their differences, the one-day / multi-day split (with H₁'s
  multi-day reading as a sensitivity) and the decomposition, all descriptive.
- The power statement: the conservative (pigeonhole, bias-centred) Monte Carlo; the analytic curve as reference.

#### 5.37 Final conditions before the freeze (user, 2026-12-11)
- **Scope:** the user approved v7 subject to two points (window sensitivity, the source of R1's amplitude level)
  and two confirmations (the λ estimator and upper-tail reliability are documented; R1 does not read
  insignificant subgroup differences as support for a universal scalar). April–May and Bybit FIT-a only. Where
  5.37 and earlier sections disagree, 5.37 governs.
- **Accepted by the user:** estimand (iii); H₁ (λ ≥ 1) as the primary test, with 0.5 and 0.33 as secondary
  readings of the same interval; the conservative simulation-based power statement; rules R0–R4; × 0.33 as a
  stress scenario; no direct calibration of the simulator's amplitude from HL's realised-cost coefficient.
- **Code:** `scripts/sim/p3_window_check.py` → `results/sim/p3_window_check.json` (seed 20261213; B = 9,999). It
  reuses `p3_amp_transfer.py`'s functions and asserts that (iii)'s λ reproduces 5.36.

##### Window sensitivity (user point 1)
- **The window-invariant alternative.** (md) master-day balancing: every (master, day) pair with at least one
  metaorder gets the same total weight, so a master's weight is proportional to its number of active days. If
  activity rates do not change, two masters' relative weights do not depend on the window's length. Under (iii)
  every master present gets the same weight, so the mix of occasional and repeat traders depends on the window.
- **April–May, same sample (5,944 metaorders, 313 masters; median 1 active day, 57% of masters on one day only):**

| | (iii), primary | (md), master-day balanced |
|---|---|---|
| λ | −0.125 | +0.130 |
| Reported 95% CI | [−0.61, 0.36] | [−0.27, 0.53] |
| Two-way CV3 SE | 0.240 (days dominate) | 0.198 (clusters dominate) |
| Effective clusters, estimand weight / λ weight | 309 / 176 | 43 / 62 |
| Largest cluster's share of λ weight | 1.4% | 6.8% |
| Largest master's share of the estimand weight | 0.3% | 5.9% |
| Without the largest 1 / 3 clusters | −0.131 / −0.132 | +0.062 / +0.092 |
| One-day masters' share of λ weight | 56% | 19% |
| Reliable (5.33 C1 rule) | yes (width ratio 1.07) | yes (width ratio 1.12; leave-out shifts 0.07 / 0.04 against a half of the half-width of 0.20) |

- **Window length on April–May** (every window of L consecutive sample days; weights recomputed inside each
  window; means over windows; descriptive, no inference):

| L (days) | Windows | Masters (mean) | One-day share of λ weight, (iii) | Mean λ, (iii) | Mean λ, (md) |
|---|---|---|---|---|---|
| 10 | 51 | 89 | 66% | 0.18 | 0.22 |
| 20 | 41 | 144 | 61% | 0.17 | 0.22 |
| 30 | 31 | 190 | 57% | 0.15 | 0.23 |
| 40 | 21 | 234 | 56% | 0.08 | 0.18 |
| 50 | 11 | 274 | 56% | 0.04 | 0.16 |
| 60 (all) | 1 | 313 | 56% | −0.13 | 0.13 |

- **Reading:**
  - (iii) changes with the window's length. On April–May longer windows gave **lower** values (0.18 at 10 days,
    −0.13 at 60). New occasional masters keep arriving (the master count still rises at 60 days), so the one-day
    share stays at 56–57% from 30 days on. **This corrects 5.36**, which expected λ_JA to move up as one-day
    masters thin out: the direction is not established.
  - (md) varies less (0.22 to 0.13) and has the smaller SE. But it moves weight back to repeat traders (43
    effective clusters by estimand weight instead of 309), partly undoing the account balancing the user
    adopted (D-14).
  - Both reject H₁ on April–May (U 0.36 and 0.53).
- **Decision (frozen):**
  - (iii) stays the primary estimand. The user accepted it; its power analysis and rules R0–R4 are built on it.
    Replacing it now would be a major revision.
  - (md) is the **pre-registered window-invariance sensitivity** for H₁: the same estimator and reported-CI
    procedure, with its own blind gate (5.36: at least 30 effective clusters by estimand weight and 100 masters)
    and the 5.33 C1 reliability rule.
  - **Wording rule:** a rejection of H₁ is called "robust to window-invariant weighting" only if (md) also
    rejects (U_md < 1). Otherwise it is "rejected under the primary estimand; not robust to window-invariant
    weighting". The sensitivity does not change which rule R0–R4 applies.
  - **Composition report for June–August (frozen; next to the April–May values):** masters; active days per
    master (median; share of one-day masters); one-day and multi-day masters' counts, shares of λ weight, λ and
    CIs; λ_md with its CI; the window-length table above, recomputed within June–August (L = 10, 20, 30, 40, 50,
    60 and all 92 days); λ by month.

##### Source of R1's amplitude level (user point 2; frozen)
- **Principle:** HL's realised-cost coefficient never sets the simulator's amplitude. It can be negative, and it
  includes selection (5.36). HL supplies only the trigger (R1) and one consistency check.
- **Where the level comes from:** Bybit, the simulated venue, on calibration data only (FIT-a), from fits that
  are already frozen (`results/sim/f2_frozen.json`, md5 9358a015…, Amendment 4). No V1, V2 or HL data enter the
  level, and nothing is refitted.
- **Which statistic:** SQ-cal (E2's exact functional form, Y σ_D √(Q / V_D), weighted LS through the origin) for
  single aggressive bursts (P2-B) at 300 s on the pressure-controlled target R-ctl: Y = 0.5078. E2's Y = 1.396
  was fitted on 5-minute aggregate flow (P2-A, R-raw; Y = 1.3955 in F2).
  - **k_R1 = 0.5078 / 1.396 = 0.364** (central candidate).
  - **Sensitivity:** the same burst fit on R-raw, 0.5992 / 1.396 = 0.429.
- **The frozen Bybit calibration fits behind the choice** (FIT-a, SQ-cal Y):

| Study, horizon | R-raw | R-ctl |
|---|---|---|
| P2-A, 5-minute aggregate flow | 1.396 | 1.427 |
| P2-A, 1-minute aggregate flow | 1.047 | 1.080 |
| P2-B bursts, next snapshot | 0.432 | 0.401 |
| P2-B bursts, 1 s | 0.691 | 0.594 |
| P2-B bursts, 5 s | 0.764 | 0.622 |
| P2-B bursts, 60 s | 0.712 | 0.568 |
| P2-B bursts, 300 s | 0.599 | 0.508 |

- **Why bursts at 300 s on R-ctl:**
  - E2's 1.396 is the response to all traders' net flow over 5 minutes, which includes flow correlated with
    information and with other traders' reactions. A replay already contains other traders' behaviour, so the
    simulator's own-impact term should be the marginal response to one identifiable order. Single bursts are the
    closest observable analogue.
  - R-ctl removes the move predicted by pressure that existed before the burst (book imbalance, prior flow),
    which the replay also already contains (hard rule 9).
  - 300 s is the longest P2-B horizon, the nearest to the parent orders' durations (Part B's 300-s episodes; HL's
    median 372 s). E2's impact is permanent.
- **What it is not:** a causal coefficient. Bursts can be informed, so R-ctl can still contain information, and
  R-raw can understate where other flow offsets (prereg §1). Bybit's own calibration data give 0.29 × E2
  (bursts, next snapshot) to 1.02 × E2 (5-minute aggregate, R-ctl), depending on the aggregation level and the
  horizon. Choosing the burst level is a
  modelling judgement, stated as such.
- **Known cost:** E2 × k_R1 will under-predict 5-minute aggregate responses (P2-A), by construction. If adopted,
  that is reported as the price of the burst-level choice, not as a new weakness.
- **HL consistency check:** k_R1 is compared with U_ref, the reference cell's upper bound (aggressive executions
  in middle-drift conditions, the HL evidence least affected by concurrent quoting and drift selection). If
  k_R1 > U_ref, the Bybit level conflicts with the cleanest HL evidence: no adoption; the expanded ensemble is
  kept and the conflict is reported. The comparison with U (all metaorders) is reported only. On April–May,
  U_ref = 0.81 and U = 0.36.
- **Confirmation (independent, sealed, scored once; both required):**
  - **Bybit V2** (2026-03-01..08-31, 84 days, reserved; prereg A5 rule): E2 × k_R1 shows no demonstrated slope
    weakness (§11 (ii)) on P2-B at 300 s, on R-raw and R-ctl. The P2-A results are reported.
  - **HL reserved** (2025-12-15..2026-03-31, `data/hl_btc_confirm/`, unread): the (iii) sample is built with the
    frozen June–August pipeline (the same exclusion lists, mapping, b_floor, benchmark v2 and 5.28 rule), and λ
    with the reported CI. Pass iff U_conf < (1 + k_R1) / 2 = 0.682. For amplitude models a·x under the primary
    loss, L(a) − L(b) = (a − b)(a + b − 2λ) Σ w x², so this is exactly "E2 × k_R1 has a lower primary loss than
    E2", one-sided at 2.5%.
  - **If both pass:** E2 × k_R1 becomes the central amplitude candidate for A5. E2 (× 1) stays an ensemble
    member, and × 0.33 stays the stress member. The claim is "more consistent with independent evidence", never
    "correct".
  - **If either fails:** the expanded ensemble is kept and the failure is reported.

##### R1 and subgroup differences (user confirmation)
- R1 needs U_ref < 1: a rejection **inside** the reference cell. That is a positive finding that the
  discrepancy exists for aggressive executions in comparable conditions.
- R1 does **not** read non-significant differences between strata (D_ref, taker share, drift) as evidence that
  the discrepancy is uniform. Their power is low (5.36: P(U_ref < 1) 35–61% in the Monte Carlo), so absence of
  a significant difference is not evidence of homogeneity.
- Under R1 the scalar is the leading candidate because it is the simplest change consistent with rejections
  overall and in the reference cell, not because the strata agree. It is never described as "universal". On the
  confirmation data, A5 reports E2 × k_R1's residual bias by stratum (taker share, drift tercile, the reference
  cell).

##### λ estimator and upper-tail reliability (user confirmation; documented)
- **Estimator:** 5.36, "What λ measures": λ = Σ w x y / Σ w x², with y, x and w defined there; code
  `scripts/sim/p3_amp_transfer.py` (`balanced`, `lam_infer`).
- **Interval:** 5.36, "The primary test" (5.33 C1's procedure). U is the largest of three upper bounds
  (jackknife, WCR on days, WCR on clusters), so the reported upper bound is conservative by construction.
- **Upper-tail reliability, measured:**
  - in the pigeonhole Monte Carlo, U falls below the truth in 0.2% of resamples overall (nominal 2.5%) and in
    1.2% in the reference cell (5.36);
  - on April–May, the three upper bounds are 0.356 / 0.358 / 0.325: upper-reach ratio (largest U − λ̂) /
    (smallest U − λ̂) = 1.07 (md: 1.09).
- **Added to the June–August report (reported, not a gate):** the upper-reach ratio for λ, U_ref and U_md, next
  to 5.33 C1's width ratio. The lower bound stays anti-conservative (3.9%); L > 0 readings keep that caveat.

##### Simulator architecture: a matched E0 / E2 / E3 trace inside D2 (user)
- Added to D2's smoke run (5.34), so no new programme. Specification in 5.34, D2-T.

##### Hybrid reactive replay (user): assessed in memo E4 (5.35)
- Not on the A4 path. The user's ordering applies (`docs/plan.md`, research priorities after A4).

##### Frozen by 5.37 (summary)
- (md) as the window-invariance sensitivity, its wording rule and the composition report.
- R1's level source (k_R1 = 0.364; 0.429 as sensitivity), the U_ref consistency check, and the two confirmation
  tests with their pass rules.
- The R1 reading of subgroup differences; the upper-reach ratio as a reported quantity; D2-T.

#### Freeze record
- **Approved by the user on 2026-12-11**, conditional on 5.37, which these sections meet. Appended to
  `docs/sim_validation_prereg.md` as Amendment 5, committed, tagged `p3-freeze-v7` and pushed before any
  June–August cost was computed.

### Amendment 6 (2026-12-12): the hftbacktest conversion (Pillar 1); written before the full Pillar 1 run

- §14 expects this amendment. §4 says that the data are "converted from our snapshots and tape" and fixes no rule. The
  rules are in `docs/a4_inventory.md`, A-19, and in `scripts/sim/p1_crosscheck.py`. In short:
  - Version 2.4.4, partial-fill exchange, constant order latency, our fees. Queue models: `power_prob(1)` (primary),
    logarithmic, and risk-averse (bracket).
  - Depth events are the differences between our 20-level snapshots. Trades are the tape without RPI trades, at their own
    times.
  - Takers stop at the last visible level, as in our simulator. Sensitivity: they may also take levels that have left the
    visible range.
  - At 100 ms, an order meets the same snapshot on both sides. So the primary comparison does not test latency; only the
    sensitivity does, in which the order arrives exactly 100 ms after it was sent.
- **Reason for an amendment now:** the last two rules replace those of the first version. They were changed after a smoke run
  on 16 of the 316 starts and an independent review. Both bring the two simulators closer together, so both earlier
  rules stay as sensitivities (each changes one rule), and §11's materiality rule is applied to all of them.
- The reviewer had run all 316 starts when this was written, to count defects. They reported counts only, and no comparison
  result over the 316 starts had been read on our side (A-19).

### Amendment 7 (2026-12-14): the A5-C confirmation; written and frozen before any sealed file was opened
- **Approval:** the user approved Track A5-C only, with choices C1–C7 of `docs/a5_protocol.md` §3.2 as recommended
  (2026-12-14). The user's order: prepare the code, have it reviewed independently, freeze it, run each test once, report.
- **On hold until the user's next message:** M0–M7, the data options and every other part of the protocol.
- **Stays sealed:** the order-level data of December 2025 (Zenodo, Albers et al.; `docs/a3_feasibility.md` §2). It was never
  downloaded, and no A5-C script refers to it. Using it after A5-C needs separate approval. The reserved window's own fills
  and one-minute books from 15 to 31 December 2025 are a different data set and belong to the frozen test (5.37).
- **Unchanged:** the candidate (E2 × 0.364), both tests, both limits, estimand (iii), and "both must pass" (5.37).

#### The choices

| | Frozen choice |
|---|---|
| C1 | 5.36's blind gate (30 effective clusters, 100 masters) and 5.33 C1's reliability rule apply to the reserved window. The gate runs before any cost is read. If either fails, the Hyperliquid test is **not passed** and λ is an estimate only. This adds a condition that 5.37 does not state; it can only make passing harder |
| C2 | If E2 × 1 also passes the Bybit test on V2, the candidate may still be adopted, but the report says "the Bybit test was uninformative" wherever the result is quoted |
| C3 | The frozen account mapping and exclusion lists are kept. The mapped share of taker volume is reported; below 90% it is a logged deviation from 5.4 |
| C4 | The Bybit test covers every powered P2-B bucket at 300 s, on R-raw and on R-ctl |
| C5 | 2025-12-15 is history only; scoring starts on 2025-12-16. Nothing after 2026-03-31 is read |
| C6 | With fewer than 18 powered buckets for the candidate on either target, the Bybit test is reported as uninformative, with C2's wording |
| C7 | Seeds and resample counts are those of `p2_score.py` and `p3_holdout.py`. If a run fails after opening, only the error is fixed, the fix is reviewed and logged, and both outputs are kept |

#### Details fixed here, before opening
- **Multiplier and limit:** k_R1 is used unrounded, 0.507809 / 1.396 = 0.36376, as in `p3_holdout.py`. The limit is
  (1 + k_R1) / 2 = 0.68188. 5.37 prints both rounded (0.364, 0.682). The unrounded limit is the stricter one.
- **"E2 × 1 also passes" (C2):** no slope weakness for E2 in any powered bucket, on both targets.
- **Holm step:** A4's primary families (A-7). The broad family is reported beside it.
- **Bybit scope:** P2-B at 300 s (the test) and P2-A at 1 and 5 minutes (reported, 5.37). The other P2-B horizons, the
  D1 curves and the block tables are not computed.
- **Sensitivities cannot change the verdict:** E2 × 0.429 on both tests, and the master-day weighting. A pass is called "robust to
  window-invariant weighting" only if the master-day U is also below 0.68188 and its own gate and reliability rule pass. The
  wording rule of 5.37 for H₁ (U below 1) is unchanged.
- **Hyperliquid scope:** the test; the master-day weighting; one-day and multi-day masters and λ by month (the frozen
  composition items of 5.36 and 5.37); λ and the residual bias by stratum. Rules R0–R4, the U_ref level check, the loss tests of
  5.33, the decomposition and the window-length table of 5.37 are not computed.
- **Residual bias by stratum (5.37):** Σ w (y − k x) / Σ w in bp, with the weights of estimand (iii) and the two-way jackknife
  interval. Descriptive. A positive value means that the model under-predicts the realised cost.
- **Structural check:** before the Hyperliquid table is built, a check of labels and counts looks for: 107 fill and book
  files; every column the code reads, with the type of a seen file; fills, TWAP labels and books on every day; `side` equal to
  buy or sell; exactly one taker row for every maker row; liquidation labels in the window. If it fails, the run stops before any
  cost is computed and the user is asked. Going on then needs a dated amendment and a new tag.
- **Days below 1,430 book snapshots (5.13):** kept and reported, because the frozen June–August pipeline reports this rule and does
  not apply it. Any such day is a logged deviation from 5.13.
- **Buckets with power for E2 but not for the candidate** (protocol §3.2): slope and interval, cost error at the median, bias and
  detectable bias of the candidate are shown, with the label "no power: not a test". They do not enter the verdict.
- **Order of the job:** all blind stages first (Bybit extraction, Hyperliquid table, Hyperliquid gate), then the two tests.
- **One job, results unseen:** the raw outputs are committed before either is read. The logs hold no result.
- **Stopped runs (C7):** a stage that stopped because the machine or the connection failed may be run again on the same commit.
  After an error in the code, only that error is fixed, the fix is reviewed, and the commit gets the next tag
  (`a5c-freeze-v2`, …); v1 is never moved. Finished stages are not run again, unless the reviewed fix changes that stage: then it
  and every later stage that uses its output are run again. First and partial outputs are always kept. Every such event is logged
  in `docs/decisions.md`. While the job runs, nothing in the worktree may change.

#### Code (`scripts/sim/`)

| File | What it does | What is frozen and unchanged |
|---|---|---|
| `a5_common.py` | Constants and the opening guard: a flag, a freeze tag, a clean and pushed `sim-v1` | — |
| `a5_p2_extract.py` | Allows the 96 V2 days | `a4_p2_extract.py`, `p2_extract.py` |
| `a5_p2_score.py` | Adds E2 × 0.364 and E2 × 0.429 and reads off the test | `p2_score.py`, `p2_models.py` |
| `a5_hl_table.py` | Replaces the date window; structural check | `p3_holdout_table.py` |
| `a5_hl_confirm.py` | Gate, λ, reliability, the test, strata | Functions of `p3_amp_transfer.py`, `p3_estimand.py`, `p3_window_check.py` |
| `a5_checks.py` | Known-answer tests | — |
| `a5_report.py`, `run_a5c.sh` | Tables; the single job | — |

#### Known-answer tests on data already seen (2026-12-14, on the frozen files)

| Check | Compared | Differences |
|---|---|---|
| Bybit V1 extraction against A4 | 104 days, every array | 0 |
| Bybit V1 scoring against A4 | 418,658 numbers; the scaled models against E2 (slope / k) | 0 |
| Hyperliquid April–May table | 51 arrays (the Bybit benchmark flag against `p3_inst_v2.npz`) | 0 |
| Hyperliquid June–August table | 51 arrays | 0 |
| June–August λ, interval, strata, composition, master-day | 376 numbers of `p3_holdout.json` | 0 |
| Structural check on 2026-05-22..08-31 | 102 days | passed |

On V1 the candidate has no slope weakness in 36 powered buckets, on both targets (E2: 25 and 24 in 49). These are checks, not
tests: V1 and June–August are the data that suggested the candidate.
