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
