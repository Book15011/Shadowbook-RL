# Simulator validation: pre-registration (Part A, A1)

**Status: DRAFT v0.1, for the user's review. No validation run may start before the user approves this document.**
After approval, changes are allowed only as dated amendments (§14), committed before the data they concern are read.

Hard rules that apply here (CLAUDE.md):
- val, test and the tune confirmation untouched;
- FIT-b contaminated;
- no simulator change motivated by strategy performance;
- no invented numbers;
- claims are worded "more consistent with independent evidence";
- exogenous drift is never counted as our own impact.

Abbreviations:
- **IA** = `docs/IMPACT_AUDIT.md`;
- **F-nn** = `docs/findings.md`;
- **bps** = basis points of the arrival / reference mid.

---

## 0. Decisions this draft asks the user to make

| # | Decision | Proposal in this draft |
|---|---|---|
| D1 | Simulator-validation periods | **V1** = untouched 2024 train days, 2024-04-22..09-29 (102 days), used in A4. **V2** = untouched 2024 train days, 2024-10-01..12-30 (60 days), reserved for the A5 confirmation (§2) |
| D2 | Exclude the 2024 days sampled by T4 / T5 (mid-move and σ statistics, no impact fitting)? | Yes, exclude them (conservative) |
| D3 | Model parameters | Frozen as fitted on FIT-a in T20 (`results/t20_impact_calib.json`), no refit on FIT-a + FIT-b |
| D4 | Thresholds for "better", "weakness" and "validity range" | §11 (these are choices, not data) |
| D5 | Multiplicity | Holm within each pillar × metric family; every comparison reported |
| D6 | Pillar 1 data | Calibration days (FIT-a). Nothing is fitted in Pillar 1, so V1 is not needed. |

---

## 1. The claim and what is estimated

**Target claim (docs/plan.md):** across held-out Bybit market events and real Hyperliquid metaorders, our impact
model predicts realised responses and costs better than zero-impact replay, published square-root models and a
naive empirical baseline, with calibrated uncertainty.

**Estimands.** Historical Bybit data contain no metaorders of ours. What can be measured is the price response to
*market* flow, which mixes the causal effect of the trades with informed flow and momentum (F-10: about half of
the persistent response is explained by pressure that existed before the trade). Two targets are therefore
scored, and neither is called "the" impact:

- **R-raw:** the realised signed mid move after the flow. This is an upper reference for causal impact.
- **R-ctl:** the realised move minus the part predicted by pre-existing pressure, i.e. book imbalance and the
  signed flow in the 5 s and 60 s before the event.
  - The pressure model is a linear regression, fitted on the calibration period only, frozen in step F2 (§12),
    then applied unchanged to V1.
  - R-ctl is a lower reference, to the extent that the controls absorb drift.
- **Consistency band:** a model is **consistent** with a bucket when its predicted bucket mean lies inside
  [CI_low(R-ctl), CI_high(R-raw)].
- **Skill** is scored against R-raw and R-ctl separately. A skill claim needs both.

**Hyperliquid (Pillar 3)** provides reconstructed parent orders, so there the estimand is the parent order's
realised cost and post-execution price path (§6).

---

## 2. Data periods

**Calibration (fitting):**
- FIT = train days 2025-02-01..05-31: FIT-a = Feb–Apr, FIT-b = May.
- 2025-01 train days supply only the causal σ_D / V_D history.
- FIT-b is contaminated for claims (F-18), but may be used for fitting.

**Off limits:**
- val (2025-07-16..08-02), test (2025-08-03..08-20) and tune (2025-06-01..07-15) are never read;
- the scripts assert this.

**Simulator validation: why 2024.** The 2024 part of the train split (2024-04-18..12-30, 246 days) is the only
data that no impact fitting or impact analysis has touched. Its prior uses:
- the earlier L2 / L3 agents trained on all train days (no impact parameters fitted);
- T4 (mid-move sizes) and T5 (signal σ) sampled every third train day up to 2025-05-31: 82 of the 2024 days
  (`benchmarks/t4_moves.py`, `benchmarks/t5_sigma.py`);
- the impact calibration R-013 (`benchmarks/impact_calibrate.py`) used 2025-01-01..05-31 only;
- T18 and T20 used FIT only, with January 2025 as history.

**Proposed split (D1, D2):**

| Period | Window | Untouched days | With 3 prior days within 7 days (needed for causal σ / V) | Use |
|---|---|---|---|---|
| **V1** | 2024-04-18..09-30 | 104 | **102** (2024-04-22..09-29) | A4: Pillars 2 and 4 |
| **V2** | 2024-10-01..12-31 | 60 | **60** (2024-10-01..12-30) | **Reserved.** Read once, only in A5, to confirm any fix. Never read in A4. |

- **Untouched** means a train day that T4 / T5 did not sample. The split file also lists 49 known gap dates
  (2024-05-22..2025-07-14), which have no data.
- V2 lies after V1, so V2's causal inputs may use V1's day-level statistics, never the reverse.
- **Day inclusion** (from timestamps and file presence only, no outcomes): the day has an L2 file and a trade tape,
  and at least 95% of the expected 100 ms snapshots. Days that fail are listed, not replaced.
- **Disclosed differences from the calibration period:** 2024 has a lower BTC price, so one tick is a larger number
  of bps; depth and volume levels differ. **V1 is an out-of-time test, partly out of regime.** The state
  multiplier's references (FIT-a) are deliberately not re-centred on V1.

---

## 3. Models in the bake-off (all frozen before any V1 read)

| Model | Definition | Parameters | Applies to |
|---|---|---|---|
| **E0** | No own impact | — | P2 (predicts 0), P3 |
| **E2** (controlled baseline) | Integrated square-root law, causal σ_D / V_D | y = 1.396 (T20, FIT-a) | P2, P3 |
| E2 ×0.5 / ×1.5 | Amplitude brackets | — | Ensemble envelope |
| E2-taker | Counts taker fills only | — | P3 |
| **E3** | E2 + bounded state multiplier + transient share 0.14, half-life 60 s | y = 1.330 / 0.900 (IA §6.1) | P2, P3 |
| **P-weak / P-strong** | E2 + participation charge | a_bps 0.25 / 1.0, ρ_ref 0.1, β 0.5, half-life 20 s, floor 2 BTC | P3 only (see note) |
| E2-noext | E2 with the forced sweep beyond 20 levels priced at the last visible level | — | P3 sensitivity |
| **Published square root** | I = Y·σ·√(Q/V) | Y from the literature, transcribed at F1 | P2, P3 |
| **Almgren et al. (2005) form** | Permanent and temporary components with their published exponents and coefficients | Transcribed at F1 | P2, P3 |
| **Naive empirical** | The mean realised response by size bucket × horizon | Fitted on the calibration period (F2) | P2, P3 |

**Note on P-weak / P-strong.** The participation term is pure cost accounting: it moves no prices. In Pillar 2,
which scores price responses, P-weak and P-strong are therefore identical to E2 and are not scored separately.
They are scored on parent-order **cost** (Pillar 3). The same holds for E2-noext.

**"Beating E0 alone proves nothing."** E0's skill is reported, but a claim needs a positive comparison against the
published square-root model, the Almgren form and the naive empirical baseline (§11).

---

## 4. Pillar 1: mechanics (hftbacktest cross-check, impact off)

- **Question:** does our matching (book walk, queue position, passive fills from the trade tape, latency, fees)
  agree with an independent backtester on the same data and the same orders?
- **Data (D6):** FIT-a days. Nothing is fitted, so V1 is not needed.
- **Orders:** a fixed, pre-generated set of order sequences, with seeds stated at F2:
  - market orders of fixed sizes;
  - passive orders at the touch held for fixed times;
  - the TWAP and CONST3 schedules.
  - Latency 0 and 100 ms.
- **hftbacktest configuration:**
  - its own queue-position models: a probabilistic queue model, with its risk-averse model as a bracket;
  - the same fees;
  - data converted from our 20-level snapshots and tape.
  - The conversion is part of A2 / A3 and is tested on synthetic data.
- **Metrics:**
  - per-order IS difference (bps);
  - maker-share difference;
  - fill-time difference;
  - queue position at fill;
  - all by order type and size.
- **Interpretation:** a difference is a finding about **both** simulators. It is investigated, not assumed to be
  ours.

---

## 5. Pillar 2: historical responses (Bybit V1)

**Event definitions** are those of T18 / T20, imported from the same code (`benchmarks/t20_impact_calib.py`,
`benchmarks/t18_impact_audit.py`, `src/envs/impact_state.py`), so calibration and validation cannot drift apart.

| Study | Unit | Predictor input | Horizons | Role |
|---|---|---|---|---|
| **P2-A** (primary) | Non-overlapping 1-min and 5-min buckets; the bucket covers intervals (s0, s0+B] and the state is taken at s0 (s0 ≥ 3000) | Signed net taker flow N, gross volume G | End of bucket | The scale our parent orders live at |
| P2-B | Burst events: net taker flow in one 100 ms interval | Signed size | Next snapshot, 1 s, 5 s, 60 s, 300 s | Shape and decay |
| P2-C | Replenishment after bursts: hit-side top-5 depth relative to its pre-event level | — | 0.1, 0.5, 1, 2, 5 s | Validates the 0.3 s depletion half-life |
| P2-D | State dependence: the P2-A and P2-B responses by state tercile | — | As above | Validates E3's multiplier against E2's flat response |

**Model predictions.**
- **Response to a flow:** each model's predicted response to that flow, treated as one parent order. It uses
  causal σ_D / V_D, and for E3 the state at s0 and its transient decay to the horizon. No intercept or drift term
  is added.
- **Depletion recovery:** P2-C uses the simulator's depletion model.

---

## 6. Pillar 3: real metaorders (Hyperliquid; conditional on A3)

- **If A3 says go,** the protocol below is completed in an amendment **before any metaorder outcome is read**. A3
  may count metaorders and check coverage. It may not look at costs or price paths.
- **Reconstruction:** hidden metaorders at the address level, following Barone & Lillo (2026), with their public
  code. Every reconstruction parameter is fixed in the amendment.
- **Split:** chronological. The earlier part is used to fit the naive baseline and the σ / V inputs; the later
  part is **held out** and read once.
- **Predicted vs realised:**
  - the cost of each parent order (VWAP vs arrival mid);
  - the post-execution mid path at fixed horizons.
  - Every model of §3 is evaluated, including P-weak / P-strong and E2-taker.
- **Normalised parameters, compared with Bybit:** exponent, amplitude Y, decay. They are estimated with the same
  code on each venue.
- **If A3 says no-go:** Part A uses Pillars 1, 2 and 4, and the claim is weakened accordingly (docs/plan.md).

---

## 7. Pillar 4: published live evidence

- **Values:** each published value is transcribed at F1 with its citation (paper, table or figure, page) and its
  uncertainty where one is given. **No value is stated in this draft.**
- **Comparisons:**

| Source | Our quantity compared |
|---|---|
| Talos TWAP statistics | Simulated TWAP maker share on V1 days, by participation bucket matched to Talos's buckets (fixed sizes) |
| Albers et al. 2025 (Bybit fills and latency) | Simulated passive fill rates and latency sensitivity under matched conditions, where the paper allows matching |
| Donier & Bonart 2015 | The impact exponent estimated on V1 (P2-A) |
| Zarinelli et al. 2015 | The shape of impact vs participation and duration, and decay (P2-A / P2-B; P3 if available) |
| External 1% depth (e.g. Kaiko), if a citable source is obtained | Implied depth beyond 20 levels under the sweep extrapolation vs E2-noext (F-22). Otherwise reported as **not validated**. |

- **Criterion:** "consistent" means inside the published interval. Where none is given, it means the same sign and
  shape, stated as the weaker check.
- **Mismatch rule:** differences of venue (single venue, perpetual) and period are listed with every comparison.

---

## 8. Buckets (fixed before any V1 read)

| Dimension | Buckets |
|---|---|
| Size (P2-B) | Size / typical touch: < 0.1, 0.1–0.3, 0.3–1, 1–3, 3–10, > 10 (T18). Also BTC: 0.3–1, 1–3, ≥ 3 (T20). |
| Size (P2-A) | Quintiles of \|N\| / V_D on the calibration period (cuts at F2) |
| Participation | P2-A: \|N\| / G (net share of the bucket's volume). P3 and Pillar 4: Q / market volume during execution. Buckets < 1%, 1–5%, 5–10%, 10–30%, > 30%. |
| Spread | 1 tick vs > 1 tick. 1 tick holds 99.7% of the time (F-03), so > 1 tick is reported only if the minimum n is met. |
| Volatility | Terciles of `vol60` (bps per √s). FIT-a cuts 0.6461 / 1.2913 (`results/t20_impact_calib.json`). |
| Depth | Terciles of `depth5m` on FIT-a (cuts at F2) |
| Horizon | P2-A: 1 min, 5 min. P2-B: next snapshot, 1 s, 5 s, 60 s, 300 s. P2-C: 0.1–5 s. |

Each dimension is reported on its own (marginal tables), plus size × one other dimension. There is no combined
score.

---

## 9. Metrics (per bucket, per model, per target)

1. **Bias:** mean(realised − predicted), bps.
2. **MAE and RMSE** (event level).
3. **Calibration slope:** the OLS slope of realised on predicted, with an intercept. 1 is ideal.
4. **Skill vs baseline B:** S = 1 − MSE_model / MSE_B, for each B ∈ {E0, published square root, Almgren form,
   naive empirical}.
5. **Bucket-mean error:** predicted vs realised bucket mean.
6. **Interval coverage:**
   - **(a) Envelope:** the share of buckets whose realised-mean CI overlaps the ensemble envelope
     [E2×0.5, E2×1.5] ∪ {E3}.
   - **(b) Predictive intervals:** the model's mean plus the empirical residual quantiles (10%, 90%) by volatility
     tercile, from the calibration period (frozen at F2). Coverage of realised events, nominal 80%.
7. **Validity range:** the buckets in which no weakness (§11) is found and the minimum n is met.

**Pillar 1 metrics:** §4. **Pillar 3:** metrics 1–7 on parent-order cost and the post-execution path.

---

## 10. Statistics

- **CIs:** 95% percentile bootstrap, resampling **days** (P3: resampling addresses × days, fixed at the P3
  amendment), 2,000 resamples, seed fixed at F2.
- **Minimum n per bucket (proposed):** ≥ 20 days contributing, and ≥ 2,000 events (P2-B) or ≥ 500 buckets
  (P2-A). P3's minimum is fixed in its amendment. Buckets below the minimum are shown greyed and never
  claimed.
- **Multiplicity (D5):** Holm within each pillar × metric family across buckets. Every comparison is reported.

---

## 11. Decision rules (proposed values; D4)

**"Model M predicts better than baseline B" in a bucket:**
- Holm-adjusted skill S > 0, on **both** targets R-raw and R-ctl in P2, or on the realised cost in P3.

**The headline claim of docs/plan.md holds for a pillar when the chosen model** (E2, or a candidate named at F2):
- beats the published square-root model, the Almgren form **and** the naive empirical baseline in the majority of
  the size buckets that meet the minimum n, with no bucket where it is significantly worse than all three;
- and its interval coverage (9.6b) lies within ±5 percentage points of nominal.
- Otherwise the claim is reported as not supported, or restricted to its validity range.

**A weakness** (the only trigger for A5 work) is a bucket meeting the minimum n with any of:
- (i) |bias| CI excluding 0 **and** |bias| ≥ max(0.25 bps, 25% of the realised bucket mean);
- (ii) a calibration-slope 95% CI entirely outside [0.8, 1.25];
- (iii) predictive-interval coverage outside [75%, 85%];
- (iv) skill vs the naive empirical baseline significantly < 0 after Holm.

**A5 rule:**
- a fix is designed on calibration data only;
- the fixed model and the unfixed one are both scored on **V2**, once;
- V1 results are never re-run as if they were fresh.

**Pillar 1 materiality (proposed):** |mean per-order IS difference| ≥ 0.10 bps with its CI excluding 0, or a
maker-share difference ≥ 2 percentage points, gets a mechanism investigation.

---

## 12. Procedure (in order; each step committed before the next)

| Step | What | Data read |
|---|---|---|
| **F1** | Transcribe the published parameters and evidence (§3, §7) with citations, into `docs/sim_validation_literature.md` | Papers only |
| **F2** | On calibration data: bucket cuts, the naive empirical baseline, the pressure-control model, residual quantiles, Pillar 1 order sets and seeds. Written to a frozen JSON; its md5 is recorded in an amendment | Calibration (FIT, Jan 2025 history) |
| **S** | Smoke run of every pipeline on calibration days only | Calibration |
| **R** | Independent blind review of the scripts. The reviewers see no results. | — |
| **C** | Commit the scripts. They assert the day sets (V1 only; V2, tune, val and test refused). | — |
| **A4** | One run per pillar on its pre-registered data. Every result reported. | V1 (P2, P4); FIT-a (P1); P3 held-out part |
| **A5** | Only for weaknesses (§11): fix on calibration data; confirm on V2 once | Calibration, then V2 |

**Compute** is measured in the smoke run (S) and reported before A4. No estimate is stated here.

---

## 13. Reported regardless of outcome

- every metric × model × bucket table;
- negative and null results;
- buckets below the minimum n (greyed);
- day-inclusion failures;
- every deviation from this document.

---

## 14. Amendments

- An amendment is a dated section appended here, committed **before** reading the data it concerns, with its
  reason.
- Expected amendments: F1 values, the F2 hash, the Pillar 3 protocol (after A3), and the hftbacktest conversion
  details.
- An amendment after a data read is labelled post hoc and cannot support a claim.

---

## 15. Known limitations (stated now)

- There is no live trading (no ground truth for our own fills or our own impact).
- Bybit history contains no metaorders of ours. P2 scores responses to market flow, which bound causal impact
  rather than measure it.
- Only 20 book levels are stored, so liquidity beyond them is validated only through an external reference
  (§7) or not at all.
- 2024 vs 2025 regime differences (§2).
- Pillar 3 depends on A3.
