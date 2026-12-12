# A4 inventory: every frozen item, its spec, data and code (2026-12-11)

- **Procedure** (prereg §12, unchanged):
  1. write every A4 script;
  2. **S**, a smoke run of every pipeline on calibration data only;
  3. **R**, an independent blind review of the scripts (the reviewers see no results);
  4. **C**, commit the scripts, which assert their day sets;
  5. **A4**, one run per pillar;
  6. report.
- **Gates:**
  - No V1 or June–August A4 statistic is computed before every script has passed S and R. That way, results from
    one pillar cannot shape another pillar's unfrozen details.
  - Compute is measured in S and reported before A4.
- **Day sets:**
  - Bybit FIT-a / FIT-b (calibration) for S, and FIT-a for Pillar 1;
  - Bybit V1 (2025-08-21..2026-02-28, 91 evaluation days) for P2, P4, D1 (Bybit) and D2;
  - HL June–August for Pillar 3 part 2, with April–May as its smoke data.
  - Refused: Bybit V2, Part B tune / val / test, HL 2025-12-15..2026-03-31, and anything at or after 2026-09-01.

| Item | Spec | Data | Code | Status |
|---|---|---|---|---|
| **P1** hftbacktest cross-check (impact off): book walk, queue, passive fills, latency 0 / 100 ms, fees; per-order IS, maker share, fill time, queue at fill; materiality rule | prereg §4, §11; F2 `pillar1` (order sets, seeds) | FIT-a | `p1_crosscheck.py` (new); hftbacktest is **not installed** (to add to `.venv`) | to write |
| **P2-A** (primary): 1- / 5-min buckets; metrics §9 per bucket × model × target (R-raw, R-ctl); day bootstrap (2,000, F2 seed); Holm; MDB power condition; §11 rules; validity range; decomposition (§3) | prereg §5, §8–§11; Amendments 2 and 4; F2 `cuts`, `cells`, `pressure`, `conformal` | V1 | `p2_extract.py` (exists, one definition for F2 and A4); `p2_models.py` (exists); `p2_score.py` | written; smoke passed; reviewed |
| **P2-B** bursts: next snapshot, 1, 5, 60, 300 s; size / typical-touch and BTC buckets | as P2-A | V1 | as P2-A | written; smoke passed; reviewed |
| **P2-C** refill: hit-side top-5 depth after bursts vs the 0.3-s depletion model, 0.1–5 s | prereg §5 | V1 | `p2ce.py` | written; smoke passed (A-13) |
| **P2-D** P2-A / P2-B by state tercile (E3 vs E2) | prereg §5, §8 | V1 | in `p2_score.py` | written; smoke passed; reviewed |
| **P2-E** deep book: depth at 1–100 bp vs the env's linear extrapolation from 20 levels | prereg §5; F-22 | V1 (ob200) | `p2ce.py` | written; synthetic tests only (A-14) |
| **P4** published live evidence: Talos TWAP maker share by participation; Albers et al. fill rates and latency; Donier & Bonart exponent (P2-A); Zarinelli shape and decay; external 1% depth if citable | prereg §7; F1 (`f1_values.json`) | V1 (simulated TWAPs), P2 outputs | `p4_compare.py` (new; env runs for TWAP maker share) | to write |
| **P3 part 2** (HL June–August, frozen table): decay (5.18, C4), cost intervals and probabilistic calibration (5.19), excess dispersion (5.20), liquidation responses (5.23), Almgren / participation models under V2 (5.24), variants V0 / V1 / V3 (5.8, 5.11), grouping-grid robustness (5.10), exclusion sensitivities (5.3), C5 TWAPs (5.32), estimands (ii) and (i)-institutional, normalised parameters vs Bybit (§6) | Amendment 5 | HL June–August; smoke on April–May | `p3_part2.py` (new); reuses `p3_holdout_table.py`, `p3_estimand.py`, `p3_amp_transfer.py` | to write |
| **D1** conditional response curves: Bybit P2-B / P2-A in curve form with the D1 rule; HL trajectories D1-HL-T | 5.34 D1 | V1; HL June–August | Bybit: in `p2_score.py`. HL: in `p3_part2.py` | Bybit written and reviewed; HL to write |
| **D2** controlled intervention (strategies × impact models) + **D2-T** matched trace + **O2** counterfactual observations | 5.34 D2, D2-T; `docs/a4_addenda.md` O2 | V1 | `d2_intervention.py`, `d2t_trace.py` (diagnostic only, no change to the dynamics) | written; smoke passed on FIT-a; in review |
| V-2024 (optional) | §12 | 2024 days | — | not planned |

- **Suggested build order:**
  1. P2 (`p2_score.py`; the extraction exists);
  2. D1 (it reuses P2's units);
  3. P3 part 2 and D1-HL-T (the table exists);
  4. P2-C and P2-E;
  5. D2, D2-T and O2;
  6. P4;
  7. P1 (once hftbacktest is installed).
- After that comes one smoke run of every pipeline, then one review, then one commit, then the A4 runs.

## Resolutions of the frozen text (written 2026-12-11, before any V1 or June–August A4 statistic)

- **A-1. The gate.**
  - Scripts may be reviewed in batches, as they are finished.
  - No V1 or June–August A4 statistic is computed until every script has passed S and R and is committed (§12).
  - Extracting V1 units without scoring them also waits for C, because the scripts assert their day sets.
- **A-2. D2 smoke and D2-T run on FIT-a.**
  - 5.34 runs D2-T on "the smoke run's 2 windows", and §12 runs the smoke on calibration days only.
  - So the smoke and D2-T use 2 FIT-a windows, drawn by D2's window rule with seed 20261212. The long D2 run uses
    V1.
  - D2-T is descriptive: it states what the simulator does, not whether it is realistic. So FIT-a windows serve
    its purpose. O2 (the counterfactual observation vector) runs with D2-T.
- **A-3. σ_D and V_D for V1.**
  - `p2_extract.extract` gives each V1 day's σ_D and V_D, for history and evaluation days alike.
  - `impact_state.causal_sv` runs with its T20 defaults, rounded as T20 rounds (8 and 3 decimals).
  - History days supply σ_D and V_D only. Their units are never scored.
- **A-4. D1 for Bybit (5.34: "the same statistics per P2-B size bucket and pooled … a fraction of E2's predicted
  response at 300 s").**
  - **P2-B (a path in time):**
    - x = E2's 300-s prediction for the event; y(h) = the aligned response at horizon h; weights w = the P2-B
      subsample weights.
    - λ(h) = Σ w x y(h) / Σ w x², for h = next snapshot, 1, 5, 60 and 300 s.
    - Each model's path m_M(h) = Σ w x pred_M(h) / Σ w x², scaled by λ(300 s) / m_M(300 s), so only the shape is
      compared.
    - D(h) = λ(h) − scaled m_M(h). D(300 s) = 0 by construction.
    - D̄ = the mean of D(h) over the four earlier horizons. Bursts have no execution phase, so D̄ plays the role
      of D̄_post.
    - The rule is 5.34's (±0.25), applied per size bucket and pooled. The P2-A target R-raw is primary, and R-ctl
      is also reported.
    - "Not estimable" if λ(300 s)'s CI contains 0.
  - **P2-A (a profile across participation buckets and scales, not a path):**
    - λ_p = Σ w x y / Σ w x² per participation bucket of §8 at 1 and 5 minutes, with x = E2's prediction.
    - D_p = λ_p − λ_pooled at the same scale. D_scale = λ_1m − λ_5m.
    - Under E2 every λ is the same constant, so D measures misspecified size and duration scaling.
    - The same ±0.25 rule applies.
  - **CIs.** Bybit's only cluster is the day. So CIs come from §10's day bootstrap (2,000 resamples, seed
    20261209), not the HL two-way jackknife.
- **A-3 (disclosure, from the review).**
  - Seven V1 blocks directly follow another selected block (history days 2025-09-22, 11-01, 11-09, 11-17, 11-25,
    2026-01-04 and 01-28).
  - Their first evaluation day therefore uses 3 earlier days, not the 1 that §2 describes. This is T20's rule
    applied literally, and it is causal.
- **A-7. Holm families (§10, "within each pillar × metric family across buckets").**
  - **Primary:** one family per study × horizon × target × model (× comparator for skill) × bucket dimension, across
    that dimension's buckets, plus the 'all' bucket as one extra member. The size family's bias test also holds the
    two pooled tests of A-9.
  - **Reason:** §8 reports each dimension on its own, plus size × one other dimension. F2's expected inconclusive
    shares are per dimension.
  - **Sensitivity:** one family across every bucket of the study × horizon × target × model. Each listed weakness says
    whether it survives that family (broad-family weaknesses are a subset of primary ones).
  - On FIT-b the broad family removes 105 of 4,125 bucket weaknesses, mostly slope (rule ii).
- **A-8. Headline-claim readings (§11).**
  - "Beats SQ-cal, AL-cal and NE in the majority of powered size buckets" is read per baseline: E2 beats each one in
    more than half of the powered size buckets. The same-bucket reading (all three beaten in the same bucket, in a
    majority) is reported as a sensitivity.
  - "Interval score no worse than NE's" is read as: not significantly worse (unadjusted 95%) on the 'all' bucket.
    Both this and "coverage within ±5 points" must hold on R-raw and R-ctl, as a skill claim needs both targets (§1).
  - Rule (iv)'s "corresponds to ≥ 0.25 bps RMSE" is read as RMSE_M − RMSE_NE ≥ 0.25.
  - Relative bias uses E2's predicted mean whenever the model's own is below 0.25 bps (Amendment 2.2), E0 included.
  - §1's "agrees" flag (predicted bucket mean inside the realised mean's 95% CI) and the §9.8 validity range are
    reported for each bucket.
- **A-9. Pooled metrics and heterogeneity (Amendments 2.4 and 2.6).**
  - **DerSimonian–Laird mean:**
    - its bootstrap p enters the size family's Holm;
    - it needs power: MDB = 2.8 × the bootstrap SD ≤ T, with T computed from the predicted mean under the DL
      weights (E2's if the model's own is below 0.25);
    - a DL weakness goes into the weakness list.
  - **Size trend:** enters the same Holm family. It is reported with its MDB and stays descriptive, because no
    economic threshold per step is frozen.
  - **Coverage heterogeneity across blocks:** a permutation test (2,000 permutations of whole days across blocks).
    The statistic is the weight-weighted between-block variance of coverage.
    - The first version was a Wald test with a bootstrap variance per block. With 7 days per block that variance is
      biased low and noisy, so the test rejected 37% of the time under the null at nominal 5%. The reviewer's
      simulation with a permutation test gave 5.2%.
  - V1-random is compared with F2's 84-day expected shares; V1-all with the 91-day ones.

- **A-10. Weaknesses organised by mechanism** (user, 2026-12-11; `scripts/sim/a4_weakness_summary.py`, fixed before
  V1).
  - Each weakness entry maps to exactly one mechanism, by rule and bucket family:
    - **amplitude:** rules (i) and (iv) in the 'all' bucket, and the pooled DerSimonian–Laird mean;
    - **size scaling:** rule (ii), and rules (i) and (iv) in the size, participation and BTC families;
    - **state sensitivity:** rules (i) and (iv) in the volatility, depth and spread families and their size crosses;
    - **persistence:** D1 weaknesses of the P2-B path, and of the 1- vs 5-minute scale. D1's participation profile
      D_p goes to size scaling, as in A-4;
    - **uncertainty calibration:** rule (iii);
    - **mechanical execution:** Pillar 1, P2-C and P2-E.
  - Counts are unique powered combinations, collapsed over targets, not entries.
  - A **priority** finding survives the broad Holm family, holds on both targets with the same sign, holds in
    V1-random, and recurs (P2-B at two or more horizons, or P2-A at both 1 and 5 minutes). Every condition must hold
    on both targets. Economic significance is already part of every rule.
  - D1 entries have no Holm family. They are priority if they are weaknesses with the same sign on both targets, in
    V1-all and V1-random.
  - A5 candidates are chosen from priority findings with an identifiable mechanism, at most one or two.
- **A-11. Coverage heterogeneity is descriptive** (`results/sim/a4_het_serial_check.json`; calibration only; rule
  fixed in the script before it ran).
  - Daily conformal coverage on the 79 FIT-a days is strongly persistent: lag-1 autocorrelation 0.53–0.82 across
    the 14 study × horizon × target combinations.
  - Null simulation on the real V1 block calendar, stationary AR(1) at that autocorrelation:
    - the day-permutation test rejects 81–100% of the time at nominal 5%;
    - with independent days it rejects 2–7%;
    - removing the stress block does not change this.
  - So the test cannot separate block effects from slow regime variation (Romano & Tirlea on permutation tests
    under dependence). Coverage by block, stratum and quarter is reported. Heterogeneity p-values are shown with and
    without the stress block, and no significance claim rests on them.
  - Caveat: autocorrelation estimated within FIT-a also absorbs FIT-a's own regime drift. It is still far above the
    level at which the test would be reliable.
- **A-12. Reading rules** (user, 2026-12-11; written into the output as `reading_rules`).
  - "Not significantly worse than NE" is not demonstrated non-inferiority.
  - "No weakness in a powered bucket" (the validity range) is not positive evidence of accuracy.
  - "Agrees with R-raw or R-ctl" is empirical consistency, not causal validation.
  - The DerSimonian–Laird mean assumes normal bucket effects around one mean and holds the bootstrap variances
    fixed. It is read with the 'all' bucket, the bucket estimates and the size trend.
- **A-13. P2-C, liquidity recovery** (`scripts/sim/p2ce.py`; prereg §5 names the metric, not its details).
  - **Frozen comparison (descriptive):** Δ(h) = R_emp(h) − R_mod(h) at 0.1, 0.5, 1, 2 and 5 s.
    - R_emp is the ratio of weighted sums of the hit side's top-5 depth to its pre-event level.
    - R_mod walks the pre-event book for q and refills with the 0.3-s half-life. The book is otherwise static.
    - q is the burst interval's |net flow|, as in P2-B. Horizons run from the pre-event snapshot, the env's own
      timing.
  - **Δ is not a clean test of refill.** On the FIT-b smoke days:
    - 92% of events have another large burst within 5 s;
    - the median event meets a book at 0.16 of its trailing 60-s mean depth, against 0.85 at random snapshots. So
      part of any recovery is depth returning to its normal level.
  - **Exploratory additions** (made after the first smoke run and its review; calibration days only):
    - the isolated events (no other large burst within 5 s either way);
    - a control of random snapshots, matched to the events on depth relative to its trailing 60-s mean (ten fixed
      bins);
    - buckets by consumed share f;
    - a materiality flag, |Δ| ≥ 0.10 with Holm p < 0.05. The frozen text sets no threshold for P2-C, so the flag
      nominates and does not decide.
- **A-14. P2-E, depth beyond the visible 20 levels** (`scripts/sim/p2ce.py`).
  - The env extrapolates at the visible density, V / D. Predicted depth within 1 and 2 bps is compared with ob200's,
    per side. Amendment 1 limits the reach to 2 bps.
  - Used rows: the band lies beyond the visible levels, the farthest stored level lies beyond the band, and the two
    files' times agree to 100 ms.
  - Excluding censored rows selects sparser books. The shares are reported.
  - Exploratory: visible-depth terciles, and a materiality flag at |mean log ratio| ≥ log 1.25 with its 95% CI
    excluding 0.
  - **The smoke run is synthetic.** No ob200 / ob500 file exists for any calibration day. So P2-E has been tested on
    an exact uniform book and on 14 synthetic days with known ratios, not on real data. Its file-reading path is
    first exercised on V1, unless a calibration archive is downloaded first.
- **5.33 C4 envelope** (user, 2026-12-11).
  - The expanded envelope [E2×0.33, E2×1.5] ∪ {E3} is now reported beside the original one.
  - Bucket means are linear in the amplitude, so E2×0.33's bucket mean is 0.33 × E2's. Neither `p2_models.py` nor
    F2 changes.
  - It had been missed in the first version of the scorer.

- **A-5. Pillar 3 part 2.**
  - The smoke runs on April–May (the calibration window, already scored and public).
  - June–August is read once, after C.
- **A-6. hftbacktest** is named by §4 but installed in neither environment. It will be installed into `.venv`
  from PyPI (version pinned and recorded) when P1 is written.

## Pillar 3 part 2: what exists and what is missing (checked 2026-12-11 against `p3_calib.py` and `p3_power.json`)

| Item (Amendment 5) | Inputs it needs | Frozen calibration input exists? | Data |
|---|---|---|---|
| C4 decay regression (5.18, 5.32 C4) and its June–August rule | own taker and maker flow and external flow after t_end; r(10 s / 5 min / 30 min); V_h | Yes: the rule and the June–August MDEs (0.44 / 0.76), from the April–May block in `p3_calib.py` | Raw HL fills, June–August (the p3_calib block, window changed) |
| C5 TWAPs inside the institutional bounds (5.32 C5) | TWAP fills with intent | Yes: the rule, the specification, the bounds (5.28) | Raw HL fills and metadata, June–August |
| Liquidation responses (5.23) | events, cascade clusters, r(h) | Descriptive (definitions frozen) | Raw HL fills, June–August |
| D1-HL-T (5.34) | per-metaorder price at executed fractions u = 0.1..1 and 5 / 15 / 30 min after | Yes: the rule | Raw HL fills, June–August |
| Estimands (ii) and (i)-institutional (5.33, 5.36) | the June–August table | Yes (`p3_estimand.py`) | Table |
| Cost intervals (5.19) | amplitude fitted on April; quantiles of u on May per duration tercile × participation | **No.** Specified "frozen at 5.12" but never computed | April–May table, then the June–August table |
| Excess dispersion (5.20) | r under V2; b; the flexible-mean NE cells | **No** (cells and cuts not computed) | Tables |
| Almgren and participation models (5.24) | the AL-cal fit | **No** (only AL-pub is in the tables) | Tables |
| Variants V0 / V1 / V3 (5.8, 5.11) | V3 refits (E2 y and exponent; E3 y and multiplier coefficients) | **No** (V0–V2 scale only, in `p3_amp_transfer.py`) | Tables |
| Grouping-grid robustness (5.10) and exclusion sensitivities (5.3) | the 12 cells of 5.5 (split gap G ∈ {15, 30, 60} min × minimum children c ∈ {5, 10} × child ∈ {orders, fills}; primary 30 / 10 / orders) and the samples (a) with vaults, (b) with market makers, (c) with both | Rules frozen; the per-cell reconstruction is not built | Raw (one reconstruction per cell) |
| Normalised parameters vs Bybit (§6) | exponent (needs V3), amplitude, decay | Partly | Tables plus the P2 output |
| Barone & Lillo-compatible variant (5.15) | per address, no exclusions, their φ, η, F | Its comparison values are sealed (they stay unread until the comparison step) | Raw |

- **Deviation (to log before part 2 runs).**
  - 5.12 required the calibration inputs of 5.19, 5.20, 5.24 and V3 to be "committed with md5 before any Jun–Aug
    cost is computed".
  - They were never computed, and part 1 has since read June–August.
  - Their rules are mechanical and use April–May only. So they will be computed by reviewed scripts on April–May,
    then committed with md5 before part 2 reads June–August.
  - Every result from them is labelled "calibration inputs computed after part 1's June–August results were
    known".
