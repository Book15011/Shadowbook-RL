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
- **Gate passed on 2026-12-12.** Every item below has its smoke run, review and commit. `scripts/sim/run_a4.sh` runs all
  stages once, on committed code. Expected compute from the smoke runs, with 8 workers: D2 9–10 h; Pillar 4's TWAPs about
  1¼ h (up to 273 windows of about 130 s); Pillar 3 part 2 under 1 h; the rest is short. About 12–13 h in all.
- **Day sets:**
  - Bybit FIT-a / FIT-b (calibration) for S, and FIT-a for Pillar 1;
  - Bybit V1 (2025-08-21..2026-02-28, 91 evaluation days) for P2, P4, D1 (Bybit) and D2;
  - HL June–August for Pillar 3 part 2, with April–May as its smoke data.
  - Refused: Bybit V2, Part B tune / val / test, HL 2025-12-15..2026-03-31, and anything at or after 2026-09-01.

| Item | Spec | Data | Code | Status |
|---|---|---|---|---|
| **P1** hftbacktest cross-check (impact off): book walk, queue, passive fills, latency 0 / 100 ms, fees; per-order IS, maker share, fill time, queue at fill; materiality rule | prereg §4, §11; F2 `pillar1` (order sets, seeds) | FIT-a | `p1_crosscheck.py`; hftbacktest 2.4.4 in its own environment (A-6) | written; smoke passed on four FIT-a days; reviewed (A-19) |
| **P2-A** (primary): 1- / 5-min buckets; metrics §9 per bucket × model × target (R-raw, R-ctl); day bootstrap (2,000, F2 seed); Holm; MDB power condition; §11 rules; validity range; decomposition (§3) | prereg §5, §8–§11; Amendments 2 and 4; F2 `cuts`, `cells`, `pressure`, `conformal` | V1 | `p2_extract.py` (exists, one definition for F2 and A4); `p2_models.py` (exists); `p2_score.py` | written; smoke passed; reviewed |
| **P2-B** bursts: next snapshot, 1, 5, 60, 300 s; size / typical-touch and BTC buckets | as P2-A | V1 | as P2-A | written; smoke passed; reviewed |
| **P2-C** refill: hit-side top-5 depth after bursts vs the 0.3-s depletion model, 0.1–5 s | prereg §5 | V1 | `p2ce.py` | written; smoke passed; reviewed (A-13) |
| **P2-D** P2-A / P2-B by state tercile (E3 vs E2) | prereg §5, §8 | V1 | in `p2_score.py` | written; smoke passed; reviewed |
| **P2-E** deep book: depth at 1–100 bp vs the env's linear extrapolation from 20 levels | prereg §5; F-22 | V1 (ob200) | `p2ce.py`; `p2e_calib_smoke.py` (real-data smoke) | written; smoke passed on one real archive day; reviewed (A-14) |
| **P4** published live evidence: Talos TWAP maker share by participation; Albers et al. fill rates and latency; Donier & Bonart exponent (P2-A); Zarinelli shape and decay; external 1% depth if citable | prereg §7; F1 (`f1_values.json`) | V1 (simulated TWAPs), P2 outputs | `p4_compare.py` (env runs for TWAP maker share); `p4_latency.py` (Albers et al.) | written; smoke passed on FIT days; reviewed (A-17) |
| **P3 part 2** (HL June–August, frozen table): decay (5.18, C4), cost intervals and probabilistic calibration (5.19), excess dispersion (5.20), liquidation responses (5.23), Almgren / participation models under V2 (5.24), variants V0 / V1 / V3 (5.8, 5.11), grouping-grid robustness (5.10), exclusion sensitivities (5.3), C5 TWAPs (5.32), estimands (ii) and (i)-institutional, normalised parameters vs Bybit (§6) | Amendment 5 | HL June–August; smoke on April–May | `p3_part2_extract.py`, `p3_part2.py`; reuses `p3_holdout_table.py`, `p3_estimand.py`, `p3_amp_transfer.py` | written; smoke passed on April–May; reviewed (A-18) |
| **D1** conditional response curves: Bybit P2-B / P2-A in curve form with the D1 rule; HL trajectories D1-HL-T | 5.34 D1 | V1; HL June–August | Bybit: in `p2_score.py`. HL: in `p3_part2.py` | Bybit written and reviewed; HL written, smoke passed, reviewed (A-18) |
| **D2** controlled intervention (strategies × impact models) + **D2-T** matched trace + **O2** counterfactual observations | 5.34 D2, D2-T; `docs/a4_addenda.md` O2 | V1 | `d2_intervention.py`, `d2t_trace.py` (diagnostic only, no change to the dynamics) | written; smoke passed on FIT-a; reviewed (A-15) |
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
  - **Smoke on real data** (`scripts/sim/p2e_calib_smoke.py`; download approved by the user, 2026-12-12).
    - File: Bybit's `2025-02-04_BTCUSDT_ob500.data.zip`, a FIT-a day (508,669,394 bytes, md5
      `a665cdc868d6c0c608d4d53156e87537`).
    - The V1 reader (`ob_process.process`) ran on it twice: on all 500 levels, and cut to the 200 levels that V1
      archives hold.
    - Its 20-level output equals the project's own file for that day in every field.
    - Reading: 864,000 rows, no gap, no row whose deep book is thinner than its visible part, no censored row at 200 or at
      500 levels. The two files' times are equal (checked by the reviewer).
  - **What the smoke does not show.** It is one day with a 500-level archive. On the V1 pilot days 200 levels reach less
    far (median 2.7 bps against 3.5 bps here), so some V1 rows may be censored. No row was censored in the smoke, so the
    selection by censoring is untested on real data. The depth ratios of one day have no interval and are not used as
    evidence.
  - Before this, P2-E had been tested only on synthetic books with known ratios. Those tests are kept.
- **A-15. D2 and D2-T** (`scripts/sim/d2_intervention.py`, `scripts/sim/d2t_trace.py`; independently reviewed).
  - **Config:** `configs/system_v3.yaml` (`cross_fill: depth`, R-023), the config of the F2 members. The first smoke
    run used `system_v1.yaml` by mistake. The review found it, and every D2, D2-T and SD figure was computed again.
  - **Pinning:** an episode starts at a chosen snapshot and side by replacing two draws of the env's own generator.
    The same number of draws is consumed, and the simulator is not changed.
  - **SWEEP** is a one-tick episode: hold, then the env's own end sweep.
  - **I(t) after completion:** the env charges its end sweep but does not enter it into the impact state, because
    the episode is over. For I(t) only, the sweep is entered on a copy of that state, by the env's own function.
  - **I(t) check:** all five impact environments are recomputed from the logged fills with separate code, and agree to
    10⁻¹² bp. It covers the recursion and the bookkeeping. It does not cover the inputs both sides share: σ, V and the
    state multiplier.
  - **I(t) in bp** is divided by the arrival price, not by the control price at t. The gap is typically 0.05 bp, and
    0.4 bp at worst.
  - **The 30-minute power rule (5.34: "if the 30-minute pair SD exceeds 4.4 bp"):**
    - The text does not say which pairs or which unit. The reading below was chosen **after** smoke SDs were seen.
    - **Governing:** per pair type, with the window as the unit (the mean of the buy and the sell). The rule's own
      arithmetic needs this unit: 4.4 bp / √300 windows = 0.25 bp.
    - SDs on 24 FIT-a windows (20 days, E2, pooled over the three sizes), by window: TWAP − CONST3 2.1, R4 − CONST3 0.4,
      R4 − TWAP 2.1, SWEEP − CONST3 4.9 bp. So only SWEEP − CONST3 is descriptive at 30 minutes.
    - By single order they are 10.2, 8.7, 3.4 and 23.4 bp, because a buy and a sell in one window carry opposite drift.
      Read that way, only R4 − TWAP could support a 30-minute claim.
    - Under the strictest reading (any pair above 4.4 bp), no 30-minute cell could.
    - All three readings are reported. A claim that holds only under the governing one is labelled so.
    - Each pair's realised V1 standard error is also reported against the rule's 0.25 bp.
    - `results/sim/d2_smoke_sd.json` holds the SDs, and the V1 analysis reads them from it. So V1 cannot decide which of
      its own claims are allowed.
    - SWEEP − CONST3 is noisy mainly because a large sweep is priced far beyond a nearly empty visible book, not
      because of 30-minute drift: its SD is already 4.8 bp at 5 minutes.
  - **D2-T probe (a)** uses a 22-BTC order: 20 swept, 1 resting, and 1 that never trades, so that the episode does
    not end when the passive bid fills.
    - The sweep is a run of market orders, with the env's ceiling set to 20 BTC in total for the probe.
    - The run's length differs by environment (2 orders under E0 and 11 under E2 in smoke window 0), because depletion
      refills between them. So the passive bid is placed at different times, and its fill times are not a clean comparison.
  - **D2-T probe (b)** ends when the TWAP completes, which is before 300 s.
  - **Implementation shortfall in D2-T** is per BTC executed, because the probes execute different amounts. It excludes
    fees.
  - **O2:** observation index 2 (the spread) is clipped by the env, so it cannot show a difference.
- **A-16. Pillar 3 calibration inputs computed late** (`scripts/sim/p3_calib_inputs.py`,
  `results/sim/p3_calib_inputs.json`; approved by the user, 2026-12-11).
  - **Label for every result that uses them:** "calibration inputs computed after part 1's June–August results were
    known". The choices below were also made after those results were known.
  - The script reads April–May only, and asserts it. A separate agent that saw no June–August result wrote it, and
    another reviewed it blind.
  - **Roles: (iii) primary, (i) secondary.**
    - Settled by the frozen text: the weights of the loss and of the V2, SQ-cal and AL-cal refits. 5.9 says they
      follow the estimand of 5.33 C1, which is (iii).
    - Not settled, resolved here: each estimand uses its own sample's bucket cuts, and its own population and weights
      for 5.19's intervals. Duration terciles are 153 / 382 s under (iii) and 66 / 1,205 s under (i).
    - 5.20's regressions exist for (i) only.
  - **What (iii) can and cannot give:**
    - the April–May amplitudes are negative (E2 −0.125, E3 −0.078), and so is AL-cal's permanent coefficient (−10.3);
    - E2 and E3 under V3 are not identified. They are reported as "not estimable under the primary estimand", and the
      (i) result is not promoted in their place;
    - 5.19's intervals are estimable and are reported. No cell reaches Kish n = 100, so 10 of 15 use all of May and 5
      use their duration tercile, as 5.19's own rule says.
  - **NE:** 5.7 defines it by duration × participation; `p3_calib.py` and `p3_estimand.py` use Q/V_D quintiles. The
    quintile version is used, with no fallback, and the 5.7 version is reported beside it. Any conclusion that
    differs between them is stated. Part 1's June–August scoring had no NE comparison.
  - **E3 under V3 is not determined by the data** under (i) either. The stored fit is the best of 12 local starts, not
    the minimiser: a slightly lower loss exists with 99.8% of metaorders at a multiplier bound. Its predictions are
    reported. Its coefficients are not interpreted.
  - **Intervals:** coverage is not stable between April and May. With May's quantiles, April's 80% intervals cover
    82–85% under (iii) and 71–76% under (i). So calibration data do not predict the direction of any June–August
    miscoverage.
  - Choices that the frozen text does not settle are listed as D1–D15 in `docs/p3_calib_inputs_notes.md`. D1 and D2
    are settled above. A result that rests on one of the others is exploratory.
- **A-17. Pillar 4** (`scripts/sim/p4_compare.py`, `scripts/sim/p4_latency.py`; prereg §7; the use of each source was
  fixed at F1, and for Albers et al. in `docs/f1_addendum_albers_2025.md`).
  - **Verdicts.** Where no interval is published, the check is "same sign and shape":
    - consistent: the 95% CI lies inside the stated range;
    - inconsistent: it lies entirely outside;
    - not demonstrated: it overlaps the edge.
  - **Zarinelli et al. publish 0.52 ± 0.01 and 0.54 ± 0.01.** The paper does not say what the ± means. F1 reads it as
    one standard error, so §7's interval rule applies, with the interval value ± 1.96 SE.
    - **The comparison** is one cell: 1 and 5 minutes pooled, target R-raw, no participation filter. Duration varies
      only when the two horizons are pooled, and R-raw is P2-A's primary target. Other cells are sensitivities. This
      was fixed after the FIT-b smoke, where the verdicts differ between cells, and before V1.
    - consistent: our estimate lies inside it; inconsistent: our 95% CI does not overlap it; else not demonstrated.
    - "Rising and concave" (both CIs inside 0–1) is reported beside it and is not the verdict.
    - The first version used a grid of step 0.05, on which 0.52 ± 0.01 could never pass. The review found this. The grid
      step is now 0.01, with a quadratic step to the optimum between grid points. The second check found that the 0.01
      grid alone still decided one verdict.
    - The rule was settled after the FIT-b smoke, before V1. The choice of ±1.96 SE over ±1 SE matters in one FIT-b cell,
      the pooled raw one: δ is "not demonstrated" with ±1.96 SE and "inconsistent" with ±1 SE. γ is inconsistent
      with both.
  - **Talos (TWAP maker share):**
    - Windows: 5-minute boundaries drawn at random, at most 3 per day (the text fixes none).
    - Sizes: 20 / 50 / 100 BTC over 10 minutes and 50 / 100 / 200 BTC over 30 minutes, fixed from FIT-b market
      volumes so that both Talos buckets fill.
    - Participation is Q / (Q + tape volume), because a live order is part of the market volume.
    - The check is whether the median maker share falls from the 5–10% to the 10–15% bucket. Levels are reported
      without a rule.
    - **The level depends strongly on one simulator rule,** `cross_fill: depth`: a resting order that the market crosses also
      trades with the standing opposite size. In the FIT-a smoke (12 windows, 5–10% bucket) the median maker share
      is 0.91 with the rule and 0.70 without it. Talos publishes 0.88. So the level is not evidence for the simulator. Both versions are
      reported (E2 and E2_cross_off).
  - **Donier & Bonart:** the size exponent on V1. Their δ′ ≈ 0.4 is the exponent on the trading rate, not on size,
    so it is not compared with ours.
  - **Zarinelli et al.:** log against power in size; the participation and duration exponents; decay after bursts.
    - The decay ratio is taken from the next snapshot, when the burst is complete.
    - More flow of the same sign usually follows a burst. So a ratio above 1 describes continued flow and response;
      it does not show that impact never decays.
  - **Albers et al. (latency of minimum-size taker orders):**
    - The user supplied the paper on 2026-12-12. Values, matching and the reading rule were committed before any
      statistic of this comparison was computed. (Task T1 had reported a few latency figures in November.)
    - The comparison covers execution probability, latency slippage and adverse selection, for an order of 0.001 BTC.
      It says nothing about larger orders or about impact.
    - Reference latency 100 ms, the simulator's shortest step. Levels have no verdict. On FIT-b our failure rate is
      higher than the paper's (7.7% against 1.354%); this is reported as observed.
    - **"Consistent" is not evidence for the simulator here.** All four sign checks also pass on a synthetic random walk
      (independent review).
    - The markout from arrival is exploratory, and is given for failed probes only. Probes come in buy / sell pairs, so the
      value for filled probes follows from the failed ones by arithmetic. It is now taken 1.0 s after arrival at every
      latency.
    - Mean slippage is close to zero by construction, for the same reason. The cost of latency appears only for orders sent
      in the direction the price then moves.
    - Two timing differences remain:
      - the paper adds up volume since its last order, and we look at each 100-ms step. The committed trigger stays the
        reference. The paper's version is a sensitivity, added after the review;
      - our probe decides on a book that already contains the triggering trades. The paper's last snapshot can be older.
    - RPI trades are in neither the trigger nor the TWAP market volume. FIT-b has none, so this first matters on V1.
    - The env's own delayed orders (market, and limits capped 0.1 bp beyond the best price) meet the same prices as the
      replay (`envcheck`, FIT-a).
    - The prereg's "passive fill rates" comparison is dropped, because the paper sent no passive orders.
  - **Not done:** an external 1% depth (no citable source).
- **A-18. Pillar 3 part 2** (`scripts/sim/make_part2_extract.py`, `p3_part2_extract.py`, `p3_part2.py`; Amendment 5).
  - **Two steps.** The extractor writes rows (metaorders, TWAPs, liquidation events), counts and descriptive shares, but no
    cost or decay statistic. It is generated from the two frozen scripts by asserted edits. The scorer computes every
    statistic, and reads June–August once, after C. It first checks that the rows come from the committed extractor and
    reproduce five numbers of part 1. If not, it stops before any new cost or decay statistic is written.
  - **Smoke (April–May).** All sections ran in the second version. Later changes touch sections A, C, G, I and N, which ran
    again. Checks against frozen output:
    - all shared columns of the primary cell equal the stored April–May table;
    - the C4 decay point estimates equal `p3_power.json` to 10⁻¹⁵. Their bootstrap SEs differ by up to 3.3%;
    - the C5 TWAP count and amplitude equal it when the bounds used before the freeze are applied (966 TWAPs, 0.2198).
      Under the frozen v2 bounds (5.36), which A4 uses, the April–May sample is 963 TWAPs and 0.2216.
  - **Items added after the independent review.** The first version left out frozen items, and the second check found more.
    They are now computed, because June–August is read once:
    - the Huber loss (c = 9.49) and the unfloored loss (5.9), and the share of E0's loss in the top 1% of metaorders;
    - the decay of metaorders whose account does not trade again within the horizon (5.18a), and the regression on other
      accounts' overlapping flow (5.18c);
    - the path 1 and 60 minutes after completion, and fees (5.6);
    - E3 with depth averaged over 15 minutes (5.8). Its reference and norm come from April–May, by the same rules;
    - pinball loss at 0.95 and 0.99 (5.19);
    - the unweighted retention, the frozen MDEs of the retention, and other accounts' flow after completion (5.18);
    - the Kish effective sample size (5.9), the pre-start drift of each TWAP population (5.32 C5), and the share of child
      orders that walk more than one price level (5.24).
  - **Intervals.** 5.33 C1 asks for the outermost bounds of the jackknife and both bootstraps for June–August. The first
    version used them in two sections only. Now every weighted mean, amplitude and loss difference has them. Exceptions:
    - D1-HL-T uses the jackknife, as 5.34 says; C4 and C5 use their own frozen bootstraps; the fits of 5.15 use SEs
      clustered by day, as Barone & Lillo do;
    - regressions (5.18c, 5.20, 5.23), retention ratios (5.18), and the fitted exponent with its amplitude use the jackknife
      alone, because the bootstrap code covers ratios with a positive denominator only. They are marked in the output. For
      retention this departs from the text: 5.18 names a two-way bootstrap.
    - None of them decides a primary or secondary comparison. But the 5.20 slopes feed an A5 trigger (5.25, stochastic own
      impact), so that trigger rests on jackknife intervals.
    - Each section has its own random numbers. So an interval that appears in two sections can differ slightly (λ of E2
      under (i): upper bounds 0.660 and 0.664 on April–May). Section A's is the one to cite.
  - **Weights in the 5.18(c) regression.** The frozen text names none. Rows are weighted by E2's peak over the variance at that
    horizon, as for the retention ratio. The choice matters: at 5 minutes the coefficient on overlapping flow is 1.55 with
    these weights, and 0.13 with those of the C4 regression (independent review, April–May). It is descriptive.
  - **Per-master means.** Under the account-balanced estimands every account already has the same weight, so the per-master
    mean is the estimate itself. The first version divided by the account's number of metaorders a second time.
  - **D1-HL-T.**
    - Hyperliquid book snapshots are one minute apart. So "mid" during execution is the last trade minus half the causal
      spread. After completion it is the last trade.
    - 5.34 asks for a weighted mean of D(u) over u = 0.1–0.9 and names no weights. The points are evenly spaced, so a simple
      mean is used.
    - Under estimand (i), λ(u) rises sharply between u = 0.9 and u = 1.0 on April–May (0.58 to 1.70), and then falls to 1.14
      after 5 minutes and 0.89 after 30. The cause is not identified: transient impact of the last orders, and orders that
      end after the price has moved, would both produce it. The estimate rests on about five accounts. It is descriptive.
  - **Liquidations (5.23).** Fills against, or of, a vault that the metadata names as an HLP liquidator are excluded and
    counted. Every dropped event is counted by reason.
  - **Book-mid arrival price (5.6).** Snapshots older than 60 s are not used.
  - **5.10 grid.** The amplitudes are refitted in each cell on that cell's April–May rows.
    - "Sign-robust" means: the same sign as the primary cell in at least 10 of the 12 cells, and no significant opposite
      sign. The threshold is in the frozen text.
  - **5.15 (Barone & Lillo-compatible fits).** Computed without any comparison. Their values stay unread.
  - Items that use `p3_calib_inputs.json` carry the label "calibration inputs computed after part 1's June–August results
    were known".
- **5.33 C4 envelope** (user, 2026-12-11).
  - The expanded envelope [E2×0.33, E2×1.5] ∪ {E3} is now reported beside the original one.
  - Bucket means are linear in the amplitude, so E2×0.33's bucket mean is 0.33 × E2's. Neither `p2_models.py` nor
    F2 changes.
  - It had been missed in the first version of the scorer.

- **A-5. Pillar 3 part 2.**
  - The smoke runs on April–May (the calibration window, already scored and public).
  - June–August is read once, after C.
- **A-6. hftbacktest** is named by §4. It has its own environment, not `.venv` as first planned, because version 2.4.4 needs
  numpy ≥ 2.0 and the frozen bootstrap asserts numpy 1.26.4.
  - Versions: hftbacktest 2.4.4, Python 3.11, numpy 2.2.6, numba 0.68.1 (download approved by the user, 2026-12-12).
  - The two sides exchange files only.
- **A-19. Pillar 1** (`scripts/sim/p1_crosscheck.py`; prereg §4, §11 and Amendment 6; FIT-a, impact off).
  - **Open loop.** Our simulator runs each F2 order once. Every order message its venue accepted is then sent to
    hftbacktest, at the same price. The size is cut to what the library's parent order still needs. So a difference comes
    from matching, queue or data handling (in `sent` also from latency), and never from a policy that reacts to a different
    fill.
  - **Queue models.** §4 asks for the library's probabilistic models, with the risk-averse one as a bracket. It does not say
    which probability function.
    - Primary: `power_prob(1)`, in which our share of a cancellation is our share of the queue. This is our simulator's own
      rule while the level is visible (checked against its code), so the comparison is like for like.
    - Also reported: the library's logarithmic form, and `risk_adverse`. There, a cancellation helps us only when the
      displayed size falls below the queue ahead of us.
  - **Two choices were changed after the smoke and the independent review, before the full run.** Both move the primary
    comparison towards agreement, so the first version of each stays as a named sensitivity, with the same
    materiality rule. Each sensitivity changes one rule only:
    - **Book (`beyond_visible`).** The first version let the library take levels that had left our 20 visible ones, at their
      last size. Their true size is unknown, and the result depended on how long the book had been built up before the
      start: for a market order of 20 BTC the smoke difference grows from −0.13 to −3.70 bp between 2 and 3,000 snapshots.
      Now a taker stops at the last visible level, as in our simulator. So market orders agree almost by construction. What
      lies beyond the visible book is P2-E's question.
    - **Latency (`sent`).** Our simulator lets an order arrive at the next snapshot. Snapshots are 63–400 ms apart in the 316
      windows, and 21% of the steps exceed 100 ms. Now the library's order arrives at that same snapshot. The first
      version sent it at our decision, so that it arrived exactly 100 ms later. The library's book moves only at
      snapshots. In a longer step its order therefore rests on a book that is 100 ms old, even when the tape has already
      traded through its price. In the smoke, 56 of the 74 orders that our simulator took on arrival fell in such a step, and
      in 46 of them the tape had already traded through. The library booked all 56 as maker. In the smoke this explains the
      gap between the two runs; it does not show a better latency model on either side.
    - **So the primary comparison does not test latency,** although §4 lists it. It takes the arrival snapshot from our
      simulator. Only `sent` uses the library's own 100 ms.
  - **A defect in hftbacktest 2.4.4, found by the review.** When the volume that reaches a resting order equals its remainder
    exactly, and another trade follows, the library returns an error (code 14) and its clock stops for good. Our first
    version did not read the return code. Over the whole sample this touched 13 of 2,212 runs, in 7 starts.
    - Resting orders are now sent 1.5 lots (1.5e-6 BTC) larger, and the extra is never counted. Every return code is
      checked. The scorer refuses a run with an error, or with a refused request that was not sent again. No error remains
      in the 2,528 runs.
  - **Taker orders** are sent as immediate-or-cancel limits, because the library's market type looks at 100 ticks only (10
    USD).
  - **The library's account state is not used.** Under partial and multi-level fills, version 2.4.4 books only the last piece.
    Quantities come from its order records. The cost of a taker order is its walk over the library's own book, checked
    against the last level that the library reports.
  - **Known differences that remain:**
    - Within one step our simulator applies cancellations before trades; the library applies trades first.
    - A trade through our price, a crossed book, or a limit that is marketable on arrival fills the library's whole order.
      Ours fills up to the volume there.
    - While our level is out of view, our simulator freezes the queue; the library re-estimates it when the level returns.
      For an order that arrives out of view, ours starts the queue at the median level size, the library at the last size
      that the level showed. At 100 ms this concerns 2,182 of 59,482 limit orders. The effect was not measured separately.
    - Beyond the visible book, our simulator extrapolates the price of the end sweep. The library's side uses the last
      visible level.
    - Our simulator cancels a remainder below 0.1% of the parent before it credits the last interval's trades. The message
      log has that cancel after them. These cases are counted.
  - **Limits of the metrics:**
    - **Fees** use the same formula on both sides, so Pillar 1 does not test them, except that the library's own fee is
      checked on single-piece fills in the self-test. Our simulator charges fees on quantity at the arrival price; the
      difference is reported (at most 0.006 bp in the smoke).
    - **Queue at fill.** The library does not expose its queue position. The figure is the volume traded at our price before
      the first fill, over the size displayed there at arrival. It only restates the time of the first fill.
    - What is unfilled is marked at the mid, without a cost. So a difference in filled share is part of the cost
      difference.
    - **Agreement says little about queue position.** In the smoke, trades through our price and crossed books give 62–92% of
      the library's maker volume at 0 ms. The queue rule decides only the rest.
  - **A correction made after the first smoke.** At 100 ms, market orders were read at our arrival snapshot, when some of the
    library's orders were still on their way. They counted as unfilled, which gave a false gap of 2 bp. Both sides are now
    read five snapshots after the decision.
  - **Order of events (disclosure).** The reviewer ran the first and the changed version on all 316 starts before this
    commit, to count defects, and also scored the first one. They reported counts and the size of each defect, but no
    result of the comparison. The scores were not opened on our side, so no rule was chosen from them. The 16 smoke starts
    are part of the 316.
  - **Reading.** A material difference (§11) starts an investigation of the mechanism. It is a finding about both simulators,
    and does not say which is right. FIT-a is calibration data, so nothing here is a claim about real fills.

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
