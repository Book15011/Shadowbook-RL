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
| **P2-A** (primary): 1- / 5-min buckets; metrics §9 per bucket × model × target (R-raw, R-ctl); day bootstrap (2,000, F2 seed); Holm; MDB power condition; §11 rules; validity range; decomposition (§3) | prereg §5, §8–§11; Amendments 2 and 4; F2 `cuts`, `cells`, `pressure`, `conformal` | V1 | `p2_extract.py` (exists, one definition for F2 and A4); `p2_models.py` (exists); `p2_score.py` (new) | to write |
| **P2-B** bursts: next snapshot, 1, 5, 60, 300 s; size / typical-touch and BTC buckets | as P2-A | V1 | as P2-A | to write |
| **P2-C** refill: hit-side top-5 depth after bursts vs the 0.3-s depletion model, 0.1–5 s | prereg §5 | V1 | `p2c_refill.py` (new) | to write |
| **P2-D** P2-A / P2-B by state tercile (E3 vs E2) | prereg §5, §8 | V1 | in `p2_score.py` | to write |
| **P2-E** deep book: depth at 1–100 bp vs the env's linear extrapolation from 20 levels | prereg §5; F-22 | V1 (ob200) | `p2e_deepbook.py` (new) | to write |
| **P4** published live evidence: Talos TWAP maker share by participation; Albers et al. fill rates and latency; Donier & Bonart exponent (P2-A); Zarinelli shape and decay; external 1% depth if citable | prereg §7; F1 (`f1_values.json`) | V1 (simulated TWAPs), P2 outputs | `p4_compare.py` (new; env runs for TWAP maker share) | to write |
| **P3 part 2** (HL June–August, frozen table): decay (5.18, C4), cost intervals and probabilistic calibration (5.19), excess dispersion (5.20), liquidation responses (5.23), Almgren / participation models under V2 (5.24), variants V0 / V1 / V3 (5.8, 5.11), grouping-grid robustness (5.10), exclusion sensitivities (5.3), C5 TWAPs (5.32), estimands (ii) and (i)-institutional, normalised parameters vs Bybit (§6) | Amendment 5 | HL June–August; smoke on April–May | `p3_part2.py` (new); reuses `p3_holdout_table.py`, `p3_estimand.py`, `p3_amp_transfer.py` | to write |
| **D1** conditional response curves: Bybit P2-B / P2-A in curve form with the D1 rule; HL trajectories D1-HL-T | 5.34 D1 | V1; HL June–August | `d1_curves.py` (new) | to write |
| **D2** controlled intervention (strategies × impact models) + **D2-T** matched trace + **O2** counterfactual observations | 5.34 D2, D2-T; `docs/a4_addenda.md` O2 | V1 | `d2_intervention.py`, `d2t_trace.py` (new; diagnostic only, no change to the dynamics) | to write |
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
- **A-5. Pillar 3 part 2.**
  - The smoke runs on April–May (the calibration window, already scored and public).
  - June–August is read once, after C.
- **A-6. hftbacktest** is named by §4 but installed in neither environment. It will be installed into `.venv`
  from PyPI (version pinned and recorded) when P1 is written.
