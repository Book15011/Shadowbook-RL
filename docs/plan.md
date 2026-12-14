# Plan (verbatim from the user's direction change, 2026-12-08)

## Part A: Market simulation (active)

Claim we aim for: "Across held-out Bybit market events and real Hyperliquid metaorders, our impact model predicts realized responses and costs better than zero-impact replay, published square-root models and a naive empirical baseline, with calibrated uncertainty."

Validation pillars:

| Pillar | Evidence | Validates |
|---|---|---|
| 1. Mechanics | hftbacktest cross-check, impact off | Book walk, queue, latency, fees |
| 2. Historical responses (Bybit) | Prediction skill on held-out real events | Short-horizon response, refill, state dependence |
| 3. Real metaorders (Hyperliquid) | Predicted vs realized cost on held-out reconstructed hidden metaorders (Barone & Lillo 2026, address-level data) | Parent-order impact: the core claim |
| 4. Published live evidence | Albers et al. 2025 (Bybit fills and latency), Talos TWAP statistics, Donier & Bonart 2015, Zarinelli et al. 2015 | External consistency |

Models in the bake-off: E0, E2, E3, P-weak, P-strong, a published square-root model with literature parameters, the Almgren 2005 form, and a naive empirical baseline (average historical response by size bucket). Beating E0 alone proves nothing.

Metrics, per bucket (size, participation, spread, volatility, horizon): MAE/RMSE, bias, calibration slope, ensemble interval coverage, skill relative to each baseline, and validity range. Report each dimension separately with confidence intervals; no combined score.

Not used, with reasons:

- LOB-Bench and PulseCheck distributional metrics: trivially perfect for a replay simulator. Use only their concepts, applied to responses after injected orders.
- Self-injection as validation: circular.
- Fill-probability Brier and markout scores on our own orders: no ground truth without trading, unless Hyperliquid order-level data provides it.
- PRIME as a pillar: its validation isn't shown.

Phases (timebox about 8–10 weeks, re-planned after A3):

| Phase | Work | Deliverable | Gate |
|---|---|---|---|
| A0 | Branches, tag, memory files | Clean repo | My approval |
| A1 | Pre-registration: metrics, baselines, buckets, thresholds, choice of validation period | docs/sim_validation_prereg.md committed | My review before any run |
| A2 | Finish the approved Step 2 items as candidate models: E3; causal σ/V; depletion in historical coordinates; participation variants (current fill included and integrated, our volume in the denominator, market-volume floor, exponentially decaying measure, transient and participation kept separate, total speed penalty compared); forced-sweep sensitivity | Candidate models with unit tests | Tests pass |
| A3 | Data feasibility spike: Hyperliquid access, volume, licence, metaorder reconstruction (public repository), whether order-level placement and cancel events exist; optionally size Bybit orderbook.50 | docs/a3_feasibility.md | Go/no-go on Pillar 3 |
| A4 | Run Pillars 1–4. For Pillar 3: run our methodology on Hyperliquid data, predict held-out hidden-metaorder costs, and compare normalised parameters (exponent, amplitude, decay) with Bybit | Validation results | Against pre-registered thresholds |
| A5 | Fix only demonstrated weaknesses, re-run, freeze and tag sim-v1.0 | docs/sim_validation_report.md | All pillars reported |
| A6 | Paper A draft; public repo with one-command reproduction | Preprint | — |

Fallback: if A3 says no-go, Part A uses Pillars 1, 2 and 4, with a weaker claim stated honestly.

In-flight items from the old session: liquidity-realism verification belongs to A4, Pillar 2. R4 verification moves to Part B, B1.

## Part B: Intelligent execution (paused; starts only on frozen sim-v1.0)

- B0: restore from archive/agent-phase1; re-run the fixed strategies on v1.0.
- B1: choose the benchmark (5 min / about 8 BTC vs 30 min / 20 BTC; fixed quantity, deadline is a maximum, agent chooses its pace) by headroom and detectability; establish BEST-FIXED; write behaviour reports per strategy (cost decomposition, execution profile, wins and losses by state, worst and best orders, mechanism checks; R4 first).
- B2: economic headroom and statistical power. Stop if nothing is detectable.
- B3: opportunity study and uncertainty-aware sizing (signal strength vs quantity; shrinkage; noisy, delayed and shuffled controls; queue-loss and fee costs).
- B4: simple threshold rules plus mathematical optimisation.
- B5: market analyst (volume, volatility and spread forecasts first; directional features last), only if headroom exists.
- B6: RL only if meaningful headroom remains. Observations: the simulated executable book, own recent executions, causal market information.
- B7: external re-tests: hftbacktest with impact off (the edge must not vanish), mbt_gym Almgren–Chriss known answer, optionally ABIDES-MARL reactive robustness.

Rule: explain each strategy's or agent's behaviour before building the next one.

## Hard rules (also in CLAUDE.md)

- No live trading. This is a project constraint, stated as a limitation.
- Val, test and the reserved tune confirmation stay untouched.
- No simulator change may be motivated by strategy or agent performance. Every change is logged in decisions.md with its reason, and affected results are re-run.
- Pre-register metrics, baselines, datasets and thresholds before any validation run.
- Fit on calibration data; evaluate on a separate, untouched simulator-validation period (FIT-b is contaminated).
- Develop new models only where validation shows a measurable weakness.
- No illustrative or invented numbers in any document.
- Claim "more consistent with independent evidence," never "correct."
- Exogenous drift must never be counted as our own impact; never replay an observed response and add predicted impact on top of it.

## Pillar 3 updates (the user's decisions, 2026-12-09; details in `docs/p3_amendment_draft.md`)

- **Testing:** P-1 (E3 vs SQ-cal) is the sole primary confirmatory test, at full α. P-2 (E3 vs NE) and P-3 (E2 vs
  NE) are secondary, with Holm over the two. They are pre-registered as expected to be underpowered;
  non-significance does not mean equivalence.
- **Loss:** noise-weighted, (y − ŷ)² / max(b, b_floor), with the floor fixed on April–May. Unweighted MAE, RMSE
  and bias are also reported.
- **Arrival price:** the last trade stays primary. The threshold breach is a logged deviation. A frozen,
  bias-corrected last trade is a sensitivity.
- **Amplitude discrepancy:** before any recalibration, diagnose it by taker share, by pre-start drift, and with
  TWAPs against intended size (all populations; Perold 1988).
- **Representativeness:** compare with the Bybit benchmark on joint distributions (Zarinelli et al. 2015). Fix an
  institutional-regime stratum before the holdout and compute power inside it. If it is underpowered, state that
  Pillar 3 cannot validate amplitude for our regime.
- **Decay:** claims at 5–30 min only; 2 h reported with its power; 1 day dropped. Long-run permanence stays
  bracketed in the simulator ensemble, not validated.
- **Holdout:** Option A stays conditional on the final power analysis after the account mapping; the pre-set rule
  is applied mechanically. Dec 2025–Mar 2026 is downloaded only if it selects A.
- **Retained:** the identity shuffle (April–May only), the Almgren comparisons, and P-weak / P-strong.
- **Scope:** no generative simulator and no RL-based market participants.
- **Freeze:** after the full mapping (≥ 90% of taker volume), the power rerun, the market-maker sensitivity runs,
  and the user's review of the final amendment. Then it is committed and pushed before any June–August outcome is
  computed.

## Pillar 3 pre-freeze review (the user, 2026-12-10; details in `docs/p3_amendment_draft.md` 5.32)

- **Decided by the user:**
  - P-1 is the sole primary test; P-2 / P-3 are secondary (Holm), expected to be underpowered.
  - E0 stays a secondary comparison against every model, overall and institutional. For total-cost targets E0
    keeps the same non-impact components.
  - Retained: Almgren, SQ-pub / SQ-cal, P-weak / P-strong, the identity shuffle (April–May only, in parallel), the
    D-1 bias-corrected arrival sensitivity, and decay claims at 5–30 min.
  - Option A stands; the confirmation set stays sealed.
  - The amplitude MMI of 0.25 is accepted provisionally (now also stated in bp).
  - No change to E2 or E3; at most one A5 improvement round.
- **Checks C1–C7**, each with a measurable rule, run on April–May before the freeze (5.32): the primary loss, the
  large clusters, NE, decay (a conditional response regression replaces the isolated-only trigger), TWAPs, E0,
  and the identity-shuffle reading.
- **Deferred:** a counterparty-network baseline (only if C2 justifies it; it did not); a propagator and other
  decay forms (A5, only if triggered); a profitable round-trip check (Gatheral 2010) before RL; Hawkes models
  (future work).
- **Process:** where April–May settles a question, decide and move on. Freeze every rule and threshold in the
  amendment, and send it to the user for review before opening June–August or the confirmation set.
- **Open for the user after the checks (5.31):** how P-1 is read (its power at the attainable effect is about
  15%); the weight concentration (3 masters carry 73% of the weight); the C1 tail criterion; and applying the C5
  rule to June–August.

## Part A validation review (the user, 2026-12-10, second; details in `docs/p3_amendment_draft.md` 5.33–5.35)

- **Understanding:** Pillar 3 cannot discriminate model structures (state dependence is studied mainly on Bybit,
  Pillar 2) and cannot validate the amplitude at our order sizes. The weight concentration is a design problem.
  E3's decay is retained, not validated. "Realism" means backtesting execution strategies more realistically than
  replay; conditional response curves and strategy-level evidence are added.
- **Decisions:**
  - estimand: account-balanced weighting if it meets the C1 criteria (recommended variant: within the
    institutional regime; open for the user);
  - primary: E2 (refit) vs E0 out of sample, only if powered at 80%. It is not (C2), so Pillar 3 is descriptive
    and makes no primary confirmatory claim;
  - P-1: key secondary, with an economic margin (non-inferiority, superiority, equivalence; C3);
  - P-2 / P-3: secondary, underpowered;
  - E2×0.33: a stress member, frozen now; Part B reported under the original and the expanded ensemble (C4);
  - no simulator change before A4.
- **A4 additions:** D1 (conditional response curves: Bybit P2-B / P2-A in curve form, and new HL trajectories
  during execution) and D2 (a controlled intervention on 300 V1 windows: E0, E2, E3, P-weak, P-strong, E2×0.33;
  SWEEP, TWAP, CONST3, R4; rankings rule).
- **Memos only:** Noble et al. 2026 (A5 / future), Li et al. 2022 (not in A4), an ABIDES-style comparison (Part B
  robustness).
- **Process:** one iteration on C1–C5; freeze every rule and threshold; the user approves the amendment; then
  June–August opens. The confirmation set stays sealed; Part B's val and test stay untouched; D2 uses V1 days
  only.

## Part A validation review (the user, 2026-12-10, third; details in `docs/p3_amendment_draft.md` 5.36)

- **Decisions:**
  - estimand (iii);
  - amplitude transfer as the primary Pillar 3 question (H₁: λ ≥ 1; 0.5 and 0.33 read from the same interval);
  - E2 (refit) vs E0 and P-1 secondary;
  - institutional bounds with the env's frozen V_D;
  - amplitude level the leading A5 candidate, validated before any selection;
  - × 0.33 a stress scenario.
- **If–then rules (frozen in v7):**
  - R0: estimation-only if the gate or reliability fails;
  - R1: scalar amplitude candidate if U < 1 and U_ref < 1;
  - R2: conditional mechanism if U < 1, U_ref ≥ 1 and the reference cell differs significantly;
  - R3: transfer rejected, mechanism unresolved (keep the ensemble);
  - R4: not rejected (keep the ensemble).
- **Shape of Part A:**
  - Bybit Pillar 2: empirical response and state dependence;
  - HL Pillar 3: amplitude transfer, secondary model comparisons and limited decay evidence;
  - D1 / D2 (A4): controlled intervention responses and decision-relevant backtesting outcomes.
  The objective stays an impact-aware historical backtester with empirically defensible execution outcomes, not
  the best individual-cost predictor.
- **Part B note:** fees will probably remain a major driver, but impact uncertainty of 1–3 bp can change rankings.
  Passive fill probability, adverse selection, deadline risk and maker / taker fees stay central.
- **Next:** the user approves v7 → freeze (append to the prereg, commit, push) → June–August Pillar 3 run → A4
  (D1, D2). No simulator change and no further broad research round before A4.

## Pillar 3 freeze and research priorities (the user, 2026-12-11)

- **Amendment 5 frozen** (prereg; tag `p3-freeze-v7`). June–August Pillar 3 opens: the primary amplitude-transfer
  test (H₁) and its frozen companions first, then the rest of Pillar 3 in A4. No further Pillar 3 refinement.
- **Simulator architecture:** E2 / E3 are impact-adjusted replay, not an interactive market (5.35 E4). A matched
  E0 / E2 / E3 trace is documented inside D2's smoke run (D2-T), not as a new programme.
- **After A4 and D1 / D2, the evidence decides:**
  - if amplitude is the demonstrated weakness: scalar recalibration for A5 (R1's frozen source and confirmation,
    5.37);
  - if structural market-response limitations are demonstrated: assess a simplified reactive mechanism within
    our data constraints (5.35 E4, identifiable pieces first);
  - otherwise: hybrid reactive replay stays a future extension, with E2 / E3 as interpretable baselines.
- These architectural ideas do not delay the freeze or expand A4's scope. The objective stays an empirically
  defensible, impact-aware backtester that gives meaningful execution outcomes beyond conventional replay.
- **June–August result (2026-12-11; `docs/p3_holdout_results.md`):** λ = 0.31, CI [−0.22, 0.88] under (iii):
  rule **R1**. It is not robust to window-invariant weighting (master-day CI [0.27, 1.01]), and realised costs
  depend on pre-start drift (F-57).
  - A5's first question is therefore the scalar candidate E2 × 0.364, confirmed only on Bybit V2 and HL's
    reserved period.
  - Next: A4 (with Pillar 3 part 2 and D1 / D2), unchanged in scope.
- **The user's decisions after the results (2026-12-11):**
  - E2 × 0.364 is the leading A5 candidate. It is a modelling choice: a burst is not a parent order.
    **Update 2026-12-14: not confirmed on sealed data (`docs/a5c_results.md`). The expanded ensemble is kept.**
  - The three limitations stay explicit (`docs/p3_holdout_results.md` §10).
  - Observation consistency is a provisional Part B requirement, with D2-T's per-feature report deciding any
    exemption (`docs/a4_addenda.md` O).
  - Cross-exchange diagnostics X1–X3 are documented for A5 and later state-dependent work (`docs/a4_addenda.md` X).
  - A4 is approved, unchanged in scope.
