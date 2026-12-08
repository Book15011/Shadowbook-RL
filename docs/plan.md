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
