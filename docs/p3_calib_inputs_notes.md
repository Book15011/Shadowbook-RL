# Pillar 3 calibration inputs missing at the 5.12 freeze: implementation notes

**Label for every result that uses these inputs:** "calibration inputs computed after part 1's June–August results were
known".

**Revised 2026-12-12 after an independent review.** Resolution A-16 in `docs/a4_inventory.md` fixes the roles:
(iii) is primary and (i) is secondary. What changed:
- the quintile NE no longer pools low-count quintiles. Only its (iii) values changed. It now reproduces
  `p3_estimand.json`'s P-3 value under both specs;
- roles and labels, the status of the E3 V3 fit, and the disclosures D12–D15;
- every other number is identical to the first version.

**Status.** These inputs were computed after the 5.12 freeze. This is a documented deviation that the owner approved,
under three safeguards:

1. April–May 2026 only;
2. the frozen equations, procedures, buckets and fallbacks are followed;
3. every substantive new modelling decision is listed in the last section and marked EXPLORATORY.

No June–August data, holdout table or holdout result was opened by the agent that wrote the script. The account
mapping it uses was pulled on 2026-12-09; it holds no prices and was fixed before part 1.

| File | md5 |
|---|---|
| `scripts/sim/p3_calib_inputs.py` | `5b30d191295fdd4ca9ec3bedaa9d4fc4` |
| `results/sim/p3_calib_inputs.json` (the output; deterministic, no timestamps) | `ae2fdb9db3d01bb8649036639631c65f` |

**Run** (49 s; hlenv numpy 2.2.6 and duckdb; at most 4 threads):

```
cd /home/ubuntu/test/lob-execution-hma-t7
/home/ubuntu/test/hlenv/bin/python -I scripts/sim/p3_calib_inputs.py $PWD \
  /tmp/review_checks/p3/ho/cal_table.npz /tmp/review_checks/p3/ho/cal_table.json \
  $PWD/results/sim/p3_inst_v2.npz /tmp/review_checks/p3/ho/frozen_inputs.json $PWD/data/hl_btc /tmp/review_checks/p3/calin
```

A second run into a separate directory produced a byte-identical JSON (same md5).

## 0. Inputs, guards, samples and conventions

**Inputs.** The JSON's `inputs_md5` records the md5 of every input:

| Input | md5 |
|---|---|
| cal_table.npz | 41b8a5ea… |
| cal_table.json | 9bcfd331… |
| p3_inst_v2.npz | 597e08d8… (= the frozen `inst_v2b.npz` in p3_amp_transfer.json; asserted) |
| frozen_inputs.json | 9511bb26… |
| f2_frozen.json | 9358a015… |
| f1_values.json | fe152c03… |
| p3_power.json | 2957512e… |
| p3_estimand.json | b728285e… |
| p3_amp_transfer.json | 013b7a4a… |
| impact_state.py | f34ff9fe… |
| market_impact.py | 19e821fa… |
| p3_estimand.py | 9e2f4d3b… (= its md5 recorded in p3_estimand.json; asserted) |
| this script | 5b30d191… |

The JSON also records:
- the md5 of each of the 122 raw parquet files (61 fills and 61 books), in `raw_files_md5`;
- a combined digest of those files (`b732cc43…`).

**Guards** (all asserted):
- raw files are globbed as `date=2026-0[45]-*` only, and every file date must lie in 2026-04-01..2026-05-31;
- exactly 61 + 61 raw files;
- every raw timestamp lies in [2026-04-01, 2026-06-01);
- the table's `t0` / `t1` lie in the same window, and its `window_loaded` is `2026-04-01..2026-05-31`;
- `day` lies in 2026-04-02..05-31;
- paths containing `ja_`, `hl_btc_confirm` or `raw_simval` are refused.

**Samples and weights**
- **Spec i (secondary):** the primary hidden-metaorder sample (`keep`, 51,188 rows) with w = 1/max(b, b_floor), b_floor = 0.4117619145045019 bp² (5.9's floored noise weights).
- **Spec iii (primary; A-16):** estimand (iii) of 5.33/5.36.
  - Population: the v2 institutional flag, 5,944 rows and 313 masters.
  - Weights: account-balanced, w = wN / W_master × W / M (p3_estimand `weights`).
  - Kish n = 424.

**Conventions**
- **Cut points:** unweighted `np.quantile` over the spec's April–May sample (the p3_calib.py convention for the NE quintiles and drift terciles).
- **Bins:** half-open [lo, hi), via `searchsorted(side="right")` (F2).
- **Months:** split by t₀.
- **Weighted quantiles:** F2's `wq` (no interpolation).
- **Kish n:** computed with the same weights.

## Reproduction checks (all asserted in the script and recorded in `reproduction_checks`)

| Check | Result |
|---|---|
| n primary / masters / coordinated clusters | 51,188 / 3,986 / 3,447 (p3_power, p3_estimand) |
| n institutional v2 | 5,944 (the table's own `inst` is v1: 5,962) |
| b_floor recomputed (5% quantile of b) | identical to the frozen 0.4117619145045019 |
| w = 1/max(b, b_floor) vs table wN | identical |
| Kish n_eff | 10,863.109 (p3_power) |
| m_hl recomputed from z_hl, frozen coef and norm | max abs diff 0 |
| λ_E2 / λ_E3 on April–May, spec i | 0.39186847 / 0.36511666 (p3_estimand, to 1e-16) |
| λ_E2 / λ_E3 on April–May, spec iii | −0.12539063 / −0.07824360 (p3_estimand, to 1e-16) |
| April and May fold amplitudes, all 7 shapes | equal p3_power `amplitudes_by_fold_Apr_May` |
| NE (Q/V quintile) fold cuts and means | equal p3_power C3 (max diff 0) |
| Cross-fit mean losses: E0, E2, E3, AL-pub, P-weak, P-strong | equal p3_power `mean_loss_crossfit` |
| AL-pub rebuilt from 0.314·x_P + 0.142·x_T | max rel diff 7e-16 |
| E3 V1 rebuilt as y_sim/norm·U·clip(1 + z·c_B) | max rel diff 4e-16 |
| transient_level_factor(0.14, 60 s) | 0.899827 = frozen y_e3 / y_sim |
| Raw April–May rebuild: 26,796,791 taker fills (= cal_table.json), 87,838 books, 17,279 five-minute buckets | ok |
| Frozen ref_hl (depth5m, vol60, gross5m, 24 tod values) | reproduced exactly (max rel diff 0) |
| Frozen norm_hl 1.0369170026993801 | reproduced exactly |
| V3 E2 machinery at δ = 0.5 | y = 1.396 λ_E2 |
| V3 E3 machinery at the Bybit coefficients | A = λ_E3 · y_sim / norm_hl |

---

## Item A: duration-tercile cuts and the other calibration cuts

**Frozen text**
- 5.12: "the duration-tercile cuts".
- 5.11: "Costs by bucket: duration terciles (calibration cuts) × participation buckets (< 1%, 1–5%, 5–10%, 10–30%, > 30%)."
- The text also uses other cuts without giving numbers:
  - 5.18 "volatility terciles; depth terciles";
  - 5.19 "coverage … conditional on volatility, depth, duration and participation terciles";
  - 5.20 "size quintile" and "the state terciles";
  - 5.22 "Q/V_D quintile × duration tercile cells (calibration cuts from the real metaorders)".

**Implementation**
- Duration T = t_end − t₀ (table `Tsec`).
- Participation is the table `eta`, as defined in 5.6: Q / taker volume in [t₀, t_end], own volume included.
- Volatility is vol60 at t₀ and depth is depth5m at t₀ (the 5.16 E3 state).
  - vol60 and gross5m are recovered as ref_hl × exp(z_hl). This is exact above the state_z floors of 1e-3.
- The pre-start σ_s (√s2) and σ_D terciles are also given, in case "volatility" is read as σ_s.

**Values (spec i, n = 51,188): the 5.12 duration-tercile cuts are 66.080 s and 1,205.35 s**

| Variable | Cuts |
|---|---|
| Duration terciles (s) | 66.0797, 1205.35 |
| Participation buckets (fixed) | 0.01, 0.05, 0.10, 0.30 |
| Participation terciles | 0.000201, 0.01691 |
| Q/V_D quintiles | 1.3820e-07, 1.2162e-06, 1.1823e-05, 6.5133e-05 |
| vol60 terciles (bp/√s) | 0.33576, 0.65250 |
| depth5m terciles (BTC) | 57.075, 69.028 |
| gross5m terciles (BTC) | 61.231, 181.960 |
| σ_s terciles (bp/√s) | 0.50860, 0.79873 |
| σ_D terciles (daily, fraction) | 0.016700, 0.020915 |

Spec iii's own cuts are in `cuts.by_spec.iii` (for example, duration terciles 153.0 s and 381.7 s).

---

## Item B: V2 scalars, SQ-cal and NE fits

**Frozen text**
- 5.12: "the SQ-cal / AL-cal / NE fits; the V1 references, the V2 scalars and the V3 refits".
- 5.8 V2: "one scalar multiplying the model's predicted cost (through-origin LS)".
- 5.9: "The V2 amplitude refits use the same weights", and E2 after V2 "is the same predictor as SQ-cal".
- 5.7 NE: "Mean calibration cost per duration × participation bucket".

**Implementation**
- **V2 scalar:** λ = Σw·x·y / Σw·x², with x = the table's V1 prediction, fitted on April–May (the 5.12 value). April and May fold values are also given.
- **SQ-cal:** Y = (2/3)·1.396·λ_E2.
- **E3-bybitref:** listed for reference only; it is V0 plus a scalar, not a V2 model.
- **NE conflict.** The two definitions disagree:
  - 5.7 says duration × participation;
  - p3_calib.py / p3_estimand.py and 5.32 C3 use weighted means by **Q/V_D quintile**.
  - Both are fitted on April–May with the spec weights and spec cuts:
    - `NE_QV`, with no fallback;
    - `NE_DP`, with a fallback (D2).
  - A-16: `NE_QV` is used, and `NE_DP` is reported beside it.

**Values (spec i, April–May)**

| Model | V2 scalar |
|---|---|
| E2 | 0.391868 |
| E3 | 0.365117 |
| AL-pub | 0.024157 |
| P-weak | 0.363617 |
| P-strong | 0.293928 |
| SQ-pub | 0.607832 (equivalent to E2) |
| E3-bybitref | 0.522230 (reference only) |

- **SQ-cal Y = 0.364699.**
- **NE_QV means by Q/V quintile (bp):** −0.1355, −0.8394, 1.2508, 0.9819, 1.1221.
- **NE_DP:** 15 cells.
  - The third duration tercile (≥ 1,205 s) has means of −5.32 bp (< 1% participation) and −3.69 bp (other buckets, pooled because Kish n < 100).
- **Spec iii, April–May:**
  - λ_E2 −0.1254, λ_E3 −0.0782, SQ-cal Y −0.1167;
  - NE_QV means by quintile (bp): −0.594, 1.451, −0.303, −0.305, −0.225. Four of the five have Kish n of 47–75, so
    they are noisy.

---

## Item C: 5.19 scaled conformal intervals

**Frozen text (5.19)**
- "u = (y − ŷ) / √b, with b the schedule-aware background variance (5.20)."
- "The amplitude is fitted on April; quantiles of u are taken on May, per duration tercile × participation bucket. The fallback is pooling over participation when a cell's Kish n < 100, and over everything after that."
- "The interval is ŷ + q_τ(u) √b, for τ ∈ {0.10, 0.90}, and for {0.95, 0.99} where the cell has at least 1,000 May metaorders (otherwise the pooled tail quantile is used and flagged)."
- "Frozen at 5.12."
- "For all models under V2."

**Implementation**
- **Models:**
  - E0;
  - E2, which is identical to SQ-cal and to SQ-pub under V2, and equals E2-taker / E2-noext for all-taker hidden metaorders;
  - E3, AL-pub, P-weak and P-strong, each with its April amplitude;
  - AL-cal, with (γ, η) fitted on April;
  - NE_QV and NE_DP, with April means.
- **Cells:** May quantiles per duration tercile × participation bucket (spec cuts).
- **Central τ (0.10, 0.90):** the chain cell → pooled over participation within the duration tercile → all May. A level is used if its Kish n ≥ 100.
- **Tail τ (0.95, 0.99):** the same chain. A level is used only if it has ≥ 1,000 May metaorders **and** Kish n ≥ 100 (D4). A pooled level is flagged (`flagged_pooled_tail`).
- **Extra tail levels (EXPLORATORY):** 0.005, 0.01, 0.025, 0.05, 0.975, 0.995, with the same rule.
- **Quantiles:** weighted (`wq`, spec weights). An unweighted sensitivity is given for spec i.
- **Which amplitude to apply out of sample** (`which_amplitude_out_of_sample`): the frozen interval pairs the **April-fitted** ŷ with the May quantiles. That pairing is split conformal, with May as the out-of-sample calibration set. Pairing the May quantiles with the April–May V2 scalar would make May in-sample for the amplitude. The April–May scalar is listed next to the April fit for reference.
- **Checks (EXPLORATORY):**
  - May in-sample coverage;
  - April coverage using the May quantiles;
  - a within-May split, with quantiles from odd days scored on even days and vice versa.

**Values (spec i, weighted; full tables in `conformal_5_19.by_spec.i.weighted.<model>`)**
- **April amplitudes:**
  - E2 0.372656, E3 0.342783, AL-pub 0.023104, P-weak 0.347752, P-strong 0.285532;
  - AL-cal γ = 0.722767, η = 0.0025103.
- **Central fallback levels per cell (in the 15-cell order):** `000000000101111`.
- **Tail fallback levels per cell:** `001100011101111`. 9 of 15 cells use a pooled tail and are flagged.
- **E2 example:**
  - cell (shortest tercile, < 1%): q10 −1.178 and q90 1.195 (u units); q95 1.93, q99 10.18;
  - weighted mean 80% width 3.1 bp.
- **Coverage, all models:**
  - May in-sample: 80% interval 0.800–0.802; upper 95% 0.947–0.950; upper 99% 0.990–0.991.
  - Within-May split: 0.795–0.804 / 0.941–0.949 / 0.986–0.989.
  - **April with the May quantiles: 0.711–0.755 / 0.920–0.929 / 0.983–0.984.**
  - Coverage is not stable between the two months. The direction depends on the weights (next lines), so this does
    not predict under-coverage in June–August.
  - The unweighted sensitivity covers April at 0.79–0.81.
- **Spec iii:** 10 of 15 cells fall back to all of May and 5 to their duration tercile (Kish n < 100). In-sample
  coverage is 0.79–0.81, the split is 0.75–0.80, and April is 0.82–0.85.

---

## Item D: 5.20 flexible mean, regressions and background check

**Frozen text (5.20)**
- "r = y − ŷ (V2 prediction)".
- "Regression: r² − b on predicted impact, Q/V_D, participation, duration, σ_D and the state terciles, by WLS with weights 1/b². Two-way clustered."
- "Separating the mean model: the test is repeated with r from a flexible mean (NE over duration × participation × size quintile cells, fitted on April and scored on May)."
- "Background check: the same regression for E0, i.e. raw y² − b on the same covariates. This shows whether b is calibrated where impact is negligible (the smallest Q/V_D quintile)."

**Implementation**
- **Flexible mean:** 3 × 5 × 5 = 75 cells (spec cuts), with spec-weighted means of y.
- **Fallback (D3):** Kish n < 100 → pool over participation → pool over participation and duration (size kept) → all.
- **Two fits are given:**
  - fitted on April (the frozen check, scored on May);
  - fitted on April–May, the version to apply out of sample (D3).
- **Regressions:**
  - **EXPLORATORY reference values on calibration data:**
    - May, r from E2 under V2 with the April amplitude;
    - May, r from the April flexible mean.
  - **E0 background:** on April–May and on May, plus a floored-weights sensitivity.
  - **Design:** [1, predicted impact (E2-V2, April amplitude), Q/V_D, participation, duration (s), σ_D, T2/T3 dummies for depth5m, vol60 and gross5m (spec-i cuts)].
  - **Standard errors:** CGM two-way (coordinated cluster × UTC day), with the max rule per coefficient (D9).
- **Background check by Q/V_D quintile (April–May):**
  - the intercept-only 1/b²-WLS mean of y² − b, with a two-way CV3 SE (p3_estimand `TwoWay`);
  - plus u² diagnostics.

**Values**
- **Flexible-mean fallback counts (levels 0/1/2/3):**
  - spec i: April 18/32/25/0; April–May 32/18/25/0;
  - spec iii: April 0/0/0/75 (it degenerates to the grand mean); April–May 0/0/15/60.
- **May mean weighted loss, spec i, April-fitted models:**

  | Model | Loss |
  |---|---|
  | flexible NE | 6.794 |
  | NE_QV | 6.923 |
  | NE_DP | 7.019 |
  | E2-V2 | 7.001 |
  | E0 | 7.145 |

- **Regressions (spec i):** no covariate has |t| > 1.6 in any of the five regressions. The May E2-V2 and flexible-mean versions are similar.
- **Background, smallest Q/V_D quintile** (n 10,237; mean E2-V2 prediction 0.018 bp):
  - WLS mean of y² − b: 3.03 bp² (SE 6.68);
  - Σy²/Σb = 3.06;
  - mean u² = 6.51, but median u² = 0.331 against 0.455 for χ²₁;
  - share |u| ≤ 1.2816 = 0.757.
  - Reading: b is too large for the typical metaorder and too small in the tail.

---

## Item E: 5.24 AL-cal

**Frozen text**
- §3: "The same form, its coefficients fitted on the calibration period (exponents as published, and separately free)".
- 5.7: "J = I/2 + η σ_D |Q/(V_D T_v)|^{3/5}".
- 5.24:
  - "Same primary loss as 5.9 (noise-weighted)";
  - "every model predicts mid impact (charge), and the same half causal spread is subtracted from every realised cost; fees are excluded from both";
  - "AL-cal: the temporary term uses clock duration in days (expected market volume V_D·T), which is causal. The volume-time variant (actual market volume during execution) is secondary."

**Implementation**
- **Form:** ŷ = γ·[0.5 σ (Q/V)(Θ/V)^0.25·1e4] + η·[σ (Q/(V·T))^0.6·1e4].
  - Θ = 2.1e7 BTC.
  - T = max(T_sec, 10)/86400 days. This reproduces p3_calib's AL-pub exactly.
- **Fit:** (γ, η) by WLS without an intercept on y, which is half-spread-netted and fee-free (the table's y), with the spec weights.
- **Volume time:** Q/(V_D·T_v) = Q / V_exec = participation, so the variant is computable.
- **Non-negative fit:** reported when a coefficient is negative.
- **Free exponents (D6):** α (on Q/V) and β (temporary) on F2's AL grid 0.20–1.50.

**Values**

| Spec / variant | γ | η | Note |
|---|---|---|---|
| i, clock time, April–May | 0.82145 | 0.0024738 | April 0.72277 / 0.0025103; May 0.90197 / 0.0024959 |
| i, volume time (secondary) | 1.38016 | 0.0037705 | |
| i, free exponents (clock) | 0.0456 | −0.0044 | α 0.28, β 0.47; collinearity r 0.87; the non-negative fit keeps only γ = 0.0294 |
| iii, clock time | −10.28 | 0.0316 | non-negative fit: γ 0, η 0.00149 |
| iii, volume time | −8.36 | 0.0280 | |

- Cross-fit check (spec i): AL-cal gains 0.075 over E0 (volume time 0.087), against 0.140 for E2-V2.

---

## Item F: 5.8 V3 full local refit

**Frozen text (5.8)**
- "(V3) Full local refit | E2: y and the exponent; E3: y and the multiplier coefficients. The transient share and half-life stay from Bybit (not identified from costs alone; stated)".
- "All in normalised units: cost / (σ_D · 10⁴) against Q / V_D".
- 5.11: "V0, V1 and V3 for all models."

**Implementation**

*E2*
- ŷ = y σ (Q/V)^δ·1e4/(1+δ). This is the env's integrated charge, (2/3)·y at δ = ½, generalised.
- δ on F2's SQ-cal-d grid 0.20–1.00 (step 0.01). y is WLS through the origin, and the δ with the minimum loss is kept.
- `Y_sq_form` = y/(1+δ) is the F2 SQ-cal-d convention. The fitted prediction does not depend on the convention.
- A wider grid, 0.05–1.50, is also given (EXPLORATORY).

*E3*
- ŷ = A·U·clip(1 + z·c, 0.75, 1.35), with U = pred_E3/(y_sim·m_hl). U is the transient recursion per unit amplitude, with share 0.14 and half-life 60 s from Bybit.
- Clip bounds and the V1 references are kept.
- (A, c) minimise the weighted SSE, with A profiled out. Nelder–Mead is run from 12 starts:
  - the Bybit coefficients;
  - zero;
  - the unclipped WLS;
  - a clip-regime iteration;
  - 8 seeded random starts.
- The norm for the new c is recomputed from raw April–May data by the T20 rule. This reproduces the frozen norm_hl at the Bybit c.
- Then y_sim = A·norm and y_e3 = y_sim × 0.899827.
- **Identification diagnostics:** clip saturation, near-optimal runs, loss along k·c, and leave-largest-cluster-out. An unclipped linear-multiplier fit is given as an EXPLORATORY alternative (D8).

**Normalised units.** The bp loss with weights w equals the normalised-unit loss with weights w·(σ_D·1e4)². So the fit is the same in either unit.

**Values (spec i, April–May)**

*E2 V3*
- δ = 0.23, y = 0.060331, Y_sq_form = 0.049050.
- Mean loss 6.1404, against 6.1960 at δ = 0.5.
- Not on a grid edge, and the wide grid gives the same result.
- Fold values: April δ 0.20 (on the edge) and May 0.32.
- Leave-the-largest-cluster-out (that cluster holds 45% of the weight): δ 0.27.

*E3 V3 (best of 12 local starts; not the minimiser)*
- c = [−0.7069, 4.3951, −1.4425, 6.4269];
- A = 0.51779, norm 1.04439, y_sim 0.54078, y_e3 0.48661;
- mean loss 6.18994 against 6.19183 for V2;
- **94.6% of rows sit at a clip bound** (22.8% with the Bybit c).
- **A lower loss exists.** The review found c ≈ [46.6, 124.9, −49.2, 149.4], with a weighted SSE of 316,818 against
  316,851 here, and 99.8% of rows at a clip bound. The loss is flat beyond that point, so no finite coefficient vector
  is well determined.
- The stored fit came from one of the 8 random starts (seed 20261211, normal SD 0.5 around the Bybit coefficients), and
  it is not stable:
  - the second-best run is 10.6 SSE worse with c = [−0.16, 0.99, −0.24, 1.45];
  - without the largest cluster, c = [0.24, 0.24, 0.07, 0.87];
  - the fold fits differ widely;
  - cross-fit, V3 gains 0.139 over E0, against 0.142 for E3-V2.
- **Reading: the E3 V3 coefficients are not determined by April–May costs.** They must not be interpreted.
- Unclipped alternative (EXPLORATORY): A 0.5442, c [−0.109, 0.216, −0.082, 0.370], y_sim 0.5419.

*Spec iii*
- E2 V3: y < 0 and δ on the upper edge (1.0; 1.5 on the wide grid). Not meaningful.
- E3 V3: A < 0, 99.6% of rows at the clip bounds, and the loss falls monotonically along k·c, so there is **no finite minimiser**. Not identified.

---

## Not computable or not defined

1. **V3 for models other than E2 and E3.** 5.11 says "V3 for all models", but 5.8 defines V3 only for E2 and E3. For AL-cal the published-exponent and free-exponent fits are the nearest analogue (Item E). For P-weak, P-strong and NE no V3 is defined, so none was invented.
2. **E3 V3 under spec iii, and E2 V3 under spec iii.** Computed, but not identified, or with a negative amplitude (Item F).
3. **The spec iii flexible mean and NE.** They degenerate to (near-)grand means: with account-balanced weights, almost no cell reaches Kish n ≥ 100.
4. **5.19 holdout scores.** Pinball loss, interval score, residual autocorrelation and holdout coverage are holdout scoring quantities. They are not calibration inputs and were not computed. Only the calibration checks were.
5. **5.20 inference on the holdout.** Not touched. The regressions here are calibration reference values only.

---

## SUBSTANTIVE NEW MODELLING DECISIONS

The frozen text does not settle these. Resolution A-16 settles D1 and D2, so (iii) is not exploratory because of D1.
Results that rest on the other items are exploratory. All of them, A-16 included, were settled after part 1's
June–August results were known.

- **D1. Specs (settled by A-16: (iii) primary, (i) secondary).**
  - 5.9 / 5.19 / 5.24 are written for the primary sample with w = 1/max(b, b_floor) (spec i, used as main).
  - 5.9 was later "superseded by 5.33": "The loss weights follow the estimand chosen in C1", and the estimand is (iii).
  - Every input is therefore also given under spec iii: institutional v2, account-balanced weights, and spec iii's own cuts.
  - The text settles the weights of the loss and of the V2 / SQ-cal / AL-cal refits. It is silent on the sample of
    the cuts and on the population and weights of 5.19. A-16 uses each spec's own sample and weights.
  - The 5.20 regressions and background check exist for spec i only.
  - Under spec iii the amplitudes are negative and most cell-based inputs degenerate.
- **D2. NE definition (settled by A-16) and the NE_DP fallback (EXPLORATORY).**
  - 5.7 defines NE per duration × participation bucket; the calibration code and 5.32 C3 use Q/V_D quintiles. Both are given.
  - NE_DP has no frozen fallback, so the 5.19 rule (Kish n < 100 → pool participation → all) is borrowed.
- **D3. 5.20 flexible-mean fallback and use (EXPLORATORY).**
  - The text gives no fallback for the 75 cells. Kish n < 100 → pool participation → pool duration (size kept) → all is used.
  - The text names only the April → May check. An April–May fit for out-of-sample use is added.
- **D4. 5.19 tail rule details (EXPLORATORY).**
  - The tail is used only where the cell has ≥ 1,000 May metaorders and also Kish n ≥ 100. The Kish condition is added.
  - "The pooled tail quantile" is read as the same chain: pooled over participation first, then all May.
  - Extra tail levels are given: 0.005, 0.01, 0.025, 0.05, 0.975, 0.995.
  - Quantiles are weighted with the spec weights, with an unweighted sensitivity.
  - The text says neither whether quantiles are weighted nor whether coverage is weighted.
- **D5. Interpretation, not new (listed for visibility).** Out of sample, the 5.19 intervals use the April-fitted ŷ together with the May quantiles, not the April–May V2 scalar.
- **D6. AL-cal free exponents (EXPLORATORY).**
  - Both α (Q/V) and β (temporary) are freed on F2's AL grid; δ = 0.25 on Θ/V is kept.
  - A non-negative fit is given where a coefficient is negative.
- **D7. V3 E2 grid (EXPLORATORY for the wide grid only).**
  - The 1/(1+δ) normalisation only sets the convention of the reported y.
  - The wide grid 0.05–1.50 is an addition to F2's 0.20–1.00.
- **D8. V3 E3 estimation (EXPLORATORY).**
  - The objective is non-convex, flat and partly unbounded (clip saturation). The choices are:
    - the 12-start Nelder–Mead, with the best run kept;
    - the identification flags;
    - the unclipped-linear alternative.
  - Freezing any E3 V3 coefficient set should be an explicit owner decision, given the instability shown.
- **D9. 5.20 regression specification (EXPLORATORY).**
  - Covariates enter in levels.
  - "State terciles" = depth5m, vol60 and gross5m terciles at t₀ (5.16 state), with tercile 1 as the reference.
  - "Predicted impact" = E2-V2 with the April amplitude, also in the E0 background regression.
  - The 1/b² weights are unfloored, with a floored sensitivity.
  - CGM two-way SEs, with the 5.33 max rule applied per coefficient.
- **D10. Cuts and volatility (EXPLORATORY).**
  - Volatility / depth terciles use vol60 / depth5m at t₀.
  - Cuts are unweighted quantiles.
  - Spec iii uses its own cuts.
  - σ_s and σ_D terciles are given as alternatives.
- **D11. Calibration diagnostics (EXPLORATORY, not inputs).** These are diagnostics only:
  - cross-fit April ↔ May losses for every fitted model;
  - the 5.19 April and day-parity coverage checks;
  - leave-the-largest-cluster-out refits.
- **D12. The 10-second floor on clock time in AL-cal (EXPLORATORY).** It comes from `p3_calib.py`; 5.24 does not
  mention it. It affects 7.0% of spec i rows and no spec iii row. The spec i fit is sensitive to it:

  | Floor | γ | η |
  |---|---|---|
  | 1 s | 1.545 | 0.00040 |
  | 10 s (used) | 0.821 | 0.00247 |
  | 60 s | −0.218 | 0.00940 |

- **D13. Cuts use April–May together** for the April-fitted NE and the flexible mean as well. `p3_calib.py` used the
  training month's cuts. No outcome is involved, but the April fit is not strictly April-only.
- **D14. Account balancing uses both months together,** then splits by month, as `p3_estimand.py` does. So masters are
  not exactly equally weighted within May.
- **D15. E3 V3 optimiser.** Seed 20261211, 8 random starts with normal SD 0.5 around the Bybit coefficients, 4 fixed
  starts. The fit kept is the best of these, not the minimiser.
