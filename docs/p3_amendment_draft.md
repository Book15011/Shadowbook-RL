### Amendment 5 (DRAFT, 2026-12-09): Pillar 3 protocol (Hyperliquid); written before any Jun–Aug 2026 outcome

**Status:** draft v4, the final candidate for the user's review (decisions of 2026-12-09 included: testing
structure, loss, arrival price, amplitude diagnostics, representativeness, decay horizons, retained experiments).
Freeze conditions 1–4 in 5.31 are met; the final calibration values are in `results/sim/p3_power.json`. It becomes
frozen only when the user approves, and it is appended to the prereg, committed and pushed. Until then nothing in Jun–Aug is computed beyond what `docs/decisions.md` (2026-12-09, "holdout
information already examined") lists.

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
  shift 0.006) and stays powered.
  - **Option (a), current:** keep the noise-weighted squared loss as primary, and report the influence diagnostics.
  - **Option (b), proposed as a sensitivity or as the primary:** a Huber loss on the standardised residual
    u = (y − ŷ) √w, with c = the 99% quantile of |u| under E0 on April–May (c = 9.49, frozen). Calibration:
    MMI_cost 0.032; P-1 MDE (α = 0.05, June–August) 0.017; P-2 / P-3 MDE (Holm's α/2) 0.24; E2 vs E0
    d = +0.129 (SE 0.051). It moderates the tail (the 442-metaorder cluster's shift on P-2 falls from 0.080 to
    0.060) but does not remove it (`noise_weighted_huber99_proposal`).
  - **Recommendation:** (a), with the Huber loss as a pre-registered sensitivity. P-1 is robust either way, and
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
- the institutional-stratum bounds, the Bybit benchmark file and its md5, and the amplitude MMI (5.28).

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
- **Trigger for the A5 candidate "slow decay"** (5.25), restricted to the claim horizons (moved there with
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
    **Powered.**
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
| Slow decay component (exponential, power-law / propagator, or two timescales) | 5.18 trigger: retention at 5 min or 30 min below E3's prediction by > 0.15, with the CI excluding E3, in the isolated subset too |
| Stochastic or distributional own-impact | Coverage or pinball loss poorly calibrated (5.19) **and** a significant size or state slope of r² − b surviving both checks (5.20) |
| Directional state-dependent sensitivity k(z) | P2 or P3 residual bias concentrated in directional-flow, opposite-side-withdrawal or same-side-crowding states; incremental out-of-sample value over E3's inputs |
| Rolling or adaptive amplitude | A systematic residual trend across V1 quarters (Pillar 2) or across holdout months (Pillar 3) |
| Queue-reactive models, Hawkes kernels, reactive agents | Future research; not identified by the current data (snapshots show net liquidity changes, not individual cancel and replenish events) |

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
  - P-1: MDE (α = 0.05, June–August) 0.040 against the stratum's MMI_cost 0.081. **Powered.**
  - P-2 / P-3 (Holm's α/2): 0.150 / 0.118. Underpowered.
  - Amplitude: 0.70 (SE 0.20). MDE (α = 0.05, June–August) **0.52**; for the full sample 0.27.
- **Rule:** the stratum is powered for amplitude if its June–August amplitude MDE (α = 0.05, 80% power) is at
  most **0.25** (proposed amplitude MMI, in E2-amplitude units; for the user to confirm).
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

#### 5.31 Freeze conditions (user, 2026-12-09)
The amendment is frozen only after all of these:
1. The metadata pull is complete. The account mapping reaches at least 90% of taker volume, or the shortfall is
   logged as D-7. **Met:** the pull is complete, with no failed item (roles, sub-accounts, vaults, and
   `twapHistory` for all 2,560 TWAP accounts); 91.7% of taker volume.
2. `scripts/sim/p3_calib.py` is rerun on the full mapping (the final power analysis). The pre-set rule is applied
   mechanically, and Dec 2025–Mar 2026 is downloaded only if it selects A. **Met:** the final run
   (`results/sim/p3_power.json`, inputs hashed in `inputs_md5`) reproduces the check run's power values exactly
   and adds the TWAP section. The rule selects A; the 107 days are downloaded and unread.
3. The market-maker and vault with / without sensitivity runs are reported. **Met** (5.3, 5.21).
4. An independent code review has been run, and its findings are resolved or recorded. Done on 2026-12-09
   (`docs/decisions.md`): no result-changing bug. Fixed: the TWAP status mapping and triggered TWAPs, the
   holdout-period TWAP records, input hashing at the start of the run, coordinated-account clusters, the
   new-structure check's August leg, the arrival-check family and the D2-bc population, and pull robustness. Open:
   the loss's tail sensitivity (5.9, for the user).
5. The user reviews the final amendment. On approval it is appended to `docs/sim_validation_prereg.md`, and
   committed and pushed **before any June–August outcome is computed**. **Pending**, together with the three open
   points: the primary loss (squared, or Huber; 5.9), the amplitude MMI of 0.25 (5.28), and the slow-decay trigger
   at 5 / 30 min (5.18).
