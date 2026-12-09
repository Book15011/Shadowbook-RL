### Amendment 5 (DRAFT, 2026-12-09): Pillar 3 protocol (Hyperliquid); written before any Jun–Aug 2026 outcome

**Status:** draft for the user's confirmation of item 5.9 (the primary comparison). It becomes frozen when
appended to the prereg, committed and pushed. Until then nothing in Jun–Aug is computed beyond what
`docs/decisions.md` (2026-12-09, "holdout information already examined") lists.

**Approvals (user, 2026-12-09):** the methodology of the data-checks proposal, with the refinements below. No
further market-data downloads. The metadata API pull (account roles, sub-accounts, vault details, TWAP intent) is
approved.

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

#### 5.4 Account mapping
- **Source:** `userRole` (sub-account → master), expanded with `subAccounts` for every master found
  (`scripts/sim/hl_meta_pull.py`). Addresses not mapped count as their own master.
- **Coverage:** reported as the share of BTC two-sided volume and of taker volume. **Target ≥ 90%.** A shortfall
  is reported as a deviation.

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
  - TWAPs of excluded masters (vaults, market makers) are excluded in the primary TWAP analysis, as in 5.3.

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

**Proposed primary family** (hidden metaorders, primary cell, primary exclusions, V2, Jun–Aug):
- **P-1:** E3 vs SQ-cal. Does state and transient information add to a locally calibrated square-root law?
- **P-2:** E3 vs NE.
- **P-3:** E2 vs NE. Does the square-root structure beat a calibrated naive baseline?

**Test details:**
- **Metric:** skill S = 1 − MSE_model / MSE_baseline on per-metaorder cost (bps).
- **Inference:** two-way block bootstrap clustered by master and by day. Masters and days are resampled
  independently; a metaorder's multiplicity is the product of the two. 2,000 resamples, seed 20261209.
- **Holm** across P-1..P-3.
- E2 vs SQ-cal is reported under **V0** (Bybit's y vs locally fitted Y: the calibration-transfer effect),
  as a secondary.
- **Reporting:** per metaorder (primary), and **per master** (each master's mean loss differential, averaged with
  equal weights across masters), so a few heavy masters cannot drive the result.

#### 5.10 Robustness across the grouping grid
A conclusion holds only if all three are true:
- it is significant in the primary cell (after Holm);
- it has the same sign in at least 10 of the 12 cells;
- no cell shows a significant opposite sign (bootstrap 95% CI excluding 0).

#### 5.11 Secondary and exploratory (reported regardless of outcome; no claim rests on them alone)
- **TWAP populations:**
  - completed, incomplete / failed, and missing intent, separately;
  - the size test on intended size and planned duration.
- **Variants:** V0, V1 and V3 for all models.
- **Exclusions:** with and without vaults and market makers (5.3).
- **Arrival price:** D1 and the 1-minute book mid.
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
- the expected **minimum detectable effect** of P-1..P-3: the SD of master × day cluster means of the loss
  differential on calibration, scaled to the holdout's expected number of clusters.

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
- **Decision:** **D2 stays primary.** It has the smallest directional bias and the lowest RMSE of all four.
  - Its residual bias (about +0.02 bp, understating cost) is reported next to every cost result.
  - D1, D4 and the book mid are sensitivity estimators.
- **Pillar 2 targets:** both R-raw and R-ctl remain available after the pressure-model correction. Every F2 cell
  has a `raw` and a `ctl` entry (`f2_frozen.json`), and A4 scores both.

#### 5.18 Post-completion decay (priority diagnostic)
- **Why:** E3 has only a short-timescale transient (14% of the impact, 60 s half-life), so it predicts that about
  86% of impact is permanent. **It has no slow-decay component.** Nothing in T20 tested decay beyond minutes.
- **Response:** r(h) = ε (p(t_end + h) / p₀ − 1) × 10⁴ bps, with the trade-based price.
  - **Anchor:** h = 10 s after the last fill. The last fill itself sits on the metaorder's side of the spread.
  - **Horizons:** h ∈ {5 min, 30 min, 2 h, 1 day}.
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
- **Trigger for the A5 candidate "slow decay"** (5.23):
  - R(2 h) or R(1 day) is below E3's predicted retention by more than 0.15;
  - the two-way 95% CI excludes E3's value;
  - the same direction holds in the isolated subset.
- **Not adopted from the literature:** a two-thirds permanent share, or near-complete relaxation. The Donier papers
  are cited only for what they report (`docs/references.md`).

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
- **Result** (`p3_power.json`; n = 50,614 hidden metaorders, 4,037 masters; provisional mapping at 88.9% of taker
  volume):
  - Impact explains about 1% of cost variance: mean E2² / mean b = 0.010; median E2 cost 0.33 bp; median √b 5.4 bp.
  - **Noise-weighted loss is required.** With unweighted bps² loss, E2 does not beat E0 and NE wins through
    selection. Proposed primary loss: (y − ŷ)² / b.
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
- **Choice by the rule: Option A.** Neither option meets the targets; A gives about 15% smaller primary MDEs and
  about 40% smaller confirmation MDEs. The user reviews this before freezing.
- **Fixed once frozen:** the choice is part of this amendment and does not change after any June–August outcome.

#### 5.22 Identity-shuffle diagnostic (April–May only; secondary)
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
- **Comparisons:**
  - E3 vs AL-cal;
  - P-weak vs E2 and P-strong vs E2;
  - P-weak / P-strong vs AL-cal.
- **Same metric and bootstrap** as 5.9, Holm within this secondary family of four.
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
| Slow decay component (exponential, power-law / propagator, or two timescales) | 5.18 trigger: retention at 2 h or 1 day below E3's prediction by > 0.15, with the CI excluding E3, in the isolated subset too |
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
