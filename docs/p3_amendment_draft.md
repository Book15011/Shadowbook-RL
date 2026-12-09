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
