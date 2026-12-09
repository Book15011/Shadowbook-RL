# Barone & Lillo (2026) — METHODS ONLY

**Paper:** D. Barone and F. Lillo, "Trading in the Sunshine or in the Shade: Market Impact, Liquidity, and Adverse Selection on Hyperliquid", arXiv:2606.15715.
**Version transcribed:** the PDF served at https://arxiv.org/pdf/2606.15715 is **v2, dated 30 Nov 2026** (stamp on p.1), 38 pages. v1 was submitted 14 Jun 2026. The abstract page gives a shorter title ("...Market Impact and Adverse Selection on Hyperliquid"); the v2 PDF title adds "Liquidity". The PDF header also says it was prepared for the 2nd INFORMS Conference on Financial Engineering and FinTech (Nov 6–7, 2026).
**Scope of this file:** design, definitions, filters, estimators and robustness grids. **There are no impact, cost, decay or fit results here.** Those are in `bl_values.md` / `bl_values.json`. Sample sizes, thresholds, tercile cut-offs and periods are included because they are method parameters.
**Reference convention:** "p.N" means the PDF page number (the printed page number is the same). "§" means a section of the paper.

---

## 0. Research design in one paragraph (§1 p.2; §3 pp.6–7)
The paper compares two groups of large orders on Hyperliquid perpetuals:
- **Visible metaorders:** protocol-native TWAP orders. Their direction, size and horizon are public on-chain from the moment the order is submitted. The paper treats them as "sunshine trading".
- **Hidden metaorders:** reconstructed ex post from address-level market-order flow. Their parent order is never disclosed.

The paper tests four predictions of Admati & Pfleiderer (1991):
- **H1:** announcers pay a lower execution cost.
- **H2:** announced flow leaves a smaller permanent impact.
- **H3:** the effect on the costs of nonannouncers is ambiguous.
- **H4:** the book supplies liquidity toward announced orders, and the response increases with order size.

The comparisons are explicitly **observational**, because traders self-select into announcing (§3 p.6, §6 p.24). The paper's own definition of "hidden" is that the parent order is undisclosed; it does not mean non-displayed limit orders (§3 p.6).

---

## 1. Data
| Item | Value / description | Ref |
|---|---|---|
| Venue | Hyperliquid, a fully on-chain CLOB Layer-1. Only perpetual futures are studied (spot not used) | §4 p.7–8 |
| Instruments | **199 perpetual markets**: linear perps on the oracle index, no expiry, hourly funding, USDC-margined. Sizes are in USDC notional, treated as USD | §4 p.8 |
| Coins | The paper does not list them individually ("not stated"). A sub-analysis uses the "50 most liquid markets" | p.8, p.17–18 |
| Sample period | **July 28, 2025 – March 23, 2026** | §4 p.8 |
| Trades source | Hydromancer "Reservoir" public data layer. One row per side of each fill, with time, market, direction, price, size, address, order id, taker/maker flag, liquidation flag and native-TWAP-child flag | §4 p.8 |
| Book source | 0xArchive: **6.3 billion snapshots**, about **2 per second**, **10 levels per side**. Every midquote and every book measure comes from these snapshots | §4 p.8 |
| TWAP parent records | On-chain parent record: announcement time, planned size and duration, options, and how the order ended | §4 p.8 |
| Data validation | Checked against Hyperliquid node data. Fills: 6 random days, 13.4M fills. Snapshots: 2,244 market-hours (12 random hours, 187 markets), 13.6M snapshots. Reported as identical | fn.4 p.8 |
| Raw sample size | More than **641 million fills**, about **365 million market orders**, about **USD 1.93 trillion** of volume, about **550,000 addresses**. 1% of addresses execute 86% of market-order volume | §4 p.8 |
| Addresses behind metaorders | About **50,000 addresses**, which are 9% of addresses sending market orders and execute 80% of market-order volume | §4.1 p.10 |
| Entities | **48,398 entities** with at least one metaorder. An entity is a master account together with its sub-accounts | §6 p.24 |
| Block timing | Median interval between consecutive blocks is 0.08 s (5th/95th percentiles 0.05/0.13 s) | §4 p.8 |
| Account grouping | The protocol reports a role for each address. **Sub-accounts are assigned to their master account**, and **vaults are identified as such**. Unlinked addresses of the same owner cannot be grouped | §4 p.8; §6 p.24 |

## 2. Visible metaorders (native TWAPs) (§4.1 pp.9–10)
**Protocol mechanics**
- Child market orders are sent automatically **every 30 s**. The running time is chosen by the trader, between **5 min and 24 h**.
- Execution is kept close to a time-proportional schedule. Each slice has a maximum slippage of **3%**.
- If earlier slices underfill, later slices may catch up, up to **3×** the normal suborder size.
- Optional randomisation of each suborder by **±20%** was used by 29% of TWAPs. The reduce-only option was used by 12%.
- Trigger prices and price limits were introduced in Aug 2026, after the sample ends.

**Identification**
- TWAP fills carry the parent's `twapId` and a zero transaction hash. This maps every child to its parent without error.

**Timing**
- The first child executes at the first whole second at least 1 s after the block that records the parent order. Later children follow every 30 s.

**Outcome handling**
- All TWAPs that trade at least once are kept, whatever their outcome. They split into completed, cancelled by the trader, and stopped by the protocol (mostly for insufficient margin). The outcome shares are in §3 of `bl_values.md`.
- Robustness checks:
  - completed TWAPs only (App. A.4);
  - interrupted TWAPs analysed separately (App. D).

**Minimum size**
- At least **5 child orders**. The rationale is that protocol identification is unambiguous even for short sequences (p.10).
- Every TWAP plans at least 10 suborders, so a TWAP with 5–9 executed children has almost always stopped early (p.10).

**Start time**
- The start is the **block that records the parent (announcement)**, not the first child. So visible price changes include the move between the announcement and the first child (p.9).

## 3. Hidden metaorders — reconstruction rules (§4.1 pp.9–10; App. C pp.36–38)
| Rule | Specification | Ref |
|---|---|---|
| Unit of grouping | Same **address**, same **market**, same **direction**. Grouping is per address, **not** per entity/master account (entities are used only for fixed effects and the selection analysis) | p.9; §6 p.24 |
| What a child is | "consecutive same-sign **market trades**". Children are **taker market orders only**. Maker/limit fills are excluded from the main construction and are not added to size or participation | p.9; App. C.2 p.37 |
| Child = order or fill? | Partly ambiguous. The text says "child orders" for counts and thresholds, and the data description counts fills and market orders separately. Q_i sums p_k\|q_k\| over "child trade k". Whether multiple fills of a single market order count as one child or several is **not stated explicitly** | p.8, p.10 |
| Gap (inactivity) threshold | A metaorder ends when the inter-arrival gap exceeds **30 minutes** ("pause longer than 30 minutes"). Robustness: **5, 15, 60 min** (App. C.1, Table A5) | p.9; p.36 |
| Side flip | Sequences are "consecutive same-sign" trades, which implies an opposite-sign market trade by the same address on the same market ends the run. **Not spelled out further**. Treatment of opposite-sign maker fills is not stated; they are not in the main input set | p.9 |
| TWAP children | **Removed before the reconstruction**, so the two samples do not overlap | p.9 |
| Minimum children | **≥ 10 child orders**, justified as limiting false positives from coincidental clustering. Robustness: ≥ 10 in both groups (App. A.4) | p.10 |
| Maximum duration | **≤ 24 h** for both groups, matching the 24 h normalisation window | p.10 |
| Start / end | The hidden start is the **first child trade**. The end is the **last trade** ("An order ends at its last trade") | p.9; App. A.1 p.32 |
| Liquidations | **Kept**. Robustness drops hidden metaorders that contain a liquidation order of the same address and market, or have one within 30 min of their start or end (App. A.4, Table A2 note) | p.10; p.34 |
| Vaults | **Kept**. Robustness excludes vault addresses, with and without liquidations (App. B, Table A3). The protocol's market-making vault (HLP) is singled out descriptively | p.10; p.35 |
| Market makers | No explicit MM filter in the main construction. Robustness rebuilds metaorders from **all fills** (market and limit), keeps runs with market-order notional fraction **f_mo > 0.8** following Moro et al. (2009), and **discards f_mo < 0.2** runs as liquidity provision. Same 30 min gap, ≥ 10 orders and ≤ 24 h rules (App. C.2) | p.37 |
| Activity concentration checks | Exclude the top 1% of addresses by number of metaorders, or by traded value. Alternatives: one weight per address, address FE, entity FE (App. B) | p.35–36 |
| Other filters | **Not stated**. There is no minimum notional for the cost tests. The book test (H4) uses ≥ 5 min and ≥ 10,000 USD (see §7 below) | — |

## 4. Variables and normalisation (§4 p.8; §4.2 p.10)
| Symbol | Definition | Ref |
|---|---|---|
| Q_i | Notional = Σ_k p_k\|q_k\| over child trades (USD, positive). The sign is carried by ε_i | p.10 |
| T_i | t_e − t_s, in minutes | p.10 |
| N_i | Number of child trades | p.10 |
| V_24h,i | Market notional over **[t_s, t_s + 24 h)**, forward-looking from the start. Robustness: the previous 24 h (App. A.4) | p.8, p.10 |
| V_exec,i | Market notional over [t_s, t_e] | p.10 |
| φ_i | Q_i / V_24h,i, the "traded fraction". φ = η·F | p.10 |
| η_i | Q_i / V_exec,i, the participation rate. It is relative to contemporaneous volume, not daily volume | p.10 |
| F_i | V_exec,i / V_24h,i, the "volume-time duration" | p.10 |
| σ_D,i | Parkinson daily volatility over [t_s, t_s+24 h): σ_D = ln(H/L)/√(4 ln 2), using the high/low over the window. Whether H/L are taken from midquotes or trades is **not stated** | §5.1.1 p.12 |
| Terciles (3×3 sort) | Cut-offs of clock duration T: **3.7 min and 23 min**. Cut-offs of participation η: **0.0076 and 0.12**. Whether terciles are pooled across groups is not stated | Fig.3 p.14; Table A1 |

## 5. Price, cost and impact definitions
| Item | Definition | Ref |
|---|---|---|
| Price series | **Midquotes** from book snapshots. Robustness uses **transaction prices** (App. A.4, Tables A5–A6); exactly how they are constructed is not stated | p.9; p.34 |
| Arrival / start price S(t_s) | **Last midquote before the start**. For visible metaorders the start is the announcement block; for hidden, the first child | p.9 |
| Price at later t | **First midquote at or after t** | p.9 |
| End price | **Midquote at completion** (t_e). This is a **last-price, not VWAP-based** measure | p.12 |
| Temporary impact (execution cost) | I_tmp,i = ε_i·[S(t_e) − S(t_s)] / [S(t_s)·σ_D,i], in units of σ_D. The paper says it is "not the average price paid on the child orders" and that it **excludes fees** | §5.1.1 p.12 |
| Sign | ε_i is the order sign: positive means the price moved in the trade direction (cost). For book measures the orientation is s = −1 for buys and +1 for sells (imbalance) | p.10, p.20 |
| Trajectory | I_i(τ) = (ε_i/σ_D,i)(S_i(τ)/S_i(0) − 1), with τ = t/T_i and S_i(τ) = S(t_s + τT_i). Shape comparisons normalise by the group's fitted I_tmp(φ_i) | §5.1.2 p.13 |
| Execution schedule | C_i(τ) = Q_i(τ)/Q_i, the cumulative executed fraction. Rate v(τ) = dC/dτ, which equals 1 for uniform execution. Measured in 1% bins of duration, all child trades included | p.13; Fig.4 p.15 |
| Permanent / post-execution impact | I_perm,i(τ) = 10⁴·ε_i·(S_i(τ) − S_i(0))/S_i(0), in **bps, not σ-normalised**, measured from the **start** price (not from completion). Horizons are in multiples of the order's own duration: **τ ∈ {1.5, 2, 3, 4}**. τ = 1 (completion) is also used in H3 | Eq.(2) p.18 |
| Decay / retention share | Signed price change after completion as a **share of impact at completion**, up to τ = 4 (Fig.5b) | p.17 |
| Long-horizon decay | Visible and hidden metaorders are grouped by **same market, same direction, end within the same clock hour**. Differences are tracked from completion up to **five days after completion** | p.18 |
| Pre-start return | Signed **30 min pre-start return**, used as a control. There is also a check measured 24 h before the start | p.13, p.16, p.18 |

## 6. Estimation
### 6a. Aggregate cost law (§5.1.1 p.12)
- **Binning:** I_tmp is averaged in bins of φ. The **number and type of bins are not stated**; Fig.2 shows log-spaced bins with ±1 s.e. error bars.
- **Functional forms:**
  - Power law: log10 I = α + β log10 φ. Used for visible orders. The square-root law corresponds to β = 1/2.
  - Arctangent: log10 I = A·arctan(B log10 φ + C) + D. Used for hidden orders.
- **Fitting method** (OLS on bin means, weighting, or nonlinear least squares) is **not stated**.
- **Additional surfaces:**
  - Pooled surface I_tmp(η,F) = Y·η^δ·F^γ1 (p.13).
  - Separable per-group fits Y_g·η^δg·F^γg (p.16).

### 6b. Trajectory and schedule fits (§5.1.2 pp.13–15)
- The visible path is fit with A_V·τ^γV on **τ ∈ [0.05, 1]**, separately in each of the 9 duration × participation cells.
- The hidden schedule is fit with v(τ) = A[τ(1−τ)]^(−a) on **τ ∈ [0.03, 0.97]**, which is the Gatheral–Schied–Slynko optimal schedule for a kernel G ∝ t^(−ρ), with a = (1−ρ)/2 (App. A.1).
- Stop-rule check (App. A.1 p.33):
  - orders are split by whether the price moved with or against them over the first three quarters of execution;
  - the first and last child trades are excluded;
  - the pace is compared between 90% and 95% of the duration.

### 6c. H1 — announcer cost (§5.2.1 pp.15–17)
**Common support**
- Participation columns 2–3 of the 3×3 sort, i.e. **η ≥ 0.0076**. The lowest-participation column is excluded because signed price changes there are noise-dominated.
- **F ∈ [3×10⁻⁴, 1]**.
- A **25 × 25 logarithmic grid** in (η, F), with **≥ 50 observations per group per cell**.

**Cell comparison**
- Within each cell: the fraction of cells where hidden > visible, the median impact ratio, and a variant weighted by the smaller group count.
- Reported separately by F band: F < 3×10⁻³; 3×10⁻³ ≤ F < 3×10⁻²; F ≥ 3×10⁻².

**Order-level regression, Eq.(1)**
I_tmp,i = α + θ·D^V_i + β_Q Q^c + β_F F^c + β_η η^c + β_σ σ^c + D^V_i(κ_Q Q^c + κ_F F^c + κ_η η^c + κ_σ σ^c) + market FE + start-hour FE + start-day FE + u.
- Covariates are **median-centred logs** of Q, F, η, σ (centred on the common-support sample S).
- θ is the visible–hidden gap at the median profile. It is converted to bps at the pooled median σ.
- The dependent variable is **winsorised at 1%/99%**. An unwinsorised variant is also reported.
- **SEs are clustered by start day.**
- Variant: adds the signed pre-start return.

### 6d. H2 — permanent impact (§5.2.2 pp.17–19)
**Eq.(3), run for each τ ∈ {1.5, 2, 3, 4}**
I_perm(τ) = α + β_V·D^V + c1·√φ + c2·η + c3·log T + c4·σ_D + market FE + start-hour FE + start-day FE + u.
- The same regression is also run **without √φ**.
- Sample: **η ≥ 0.0076**.
- The dependent variable is winsorised at 1%/99%.
- **SEs are clustered by day.**
- Variants:
  - pre-start return control;
  - entity FE and address FE;
  - one weight per address;
  - two-way clustering (day × address, day × market).

**Fig.5 (post-completion path)**
- Averages over the **six duration–participation cells** of Table 2, with **common weights for the two groups**.
- Winsorised at 1% at each horizon.
- Only orders with prices observed up to τ = 4.
- **95% CIs from a bootstrap over start days.**

**Same-hour matched design**
- Groups share the same market, the same direction and an end in the same hour.
- Same duration/participation controls as above.
- Horizons run from completion up to 5 days.
- Stability checks: split by sample halves, and leave-one-out over the 10 markets with the most groups.

### 6e. H3 — nonannouncer cost (§5.2.3 pp.19–20; App. A.3, B)
**Eq.(4), hidden metaorders only**
- Dependent variable: I_perm at τ = 1 and τ = 4.
- Regressor: a_{m,p}, the share of taker volume executed by visible metaorders in market m and calendar month p.
- Controls: log Q, η, log T, N.
- FE as in Eq.(3).
- **SEs clustered by market.**

**Eq.(5), concurrent flow**
- Regressors: the shares of the execution rate of other active metaorders at i's start, split into visible/hidden × same/opposite direction. Opposite-direction hidden flow is the omitted group.
- **SEs clustered by day.**
- Variant: visible flow is measured by the **announced-but-unexecuted size**.
- Robustness: drop the top 1% of addresses by value or by number. Only their own metaorders are dropped; the flow measures still use all addresses (Table A4).

**Theoretical bound (App. A.3)**
- An illustrative bound derived from the Admati–Pfleiderer price functions.

### 6f. H4 — order book and liquidity (§5.2.4 pp.20–23)
**Event sample**
- Duration **≥ 5 min**, notional **≥ 10,000 USD**, and for hidden metaorders **≥ 10 child trades**.

**Book measures**
- Relative spread (a1 − b1)/mid, in bps.
- Oriented imbalance within **k = 5 quoted spreads**: Imb = s·(B − A)/(B + A), using up to 10 levels.
- Dollar depth on the absorbing side within 5 spreads.
- Sweep cost of **10,000 USD** on the absorbing side.

**Figure 6**
- Changes from the event's own pre-window mean.
- Bins of 0.05 durations, with a 3-bin moving average.
- Split at 5–23 min and > 23 min.

**Eq.(6), event-time placebo DiD**
y_{i,m} = α_i + λ_m + β·D^V·1{0 ≤ m ≤ T_i} + γ·D^V·1{m > T_i} + u.
- The comparison group is **10 placebo starts per visible metaorder**, drawn at random times in the same market and day.
- Panel window: **−30 to +60 min**.
- SEs are clustered by visible metaorder together with its placebos.
- Added terms: a pre-window lead (last 10 min vs the preceding 20) and a size interaction q_i = log(Q_i/Q_med), with **Q_med ≈ 50,000 USD**.

**Other-trader taker flow**
- Measured in the **60 s before each minute** and oriented by the event direction, using log(1+USD).
- Outcomes: the same-direction share and counts of hidden starts.

**Robustness**
- Placebos matched on hour of day and on the spread and volatility of the preceding 30 min.
- Imbalance in fixed **10 and 25 bps** bands.
- Visible orders shorter vs longer than 23 min.

**Front-running test (p.23)**
- Before the first child: compared with random times in the same market and day, net of the trend over the preceding **10 s**.
- Before later children: compared with the same order **15 s** earlier.

### 6g. Selection and other analyses (§6 pp.24–26; App. A.5, D)
- **Choice prediction:** out-of-sample prediction of the visible/hidden choice, reported as AUC, from market share, book state and the address's own history.
- **Within-entity determinants of announcing:** size, pre-start return and volatility.
- **Arrival prediction (App. A.5):** whether a visible metaorder starts in a given market and 5-minute interval.
  - 6 monthly out-of-sample tests (Oct 2025–Mar 2026), each trained on all earlier months.
  - Metric: PR-AUC.
- **Interrupted TWAPs (App. D):**
  - cancellation price reaction relative to random times in the same market and day;
  - split by cancelled remainder > 0.1% of daily volume.

## 7. Robustness grids (summary)
- **Gap threshold:** 5 / 15 / **30 (main)** / 60 min (Table A5).
- **Prices:** midquote (main) vs transaction prices (Tables A2, A5, A6).
- **Normalisation window:** next 24 h (main) vs previous 24 h (Table A2).
- **Liquidations:** included (main) vs excluding hidden metaorders near liquidations (Table A2), and vault-plus-liquidation exclusion (Table A3).
- **Minimum children:** hidden ≥ 10 and visible ≥ 5 (main) vs ≥ 10 in both groups (Table A2).
- **TWAP outcome:** all (main) vs completed only. There is an on-chain-status subsample, with controls for planned/executed size and planned/realised duration (Table A2).
- **Weighting and identity:** per metaorder (main), per address, address FE, entity FE, without the top 1% by count or by value, only the top 1%, without vaults (Table A3).
- **Construction:** market orders only (main) vs all fills with f_mo > 0.8 (Table A6).
- **Clustering:** day (main), day × address, day × market.
- **Pre-start return control** (H1, H2).

## 8. Items the paper does not state
- A list of coins and tickers.
- Whether a "child" is a market order or a fill when one order has several fills.
- Explicit side-flip handling beyond "consecutive same-sign".
- The number and type of φ bins, and the fitting method and weights for the Fig.2 curves.
- Whether the Parkinson H/L come from midquotes or trades.
- How transaction-price impact is constructed (e.g. VWAP vs last trade).
- Any fee adjustment (impact explicitly excludes fees).
- Any minimum notional for the cost tests.
- Whether sub-accounts are merged before reconstruction. Reconstruction appears address-level; entity grouping is applied only later.
