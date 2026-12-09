# arXiv:2502.16246: METHODS ONLY (safe for a blinded reader)

**Blinding note.** This file deliberately leaves out every numeric result, fitted parameter, goodness-of-fit statement and description of what any comparison found. Where a fitted constant appears inside one of the paper's formulas (for example the offset `i0` in Eq. 2, or the prefactors in figure legends), it is written here as a symbol. Its value is in `tse_values.md` / `tse_values.json`, which are the sealed RESULTS files.

## 0. Source and transcription

| Item | Value |
|---|---|
| Title | The "double" square-root law: Evidence for the mechanical origin of market impact using Tokyo Stock Exchange data |
| Authors | Guillaume Maitrier (LadHyX / Chair of Econophysics & Complex Systems, Ecole polytechnique), Gregoire Loeper (BNP Paribas Global Markets), Kiyoshi Kanazawa (Dept. of Physics, Kyoto University), Jean-Philippe Bouchaud (Capital Fund Management; Chair of Econophysics, Ecole polytechnique; Academie des Sciences) |
| arXiv ID / version transcribed | arXiv:2502.16246**v2** [q-fin.TR], submitted Mon 4 Aug 2025 (PDF title page is dated 5 Aug 2025). v1 was submitted 22 Feb 2025. Primary category q-fin.TR, cross-listed cond-mat.stat-mech. The abs page shows no journal reference. |
| File | PDF, 17 pp., downloaded from https://arxiv.org/pdf/2502.16246v2 (md5 1bc15e71e5283dc362567a265c98be5d). Text was extracted with PyMuPDF and the figures were inspected as rendered images. |
| Page references | PDF page number. These match the printed page numbers. |
| v1 vs v2 (methods-relevant) | A word-level diff of the extracted text shows that v2 adds **footnote 3** (shuffle implementation, p.10) and one interpretive paragraph in Sec. 4.2 (p.11). It also replaces ref. [41] "in preparation" with arXiv:2503.18199. The rest of the text is identical. Fig. 6 looks the same in both versions. |
| Data/code availability | Proprietary JPX data under an NDA with Kyoto University. Data and code are available from K. Kanazawa on reasonable request, subject to JPX approval (p.15). |

---

## 1. Data (Sec. 2.1, p.3)

- **Exchange:** Tokyo Stock Exchange (TSE). The dataset was provided by Japan Exchange Group (JPX) for academic use. It is the same dataset as Sato & Kanazawa, ref. [29] (PRL 131, 197401, 2023), and ref. [15] (arXiv:2411.13965) (p.3, p.7).
- **Content:** every order sent to the exchange, with: unique order ID, virtual-server ID, order price and type, and the volume and price of the best quotes. Covers all stocks on the exchange (p.3).
- **Period:** 2012 to 2018 (abstract p.1; Sec. 2.1 p.3; Fig. 6 caption p.11).
  - *Inconsistency:* the Fig. 3(a,b) captions (p.7) describe the sample as 100 stocks over 10 years.
- **Identity granularity:**
  - The raw identifier is the **virtual server ID**, the unit of trading accounts on the TSE. It is not a membership (corporate-level) ID, because one trader may run several virtual servers to get around the submission-number limit per time interval (p.3).
  - The authors rebuild an effective trader ID, the **"Trading Desk"**, by aggregating virtual-server IDs. The procedure is in refs. [29, 30] and is **not described in this paper**. "Trader ID" in the paper means Trading Desk (p.3).
  - **Number of trader IDs / Trading Desks: not stated.**
  - Broker/member IDs and end-client IDs: not available or not used (not stated).
- **Instruments:** the top 100 most liquid stocks, of which 10 are ETFs. Asset names are anonymised (p.3).
  - Liquidity ranking criterion: not stated.
  - Whether the universe is fixed over the period or re-ranked each year: not stated.
- **Number of metaorders, orders or trades:** not stated.
- **Number of sessions:** "around 40,000 sessions" over all stocks and sessions in the database (Fig. 3 caption, p.7).
  - *Note:* this does not obviously match 100 stocks x 2012–2018 x 2 sessions/day, which would be several hundred thousand stock-sessions. The paper does not explain the gap.

## 2. Pre-processing and sample restrictions (Sec. 2.1, pp.3–4)

- Only orders submitted during the **continuous double-auction sessions** are kept: 09:00–11:30 (morning) and 12:30–15:00 (afternoon) (p.3).
- Orders submitted in the **first 10 and last 10 minutes of each session** are discarded, because those minutes may be affected by special conditions (pp.3–4). The effective windows are therefore 09:10–11:20 and 12:40–14:50.
- Each session is treated as a separate "day" (p.4). Consequences:
  - "Daily" quantities (`sigma_D`, `V_D`) may be per session. This is **not explicitly confirmed** for `sigma_D` and `V_D`.
  - Metaorders cannot span the lunch break.
- Order types kept: the analysis uses **market orders** for metaorders (Secs. 2–4) and **filled limit orders** for refill sequences (Sec. 5). The paper does not say whether "market order" includes marketable (aggressive) limit orders, how partial fills, IOC or other order types are treated, or how cancellations are handled.
- Treatment of auctions, halts, special quotes, tick-size changes and stock splits: not stated.

**Sub-samples used for each analysis** (all are subsets of the 100-stock universe):

| Analysis | Sample stated | Ref. |
|---|---|---|
| Fig. 1 (Delta t, N, distribution of f = Q/V_D) | top 24 most liquid TSE stocks | p.4 caption |
| Fig. 2 (execution schedule) | all metaorders in the dataset | p.5 caption |
| Fig. 3 (fast/slow participation) | every session of every stock, ~40,000 sessions; captions say 100 stocks | p.7 |
| Fig. 4 (double square-root profile and inset) | top 8 most liquid stocks | p.8 caption |
| Fig. 5 (single market-order impact) | two typical stocks (selection rule not stated) | p.10 |
| Fig. 6 (real vs synthetic metaorders) | one typical Japanese stock, 2012–2018 (selection rule not stated) | p.11 caption |
| Fig. 7 (refill-sequence lengths) | main panel: one stock; inset: each stock of the dataset, regressed separately | p.12 |
| Figs. 8–9 (liquidity-provider refill function) | top 4 most liquid stocks, top 100 most active traders / liquidity providers. Plotted dots are averages of two nearby data points, for confidentiality. | pp.13–14 |

## 3. Trader classification (Sec. 2.3, p.6)

- `I_t` is a trader's inventory at time t. `eps_t = +1/-1` is the sign of the orders they submit at t (p.6).
- **Reversal time `tau`:** the average time between two consecutive orders of opposite sign from the same trader (p.6). The paper does not say whether "orders" here means market orders only or all orders, or over what window `tau` is averaged (per session? whole sample?).
- **Fast vs slow:** a trader is "fast" if `tau` is shorter than the session length (described by the authors as the broadest possible definition). Otherwise the trader is "slow" (p.6).
- There are four qualitative classes: Long-Term traders, Short-Term traders, Market Makers and Brokers. They are described using `I_t`, `tau` and sign/inventory alignment (`I_t * eps_t > 0` for Long-Term traders). Only the fast/slow split is used quantitatively. No operational rules are given for the four classes (p.6).
- **Statistics computed per session:**
  - `V_fast / V_D`: the volume executed by fast traders divided by `V_D`, where `V_D` is defined in the Fig. 3 caption as the volume of market orders during a session.
  - `N_fast / N_D`: the number of fast traders divided by the number of traders that traded at least once in the session (p.6).
  - The fraction of market orders executed against fast traders (p.6).

## 4. Metaorder definition and reconstruction (Sec. 2.1 p.4; Sec. 2.2 p.4)

- **Definition:** a metaorder is a sequence of **consecutive market orders** ("child orders") **of the same sign**, submitted by **the same trader** (Trading Desk) **within one session** (p.4). It is implicitly per stock: the shuffle footnote works per stock and session (p.10).
- **Child unit:** the **market order**. In Sec. 2 and Sec. 3 the text consistently says "market orders" / "child orders" (p.4).
  - Sec. 4.2 instead describes synthetic metaorders as consecutive same-sign sequences of *trades* (p.10), while footnote 3 says market orders are shuffled. This is a wording inconsistency.
  - The paper does not say whether a market order that fills against several resting orders counts as one child or several. Using the order ID implies one, but this is not stated.
- **What "consecutive" means:** not spelled out. The natural reading is consecutive within that trader's own sequence of market orders in that stock-session. Market orders from other traders may fall in between, and the trader's limit orders seem to be ignored. Neither point is stated explicitly.
- **Termination rules:**
  - Sign flip: the metaorder ends when the trader's next market order has the opposite sign. This is implied by "consecutive ... same sign".
  - Session boundary: metaorders cannot cross sessions (p.4).
- **Inactivity / time-gap rule:** none stated. No maximum gap between children is given.
- **Minimum number of children:** not stated. Whether N = 1 metaorders are included in Eq. (1) or Fig. 6 is not stated. The Fig. 4 inset uses the first child of metaorders. The Eq. (3) discussion considers N >= 2 only as an illustration.
- **Maximum duration:** no explicit cap other than the session window (about 2 h 10 min after trimming).
  - *Inconsistency:* p.5 says total execution time can reach a full day, which conflicts with session-bounded metaorders.
- **Other filters** (on participation rate, Q/V_D, N, T, trader type, price-limit days, etc.): none stated.
- **Notation (p.4):**
  - `Q(omega)`: total size in shares.
  - `N(omega)`: number of child orders.
  - `T(omega)`: total execution duration. It is not stated whether this is first-to-last child time or something else.
  - `q_i(omega)`: size in shares of child i.
  - `p_i(omega)`: log mid-price just before the execution time `t_i(omega)`.
  - `f = Q/V_D`, with `V_D` the executed volume during the "day" in shares (p.5).
- **Execution schedule (Fig. 2, p.5):** the average of `sum_{t_j <= t_i} q_j / Q` against rescaled time `(t_i - t_1)/T`, binned. The caption notes slight x-axis shifts caused by binning.

## 5. Impact definitions and functional forms

### 5.1 Metaorder impact at completion (Eq. 1, Sec. 3, p.7)

`I(Q) := E[ Delta p * eps | Q ] = Y * sigma_D * sqrt(Q / V_D)`  (Eq. 1)

- `eps`: sign of the metaorder.
- `Delta p`: change in **log mid-price** from **just before the first child** to **just after the last child** (p.7). The exact meaning of "just after" (immediately after the trade? at the next quote update?) is not stated.
- `sigma_D`, `V_D`: the "contemporaneous daily" volatility and exchanged volume (p.7). Throughout the paper the proxy for `sigma_D` is `(p_high - p_low) / p_open` (p.7). The paper does not say whether these are trade or mid prices, or whether they are computed per session ("day") or per calendar day. `V_D` is defined as executed volume in shares (p.5). The Fig. 3 caption instead calls it the volume of market orders.
- `Y`: a dimensionless prefactor (fitted; see values file).
- **How Eq. (1) is fitted:**
  - Fig. 6 plots binned averages of `I(Q)/sigma_D` against `Q/V_D` on log-log axes, with a dashed curve of the form `y = c * sqrt(x)` (p.11).
  - Not stated: whether the exponent is fixed at 1/2 or estimated, the estimator (OLS in log space, weighted, nonlinear), the binning scheme (bin edges, number of bins, minimum count per bin), whether the fit uses pooled raw metaorders or bin means, and how `c` is obtained.
- **Dependence on T:** Fig. 6 colour-codes points by execution-duration class `T` in seconds, with legend labels 10, 50, 70, 100, 200, 500, 800 (p.11). The paper does not say whether these labels are bin lower edges, upper edges or centres.

### 5.2 Partial impact during execution: the "double square-root" (Eq. 2, Sec. 3.1, p.8; Fig. 4)

`J(q, i) := E[ Delta p_i * eps | q, i ] ∝ sigma_D * sqrt(q / V_D) * ( sqrt(i + i0) - sqrt(i0) )`  (Eq. 2)

- `Delta p_i`: average price difference between **just before child i+1** and **just before child 1** (p.8). Mid-price is presumably used, since `p_i` is defined as the log mid just before child i (p.4), but the paper does not state it here.
  - For i = N (the last child) no child N+1 exists. How the endpoint is defined in that case is not stated.
- Conditioning: on the child-order size `q` and the rank `i`. Not stated: whether `q` is each child's own size, the size of child i, or the metaorder's average child size Q/N (the introduction uses q = Q/N, p.2), and how `q` is binned.
- `i0`: an offset parameter, fitted (value in the values file).
- Fig. 4 (p.8):
  - y-axis: `Delta p / (sigma_D * sqrt(q / V_D))`, averaged. x-axis: child rank `i`, log-log.
  - The red dashed fitted curve has the form `a * ( (i + i0)^{1/2} - i0^{1/2} )`. The black dashed curve is a pure power law `b * i^{1-beta}`.
  - Inset: `E[Delta p(1) * eps] / sigma_D` against `q / V_D` for the **first child** (i = 1), with a reference line of the form `y ~ x^{1/2}`.
  - Sample: top 8 stocks.
- The authors say they also checked the sqrt(q) dependence for other values of i (not shown) (p.8).
- **Alternative functional forms fitted** (p.8):
  1. General form `(i + i0)^{1-beta} - i0^{1-beta}`, with free beta (beta is the propagator decay exponent, footnote 2: `|t_i - t_j|^{-beta}`).
  2. `i0 = 0` imposed, i.e. a pure power law `i^{1-beta}`.
  - Fitting method, range of i used, weighting and uncertainty: not stated. The authors comment on the range of i over which the fit applies (see values file).
- **At completion (Eq. 3, p.9):** substituting i = N and Q = qN into Eq. (2) gives

  `I(Q) ∝ sigma_D * sqrt(Q / V_D) * ( sqrt(1 + i0/N) - sqrt(i0/N) )`  (Eq. 3)

  This is Eq. (1) multiplied by a weak N-dependent factor.

### 5.3 Non-linear propagator model (Eq. 4, Sec. 3.2, p.9)

- The impact of child j measured at time `t_i > t_j` is proportional to `sqrt( q_j / (t_i - t_j + s0) )`, which gives

  `J(q, i) ∝ sqrt(q) * sum_{t_j <= t_i} sqrt(Delta t) / sqrt(t_i - t_j + s0) ≈ 2 sqrt(q) ( sqrt(i + i0) - sqrt(i0) )`, with `s0 ≡ i0 * Delta t`  (Eq. 4)

- Simplifying assumptions: equal child sizes `q_j = q`; equal spacing `t_j ≈ j * Delta t + t0`; the sum is approximated by an integral (p.9).
- The model is used for interpretation only. It is **not separately estimated** on data. Impact decay after completion is **not measured** in this paper; it is deferred to ref. [41] (pp.9–10).

### 5.4 Impact of single market orders (Sec. 4.1, p.10; Fig. 5)

- Impact of one buy/sell market order of size `q`, **measured after a volume time equal to q**: the wait lasts until the market has traded the same quantity as the original order (p.10). The paper does not say whether the order's own volume counts toward this, whether "traded" means all executed volume or market-order volume, or which price is used. Mid-price is presumably used but not stated.
- **Intraday seasonality normalisation:**
  - The average intraday profile of volatility `sigma_b` and executed volume `V_b` is computed in **15-minute bins** from **yearly data** (p.10).
  - Each order's impact is divided by `sigma_b` and its volume by `V_b`, for the bin of the day the order falls in (p.10).
  - Fig. 5 axes: `I(q, V_T = q) / sigma_b` against `q / V_b`, log-log.
  - Not stated: whether the profile is per stock and per year, and how `sigma_b` is computed.
- **Split by immediate impact:**
  - All trades.
  - "Trades without immediate impact": `q` smaller than the volume available at the opposite best quote (p.10).
- Two "typical" stocks are shown, each with a reference/fit curve of the form `y = c * x^{delta}` (values in the values file). Fitting method: not stated.

---

## 6. Identity-scrambling / shuffling experiment (Sec. 4.2, pp.10–11; footnote 3 p.10; Fig. 6 p.11)

### 6.1 What is randomised
- **Unit:** the **market order**. All market orders of **one stock within one session** are collected, and **only the trader-ID column is shuffled** (footnote 3, p.10).
- **Algorithm:** Fisher–Yates shuffle, implemented by calling `numpy.random.shuffle` in Python on the DataFrame column that holds trader IDs (footnote 3, p.10).
  - This is a uniform random permutation of the trader-ID labels across the market orders of that (stock, session).
- **Stratification:** the shuffle is stratified **only by (stock, session)** (footnote 3).
  - It is **not** stratified by side (buy/sell), size, time of day or trader type. Nothing in the text indicates any stratification beyond stock and session.
  - It is a **per-order** permutation. It is not per trade (fill) and not per metaorder. (The caveat about Sec. 4.2's "trades" wording, Sec. 4 above, applies.)
- **Random seed / reproducibility:** not stated.
- **Independence across sessions:** implied, since each (stock, session) is shuffled on its own. Not stated explicitly.

### 6.2 What is preserved
- The **historical market-order flow** is unchanged: the time sequence of market orders and each order's timestamp, size, sign and execution price stay with the order. The paper says only that the historical market-order flow is kept (p.10). The individual attributes are not listed, but because only the ID column is shuffled, everything else on each order row is untouched.
- The order book, quotes, mid-price path, limit orders and cancellations are untouched. Only market-order IDs are relabelled. Prices are therefore the same real prices.
- **Frequency distribution of trader IDs:** each trader ID appears the same number of times (in market orders) within that stock-session as in the real data (p.10; Fig. 6 caption, p.11).
- **Not preserved:**
  - Each trader's split between buy and sell orders, each trader's total volume, and each trader's timing and order-size profile.
  - The link between an ID and its real signals/strategy.
  - Any real metaorder structure. The paper notes that synthetic metaorders start and end at different times from the real ones, so information tied to metaorders is at least partly lost (pp.10–11).

### 6.3 Reconstructing synthetic metaorders
- The same rule as for real metaorders (Sec. 2.1) is applied to the **reshuffled** IDs: a synthetic metaorder is a consecutive sequence of same-sign market orders carrying the same new (shuffled) trader ID within the session (p.10).
- Because sides are not permuted together with IDs, a synthetic ID's sequence of signs is a random draw from the session's order flow. Synthetic metaorders end at sign flips in that sequence or at the session end.
- Gap rules, minimum N and filters for synthetic metaorders: same as for real metaorders, i.e. none stated.

### 6.4 Number of shuffles
- **Not stated.** Only one synthetic panel is shown (Fig. 6 right). No averaging over several permutations and no distribution across permutations is reported, which suggests a single realisation. This is not confirmed.

### 6.5 Comparing real and shuffled results
- **Quantity compared:** the metaorder impact at completion, `I(Q)` from Eq. (1), i.e. `Delta p` from just before the first to just after the last child. For synthetic metaorders the same definition is implied (same axes) but not restated.
- **Presentation:** two side-by-side log-log panels, real (left) and synthetic (right), for **one "typical" stock**, 2012–2018 (Fig. 6, p.11).
  - y-axis: `I(Q)/sigma_D`. x-axis: `Q/V_D`.
  - Points are conditional means in bins of `Q/V_D`, colour-coded by duration class `T` (10, 50, 70, 100, 200, 500, 800 s; bin definitions not stated).
  - Both panels use **identical vertical and horizontal scales**. Each carries a dashed square-root curve `y = c * sqrt(x)`.
- **Horizons compared:**
  - At completion: yes (Fig. 6).
  - During execution (the Eq. 2 / Fig. 4 profile): shown **for real metaorders only**. Not shown for synthetic metaorders.
  - After completion (impact decay or permanent impact): **not studied** for either.
- **Handling of size/duration distribution differences between real and synthetic metaorders:**
  - No matching, reweighting or truncation is described.
  - The only control is conditioning: impact is compared as a function of `Q/V_D` (binned) and colour-coded by `T` class.
  - The authors make one qualitative remark comparing real and synthetic metaorder sizes (content in the values file).
- **Statistical inference:** none reported. There are no standard errors, confidence bands, hypothesis tests, goodness-of-fit metrics or permutation-distribution p-values, and no formal estimate of the real-minus-synthetic difference. The comparison is visual.
- **Scope:** the authors say they tested other ways of constructing synthetic metaorders on other stocks from the **Paris and London Stock Exchanges** (p.11). The constructions, data and results are **not described**. Details are deferred to ref. [41], Maitrier, Loeper & Bouchaud, "Generating realistic metaorders from public data", arXiv:2503.18199.

---

## 7. Liquidity-provider analyses (Sec. 5, pp.11–14)

- **Refill sequence:** a run of consecutive **filled limit orders** (limit orders that rested in the book and were later executed by another participant) of the same sign, from the same trader, within one session (p.12).
  - Gap rules, minimum length and the meaning of "consecutive" are not stated, as for metaorders.
- **Length distribution:** `psi(n) ∝ n^{-mu_p}`, where n is the number of child orders in a refill sequence. It is fitted for each stock separately (Fig. 7, p.12). Fitting method (MLE? log-binned regression?) and `x_min` are not stated.
- **Refill function:** `K(i) := E[ eps * (p_{i+1} - p_i) / sigma_D | i ]` (p.12).
  - `eps`: sign of the executed market order.
  - `p_i`: log price at which the i-th child of the refill sequence was filled.
- **Per-provider fit:** `K_l(i) = C_l / i^{kappa_l}` (Eq. 5, p.13). It is fitted separately for each liquidity provider, using refill sequences from the top 4 stocks and the top 100 most active traders. The text calls p the label of the liquidity provider, which conflicts with the symbol `l` used in Eq. 5.
  - Providers are split into "wary" and "aggressive" groups by a threshold on `C_l` (value in the values file).
  - Fig. 9 plots each provider's share of liquidity provided against `C_l`.
  - Fitting method: not stated.

## 8. Robustness / variant analyses mentioned

1. Eq. 2 fitted with the general exponent form `(i+i0)^{1-beta} - i0^{1-beta}` and with `i0 = 0` imposed (p.8).
2. The sqrt(q) dependence of partial impact checked at i > 1 (stated, not shown; p.8).
3. Single-order impact split by presence or absence of immediate impact (p.10).
4. Metaorder impact split by execution-duration class T, for both real and synthetic metaorders (Fig. 6).
5. Other synthetic-metaorder constructions on Paris and London stocks (mentioned only; p.11).
6. No other robustness checks are described: no sub-periods, no per-stock replication of the shuffle, no alternative volatility proxies or metaorder definitions, and no trader-type splits of impact.

## 9. Fitting and inference (all sections)

- **Fitting procedure:** not stated for any fit (Eqs. 1, 2, 5; the Fig. 1, 5 and 7 power laws). This includes estimator, weighting, bin edges and range restrictions.
- **Uncertainty:** shaded ±1 standard-deviation bands in Fig. 1 and "Mean ± STD" error bars in Fig. 2. No standard errors or confidence intervals are given for any fitted parameter.
- **Multiple-testing, bootstrap, clustering of errors by stock/day/trader:** not stated.

## 10. "Not stated" checklist (for protocol design)

| Item | Status |
|---|---|
| Number of trader IDs (Trading Desks) | not stated |
| Virtual-server → Trading Desk aggregation rule | not in this paper (refs. [29, 30]) |
| Liquidity-ranking criterion for the top-100 universe | not stated |
| Whether "market order" includes marketable limit orders | not stated |
| Child = order vs fill | implied order (order ID; footnote 3). Sec. 4.2 says trades |
| Inactivity / max-gap rule | none stated |
| Minimum number of children | not stated |
| Maximum duration | session-bounded only (the p.5 full-day remark is inconsistent) |
| Other metaorder filters | none stated |
| Exact "just after last child" timestamp | not stated |
| `sigma_D`, `V_D`: per session vs per calendar day; trade vs mid prices for high/low/open | not stated (proxy `(p_high - p_low)/p_open`) |
| Treatment of i = N endpoint in Eq. 2 | not stated |
| Meaning of `q` when conditioning J(q, i) | not stated |
| Number of shuffles; random seed | not stated |
| Side-stratified shuffle | no (only stock × session) |
| Matching/reweighting of real vs synthetic size/duration distributions | none |
| Real vs synthetic comparison during execution / after completion | not done |
| Statistical test of real vs synthetic | none |
| Fitting method for any curve | not stated |
| Selection rule for "typical" stock(s) in Figs. 5–6 | not stated |
| Bin definitions for T classes and Q/V_D bins | not stated |
