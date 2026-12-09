# F1: published specifications, parameters and evidence (Part A, A1)

**Status:** F1 v1.0, 2026-12-08. These values are frozen before any V1 scoring (prereg §12, Amendment 2.7).
Machine-readable copy: `results/sim/f1_values.json`.

**Rules:**
- Every value is transcribed from the source with a page, equation or table reference.
- Nothing is rounded or derived unless marked *derived*.
- Where the source gives no uncertainty, this says "no uncertainty stated".
- "Not accessed" means the full text could not be read; nothing from it is used.

Sources were read on 2026-12-08:
- the arXiv PDFs (Donier & Bonart; Zarinelli et al.) and the Almgren et al. preprint PDF, text-extracted locally,
  with page numbers from the PDF;
- the Talos pages, as web pages.

---

## 1. AL-pub: Almgren, Thum, Hauptmann & Li (2005)

**Citation:** R. Almgren, C. Thum, E. Hauptmann, H. Li, "Direct estimation of equity market impact", *Risk* 18
(2005) 57–62. Read from the preprint dated 10 May 2005,
https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf. Page numbers below are that preprint's.

**Data (pp. 5–9):**
- Citigroup US equity orders, December 2001 – June 2003; 682,562 orders before filtering.
- **Filters:**
  - S&P 500 stocks only;
  - daily volatility ≤ 12.5%;
  - no market-on-open/close orders and no VWAP orders;
  - no executions after 16:10;
  - ≥ 2 completed transactions, ≥ 1,000 shares, and ≥ 0.25% of average daily volume.
- **29,509 orders** remain (p. 8). Median executions per order is about 5, and the median duration about half an
  hour (p. 8).
- Table 2 (p. 9), Shares/ADV: mean 1.51%, median 0.62%, Q3 1.36%. Time (days): median 0.32.
- **Validity statement (p. 8):** orders "larger than a few percent of daily volume" are outside what the model
  claims to represent.

**Variables (pp. 9–13):**
- S0 is the bid-ask midpoint just before the first transaction.
- S_post is the first quote after t_n + 30 minutes, carried overnight if that is after the close.
- S̄ is the volume-weighted execution price.
- **I = (S_post − S0)/S0** (permanent impact) and **J = (S̄ − S0)/S0** (realised impact), signed so that positive
  means a cost.
- X is the executed shares (signed). T is the duration in **volume time**, the fraction of an average day's volume.
- V is the **10-day average** daily volume. σ is the daily volatility, from an intraday estimator.

**Model** (eqs. 1–8, pp. 14–19):
- g(v) = ±γ|v|^α and h(v) = ±η|v|^β (eqs. 3–4).
- In normalised form (eqs. 7–8):
  - I/σ = γ T sgn(X) |X/(VT)|^α (Θ/V)^δ + noise;
  - (J − I/2)/σ = η sgn(X) |X/(VT)|^β + noise;
  - Θ is shares outstanding.

**Fitted exponents** (p. 20; ± is one standard deviation):

| Exponent | Value |
|---|---|
| α | 0.891 ± 0.10 |
| δ | 0.267 ± 0.22 |
| β | 0.600 ± 0.038 |

The authors then **fix α = 1, δ = 1/4 and β = 3/5**. The square-root case β = 1/2 is rejected at 95% (p. 20).

**Coefficients**, fitted with the exponents fixed (p. 21):

| Coefficient | Value | t-statistic |
|---|---|---|
| **γ** | **0.314 ± 0.041** | 7.7 |
| **η** | **0.142 ± 0.0062** | 23 |

R² is typically below 1% (p. 21).

**Final published specification (p. 21):**
- **I = γ σ (X/V) (Θ/V)^{1/4}**
- **J = I/2 + sgn(X) η σ |X/(VT)|^{3/5}**

**Example** (Table 3, p. 22): buying 10% of ADV gives a permanent move of 0.13 σ for IBM (Θ/V = 263) and 0.1 σ
for DRI (Θ/V = 87).

**Our mapping** (pre-registered here; σ, V and the flow are causal, as for E2):
- **Pillar 2 (price response): AL-pub = γ σ_D (|N|/V_D) (Θ/V_D)^{1/4}, sign-aligned.**
  - This is the permanent component I, which is the paper's model of the mid move. h(·) is an execution-price
    concession, not a mid move.
  - Here N is the signed market flow in the window, and σ_D, V_D are the frozen causal values (`causal_sv`).
  - The structure is **linear** in flow, against E2's square root.
- **Pillar 3 (realised cost):** AL-pub = J, with T = (market volume during execution) / V_D.
- **Θ for a perpetual contract (adaptation; the paper is about equities):** Θ = 21,000,000 BTC, the protocol's
  maximum supply, a constant.
  - The factor enters as Θ^{1/4}, so a 10% error in Θ changes AL-pub by 2.4% (*derived*: 1.1^{1/4} − 1).
  - **Sensitivity (reported, not a claim):** the factor set to 1 (no liquidity factor).
- **AL-cal** (fitted at F2 on FIT-a): γ and η refitted with the published exponents, and separately with α, β
  free.
- **Venue and period differences:**
  - US large-cap equities 2001–03, broker orders, against a 24/7 crypto perpetual with no broker-order data;
  - the paper's orders are mostly < 1.4% of ADV (Q3).

## 2. SQ-pub: Donier & Bonart (2015), the published square-root law for Bitcoin

**Citation:** J. Donier, J. Bonart, "A million metaorder analysis of market impact on the Bitcoin", *Market
Microstructure and Liquidity* 1(2) (2015) 1550008; arXiv:1412.4503 (v2, Sept 2015). Pages are those of the
arXiv PDF.

**Data:**
- All trades on MtGox Bitcoin/USD, **August 2011 – November 2013**, with unique trader IDs (p. 4).
- The paper says 13M trades on p. 4 and "over 14 million" on p. 7. **The paper is inconsistent.**
- "Over 1 million metaorders" (pp. 7, 16).

**Reconstruction (p. 7):**
- Only aggressive orders are used. A metaorder starts with a trader's first aggressive order after an inactivity
  period of about one hour (footnote 6).
- It ends at the last order before a new inactivity period, or when the trader trades in the opposite direction.
- Child orders per metaorder (Table I, p. 7): 1: 61%; 2–4: 29%; 5–9: 6.5%; ≥ 10: 3.5%.

**Impact definition:**
- Traded prices are used (aggressive orders, so the opposite best).
- Peak impact = the last minus the first executed price of the metaorder, sign-aligned (eq. 3).
- Normalisation by daily realised volatility σ_D and daily volume V_D (eq. 1, p. 10).

**Fitted law:**
- ⟨I⟩ ≈ Ỹ Q^δ with **δ ≈ 0.5** and Ỹ ≈ 4.5·10⁻², over 4 decades (p. 8).
- Normalised: **Y ≈ 0.9** (p. 8).
- Per-day Y-ratio distribution, Gaussian with **Y0 = 0.9, Σ_Y = 0.35** (p. 10; Fig. 8, p. 11).
- **No confidence interval is stated for δ or Y.**
- **Impact surface (p. 13):** I_exec ∝ Q^δ / μ_V^{δ′} with δ ≈ 0.5 and δ′ ≈ 0.4.

**Decay:**
- The paper cites earlier literature for post-impact decay of about 1/3 on average, so permanent ≈ 2/3 of peak
  (p. 5). This is not their own measurement.
- For **isolated** metaorders, impact falls "far below the 2/3 threshold" (p. 15). This is a qualitative result
  with clear limits:
  - it covers about 3% of metaorders, selected as "isolated" (labelled "uninformed");
  - it is shown over roughly 30 minutes only (their Fig. 12);
  - there are no error bands and no fitted asymptote, and the wording is hedged ("probably zero", p. 16, item 7);
  - the isolation rule uses the market's net flow over [t0, t0 + 10T], which includes the post-execution period.
  - Wording softened on 2026-12-09 after the references check (`docs/references_check.md`). No F1 value changes.
- No numeric decay values are given in the text.

**Our mapping:**
- **SQ-pub = 0.9 · σ_D · √(|Q|/V_D)**, sign-aligned, with σ_D and V_D causal (as in E2).
  - This is E2's functional form with the published Bitcoin prefactor instead of the FIT-a value y = 1.396.
  - So the calibration effect SQ-cal vs SQ-pub (§3 of the prereg) is exactly the change of the prefactor.
  - Uncertainty band from the published day-to-day spread: Y ∈ 0.9 ± 0.35, reported alongside, not used as a CI.
- **Differences:**
  - their impact is measured on traded prices (it contains spread crossing), ours on mid;
  - MtGox 2011–13 spot, against a Bybit perpetual 2025–26;
  - their metaorders are much shorter than equity metaorders (p. 7);
  - their σ_D is daily realised volatility, as ours is.
- **Pillar 4:** δ ≈ 0.5 (no CI) is the reference for the exponent estimated on V1 (P2-A). Without a CI,
  "consistent" means the same sign and shape (prereg §7, weaker check).

## 3. Zarinelli, Treccani, Farmer & Lillo (2015): shape vs size, participation and duration; decay

**Citation:** E. Zarinelli, M. Treccani, J. D. Farmer, F. Lillo, "Beyond the square root: Evidence for
logarithmic dependence of market impact on size and participation rate", *Market Microstructure and Liquidity*
1(2) (2015) 1550004; arXiv:1412.2152. Pages are those of the arXiv PDF.

**Data (pp. 7–8):**
- Ancerno metaorders in US equities (Russell 3000), January 2007 – December 2009.
- 6,944,883 metaorders after filters: Russell 3000, ending before 16:01, duration > 2 min, and **η < 0.3**
  (Table 2, p. 8).

**Variables:**
- σ_D = (S_h − S_l)/S_o, the daily **high–low range** proxy (p. 9). Prices enter as log S / σ_D.
- π = Q / V_D. η = participation during execution. F = duration in volume fraction.
- Temporary (peak) impact is measured at completion.

**Impact vs size** (eq. 18; p. 17; Table 4, p. 20), full sample:

| Form | Parameters | E_RMS |
|---|---|---|
| Power law I = Y π^δ | Ŷ = 0.15 ± 0.01, δ̂ = 0.47 ± 0.02 (fit box, p. 17) | 6.70 |
| Logarithmic g = a log₁₀(1 + bπ) | â = 0.028 ± 0.001, b̂ = 465 ± 33 | 2.80 |

- The text on p. 17 gives δ̂ = 0.47 ± 0.01. **The paper is inconsistent (± 0.02 vs ± 0.01).**
- Table 4 by year and by market cap, power law / log:

| Subset | Ŷ | δ̂ | E_RMS (power) | â | b̂ | E_RMS (log) |
|---|---|---|---|---|---|---|
| 2007 | 0.13 ± 0.01 | 0.41 ± 0.02 | 5.47 | 0.029 ± 0.001 | 491 ± 29 | 1.36 |
| 2008 | 0.12 ± 0.01 | 0.41 ± 0.02 | 4.96 | 0.025 ± 0.001 | 547 ± 56 | 2.11 |
| 2009 | 0.15 ± 0.01 | 0.46 ± 0.01 | 3.18 | 0.032 ± 0.001 | 316 ± 25 | 2.23 |
| Large cap | 0.19 ± 0.01 | 0.51 ± 0.02 | 1.38 | 0.030 ± 0.001 | 441 ± 21 | 0.40 |
| Medium cap | 0.15 ± 0.01 | 0.46 ± 0.02 | 1.32 | 0.030 ± 0.001 | 400 ± 35 | 0.69 |
| Small cap | 0.12 ± 0.01 | 0.42 ± 0.02 | 0.69 | 0.027 ± 0.001 | 428 ± 62 | 1.03 |

(All Table 4 values were checked against the PDF text, p. 20.)

**Impact surface** (domain η > 10⁻³, F < 0.5):
- Power law I = Y η^δ F^{γ1}: Ŷ = 0.207 ± 0.005, δ̂ = 0.52 ± 0.01, γ̂1 = 0.54 ± 0.01, E_RMS = 2.46 (p. 22).
- Logarithmic g = a log₁₀(1 + bη) log₁₀(1 + cF): â = 0.035 ± 0.001, b̂ = 60 ± 3, ĉ = 61 ± 2, E_RMS = 1.44
  (p. 23).
- The square root works well only "in the central region" of the η–F plane.

**Decay:** after completion the price relaxes to roughly 2/3 of peak on average, "remarkably close to (though
slightly higher than)" 2/3 (pp. 6, 29). It relaxes toward zero for the largest η (p. 29).

**Use (Pillar 4, shape only):**
- Does the V1 response curve vs size favour log over power (the sign of the E_RMS difference)?
- Does impact rise with participation and duration with exponents near 0.5?
- Post-flow decay toward roughly 2/3 (P2-B 60 s / 300 s; P3 if available).
- Ŷ is **not** comparable with E2's y, because σ_D here is a high–low range, not realised volatility. Only
  exponents and shapes are compared.

## 4. Talos TWAP statistics (vendor-published)

**Source:** Talos, "Evaluating the Talos TWAP Algorithm: A Cost Savings Analysis",
https://www.talos.com/insights/evaluating-the-talos-twap-algorithm. No date or author is shown; the data covers
Q1 2023.

**Data:**
- All Talos TWAP orders across spot, futures and perpetuals, for the 3 months ending 31 March 2023.
- Durations 10–60 minutes.
- **The number of orders and the venues are not stated.**

**Values** (text and Table 1):

| Participation | Median maker rate |
|---|---|
| 5–10% of market volume | **88%** |
| 10–15% | **69%** |

- Other buckets are in charts only (no values).
- **No uncertainty is stated, and the numbers are self-reported by the vendor.**

**Talos impact model (TMI):**
- The page "Understanding market impact in crypto trading" (Eliad Hoch, Talos) describes spread + physical impact
  (a sigmoid-adjusted exponent around the square root) + time risk.
- It was calibrated on 50,000+ parent orders, June 2024 – July 2025.
- **No parameter values are published** (the equations are images, and the full report is a gated download), so
  TMI cannot be used as a baseline.

**Use (Pillar 4):** simulated TWAP maker share on V1 in the 5–10% and 10–15% participation buckets, with the
duration matched (10–60 min). No interval is available, so this is the weaker check (§7).

**Differences:** multi-venue, multi-asset, and Talos's own TWAP logic, against our single-venue BTC perp.

## 5. Albers, Cucuringu, Howison & Shestopaloff (2025): **not accessed**

**Citation:** "The good, the bad, and latency: exploratory trading on Bybit and Binance", *Quantitative Finance*
25(6) (2025) 919–947, DOI 10.1080/14697688.2025.2515933.
- The publisher version is paywalled. The Oxford repository copy returned HTTP 403 to automated fetches, and no
  arXiv version was found.
- Abstract-level description only (repository listings): more than 3 million minimal-size orders on Bybit over
  one week; latency-driven gaps between expected and actual outcomes; marketable limit orders that fail to fill;
  market-order slippage linked to volatility, latency and book liquidity.
- **No values are transcribed.** The prereg's Pillar 4 Albers comparison stays **pending** until the full text is
  available (for example, a PDF supplied by the user). If it is not available before A4, that comparison is
  dropped and reported as not done.

## 6. Barone & Lillo (2026): pending A3

- The reconstruction method and data for Pillar 3 are being established in A3 (feasibility).
- Any published impact values from that paper are transcribed in an F1 addendum **before** the Pillar 3 amendment,
  and before any Hyperliquid outcome is read.

## 7. External depth at 1% of the mid (e.g. Kaiko)

- No citable source has been found yet.
- ob200 observes depth only within about 2–4 bps of the mid (Amendments 1 and 1b), so P2-E covers 1–2 bps only.
- The 1%-depth comparison is **not done** unless a citable source is added before A4.

## 8. Summary of frozen values

| Model or evidence | Form used here | Values | Uncertainty |
|---|---|---|---|
| AL-pub (P2) | γ σ_D (\|N\|/V_D)(Θ/V_D)^{1/4} | γ = 0.314, Θ = 2.1·10⁷ BTC | γ ± 0.041 (1 SD) |
| AL-pub (P3) | J = I/2 + η σ_D (\|X\|/(V_D T))^{3/5} | η = 0.142 | ± 0.0062 (1 SD) |
| SQ-pub | Y σ_D (\|Q\|/V_D)^{1/2} | Y = 0.9 | no CI; day-to-day SD Σ_Y = 0.35 |
| Bitcoin exponent (P4) | δ | ≈ 0.5 | no CI |
| Bitcoin speed exponent (P4) | δ′ | ≈ 0.4 | no CI |
| Equity size shape (P4) | power vs log | E_RMS 6.70 vs 2.80 (log better) | — |
| Equity surface (P4) | δ, γ1 | 0.52 ± 0.01, 0.54 ± 0.01 | 1 SE |
| Decay (P4) | permanent / peak | ≈ 2/3 (equities); isolated BTC metaorders (≈ 3% selected): qualitative relaxation toward 0 within ≈ 30 min | no CI |
| Talos maker rate (P4) | median, 10–60 min TWAP | 88% (5–10%), 69% (10–15%) | none |
| Albers 2025 (P4) | — | not accessed | — |
