# References

Bibliographic details were checked against arXiv and Crossref records on 2026-12-09 (items 16–18 against JSTOR,
NIST and ProQuest records, the same day). Items added on 2026-12-10 (the user's pre-freeze review) were checked
against Crossref and arXiv that day; Perold's DOI and pages were confirmed then. The full check notes, the
corrections to the list as first given, and the Donier & Bonart answer are in `docs/references_check.md`.

**Methods-only rule.** A paper whose numerical results could steer a decision that is not yet frozen is read as a
methods file first. A separate agent transcribes it into a methods file and a sealed values file. The main session
opens the values only after the relevant freeze. Status today:

| Paper | Status | Methods file | Sealed values | Opened after |
|---|---|---|---|---|
| Barone & Lillo (2026) | methods-only | `docs/f1_addendum_barone_lillo_methods.md` | `results/sim/f1_addendum_barone_lillo.json` | the Pillar 3 calibration freeze (Amendment 5, 5.12) |
| Maitrier et al. (2026) | methods-only | `docs/tse_shuffle_methods.md` | `results/sim/tse_shuffle_values.json` | the identity-shuffle diagnostic has run |
| Taranto et al. (2018) | methods-only | not transcribed | — | A5 model selection |
| Bucci et al. (2018) | methods-only | not transcribed | — | the A5 decay decision |
| Bucci et al. (2020), co-impact | methods-only | not transcribed | — | the A5 decay decision |

## Market impact: empirical

1. **Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005).** Equity market impact. *Risk*, 18(7), July 2005,
   pp. 57–62 (some sources give 58–62). Widely cited as *Direct Estimation of Equity Market Impact* (working
   paper, 10 May 2005). The page range is not verified.
2. **Barone, D., & Lillo, F. (2026).** Trading in the sunshine or in the shade: Market impact and adverse selection
   on Hyperliquid. Preprint, arXiv:2606.15715 (v2, 30 Nov 2026). The v2 PDF title adds "Liquidity". *Methods-only.*
3. **Brokmann, X., Sérié, E., Kockelkoren, J., & Bouchaud, J.-P. (2015).** Slow decay of impact in equity markets.
   *Market Microstructure and Liquidity*, 1(2), 1550007. doi:10.1142/S2382626615500070. arXiv:1407.3390 (the
   arXiv number in the user's list of 2026-12-10; title and authors confirmed that day).
4. **Bucci, F., Benzaquen, M., Lillo, F., & Bouchaud, J.-P. (2018).** Slow decay of impact in equity markets:
   Insights from the ANcerno database. *Market Microstructure and Liquidity*, 4(3–4), 1950006 (published online
   2019). doi:10.1142/S2382626619500060. arXiv:1901.05332. *Methods-only.*
5. **Donier, J., & Bonart, J. (2015).** A million metaorder analysis of market impact on the Bitcoin. *Market
   Microstructure and Liquidity*, 1(2), 1550008. doi:10.1142/S2382626615500082. arXiv:1412.4503. The isolation
   rule is in §5.3, "Permanent impact and correlation" (rechecked 2026-12-10): metaorders that account for more
   than 75% of the market net imbalance on [t₀, t₀ + 10T]; about 3% qualify.
6. **Gomes, C., & Waelbroeck, H. (2015).** Is market impact a measure of the information value of trades? Market
   response to liquidity vs. informed metaorders. *Quantitative Finance*, 15(5), 773–793.
   doi:10.1080/14697688.2014.963140.
7. **Maitrier, G., Loeper, G., Kanazawa, K., & Bouchaud, J.-P. (2026).** The 'double' square-root law: Evidence
   for the mechanical origin of market impact using Tokyo Stock Exchange data. *Quantitative Finance*, 26(4),
   491–503. doi:10.1080/14697688.2026.2615106. arXiv:2502.16246 (v2). *Methods-only.*
8. **Zarinelli, E., Treccani, M., Farmer, J. D., & Lillo, F. (2015).** Beyond the square root: Evidence for
   logarithmic dependence of market impact on size and participation rate. *Market Microstructure and Liquidity*,
   1(2), 1550004. doi:10.1142/S2382626615500045. arXiv:1412.2152 (submitted 2014). Also used for the joint
   size × participation comparison of Hyperliquid metaorders with the simulator's regime (Amendment 5, 5.28).
9. **Bucci, F., Mastromatteo, I., Eisler, Z., Lillo, F., Bouchaud, J.-P., & Lehalle, C.-A. (2020).** Co-impact:
   Crowding effects in institutional trading activity. *Quantitative Finance*, 20(2), 193–205.
   doi:10.1080/14697688.2019.1660398. arXiv:1804.09565. Cited for the concept that simultaneous metaorders of
   different agents share impact (Amendment 5, 5.32: C2 clusters and C4 external flow). *Methods-only.*

## Market impact: models

10. **Donier, J., Bonart, J., Mastromatteo, I., & Bouchaud, J.-P. (2015).** A fully consistent, minimal model for
   non-linear market impact. *Quantitative Finance*, 15(7), 1109–1121. doi:10.1080/14697688.2015.1040056.
   arXiv:1412.0141.
11. **Taranto, D. E., Bormetti, G., Bouchaud, J.-P., Lillo, F., & Tóth, B. (2018).** Linear models for the impact
    of order flow on prices. I. History dependent impact models. *Quantitative Finance*, 18(6), 903–915.
    doi:10.1080/14697688.2017.1395903. Preprint arXiv:1602.02735 (2016), titled "… I. Propagators: Transient vs.
    History Dependent Impact". *Methods-only.*
12. **Cont, R., Kukanov, A., & Stoikov, S. (2014).** The price impact of order book events. *Journal of Financial
    Econometrics*, 12(1), 47–88. doi:10.1093/jjfinec/nbt003. arXiv:1011.6402.
13. **Hasbrouck, J. (1991).** Measuring the information content of stock trades. *The Journal of Finance*, 46(1),
    179–207. doi:10.1111/j.1540-6261.1991.tb03749.x.
14. **Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).** *Trades, Quotes and Prices: Financial Markets
    Under the Microscope.* Cambridge University Press. doi:10.1017/9781316659335.
15. **Gatheral, J. (2010).** No-dynamic-arbitrage and market impact. *Quantitative Finance*, 10(7), 749–759.
    doi:10.1080/14697680903373692. Used for the round-trip profitability check on any A5 decay form before RL
    training (Amendment 5, 5.32).

## Evaluation and causal inference

16. **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
    Statistics*, 6(2), 65–70. JSTOR 4615733. Used for the two secondary Pillar 3 tests (Amendment 5, 5.9).
17. **NIST/SEMATECH.** *e-Handbook of Statistical Methods*, §4.1.4.3 "Weighted Least Squares Regression".
    https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd143.htm (accessed 2026-12-09). Used to justify the
    noise-weighted loss (Amendment 5, 5.9). Cited with the access date, since the online handbook has no single
    publication year.
18. **Perold, A. F. (1988).** The implementation shortfall: Paper versus reality. *The Journal of Portfolio
    Management*, 14(3), 4–9. doi:10.3905/jpm.1988.409150 (Crossref, 2026-12-10). Used for TWAP cost against
    intended size, split into execution and opportunity cost (Amendment 5, 5.5, 5.27 and 5.32).
19. **Gneiting, T., & Raftery, A. E. (2007).** Strictly proper scoring rules, prediction, and estimation. *Journal
    of the American Statistical Association*, 102(477), 359–378. doi:10.1198/016214506000001437.
20. **Bojinov, I., & Shephard, N. (2019).** Time series experiments and causal estimands: Exact randomization tests
    and trading. *Journal of the American Statistical Association*, 114(528), 1665–1682.
    doi:10.1080/01621459.2018.1527225. arXiv:1706.07840.
21. **Gneiting, T. (2011).** Making and evaluating point forecasts. *Journal of the American Statistical
    Association*, 106(494), 746–762. doi:10.1198/jasa.2011.r10138. arXiv:0912.0902. Used for the loss choice
    (Amendment 5, 5.32 C1): squared error is consistent for the mean, and the scoring functions consistent for the
    mean are exactly the Bregman functions (Savage's result, restated there). The Huber loss is not one of them,
    so it does not score mean cost.
22. **Diebold, F. X., & Mariano, R. S. (1995).** Comparing predictive accuracy. *Journal of Business & Economic
    Statistics*, 13(3), 253–263. doi:10.1080/07350015.1995.10524599. Paired loss differences (5.9, 5.32 C3).
23. **Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011).** Robust inference with multiway clustering.
    *Journal of Business & Economic Statistics*, 29(2), 238–249. doi:10.1198/jbes.2010.07136. Two-way (master ×
    day) clustering (5.9).
24. **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023).** Cluster-robust inference: A guide to empirical
    practice. *Journal of Econometrics*, 232(2), 272–299. doi:10.1016/j.jeconom.2022.04.001. Unbalanced cluster
    sizes and few effective clusters (5.32 C2).
25. **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023).** Leverage, influence, and the jackknife in clustered
    regression models: Reliable inference using summclust. *The Stata Journal*, 23(4), 942–982.
    doi:10.1177/1536867X231212433. arXiv:2205.03288. Leave-one-cluster-out influence (5.9, 5.32 C2).
26. **Mooldijk, S. S., Labrecque, J. A., Ikram, M. A., & Ikram, M. K. (2025).** Ratios in regression analyses with
    causal questions. *American Journal of Epidemiology*, 194(1), 311–313 (online 2024). doi:10.1093/aje/kwae162.
    Why the decay diagnostic uses a ratio of averaged predictions, not per-metaorder retention ratios (5.32 C4).
27. **Committee for Proprietary Medicinal Products (CPMP) (2000).** Points to consider on switching between
    superiority and non-inferiority. CPMP/EWP/482/99, European Agency for the Evaluation of Medicinal Products;
    reproduced in *British Journal of Clinical Pharmacology*, 52(3), 223–228 (2001).
    doi:10.1046/j.1365-2125.2001.01397-3.x. Used for reading one 95% CI for non-inferiority and then superiority
    without a multiplicity adjustment (a simple closed test, §IV.1), with the margin fixed in advance (§III)
    (Amendment 5, 5.32 C1a). The EMA page marks it as superseded by EMA/301654/2025, which was still a draft
    when checked (2026-12-10).

## Future work (not in the current scope)

28. **Huang, W., Lehalle, C.-A., & Rosenbaum, M. (2015).** Simulating and analyzing order book data: The
    queue-reactive model. *Journal of the American Statistical Association*, 110(509), 107–122.
    doi:10.1080/01621459.2014.982278. arXiv:1312.0563.
29. **Bacry, E., Mastromatteo, I., & Muzy, J.-F. (2015).** Hawkes processes in finance. *Market Microstructure and
    Liquidity*, 1(1), 1550005. doi:10.1142/S2382626615500057. arXiv:1502.04592.
30. **Bacry, E., & Muzy, J.-F. (2014).** Hawkes model for price and trades high-frequency dynamics. *Quantitative
    Finance*, 14(7), 1147–1166. doi:10.1080/14697688.2014.897000. arXiv:1301.1135.
31. **Balch, T. H., Mahfouz, M., Lockhart, J., Hybinette, M., & Byrd, D. (2019).** How to evaluate trading
    strategies: Single agent market replay or multiple agent interactive simulation? Presented at the 2019 ICML
    Workshop on AI in Finance. arXiv:1906.12010. No proceedings DOI found (Crossref, 2026-12-10). Now also used
    for the design of D2, the controlled intervention in A4 (Amendment 5, 5.34), and for memo E3 (5.35).

## Added with the user's second review of 2026-12-10 (Amendment 5, 5.33–5.35)

Also cited by the user's third review (5.36): items 5 (Donier & Bonart), 24 (the MacKinnon–Nielsen–Webb
guide, rechecked), 31 (Balch et al.), 36 (Noble et al.) and 40 (Talos); item 41 is new.

32. **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023).** Fast and reliable jackknife and bootstrap methods
    for cluster-robust inference. *Journal of Applied Econometrics*, 38(5), 671–694. doi:10.1002/jae.2969.
    arXiv:2301.04527. The CV3 jackknife and the wild cluster restricted bootstrap; at least 9,999 replications
    (5.33 C1).
33. **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2021).** Wild bootstrap and asymptotic inference with
    multiway clustering. *Journal of Business & Economic Statistics*, 39(2), 505–519 (online 2019).
    doi:10.1080/07350015.2019.1677473. The wild bootstrap clustered in one dimension at a time under two-way
    clustering (5.33 C1).
34. **Schuirmann, D. J. (1987).** A comparison of the two one-sided tests procedure and the power approach for
    assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*,
    15(6), 657–680. doi:10.1007/BF01068419. The 90% TOST, reported as the conventional variant (5.33 C3).
35. **European Medicines Agency (2025).** Guideline on non-inferiority and equivalence comparisons in clinical
    trials. Draft, EMA/301654/2025, CHMP / Methodology Working Party, dated 24 October 2025 (consultation
    13 November 2025 – 31 May 2026). Section 5: non-inferiority and equivalence are both read from the two-sided
    95% CI; section 8: the margin is pre-specified; section 10: multiple objectives and margin reduction
    (5.33 C3). A draft when checked; it replaces CPMP/EWP/482/99 (item 27).
36. **Noble, P., Rosenbaum, M., & Souilmi, S. (2026).** Bridging the reality gap in limit order book simulation.
    arXiv:2603.24137 (v1, 26 March 2026). Memo E1 (5.35).
37. **Li, F., Ihnatiuk, V., Chen, Y., Lin, J., Kinnear, R., Schneider, A., Nevmyvaka, Y., & Lam, H. (2022).** Do
    price trajectory data increase the efficiency of market impact estimation? arXiv:2205.13423 (v3 checked; the
    PDF lists eight authors, the abstract page's metadata fewer). No journal version found. Memo E2 (5.35).
38. **Byrd, D., Hybinette, M., & Balch, T. H. (2020).** ABIDES: Towards high-fidelity multi-agent market
    simulation. *Proceedings of the 2020 ACM SIGSIM Conference on Principles of Advanced Discrete Simulation*,
    11–22. doi:10.1145/3384441.3395986. Earlier preprint: arXiv:1904.12066 (2019, "ABIDES: Towards high-fidelity
    market simulation for AI research"). Memo E3 (5.35).
39. **Talos (accessed 2026-12-10).** Crypto market impact model: How Talos estimates execution costs.
    https://www.talos.com/insights/understanding-market-impact-in-crypto-trading-the-talos-model-for-estimating-execution-costs.
    The model's data and form (5.33 C5). The research paper itself, "An empirical model of market impact in
    cryptocurrency trading: Decomposing execution costs into spread, temporary and risk components"
    (https://www.talos.com/insights/an-empirical-model-of-market-impact-in-cryptocurrency-trading), could not be
    accessed; F1 found no Talos parameters.
40. **Talos (accessed 2026-12-10).** Before the first fill: Quantitative pre-trade analytics and the agentic future
    of digital and multi-asset execution.
    https://www.talos.com/insights/before-the-first-fill-quantitative-pre-trade-analytics-and-the-agentic-future-of-digital-and-multi-asset-execution.
    The USD 1 million BTC example (5.33 C5). It sources liquidity from "a consolidated view of more than 50 venues"
    (rechecked 2026-12-10; 5.36).
41. **Nagy, P., Frey, S. Y., Li, K., Sarkar, B., Vyetrenko, S., Zohren, S., Calinescu, A., & Foerster, J. N.
    (2025).** LOB-Bench: Benchmarking generative AI for finance – an application to limit order book data.
    *Proceedings of the 42nd International Conference on Machine Learning*, PMLR 267, 45437–45460.
    https://proceedings.mlr.press/v267/nagy25a.html. Its "market impact metrics" (cross-correlations and price
    response functions for specific events) inform D1's response curves; its distributional metrics are not used
    (plan.md). Cited by the user's third review (5.36).
42. **Man AHL (2021).** Simulating financial markets at the atomic level. *Man Group Insights*, 16 September 2021
    (no author named). https://www.man.com/insights/simulating-financial-markets. Market-by-order (L3) replay
    through a matching engine plus unspecified probabilistic reaction models; a square-root size–impact relation
    shown without imposing it ("for illustrative purposes only"). Assessed in memo 5.35 E4. Cited by the user
    (2026-12-11).

## What the Donier papers say about long-term relaxation (checked against arXiv v3 / v4)

- **Donier & Bonart (2015), empirical, qualitative:**
  - For about 3% of metaorders selected as "isolated" (labelled "uninformed"), impact relaxes almost completely
    within the roughly 30 minutes shown (their Fig. 12).
  - Unconditioned metaorders keep a non-zero permanent level, which the authors attribute to correlation with
    other traders' flow.
  - The wording is hedged ("close to zero", "probably zero"). There are no error bands and no fitted asymptote.
  - The isolation rule uses the market's net flow over [t0, t0 + 10T], which includes the post-execution window.
    Exact wording (§5.3, rechecked 2026-12-10): the metaorder accounts for more than 75% of the market net
    imbalance on that window, so that the rest of the market can be treated as neutral. The rule is about
    residual-flow neutrality, not about the absence of other metaorders. Fig. 12's axis range could not be
    re-read from the text on 2026-12-10; the "about 30 minutes" comes from the first check.
- **Donier et al. (2015), model prediction, no data:** mechanical impact of an uninformed metaorder decays to zero
  only asymptotically, as a slow (T/t)^{1/2} tail. All permanent impact is assigned to an information or
  correlation term, which the authors say may itself be the market's reaction to the trade.
- **Neither paper measures multi-day decay.** Both cite Brokmann et al. (2015) and Gomes & Waelbroeck (2015) for
  full relaxation of the mechanical part in equities.
- **For this project:** we do not adopt "two-thirds permanent" or "near-zero permanent" from the literature.
  Pillar 3 measures the decay directly (Amendment 5, 5.18).
