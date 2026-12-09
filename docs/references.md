# References

Bibliographic details were checked against arXiv and Crossref records on 2026-12-09 (items 14–16 against JSTOR,
NIST and ProQuest records, the same day). The full check notes, the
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

## Market impact: empirical

1. **Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005).** Equity market impact. *Risk*, 18(7), July 2005,
   pp. 57–62 (some sources give 58–62). Widely cited as *Direct Estimation of Equity Market Impact* (working
   paper, 10 May 2005). The page range is not verified.
2. **Barone, D., & Lillo, F. (2026).** Trading in the sunshine or in the shade: Market impact and adverse selection
   on Hyperliquid. Preprint, arXiv:2606.15715 (v2, 30 Nov 2026). The v2 PDF title adds "Liquidity". *Methods-only.*
3. **Brokmann, X., Sérié, E., Kockelkoren, J., & Bouchaud, J.-P. (2015).** Slow decay of impact in equity markets.
   *Market Microstructure and Liquidity*, 1(2), 1550007. doi:10.1142/S2382626615500070. arXiv:1407.3390.
4. **Bucci, F., Benzaquen, M., Lillo, F., & Bouchaud, J.-P. (2018).** Slow decay of impact in equity markets:
   Insights from the ANcerno database. *Market Microstructure and Liquidity*, 4(3–4), 1950006 (published online
   2019). doi:10.1142/S2382626619500060. arXiv:1901.05332. *Methods-only.*
5. **Donier, J., & Bonart, J. (2015).** A million metaorder analysis of market impact on the Bitcoin. *Market
   Microstructure and Liquidity*, 1(2), 1550008. doi:10.1142/S2382626615500082. arXiv:1412.4503.
6. **Gomes, C., & Waelbroeck, H. (2015).** Is market impact a measure of the information value of trades? Market
   response to liquidity vs. informed metaorders. *Quantitative Finance*, 15(5), 773–793.
   doi:10.1080/14697688.2014.963140.
7. **Maitrier, G., Loeper, G., Kanazawa, K., & Bouchaud, J.-P. (2026).** The 'double' square-root law: Evidence
   for the mechanical origin of market impact using Tokyo Stock Exchange data. *Quantitative Finance*, 26(4),
   491–503. doi:10.1080/14697688.2026.2615106. arXiv:2502.16246 (v2). *Methods-only.*
8. **Zarinelli, E., Treccani, M., Farmer, J. D., & Lillo, F. (2015).** Beyond the square root: Evidence for
   logarithmic dependence of market impact on size and participation rate. *Market Microstructure and Liquidity*,
   1(2), 1550004. doi:10.1142/S2382626615500045. arXiv:1412.2152. Also used for the joint size × participation
   comparison of Hyperliquid metaorders with the simulator's regime (Amendment 5, 5.28).

## Market impact: models

9. **Donier, J., Bonart, J., Mastromatteo, I., & Bouchaud, J.-P. (2015).** A fully consistent, minimal model for
   non-linear market impact. *Quantitative Finance*, 15(7), 1109–1121. doi:10.1080/14697688.2015.1040056.
   arXiv:1412.0141.
10. **Taranto, D. E., Bormetti, G., Bouchaud, J.-P., Lillo, F., & Tóth, B. (2018).** Linear models for the impact
    of order flow on prices. I. History dependent impact models. *Quantitative Finance*, 18(6), 903–915.
    doi:10.1080/14697688.2017.1395903. Preprint arXiv:1602.02735 (2016), titled "… I. Propagators: Transient vs.
    History Dependent Impact". *Methods-only.*
11. **Cont, R., Kukanov, A., & Stoikov, S. (2014).** The price impact of order book events. *Journal of Financial
    Econometrics*, 12(1), 47–88. doi:10.1093/jjfinec/nbt003. arXiv:1011.6402.
12. **Hasbrouck, J. (1991).** Measuring the information content of stock trades. *The Journal of Finance*, 46(1),
    179–207. doi:10.1111/j.1540-6261.1991.tb03749.x.
13. **Bouchaud, J.-P., Bonart, J., Donier, J., & Gould, M. (2018).** *Trades, Quotes and Prices: Financial Markets
    Under the Microscope.* Cambridge University Press. doi:10.1017/9781316659335.

## Evaluation and causal inference

14. **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
    Statistics*, 6(2), 65–70. JSTOR 4615733. Used for the two secondary Pillar 3 tests (Amendment 5, 5.9).
15. **NIST/SEMATECH.** *e-Handbook of Statistical Methods*, §4.1.4.3 "Weighted Least Squares Regression".
    https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd143.htm (accessed 2026-12-09). Used to justify the
    noise-weighted loss (Amendment 5, 5.9). Cited with the access date, since the online handbook has no single
    publication year.
16. **Perold, A. F. (1988).** The implementation shortfall: Paper versus reality. *The Journal of Portfolio
    Management*, 14(3), 4–9 (Spring 1988). Used for TWAP cost against intended size (Amendment 5, 5.5 and 5.27).
    The volume and issue were checked against the ProQuest record; the page range and DOI were not verified.
17. **Gneiting, T., & Raftery, A. E. (2007).** Strictly proper scoring rules, prediction, and estimation. *Journal
    of the American Statistical Association*, 102(477), 359–378. doi:10.1198/016214506000001437.
18. **Bojinov, I., & Shephard, N. (2019).** Time series experiments and causal estimands: Exact randomization tests
    and trading. *Journal of the American Statistical Association*, 114(528), 1665–1682.
    doi:10.1080/01621459.2018.1527225. arXiv:1706.07840.

## Future work (not in the current scope)

19. **Huang, W., Lehalle, C.-A., & Rosenbaum, M. (2015).** Simulating and analyzing order book data: The
    queue-reactive model. *Journal of the American Statistical Association*, 110(509), 107–122.
    doi:10.1080/01621459.2014.982278. arXiv:1312.0563.
20. **Bacry, E., Mastromatteo, I., & Muzy, J.-F. (2015).** Hawkes processes in finance. *Market Microstructure and
    Liquidity*, 1(1), 1550005. doi:10.1142/S2382626615500057. arXiv:1502.04592.

## What the Donier papers say about long-term relaxation (checked against arXiv v3 / v4)

- **Donier & Bonart (2015), empirical, qualitative:**
  - For about 3% of metaorders selected as "isolated" (labelled "uninformed"), impact relaxes almost completely
    within the roughly 30 minutes shown (their Fig. 12).
  - Unconditioned metaorders keep a non-zero permanent level, which the authors attribute to correlation with
    other traders' flow.
  - The wording is hedged ("close to zero", "probably zero"). There are no error bands and no fitted asymptote.
  - The isolation rule uses the market's net flow over [t0, t0 + 10T], which includes the post-execution window.
- **Donier et al. (2015), model prediction, no data:** mechanical impact of an uninformed metaorder decays to zero
  only asymptotically, as a slow (T/t)^{1/2} tail. All permanent impact is assigned to an information or
  correlation term, which the authors say may itself be the market's reaction to the trade.
- **Neither paper measures multi-day decay.** Both cite Brokmann et al. (2015) and Gomes & Waelbroeck (2015) for
  full relaxation of the mechanical part in equities.
- **For this project:** we do not adopt "two-thirds permanent" or "near-zero permanent" from the literature.
  Pillar 3 measures the decay directly (Amendment 5, 5.18).
