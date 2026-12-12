# F1 addendum: Albers, Cucuringu, Howison & Shestopaloff (2025)

**Paper:** "The good, the bad, and latency: exploratory trading on Bybit and Binance", *Quantitative Finance* 25(6),
919–947, DOI 10.1080/14697688.2025.2515933 (open access, CC BY-NC-ND 4.0). The user supplied the published PDF on
2026-12-12. Before that the text could not be accessed, so F1 left this comparison pending (prereg §7).

**Written before** any latency statistic of ours was computed, and before V1 was opened. The supplementary material
(latency statistics, standard errors) is not part of the PDF and was not read.

## What the paper measures

- **Orders:** 3,138,814 market orders of 1 USD, the minimum size, sent in buy and sell pairs on Bybit's **inverse** BTC
  perpetual, 14–21 April 2023. Smaller runs: Binance inverse BTC (40,588 orders) and Bybit inverse ETH (1,056,203).
- **Timing:** an order pair is sent when any of nine markets has traded more than 9,500 USD since the last pair.
- **Latency:** a server in the exchange's own AWS region. Book snapshots arrive every 20–200 ms. A message takes about
  2 ms (SD about 1 ms).
- **Failure:** the best price seen at submission is gone when the order is matched. The paper infers it from the market
  order's fill price, so it describes a minimum-size immediate-or-cancel order at the best price.
- **Slippage (bp):** fill price against the best price seen at submission. Negative means worse.
- **Markout (bp):** the move of the same-side best quote from submission until ten further triggers (median 1.14 s,
  quartiles 0.65 and 2.01 s).

## Values (Bybit BTC)

| Quantity | Value | Place |
|---|---|---|
| Failure rate, all orders | 1.354% | §3.3.2 |
| Failure rate at markout ≤ 0 (constant c) | 0.00088 | Table 6 |
| Failure rate at markout x > 0: α + βx | α = 0.0424, β = 0.02187 per bp, R² 0.928 | Table 6 |
| Slippage against markout: slope, intercept | −0.0486 bp per bp, 0.0000, R² 0.659 | Table 7 |
| Correlation of failure rate and volatility, 10-minute windows | same window 0.7913; previous window 0.5458 | Table 5 |

No interval is given in the main text.

## What can be compared, and how the differences are handled

| Difference | Paper | Simulator | Handling |
|---|---|---|---|
| **Order size** | 1 USD | 5–200 BTC in our studies | A probe order of 0.001 BTC, the minimum. It never uses up the best level, and its own impact is below 0.05 bp. So this says **nothing about impact or large orders**. The paper itself calls its slippage a lower bound for larger orders. |
| **Contract** | Inverse, tick 0.5 USD = 0.16–0.18 bp | Linear USDT, tick 0.1 USD ≈ 0.01 bp | A failure must be at least 0.17 bp, one tick of theirs. Without this, our finer tick would count tiny moves as failures. Any-tick failures, and quotes rounded outwards to a 0.17-bp grid, are reported beside it. |
| **Execution mechanism** | Taker orders only | Market orders that fill on the book at arrival; no immediate-or-cancel type | Execution probability = the share of probe orders whose price at submission is still available on arrival. |
| **Latency** | Snapshot age plus about 2 ms | 0 by default; whole 100-ms steps | Latency 0, 100, 200 and 500 ms. The paper's gap lies between 0 and about 200 ms, so **100 ms is the reference**. |
| **Timing** | Trades on nine markets | Bybit linear trades only | A probe pair at each 100-ms step with more than 9,500 USD of taker volume. |
| **Markout** | Ten triggers, median 1.14 s | One market sees fewer triggers | 1.1 s in clock time; sensitivity 0.7 and 2.0 s. |
| **Period** | One week, April 2023 | V1, 91 days | Not adjustable; stated. |

**Not comparable, so dropped:** the prereg also names simulated **passive** fill rates. The paper sent no passive order,
so it holds no value for them.

## Reading rule (fixed here)

The prereg's rule for a source without intervals is "same sign and shape". At 100 ms, 95% day-bootstrap CI:

1. **Execution probability:** the failure rate jumps at markout 0 (α − c > 0).
2. **Execution probability:** it rises with the markout (β > 0).
3. **Slippage:** it worsens with the markout (slope < 0).
4. **Volatility:** 10-minute failure rates rise with 10-minute volatility (correlation > 0).

- consistent: the CI lies on the paper's side of 0;
- inconsistent: it lies entirely on the other side;
- not demonstrated: it contains 0.

Levels are shown side by side with **no verdict**: venue contract, tick, period and latency all differ.

**Two limits, stated in advance:**

- **Checks 1–3 are weak.** The markout starts at submission, so it contains the move that caused the failure. The paper
  says so itself (§5.1). Any replay of recorded quotes with a delay will tend to show these shapes.
- **At the simulator's default latency of 0, failures and slippage are 0 by construction.** The default therefore leaves
  this cost out. The 100-ms row measures how large it is for a minimum-size order.

**Exploratory, not in the paper:** the markout measured from **arrival** instead of submission, for failed and for filled
probes. It removes the overlap above, and shows whether the price keeps moving after a failure (adverse selection) or
not.

## Corrections (2026-12-12, after an independent review; no value and no rule above is changed)

- **Execution mechanism.** The table says the simulator has no immediate-or-cancel type. It has one: limits capped 0.1 bp or
  more beyond the best price. Both they and market orders meet the book at arrival.
- **Order size.** "Never uses up the best level" should read "never exceeds it": the smallest best level is exactly
  0.001 BTC. "Below 0.05 bp" should read "about 0.05 bp at most": E2 gives up to 0.053 bp, and is above 0.05 on 3 of the
  100 calibration days checked.
- **"Before any latency statistic of ours"** means: of this comparison. Task T1 had reported a few latency figures in November
  2026.
- **Two more timing differences.**
  - The paper adds up volume since its last order. The rule above looks at each 100-ms step. The rule stays; the paper's
    version is reported as a sensitivity.
  - Our probe decides on a book that already contains the triggering trades. The paper's last snapshot can be older than them.
    So the paper's gap is not fully bracketed by our latencies.
- **All four checks are weak, not only 1–3.** They also pass on a synthetic random walk. "Consistent" here is not evidence for
  the simulator.
- **The cost that latency 0 leaves out.** The 100-ms mean slippage does not measure it. Probes come in buy / sell pairs, so their
  mean slippage is close to zero by construction. The cost appears only for orders sent in the direction the price then
  moves.
- **Markout from arrival.** It is given for failed probes only, 1.0 s after arrival. For filled probes it follows from the failed
  ones by arithmetic.
