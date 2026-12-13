# A4 results: what the simulator's validation shows

- **Run:** all 19 stages, once, on commit `76a4d33` (2026-12-12 to 2026-12-13). The raw results were committed
  (`30e14ba`) before any was read.
- **Rules:** `docs/sim_validation_prereg.md` (§11, §13, Amendments 1–6) and `docs/a4_inventory.md` (A-1 to A-19).
- **Tables:** `docs/a4_tables.md`, generated from `results/sim/a4_*.json*` by `scripts/sim/a4_report_tables.py`. This
  file gives the reading. A few counts and checks come straight from the result files.
- **Sealed and unread:** Bybit V2 (March–August 2026), `data/hl_btc_confirm/` (Hyperliquid, 15 December 2025 to 31
  March 2026), Part B's val and test, the Barone & Lillo values and the Tokyo shuffle values.
- **Models:** E0 = no impact; E2 = the simulator's square-root impact, Y = 1.396, permanent; E3 = E2's family with
  state dependence and a short transient; SQ-cal / AL-cal = square-root and Almgren models fitted on calibration data;
  NE = the non-parametric benchmark.
- **Two measures of "how much of E2".** "Realised / predicted" is a ratio of means. λ is the multiple of E2 that fits
  best; it gives large predictions more weight. They can differ for the same data.
- 95% intervals in brackets. Costs and moves in basis points (bp).
- **Corrected 2026-12-13:** λ's interval under the primary estimand is part 1's frozen [−0.22, 0.88]. The first version quoted
  part 2's repetition of the bootstrap with another seed, [−0.24, 0.88]. E3's predicted retention after 5 minutes is 0.92, not 0.93 (the 30-minute value).
  No conclusion changes.

## 1. Verdicts

| Part | Question | Verdict |
|---|---|---|
| **Pillar 1** | Does the simulator fill orders like an independent engine (hftbacktest)? | **Yes, like for like.** No material difference in the primary comparison, which does not test latency. Three sensitivity settings do show one (§2) |
| **Pillar 2** | Does E2 predict Bybit price responses better than the fitted benchmarks? | **Not supported**, at any horizon. E2 has the right size for large 5-minute flows and is about three times too strong for large single bursts |
| **Pillar 3** | Does E2 predict Hyperliquid metaorder costs? | **E2's full amplitude is rejected under the primary estimand; not robust to window-invariant weighting** (0.31 of E2, [−0.22, 0.88]). The price path during execution is a demonstrated weakness of E2 and E3 |
| **Pillar 4** | Is it consistent with published live evidence? | **Partly.** Impact is concave in size, as published. Most exponents and the decay ratio differ |
| **D2** | Does the choice of impact model change which strategy looks best? | **Only for R4 against CONST3.** The other rankings hold in every environment |

**The main conclusion.** No single amplitude fits all the evidence. The right multiple of E2 depends on what is
measured:

| Evidence | Measure | Multiple of E2 |
|---|---|---|
| Bybit, 5-minute flows, largest fifth | realised / predicted, raw / controlled | 1.00 / 1.03 |
| Bybit, 5-minute flows, all | same | 0.83 / 0.86 |
| Bybit, 1-minute flows, all | same | 0.65 / 0.68 |
| Bybit, single bursts after 300 s, all | same | 0.83 / 0.53 |
| Bybit, single bursts after 300 s, largest bucket | same | 0.35 / 0.37 |
| Hyperliquid metaorder costs (primary estimand) | λ | 0.31 [−0.22, 0.88] |
| Hyperliquid metaorder costs, grouped by fills instead of orders | λ, range over six cells | 0.53 to 0.57 |
| Hyperliquid TWAPs (institutional) | amplitude of the cost | 0.22 [−0.19, 0.62] |
| Hyperliquid price move when the metaorder completes | λ(1) | 1.03 [0.27, 1.79] |

- Aggregate flow contains other traders' reactions and shared information, which a replay already contains. So the
  aggregate figures probably overstate our own marginal impact. Choosing the burst level for the A5 candidate rests on
  that judgement (5.37). It is not a measurement.
- A burst is the net taker flow of one 100 ms interval. It is not a parent order.
- Neither the raw nor the controlled response is a bound on causal impact. These are comparisons between imperfect
  measurements, and none of them shows that a model is correct.

## 2. Pillar 1: execution mechanics (FIT-a, impact off, 316 starts, 17 configurations)

- **Primary comparison, 0 ms and 100 ms: no material difference.**
  - The largest is CONST3 with 5 BTC at 0 ms: −0.033 bp [−0.075, −0.007], maker share +0.17 points. The threshold is
    0.10 bp or 2 points.
  - Passive orders differ by at most 0.013 bp and TWAPs by at most 0.007 bp. Market orders are identical, almost by
    construction: both engines walk the same book.
  - **The 100 ms comparison does not test latency** (Amendment 6). The order meets the same snapshot on both sides.
    The second sensitivity below is the latency test.
- **Self-checks:** our cost accounting reproduces the simulator's own costs exactly (gap below 1e-10 bp); no book
  mismatch, no engine error, and 4 refused requests at 100 ms (none at 0 ms).
- **Sensitivities with a material difference (each is a mechanism, not a verdict on either engine):**

| Setting | What differs | Size | Mechanism |
|---|---|---|---|
| Most pessimistic queue model | CONST3, 5 and 20 BTC at 0 ms; 5 BTC at 100 ms | −0.145, −0.109, −0.122 bp; maker +2.06, +1.45, +2.02 points | Our simulator fills passively somewhat more often than the worst-case queue. The library's logarithmic queue gives no material cell |
| Orders sent with their true 100 ms delay | 12 of 17: every passive, TWAP and CONST3 configuration | +0.06 to +0.12 bp; maker −2.3 to −3.2 points | Snapshots are 63 to 400 ms apart. The library lets an order rest on a book that is already out of date; ours counts it as a taker on arrival. Ours is the more conservative |
| Market orders priced beyond the 20 visible levels | 20 BTC | −0.100 bp [−0.166, −0.050] | The two engines price invisible depth differently |

- **Limits.** Agreement says little about the queue position itself: in the smoke run, 62–92% of the library's maker
  volume came from trades through our price or crossed books. FIT-a is calibration data.

## 3. Pillar 2: Bybit price responses (V1: 91 days; V1-random: 84 days)

### 3.1 The headline claim is not supported
- The claim needs E2 to beat SQ-cal, AL-cal and NE in most size buckets. It beats SQ-cal in none at any horizon.
- Against AL-cal and NE it wins 1 of 5 size buckets at 1 minute and 2 of 5 at 5 minutes; for bursts, none of 6.
- It is significantly worse than all three in 1 bucket at 1 minute, in all 6 right after a burst, and in 3 of 6 at
  each later burst horizon.
- V1-random gives the same verdicts.
- Its interval score is also significantly worse than NE's at the next snapshot and at 1 s (both targets), and at 5 s
  and 300 s (R-ctl).
- **At 5 minutes E2 cannot beat SQ-cal,** because they are the same model: SQ-cal's fitted Y there is 1.3955. The
  claim would fail there anyway, since 2 of 5 is not a majority.

### 3.2 Where E2 is right and where it is not (R-raw)

| Size bucket | 5-minute flow, ratio | 1-minute flow, ratio | Burst after 300 s: realised, E2, ratio |
|---|---|---|---|
| smallest | 0.39 | 0.42 | 0.19, 0.19, 1.02 |
| 2 | 0.66 | 0.57 | 0.76, 0.78, 0.97 |
| 3 | 0.67 | 0.62 | 0.92, 1.32, 0.70 |
| 4 | 0.82 | 0.65 | 1.07, 2.33, 0.46 |
| 5 | 1.00 | 0.72 | 1.50, 3.96, 0.38 |
| 6 (bursts only) | | | 2.65, 7.66, 0.35 |

- **Flows:** the response grows faster with size than the square root (slope 1.37 [1.22, 1.55] in the largest 5-minute
  bucket), so small flows are over-predicted.
- **Bursts:** the response grows more slowly than the square root, so large bursts are over-predicted by a factor of
  about three.
- The two errors have opposite signs. **No single exponent fixes both.** This was already visible on calibration data
  (F2's free exponents are above 0.5 for flows and below 0.5 for bursts).
- **Almost every weakness of E2 in amplitude, size and state is an over-prediction** (at least 99.5% of the entries).
  E2 × 1.5 has more priority findings in every mechanism; E2 × 0.5 has fewer (size scaling: 53 against 188), in both
  directions.

### 3.3 Weaknesses by mechanism (A-10)

| Mechanism | Unique findings | Priority | Reading |
|---|---|---|---|
| Amplitude | 8 | 5 | Median over-prediction 52% of the predicted mean |
| Size scaling | 268 | 188 | Large bursts; small and middle flows |
| State sensitivity | 254 | 186 | Present in all states. For flows, E2 is closest in volatile and thin markets and furthest off in calm and deep ones. E3 evens out the states but not the level (1 minute: 0.59 to 0.69 in every volatility and depth third) |
| Persistence | 0 | 0 | The path after a burst has E2's shape on average (§3.4) |
| Uncertainty | 56 | 8 | All eight at the next snapshot and after 1 s |
| Mechanical execution | — | — | §2, §3.5 |

- The counts are overlapping buckets and horizons, so they are not independent defects. They mostly restate one fact:
  E2 is too strong for large bursts and for small flows.
- D1 adds one size-scaling weakness that is not a priority: 1-minute flows in the middle participation group, R-ctl
  only (−0.37 [−0.51, −0.25]).
- **E3 does not improve on E2 overall.** It has as many priority findings or more in every mechanism (5, 213, 192,
  21).

### 3.4 Other results
- **Intervals:** pooled 80% coverage is 0.76–0.79 for flows and for bursts from 1 s on, within the ±5-point band.
  Right after a burst it is 0.743 on R-raw, outside the band, and 0.770 on R-ctl. Coverage falls in active markets (5
  minutes: 0.865 in the calmest days to 0.636 in the stress block), and it moves slowly between periods (descriptive,
  A-11).
- **Path after a burst (D1):** pooled, E2's and E3's shapes are consistent with the data (mean deviation −0.03 [−0.08,
  0.02] and −0.10 [−0.16, −0.04]; the limit is ±0.25). On R-raw λ is 0.35 at the next snapshot and 0.51–0.55 from 1 s
  on; on R-ctl 0.32 and 0.40–0.44.
- **1 minute against 5 minutes (D1):** λ is 0.71 against 0.96 (difference −0.25 [−0.28, −0.23]): inconclusive under
  the frozen limit.
- **By quarter:** no steady trend at 1 minute (bias −1.18, −1.53, −1.43). At 5 minutes the bias shrinks in order on
  both targets (R-raw −1.71, −1.48, −0.99). This trend was not tested.
- **Validity range** (powered, no weakness on either target; **not evidence of accuracy**, A-12): 5-minute flows
  overall, the two largest size buckets, the most volatile and the thinnest-book thirds, and the two highest
  participation groups. At 1 minute, no single-dimension bucket. For bursts from 1 s on: overall and the smallest
  size, plus most volatility and depth groups. Pooled bursts pass mainly because the mean prediction (0.38 bp) is
  close to the 0.25 bp threshold.
- **Envelope (R-raw):** the original range, [E2 × 0.5, E2 × 1.5] with E3, misses the three largest burst sizes from 1
  s on, every burst size at the next snapshot, and the smallest flows. The expanded range (down to × 0.33) contains
  every size bucket except two at the next snapshot.

### 3.5 Depth (P2-C, P2-E)
- **Refill after a burst: the model is wrong in both directions.**
  - **Over all bursts** the real book refills above its earlier level (1.19 after 5 s; the model says 1.00). The gap
    is positive in the three smallest size buckets (+0.17, +0.50, +0.27).
  - **After large bursts** the book stays thin: 0.65 of its earlier depth after 5 s in the largest bucket (gap −0.35
    [−0.41, −0.27]; −0.24 after removing the calm-time change).
  - **At 0.1 s** the model is too thin after large bursts (0.29 against 0.61).
  - Bursts with no other large burst nearby show no gap, but they remove only about 2% of the depth in the model, so
    they say nothing about large ones.
  - Descriptive. Events meet a book that is already thin, so part of any recovery is a return to normal depth (A-13).
- **Beyond the 20 visible levels (P2-E), real depth / modelled depth:**

| Band | All | Thin visible book | Middle | Thick |
|---|---|---|---|---|
| Within 1 bp (bid / ask) | 0.91 / 0.92 | 1.46 / 1.48 | 1.08 / 1.08 | 0.80 / 0.80 |
| Within 2 bp (bid / ask) | 1.24 / 1.25 | 3.48 / 3.59 | 1.66 / 1.69 | 0.87 / 0.87 |

## 4. Pillar 3: Hyperliquid metaorders (June–August 2026)

Part 1 is in `docs/p3_holdout_results.md`. Part 2 reproduces it: λ = 0.310, rule R1. Estimand (iii) unless stated.

| Question | Result | Frozen reading |
|---|---|---|
| E2 against no impact | θ = −0.19 [−0.44, 0.07] | Not significant, and **not robust to grouping** (below) |
| E3 against SQ-cal (P-1) | θ = +0.061 [−0.007, 0.129] | Non-inferior. Both models are near zero here, so this does not validate E3 |
| E3 and E2 against NE (P-2, P-3) | θ = −0.11 and −0.17 | Not significant, and not robust to grouping |
| Almgren and participation models (5.24) | θ between −0.07 and +0.11 | Not significant |
| Slow decay (C4; all 60,653 metaorders, not estimand (iii)) | 0.99 of the move is left after 5 minutes, 1.06 after 30, net of later flow; E3 says 0.92 and 0.93 | **Does not fire.** Only differences above 0.44 and 0.76 were detectable |
| Cost intervals (5.19) | 80% coverage 0.812 [0.776, 0.847] | Calibrated overall, not in every condition (below) |
| Extra dispersion with size or state (5.20; estimand (i)) | none significant | Stochastic-impact trigger not met |
| TWAP orders (C5) | 0.22 [−0.19, 0.62] | **Does not fire** |
| **Price path during execution (D1-HL-T)** | mean deviation −0.62 [−0.95, −0.30] for E2, −0.67 for E3 | **Demonstrated weakness** |
| Liquidations (descriptive) | 0.60 [0.03, 1.18] of E2 after 10 s, 0.05 [−1.30, 1.39] after 60 s | Descriptive |
| Size exponent on Hyperliquid (§6) | 0.18 [−0.68, 1.04]; estimand (i) 0.24 [−0.02, 0.50] | Too imprecise to compare with Bybit |

- **θ is a difference in noise-weighted squared loss** (positive favours the first model). The models scored against
  no impact are E2 and E3 times their April–May amplitudes, which were slightly **negative** (−0.125 and −0.078). E2
  at full amplitude gives θ = −0.76 [−2.84, 1.30].
- **"E2 against no impact" depends on how fills are grouped (5.10): it is not sign-robust.** With fills, or with a
  minimum of 5 orders, the April–May amplitude is positive (0.14 to 0.66) and the reduced E2 predicts costs
  significantly better than no impact (9 groupings, θ +0.17 to +0.41). With at least 10 orders it does not (3
  groupings, the primary one included), and in one of them it is significantly worse (−0.13 [−0.27, −0.00]). The 12
  groupings reuse the same fills, so they are not independent.
- **Coverage depends on conditions:** 0.727 [0.667, 0.787] at low participation, 0.894 [0.849, 0.937] at high
  participation and 0.870 [0.819, 0.920] in calm markets. The no-impact model's interval score is better than E2's
  (−1.34 [−2.21, −0.45]).
- **The execution-path weakness.** At half the executed quantity the price has moved 0.05 of E2's final value; E2
  expects 0.79. At completion it has moved 1.03 [0.27, 1.79]. So the move comes late, while every model here expects
  it early.
  - Estimand (i) shows the same shape but is inconclusive (−0.80 [−1.47, −0.14]).
  - **This is not necessarily impact.** A run ends at a pause or a change of side, so the end point is chosen by the
    trader and can follow the price. This is a hypothesis; A4 does not test it.
  - No documented A5 candidate addresses it, and this report proposes no new mechanism.
- **Sensitivity to grouping (5.10).** Every interval lies below 1. Grouping by orders gives 0.31 to 0.45. Grouping by
  fills gives 0.53 to 0.57, and those intervals also exclude 0.364 (the lowest lower end is 0.39).
- **Exclusions** (vaults, market makers) give the same reading under (iii): upper ends 0.86 to 0.87.
- **Arrival price:** two of the three variants agree (upper ends 0.88 and 0.90). **With the book mid as arrival price,
  full amplitude is not rejected** (0.45 [−0.12, 1.08]).
- **Three limits from part 1 still apply** (its §10): the rejection of full amplitude does not survive master-day
  weighting (upper end 1.008); costs depend on the price drift before the start (1.38 [0.17, 2.58]); and E2 × 0.364
  under-predicts 5-minute flows by construction.

## 5. Pillar 4: published live evidence (descriptive)

- **Concave in size (Donier & Bonart 2015; Zarinelli et al. 2015):** yes. Our exponents are 0.59 [0.56, 0.61] at 1
  minute and 0.69 [0.66, 0.72] at 5 minutes, so 0.5 is outside both.
- **Participation and duration surface (Zarinelli et al.: 0.52 and 0.54):** the participation exponent is close (0.50
  [0.47, 0.53]: not demonstrated under the frozen rule). The duration exponent is not (0.69 [0.66, 0.71]:
  inconsistent). The logarithmic form does not fit better here.
- **Decay to about two thirds (equities):** not reproduced. Against the first snapshot the response keeps growing
  (1.48 at 60 s). Against the level at 1 s, three of four cells show no decay (0.99 to 1.00) and one shows a little
  (R-ctl at 60 s, 0.90 [0.83, 0.98]).
- **Maker share of TWAPs (Talos 2023: 0.88, falling to 0.69 at higher participation):** ours falls too, 0.92 to 0.89.
  **The level depends on one simulator rule:** without its crossing rule it is 0.75 to 0.67. So the match in level is
  not evidence.
- **Latency (Albers et al. 2025).** The contract, the order size and the execution differ (theirs: live 1 USD orders
  on the inverse contract; ours: replayed 0.001 BTC probes on the linear one), so only signs were compared.
  - Orders fail more when the book leans against them, and slippage follows the same signal. All four checks agree in
    sign.
  - The same checks also agree on a random walk, so **this is not evidence for the simulator**.
  - Our failure rate at 100 ms is 12.1% [11.3, 12.9], theirs 1.35%. These are not comparable levels.
  - Exploratory: after a failed order the price moves a further 0.34 bp [0.32, 0.36] in the same direction within a
    second. This is a sign of adverse selection; on a random walk it is zero.
  - Execution probability of passive orders could not be compared, because the paper has no passive orders.

## 6. D2: does the impact model change strategy rankings? (300 windows, 87 days)

- **One ranking depends on the impact model: R4 against CONST3.**
  - Over 5 minutes R4 is cheaper in E0, E2, the pressure variants and E2 × 0.33 (by 0.06 to 0.17 bp). In E3 it is
    dearer: +0.08 bp for 20 and 50 BTC (significant) and +0.03 for 5 BTC (not significant).
  - The three 30-minute cells show the same signs. They count only under the governing precision rule and are
    descriptive under the strictest one.
  - All six cells are sensitive, so **no Part B claim may rest on this ranking**.
- **Robust in all six environments (5 minutes):** TWAP costs more than CONST3 (0.48 to 0.88 bp) and more than R4 (0.57
  to 1.05 bp); sweeping costs more than CONST3 (3.0 to 11.8 bp).
- At 30 minutes the sweep comparison is descriptive under the precision rule. Under the strictest reading every
  30-minute cell is.
- **Cost levels** (5 minutes, 20 BTC): CONST3 costs 3.19 bp in E0 and 6.47 in E2, TWAP 3.73 and 7.02. For a 50 BTC
  sweep, 83% is filled beyond the visible book, so its cost rests on the extrapolation of §3.5.
- **The amplitude of E2 changes no ranking:** E2 and E2 × 0.33 agree on the sign of all 24 comparisons. It changes the
  cost level.
- This is self-injection. It shows what depends on the model, not which model is right.

## 7. What this means for A5

### 7.1 Triggers (5.25, 5.34, 5.36)

| Candidate | Trigger | Outcome |
|---|---|---|
| **Scalar amplitude, E2 × 0.364** | R1 | **Triggered** (part 1) |
| Price path during execution | D1-HL-T | **Demonstrated weakness** under (iii). No change is proposed: no documented candidate produces a late move, and it may come from how runs end rather than from impact |
| Slow decay | C4 | Not fired |
| Stochastic own impact | 5.19 and 5.20 | Not met |
| Adaptive amplitude | A steady trend by quarter or month | Not shown. The 5-minute bias shrinks from quarter to quarter (untested); the 1-minute bias does not |
| Directional sensitivity k(z) | Bias concentrated in directional states, and value beyond E3 | Not evaluated |
| Conditional amplitude | R2 | Not met (R1 applies) |

### 7.2 Proposal: one change, E2 × 0.364, through its frozen confirmation
- **For it:** it addresses the largest weakness by mechanism (over-prediction for large bursts), it was fixed before
  V1 was read, and it adds no mechanism. On V1 its pooled slope for bursts is 1.09 [0.94, 1.23].
- **Against it:**
  - At 5 minutes it would predict 2.85 bp where 6.47 bp were realised. This cost was known and accepted (5.37).
  - V1 suggests a slightly higher level. The statistic that set 0.364 is 0.43 [0.38, 0.49] on V1 (R-ctl), and 0.52
    [0.46, 0.57] on R-raw against 0.429 at calibration.
  - It would under-predict middle-sized bursts: by 0.48 bp [0.35, 0.59] and 0.44 bp [0.29, 0.60] in the second and
    third size buckets on R-raw, and by 0.30 bp [0.15, 0.47] in the third on R-ctl. These would count as bias
    weaknesses (§11 (i)).
  - Hyperliquid metaorders grouped by fills give 0.53 to 0.57, and those intervals exclude 0.364.
- **Not proposed now:** a new exponent (flows and bursts need opposite changes); a different refill after bursts and
  other invisible depth (descriptive, partly confounded); the latency rule (ours is the conservative one). They stay
  documented.

### 7.3 What the two frozen tests can show
Arithmetic on numbers already seen. It confirms nothing and changes no rule.

- **Bybit test: no slope weakness (§11 (ii)) for bursts at 300 s, on both targets.**
  - **On V1 the rule separates the two models.** With its Holm and power steps it flags E2 in 25 of 66 buckets on
    R-raw and 24 on R-ctl, and E2 × 0.364 in none. (The R-ctl result is exact. R-raw follows from the stored result
    for E2 × 0.429; see table 1.12.)
  - **Part of a pass would be low power.** For the candidate, the two largest size buckets are too imprecise on both
    targets. Those are the buckets it is meant to repair. Before the Holm step, two R-raw size buckets fall outside
    (the third and fourth).
  - **The test looks at slopes only.** On V1 the candidate would show a bias weakness (§11 (i)) in 5 of 66 buckets on
    R-ctl and in at least 12 on R-raw, against 33 and 27 for E2. A pass on V2 would not rule this out.
  - Inside every size bucket above the smallest, the measured slope is near zero. The data do not show the response
    following E2's variation inside these buckets (size, volatility and volume), but the intervals are wide.
  - The pooled slope alone would not separate the models, because E2 also passes it (its pooled cost error is only
    0.06 bp).
- **Hyperliquid test: upper end of λ below 0.682.**
  - June–August would have failed it (0.88), and April–May would have passed (0.36).
  - If the true λ is 0.31 to 0.364, the chance of passing is **between about 1 in 5 and 1 in 2**: 19–28% with
    June–August's precision, 41–53% with April–May's (normal approximation). So a failure would say little about the
    candidate.
- **Both must pass.** If either fails, the frozen fallback is the expanded ensemble. That costs little: D2 shows that
  E2's amplitude changes no ranking.
- **Recommendation:** keep both tests exactly as frozen. Before V2 is opened:
  1. Read the Bybit rule literally: every powered bucket at 300 s, on both targets, with A4's Holm and power steps.
  2. Add the V2 days and the candidate to the scoring code, have that change reviewed, and freeze it.
  3. Report, beside the verdict, the candidate's bias by size and the list of buckets without power.

## 8. Reported regardless of outcome (§13)

- **Days:** all 91 V1 days entered Pillar 2; none was excluded. Units dropped for data gaps: 14 of the 1-minute, 9 of
  the 5-minute and 2,045 of the bursts; 8 one-minute units had no net flow. D2's windows fall on 87 days.
- **Not powered for E2 (inconclusive), V1-all, raw / controlled:** 1 minute 16 / 16 of 84 buckets, 5 minutes 24 / 25
  of 84, bursts 0 of 66 up to 5 s, 6 of 66 at 60 s and 17 of 66 at 300 s. None is a size bucket.
- **Null and negative results:** §3.1, §3.3 (persistence), §4 (decay, TWAPs, dispersion, model comparisons), §5
  (exponents, decay ratio).

**Deviations and disclosures**
- The calibration inputs of Pillar 3's intervals, dispersion, Almgren models and local refits are "calibration inputs
  computed after part 1's June–August results were known". They use April–May only.
- A review before the single run found frozen items missing from part 2. They were added before June–August was read
  again.
- Pillar 1: two comparison rules were changed after the smoke run, and the old ones are kept as sensitivities. The
  reviewer ran all 316 starts before the commit and reported counts only. hftbacktest 2.4.4 stops for good, with only
  an error code, when the volume that reaches an order equals its size exactly; our adapter checks every return code
  and avoids the case.
- The runner was restarted twice in the Pillar 4 TWAP stage to change the number of workers. The results do not depend
  on it.
- `docs/a4_tables.md` and §7.3's arithmetic were written after the results were read. They add no test.
- An independent reviewer checked this report against the result files before the commit. The first draft misread the
  Bybit test of §7.3 (it left out the Holm and power steps), mislabelled the Zarinelli exponents, and left out the
  grouping reversal and the book-mid result of §4. All are corrected here.
- The Barone & Lillo comparison is not made: only our own values were computed, and the published ones stay unread.
