# A5 research protocol (DRAFT 3 for the user's review)

- **Status:** §3 (Track A5-C) approved on 2026-12-14 with C1–C7 as recommended (prereg Amendment 7), run once and reported:
  **not confirmed** (`docs/a5c_results.md`). **Everything else is on hold** until the user's next message. Draft of 2026-12-13.
- **Basis:** the user's post-A4 direction (2026-12-13), `docs/a4_results.md`, the prereg (Amendments 1–6),
  `docs/a4_addenda.md`, `docs/IMPACT_AUDIT.md`, and the code and result files named below.
- **Open item: the independent review was not received.** The direction refers to an attached review and draft plan.
  Only the text of the direction arrived. §9 compares this protocol with that text. The comparison with the review
  itself is still to be written.
- **What was done to write this:** stored results were re-read, and counts were made on open data. Counts are marked †.
  No new outcome was computed.
- **Drafts 1 and 2 were reviewed independently.** The findings were verified and are corrected here. The main ones: the
  statistic, the sample and the decision table of M2; the statistics and decision rules of M3, M4, M6 and M7; choices in
  A5-C that were left open. This third draft has not been reviewed again.

## 0. Summary

1. **A5-C comes first.** It is short, and most of its work is code and review. Seven choices must be made before the code
   is frozen (§3.2).
2. **Passive fills are the largest untested part of the simulator for Part B.** CONST3 and R4 trade 93–100% passively. The
   audit called this check "the most important" one, it was moved to Part A, and A4 did not do it (M7).
3. **E3 creates passive fills by itself.** Its temporary impact fades and moves the simulated book back onto our resting
   order. This is known (audit §6.4), but its size was never checked. It may be why R4 and CONST3 swap places (M3).
4. **The late Hyperliquid move has a natural control:** native TWAPs, whose end is planned (M2).
5. **Lower value:** deep book, reconstruction check, cross-exchange matching. None of them can change the amplitude. They only
   set limits on what Part B may claim.

## 1. Verified inventory

| Item | Status | Where | Action |
|---|---|---|---|
| A4, 19 stages | Done once, reported | `docs/a4_results.md`, `results/sim/a4_*` | None |
| **O2** (observation differences) | **Ran on 2 FIT-a windows; never reported or committed.** It existed only in `/tmp` | Now `results/sim/a4_d2t_o2.json`; summary in §5.1 | Do not repeat |
| **Identity shuffle** (prereg 5.22) | **Never run.** Only its runtime was estimated (60 minutes) | Specification frozen; no script | Write, review, run once (M0) |
| Tokyo shuffle values | Unread | `results/sim/tse_shuffle_values.json` | Read only after M0 |
| X1–X3 (cross-exchange) | Documented, not run | `docs/a4_addenda.md` | M5 |
| P2-C (refill), P2-E (deep book) | Done on V1, descriptive | `a4_p2c.json`, `a4_p2e.json` | M4, M6 start from them |
| Native TWAP costs (C5) | Done | `a4_p3_part2.json` | M1, M2 reuse the extraction |
| **Passive-fill realism** (our passive fills against the opposite trade flow and the queue) | **Never done.** Moved to Part A by `docs/archive_part_b.md`; A4 covered refill, deep book and TWAP maker share only | `docs/IMPACT_AUDIT.md` §6.7 | M7 |
| Why E3 raises the maker share | Seen in the audit (TWAP 0.64 to 0.76); size never checked | `docs/IMPACT_AUDIT.md` §6.4 | M3 |
| TWAP reconstruction check | Never done | — | M1 |
| E3 component ablation | Never done. E3 was scored only as a whole | — | M3 |
| E2T (impact from taker fills only) | Already in Part B's ensemble (5.33 C4); not in D2 | `benchmarks/t20_members.py` | M7 |
| Round-trip check (Gatheral 2010) | Required before RL (5.32); never done | — | §5.5 |
| Scoring code for V2 and for E2 × 0.364 | Does not exist. The code refuses V2 dates | `a4_p2_extract.py`, `p2_score.py` | §3 |

**A correction to the A4 report.** It quoted λ's interval as [−0.24, 0.88]. That is part 2's repetition of the bootstrap
with another seed. The governing interval is part 1's frozen **[−0.22, 0.88]**. No conclusion changes.

## 2. Data: provenance, status and allowed use

| Data | Period | Status | Allowed in this phase |
|---|---|---|---|
| Bybit FIT-a | 2025-02-01..04-30 | Calibration | Development; env runs |
| Bybit FIT-b | 2025-05-01..05-31 | Calibration, **contaminated** | Smoke runs and intervals; no claims |
| Bybit 2024 (V-2024) | 102 days, 2024-04-22..09-29 | Untouched, on disk | Not read now (see below) |
| Bybit V1 (91 evaluation days) | 2025-08-21..2026-02-28 | **Seen** (A4) | Exploratory diagnostics only, labelled as such |
| Bybit V2 (84 evaluation days) | 2026-03-01..08-31 | **Sealed** | A5-C once. Afterwards: seen |
| Hyperliquid April–May 2026 | | Calibration | Development |
| Hyperliquid June–August 2026 | | **Seen** (Pillar 3) | Exploratory only |
| `data/hl_btc_confirm/` | 2025-12-15..2026-03-31 | **Sealed** | A5-C once. Afterwards: seen |
| Bybit 2025-06-01..08-20 | | Part B's tune, val, test | Not read. Not proposed for reuse |
| Both venues from 2026-09-01 | | Untouched, not downloaded | Not read (see below) |

**Limits of the stored data:**
- Bybit V1 / V2: top 20 levels every 100 ms, and cumulative depth within 1 and 2 bp every second. The 200-level archives
  were deleted after processing. They reached about 2.7 bp.
- Hyperliquid books are one-minute snapshots. Quote dynamics within a minute are not observable.

**Data that could validate a future mechanism.** V1 and June–August cannot. After A5-C, neither can V2 or the reserved
Hyperliquid window.

| Option | Independence | Problem |
|---|---|---|
| **A. Both venues, from 2026-09-01 (recommended)** | New period, never seen | A standing rule keeps it untouched; needs the user's approval. Hyperliquid coverage on the free mirror must be checked |
| B. Bybit blocks not selected for V1 / V2 (9 and 11 blocks; 63 and 77 evaluation days) | Never downloaded, but the same months as seen data | Weaker: same regimes. Bybit only |
| C. Hyperliquid 2025-08-21..12-14 | Never downloaded | Overlaps the sample of Barone & Lillo (as the reserved window does) |
| D. V-2024, Bybit | Untouched by Part A, on disk | Older regime; Bybit only; the prereg lets it neither support nor block a headline claim |
| E. Other contracts (for example ETH) | Different market | Tests transfer, not our BTC claim |

**Proposal:** reserve option A now, in writing, for one purpose: a single validation of whatever mechanism this phase
may propose. Nothing is downloaded until that mechanism is frozen.

## 3. Track A5-C: frozen amplitude confirmation

**Frozen and unchanged:** the candidate (0.364, from 0.5078 / 1.396), both tests, both thresholds, the estimand, and "both
must pass" (prereg 5.37).

### 3.1 The rule, stated before the data is opened

| Test | Passes if |
|---|---|
| Bybit V2 | No powered P2-B bucket at 300 s shows a slope weakness (§11 (ii)) for E2 × 0.364, on R-raw and on R-ctl, with A4's buckets, Holm step and power step |
| Hyperliquid reserved | The upper end of λ's reported interval under estimand (iii) is below 0.682 |

- **Known in advance:** on V1 the candidate passes, partly because a smaller model is tested less. 49 of 66 buckets have
  power for E2 and only 36 for the candidate, on both targets. Its two largest size buckets are among the 13 that drop out.
  The Hyperliquid test passes with a chance of about 1 in 5 to 1 in 2 even if the candidate is right.

### 3.2 Choices to make before the code is frozen (the user decides; none may be made after opening)

| | Choice | Recommendation |
|---|---|---|
| C1 | 5.36 has a blind gate (30 effective clusters, 100 masters) and a reliability rule for June–August. 5.37 does not repeat them for the reserved window | **Apply both.** The gate runs before any cost is read. If either fails, the Hyperliquid test counts as **not passed**: an estimate that is "estimation only" cannot confirm |
| C2 | What if E2 × 1 also passes the Bybit test on V2? On V1 it fails in 25 buckets (R-raw) and 24 (R-ctl). Then the test could not tell the two apart | **Keep the frozen rule.** The candidate may still be adopted, but the report must say "the Bybit test was uninformative" wherever the result is quoted |
| C3 | Account mapping. 5.37 keeps the frozen mapping and exclusion lists. Accounts that traded only in December–March are not in them, so new vaults and market makers cannot be excluded | **Keep the frozen lists.** Report the mapped share of taker volume. Below 90% (5.4's target) it is logged as a deviation |
| C4 | The literal reading: every powered bucket at 300 s, both targets | **Adopt**, as the direction proposes |
| C5 | History days. June–August had 10 earlier days as history, April–May had one. Nothing before 2025-12-15 is in the reserved set | **2025-12-15 is history only;** scoring starts on 12-16, as in April–May. Nothing after 2026-03-31 is read |
| C6 | The frozen Bybit rule also passes if no bucket has power on V2 | Below 18 powered buckets for the candidate (half of V1's 36) on either target, the test is reported as **uninformative**, with C2's wording |
| C7 | Seeds, and errors after opening | Seeds and resample counts are those of `p2_score.py` and `p3_holdout.py`. If a run fails after opening, only the error is fixed, the fix is reviewed and logged, and both outputs are kept |

- **C1 adds a pass condition that 5.37 does not state for this window.** It can only make passing harder. With the others it is
  logged as a dated amendment to 5.37.
- 5.37's check of 0.364 against the reference cell (U_ref) was made on June–August. It is not repeated.

**Reported beside the verdict. These cannot change it:**
- the candidate's result on the buckets that have power for E2; the list of buckets without power; bias by size (§11 (i));
- the frozen sensitivity 0.429; P2-A (known cost: 2.85 bp predicted where 6.47 bp were realised on V1);
- Hyperliquid: bias by stratum (5.37), and the master-day weighting.

### 3.3 Confirmation-code preparation

| Change | Known-answer test on data already seen |
|---|---|
| Allow the 84 V2 days in the extraction and scoring, behind a flag that is off by default | V1 outputs reproduce A4's files exactly |
| Add E2 × 0.364 and E2 × 0.429 as models and flag their weaknesses | On V1: 0 of 66 on R-ctl, as in A4. On R-raw the inferred 0 of 66 becomes an exact count |
| Hyperliquid pipeline for the reserved window | June–August reproduces λ = 0.310 [−0.224, 0.877] |
| A report script that prints the verdict table and the items of §3.2 | Run on V1 and June–August |

### 3.4 Order of events
1. **The user settles C1–C7.** They are logged as a dated amendment.
2. Write the code; run the known-answer tests; independent review; commit and tag.
3. **The user approves opening.**
4. Both tests run once, in one job. Raw outputs are committed before either is read.
5. Report. Both pass: E2 × 0.364 becomes the **central amplitude candidate** (5.37's wording; E2 × 1 stays a member, × 0.33
   the stress member). Otherwise: the expanded ensemble stays, and the failure is reported.

## 4. Track A5-D: structural diagnostics

**Rules for all of them:**
- They are **diagnostic scripts**. They change nothing in `src/` and no result can change k_R1 or a frozen test.
- Every result on V1 or June–August is labelled **exploratory: data already seen**.
- **One primary statistic each.** Everything else is descriptive.
- **Precision first.** Its standard error is measured on calibration data. If the diagnostic cannot separate the outcomes
  in its table, it stops there and is reported as "cannot be answered with our data".
- **Economic thresholds (existing ones):** 0.25 bp or 0.25 of E2 for price responses; 0.10 bp for strategy costs (Pillar
  1's materiality).
- **A strategy ranking never triggers a simulator change** (hard rule 3). Rankings are reported to label Part B's claims.
  Only evidence on prices or fills can support a proposal.
- A diagnostic can end in "investigate further", "propose" or "stop". **None leads directly to a simulator change** (§7).

### M0. Identity shuffle (preregistered, 5.22)
- **Question:** do orders that really belong to one trader cost more, or hold their impact longer, than the same trades with
  shuffled owners?
- **Method:** exactly 5.22. April–May only, 50 shuffles in two main versions plus the paper-compatible one.
- **Decision:** the frozen reading (C7). It is not causal proof either way. It cannot change the amplitude.
- **Cost:** about an hour (up to four if 5.22's extension to 200 shuffles is needed). **Why now:** it is an outstanding
  preregistered item, and the Tokyo values stay sealed until it runs.

### M1. Do our reconstruction rules recover real parent orders? (low value; runs with M2's extraction)
- **Known:** 43,022 native TWAPs with a true parent id, April–August; 32,368 have at least 10 orders.† TWAP fills are
  removed before ordinary runs are built, so **M1 cannot change the existing λ**.
- **What TWAPs can test:** wrong merging. 54% of the larger TWAPs have another TWAP from the same trader, on the same side,
  during it or within 30 minutes.†
- **What they cannot test:** the pause rule. Their orders arrive every 30 seconds (99.9% of gaps are under 17 minutes,
  against a 30-minute rule).† Manual orders with irregular pauses remain unvalidated.
- **Method:** hide the ids, apply the 12 grouping rules of 5.10 to each trader's whole flow, and compare with the true
  parents. Rules are ranked by agreement (volume-weighted B-cubed F1, descriptive).
- **Primary statistic:** Δλ, the change in fitted λ when the same fills are grouped by the primary rule instead of by true
  id. The rule is applied to TWAP fills only. Δλ is computed once, after the ranking is written down. Precision: stop if its
  SE exceeds 0.09 (80% power at 0.25).
- **Decision:** interval inside ± 0.25: merging is not a material concern. Interval outside: it goes to the user before any
  mechanism based on Hyperliquid is proposed. Otherwise: inconclusive. **No grouping rule replaces the frozen one.**

### M2. Why does the price move late?
- **Known (June–August; λ is the multiple of E2's final value):**

| Estimand | at 50% of the quantity | at 90% | at 100% | 5 min later | 30 min later | A4 verdict |
|---|---|---|---|---|---|---|
| (iii), governing | 0.05 | 0.61 | 1.03 [0.27, 1.79] | 0.69 | 0.96 | demonstrated weakness |
| (i) | 0.26 | 0.57 | 1.40 [0.57, 2.23] | 1.03 | 0.76 | inconclusive |

  - E2 expects 77% of the final move by the halfway point. Under (iii) the data show 5%.
  - Under (iii) the price at 90% is already close to its level 5 minutes later (0.61 against 0.69). So the lateness is in
    the second half of the run, not only at the last order. Under (i) the last tenth matters more. Intervals are wide.
- **Explanations and what each predicts:**

| Explanation | Prediction | Simplest test |
|---|---|---|
| **The trader chooses when to stop or speed up** | Planned orders do not show it. Stopping depends on recent prices | TWAPs against ordinary runs; the chance of stopping after an order, given the last price moves |
| **Measurement** | The gap shrinks when our own prints are not used | Price just before the last order, and 10 s after it (5.18's anchor) |
| **Uneven schedule** | The second half of the *quantity* covers most of the *time* | The same path against elapsed time |
| **Delayed impact** | TWAPs are late too, **and the price keeps moving after the end**: a delay cannot know when a run ends | TWAP path; move from 10 s to 5 min after the end |
| **Wrong parents** | Merging alone can produce the pattern | TWAP fills grouped by the primary rule against their true ids |
| **Market-wide moves** | The other venue moves at the same time | Needs overlapping Bybit data: after A5-C (M5) |

- **Primary statistic:** the halfway share S = λ(50%) / λ(10 s after the end), under (iii). TWAPs minus ordinary runs.
  Intervals by the jackknife with Fieller's method. As in 5.34, S is not estimable if the interval of the denominator
  contains 0.
- **TWAP sample:** all final states, each on its **planned** schedule: 50% is half of the planned duration, and the end is 10 s
  after the planned end, whether or not the TWAP was stopped. A stopped TWAP's real end was chosen by the trader, which is
  the effect this control must exclude. Matching to ordinary runs uses the planned size, participation and duration.
  Finished and stopped TWAPs are also shown separately. First check what the states "terminated" and "error" mean.
- **Precision (an exception to the general rule):** April–May cannot be used, because the final move is not estimable there under
  (iii). The SE of the difference in S is computed on June–August and written down before any value of S for TWAPs is
  printed. The gap to explain is 0.72 (0.77 against 0.05); 80% power needs an SE of at most 0.25. Only 9% of finished TWAPs
  are inside the institutional bounds, so **this may fail**.
- **Decision.** Read from the top; the first row that applies is the result. "Half the gap" is 0.36.

| | Result (95% intervals) | Reading and next step |
|---|---|---|
| 1 | S is not estimable, or its SE is above 0.25 | Cannot be answered with our data. Stop |
| 2 | Without our own prints, S of ordinary runs rises by at least 0.36 | Measurement. Correct the statistic, not the simulator |
| 3 | Against elapsed time, the distance between ordinary runs and E2 falls by at least half | Uneven schedule. No mechanism |
| 4 | Grouping TWAP fills by the primary rule instead of by true id lowers their S by at least 0.36 | Merging can produce the pattern. Report. No mechanism |
| 5 | S is higher for TWAPs by at least 0.36 (interval above 0), **and** the chance of stopping differs by at least 10% (relative; interval excludes 0) between the top and bottom fifth of the price move that ends just before the last order | Consistent with selection. No mechanism. The limit is recorded on the A4 finding |
| 6 | The whole interval of S for TWAPs is below 0.52 (0.77 − 0.25), **and** the move from 10 s to 5 min after the end is above 0 | Delayed impact becomes a live candidate: literature, then §7 |
| 7 | As 6, without that further move | Unexplained. Report. No mechanism |
| 8 | Anything else | Cannot be answered. Stop |

### M3. What does each part of E3 do, and how many passive fills does it create?
- **Known, from the saved D2 runs (5 minutes, 5 BTC):**

| Passive share | No impact | E2 × 0.33 | E2 | E3 |
|---|---|---|---|---|
| TWAP | 0.707 | 0.693 | 0.689 | **0.780** |
| CONST3 | 0.946 | 0.943 | 0.942 | **0.980** |
| R4 | 0.980 | 0.976 | 0.975 | **0.993** |

- **Why:** in the code, only E3's temporary part can make the shift shrink. When it shrinks, the book moves back and the
  crossing rule fills our resting order. A lower impact level does not do this (see E2 × 0.33), and neither can the state
  multiplier, which acts only at our own fills.
- **Open:** the size. The audit calls the direction realistic, because a partly reverting price does return to a stale bid.
  Whether 9 points of extra passive fills are realistic was never checked.
- **R4 against CONST3** follows from this, if the hypothesis holds: R4 is already almost fully passive, so CONST3 gains more.
  R4 − CONST3 is −0.06 to −0.10 bp in E2 and +0.08 bp in E3 for 20 and 50 BTC (+0.03 for 5 BTC, not significant).
- **Method:** D2's 300 windows, same random numbers, 5-minute cells, **with every fill logged** (the saved runs hold no fills).
  E0, E2 and E3 are rerun and must reproduce the saved costs exactly.

| Variant | State | Temporary part | y |
|---|---|---|---|
| E2 | no | no | 1.396 (frozen) |
| E2 + state | yes | no | 1.3295 (frozen) |
| E2 + temporary | no | yes | 1.551 (= 1.396 / 0.8998, so that the 5-minute level equals E2's; derived, not fitted) |
| E3 | yes | yes | 1.4775 (= 1.3295 / 0.8998) |
| E2 + temporary and E3, each as a **ratchet**: a resting order is matched at the largest shift since its placement; charges unchanged | as above | never moves the book back | same |
| E3 with a temporary part from taker fills only | yes | taker fills | 1.4775 (passive fills then carry 4% less impact than in E2 + state) |

  The ratchets and the last variant are diagnostics, not candidates. They are built by subclassing in `scripts/sim/`, not in `src/`.
- **Primary statistic:** the largest change in mean cost (TWAP, CONST3, R4) between E3 and its ratchet version, paired by window.
  The paired change in passive volume is reported per strategy.
- **Also reported:** R4 − CONST3 and TWAP − CONST3 in each variant; fills by source (trade tape or crossing).
- **M3 cannot lead to a simulator proposal.** The price evidence already exists and does not decide. Under D1's shape rule the
  temporary part changes the scaled path by only 0.06 to 0.07, against a limit of 0.25, and A4 found E3 consistent. Our
  data can neither support nor reject a 14% temporary part. M3 only labels Part B's claims.

| Outcome (95% interval of the primary statistic) | Next step |
|---|---|
| Inside ± 0.10 bp | Not material. Close the audit's open item |
| Outside ± 0.10 bp | A Part B claim that holds in E3 but not in E2 is labelled "depends on the temporary part" |
| Otherwise | Inconclusive. The same label is used |

### M4. Deep book (low value for scheduled strategies)
- **Known:**
  - Share of volume beyond the visible 20 levels in D2 (5 / 20 / 50 BTC): sweeps 20 / 60 / 83%. Scheduled strategies: at most
    1.6%, so each 1 bp of error costs them at most about 0.016 bp.
  - A 20 BTC order exceeds the real depth within 2 bp in 41% of V1 seconds, and a 50 BTC order in 91%.†
  - Within 2 bp, real depth is 3.5 times the model's when the book is thin, and 0.87 times when it is thick.
- **The catch:** we observe depth at only two distances (1 and 2 bp). 20 BTC fits within 2 bp in 26% of thin-book seconds, 59% of
  middle and 90% of thick ones.† A test on the seconds where it fits would judge thin books by their deepest quarter.
- **Simplest test:** bounds on the cost of a 20 BTC sweep against the simulator's extrapolation, by depth third. The 20 visible
  levels are used exactly. Only volume beyond them is bounded (all of it at the near or at the far edge of its band).
- **Primary statistic:** the upper end of the bound on the mean undercharge in **thick** books, where an agent could profit, in
  the seconds where the order fits.
- **Decision:** upper end below 0.25 bp: stop, for those seconds only. Lower end above 0.25 bp: outside the validity range.
  Otherwise: not decidable with our data. Thick seconds where it does not fit (10%) are outside the validity range in any case.
- **The remedy, if needed, is directly observed depth,** not a better extrapolation: fetching the 500-level archives again for the
  training days (about 0.5 GB a day, processed one at a time; 49 GB of disk is free). Each download needs the user's permission.
- **If M4 is dropped,** sweeps beyond the visible book are declared outside the validity range.
- Thin books and 50 BTC sweeps cannot be validated with what we hold.

### M5. Cross-exchange: matched responses (X2, X3, then X1)
- **Known:** on Bybit, flows and bursts need different amplitudes. On Hyperliquid we have parent orders but no burst
  responses, so the two venues have never been compared like for like.
- **Constraint:** V1 and the open Hyperliquid months do not overlap in time. A difference between them could be the venue or
  the period. After A5-C has been scored, two overlaps open: V2 with Hyperliquid April–August, and V1 with the reserved
  Hyperliquid window (35 evaluation days).
- **So M5 waits for A5-C.** Then, on common days: depth within 1 and 2 bp (X2), bursts defined the same way and matched on
  size, participation and state (X3), and price lead–lag (X1). X1 also removes market-wide moves from M2.
- **Primary statistic:** ratio of the burst response at 60 s on matched cells, in σ units, Hyperliquid over Bybit.
- **Precision check:** on April–May alone. If the interval of the Hyperliquid response is wider than ± 50% of it: stop.
- **Decision:** a constant ratio means venue scale. A ratio that changes with state means E3's state terms do not transfer.
  Neither can change 0.364.

### M6. Depletion and refill
- **Known:** the model refills with a half-life of 0.3 s. Real books stay thin after large bursts (0.65 of the earlier depth
  after 5 s) and overshoot after small ones. A single half-life cannot do both.
- **Relevance first, with orders that can feel it.** D2's schedules cannot: the sweep is one step, TWAP's slices are 30 s apart,
  and CONST3 and R4 barely take. An agent that can act every 100 ms might.
- **Step 1:** sweeps of 20 and 50 BTC cut into 5 and 10 pieces, 0.5, 1, 2 and 5 s apart, plus D2's schedules, in E2 with
  half-lives of 0.3, 2 and 10 s. **Primary statistic:** the largest change in mean cost over the sliced sweeps.
- **Safeguards:** the pieces are 2 to 10 BTC, often more than the visible side holds, so the run could measure the extrapolation
  instead of refill. Unfilled volume per piece is logged, and so is the simulator's rule that never empties a whole side. A
  cell where more than 5% of the order reaches the end sweep, or where that rule acts, is reported as not interpretable.
  Intervals are Holm-adjusted over the cells.
- **Decision:** below 0.10 bp in every interpretable cell: stop. Otherwise: step 2, and until then no Part B
  claim may rest on repeated taking within seconds.
- **Step 2, only if relevant:** on V1 snapshots and trades, separate (a) the depth consumed by the burst, (b) depth consumed
  by later trades on the same side, and (c) net new orders. Compare with matched calm moments, since depth returns to
  normal anyway. Order-level adds and cancels are not observable in our data.

### M7. Are our passive fills realistic? (added; outstanding since the impact audit)
- **Why:** CONST3 and R4 execute 93–100% passively, so their results rest on the passive-fill model. Pillar 1 compared it with
  another engine on the same data, not with the market. No impact member can detect passive fills that arrive too fast.
- **Known:** one simulator rule (a resting order that the book crosses also fills against the standing size) moves TWAP's maker
  share from 0.75 to 0.92 at 5–10% participation. Such fills are not on the historical trade tape.
- **Step 1, from M3's logged fills, in E0 (5 / 20 / 50 BTC):**
  - our passive volume from the tape, as a share of the opposite trade flow at our price or better while we rest;
  - passive volume from crossing, as a share of all passive volume;
  - the queue ahead when the order is placed, and the time to fill.
- **Step 2, a bracket:** the same runs with all passive volume (tape and crossing) capped at 50% and 25% of that opposite flow, in
  the harness only. These are stress values, not estimates. **Primary statistic:** the largest change in mean cost of TWAP,
  CONST3 and R4 at the 50% cap. The sweep is not affected by the cap, so this is also the change in the gap to it.
- **Decision:** below 0.10 bp: **the volume of** passive fills is not a binding assumption at these sizes. Queue position, speed
  and adverse selection are not tested by it. Otherwise the cap becomes a reporting bracket for every Part B claim, and the
  size at which it starts to bind is stated as a validity limit.
- **Impact charged to passive fills:** E2 raises CONST3's cost by 1.7 bp at 5 BTC because it counts passive fills like aggressive
  ones. Our impact evidence is about aggressive flow: Pillar 2 measures only that, and 92% of λ's weight comes from orders
  with a taker share of 0.8 or more. The audit puts an upper bound of about 0.2 to 0.25 bp on the effect of a resting
  order (§2.6). E2T is already in Part B's ensemble. It is added to these runs so that D2's rankings can be read under
  it. That the costs will differ is already known.
- **Limit:** we hold no record of orders that did not fill. M7 gives bounds, not a validation.

## 5. Track: simulator readiness for Part B

These are checks and engineering corrections. They need approval before they touch `src/` (§7).

### 5.1 Observation consistency
- **O2's result** (worst case over 2 windows and 2 probes, E2 and E3; normalised units):

| Feature | Largest share of steps off by more than 0.1 | Lasts after a fill (median) |
|---|---|---|
| 60-s volatility | 91% | 60 s |
| Taker buy / sell ratio (1 min) | 50% | 60 s |
| 5-s return | 19% | 2–7 s |
| 5-s trade flow | 8% | 5 s |
| 1-s return | 5% | 1–2 s |
| Level sizes, imbalance, microprice | about 1%, but large spikes | up to 1.4 s |
| Spread | none (clipped by the env) | — |

- **The exemption threshold can no longer be set blind.** The addenda said to fix it before O2 was seen, and O2 has now been
  read. **Proposal: no exemptions.** The features that follow the impacted book or our own trades are indices 2–9, 12,
  19–38 and 40. The cancel / add ratios (10, 11) and funding (39) stay historical, as the addenda say.
- **Acceptance tests:** with no impact, every book feature equals today's vector bit for bit. With impact, the new features
  equal O2's counterfactual vector. Changing the future never changes the present observation.

### 5.2 Executable liquidity
M7 decides for passive orders, M4 and M6 for aggressive ones. Their validity limits (order size, pace of taking, book state) are
written into Part B's protocol.

### 5.3 Normalisation
Constants from calibration days only; no future data; share of steps at the clip bounds with and without impact (O2 saw the
1-s return reach its bound of 10).

### 5.4 Own flow and impact accounting
- Which of our fills count as impact (M7); our trades in the tape features but never counted as other traders' flow.
- No double counting: with our orders removed, the episode equals the historical replay exactly.
- The booked impact equals the formula to 1e-9 bp in every member (the D2 check, made a permanent test).

### 5.5 Arbitrage and exploitation
- **What E2 rewards:** by construction its impact charge depends only on the total quantity, not on the schedule. So E2 gives
  **no impact reason to trade slowly**. Any gain from patience comes from fees, spread and depth. This must be stated in
  every Part B claim about patience.
- **Round trips:** one episode trades in one direction, and impact resets between episodes. A classical round trip cannot be
  executed in the env. The check of 5.32 is therefore made on the formulas, with a stated rule for signed quantity. A square-root
  permanent impact is expected to be a problem case. **Decision:** the result is documented. It blocks training only if
  Part B lets an agent trade both ways or carry impact across episodes.
- **The realistic risk is within one order.** Scripted exploiters that know the simulator's hidden state:
  - trade more when E3's state multiplier is low;
  - take, then wait for the temporary impact to fade onto a resting order (M3);
  - pace sweeps to the refill half-life (M6);
  - sweep when the thick-book extrapolation is too cheap (M4).
- **Measured** as the gain over the same strategy without that knowledge, buy and sell averaged in each window so that market
  drift cancels to first order.
- **A gain alone is not a fault.** Trading when impact is low is legitimate if the state effect is real. The rule is:

| Gain of 0.10 bp or more, and | Then |
|---|---|
| The mechanism has no support, or M3, M4 or M6 marks it as outside the validity range or as a label | Blocks final training until it is removed, randomised or bracketed, with the user's approval |
| The mechanism has support | Allowed. Reported per ensemble member |

- **"Support"** means a stored V1 result, named in the report, in which the effect has the mechanism's sign with a 95% interval
  excluding 0 on both R-raw and R-ctl. If both rows apply, the blocking row wins.
- The exploiters are rerun on the trained agent. A gain that exists in one ensemble member only cannot be claimed.

## 6. Sequence and compute

| Step | Work | Type | Depends on | Compute (CPU only) |
|---|---|---|---|---|
| 1 | A5-C code, known-answer tests, review | Confirmation code | C1–C7 | Minutes |
| 2 | One logged job on D2's windows: M3, M7 step 1, M6 step 1, E2T | Diagnostic | — | 2 to 4 h on 10 workers, 5-minute cells only |
| 3 | M2, with M1 from the same extraction | Diagnostic | — | Under 1 h |
| 4 | M0 | Diagnostic | — | 1 h, up to 4 h |
| 5 | **A5-C opened and scored** | Confirmation | 1, user | 10 min to 1 h |
| 6 | M7 step 2; M4 | Diagnostic | 2 | Under 2 h |
| 7 | M5, then M2's market-wide check | Diagnostic, optional | 5 | Under 1 h |
| 8 | M6 step 2 | Diagnostic | Only if step 2 shows relevance | Minutes |
| 9 | Observation and accounting corrections, exploiters | Engineering | 2, 6, user | Under 2 h |

- Runtimes are scaled from A4's log and are estimates. Each smoke run measures them first.
- Steps 1 to 4 are independent of each other. A5-C does not wait for the diagnostics, and they cannot change it.
- Ten workers leave cores for YOLO. It is paused only if a job needs all 16, and restarted after.
- **If only the shortest path to Part B is wanted:** A5-C, M3, M7, M6 step 1 and §5. M1 and M5 can be dropped without
  changing a conclusion. Dropping M4 puts sweeps beyond the visible book outside the validity range.

## 7. Types of work, gates and stopping rules

| Type | Touches | Gate before it runs |
|---|---|---|
| Diagnostic script | `scripts/sim/` only | Protocol approved; independent code review; smoke run on calibration data |
| Confirmation code | `scripts/sim/`, behind a flag | The same, plus known-answer tests and a tag. **Opening the data needs its own approval** |
| Engineering correction | `src/envs/` observations and accounting | The user approves the specification. Acceptance tests pass. With the option off, results stay identical bit for bit |
| **Simulator change** (impact, refill, depth) | `src/envs/` mechanics | A written proposal, see below |

**A simulator change may be proposed only if all five hold:**
1. A diagnostic showed the weakness on **prices or fills**, and the simpler explanations were tested. A strategy's result is
   never the reason.
2. It matters economically: 0.25 bp in a price response or 0.10 bp in a cost.
3. Our data identify its parameters, without sealed data.
4. It acts only on our own orders and never adds a reaction that the replay already contains.
5. Untouched validation data has been reserved and approved for it (§2).

**Number of changes:** 5.25 allows "at most one or two" substantive changes in A5, and `docs/plan.md` one improvement round. This
protocol keeps both limits. The amplitude is the first change, so **at most one more** can follow.

**Stopping:**
- Each diagnostic runs once. A second round needs the user's approval.
- If no diagnostic reaches "propose", A5 ends with the amplitude verdict and the documented limits. That is a valid result.
- Part B training does not start until A5-C is scored, §5 has passed, and the user approves.

## 8. Deliverables
- `docs/a5c_confirmation.md`: code, known-answer tests, then verdict and labels.
- `docs/a5d_diagnostics.md`: one section per diagnostic, with its outcome row and what it does not show.
- `docs/part_b_readiness.md`: checklist with pass / fail and evidence.
- Result files in `results/sim/a5_*.json`; new findings from F-70 on; decisions in `docs/decisions.md`.

## 9. Where this protocol differs from the direction

| The direction | Here | Why |
|---|---|---|
| TWAP reconstruction first | Late trajectory first; reconstruction runs beside it | TWAPs test merging only, and the result cannot change the existing λ |
| E3 ablations, and R4 against CONST3, as separate tasks | One experiment (M3) | The code and the saved runs point to the same cause |
| R4 against CONST3 as a question of its own | Reported as a consequence | Hard rule 3: a ranking may not drive the simulator |
| Deep book fourth | Lower | At most 1.6% of scheduled volume goes there |
| X2–X3 as part of the diagnostics | After A5-C, optional | Before that, venue and period cannot be separated |
| Refill as a study of mechanisms | Relevance test first | It acts only on repeated taking within seconds |
| — | M7 added: passive fills | Outstanding since the audit, and the strategies that matter are 93–100% passive |
| Observation features: exemptions by threshold | No exemptions | O2 has been read, so the threshold can no longer be blind |
| Dynamic arbitrage checks | Kept, plus exploitation inside one order | A round trip cannot be executed in the env |
| Literal Bybit reading | Adopted, with six more choices to settle first (§3.2) | 5.37 leaves them open |

**Still missing:** the points of the attached independent review, its numbers and its plan. They will be checked against the
repository, and this section extended, when the file arrives.

## 10. Decisions for the user
1. Approve or change this protocol. Steps 2 to 4 can then start. That approval opens nothing sealed.
2. Settle C1–C7 (§3.2). Step 1 can then start. Recommended: as listed there.
3. Reserve the data from 2026-09-01 for one future validation (§2, option A)? Recommended.
4. Accept "no exemptions" for observation features (§5.1)? Recommended.
5. Keep M1, M4 and M5, or drop them (§6)? Recommended: keep M1 (it costs almost nothing), decide on M4 and M5 after A5-C.
6. Later, separately: opening V2 and the reserved Hyperliquid window.
