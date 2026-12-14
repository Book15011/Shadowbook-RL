# A5-C results: the frozen amplitude confirmation

- **Run:** once, 2026-12-14, on commit 6faea29 (tag `a5c-freeze-v1`). No stage stopped or ran twice. The raw outputs were
  committed (3467dc8) before either result was read.
- **Rule:** prereg 5.37 with Amendment 7 (choices C1–C7). Tables: `docs/a5c_tables.md`. Raw: `results/sim/a5c_*`.
- **Question:** do sealed data confirm E2 × 0.364 as the central impact amplitude, instead of E2 at full size?

## 1. Verdict: not confirmed

| Test | Result | Needed | Passed |
|---|---|---|---|
| Bybit V2 (84 days, March–August 2026): bursts after 300 s | 0 slope weaknesses in 32 powered buckets, on R-raw and on R-ctl | 0 | yes |
| Hyperliquid reserved (106 days, 16 December 2025 – 31 March 2026) | λ = 0.304 [−0.094, 0.695] | upper end below 0.682 | **no** |

- Both tests had to pass. **E2 × 0.364 does not become the central amplitude candidate. The expanded ensemble is kept**, and
  nothing in the simulator changes.
- λ is the share of E2's predicted cost that the realised costs support. 1 means E2 is right; 0 means no size-related cost.
- The Bybit test was informative: E2 at full size fails it (21 buckets on R-raw, 20 on R-ctl, of 51 with power).

## 2. How to read the Hyperliquid miss

- **It is narrow.** The upper end is 0.695 and the limit 0.682. The limit is used unrounded (0.68188); with 0.682 the test fails too.
- **It depends on the interval method.** The frozen rule takes the largest of three upper ends:

| Method | Upper end | Below 0.682 |
|---|---|---|
| Two-way jackknife | 0.695 | no |
| Bootstrap over days | 0.680 | yes |
| Bootstrap over trader clusters | 0.678 | yes |

- The largest value was chosen in advance because it is the cautious one. It is not changed after the fact: the test is failed.
- **A failure was likely even if the candidate is right.** The protocol put the chance of passing at about 1 in 5 to 1 in 2 in
  that case. So this failure is weak evidence against 0.364. The interval contains 0.364.
- **E2 at full size does not fit either.** The interval excludes 1. With master-day weighting it does as well (0.325
  [−0.164, 0.805]), so under 5.37's wording the rejection of λ ≥ 1 is robust to window-invariant weighting. In June–August it was
  not (upper end 1.008).
- **The interval also contains 0.** These data do not show a size-related cost that differs from zero.

| Window | λ | Interval | Metaorders |
|---|---|---|---|
| April–May 2026 (calibration) | −0.125 | [−0.61, 0.36] | 5,944 |
| June–August 2026 | 0.310 | [−0.224, 0.877] | 6,937 |
| Reserved, December–March | 0.304 | [−0.094, 0.695] | 7,587 |

The windows were not pooled. No pooled test was registered.

## 3. How to read the Bybit pass

| Set | Model | Powered buckets (of 66) | Slope weaknesses R-raw / R-ctl | Bias weaknesses R-raw / R-ctl |
|---|---|---|---|---|
| V1 (seen) | E2 | 49 | 25 / 24 | 27 / 33 |
| V1 (seen) | E2 × 0.364 | 36 | 0 / 0 | 12 / 5 |
| **V2 (sealed)** | E2 | 51 | 21 / 20 | 29 / 36 |
| **V2 (sealed)** | E2 × 0.364 | 32 | 0 / 0 | 7 / 0 |

- **The V1 finding repeats on new data:** E2 over-predicts large bursts, by a factor of 2.6 to 2.8 in the two largest size buckets
  (R-ctl). In the largest, 2.78 bp were realised; E2 predicts 7.89 and E2 × 0.364 predicts 2.87.
- **The pass is partly cheap.** A smaller model is tested in fewer buckets. 19 buckets with power for E2 have none for the
  candidate, the two largest size buckets among them. In those two the candidate's slopes are close to 1 (1.14 and 0.97 on
  R-ctl), but that is not a test.
- **The known price is confirmed too.** For 5-minute aggregate flow, 5.76 bp were realised (R-raw) and E2 × 0.364 predicts 2.67; E2
  predicts 7.34. Neither amplitude fits both bursts and aggregate flow.

## 4. Deviations, logged

- **Account mapping (C3): 69.5% of taker volume has a mapped account; the target is 90%** (June–August: 91.6%). Accounts that traded
  only in December–March are not in the frozen mapping. An account without a mapping counts as a trader of its own, and unlisted market makers
  and vaults cannot be excluded. The sample has 601 metaorders with mostly passive execution against 110 in June–August. We did
  not check whether unlisted market makers explain that. They carry almost no weight in λ. The effect of the gap on λ is unknown.
- **Book snapshots (5.13):** 2025-12-15 has 1,376 of the required 1,430. It is the history day and is not scored.
- **Everything else passed:** all structural checks, the blind gate (508 effective clusters, 510 traders) and the reliability rule.

## 5. What must not be concluded

- **Not "0.364 is wrong".** The test asked whether the data show that it beats E2. They do not show it at the required level.
- **Not "use 0.429".** This sensitivity would have met its own, higher limit (0.695 against 0.715) and has no slope weakness on V2.
  It was registered as a sensitivity that cannot change the verdict. Choosing it now would be choosing after seeing the result.
- **No new confirmation is possible on these data.** Bybit V2 and the reserved Hyperliquid window are now used. Another amplitude
  needs other unseen data.

## 6. Checks

- All known-answer tests passed on the frozen commit (Amendment 7).
- After the run, both tests were recomputed with the reviewer's separate code. Bybit: the same powered buckets and weaknesses, slopes
  equal to rounding. Hyperliquid: the same λ and the same jackknife upper end (0.695); p-values of 0.048 to 0.054 at the stored
  bootstrap bounds, where 0.050 is expected.

## 7. Status

- A5-C is complete. M0–M7 and the data options stay on hold until the user's next message.
- The order-level data of December 2025 (Zenodo) stay sealed. Their use needs separate approval.
