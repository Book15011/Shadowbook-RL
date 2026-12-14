# Decisions log

Newest last. Each entry gives the date, the decision, the reason and its source. Earlier decisions (T1–T20) are
recorded in `docs/REVIEW_PLAN.md` and `docs/REVIEW_LOG.md`; the ones Part A depends on are repeated here.

## 2026-12-07 · E2 integrated impact charging (T19)

- **Decision:** charge impact by integrating the square-root law over each step's fills (`impact.charge:
  "integrated"`). This is opt-in, and the default `"shift"` reproduces earlier results.
- **Reason:** T17's step-pricing artefact (findings F-01).
- **Source:** the user's approval of E2 first (T18 follow-up); commit d3c2a4f.

## 2026-12-08 · Step 2 options built as opt-in candidates (T20)

- **Decision:** causal σ_D / V_D, E3 (state multiplier + transient share), participation variants P-weak /
  P-strong, historical-coordinate depletion, `sweep_beyond`, `fixed_qty_btc`. All opt-in.
- **Reason:** the user's Step 2 approval.
- **Source:** commit fe182dc, IA §6.

## 2026-12-08 · Direction change: Part A (simulator) active, Part B (agent) paused

- **Decision:**
  - work on a validated simulator first (Part A, branch `sim-v1`);
  - pause the agent work (Part B), preserved on `feat/t7-learn` and the tag `archive/agent-phase1`.
- **Reason:** results are only credible if the evaluator is independent of the bot. T17 showed that a simulator
  artefact can favour a strategy. A validated simulator is also a research contribution on its own.
- **Source:** the user's direction-change instructions (A0).

## 2026-12-08 · E2 is the controlled baseline

- **Decision:** E2 (integrated I1, causal σ / V) is the controlled baseline in Part A's model bake-off.
- **Reason:** it removes the T17 artefact and the same-day σ / V leak.
- **Not a correctness claim.** The bake-off (`docs/plan.md`) compares it with E0, E3, P-weak, P-strong, a published
  square-root model, the Almgren 2005 form and a naive empirical baseline.
- **Source:** the user's T20 instructions and the direction change.

## 2026-12-08 · The 5 min vs 30 min benchmark is deferred to Part B, B1

- **Decision:** the choice between 5 min / about 8 BTC and 30 min / 20 BTC is made in Part B, B1, by headroom and
  detectability.
- **Reason:** it is a question about the agent, not the simulator. The T20 analysis (IA §6.6) is archived for B1.
- **Source:** the direction change.

## 2026-12-08 · No live trading

- **Decision:** the project does no live trading. This is stated as a limitation.
- **Consequence:** fill-probability and markout scores on our own orders have no ground truth, unless Hyperliquid
  order-level data provides it.
- **Source:** the direction change (hard rules).

## 2026-12-08 · FIT-b is contaminated

- **Decision:** FIT-b (2025-05-01..05-31) is no longer an out-of-sample period for any final claim.
- **Reason:** it was used for feature selection in T20 (the multiplier's sign check) and as the check set in T9,
  T18 and earlier steps (F-18). Simulator validation needs a separate, untouched period, which A1 chooses.
- **Source:** the direction change; IA §6.1.

## 2026-12-08 · Val, test and the reserved tune confirmation stay untouched

- **Decision:** no Part A work uses val (2025-07-16..08-02), test, or the one remaining tune confirmation.
- **Note:** val was already used in earlier phases (F-24). Test has never been used.
- **Source:** the direction change (hard rules); standing constraint since T7.

## 2026-12-08 · Previous CLAUDE.md kept as `docs/standing_rules.md`

- **Decision:** CLAUDE.md becomes the short Part A entry point the user specified. The previous CLAUDE.md
  (10 workflow rules from the multi-track era) moves verbatim to `docs/standing_rules.md`, and CLAUDE.md points
  to it.
- **Reason:** keep CLAUDE.md short without dropping rules that still apply (fresh `git status` before commits,
  checkpoint safety, stop on judgement calls, plain negative results).
- **Source:** A0 execution. Flagged to the user in the A0 report.

## 2026-12-08 · A1 pre-registration drafted (v0.1), decisions pending

- **What:** `docs/sim_validation_prereg.md` proposes:
  - the validation periods: V1 = untouched 2024 train days 2024-04-22..09-29 (102 days) for A4; V2 = 2024-10-01..12-30
    (60 days), reserved for the A5 confirmation;
  - excluding the 2024 days sampled by T4 / T5;
  - frozen T20 parameters;
  - proposed thresholds, Holm within families, and Pillar 1 on FIT-a.
- **Reason:** 2024 is the only data that no impact fitting or analysis has touched. Val, test and tune are off
  limits, and FIT-b is contaminated.
- **Status:** awaiting the user's decisions D1–D6. Nothing has been run.

## 2026-12-08 · A1 v0.2 after the user's comments (still a draft)

- **User decisions:**
  - validate forward in time, on post-calibration data;
  - keep 2024 only as an optional cross-regime check;
  - keep the fitted parameters frozen;
  - preserve val, test and tune for the agent project;
  - compare published models with original **and** recalibrated parameters, and separate the calibration,
    structure and state-information effects;
  - require statistical and economic significance for a weakness;
  - score interval width;
  - make empirical claims on independent data only;
  - keep Hyperliquid as a priority;
  - complete F1 before any experiment.
- **Proposals in v0.2:**
  - V1 = 13 eight-day blocks (91 evaluation days) from 2025-08-21..2026-02-28;
  - V2 = 12 blocks (84 evaluation days) from 2026-03-01..08-31, reserved for A5;
  - 2026-09-01 onward untouched;
  - blocks stratified by archive size only, seed 20261208, plus the most active block;
  - sample sizes from the power analysis (F-26).
- **Pending:** approval of D1–D7, including the downloads (about 38.8 GB of archives, deleted after processing).

## 2026-12-08 · A1 downloads (D7 approved: "Approve pilot and full")

- **Order book:**
  - downloaded directly from the Bybit archive on the server, 8 parallel connections;
  - processed with `scripts/sim/ob_process.py` (identical to the old pipeline, F-29) into a numeric top-20 file
    plus 1 s depth bands;
  - raw zips deleted, each zip's md5 logged.
- **Trades:**
  - the user's `bybit-btcusdt-trades-packed` workflow. I added the day list `days_simval_a1.txt` (200 days) to
    that repo, which is its normal way of taking input, and dispatched run 48028256270;
  - pulled with `gh release download` and checked against its md5 manifest.
- **Liquidations:** CryptoHFTData hourly files, rate-limited, with a generic client name.
- **Storage:** `data/raw_simval_bybit/` in the main checkout (gitignored), symlinked from the worktree, separate
  from the agent's data.
- **Why not process on GitHub runners:** the GitHub pull is faster in bulk (F-30). But the direct route with 8
  connections was already limited by processing time, not by download speed. Moving the processing would have
  meant a new workflow and code in the packing repo.
- **Equivalence check:** used one FIT-a day (2025-02-04), downloaded again. Nothing was fitted.
- **User decision:** use the partial history day 2025-08-21 (90.6% of the order-book day; the trade file is
  complete) for σ_D / V_D. V1 keeps 91 evaluation days (Amendment 1, item 3).

## 2026-12-08 · Amendment 2 (the user's clarifications before F1 / F2)

- **The user approved** proceeding to F1 and F2 after the clarifications, and asked for A3 to start in parallel and
  for `sim-v1` to be pushed after every commit. The message was relayed from the parent session.
- **Decisions:**
  - E0 is a baseline only; its relative condition uses E2's predicted mean;
  - Pillar 2 quantities are sign-aligned;
  - expected inconclusive shares are pre-registered;
  - pooled metrics are added (all-bucket bias, size trend, random-effects pooling), with day-bootstrap uncertainty;
  - V1-all is primary and V1-random (without the stress block) is reported alongside;
  - coverage is reported by period, block, stratum and quarter.
- **Correction:** F-26's 5-minute "not detectable" came from unaligned residuals against the 0.25 bps floor. That is
  superseded for the decision rule (Amendment 2.3).
- **Unchanged:** no new impact mechanisms. A4 first establishes where E2 / E3 agree or disagree with published
  models and observed behaviour, and where the evidence is conclusive.

## 2026-12-08 · F1 v1.0 (published baselines frozen)

- **SQ-pub:** Donier & Bonart (2015) is chosen. It is the only published metaorder square-root law for Bitcoin
  (Y = 0.9). It shares E2's normalisation (daily realised σ_D, daily V_D).
  - Zarinelli et al.'s Y is not usable as a baseline, because it is normalised by the daily high–low range.
  - The Talos TMI publishes no parameters.
- **AL-pub:** Almgren et al. (2005) as published (γ, η, exponents 1 and 3/5, liquidity factor (Θ/V)^{1/4}).
  - **Θ for a perpetual contract is an adaptation:** 21M BTC maximum supply, a constant, with a sensitivity
    analysis without the factor.
  - Pillar 2 compares only its permanent (mid) component.
- **Albers et al. (2025):** not accessed (paywall; the repository copy returns HTTP 403 to automated fetches). The
  user may supply the PDF; otherwise that Pillar 4 comparison is dropped and reported.
- **Method:** all values were checked against PDF text extracted locally (Almgren preprint; the arXiv PDFs), with
  page references.

## 2026-12-08 · A3 Hyperliquid feasibility: conditional go (`docs/a3_feasibility.md`)

- **Result:**
  - Free address-level BTC fills exist from 2025-07-28 (Hydromancer Reservoir, the source Barone & Lillo used;
    the fallback is Hyperliquid `node_fills_by_block`).
  - Both are AWS requester-pays buckets: an AWS account is needed, and egress is paid by the requester.
  - Barone & Lillo (arXiv:2606.15715, v2 2026-11-30) document the reconstruction (30-min gap, ≥ 10 children,
    < 24 h, native TWAP fills removed). **No public code was found**, contrary to the plan's assumption.
- **Conditions for "go"** (the user's decision):
  - an AWS account (the user's to create);
  - download approval with size and cost: upper estimate about 208 GB, about $24 egress, for 2026-04-01..11-30,
    which does not overlap the paper's sample;
  - a counting-only pilot of BTC metaorders;
  - then the Pillar 3 amendment before any outcome is read.
- **Contamination log:** the A3 research agent saw headline impact numbers from Barone & Lillo in a web-search
  summary. It did not record or use them. The main session has not seen them. The F1 addendum for that paper is
  transcribed directly from the paper and marked with this note.
- **Process:** A3 ran as a background research agent in parallel with F1, as the user asked. It made one small
  sample download (a 7.4 MB Tardis free daily file, row counts and header only) and created no accounts.

## 2026-12-09 · Pillar 3 data: Hugging Face mirror (no AWS); pilot done

- **User decision:** the validation period for Pillar 3 is restricted to 2026-04..08. Sep–Dec 2026 stays untouched.
  The source is the free Hugging Face mirror of Hydromancer Reservoir; SQD is a fallback and cross-check only.
- **Verified:**
  - all 153 days of Apr–Aug are present (fills, books);
  - a one-week BTC-only pilot works (26.9 MB per day kept);
  - one hour matches SQD exactly;
  - hidden metaorder counts in the pilot are 13,214 per week (children = orders) or 64,703 (children = fills),
    with a 30-minute gap (`docs/a3_feasibility.md`, addendum).
- **Tools:** a separate venv `~/test/hlenv` (duckdb 1.5.6, huggingface_hub 2.6.0, pandas), so the project venv is
  untouched. Data is in `data/hl_btc/` (gitignored, symlinked from the main checkout).
- **Not yet decided** (the Pillar 3 amendment):
  - the child definition (orders vs fills);
  - master-account mapping;
  - the calibration / holdout split within Apr–Aug, and the holdout length from calibration-only power;
  - the download of the remaining Apr–Aug days (about 4.1 GB stored).

### 2026-12-09 — A3: Apr–Aug 2026 BTC download done (user: "Yes, download all")

- **Run:** `hl_fetch_btc.py 2026-04-01 2026-08-31`, resumable; the 7 pilot days were skipped. Exit 0, no errors.
- **Stored:** 153 days of fills (3.2 GB) and books (51 MB) in `data/hl_btc/` (gitignored). Nothing after 2026-08-31.
- **Integrity** (`scripts/sim/hl_integrity.py`, counts and timestamps only, no prices or costs;
  `results/sim/hl_integrity.json`):
  - no missing days;
  - on every day, crossed rows = half the rows, crossed trade_ids are unique, and every row lies inside its UTC day;
  - 61,612,834 trades in total (per day: min 96,095, median 364,588, max 1,209,646);
  - the largest gap between trades is 229 s (2026-08-15);
  - books have 1440 one-minute snapshots per day, with at least 20 levels a side and no empty side, except
    2026-04-25 and 2026-05-23, which miss one snapshot each (largest gap 125 s and 133 s). Kept; noted only.
- **No impact values computed.** The Pillar 3 amendment (child definition, master accounts, split, power) comes
  before any outcome is read.


### 2026-12-09 — A3: data checks for the Pillar 3 amendment (points 1–5 of the user's review)

- **Trade pairing** (`scripts/sim/hl_checks2.py`, `results/sim/hl_checks2.json`): all 61,612,834 trade_ids have
  exactly two rows: one crossed and one not, with the same price, size and timestamp, and opposite sides.
  There are 0 self-trades. (The earlier wording "trade IDs unique" meant unique among crossed rows.)
- **Gaps over 60 s:** 25 in Apr–Aug, all between 07:17 and 09:45 UTC, 21 of them on Saturdays; the longest is
  229 s. In every gap the BTC book was frozen (mid range 0.0 bps over all snapshots inside) while blocks were still
  produced. For the two longest gaps SQD shows 0 BTC fills and only 214 / 72 fills across all coins. Read as
  venue trading pauses, not missing data. The two days missing a book snapshot fall inside these pauses.
- **1-minute books:**
  - the spread is p50 0.15 / p99 0.42 bps;
  - 20 levels reach a median 2.9 bps (p5 2.37);
  - a trade-based mid (last buy and last sell within 10 s) exists at 97.3% of snapshots and differs from the book
    mid by p50 0.0 / p90 0.33 / p99 1.28 bps.
- **API probe** (`scripts/sim/hl_api_probe.py`, 12 addresses, about 15 requests):
  - `userRole` returns sub-account → master; 3 of the top 5 BTC makers are sub-accounts, and one master owns both a
    top maker and a top taker;
  - `twapHistory` returns the intended size, minutes, randomize flag and final status, capped at 2000 records per
    user.
- **Sizing:** 61,796 addresses have at least 10 taker orders on some day; 2,560 BTC TWAP users placed 43,022
  TWAPs. Rate limits (userRole weight 60, 1200 per minute) make mapping every address infeasible (about 51 h).
  Proposed in the amendment: map by volume rank.
- No impact or cost values were computed.

### 2026-12-09 — Pillar 3: holdout (Jun–Aug 2026) information already examined, logged before the amendment

The user approved the methodology with refinements, the metadata API pull and F2 in parallel. The Pillar 3 split is
Apr–May calibration / Jun–Aug holdout. Before the amendment is frozen, everything the main session has seen from
Jun–Aug is listed here:
- **Per-day counts** (fetch log, `hl_integrity.json`): rows, addresses, crossed / TWAP / liquidation rows, first and
  last timestamps, book snapshot counts, the largest gap between trades. No prices.
- **Trading pauses** (`hl_checks2.json`): the 15 pauses over 60 s dated in Jun–Aug, with gap length, the trade
  price change across each pause (all within ±1.12 bps) and the book-mid change from the snapshot before to the one
  after (up to 10.47 bps on 2026-06-06 and −8.94 bps on 2026-06-27). These are the resumption price jumps.
- **Pooled Apr–Aug distributions:** spread, 20-level reach, and |trade-based mid − book mid| (§ "data checks"
  entry above). Pooled; not split by month.
- **Sizing:** counts of addresses and TWAPs, and the volume ranks of addresses (for choosing whom to map).
- **API pull:** the address list is ranked by Apr–Aug volume, metadata only.
- **Not seen:** no metaorder was reconstructed in Jun–Aug, and no metaorder cost, price path, drift or impact was
  computed on any Hyperliquid data. The pilot metaorder counts are from 2026-04-15..21 (calibration).
- **The A3 contamination log** (f80cac5) still applies: the A3 agent saw Barone & Lillo's headline impact numbers;
  the main session has not.

### 2026-12-09 — F2 frozen (Amendment 4); Pillar 3 arrival check; Barone & Lillo transcription; Pillar 3 draft

- **F2:** `results/sim/f2_frozen.json`, md5 9358a0152bdfc93cc42fc68540fb29d3 (prereg Amendment 4). Calibration data
  only. Two independent reviewers checked the code before the freeze; the confirmed findings were fixed
  (Amendment 4 lists them).
  - Two deviations from the prereg text, found before any V1 read:
    - the volatility tercile cuts (§8 quoted unweighted burst-event terciles);
    - the pressure control is now a partial effect.
- **Pillar 3 arrival price** (`scripts/sim/hl_arrival_check.py`, `results/sim/hl_arrival_check.json`):
  - Apr–May only, at 94,171 primary-cell metaorder starts (address-level) and 15,789 TWAP starts. No costs.
  - The last trade before the start is the most accurate trade-based estimate of the mid: |error| p50 / p90 / p99
    = 0.07 / 0.27 / 1.27 bps, available 100%.
  - The buy/sell mean: 0.00 / 0.70 / 1.87 bps, available 99.0%.
  - The 1-minute book mid is stale at starts: it is a median of 28.5 s old and differs from the trade-based price
    by p50 / p90 2.3 / 10.2 bps.
- **Barone & Lillo (2026), arXiv:2606.15715 v2:** transcribed by a separate agent.
  - Files: `docs/f1_addendum_barone_lillo_methods.md` (methods only),
    `docs/f1_addendum_barone_lillo_values.md` and `results/sim/f1_addendum_barone_lillo.json` (values).
  - **The main session has read only the methods file.** The values files were uploaded without being opened, and
    stay unread until the Pillar 3 calibration freeze (draft 5.12).
  - Their sample is 2025-07-28..2026-03-23, which does not overlap Apr–Aug 2026.
- **Pillar 3 amendment:** `docs/p3_amendment_draft.md` (DRAFT; not yet in the prereg).
  - **Open for the user:** the primary comparison as specified includes E2 vs SQ-cal under the amplitude-only
    variant. These are identical by construction: E2's integrated cost is (2/3) y σ_D √(Q/V_D) for any schedule.
    The draft proposes P-1 E3 vs SQ-cal, P-2 E3 vs NE and P-3 E2 vs NE, with E2 vs SQ-cal under the strict
    zero-refit variant as a secondary.
- **Metadata pull:** running (`data/hl_meta/progress.log`).

### 2026-12-09 (later) — Pillar 3 pre-freeze checks (calibration only)

- Arrival-price directional check: `scripts/sim/hl_arrival_bias.py` -> `results/sim/hl_arrival_bias.json`. D2 (last trade) has the smallest directional bias (max group +0.038 bp) and lowest RMSE; it stays primary.
- Liquidations: every liquidation fill in the mirror is a taker fill against the book; no backstop transfer is identifiable.
- Power analysis: `scripts/sim/p3_calib.py` -> `results/sim/p3_power.json` (Apr-May only; rules in the script before the run). P-1 powered; P-2/P-3 and 2-h decay not powered in any option; rule picks Option A. Noise-weighted loss proposed as primary.
- References verified (`docs/references.md`, `docs/references_check.md`). Tokyo shuffle paper transcribed methods-only (`docs/tse_shuffle_methods.md`); its values file `results/sim/tse_shuffle_values.json` is unread by the main session.
- Amendment 5 remains a DRAFT (`docs/p3_amendment_draft.md`) awaiting user review; nothing from Jun-Aug computed.

### 2026-12-09 (evening) — the user's Pillar 3 decisions; amendment v3 (not frozen)

- **Decisions (user):**
  - the HL April–May state reference for the primary tests (the Bybit reference only in V0);
  - P-1 is the sole primary test at full α; P-2 / P-3 are secondary with Holm over the two (Holm 1979),
    pre-registered as underpowered;
  - the noise-weighted loss is primary, as a calibration-stage amendment (NIST/SEMATECH WLS), with a variance floor
    fixed on April–May (the 5% quantile of b), weights identical across models, the Kish n_eff reported, and
    unweighted MAE / RMSE / bias also reported;
  - the last trade stays the arrival price; the threshold breach is deviation D-1; a frozen bias-corrected last
    trade (2 × 2 groups) is a sensitivity;
  - the amplitude discrepancy is diagnosed (taker share, pre-start drift, TWAPs against intended size; Perold 1988)
    before any recalibration;
  - representativeness against the Bybit benchmark on joint distributions (Zarinelli et al. 2015), with an
    institutional-regime stratum fixed before the holdout;
  - decay claims at 5–30 min only; 2 h with its power; 1 day dropped;
  - Option A is conditional on the final power analysis; the pre-set rule is applied mechanically;
  - the identity shuffle, Almgren comparisons and P-weak / P-strong are retained;
  - freeze conditions: amendment 5.31.
- **Done for these** (calibration data only; nothing from June onward was read):
  - `scripts/sim/hl_arrival_bias.py`: the 2 × 2 groups and the frozen corrections (`results/sim/hl_arrival_bias.json`).
  - `scripts/sim/p3_calib.py` v2: the testing structure, floored weights, Kish n_eff, unweighted metrics, exclusion
    sensitivities, amplitude diagnostics, the TWAP-intent shortfall, the institutional stratum and its power.
  - `scripts/sim/p3_bybit_benchmark.py`: the benchmark regime from the F2 FIT-a extracts.
  - The Donier & Bonart decay wording was softened in `docs/sim_validation_literature.md` (no frozen value changes),
    and in the amendment. Holm (1979), NIST/SEMATECH WLS and Perold (1988) were added to `docs/references.md`.
- **One addition beyond the user's text:** the slow-decay trigger (5.18, 5.25) moves from 2 h / 1 day to 5 / 30 min,
  to follow the new claim horizons. A proposed amplitude MMI of 0.25 decides whether the institutional stratum is
  powered for amplitude (5.28). Both are for the user to confirm.
- **Metadata pull:** it stopped at 18:23 on an `http.client.IncompleteRead` (6,404 / 6,614 roles). The retry now
  also catches truncated or malformed responses, and a restart backfills vault details missed by an interrupted
  run. Resumed at 19:36.

### 2026-12-09 (night) — independent review of the Pillar 3 code (before the final calibration run)

- **Reviewer:** a fresh agent, Apr–May only, sealed files not opened. It ran `p3_calib.py` on the complete mapping.
- **No result-changing bug.** Verified: weights, cross-fit, the two-way bootstrap, the A + B / K scaling, the z
  constants, the taker-share key, causality and data bounds, the holdout rule, Perold IS, the D2-bc inversion, and
  the comparability of the benchmark participation.
- **Fixed:**
  - TWAPs: `stopped` is now incomplete / failed; triggered TWAPs and first fills > 60 s after the announcement are
    excluded and counted; only records announced in April–May are read; unreadable or non-list files are counted;
    the TWAP section reports nothing until the `twapHistory` pull is complete.
  - Inputs (including the Bybit benchmark and the metadata files) are hashed at the start of the run; the run
    asserts that the mapping is complete.
  - Coordinated accounts (exact shared starts and ends across masters) are merged into one bootstrap cluster.
  - The new-structure check's August leg uses P-1 at α and P-2 / P-3 at Holm's α/2.
  - `hl_arrival_bias.py`: the pre-set rule now runs over the pre-set groups only. The frozen D2-bc corrections are
    computed in `p3_calib.py` on the analysis populations (master level, exclusions applied), with the pooled mean
    as the fallback when the 60-s flow is zero.
  - `hl_meta_pull.py`: a persistent failure is logged and stored as a sentinel instead of stopping the run;
    atomic writes; the weight budget is clamped.
  - Coverage is reported by two-sided volume too.
- **Open for the user:** the noise-weighted loss is sensitive to price jumps that b does not model (about 1% of
  metaorders carry half of Σ w y²; one master moves P-2's calibration mean from about −0.02 to −0.10). The
  amendment (5.9) gives the options: keep the squared loss with influence diagnostics, or a Huber loss on the
  standardised residual with c frozen on April–May. Its calibration power is in `p3_power.json`.

### 2026-12-09 (night) — final power analysis (complete mapping); Option A; confirmation data download

- **Mapping complete:** 6,614 roles plus 1,381 sub-accounts from the expansion; 91.7% of taker volume, 95.0% of
  two-sided volume (target ≥ 90% met; no deviation D-7).
- **Final power analysis** (`p3_calib.py` after the review fixes; Apr–May only): P-1 powered (MDE 0.017 for
  June–August against MMI 0.035); P-2 / P-3 not (0.31 at Holm's α/2); 2-h decay not (0.57). **The pre-set rule,
  applied mechanically, selects Option A.** The new-structure check also gives A. A does not depend on the open
  loss decision: under the Huber variant P-2 / P-3 MDE is 0.24, and the decay criterion fails under any loss.
- **Download (authorised by the user's rule: "only if the rule selects A"):** Hyperliquid BTC fills and books for
  2025-12-15..2026-03-31 (107 days, about 2.5 GB kept), with the same script as April–August, into
  `data/hl_btc_confirm/`. The fetch log records counts only. Nothing in it is read before an A5 candidate is
  confirmed.
- **Institutional stratum:** amplitude MDE 0.52 for June–August, above the proposed 0.25. Under that MMI,
  Pillar 3 cannot validate the amplitude for the simulator's regime; P-1 is powered inside the stratum.
- The TWAP-intent rows (5.27) and TWAP D2-bc corrections wait for the `twapHistory` pull to finish. The final
  `results/sim/p3_power.json` is written then. Up to the TWAP section the run is deterministic and reproduces the
  values above.

### 2026-12-09 (late night) — final calibration run; amendment v4 sent for the user's review

- **The metadata pull finished** with no failed item: `twapHistory` for all 2,560 TWAP accounts. 219 accounts hit
  the API's 2,000-record limit; 97 of them lose their April–May records, so those TWAPs have no intent (4,536
  TWAPs, 64 masters, reported as their own population).
- **The confirmation download finished:** 107 days of fills and books (2025-12-15..2026-03-31), in
  `data/hl_btc_confirm/`. Only file counts were checked; nothing in it has been read.
- **Final run** (`scripts/sim/p3_calib.py`, md5 8136a1f1…; `results/sim/p3_power.json`). Every value outside the
  TWAP section equals the check run exactly. The pre-set rule still selects A.
- **TWAP results:** completed 0.28 (SE 0.11), incomplete / failed 0.36 (SE 0.22), pooled 0.31 (SE 0.09). Survivorship
  does not explain the low amplitude. The TWAP D2-bc corrections are frozen in 5.17.
- **Clusters:** the three largest hold 16,413 metaorders (2 masters), 5,798 (1 master) and 4,112 (502 masters).
- **Amendment v4** (`docs/p3_amendment_draft.md`): freeze conditions 1–4 met. Sent to the user for review, with the
  open points: the primary loss, the amplitude MMI (0.25), and the slow-decay trigger at 5 / 30 min. **Not frozen.**
  No June–August outcome has been computed.
- **Process note:** the first launch of the final run was started twice by an ssh retry; both copies were killed
  before writing output, and the run was relaunched once through a `flock` single-instance launcher.

### 2026-12-10 — the user's pre-freeze review: checks C1–C7; amendment v5 sent for review (not frozen)

- **The user's review** ("Pillar 3: findings, decisions, and open questions before the freeze") confirmed the
  testing structure, the retained experiments, Option A, the provisional amplitude MMI (0.25), and no change to E2
  or E3. It asked for checks C1–C7 on April–May, each with a measurable rule, before the freeze.
- **Code:** `scripts/sim/p3_calib.py` v3 adds the section `prefreeze_checks` (C1–C6; C7 is an interpretation rule).
  It uses a separate random stream (seed 20261210), so every earlier value is unchanged. A new script,
  `scripts/sim/p3_amp_mmi_bp.py`, converts the amplitude MMI to bp for the benchmark orders (FIT-a only).
- **Independent review** (before the final run): no bug that changed an existing number, and no use of data at
  or after the June boundary. Fixed:
  - **C4's SE:** the first version bootstrapped the retention ratio directly, and gave SEs in the thousands. The
    SE now comes from the bootstrap of the linearised ratio (N_r − R D_r)/D, as in 5.18.
  - **Own vs external flow:** own flow was taker-only. The master's maker fills are now own flow (their own
    column), and every trade involving the master is removed from external flow (also in the Donier & Bonart
    subset).
  - **Day-shift baseline:** pairs that drew the same shift are dropped and the count rescaled. A same-second
    comparison was added, and the shares are now over all shared groups. A note says the baseline cannot separate
    coordination from a shared reaction.
  - **Stored rules text:** restored to exactly the previous text.
  - **Robustness:** a safety copy of the output is written before the new block; an assert checks that the maker
    trade ids are sorted; the design matrix is built on the subset; the zero-refit amplitudes are relabelled.
  - **Not changed:** the C1 literal 0.035 check is kept, labelled as literal; the TWAP announcement-time
    participation is negligible; TWAPs have no maker rows (0 of 2,935,820 fills), so their executed size is complete.
- **Reproducibility fix (D-11):** a rerun showed the market-maker count as 1,355 instead of 1,354. Parallel
  floating-point sums in DuckDB are not order-deterministic. The classification now sums sizes in exact integer
  units of 1e-5 BTC (sizes are DECIMAL(20,10), exact multiples). The exact count is 1,358: four masters lie exactly
  on the 0.70 or 0.10 boundary. None has a metaorder in any sample, so nothing else changed.
- **Second review** (the changes made after the first): one issue that changes numbers, fixed: a self-trade (two accounts of one master
  crossing) was removed twice from external flow. Each maker fill is now paired with its taker on trade_id, and
  only maker fills against another master are added back (self-trades are 0.05% of kept taker volume). It also
  noted that the A + B/K scaling is not informative for the small Donier & Bonart subset (its two-month variance
  exceeds the one-month average, so B is 0); that subset is descriptive and only its SE is cited. Everything else
  was confirmed: the linearisation, the column layout, the sign convention of external flow, the C2 baseline and
  effective clusters, the sorted-key reuse, the exact market-maker sums, and the rules text.
- **Final run** (`results/sim/p3_power.json`, script md5 c4867596…; `results/sim/p3_amp_mmi_bp.json`): compared key by key with the
  committed final run of 2026-12-09: every earlier value is identical except the market-maker count (D-11), the
  script hash and the timings. The amplitude-in-bp file equals the check run's byte for byte. The run was launched
  once through a `flock` launcher; an earlier copy, superseded by the self-trade fix, was stopped, and its
  partial output was overwritten.
- **Results and rules:** amendment 5.32. In short:
  - **C1:** no candidate loss meets all three criteria (all fail the 20% tail share), so the floored loss stays
    primary and is not tuned further. No mean-consistent loss can meet the tail criterion on this data.
  - **C1a (new challenge):** P-1's attainable effect is 0.0056 against an MDE of 0.017, about 15% power. Options
    (a)–(c) are in 5.32; (b) is recommended.
  - **C2:** the clusters are genuine, and counterparty shares are low. But three masters carry 73% of the weight
    (effective clusters 3.6). A leave-largest-cluster-out robustness requirement is proposed (D-10).
  - **C3:** NE has no bug; its MDE reflects noise. P-2 / P-3 stay secondary and underpowered.
  - **C4:** adjusted retention 0.96 / 0.91 against E3's 0.92 / 0.93; not powered for 0.15 (MDE 0.44 / 0.76). The
    frozen rule replaces the 5.18 trigger (D-9).
  - **C5:** the TWAP rule does not fire on April–May (comparable-target CI includes 0.5). The specification is
    frozen.
  - **C6:** with the refit every model beats E0; without it, models lose exactly when their amplitude is below 0.5.
  - **C7:** interpretation rule frozen in 5.22.
- **References:** `docs/references.md` renumbered (1–31), with new items checked against Crossref or arXiv on
  2026-12-10 (`docs/references_check.md`, section (d)). CPMP (2000) was added for reading non-inferiority and
  superiority from one CI. One DOI as first copied (from PubMed Central) did not resolve; Crossref's DOI is used.
- **Amendment v5** sent to the user for review. **Not frozen.** No June–August outcome has been computed, and the
  confirmation data have not been read.

### 2026-12-10 (evening) — the user's second review: Part A decisions, checks C1–C5, D1 / D2; amendment v6 sent (not frozen)

- **The user's review** ("Part A validation: decisions and open questions before the Pillar 3 freeze") revised the
  framing: Pillar 3 cannot discriminate structures or validate amplitude at our sizes; the weight concentration is
  a design problem; E3's decay is retained, not validated; "realism" means strategy backtesting more realistic than
  replay. Decisions: the estimand by a C1 rule; E2 (refit) vs E0 as primary, subject to power (C2); P-1 key
  secondary with a margin (C3); a × 0.33 stress member now (C4); a magnitude table (C5); D1 / D2 specified for A4;
  three memos; no simulator change before A4.
- **Code** (new; scratch-run on the server, then committed): `scripts/sim/p3_estimand.py` (C1–C3; two-way CV3
  jackknife and the wild cluster restricted bootstrap; ratio-form estimates), `scripts/sim/p3_estimand_sizes.py`,
  `scripts/sim/p3_magnitude.py` (C5, Bybit FIT-a). Inputs: the April–May primary table built by `p3_calib.py`
  (md5 in `inputs_md5`) and FIT-a only. No June–August outcome, no confirmation data.
- **Independent reviews of `p3_estimand.py`:** round 1 found a leave-out scale artifact under account-balancing, a
  jackknife leverage that followed counts, an ignored grid edge, an anti-conservative projection clamp, and
  ordering issues; all fixed (ratio form, edge widening, the production projection). Round 2 verified the ratio
  form to about 1e-15 and found no result-changing bug; its four minor points (infinite bounds, one-sided bounds,
  degenerate bootstrap CIs, labels) were fixed in v3. The reported CI was then changed to the outermost bounds
  (v4).
- **Independent review of the new code (evening):** E2, E3 and mechanical slippage in `p3_magnitude.py` reproduce the
  env's own `MarketImpact` and `_sweep_fills` to 1e-9. Fixed:
  - P-weak / P-strong were 4–21% low: the market tape M used a window-average rate. M is now the env's decayed tape
    at each child order;
  - σ_D / V_D were recomputed from the F2 extracts alone (78 days). They are now the env's frozen causal values
    (79 days; costs +0.3–0.7%). The same fix was applied to `p3_amp_mmi_bp.py` (v2): the MMI in bp is
    0.43 / 0.85 / 1.35 (was 0.42 / 0.85 / 1.34);
  - D2's tercile cuts are now F2's frozen 5-minute cuts (7.66 / 9.99 BTC), not cuts from the sampled buckets;
  - the bootstrap "degenerate" flag fired on noise. It now needs a half-width below 0.8 × z × the CV1 SE or a
    non-contiguous acceptance set (13 of 112 flagged, all genuine; none under (iii));
  - the amplitude SEs in `p3_estimand_sizes.py` were clustered by master. They now use the coordinated-account
    clusters, as `p3_estimand.py` does ((ii) two-way SE 0.46, was 0.36).
  A re-check by the same reviewer confirmed every fix and found no new bug. Every θ, CI, power and the C1 decision
  are unchanged; only the bp conversions and the flags moved.
- **Known, not changed:** `p3_bybit_benchmark.py` (5.28) also computes V_D from the extracts alone. It affects three
  of 79 days (2025-02-01 missing; 02-02 and 02-03 differ). Its output defines the institutional-stratum bounds, a
  definition frozen in 5.28 and accepted by the user, so it is not rerun.
- **Results and rules:** amendment 5.33–5.35. In short:
  - **C1:** (ii) and (iii) meet every reliability criterion, (i) does not (3.6 effective clusters), so the rule
    adopts account-balancing. (ii) shifts the population to tiny single-shot orders with a negative amplitude;
    (iii) matches the benchmark orders. **Recommended: (iii) primary, (i) secondary, (ii) descriptive. Open for the
    user.**
  - **C2:** power below 80% under every estimand (40% at best): descriptive only; no primary confirmatory claim
    for Pillar 3. June–August output: θ and the amplitude read against the ensemble amplitudes.
  - **C3:** m = 0.0625 S2 (0.43 / 0.85 / 1.35 bp), justified for strategy ranking, not for absolute cost. NI then
    superiority in a fixed sequence, equivalence from the same two-sided 95% CI (EMA draft 2025). The margin is
    9–10 × the attainable difference, so equivalence would not validate E3.
  - **C4:** E2×0.33 (Y = 0.4607) frozen as a stress member; Part B reported under the original and the expanded
    ensemble.
  - **C5:** the magnitude table and the Talos comparison; 0.85 / 0.25 = 3.4 bp confirmed; tercile cuts 7.7 /
    10.0 BTC frozen for D2.
  - **D1 / D2:** specified with rules, power (300 windows) and compute (about 6.4 h on 13 workers); run in A4.
  - **Memos:** Noble et al. (A5 / future only), Li et al. (not added to A4), ABIDES (Part B robustness only).
- **References:** new items 32–40 checked against Crossref, arXiv abstract pages, the PDFs or the publisher's page on
  2026-12-10 (`docs/references_check.md`, section (e)).
- **Amendment v6** sent to the user for approval. **Not frozen.** No June–August outcome has been computed, and the
  confirmation data have not been read.

### 2026-12-10 (night) — the user's third review: estimand (iii); amplitude transfer as the primary question; amendment v7 sent (not frozen)

- **User decisions:**
  - estimand (iii) accepted;
  - amplitude transfer provisionally the primary confirmatory question, with E2 (refit) vs E0 and P-1 secondary;
  - the institutional-stratum volume inconsistency fixed; no other metric tuning;
  - amplitude level the leading A5 candidate, but not selected before independent validation;
  - × 0.33 stays a stress scenario;
  - no simulator changes and no further broad research rounds; move to A4.
  The user asked the team to challenge the proposed tests and decision rules against the data before they are
  finalised.
- **Code:**
  - `p3_bybit_benchmark.py` v2 (frozen V_D; a missing FIT-a day now raises);
  - `p3_inst_v2.py` (v2 flag; asserts that v1 reproduces the stored flag);
  - an optional flag input for `p3_estimand.py` and `p3_estimand_sizes.py`;
  - new `p3_amp_transfer.py`.
- **Independent review (fresh reviewer, before the results were used):**
  - λ, its CV1 / CV3 SEs, the WCR algebra, the account balancing, the clusters, the projection, the Shapley split,
    the strata, the drift cuts and `jk_diff` all reproduce by brute force. Benchmark v2 and the v2 flag
    reproduce. The estimand rerun changes only (iii) and (i)-institutional. No June-or-later rows.
  - Two real problems, fixed before the results were used:
    - the Monte Carlo's mean λ̂ was +0.05 above the truth, because re-balancing on a resample under-represents
      one-day masters. It is now bias-centred, and one set of resamples gives the whole curve (the procedure is
      translation-equivariant);
    - the analytic and Monte Carlo curves disagreed 3–4×, because of the fixed-SE assumption, the SE–λ̂
      correlation (−0.6) and the pigeonhole's variance. The conservative Monte Carlo now governs, with the analytic
      curve as reference.
  - Recorded: the interval's lower bound is anti-conservative (3.9% vs 2.5%), and λ depends on the share of
    one-day masters (F-53).
  - A day-block scheme added after the review understates the variance and is not used as a power model.
  - The reviewer re-checked the revised code and found no code error:
    - translation equivariance holds exactly, WCR bounds included;
    - power at λ = c equals the upper-bound miss rate;
    - the reference-cell projection and the one-day / multi-day split reproduce by brute force;
    - the rerun chain (benchmark, flag, estimand, sizes) reproduces.
    It sharpened the day-block mechanism (re-balancing collapses a day's multiplicity to present / absent) and
    asked for three changes, all made: the script's docstring still called the day scheme primary (fixed; the
    seeded script was rerun); "conservative" needed its reasons stated (the pigeonhole SD 0.25 vs a projected SE of
    0.19–0.22); and the reference cell's reversed miss asymmetry (upper 1.2%, lower 0.3%) is now stated.
- **Results:** F-50 to F-53 and amendment 5.36. In short:
  - membership 5,944 / 313 masters / 311 clusters; 309 effective clusters; day dependence dominates;
  - λ = −0.13, CI [−0.61, 0.36];
  - H₁ powered for λ ≤ about 0.2, while 0.5 and 0.33 are not;
  - the reference cell (aggressive × middle drift) has λ 0.26, CI [−0.28, 0.81].
- **Team challenge (5.36), adopted into the rules:**
  - H₁ is the only threshold that can carry a decision;
  - a negative realised amplitude cannot set an A5 level;
  - y has no maker fills, so "passive execution" means concurrent quoting;
  - "survives the diagnostics" needs power, so R2 needs a significant difference and the in-between case is R3,
    inconclusive;
  - the window-length dependence;
  - the conservative power statement;
  - venue and month composition.
- **Rules frozen in v7:** the λ definition; H₁ primary; H₀.₅, H₀.₃₃ and L > 0 read from the same interval (no
  Holm; D-19); the blind gate; reliability; the reference cell; R0–R4.
- **References:** LOB-Bench added (item 41); Donier & Bonart, the MacKinnon–Nielsen–Webb guide and the Talos page
  rechecked (`docs/references_check.md`, section (f)).
- **Amendment v7** sent to the user for approval. **Not frozen.** No June–August outcome has been computed, and the
  confirmation data have not been read.

### 2026-12-11 — Amendment 5 (Pillar 3) frozen after the user's final conditions; June–August opened

- **User decisions:**
  - v7 accepted (estimand (iii); H₁ primary with 0.5 / 0.33 as readings of one interval; the conservative power
    statement; R0–R4; × 0.33 a stress scenario; no direct calibration of the simulator's amplitude from HL);
  - approval conditional on: window sensitivity (window-invariant weighting if feasible without a major
    revision, otherwise the one-day / multi-day split plus an explicit composition report) and a specified source
    for R1's amplitude level with an independent confirmation;
  - then freeze, tag, commit, push and open June–August. No further Pillar 3 refinement.
  - Separately: an explanation of how E2 / E3 interact with the replay, documented through a matched trace
    inside D2; a feasibility assessment of hybrid reactive replay (Man AHL 2021); research priorities after A4.
- **Window check** (`scripts/sim/p3_window_check.py`; F-54): master-day balancing (md) is less window-dependent
  but concentrates weight (43 effective clusters). Decision: (iii) stays primary; (md) is the pre-registered
  window-invariance sensitivity with a wording rule; the composition report is frozen. 5.36's expectation that
  λ_JA moves up is corrected: on April–May, longer windows gave lower values.
- **R1's level source** (frozen in 5.37): k_R1 = 0.364, the ratio of F2's frozen Bybit FIT-a burst amplitude at
  300 s on R-ctl to E2's (0.429 on R-raw as sensitivity); checked against U_ref; confirmed only if E2 × k_R1 shows
  no slope weakness on Bybit V2 bursts at 300 s and U_conf < 0.682 on HL 2025-12-15..2026-03-31 (lower primary
  loss than E2). The burst-level choice is a modelling judgement; E2 × k_R1 will under-predict 5-minute aggregate
  responses by construction (F-55).
- **Confirmed and documented:** the λ estimator and the upper tail (U misses 0.2% overall and 1.2% in the
  reference cell; upper-reach ratio 1.07); R1 does not read non-significant subgroup differences as evidence of a
  universal scalar.
- **Added before the freeze:** D2-T (matched E0 / E2 / E3 trace in D2's smoke run) and memo E4 (hybrid reactive
  replay; no implementation; not on the A4 path).
- **Freeze:** Amendment 5 appended to `docs/sim_validation_prereg.md`, committed, tagged `p3-freeze-v7` and pushed
  before any June–August cost was computed.

### 2026-12-11 — June–August code: independent review and resolutions logged before unblinding

- **Code** (5.36, "Code for June–August"):
  - `scripts/sim/p3_holdout_table.py` is generated from `p3_calib.py`'s table code (lines 1–555) by
    `scripts/sim/make_holdout_table.py`. Every edit is an asserted single replacement, and only the date window and
    the reading of the frozen inputs change.
  - The June–August table loads 2026-05-22..08-31. May 22–31 are history only (causal σ_D / V_D, the previous day's
    spread, the 60-min pre-start windows, the run reconstruction). Scored metaorders start 2026-06-01..08-31; horizons
    are truncated at 09-01; nothing at or after 09-01 is read (asserted: 102 files, all timestamps inside the window).
  - `scripts/sim/p3_holdout.py` is the analysis: the blind gate (membership and weights only), then 5.36, 5.37 and
    5.33 C2 / C3, using `p3_amp_transfer.py`, `p3_estimand.py`, `p3_window_check.py` and `p3_inst_v2.py` unchanged.
- **Frozen inputs** (written by the April–May mode): 1,358 market-making masters, the HL state reference and its
  norm, b_floor 0.41176 and the md5s of the address metadata. The full file is gitignored
  (`data/hl_meta/p3_holdout_frozen_inputs.json`, md5 9511bb26…), because it lists third-party addresses;
  `results/sim/p3_holdout_frozen_inputs_public.json` has the addresses as SHA-256 hashes.
- **Checks before any June–August data were read:**
  - The April–May mode reproduces all 50 arrays of the stored April–May table exactly (`p3_cmp_tables.py`), with
    the same b_floor. Two runs gave the same frozen inputs.
  - The analysis on April–May (smoke run, a code check, `results/sim/p3_holdout_smoke_apr_may.json`) reproduces the
    frozen values: λ −0.125, CI [−0.61, 0.36], reliable, U_ref 0.81, D_ref [−0.33, 1.38]; md λ 0.13, CI
    [−0.27, 0.53]; the window-length table of F-54; the decomposition of 5.33; rule R1.
- **Independent review** (a fresh reviewer agent; no market data). The table builder complies with 5.36: the frozen
  inputs are applied before every use, and there is no realised-cost statistic in its output. Findings and fixes:
  1. **Blocking:** a subset with one cluster or one day crashed after y was read (the CV1 / CV3 functions divide by
     G − 1 and H − 1 before the df check). Fix: subsets with fewer than 4 clusters or 4 days get λ only, and the
     JSON is written after the primary and rule blocks.
  2. Benchmark v2 was not enforced. Its md5 is now asserted in both scripts, and the analysis recomputes the v2 flag
     from membership and asserts that it equals the table's.
  3. The mapping and vault list were not pinned. The metadata md5s are now frozen and asserted.
  4. The wording rule could say "H₁ rejected" under R0. It is now conditional on the rule.
  5. P-1 margin units: θ and S2 are both in the window's weight units. The governing margin is therefore
     0.0625 S2 computed on June–August from weights and predictions only, and logged by the blind gate. The
     April–May number (0.0774) is reported as a sensitivity reading. On April–May the two are identical.
  6. The D-10 robustness check (largest / three largest clusters left out) is now reported for C2 / C3 and for λ by
     month.
  7. The frozen values are pinned by asserts: E2's April–May amplitude, the April–May margin, b_floor.
  8. Resolutions not in 5.36, fixed now:
     - D_ref entirely below 0 with U_ref ≥ 1 is read as R3, the reading that changes nothing;
     - U_ref not estimable (fewer than 4 clusters or days in the cell) with U < 1 is also read as R3.
  9. "Largest clusters" for λ are ranked by λ's weight, as in the frozen April–May verdicts. The estimand-weight
     ranking is reported alongside; on April–May the two give −0.132 and −0.130 without the three largest.
  10. Report-only checks (not applied, as in `p3_calib.py`): days with fewer than 1,430 book snapshots (5.13), trade
      gaps over 60 s in which the mid moved, and metaorders ending in the window's last 30 min. April–May: none,
      none, 13.
  11. Cosmetic fixes: window labels and the decomposition's two paths.
- **Inherent to the frozen design (reported, not fixed):** the role pull ranked addresses over April–August, so
  June–August's heavy addresses are mapped. Any others count as their own masters, and vaults among them are not
  excluded. Mapping coverage is reported.
- **Re-checks of the revised code:**
  - on made-up arrays: a one-cluster stratum, a one-day reference cell and a wrong institutional flag (refused);
  - the April–May identity and smoke runs again (identical primary values).
- Committed and pushed **before** the June–August table was built.

### 2026-12-11 — June–August Pillar 3 results (part 1): rule R1

- **Run order:**
  1. code committed and pushed (`ecbd069`, 09:24 +0800);
  2. June–August table built (09:27–09:34);
  3. blind gate, from membership and weights only: pass. (iii) had 432 effective clusters and 440 masters; md had
     53.5 effective clusters. The P-1 margin was fixed at 0.1255;
  4. the frozen analysis (09:35);
  5. λ, λ_ref and the md λ recomputed independently with plain numpy from the table: identical.
- **Outcome:**
  - λ = 0.310, CI [−0.224, 0.877], reliable and robust. H₁ rejected; H₀.₅ and H₀.₃₃ not rejected.
  - U_ref = 0.817; D_ref [−0.69, 1.00]. **R1.**
  - Master-day sensitivity: CI [0.270, 1.008], so the result is "not robust to window-invariant weighting" (frozen
    wording).
- **What R1 sets in motion (frozen, 5.36 / 5.37):**
  - amplitude level is the A5 priority, as a scalar reduction with E2 × k_R1 (k_R1 = 0.364; R-raw 0.429 as
    sensitivity);
  - the consistency check passes (k_R1 ≤ U_ref);
  - the candidate passes only on Bybit V2 (no slope weakness at 300 s) and HL 2025-12-15..2026-03-31
    (U_conf < 0.682), both still sealed;
  - no simulator change before A4; × 0.33 stays a stress member;
  - R1's candidate is judged only on its confirmation data. Pre-start drift heterogeneity (F-57) is reported and is
    not read as support for a universal scalar.
- **Secondary readings (5.33 C2 / C3, descriptive):**
  - E2 (frozen refit) vs E0: θ −0.188, CI [−0.44, 0.07];
  - zero refit: −0.76, CI [−2.87, 1.35];
  - P-1: +0.061, CI [−0.008, 0.129]. Non-inferior at m = 0.1255 and at 0.0774; equivalence by the 95% CI not shown;
    Schuirmann's 90% TOST within the governing margin.
- **Pillar 3 part 2** (decay, intervals, dispersion, TWAPs, liquidations, Almgren, exclusion and grid sensitivities,
  D1-HL-T, the other estimands) runs in A4 with the same frozen table.

### 2026-12-11 — The user's decisions on the June–August results; addenda before A4

- **Accepted:** the June–August results, R1's interpretation and the direction.
  - **E2 × 0.364 is the leading A5 candidate**, subject to the frozen confirmation tests. It is an empirically
    motivated modelling choice, not an identified causal coefficient: a discrete burst is not a five-minute
    parent order.
  - Three limitations stay explicit in every conclusion that uses this result: master-day weighting, pre-start
    drift (F-57), and the expected under-prediction of aggregate-flow responses (F-55). See
    `docs/p3_holdout_results.md` §10.
  - No simulator change before A4 is complete.
- **Observation consistency** (`docs/a4_addenda.md` O):
  - The 42 observation features are classified. Book-derived (spread, mid returns, realised volatility,
    imbalances, microprice, level sizes) and tape-derived features differ from the impacted book. Agent-state
    features and the queue ratio are already consistent. Exogenous signals stay historical.
  - D2-T adds a counterfactual observation vector and a per-feature divergence report (descriptive; reviewed
    before it runs).
  - Observation consistency is recorded as a **provisional Part B requirement**: book features from the
    counterfactual book, tape features including our own trades, and an exemption only for a negligible O2
    difference, with the threshold set before the O2 numbers are seen.
  - The team's challenge is recorded: consistent observations expose the simulator's mechanics to a learner, so
    they go together with ensemble training and evaluation.
  - E4's development order is confirmed.
- **Cross-exchange state transferability** (`docs/a4_addenda.md` X):
  - **Covered:** the V0–V3 ladder and local normalisation separate scale from shape and handle measurement scale.
    V3 (A4, secondary) compares the state coefficients.
  - **Not covered:** economic comparability of the states, matched timestamps, and like-for-like conditional
    responses.
  - **Documented (not run):** X1 matched timestamps, X2 depth within 1–2 bp (both venues reach at least 2.3 bp at
    the 5th percentile), and X3 HL bursts defined as P2-B against Bybit's.
  - None reads sealed data before A5's frozen confirmation tests are scored, and none can change k_R1.
- **A4 approved** with its scope unchanged: the remaining Pillar 1–3 validation, D1 / D2 and the trace. A4's
  results decide between scalar recalibration, state dependence or another mechanism.

### 2026-12-13 — A4 complete: results, and what goes to the user for A5

- **Run:** all 19 stages once on commit `76a4d33`. Raw results committed unread (`30e14ba`). Report:
  `docs/a4_results.md`; tables: `docs/a4_tables.md`. An independent reviewer checked the report; its findings were
  verified against the result files and fixed before this commit.
- **Outcome under the frozen rules:**
  - Pillar 1: no material difference in the primary comparison (which does not test latency); three sensitivity
    settings show one, each with a mechanism.
  - Pillar 2: the headline claim for E2 is not supported at any horizon. Almost all its weaknesses in amplitude, size and
    state are over-predictions, largest for large bursts.
  - Pillar 3 part 2: slow decay, stochastic impact and the TWAP rule do not fire. The price path during execution is a
    demonstrated weakness of E2 and E3 under estimand (iii). Full amplitude is rejected under the primary estimand; not
    robust to window-invariant weighting.
  - Pillar 4: the published shape (concave in size) holds; most published exponents and the decay ratio do not.
  - D2: only R4 against CONST3 depends on the impact model. No Part B claim may rest on that ranking.
- **A5 proposal (needs the user's approval; nothing sealed has been read):** one change, the frozen candidate
  E2 × 0.364, through its frozen confirmation (5.37).
- **Reading of the Bybit confirmation rule, proposed before V2 is opened:** literal §11 (ii), every powered P2-B bucket at
  300 s, both targets, with A4's Holm and power steps.
  - *Why it needs stating:* 5.37 cites §11 (ii) without naming the buckets. On V1, already seen, this reading flags E2 in
    25 of 66 buckets on R-raw and 24 on R-ctl, and the candidate in none. The pooled slope alone would pass both.
  - *Disclosed with it:* the candidate's two largest size buckets lack power, so a pass is partly a lack of evidence. The
    test looks at slopes only. The candidate would still show a bias weakness on V1 (5 of 66 buckets on R-ctl, at least 12 on
    R-raw; E2: 33 and 27), so its bias by size is reported beside the verdict.
  - *Needed first:* the scoring code accepts only FIT-b and V1 and flags weaknesses only for E2, E3, E2 × 0.5 and E2 × 1.5.
    The V2 days and the candidate are added, reviewed and frozen before V2 is opened.
  - *The Hyperliquid test* has between about a 1 in 5 and a 1 in 2 chance of passing even if the candidate is right. A
    failure keeps the expanded ensemble, as frozen.
- **The demonstrated path weakness has no proposed fix.** 5.34 makes it an A5 candidate, but no documented model produces a late
  move, and the pattern may come from how runs end. No new mechanism is proposed.
- **Not proposed for A5:** a new size exponent, a different refill after bursts, other invisible depth, the latency rule.
  Reasons are in `docs/a4_results.md` §7.2.
- **No simulator change was made.**

### 2026-12-13 — Post-A4 direction (user) and the A5 protocol draft

- **The user approved the scientific direction**, in three tracks: A5-C (frozen amplitude confirmation), A5-D (structural
  diagnostics) and simulator readiness for Part B. The detailed protocol is the next deliverable and needs its own approval.
  No sealed data, simulator change or Part B training before that.
- **The user invited disagreement.** Differences from the direction are listed in `docs/a5_protocol.md` §9.
- **The attached independent review was not received.** The comparison with it is open.
- **Protocol:** `docs/a5_protocol.md`, reviewed independently twice; the findings were verified and fixed before the
  commit. The last corrections were not reviewed again. Nothing in it has run.
- **Inventory:**
  - O2 had run but was never reported or committed. It is now `results/sim/a4_d2t_o2.json` (F-70).
  - The identity shuffle (5.22) has never run.
  - The passive-fill realism check of the impact audit (§6.7), moved to Part A by `docs/archive_part_b.md`, was never done.
- **Process breach, disclosed:** `docs/a4_addenda.md` O3 sets the exemption threshold for observation features before O2's numbers
  are seen. They were read on 2026-12-13, before any threshold existed. Proposal: no exemptions.
- **Sealed values, disclosed:** text searches over `docs/*.md` and `results/` in this session (by the main session and by the
  reviewer) passed over the files with the Barone & Lillo and Tokyo shuffle values. No line of them was printed or read.
- **Second correction to the A4 report:** E3's predicted retention after 5 minutes is 0.92, not 0.93 (0.93 is the 30-minute value).
- **Correction to the A4 report:** λ's interval under (iii) is part 1's frozen [−0.22, 0.88]. The report had quoted part 2's
  repetition with another seed, [−0.24, 0.88]. No conclusion changes.

### 2026-12-14 — Track A5-C approved; its code prepared, reviewed and frozen

- **The user approved Track A5-C only**, with choices C1–C7 as recommended, and asked for this order: prepare the scoring code,
  have it reviewed independently, freeze it, run each test once, report. This approves opening Bybit V2 and the reserved
  Hyperliquid window for that purpose, after the freeze.
- **Everything else is on hold:** M0–M7 and the data options. A broader direction and the missing independent review will
  follow in the user's next message.
- **The order-level data of December 2025 stay sealed** until A5-C is completed, scored and reported; later use needs separate
  approval. We read this as the Zenodo data set (Albers et al., `docs/a3_feasibility.md` §2). It was never downloaded.
- **Amendment 7** of the prereg holds C1–C7, the details fixed before opening, and the results of the known-answer tests.
- **Design:** no frozen script changes. The new `a5_*.py` files only replace a date window or add a scaled E2. The sealed data can
  be opened only from the tagged, clean and pushed commit.
- **Independent review (one reviewer, two passes, seen data only).** No error in either pass rule. The reviewer recomputed the V1
  burst test and the June–August λ with separate code and got the same values. It also ran the V2 and reserved code paths on
  seen data with shifted dates, with no difference.
  - Pass 1 listed ten points, all fixed. The main ones: the Hyperliquid stage would have crashed on a stratum with one account
    cluster; the Bybit result would have existed before the Hyperliquid files were checked; the structural check was weaker than
    described; the rules for a stopped run were missing; C2's wording was missing in one combination of results.
  - Pass 2 confirmed the fixes and asked for two corrections to the text of Amendment 7. They were made, together with four small
    improvements (names of kept partial outputs, a stricter trade-pairing count, short book days in the report, notes on how
    to start the job). These last edits were checked by tests, not by a third review pass.
  - The guard was not tested by the reviewer. We tested it: without the flag, and with the flag but without the tag, the
    Bybit and Hyperliquid scripts refuse and create nothing.
- **A choice made before opening:** prereg 5.13 asks for at least 1,430 book snapshots per day. The frozen June–August pipeline
  only reports this rule. The reserved run does the same; any such day is a logged deviation.

### 2026-12-14 — A5-C scored once: E2 × 0.364 is not confirmed

- **Result:** Bybit V2 passed; the Hyperliquid reserved window did not (upper end 0.695, limit 0.682). Both were required (5.37).
  `docs/a5c_results.md`.
- **Consequence, fixed in advance:** the expanded ensemble is kept. No simulator change. E2 × 0.364 is not adopted as the
  central amplitude.
- **Run:** one job on 6faea29 (tag `a5c-freeze-v1`), no stop and no rerun. Raw outputs committed (3467dc8) before either was read.
- **Deviations:** 69.5% of taker volume with a mapped account, below the target of 90% (C3, 5.4). The history day 2025-12-15 has
  1,376 book snapshots, below 1,430 (5.13); it is not scored.
- **Not done, on purpose:** no other interval method, no switch to × 0.429, no pooling of windows, no search for the cause.
- **Both sealed data sets are now used.** They cannot confirm another amplitude.
- **Waiting for the user's next message** before any other diagnostic. The December 2025 order-level data stay sealed.
