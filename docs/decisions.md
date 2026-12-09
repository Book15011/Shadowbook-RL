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
