# CLAUDE.md: lob-execution-hma / Shadowbook-RL

**Read this first, every session and after any context compaction. Then read the files it points to.**
Update them at the end of every task.

## Project goal

- **Part A (active):** a realistic, validated BTC-perp execution simulator.
- **Part B (paused):** an execution agent, trained and evaluated only on the frozen simulator (sim-v1.0).

## Current phase and next step

- **Phase:** A5-C is done (2026-12-14): **E2 x 0.364 is not confirmed** (`docs/a5c_results.md`; tables: `docs/a5c_tables.md`;
  prereg Amendment 7; tag `a5c-freeze-v1`; raw: `results/sim/a5c_*`, commit 3467dc8). Bybit V2 passed; the Hyperliquid reserved
  window missed its limit narrowly (lambda 0.304, upper end 0.695, limit 0.682). The expanded ensemble is kept; no simulator change.
  - **Next step: wait for the user's next message** (a broader direction and the missing independent review). M0–M7 and the data
    options of `docs/a5_protocol.md` are on hold. Start no other diagnostic. The December 2025 order-level data (Zenodo) stay
    sealed; using them needs separate approval.
  - Bybit V2 and the reserved Hyperliquid window are now used. They cannot confirm another amplitude.
- **A4 (done 2026-12-13):** `docs/a4_results.md` (tables: `docs/a4_tables.md`; raw results: `results/sim/a4_*.json*`, commit
  30e14ba, run on 76a4d33).
  - **Outcome:** Pillar 1 agrees with hftbacktest in the primary comparison. Pillar 2's headline claim is not supported:
    E2 fits large 5-minute flows and over-predicts large bursts about threefold. Pillar 3's path during execution is a
    demonstrated weakness; decay, dispersion and TWAP triggers did not fire. D2: only R4 against CONST3 depends on the
    impact model, so no Part B claim may rest on it.
- **History:** the prereg is v0.2 plus Amendments 1 to 7. The user approved F1 and F2 (2026-12-08). Partial history day
  2025-08-21: used (user decision).
- **Data:** `data/raw_simval_bybit/` (gitignored), 200 V1 / V2 days: ob200 top-20 + depth bands, trades,
  liquidations. Integrity: `results/sim/a1_integrity.json`. V2 was read once, in A5-C.
- **Done:** F1 v1.0 (`docs/sim_validation_literature.md`, `results/sim/f1_values.json`; prereg Amendment 3).
- **Done:** F2 (`results/sim/f2_frozen.json`, md5 9358a015…; prereg Amendment 4). Code: `scripts/sim/p2_extract.py`,
  `p2_models.py`, `f2_freeze.py` (reused at A4).
- **Done:** A4's scripts, smoke runs and blind reviews (inventory and resolutions A-1..A-19: `docs/a4_inventory.md`).
- **A3:** go via the free Hugging Face mirror (no AWS), with the pilot done (`docs/a3_feasibility.md`, addendum).
  Pillar 3 window 2026-04..08 (Sep–Dec untouched). Apr–Aug BTC downloaded (153 days, 3.2 GB fills + 51 MB books;
  `results/sim/hl_integrity.json`). Pillar 3 amendment: **FROZEN 2026-12-11** as prereg Amendment 5 (tag
  `p3-freeze-v7`; same text in `docs/p3_amendment_draft.md`). 5.37 holds the final conditions (window-invariance
  sensitivity; R1's level source k_R1 = 0.364 from Bybit FIT-a bursts and its confirmation; D2-T; memo E4). 5.32 holds the first review's checks C1–C7; 5.33 the second review
  (estimand, E2-vs-E0 power, P-1 margin, E2×0.33, magnitude table); 5.34 specifies D1 / D2 for A4; 5.35 the
  memos; 5.36 the third review (2026-12-10): estimand (iii), amplitude transfer as the primary question (H₁:
  λ ≥ 1), benchmark v2 with the env's frozen V_D, the power curve, diagnostics and rules R0–R4.
  Results: `results/sim/p3_estimand.json`, `p3_estimand_sizes.json`, `p3_magnitude.json`,
  `p3_amp_transfer.json`, `p3_window_check.json`. **June–August part 1 done (2026-12-11):** λ = 0.31, CI
  [−0.22, 0.88], rule **R1** (scalar candidate E2 × 0.364 for A5), not robust to master-day weighting (CI to 1.01);
  `docs/p3_holdout_results.md`, `results/sim/p3_holdout.json`; code `scripts/sim/p3_holdout_table.py` (frozen
  inputs in gitignored `data/hl_meta/p3_holdout_frozen_inputs.json`) and `p3_holdout.py`. Part 2 is in
  `results/sim/a4_p3_part2.json`.
  The user accepted R1 (2026-12-11): E2 × 0.364 was the leading A5 candidate (not confirmed in A5-C). The limitations
  (master-day weighting, pre-start drift, aggregate under-prediction) stay in every conclusion.
  O2 is in `results/sim/a4_d2t_o2.json` (F-70); the identity shuffle (5.22) has not run.
  `docs/a4_addenda.md`: observation consistency (D2-T addition; a provisional Part B requirement) and the
  cross-exchange diagnostics X1–X3 (documented, not run).
  `data/hl_btc_confirm/` was read once, in A5-C.
  Barone & Lillo values (`results/sim/f1_addendum_barone_lillo.json`) and the Tokyo shuffle values
  (`results/sim/tse_shuffle_values.json`) stay unread by the main session until their freeze / diagnostic.
  Metadata pull: `scripts/sim/hl_meta_pull.py` -> `data/hl_meta/` (complete). The final power analysis picked
  Option A, so HL BTC 2025-12-15..2026-03-31 is downloaded to `data/hl_btc_confirm/` (107 days, complete; used
  in A5-C).
- **E3 has a short-timescale transient only (14%, 60 s half-life) and no slow-decay component.** Pillar 3 tests
  decay at 5–30 min; long-run permanence is bracketed in the simulator ensemble, not validated.

## Hard rules

1. No live trading. This is a project constraint, stated as a limitation.
2. Val, test and the reserved tune confirmation stay untouched.
3. No simulator change may be motivated by strategy or agent performance. Every change is logged in
   `docs/decisions.md` with its reason, and affected results are re-run.
4. Pre-register metrics, baselines, datasets and thresholds before any validation run.
5. Fit on calibration data and evaluate on a separate, untouched simulator-validation period. **FIT-b is
   contaminated.**
6. Develop new models only where validation shows a measurable weakness.
7. No illustrative or invented numbers in any document.
8. Claim "more consistent with independent evidence," never "correct."
9. Exogenous drift must never be counted as our own impact. Never replay an observed response and add predicted
   impact on top of it.

Standing repo-workflow rules (fresh `git status --short` before every commit, never overwrite canonical
checkpoints, stop and ask on judgement calls, report negative results plainly, and the rest) are in
`docs/standing_rules.md`. They still apply.

## Where things are

| File | What it holds |
|---|---|
| `docs/plan.md` | The full Part A and Part B plan, verbatim |
| `docs/findings.md` | Registry of every finding: number, source, status |
| `docs/decisions.md` | Dated log of decisions and their reasons |
| `docs/archive_part_b.md` | Index of everything parked for Part B: code, results, analyses, designs |
| `docs/reports/` | The T17–T20 reports (copies, unchanged), alongside the older reports |
| `docs/IMPACT_AUDIT.md`, `docs/REVIEW_PLAN.md` | The live originals of the T17–T20 reports; REVIEW_PLAN holds every task since T1 |
| `docs/standing_rules.md` | The repo's standing workflow rules (the previous CLAUDE.md, verbatim) |

## Branch map

| Ref | Role |
|---|---|
| `sim-v1` | **Part A.** All simulator work happens here. |
| `feat/t7-learn` | Part B, paused. Never merge into or rewrite it without the user's approval. |
| `archive/agent-phase1` (tag) | Part B snapshot (T1–T20, commit fe182dc) |
| `master` | The published baseline. Untouched by Part A. |

Server: worktree `~/test/lob-execution-hma-t7` (now on `sim-v1`).
