# Review Plan — verify, then fix

Plan for every entry in [`REVIEW_LOG.md`](REVIEW_LOG.md) (R-001 … R-011). Written 2026-11-23.
**Nothing here has been run.** No code changed, no training, no eval.

Each entry has two stages:

- **Stage 1 — Verify.** The cheapest check that shows the entry is real or a false alarm. Every
  entry is treated as possibly wrong. Each check states what result means *real* and what means
  *false alarm*.
- **Stage 2 — Fix.** Description only: what would change, which files, what it would invalidate,
  and whether retraining is needed. Do not start any Stage 2 until its Stage 1 says *real* and
  the fix direction has been agreed (CLAUDE.md rule 7).

Standing constraints for running any of this later: CLAUDE.md rules 2 (no writes to canonical
checkpoint paths), 4 (fresh `git status` before every commit), 5 (re-verify checksums live) and
10 (check TRACK_STATUS.md file ownership). Val split only; never touch test.

Shorthand used below:
- **Frozen L3** = `models/l3_frozen_backup/l3_executioner_v1_frozen.zip` + `l3_vecnormalize_frozen.pkl`.
- **"All L2 results"** = every L2 n=500/bucketed/diagnostics/test-confirmation output in `models/l2_*`
  and `logs/`, `docs/reports/l2*`, `docs/reports/phase4_l2_reconciliation_and_plan.md`, the final
  report's §5/§7/§8, and the replay figures in `docs/reports/figures/`.
- **"All L3 results"** = the n=500 L3-vs-TWAP table in `docs/reports/l3_frozen_handoff.md` /
  `v1_master_state.md` / the final report, and every probe report built on L3 rollouts.

---

## Status after the read-only pass (2026-11-23)

Approach agreed with the user: **verify everything first, then design fixes together**, because
several entries overlap and four of them would each need an L3 retrain on their own.

| Entry | Result | Still needed |
|---|---|---|
| R-001 | **Confirmed**: L3 reacts to urgency (action changes on ~31% of ticks) but in no consistent direction | — |
| R-002 | **Rejected** | — |
| R-003 | Confirmed; 6% of episodes end in window 1 | — |
| R-004 | Behaviour confirmed: L3 leaves 15% of episodes < 95% filled (TWAP 2%) | Cause not proven |
| R-005 | Weights never varied; r_queue 1.6% at convergence but 65% under a random policy; L3 ~never uses MARKET | Design decision |
| R-006 | **Confirmed and sized** (Bybit trade tape, 2026-11-24): ≥94% of near-touch "trade" volume is cancels; the sim's near-touch trade volume is ~11× the market's whole daily volume | Fix design: tape-driven vs calibrated fraction (see R-006 Stage 2) |
| R-007 | Confirmed as stated | — |
| R-008 | Preconditions met | Probe — only meaningful **after** the R-006 fix |
| R-009 | **Rejected** | — |
| R-010 | **Confirmed**: r_stale is 92% of L3's net reward, terminal IS 2% | — |
| R-011 | **Confirmed (revised)**: levers move single episodes a lot, but no fixed setting moves mean IS (n=500, all p > 0.27 t-test) | — |

**Net picture after all checks:** the fixes that need an L3 retrain are R-001/R-011 (give the
inputs a meaning), R-010 (rebalance the reward toward IS), R-004 (deadline pressure — 15% of
episodes unfinished), R-006 (fill simulation) and R-003 (end-of-window target); R-005 is a
design question inside the R-010 rebalance. Since the retrain will touch the reward anyway, all of
these belong in one design. Every check is now done except R-008, which only makes sense on
the fixed fill simulation. R-006 turned out much larger than first thought, so it is no longer
just one item in the bundle: every passive fill, the TWAP baseline and L3's whole learned
strategy (resting limits throughout, MARKET on 0.01% of actions) were shaped by fills that cancels produced.
The fill simulation should be fixed and re-baselined (TWAP re-run, no training) **before** the
reward bundle is tuned, because the reward weights were set against the old fill rates.

**Decision (user, 2026-11-23):** for R-001/R-011, take the **proper fix — retrain L3** with
urgency and target varying during training *and* tied to its reward (randomising inputs alone
would just teach L3 to ignore them), rather than the cheap L2-only fix. Because it is long, plan
it carefully and do it **once**, bundled with every other fix that needs an L3 retrain:
R-006 (fill simulation), R-004 (deadline pressure), R-003 (end-of-window target), and R-010/R-005
if their checks say real. Then retrain L2 on the new frozen L3. The bundle's design (especially
reward shape and weights) is a judgment call to agree before any run (CLAUDE.md rule 7).

---

## Ranking

Scored on two axes: cost of Stage 1 (lower is better) and impact if real (how much recorded
work it would invalidate or explain).

| Rank | Entry | Stage 1 cost | Impact if real | Prior (my read) |
|---|---|---|---|---|
| 1 | ~~**R-002** VecNormalize count~~ | ~10 min, read-only (checksums, one log, pickle reads) | Very high — every L3 and L2 eval uses this pkl | **Done 2026-11-23: rejected** (false alarm) |
| 2 | **R-006** v_cancel = 0 | ~1 h, read-only data analysis, CPU, no model | Very high — biases every fill in every result, both arms; feeds R-005/R-008 | Likely real; size unknown |
| 3 | **R-011 + R-001** L2 levers / urgency OOD | ~1 h, inference-only probe on recorded obs (one shared probe covers both) | High — would explain the project's headline L2 negative result | Plausible |
| 4 | **R-009** tick interval | ~15 min, one timestamp column | Medium — r_inv scale, "~5 min" framing, time features | Unknown |
| 5 | **R-003** tick-0 target | ~15 min, existing CSVs | Low–medium (high only if many episodes finish inside window 1) | Already confirmed; impact unknown |
| 6 | **R-010** L3 reward balance | ~1–2 h CPU rollout with existing capture pattern | High — L3 may be optimising mostly shaping | Plausible |
| 7 | **R-004** r_inv `dt` | ~15 min doc search + existing episode CSVs | Medium, only if L3 leaves quantity unfilled | Probably low |
| 8 | **R-005** r_queue design | ~30 min + depends on R-010's tooling | Medium; entangled with R-006 | Open design question |
| 9 | **R-008** passive regime coverage | ~1–2 h CPU probe (no model) | Low — one report's conclusion | Exploratory |
| 10 | **R-007** weights never swept | ~15 min to confirm; acting on it costs many L3 runs | Low for correctness (it qualifies claims, doesn't invalidate them) | Likely true as stated |

**Start with R-002, then R-006.** R-002 is nearly free and gates everything else: every later
check that loads the frozen L3 (R-001, R-010, R-011, the R-006 impact step) assumes that pkl is
the right one. If it's a false alarm, as the handoff doc suggests, it's closed in ten minutes.
Then R-006: it's the cheapest check with the widest reach, it needs no model at all, and both
R-005 and R-008 depend on its answer.

Dependencies worth knowing: R-001 and R-011 share one probe. R-005(c) and R-008 inherit R-006's
answer. R-005 reuses R-010's capture tooling. R-003 is a special case of R-011.

---

## R-001 · L2 urgency is out-of-distribution for the frozen L3

**Stage 1 — Verify** (shared with R-011)
1. *Sensitivity probe, inference only.* Roll the frozen L3 unsteered on ~20 val seeds and record
   raw obs, normalized obs and LSTM states per tick. Then, for each recorded tick, re-query the
   policy with the same LSTM state and normalized idx 16 set to −5, 0 and +5 (the only values L2
   can actually produce after normalization; see the log entry). Measure: fraction of ticks
   where the argmax action changes, and mean KL between action distributions vs. the unperturbed
   query.
   - *Real (urgency perturbs L3):* argmax changes on a non-trivial share of ticks (say >5%) or KL
     clearly above zero.
   - *False alarm (inert):* ~0% changes and KL ≈ 0. Then urgency injects nothing — but that makes
     the urgency lever dead, which is evidence **for** R-011.
2. *Only if step 1 says real:* the existing "How to check" — n=500 paired eval of the final L2
   with urgency pinned to 0.5, seeds 5,000,000–5,000,499, same paired t / Wilcoxon as the report.
   Needs a small new flag or wrapper in a script (`scripts/eval_l2_n500.py` has no override
   today); no env change. *Real:* significant paired IS shift. *False alarm:* no shift.

**Stage 2 — Fix** (description only)
- Option A (cheap): drop urgency from L2's action space or pin it to 0.5. Files:
  `src/envs/wrappers.py` (action space, `step`), `src/train/train_l2.py`, `tests/test_wrappers.py`.
  Retrain **L2 only**.
- Option B (proper): give urgency a meaning for L3 — randomise idx 16 during L3 training *and*
  tie it to a reward term (e.g. urgency-scaled `r_inv`), otherwise L3 still has no reason to
  respond. Files: `src/train/train_l3.py` (`make_env`), `src/envs/lob_execution_env.py`,
  `src/envs/reward.py`. Retrain **L3 and then L2**.
- Invalidates: all L2 results (A or B); with B also the frozen L3 and all L3 results.

## R-002 · Frozen L3 `VecNormalize` sample count is ~1.0M, not ~20M

> **Result (2026-11-23): false alarm → `rejected`.** Stage 1 was run exactly as below; every
> check came back on the false-alarm side. Evidence is in REVIEW_LOG.md R-002. Stage 2 is not
> needed. **Next: R-006.**

**Stage 1 — Verify** (read-only, no GPU, ~10 min)
1. Live `sha256sum` of `models/l3_frozen_backup/l3_vecnormalize_frozen.pkl` and
   `models/l3_vecnormalize_twap_ab_armA_control.pkl`; compare to each other and to the handoff doc's
   `b459e177…`.
2. `head` / `tail` of `logs/l3_train_twap_ab_armA_control.log`: expect a "warm-started WEIGHTS ONLY
   … VecNormalize is fresh" line near the top and a final `total_timesteps` ≈ 1.0M plus a "Saved
   model … VecNormalize …" line naming the armA pair.
3. Unpickle (no env needed) `obs_rms.count` from the frozen pkl, `models/v1_near_backup_step2M/
   l3_vecnormalize_step2000000.pkl` and `models/baseline_20M_backup/l3_vecnormalize_20M.pkl`.
   Expect ≈1.0M, ≈2.0M and ≈20M respectively — each run counts only its own steps since its own
   fresh `VecNormalize`.
- *False alarm:* hashes match, log shows a fresh-VecNormalize 1M warm start, counts line up with
  each run's own length. → status `rejected`; correct the "~20M" premise.
- *Real:* hash mismatch, or the frozen count matches no run's length, or the log shows a resumed
  `VecNormalize` → the checkpoint and its pkl may not be a pair.

**Stage 2 — Fix** (description only)
- If rejected: docs only — mark R-002 `rejected` with the evidence.
- If real: find the true pair by sha/mtime/log, re-pair it in `models/l3_frozen_backup/` (backup
  first, rule 2), and re-run the L3 n=500 eval and every L2 eval. No retraining unless the right
  pkl is gone; then a short continuation run from Arm A weights to rebuild stats.
- Invalidates (if real): all L3 results and all L2 results.

## R-003 · Cumulative target is 0 at tick 0

Already `confirmed` by code and test; the open part is how much it matters.

**Stage 1 — Verify impact** (read-only, existing CSVs, ~15 min)
- From `models/l2_diagnostics_l2v3final_val_episodes.csv` and the n=500 episode CSVs: share of
  episodes that end within the first 50-tick window, and share of total quantity filled in
  window 1. (The replay example's frozen L3 finished in 39 ticks — entirely inside window 1.)
- *Matters (real impact):* a material share of episodes or quantity complete in window 1 — on
  those, L2's participation lever has no effect at all.
- *Cosmetic (false alarm on impact):* window 1 carries a small share; it only costs ~1/60
  decisions.

**Stage 2 — Fix** (description only)
- Use an end-of-window baseline, e.g. `(ticks_elapsed + n_ticks) / horizon_ticks`, in
  `src/envs/wrappers.py:108-117` and `:289`; update
  `tests/test_wrappers.py::test_apply_l2_action_participation_multiplier_scales_twap_not_1to1`.
  Note this shifts idx 15 one window ahead of elapsed time, which is itself new to L3 (R-011).
- Invalidates: all L2 checkpoints and results. Retrain **L2**; L3 unchanged.

## R-004 · `r_inv`'s `dt` is a constant tick length

**Stage 1 — Verify** (~15 min)
1. Search for prior consideration: `grep -rn -i -E "time.remaining|deadline|ticks_remaining|
   horizon" docs/ src/envs/reward.py`.
2. Check whether the missing deadline pressure shows up at all: from the frozen L3's n=500 episode
   outputs, distribution of final `fill_ratio` and the share of IS coming from the opportunity
   term.
- *Real (worth acting on):* not considered before **and** L3 leaves a material remainder unfilled
  or rushes late.
- *False alarm in practice:* L3 already fills ~all quantity well before the horizon (the handoff
  table suggests fill ratios near 0.99) — deadline pressure would change nothing.

**Stage 2 — Fix** (description only)
- Scale `r_inv` by a time-remaining term in `src/envs/reward.py` (`step_reward`) and pass the
  elapsed fraction from `src/envs/lob_execution_env.py:1197`; add a test.
- Invalidates: frozen L3, all L3 results, all L2 results. Retrain **L3 then L2**.

## R-005 · `r_queue` design questions

**Stage 1 — Verify** (~30 min, after R-010's tooling exists)
1. Were `beta`/`gamma` ever varied? During planning, `git log -S "beta: float"` and
   `git log -S "lam: float"` on `src/envs/reward.py` both return only `6e7fa4b` (the original
   commit), so the defaults were never edited in git. Still check `logs/l3_train_*.log` for printed
   weights in case of uncommitted hand edits.
2. Measure `r_queue`'s share of L3's reward and how often MARKET-with-resting and off-book
   cancels fire, using the R-010 capture on frozen-L3 rollouts.
- *Real (matters):* `r_queue` is a material share of L3's signal, or MARKET is near-absent where
  crossing would have been cheaper.
- *False alarm:* `r_queue` is a small share and the cases rarely fire.

**Stage 2 — Fix** (description only)
- Change the r_queue branch in `src/envs/reward.py`; expose `beta`/`gamma` on the CLI in
  `src/train/train_l3.py`. Do after R-006, since (c) depends on its queue estimate.
- Invalidates: frozen L3, all L3 and L2 results. Retrain **L3 then L2**.

## R-006 · `v_cancel` is always 0

**Stage 1 — Verify** (read-only analysis script over 2–3 val days of `data/raw_l2_bybit`, CPU, no model)
For each consecutive tick pair and each visible price level, classify depth decreases:
- **A — at the touch** both ticks: could be trade or cancel.
- **B — strictly behind the touch** both ticks, price never reached it: cannot be a trade, so
  certainly a cancel; the env would still count it as trade volume.
- **C — level vanished** from visible depth while price moved *away*: `qty_at_price` returns 0, so
  the env counts the whole level as traded.

Report B volume relative to A, and how often C happens. As a rough upper bound on A, compare
daily A volume to real traded volume from `data/raw/trades/` (Binance futures — a different
venue, so a bound, not a match; the Bybit public trade archive would be exact but needs a
download, ask first).
- *Real:* B is a non-trivial share of A, and/or C happens at a meaningful rate, and/or A clearly
  exceeds plausible traded volume.
- *False alarm:* B ≈ 0, C ≈ 0, A in line with traded volume.

**Stage 1 result (2026-11-24):** real — ≥94% of near-touch "trade" volume is cancels (see
REVIEW_LOG R-006 for the table and alignment checks).

**Stage 2 — Fix** (description only)
- `src/envs/lob_execution_env.py`: make `_estimate_trade_volume` return `(v_trade, v_cancel,
  q_p_before)` — behind-touch decreases and away-move disappearances become cancels; at-touch
  decreases split using a trade tape or a calibrated fraction. Update both call sites (`:814` TWAP
  shadow, `:1135` `step`). `src/envs/matching_engine.py::update_queue` already handles `v_cancel`
  correctly and needs no change. New tests for each case.
- How to split at-touch decreases — a decision to make together (rule 7):
  - **(a) Tape-driven (exact):** `v_trade` = real taker volume at that price and side in the
    interval, `v_cancel = max(0, decrease − v_trade)`. This keeps the timing of real trade bursts,
    which is when passive orders actually fill. It needs Bybit's trade files for all 441 days
    (~26 GB raw, ~2 GB packed). The server's proxy currently can't download from
    `public.bybit.com`, and the SSH link uploads at ~10 KB/s, so this needs a better transfer
    route first.
  - **(b) Calibrated fraction (cheap):** `v_trade = f × decrease` at the touch with f ≈ 0.05
    (measured 0.045–0.057), behind-touch and gone decreases all cancel. It needs no new data, but
    it spreads fills evenly over time instead of clustering them in trade bursts, so fill timing
    would be wrong. If chosen, check it against (a) on the three days that already have a tape.
  - Either way, also decide whether the ~15% of real touch trades that new arrivals hide should
    count (only (a) can recover them).
- Invalidates: frozen L3 and all L3 results, the TWAP baseline numbers, all L2 results, the
  replace-value probe (R-008's 40.4% ceiling), and R-005(c). Retrain **L3 then L2**; re-run TWAP
  (no training).

## R-007 · Reward weights never systematically swept

**Stage 1 — Verify** (~15 min)
- `git log -S` already shows no committed default changes (see R-005). Also
  `grep -rn -i -E "sweep|ablation" docs/` and check run logs for printed weights.
- *Real (true as stated):* no sweep evidence anywhere.
- *False alarm:* a sweep or ablation is found.

**Stage 2 — Fix** (description only)
- Add CLI flags for all six weights in `src/train/train_l3.py`; run a small, pre-registered
  sweep. Expensive: each L3 run is CPU/reset-bound (TRACK_STATUS throughput notes).
- Invalidates nothing; it qualifies "L3 ties TWAP" in the final report. Many L3 runs; L2 only if a
  new L3 is promoted.

## R-008 · Passive placement only measured in the calm regime

**Stage 1 — Verify** (preconditions read-only; the probe itself is a CPU run of a hand-written policy)
1. Preconditions from the log entry: day files long enough for 9,000-tick episodes, and nothing
   outside the policy hard-codes `horizon_ticks=3000` (`grep -rn "3000\|3_000" src/`).
2. Run the existing `PassivePolicy` sweep over calm vs. high-volatility training days × horizon
   3000/9000 × the 7 offsets. **Run after R-006** — passive fill rates are exactly what R-006
   would inflate.
- *Real (ceiling is calm-only):* some cell clearly beats 40.4% at comparable IS.
- *False alarm (ceiling generalises):* no cell beats it.

**Stage 2 — Fix** (description only)
- No code fix. Update `docs/reports/l3_replace_value_probe.md` and the final report §8 wording.
  A longer-horizon L3 retrain only if a cell is strongly better.

## R-009 · `tick_interval_s=0.1` unverified

**Stage 1 — Verify** (read-only, ~15 min)
- Read only the `ts` column of 2–3 day files in `data/raw_l2_bybit/BTCUSDT/`; compute `diff(ts)`
  median, p5/p95 and the count of gaps > 1 s.
- *Real:* median ≠ 100 ms, or wide spread / many long gaps.
- *False alarm:* tight 100 ms grid.

**Stage 2 — Fix** (description only)
- Set `tick_interval_s` from data (`src/envs/lob_execution_env.py:320`), fix `ticks_5s`/`ticks_60s`
  (`:553-554`) and the "~5 min"/"~60 s" wording in `PROJECT_FINAL_REPORT.md` and
  `PROJECT_ARCHITECTURE.md`. A constant mismatch in `dt` is just a rescale of `lam` (docs only);
  irregular gaps change features and staleness → retrain **L3 then L2**.

## R-010 · L3's own reward-signal balance never checked

**Stage 1 — Verify** (~1–2 h CPU rollout, no training)
- Reuse `scripts/analyze_l2_reward_components.py`'s `_install_capture` monkeypatch on a plain
  `LOBExecutionEnv` (no `FrozenL3Wrapper`), 100 val episodes, with (a) the frozen L3 and (b) an early
  `models/l3_checkpoints/` snapshot, to see the balance during learning, not just at the end.
  Report each component's share of net reward and of absolute signal.
- *Real:* shaping (`r_stale` chief among them) dominates and terminal `kappa·IS` is a small share.
- *False alarm:* terminal IS is a large share of the signal (say ≥ a third).

**Stage 2 — Fix** (description only)
- Rebalance in `src/envs/reward.py` (lower `zeta`, or potential-based IS shaping as done for L2 in
  `l2_reward.py`); retrain **L3 then L2**.
- Invalidates: frozen L3, all L3 and L2 results.

## R-011 · L2's two levers may be too weak

**Stage 1 — Verify**
1. *Premise check (minutes):* run `tests/test_l2_reward.py` (a unit test, not an eval) to confirm
   L2's reward still telescopes to terminal IS.
2. *Sensitivity probe (inference only, shared with R-001):* same recorded frozen-L3 trajectories;
   also perturb idx 15 — set it to the values the full multiplier range [0, 2] can produce at each
   tick (`clip(elapsed × m, 0, 1)`), alone and combined with urgency ±5. Measure argmax-change rate
   and KL, and per-tick change in expected order size/aggressiveness.
3. *Only if step 2 is ambiguous — ceiling eval:* fixed L2 actions through `FrozenL3Wrapper` on
   ~100 paired val seeds, grid multiplier {0, 0.5, 1, 1.5, 2} × urgency {0, 0.5, 1}. The spread
   of mean IS across the grid bounds what *any* L2 policy could achieve.
- *Real (levers too weak):* L3 barely responds to idx 15/16, or the grid's best cell does not beat
  unsteered beyond noise.
- *False alarm:* L3 responds strongly and some fixed cell beats unsteered — the tie is then about
  L2's learning, not the interface.

**Stage 2 — Fix** (description only)
- A: make the target binding — size/cap L3's orders from `l2_target_slice_ratio` in `step()`
  (`src/envs/lob_execution_env.py`). L3 unchanged structurally; retrain **L2**, re-eval L3
  (behaviour changes under the cap).
- B: retrain L3 with idx 15/16 randomised and tied to reward (schedule-deviation term, urgency-
  scaled `r_inv`) so it learns to follow them; plus R-003's end-of-window fix and a reviewed
  multiplier cap. Files: `src/train/train_l3.py`, `src/envs/reward.py`,
  `src/envs/lob_execution_env.py`, `src/envs/wrappers.py`, `src/train/train_l2.py`,
  `tests/test_wrappers.py`. Retrain **L3 then L2**.
- Invalidates: all L2 results and the final report's headline L2 finding; with B also the frozen
  L3 and all L3 results.
