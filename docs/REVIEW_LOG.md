# Review Log

Issues found while re-reviewing finished work: recorded first, fixed later. An entry here is a
claim to be checked, not a conclusion, unless its status says so. Newest entries at the bottom.

**Status values:** `suspected` (seen, not verified) · `confirmed` (verified) · `fixed` · `rejected`
(checked and ruled out; keep the entry so it is not re-raised).

**Process:** current phase is capture only — log every suspected issue as it's found, don't
verify or fix yet. Running each entry's "How to check" and updating status is a separate,
later phase.

For the older, unstructured list of code-level debt see §8 of
[`PROJECT_ARCHITECTURE.md`](PROJECT_ARCHITECTURE.md).

**Verify/fix plan** for every entry, with a ranking by cost to verify and impact if real:
[`REVIEW_PLAN.md`](REVIEW_PLAN.md). Nothing in that plan has been run yet.

---

## R-001 · L2 urgency is out-of-distribution for the frozen L3

- **Status:** suspected
- **Where:** `src/train/train_l3.py` (`make_env`, ~65-79); `src/envs/lob_execution_env.py:329`
  (`l2_urgency` default 0.5); `src/envs/wrappers.py:288-299` (`FrozenL3Wrapper.step`);
  `models/l3_frozen_backup/l3_vecnormalize_frozen.pkl`
- **What we saw:** obs idx 16 was constant 0.5 in L3's own training, so its saved `VecNormalize`
  has mean 0.5, var 1.2e-10 and any other value maps to about ±5 (0.51 → +5, 0.0 → -5). In the
  final L2's val decisions (n=15,537) 81% of urgency is <0.5 and 19% >0.5. Same mechanism for
  idx 17/18 (L1 stubs). Detail: [final report](reports/PROJECT_FINAL_REPORT.md) §7 and §8.
- **Possible effect:** L3 gets a saturated input it never learned to interpret, so L2's urgency
  may inject arbitrary behaviour change (direction unknown) into every L2-steered result,
  including the slower 218-tick path in the replay figures.
- **How to check:** eval-only, no retraining: rerun the n=500 paired eval of the existing L2
  checkpoint with urgency forced to 0.5 at inference, same seeds. No shift vs. the current L2
  → urgency is inert; a shift → the hypothesis has support.
- **Date found:** 2026-09-21
- **Check (2026-11-23):** premise re-verified live — idx 16 has mean 0.500000 and variance
  1.2e-10 / 6.3e-11 / 6.2e-12 in the frozen, v1-step-2M and 20M-baseline `VecNormalize` files.
  **Fix direction chosen by the user:** retrain L3 with urgency varying and tied to reward,
  bundled with the other L3-retrain fixes (REVIEW_PLAN.md).
- **Probe result (2026-11-23) → status: confirmed.** Scripts outside the repo, frozen L3,
  deterministic, val, seeds from 5,000,000; harness validated against the recorded
  `twap_passthrough` arm (500/500 seeds bit-identical IS). Full numbers under R-011.
  - *L3 does react to urgency — it is not inert.* One-tick probe (50 episodes, 76,446 ticks, same
    LSTM state): setting urgency to 0 or 1 changes L3's chosen action on **31–32% of ticks**
    (order type on 6%), mean total-variation shift 0.06 / 0.13 / 0.11 on type / offset / size.
  - *But the reaction is not directed.* Holding urgency at 0 or at 1 for whole episodes (500
    paired seeds) changes the individual episode on 94–96% of seeds, yet mean IS moves by only
    +0.12 / +0.15 bps vs neutral (paired t p = 0.39 / 0.27; Wilcoxon p = 0.023 / 0.21 — the one
    low value doesn't survive correcting for the 12 tests run). If anything urgency acts backwards:
    urgency 0 fills *more* (0.936 vs 0.919) and finishes sooner (1,511 vs 1,589 ticks), urgency 1
    the opposite (descriptive only, not tested).
  - So the hypothesis holds: every L2-steered result includes episode-level L3 behaviour
    changes that nobody designed. They roughly cancel in the mean, which fits L2's tie.

## R-002 · Frozen L3 `VecNormalize` sample count is ~1.0M, not ~20M

- **Status:** rejected (verified 2026-11-23 — the count is correct for the run that produced the
  file; see "Verification" below)
- **Where:** `models/l3_frozen_backup/l3_vecnormalize_frozen.pkl` (`obs_rms.count`)
- **What we saw:** `obs_rms.count` = 1,003,528 while L3 was trained for ~20M steps. The count
  normally tracks env steps seen, so the stats may not cover the whole run.
- **Possible effect:** if the stats came from an earlier point than the policy weights (or were
  reset when a run resumed), every L3 and L2 evaluation normalizes observations differently from
  training, biasing all results. If it is only a counting artifact, no effect. R-001's
  conclusion about idx 16 holds either way (a constant input has ~zero variance regardless).
- **How to check:** read-only: compare `obs_rms.count`/mean/var across the other saved L3
  checkpoints' `.pkl` files; check `train_l3.py`'s save/resume code and the training logs for the
  total timesteps and `n_envs`, and whether `VecNormalize` is re-created on resume.
- **Date found:** 2026-09-21
- **Note (2026-11-23, re-raised; not yet verified):** the same issue was raised again as "~1.0M
  samples despite a 20M-step run, never investigated" — this entry already covers it, so no
  duplicate was added. While planning, a likely benign explanation turned up in the docs (not
  checked against the files yet): `docs/reports/l3_frozen_handoff.md` says the frozen checkpoint
  is **Arm A**, a *weights-only* warm start (`--warm-start-weights`, which builds a fresh
  `VecNormalize` per `train_l3.py`'s own help text) from v1's step-2,000,000 checkpoint, then
  trained **1,000,000** further steps. If that holds, ~1.0M is the expected count and the "20M"
  premise is wrong. Status stays `suspected` until the read-only check in REVIEW_PLAN.md is run.
- **Verification (2026-11-23, read-only; computed live, not copied from docs):**
  - *Pairing:* `sha256sum` — frozen pkl = `models/l3_vecnormalize_twap_ab_armA_control.pkl` =
    `b459e177…`; frozen zip = `models/l3_executioner_v1_twap_ab_armA_control.zip` = `a5443e2a…`.
    The two armA source files share the mtime `2026-08-21 23:09:09.236393768 +0800`, and the
    log's last line saves both in one call.
  - *Run length:* `logs/l3_train_twap_ab_armA_control.log` opens with "warm-started WEIGHTS ONLY
    from models/l3_executioner_v1.zip (source checkpoint's num_timesteps=2000000, discarded --
    VecNormalize is fresh …)" and its final `total_timesteps` is **1,003,520**.
  - *Counts* (unpickled, `n_envs=8` in all three):

    | File | `obs_rms.count` | `ret_rms.count` | Run's own steps |
    |---|---|---|---|
    | frozen (= Arm A) | 1,003,528 | 1,003,520 | 1,003,520 (fresh stats) |
    | `v1_near_backup_step2M/…step2000000.pkl` | 2,000,008 | 2,000,000 | 2,000,000 (fresh stats, warm start from 20M) |
    | `baseline_20M_backup/…20M.pkl` | 20,001,792 | 20,001,776 | 20,001,776 |

    Every `ret_rms.count` equals its run's step count exactly (plus RunningMeanStd's 1e-4
    epsilon). `obs_rms.count` is higher by 8 (one `reset()` of 8 envs) — 16 on the 20M run,
    which had two starts: `logs/l3_train_full_run.log` ends at 1,748,992 steps and
    `logs/l3_train_resume_from_1750000.log` resumes from `l3_ppo_1750000_steps.zip` to
    20,001,776. Its stats carried across the resume (`VecNormalize.load`), not reset.
  - *Conclusion:* ~1.0M is correct. The "~20M" premise was wrong: the frozen checkpoint is two
    weights-only warm starts away from the 20M run (20M → v1 2M → Arm A 1M), and each warm start
    rebuilt `VecNormalize` from zero by design. The weights were trained for the full 1M steps
    under exactly these stats, so the eval-time normalization matches training. No results are
    affected. R-001's idx-16 finding still holds (var 1.2e-10 here, 6.2e-12 in the 20M file).

## R-003 · Cumulative target is 0 at tick 0, so L2's first decision cannot set a target

- **Status:** confirmed (design limit); fix undecided
- **Check (2026-11-23, impact sized from existing CSVs, read-only):** in
  `models/l2_diagnostics_l2v3final_val_actions.csv` / `_episodes.csv` (final L2, n=500 val):
  **6.0%** of L2 episodes end inside window 1 (exactly one L2 decision) — on those L2's
  participation lever has no effect at all; 9.4% end within 2 windows, 17.2% within 5. Median
  episode = 29 decisions (~1,450 ticks). D1's multiplier averaged 0.91, and 36% of D1 choices were
  ≥ 1.5 — all of them inert.
- **Where:** `src/envs/wrappers.py:108` (`_twap_schedule_baseline`), `:289` (override =
  `clip(baseline * participation_mult, 0, 1)`); pinned by
  `tests/test_wrappers.py::test_apply_l2_action_participation_multiplier_scales_twap_not_1to1`
- **What we saw:** baseline = `ticks_elapsed / horizon_ticks` = 0 at the first decision, so the
  override is 0.0 for the whole first 50-tick window whatever the multiplier (test: mult 1.5 →
  0.0). In the replay episode (seed 5000167) D1 chose 1.99 and had no effect on the target. The
  target is also observation-only; `step()` never sizes orders from it.
- **Possible effect:** the participation dimension is inert on ~1 of ~60 decisions per episode
  (urgency still acts), and a held 2.0 only reaches a target of 1.0 at tick 1500 of 3000, so
  "catch-up" headroom is small early on. Earlier report wording that D1 "front-loads" was wrong
  (corrected in `c6bbec6`).
- **How to check:** already confirmed by code and test. To size the impact: paired eval with the
  D1 multiplier forced to 0.0 vs 2.0, same seeds; window-1 targets should be identical.
- **Date found:** 2026-09-21

## R-004 · r_inv's `dt` is a constant tick length, not time remaining to the deadline

- **Status:** confirmed (behaviour) — L3 often fails to finish; that the missing deadline
  pressure is the *cause* is not proven
- **Check (2026-11-23, read-only):** (1) No prior consideration found: `grep` over `docs/`,
  `docs/reports/` and `reward.py` finds only the `time_remaining_norm` *observation*, never a
  time-scaled inventory penalty. (2) In `models/l2_diagnostics_l2v3final_val_episodes.csv`
  (n=500 val, paired seeds): **15.0%** of frozen-L3 episodes (`twap_passthrough` arm) and 14.4% of
  L2-steered episodes end below 95% filled (0.4% with zero fills), vs **2.0%** for `pure_twap`.
  Mean fill 0.919 / 0.916 vs 0.996. Those unfinished episodes have a low *mean* IS (0.08 bps
  passthrough) but carry **27% / 32%** of all |IS| — they add variance rather than average cost,
  which lowers the power of every paired L2-vs-baseline test. 42 of the ~75 unfinished seeds are
  shared between the two L3 arms.
- **Where:** `src/envs/reward.py` (`step_reward`, `r_inv = -w.lam * (1 + max(0, l1_risk_score)) *
  (qty_remaining / qty_total) ** 2 * dt`); `src/envs/lob_execution_env.py:1197` (call site,
  `dt=self.tick_interval_s`); `:320` (`tick_interval_s: float = 0.1`, constructor default)
- **What we saw:** `dt` is `tick_interval_s`, a fixed constructor constant (default 0.1s) that is
  the same on every tick of every episode — it is real time-per-tick, not time-remaining-in-
  episode. So the per-tick inventory penalty scales with `qty_remaining` alone; it does not grow
  as the horizon deadline approaches. Only the terminal opportunity-cost term
  (`compute_implementation_shortfall`'s `is_opp_bps`, `(1 - fill_ratio) * side * (terminal_mid -
  arrival) / arrival * 1e4`, added once at episode end) actually punishes running out of time —
  and it lands up to 3,000 ticks after the behaviour that caused it.
- **Possible effect:** no per-tick incentive to accelerate as the deadline nears; whatever
  deadline-awareness exists is carried entirely by the single terminal opportunity-cost term,
  credit-assigned very late (up to the full 3,000-tick horizon) back to earlier inaction.
- **How to check:** open question, not yet a check to run. First: search `docs/reports/` and
  `docs/architecture_spec.md` for whether a time-scaled or deadline-aware inventory penalty (e.g.
  `dt` replaced by ticks-remaining-normalized, or a term that grows near the horizon) was ever
  considered or tried. If not found, this is a new candidate reward change, not a re-check of
  discarded work.
- **Date found:** 2026-09-23

---

## Reward function & its fill-simulation inputs (`src/envs/reward.py` and related)

The five entries below (R-005–R-009) all concern `reward.py`'s `step_reward()` — its own design
choices, the weights it uses, and the upstream fill-simulation signals (`_estimate_trade_volume`,
`update_queue`, `tick_interval_s`) it's computed from.

## R-005 · `r_queue` design questions (possible double-count, off-book charge, queue-inflation input)

- **Status:** open design questions, not confirmed defects
- **Check (2026-11-23, partial, read-only):** `beta`/`gamma` were never varied:
  `git log -S "beta: float"` / `-S "lam: float"` on `reward.py` return only `6e7fa4b`, and every L3
  training log that prints its weights prints `RewardWeights()` (defaults). Measuring r_queue's
  share of L3's reward needs a model run (shared with R-010) — not done. (c) now rests on R-006,
  which is confirmed below.
- **Check (2026-11-23, model run, same harness as R-010):** at convergence r_queue is small:
  **1.6%** of the frozen L3's net reward (1.4% of gross signal) over 100 val episodes. But under a
  uniform-random policy (a rough stand-in for early training) it is the **largest** term: 65% of
  net and gross signal. The frozen L3 has learned to almost never trigger it: MARKET is 0.01% of
  its actions, with 0.06 MARKET-cancels and 1.31 replace-cancels per episode. **97%** of its
  cancels (1.27 per episode) have `queue_ahead_at_cancel = 0` and so pay the full `gamma` —
  this counts off-book placements *and* orders already at the front of the queue; the two
  aren't separated. Plausible but untested link: the early-training r_queue weight may be
  why L3 learned to avoid MARKET entirely. Status unchanged: open design question, now with numbers.
- **Where:** `src/envs/reward.py` `step_reward()` r_queue branch (`canceled_via_market` at line
  309, flat `r_queue -= w.beta` at line 312, `r_queue -= w.gamma * (1.0 - queue_ahead_at_cancel /
  queue_at_level)` at lines 319 and 339 for both cancel paths) and the `r_slip` accumulation
  earlier in the same function; `src/envs/matching_engine.py:61-77` (`update_queue`, the source
  of `queue_ahead_at_cancel`/`q_ahead`).
- **What we saw:**
  (a) MARKET's flat `-beta` may double-count: crossing the spread already worsens the fill price,
      which `r_slip` already prices per-fill. `-beta` looks like it exists mainly to stop MARKET
      dominating CANCEL_AND_REPLACE (module docstring, EXPERIMENTAL ADDITION 3).
  (b) Off-book placements (`q_ahead=0`) now pay the *maximum* abandonment penalty under the
      EXPERIMENTAL ADDITION 4 direction (ratio = `1 - 0/queue_at_level` = 1, full `-gamma`), but
      economically have near-zero real queue value. The module docstring documents this as an
      accepted trade-off made specifically to close the off-book spam-replace loophole, not as an
      overlooked side effect.
  (c) The ratio depends on `q_ahead`, which `update_queue` advances using `v_cancel=0.0` always
      (see R-006) — so queue position likely advances faster than real depth would, and `r_queue`
      inherits that optimism through its input.
- **Possible effect:** `r_queue` may over-penalize MARKET beyond what's economically justified,
  may over-penalize economically-cheap off-book placements, and its magnitude is coupled to an
  already-suspected optimistic queue signal (R-006). Direction and size of any net bias not
  determined.
- **How to check:** read `step_reward()`'s r_queue branch (done above) and check whether any run
  varied `beta`/`gamma` from their defaults (0.5/0.3) — no CLI override exists for either in
  `train_l3.py`'s argument parser (only `--reward-zeta`/`--reward-eta-replace` are exposed,
  `train_l3.py:288,297`), so any variation would have been a hand-edited default, not yet checked
  for in run history/configs.
- **Date found:** 2026-09-23

## R-006 · `v_cancel` is always 0 in the fill simulation

- **Status:** confirmed and sized — at least ~94% of near-touch "trade" volume is really cancels
  (check below, 2026-11-24)
- **Check (2026-11-24, Bybit trade tape, no model):** downloaded Bybit's public BTCUSDT trade
  files for the same three val days (`public.bybit.com/trading/BTCUSDT/BTCUSDT<day>.csv.gz`,
  61/44/84 MB; kept outside the repo; 1.76M / 1.27M / 2.36M trades, no RPI trades). For every
  depth decrease the env counts as `v_trade`, looked up the real taker volume that hit that price
  on that side (bids ← taker Sell, asks ← taker Buy) inside the same snapshot interval
  `(ts[t-1], ts[t]]`. Credited each decrease with `min(trades, decrease)` — the most charitable
  attribution, so `1 −` that share is a **lower bound** on the cancel share. Within 5 ticks of
  the touch:

  Share of decrease volume that was real trades:

  | Day | at touch, price unchanged | at touch, price moved | behind / gone / out of view | all near-touch | all near-touch, ±1-interval window |
  |---|---|---|---|---|---|
  | 07-16 | 5.3% | 5.5% | ≤0.1% | **4.8%** | 6.3% |
  | 07-24 | 5.7% | 5.7% | ≤0.1% | **5.0%** | 6.3% |
  | 08-01 | 4.5% | 5.1% | ≤0.1% | **4.4%** | 5.9% |

  So **≥94% of what the sim calls trade volume near the touch is cancels** (≥92% even with a
  ±1-interval window). In BTC terms, near-touch decreases total 0.93M / 0.72M / 1.38M per day
  vs 86k / 69k / 123k of real traded volume (whole day, all prices): ~11× the market's entire
  volume. Alignment checks pass: matching peaks sharply at lag 0 (lags ±1…±3 give ≤2%), and the
  behind-touch / gone buckets, which cannot be trades, match ≤0.1% — so the clocks line up and
  the attribution is not picking up coincidences.
  Opposite-direction error, smaller: only ~84–86% of the real trade volume that hit the touch
  level coincided with a size decrease there (new orders arriving in the same 100 ms hid the
  rest), so the sim also *misses* ~15% of real touch trades. And ~27–30% of all traded volume
  printed at prices not visible in the previous snapshot (mostly inside the spread).
  **Effect on fills:** `update_queue` (`matching_engine.py:61-93`) drains `q_ahead` with
  `v_trade` and fills our order with whatever is left over. With `v_cancel=0`, every cancel —
  including orders queued *behind* us — first walks us to the front and then **fills** us. In
  reality only trades fill; cancels ahead of us move us forward (the existing proportional
  `v_cancel` rule) and cancels behind us do nothing. Passive fills in every result (L3 and the
  TWAP shadow) are therefore heavily optimistic. The size of the effect on IS is not measured
  here; it needs the Stage 2 fix and a re-run.
  Scripts: `/tmp/review_checks/r006_tape.py` and `pack_trades.py` on the server (not in the
  repo). The server's own proxy connects to `public.bybit.com` but returns no data, so the files
  were fetched elsewhere and copied over.
- **Check (2026-11-23, read-only, no model):** standalone script (not in the repo) over three val
  days (2025-07-16, -24, 08-01), every consecutive tick pair, both sides. Each size decrease the
  env would call `v_trade` was classified as: at/through the touch (ambiguous), behind the touch
  at both ticks (cannot be a trade → certain cancel), level gone while inside visible depth
  (certain cancel), or level gone out of visible depth (env counts the whole level as traded).
  For levels **within 5 ticks of the touch** (L3's offset range):

  | Day | at touch (ambiguous) | behind touch (cancel) | gone in view (cancel) | out of view |
  |---|---|---|---|---|
  | 07-16 | 89.5% | 5.1% | 3.4% | 2.0% |
  | 07-24 | 87.6% | 6.7% | 3.7% | 2.0% |
  | 08-01 | 90.2% | 5.1% | 2.6% | 2.1% |

  So **8–10%** of near-touch "trade" volume is certainly cancels and ~2% is out-of-view guesses.
  The at-touch share can't be split without a trade tape: the only tape on disk is Binance
  2021-08-10…2021-10-11, no overlap. Rough indication only, not verified: near-touch decreases
  sum to 0.63–1.24M BTC/day (both sides), which looks several times larger than plausible daily
  traded volume — so most at-touch decreases are probably cancels too. Exact sizing needs Bybit's
  public trade archive for these days (download not yet done). Book depth is 20 sparse levels per
  side (~$5–12 deep), so levels leave view often even without price moving.
- **Where:** `src/envs/lob_execution_env.py:1062` (`_estimate_trade_volume`, docstring notes
  "v_cancel=0 in this adapter" — also lines 6, 32, 41, 47); call sites at `:814` and `:1135`
  (`update_queue(..., v_cancel=0.0, ...)`); `src/envs/matching_engine.py:61-77` (`update_queue`'s
  use of `v_cancel`).
- **What we saw:** `_estimate_trade_volume` always passes `v_cancel=0.0` because the Bybit
  snapshot archive cannot distinguish a cancel from a trade at the same price — every decrease in
  resting depth between ticks is attributed entirely to trade volume, which advances the queue
  ahead of the agent's own resting order.
- **Possible effect:** resting limit orders (both L3's and, since TWAP also rests limit orders,
  TWAP's) may advance through the queue and fill faster than a real market with actual
  cancellations would allow — an optimistic-fill bias shared by both arms of every comparison in
  this project, not unique to one policy.
- **How to check:** read `_estimate_trade_volume` (done above); consider whether an external
  trade tape could be joined to the Bybit snapshots to separate real trades from cancels at the
  same price and re-derive `v_cancel` from that.
- **Date found:** 2026-09-23
- **Note (2026-11-23, re-raised; status unchanged: suspected):** raised again as "every decrease
  in resting size counts as a trade, including other traders' cancels, so limit orders fill
  faster and more often than reality, for both L3 and TWAP" — same issue, no duplicate added.
  Two further observations from reading the code while planning, neither verified against data:
  (a) `_estimate_trade_volume` (`lob_execution_env.py:1062-1069`) has no check that the resting
  price is at the touch, so decreases at a level *behind* the best price — which cannot be
  trades unless price traded through it — still advance the queue and can fill the order;
  (b) `TickView.qty_at_price` returns `0.0` when the price is not among the snapshot's visible
  levels (`:164-166`), so if the market moves *away* and the resting level drops out of visible
  depth, the whole previous level size is counted as trade volume — a possible fill on a level
  the market just left. The TWAP shadow path (`:810-814`) uses the same estimator, so it shares
  both. Binance futures trades for overlapping dates are already on disk (`data/raw/trades/`), a
  different venue from the Bybit snapshots, so usable only as a rough upper bound.

## R-007 · Reward weights were never systematically swept

- **Status:** confirmed as stated (a scoping fact, not a defect)
- **Check (2026-11-23, read-only):** no committed change to any of the six defaults (see R-005);
  L3 logs that print weights show defaults only; the "gamma ablation" in the docs is L2's SAC
  discount factor, not the reward weight `gamma`. No reward-weight sweep or ablation found.
- **Where:** `src/envs/reward.py` `RewardWeights` dataclass (`alpha`, `lam`, `beta`, `gamma`,
  `delta`, `kappa` — the Section 3.3 weights); `src/train/train_l3.py:288,297` (only `--reward-zeta`
  and `--reward-eta-replace`, the two experimental-addition weights, have CLI override flags at
  all).
- **What we saw:** `alpha`, `lam`, `beta`, `gamma`, `delta`, `zeta` were set by judgment and by
  reacting to measured checkpoint behaviour (per the module's own "EXPERIMENTAL ADDITION"
  history), not by a systematic search. The six original Section 3.3 weights have no CLI-exposed
  override mechanism in either training entry point — only `zeta`/`eta_replace` do.
- **Possible effect:** if every L3 result in this project comes from one fixed weight set (modulo
  the documented zeta/eta_replace probes), "L3 ties TWAP" may be partly a statement about these
  particular weights rather than about the approach in general.
- **How to check:** whether any sweep or ablation over the six non-CLI weights was ever run —
  e.g. by hand-editing `RewardWeights` defaults between runs and checking run configs/logs for
  evidence of that. Not yet checked.
- **Date found:** 2026-09-23

## R-008 · Passive placement only measured in the calm regime

- **Status:** untested. Connects to the regime-coverage gap named in the final report's §8
  conclusion.
- **Check (2026-11-23, preconditions only):** both met — day files hold ~864,000 ticks, far more
  than 9,000; `3000` appears in `src/` only as defaults (`lob_execution_env.py:318`,
  `train_l2.py:565`). The probe itself is not run yet, and its passive fill rates are exactly
  what R-006 inflates, so it should run after R-006 is fixed or sized.
  **Update 2026-11-24:** R-006 is now sized (≥94% of near-touch "trades" are cancels), so any
  passive fill rate measured on the current sim, including the 40.4% ceiling, is inflated. Run
  this probe **after** the R-006 fix, not before — a run now would only re-measure the bias.
- **Status (2026-11-24): answered — no.** Patient placement fills far more in volatile
  conditions and at longer horizons, but it costs *more* than TWAP in every cell tested.
- **Probe (2026-11-24, tape fill model, branch `fix/r006-tape-fills`, no model or training):**
  - **Reproduction:** on the original setup (val, seeds 5,000,000–49, horizon 3000) the legacy
    model reproduces the recorded table (offset 0: IS −0.182, fill 0.404, within 0.0004).
  - **On the tape model the same sweep fills 62–64% at every offset from −5 to 0**, instead of
    3.5–40%.
  - **Grid:** train days only (test untouched); `eval_l2_bucketed.py` volatility buckets:
    calm ≤ 0.1882 (231 days) vs high > 0.30 (37 days); horizon 3000 vs 9000; 100 paired seeds
    per cell. Offset 0 shown; offsets −5…−1 are within ±0.1 bps and ±0.01 fill of it in every
    cell.

    | Cell | passive fill (full-fill share) | passive IS bps | TWAP IS bps | passive − TWAP (t p / Wilcoxon p) |
    |---|---|---|---|---|
    | calm, 3000 | 0.67 (54%) | 2.88 | 1.73 | +1.15 (0.029 / 0.008) |
    | calm, 9000 | 0.82 (76%) | 3.76 | 1.09 | +2.67 (0.0017 / 0.0044) |
    | high, 3000 | 0.90 (85%) | 3.42 | 0.85 | +2.57 (0.011 / 0.022) |
    | high, 9000 | 0.87 (83%) | 7.74 | −0.46 | +8.20 (1e-5 / 2e-5) |
    | val, 3000 (n=50) | 0.64 (42%) | 3.22 | 2.29 | +0.93 (0.09 / 0.17) |

  - **Why it fills more but costs more:** a passive order fills when the market trades through
    it (adverse selection) and sits unfilled when the market moves away (opportunity cost, the
    remainder marked at terminal mid). More volatility and a longer horizon raise both.
  - Exploratory, not pre-registered (4 cells × 7 offsets screened).
- **Two findings that matter beyond R-008:**
  1. **The old fill model had a second bias, in the opposite direction.** When price swept
     *through* a resting level, it counted only the visible size that vanished, which is
     exactly the queue ahead of us, so an order behind that queue almost never filled. The tape
     model credits volume that traded beyond our price. Instrumented check, offset −5 on val:
     46/50 episodes filled, every fill backed by real trades at or beyond the order's price
     (0 violations). So the old model was optimistic at the touch (R-006) and pessimistic on
     sweeps. The old 40.4% "structural ceiling" was really an artefact of that second bias.
  2. **L3's price offsets barely change the price.** The action space's ±5 ticks is ±$0.50 on
     ~$118k BTC, about ±0.04 bps. Every passive offset behaves almost identically, so L3's
     offset choice is mostly a queue-position choice, not a price choice. Worth deciding in the
     retrain design whether offsets should be in bps or wider (new open question, not yet in
     D1–D6).
- Probe script: `/tmp/review_checks/r008_probe.py` on the server (not in the repo); results
  in `r008_val.json` and `r008_grid.json` beside it.
- **Where:** `scripts/replace_value_probe.py` (`PassivePolicy`, lines 41-60; offset sweep
  `a_offsets = [-5, -4, -3, -2, -1, 0, 1]`, line 141; fixed `HORIZON_TICKS`, used at lines 101/137);
  finding stated in `docs/reports/l3_replace_value_probe.md:171,329-332` ("40.4% is therefore a
  structural ceiling for 'place once, then only HOLD,' not a point an [optimizer could improve on
  without changing strategy]").
- **What we saw:** no `PassivePolicy` configuration exceeds a 40.4% fill rate (offset=0),
  described in the probe report as a structural ceiling, not a sweep gap — but measured entirely
  on val's calm regime at the project's standard 3,000-tick horizon.
- **Possible effect (open question):** does patient placement away from the touch become viable
  in volatile conditions, or with a longer horizon, where price is more likely to return to the
  resting level within the episode? Unknown either way.
- **Proposed cheap test** (exploratory, training days, not a pre-registered result): reuse
  `PassivePolicy` (hand-written, no model, no training, no GPU) across
  - day pools: calm vs. high-volatility buckets, using the boundaries in
    `models/l2_day_conditions_train.csv` (columns: `split, day, day_return_bps, abs_return_bps,
    realized_vol_bps, mean_spread`) and the `env._files`-override pattern already used by
    `scripts/eval_l2_bucketed.py` (`restrict_to_dates`, `bucket_dates`)
  - `horizon_ticks`: 3000 vs. 9000
  - the existing 7 passive offsets

  Report fill rate and IS per cell. Never touch the test split.
- **Before running, confirm:** (i) day files contain enough consecutive ticks for a 9,000-tick
  episode, and (ii) nothing outside the policy assumes `horizon_ticks=3000` — the observation's
  elapsed-time fraction (`lob_execution_env.py:956-957`, `ticks_elapsed / horizon_ticks`) is
  itself horizon-generic, but that is only one call site and not an exhaustive check.
- **Date found:** 2026-09-23

## R-009 · `tick_interval_s=0.1` assumption unverified against real snapshot cadence

- **Status:** rejected (verified 2026-11-23 — the archive really is on a 100 ms grid)
- **Check (2026-11-23, read-only):** `diff(ts)` on three val days (2025-07-16, -24, 08-01):
  864,000–864,003 rows per 24 h; median 100 ms, p1–p99 96–104 ms, mean 100.0 ms, max 201 ms,
  at most one gap > 200 ms per day, none > 1 s, no non-increasing timestamps. `tick_interval_s=0.1`
  and the "~5 min"/"~60 s" framing are correct.
- **Where:** `src/envs/lob_execution_env.py:320` (`tick_interval_s: float = 0.1` constructor
  default); `:553-554` (`ticks_5s`/`ticks_60s` derived from it); `:1197` (`dt=self.tick_interval_s`,
  the value `r_inv` uses); `src/data/l2_capture_daemon.py:76` (live capture stream is literally
  named `depth@100ms` — the *live* capture path, not necessarily the same as the historical Bybit
  snapshot archive actually used for training/eval).
- **What we saw:** the environment assumes 0.1s per tick, which is what makes 3,000 ticks "~5
  minutes" and 600 ticks "~60s" throughout the docs (e.g. `PROJECT_FINAL_REPORT.md:431`,
  `PROJECT_ARCHITECTURE.md:68,773`). Whether 0.1s is only a constant used for reward scaling
  (`dt`), or the archive's snapshots are actually confirmed to sit on a fixed 100ms grid, has not
  been checked from the data itself.
- **Possible effect:** `dt` feeds `r_inv` directly (`r_inv = -lam * (1 + max(0, l1_risk_score)) *
  (qty_remaining/qty_total)**2 * dt`) — a mismatch between assumed and real tick spacing would
  scale `r_inv` incorrectly relative to the other reward terms, and would also mean the "~60s"/"~5
  minute" framing used throughout the docs is off by whatever the real ratio is.
- **How to check:** compute the real median (and spread) of the gap between consecutive ticks in
  a day file, directly from the archive's own timestamps.
- **Date found:** 2026-09-23

## R-010 · Reward-signal balance for L3 — never checked directly

- **Status:** confirmed — L3's own per-tick reward is dominated by `r_stale`
- **Check (2026-11-23, model run):** `_install_capture` from `analyze_l2_reward_components.py`
  reused unchanged, on a **plain** `LOBExecutionEnv` (L3's training setup, no L2 windows), 0
  recompute mismatches. Frozen L3, deterministic, 100 val seeds (mean 1,634 ticks, fill 0.907):

  | component | share of net | share of gross per-tick signal |
  |---|---|---|
  | `r_stale` | **91.7%** | **79.3%** |
  | terminal `-kappa·IS` | 1.8% | 9.8% (per-episode median 16%) |
  | `r_slip` | 0.8% | 5.9% |
  | `r_inv` | 4.1% | 3.5% |
  | `r_queue` | 1.6% | 1.4% |
  | `r_spread` | 0.1% | 0.1% |

  Net totals over the 100 episodes: `r_stale` −2,349 vs terminal IS −45.5. The same imbalance
  the L2 measurement found (85.6% / 6.9%) holds for L3's own reward, so L3's policy gradient is
  shaped mostly by staleness avoidance, not by the IS it is judged on. Under a uniform-random
  policy (rough early-training proxy; episodes last ~24 ticks because MARKET fills at once) the mix
  is r_queue 65% / terminal 29% / r_stale 1% — so the dominant term shifts during training.
- **Where:** `scripts/analyze_l2_reward_components.py` (`_install_capture`, lines 41-113, the
  monkeypatch that intercepts `lob_execution_env`'s local `step_reward` name binding — module
  docstring lines 1-16 explain why a name-binding patch, not a call-site edit, is required);
  `src/envs/l2_reward.py` docstring (states the measured figures and how they were produced);
  `docs/reports/PROJECT_FINAL_REPORT.md:237-249`; `docs/reports/l2_reward_redesign_proposal.md:
  13-15,255`; `src/envs/reward.py` (`RewardWeights.zeta: float = 0.06` default); `src/envs/
  lob_execution_env.py:1193` (L3's own `step_reward()` call site, unmodified by `l2_reward.py`).
- **What we saw:** `analyze_l2_reward_components.py` measured that **r_stale was 85.6% of L2's
  old (pre-redesign) net reward and terminal IS was 6.9%**, over 100 real val episodes — this
  measurement triggered the `l2_reward.py` potential-based redesign. Important nuance: that
  figure comes from `FrozenL3Wrapper` summing **L3's own raw `step_reward()`** over each 50-tick
  L2 decision window, on a *frozen* L3 checkpoint's eval rollouts — it is technically a
  decomposition of the same components L3 trains on, but run post-hoc on frozen-policy eval
  episodes at L2's window cadence, not on L3's own training rollouts. **No decomposition has been
  run against L3's own training process**, and L3 still trains on the unmodified six-component
  `step_reward()` (`l2_reward.py`'s own docstring: "This is NOT L3's reward — `src/envs/reward.py`'s
  own `step_reward()` is completely untouched by this file").
- **Rough scale check** (not a measurement, an order-of-magnitude sanity check): at the default
  `zeta=0.06` and a mid-episode normalized staleness of ~0.5, `r_stale` accrues roughly
  -0.03/tick; summed over a substantial fraction of a 3,000-tick episode this reaches the tens of
  reward units, against a terminal `kappa=1.0 * IS_total_bps` term that is typically single-digit
  bps — the same order-of-magnitude imbalance as the measured L2 figures, but not independently
  re-measured for L3's own training distribution.
- **Possible effect:** if L3's PPO training is dominated by shaping terms (`r_stale` chief among
  them) in the same proportion, its policy gradient may be shaped mostly by staleness avoidance
  rather than by the terminal IS objective it is ultimately evaluated on — the same wrong-reward-
  balance problem `l2_reward.py` was built to fix for L2, left unaddressed for L3.
- **How to check:** run the same component decomposition directly against L3 training/eval
  episodes — the monkeypatch pattern already in `analyze_l2_reward_components.py` intercepts
  `lob_execution_env`'s local `step_reward` binding and can be pointed at plain (unwrapped)
  `LOBExecutionEnv` rollouts instead of `FrozenL3Wrapper`'s L2-window aggregation.
- **Date found:** 2026-09-23

---

## R-011 · L2's two levers may be too weak for any L2 policy to beat the unsteered baseline

- **Status:** suspected, untested
- **Where:** `src/envs/wrappers.py:97-98` (`L2_ACTION_LOW = [0.0, 0.0]`, `L2_ACTION_HIGH =
  [2.0, 1.0]`), `:288-290` (target = `clip(twap_baseline * participation_mult, 0, 1)`; urgency
  passed straight through); `src/envs/lob_execution_env.py:946-957`
  (`_compute_l2_target_slice_ratio`, default = `ticks_elapsed / horizon_ticks`), `:999-1000`,
  `:1029` (obs idx 15/16); `src/envs/l2_reward.py` (potential-based terminal-IS reward);
  `src/train/train_l3.py` (`make_env`, no L2 wrapper). Related: R-001, R-003.
- **What we saw:** L2's reward was redesigned so that it telescopes exactly to
  `-kappa * terminal_IS_bps` (`l2_reward.py` docstring, pinned by `tests/test_l2_reward.py`'s
  telescoping test) — i.e. L2 is now trained 100% on the metric it is judged by — yet the final
  L2 still only ties or loses to frozen L3 unsteered at n=500 (README; final report §5). Both of
  L2's levers reach L3 **only as observation features**: `step()` never sizes or caps orders from
  the target (R-003), and urgency is idx 16. During L3's own training neither feature ever moved
  independently: idx 16 was constant 0.5 (R-001), and idx 15 was always exactly
  `ticks_elapsed / horizon_ticks`, i.e. a copy of elapsed time. So L3 has never been rewarded for
  responding to either one. On top of that the multiplier is capped at 2.0 and has zero effect at
  tick 0 (R-003).
- **Possible effect:** if L3's actions barely change across the full lever range, no L2 policy —
  however well rewarded — can steer execution enough to beat the baseline, and L2's tie is a
  property of the interface, not of L2's learning. If L3 does respond, the tie points elsewhere
  (L2's learning, data, or the noise floor).
- **How to check:** inference-only sensitivity probe on the frozen L3 (perturb obs idx 15 and 16
  across their full reachable range on recorded trajectories, measure action change), then, only
  if needed, a fixed-action grid through `FrozenL3Wrapper` to bound the IS range L2 could reach.
  Detail in REVIEW_PLAN.md.
- **Date found:** 2026-11-23
- **Check (2026-11-23, premise only):** `pytest tests/test_l2_reward.py` — the first 6 of 7 tests
  passed, including `test_potential_is_shaping_telescopes_exactly_on_real_episodes` (5 real val
  seeds, frozen L3). So L2's reward does sum to terminal IS: the reward fix is in place, and the
  tie is not a reward problem. The 7th test (`…scale_is_sane…`, a printed scale comparison,
  "not a pass/fail correctness gate" per its docstring) was cut off by the run's 25-minute
  timeout. In the existing val actions L2 does use its range: urgency is below 0.499 on 80.9% of
  decisions and above 0.501 on 19.0%; the multiplier sits at its 2.0 cap on 2.1% and near 0 on
  3.1%.
- **Probe result (2026-11-23) → status: confirmed in a revised form — the levers are not weak
  per tick, but no fixed setting of them moves mean IS.** Frozen L3, deterministic, val, paired
  seeds; harness reproduces the recorded `twap_passthrough` arm on 500/500 seeds bit-for-bit.
  - *One-tick sensitivity* (50 episodes, 76,446 ticks, same LSTM state, only obs 15/16 changed):
    share of ticks where L3's chosen action changes — urgency 0: 31.6%, urgency 1: 31.0%,
    target at multiplier 0: 29.3%, multiplier 2: 20.2%, both low: 41.7%, both high: 36.2%. Order
    type alone changes on 4–11%. L3 is clearly reading both inputs.
  - *Held-lever rollouts* (500 paired seeds × 7 fixed L2 actions through `FrozenL3Wrapper`):

    | fixed L2 action (mult, urgency) | IS mean | Δ vs neutral | paired t p | Wilcoxon p | fill | ticks | seeds unchanged |
    |---|---|---|---|---|---|---|---|
    | neutral (1.0, 0.5) | 1.024 | — | — | — | 0.919 | 1,589 | — |
    | urg 0 (1.0, 0.0) | 1.145 | +0.122 | 0.39 | 0.023 | 0.936 | 1,511 | 6.4% |
    | urg 1 (1.0, 1.0) | 1.173 | +0.149 | 0.27 | 0.21 | 0.910 | 1,676 | 4.4% |
    | mult 0 (0.0, 0.5) | 1.023 | −0.001 | 0.99 | 0.98 | 0.905 | 1,623 | 31.2% |
    | mult 2 (2.0, 0.5) | 1.058 | +0.034 | 0.60 | 0.14 | 0.923 | 1,563 | 34.2% |
    | both low (0.0, 0.0) | 1.161 | +0.138 | 0.36 | 0.071 | 0.918 | 1,594 | 5.8% |
    | both high (2.0, 1.0) | 0.980 | −0.044 | 0.74 | 0.95 | 0.905 | 1,706 | 3.8% |

    Reference on the same seeds (recorded): pure TWAP 0.889, final L2 1.169. No fixed setting
    differs from neutral after correcting for 12 tests, and none approaches TWAP. The unfinished-
    episode share stays at 11–16% in every arm, so the levers don't fix R-004 either.
  - *Reading:* the levers change individual episodes a lot (only 4–6% of seeds are unchanged
    under an urgency change), but in no consistent direction. They act like noise L2 can
    inject, not a control it can steer with. To beat the baseline L2 would have to learn which
    arbitrary response L3 gives in which state. A hindsight per-seed best of the 7 arms gives IS
    −0.34, but that's picking the luckiest perturbation after the fact, not something any policy
    can reach. This supports the chosen fix: retrain L3 so both inputs carry a meaning
    enforced by its reward.

## R-012 · A flat fee on every fill hides the maker/taker cost difference

- **Status:** confirmed (2026-11-25); fix implemented on `feat/l3-v2-retrain` as opt-in
  `maker_fee_bps` / `taker_fee_bps`.
- **Where:** `src/envs/reward.py` `compute_implementation_shortfall` (`fee_bps_per_fill`, a
  flagged simplification: one flat rate on every filled unit, default 1.0 bps).
- **What we saw:**
  - The first L3 v2 sweep (6 configs × 2M steps, tape fill model) beat TWAP by 0.6–0.9 bps on
    val (n=200, p < 1e-6). The diagnostics on 100 seeds showed how: every model became a pure
    *taker*, 87–100% of fill quantity at market or by capped IOC, holding at the D1 ceiling every
    window. TWAP fills 46% passively.
  - In this simulator taking liquidity is nearly free. BTC's spread is ~0.01 bps, and the flat
    fee charges passive and aggressive fills the same.
  - Repricing the SAME fills with Bybit's non-VIP perpetual fees (maker 0.02% = 2 bps, taker
    0.055% = 5.5 bps; Bybit fee page, regional/tier variation applies) reverses the result.
    Every config is worse than TWAP: +0.37 to +0.80 bps (S1 p ≈ 0.02; others p ≈ 1e-5 or below).
- **Effect:** with a flat fee, the passive-vs-aggressive trade-off at the heart of execution
  disappears. Any L3 trained on it learns a strategy that loses under real fees.
- **Not the cause (checked):** a deliberately pessimistic re-run (out-of-view queue = the whole
  visible side; beyond-depth sweep 3× steeper) left every config's advantage unchanged
  (−0.68 to −0.94 bps).
- **Date found:** 2026-11-25

## R-013 · Our own trades never move the replayed book (no persistent impact)

- **Status:** confirmed and modelled (2026-11-28). Opt-in impact model on `feat/l3-v2-retrain`
  (`env.impact`, `src/envs/market_impact.py`); results in REVIEW_PLAN, "Market impact".
- **Where:** `src/envs/lob_execution_env.py`. MARKET, crossing and IOC orders walk the visible
  book of one snapshot; the next snapshot is the historical one, as if our trade never happened.
- **What we saw:** the first v2 sweep's L3 takes liquidity every window. Repeated taking
  against an unchanged book under-penalises aggressive strategies, especially at the larger
  order sizes (up to 8× top-of-book depth).
- **Possible effect:** an optimistic bias for aggressive policies, on top of R-012. A simple
  temporary-impact model (e.g. consumed depth recovers over N ticks) would bound it.
- **How to check:** measure how much of each episode's quantity L3 takes from the touch level
  within a few ticks of a previous take at that level, and reprice those fills with a recovery
  model.
- **Date found:** 2026-11-25
- **Size (2026-11-28):** with square-root impact calibrated on train days (Y = 1.29), our own
  trading costs both TWAP and the system ~3.2–3.4 bps per episode on val, 6–8× the system's edge.
  The system's edge over TWAP shrinks from −0.40 to −0.28 bps but stays significant.

## R-014 · The dense IS reward is not the execution objective under discounting

- **Status:** confirmed (2026-11-25). Fix implemented on `feat/l3-v2-retrain` as opt-in
  `mtm_completion_mark` (sweep 3).
- **Where:**
  - `src/envs/l2_reward.py` `l2_potential`, used by the D6 dense reward in
    `src/envs/lob_execution_env.py`;
  - `configs/ppo_l3.yaml` (gamma 0.995, gae_lambda 0.95).
- **What we saw:**
  - **Unfilled quantity is valued at mid, with no cost of finishing.** So each step pays:
    - passive fill: −2 bps · x;
    - taker fill: −5.5 · x;
    - holding: 0.
  - **The sweep cost is discounted away.** The forced sweep (~12 bps per unit on val) appears
    only at the last tick, weighted by 0.995^(T−t).
    - A passive fill now beats waiting only within ~202 ticks of the end. A taker fill never does.
    - Measured: the discounted reward sum from t=0 is −0.1…−0.7, against an IS of 5–6 bps.
  - **The reward ranks policies wrongly.** On 40 val seeds, the sweep-2 S1 reward (discounted
    from t=0) ranks hold-then-sweep **best** of five scripted policies, though it is the worst on IS.
  - **Trained models follow it:**
    - S0, S1, S3 and S4 put trading off into the forced sweep (13–36% of the quantity);
    - none learns TWAP's passive-fill edge.
- **Effect:** the policy optimises the wrong objective. This is the main reason all sweep-2
  configs lose to TWAP by 0.45–1.07 bps.
- **Fix:** Φ also charges the remainder its cost of finishing now (taker fee plus the touch
  distance from mid; `touch` mode).
  - A passive fill then pays ≈ +3.5 bps · x at once; taker fills and waiting are ≈ 0.
  - The sum still telescopes to −κ·IS − Φ(0), and Φ(0) does not depend on the policy.
  - **Gate:** TWAP ranks best; at γ 0.999 the ranking equals IS's exactly.
  - **Variant tried:** `liquidation` (remainder marked at the forced-sweep price) ranks
    always-market above TWAP at γ 0.995, because the convex full-order mark rewards early taking.
    It is kept only as an opt-in.
- **Date found:** 2026-11-25

## R-015 · Staleness and cancel penalties punish resting orders

- **Status:** confirmed (2026-11-25). Sweep 3 turns these terms off (zeta = beta = gamma = 0).
- **Where:**
  - `src/envs/lob_execution_env.py` `_ticks_since_own_fill_norm` returns **1.0 before the first
    fill**;
  - `src/envs/reward.py` `r_stale = -zeta * that` while resting, and `r_queue` charges every cancel
    (−beta flat, plus a gamma term) regardless of order size.
- **What we saw:**
  - With zeta 0.01, a resting order costs about 0.5 per 50-tick window before any fill, against a
    maker saving of ~0.06 in that window.
  - Under the S2 reward, always-market scores +6.1 ± 0.4 above TWAP, while being +0.54 bps worse
    on IS. TWAP loses −4.2 per episode to r_queue (its slice-end cancels) and −2.3 to r_stale.
  - S2 converged to exactly the always-market IS (difference 0.009 ± 0.005).
- **Effect:** shaping that points toward taking liquidity, the opposite of what IS rewards.
- **Date found:** 2026-11-25

## R-016 · The forced sweep was reported as a time-limit truncation

- **Status:** fixed (2026-11-25) on `feat/l3-v2-retrain`. Only the `force_complete_at_horizon`
  branch changes, so legacy is unaffected.
- **Where:** `src/envs/lob_execution_env.py` `step()`. `terminated` was computed before the D4
  sweep emptied the inventory.
- **What we saw:**
  - The final step returned `terminated=False, truncated=True` with zero inventory.
  - sb3-contrib then bootstraps γ·V(terminal obs) from a state the value net never trains on.
    Episodes that finish early get no such term.
- **Effect:** value-target noise of unknown size.
- **Fix:** `terminated=True` after the sweep, with `truncated` kept True.
  - Checked on real data: rewards and IS are bit-identical, and only the flag changes on
    forced-sweep episodes.
- **Date found:** 2026-11-25

## R-017 · The bps offset grid has no useful passive price except the touch

- **Status:** confirmed, deferred (a revisit candidate after sweep 3, changed on its own).
- **Where:** `BPS_OFFSET_GRID` in `src/envs/lob_execution_env.py` (D7).
- **What we saw:**
  - At BTC ≈ 100k, 1 bps ≈ 100 ticks. The first passive step (−0.1 bps) is 10 ticks behind the
    touch, and −0.25…−2 bps are mostly outside the 20 visible levels (queue seeded).
  - Scripted resting at −0.1 / −0.25 bps loses 1.2 bps against TWAP.
  - 24–48% of the sweep-2 L3 placements were such deep orders.
  - The positive offsets (+0.1…+2 bps) all behave as market orders. HOLD, MARKET and LIMIT-while-
    resting ignore some action dimensions, so many of the 220 actions are aliases.
- **Possible fix:** passive offsets in ticks near the touch (0, −1, −2, −5 ticks) and a smaller
  action set.
- **Date found:** 2026-11-25

## R-018 · Per-tick decisions make passive fills almost impossible to discover

- **Status:** confirmed (2026-11-26). Change implemented on `feat/l3-v2-retrain` as opt-in
  `l3_decision_ticks` (D9, sweep 4).
- **Where:** the L3 action loop. One decision per 100 ms tick (`train_l3.py` `make_env`,
  `FrozenL3Wrapper`).
- **What we saw:**
  - **Sweep 3** fixed the reward (R-014), and the gate ranks resting best. Yet all six arms
    stayed near-pure takers: 0.2–8% maker vs TWAP's 45%, losing 0.64–0.77 bps.
  - **Why exploration fails:**
    - A passive order keeps its queue place only if HOLD (or a no-op LIMIT) is chosen tick
      after tick;
    - MARKET or CANCEL_REPLACE destroys it;
    - TWAP's median wait for a first passive fill is ~35 ticks.
  - **Exploration gate** (sweep-3 T1 env, 40 val seeds, untrained policies):

    | Policy | Maker share | Orders that ever fill | Median order life |
    |---|---|---|---|
    | random, every tick | 0.3% | 1.3% | 2.5 ticks |
    | random, every 10 ticks | 4.1% | 13.9% | 16 ticks |
    | fresh PPO, every tick | 0.2% | 1.2% | 2.5 ticks |
    | fresh PPO, every 10 ticks | 3.6% | 11.0% | 15 ticks |

- **Effect:** the +3.5 bps passive-fill reward is almost never experienced, so learning settles
  on taking liquidity (≈ 0 reward, always available). Per-tick decisions also give only ~667
  episodes per 2M steps.
- **Change:** L3 acts every k ticks and the env HOLDs in between (`DecisionInterval`;
  FrozenL3Wrapper serves with the same cadence). k=1 is unchanged and bit-identical.
- **Date found:** 2026-11-26

## R-019 · Three observation features are normalised with statistics of the future

- **Status:** confirmed (2026-11-26). **Fixed (2026-11-27)** as opt-in env switch `causal_obs_norm`;
  every config from here on sets it. Every L3 and L2 trained before the fix, including the
  original frozen ones, trained and evaluated with the leak.
- **Where:** `src/envs/lob_execution_env.py`.
  - **obs idx 3 `mid_return_1s_z`:** z-scored with `_ret1s_mean/_ret1s_std`, computed in `reset()`
    over `legacy_ticks` = lookback + the **whole episode window**.
  - **obs idx 4 `mid_return_5s_z` and idx 5 `realized_vol_60s_z`:** z-scored with means and stds
    over the full `self._ticks` (buffer + whole episode), in `_precompute_feature_series`.
  - The module calls these "local (per-episode-window) normalization stats". The other z-scored
    features use trailing windows.
- **Why it leaks:** the mean 1 s / 5 s return over the episode is essentially the episode's
  future drift, so every observation carries a "where price ends up" offset. idx 5 leaks the
  episode's future volatility level.
- **What we saw** (signal check, train-split days, fit Feb–May / test Jun–Jul 2025):
  - **The per-episode means alone** predict the mid move 300 / 500 ticks ahead with corr
    0.32 / 0.40 (top-vs-bottom decile 3.7 / 6.0 bps). That is better than all 42 features with
    the leak removed.
  - **Replacing idx 3/4/5 by their honest trailing values** drops the 300 / 500-tick
    predictability from corr 0.27 / 0.29 to 0.14 / 0.07. The 50-tick predictability (0.28) and
    the passive-fill AUC (0.84) are unchanged, so those are genuine.
  - **A scripted signal-aware TWAP** built on the leaky features "beat" TWAP on val by
    −0.22 ± 0.07 bps (n=500). Rebuilt on clean features and re-tuned the same way: −0.05 ± 0.06
    (p 0.42), no edge.
- **Effect:**
  - Any model can learn to read future drift from these three inputs and look good in
    backtests only.
  - The sweep 1–4 L3s lost to TWAP anyway, so no false win was reported from them, but their
    results were produced with leaky inputs.
- **Fix:** normalise idx 3/4/5 with trailing windows (or fixed constants estimated on training
  days), like the other features. This changes the observations, so every model must be
  retrained afterwards.
- **Date found:** 2026-11-26
- **Fix details (2026-11-27):**
  - **With `causal_obs_norm: true`:** idx 3/4/5 use trailing 60 s rolling mean/std;
    `spread_p95` and `ref_depth` (order sizing) use only the pre-episode buffer; the buffer is
    doubled to 120 s so idx 5's statistics are warmed up at the episode start.
  - **Tests:**
    - a future-invariance test rewrites every row and trade after a cut and requires identical
      observations and order size up to the cut (it fails with the switch off, as it should);
    - a formula check.
  - **Independent review:** found no remaining look-ahead. Its real-data check ran mixed actions
    with the future rewritten: observations, rewards, fills, info and `qty_total` were
    bit-identical up to the cut.
  - **Real-data validation:** 300-tick predictability from the obs falls from corr 0.27 to 0.135
    (the clean level).
  - **Legacy (switch off):** bit-identical to master.
  - **Old scripts** that build `LOBExecutionEnv` directly (`eval_l2_*`, `analyze_predictability`)
    still get the default False.

## R-020 · The proportional-cancel step can remove more queue than was cancelled

- **Status:** fixed (2026-11-28). Found by the independent review of the impact model.
- **Where:** `src/envs/matching_engine.py` `update_queue`:
  `cancel_effective = v_cancel * q_ahead / q_p_before`.
- **What we saw:** whenever `q_ahead > q_p_before` (e.g. after the out-of-view queue seed, D7)
  the ratio exceeds 1, so more queue ahead is removed than was cancelled. On 12 tune seeds:
  TWAP had 19 such events removing 38.8 BTC of extra queue (of 633 BTC of cancels); the re-peg
  system had none.
- **Effect:** slightly flatters TWAP (the benchmark), so it makes the system's measured edge a
  little conservative.
- **Fix:** the ratio is capped at 1 (`min(1, q_ahead / q_p_before)`); test
  `test_cancel_share_capped_when_queue_ahead_exceeds_level_size`.
- **Size of the change (tune days, the same 300 seeds as the impact tune run):** TWAP IS rose
  by 0.015 bps and the system was identical to the decimal, so B - A went from -0.213 to -0.228
  (impact off) and from -0.153 to -0.166 (I1). That is about 0.1 SE. Val was not re-run: the
  recorded val numbers (-0.40 off, -0.28 under I1) are slightly conservative for the system.
- **Date found:** 2026-11-28

## R-021 · The re-peg edge was described backwards: it is stale-quote avoidance, and latency-sensitive

- **Status:** confirmed (2026-11-30, T3 analysis on tune and val, exploratory). Docs corrected; the
  latency test (T1) is the open consequence.
- **Where:** the explanation of the edge in `README.md`, the beginner report and REVIEW_PLAN's re-peg
  entries ("TWAP leaves its order stranded when price moves away and later pays the taker top-up").
- **What we saw:** splitting the recorded paired B − A by the price drift inside each episode:
  - price moved our way: −1.42 (tune) / −1.88 (val) bps, the system much cheaper;
  - flat: ≈ 0;
  - price moved against us: +0.81 / +0.87, the system *more expensive*.
  A fill-level replay on tune shows why: in favourable drift TWAP's resting order keeps trading at
  the old price (a stale quote), while the re-peg order follows the market. In adverse drift the
  re-peg order chases the price and TWAP's stranded order still fills on dips.
- **Effect:** the result itself is unchanged; its explanation and its risk profile change. Real stale
  quotes are picked off within milliseconds, so the winning half of the edge depends on reacting
  faster than other traders. Our simulator reacts at the next 100 ms snapshot with zero latency.
- **Fix:** explanation corrected; quantified with T1 (2026-11-30, REVIEW_PLAN "T1, order latency"): with
  100 / 200 ms order latency the val edge is −0.40 / −0.36 bps (3.3 / 3.1 day-clustered SE, impact off),
  so the pre-registered rule passes. With impact it holds at 100 ms (2.2 SE) but not at 200 ms (1.8 SE).
- **Refined by T2 (2026-11-30):** on price alone the drift gains and losses roughly cancel (val price part
  −0.07 ± 0.09 bps without impact, +0.12 with impact); the net edge is the fee saving from a 7–12 point
  higher maker share. It therefore needs a maker/taker fee gap of more than about 1–1.7 bps once impact
  is modelled.
- **Date found:** 2026-11-30

## R-022 · The TWAP baseline front-loads: it is not an even schedule

- **Status:** confirmed (2026-12-01, T14 design checks on FIT days). The headline is kept and footnoted; a
  same-schedule TWAP is now reported as the stricter benchmark (T14, T6).
- **Where:** `scripts/phase2a_sanity_suite.py` (`TWAPPolicy`); every "vs TWAP" number in the README and
  REVIEW_PLAN.
- **What we saw:** `TWAPPolicy` picks each slice from the executor's size grid (`SIZE_FRACTIONS` = 20 / 40 / 60
  / 80 / 100% of what is left). The smallest choice, 20% of the remainder, is larger than an even slice for most
  of the horizon, so it runs ahead of schedule. Filled share at 25 / 50 / 75% of the horizon:
  - 5 min, `n_slices = 10`: 0.38 / 0.73 / 0.97 (system B: 0.23 / 0.51 / 0.76);
  - 1 h, `n_slices = 60`: 0.99 / 1.00 / 1.00 (B: 0.26 / 0.52 / 0.77).
- **Effect:** at 5 minutes "system vs TWAP" mixes timing with execution. Separated with a same-schedule TWAP
  (the naive executor that never re-pegs, on exactly B's schedule): B − same-schedule TWAP = −0.36 bps
  (7.9 SE) vs B − TWAPPolicy = −0.26 (CI −0.43 to −0.10) on the same 500 fresh val episodes (T6 val run). So the
  defect does not inflate the headline; it slightly understates it. At 1 hour `TWAPPolicy` is effectively
  "finish in the first 15 minutes", a different strategy, so T14 benchmarks against the same-schedule TWAP.
- **Fix:** README footnote under the results table; T14 and T6 report both baselines. The baseline code is
  unchanged, so older results stay reproducible.
- **Date found:** 2026-12-01

## R-023 · Crossed resting orders escaped their fills

- **Status:** confirmed and fixed (opt-in `cross_fill`, 2026-12-03, T8). Found by the independent behaviour
  reviewer of the T7 audit. Case-study timelines showed resting orders sitting on the wrong side of the
  market.
- **Where:** `src/envs/lob_execution_env.py`, `_tape_fill_inputs` / `_evolve_resting`. A resting order filled
  only from printed taker trades on its own side at or through its price.
- **What we saw** (FIT-b, n 200, the re-peg system and W20):
  - when the historical book moved through our resting price without a printed trade reaching it, the order
    stayed resting, crossed;
  - this was the case in 19–24% of ticks, about 12 times per order, for 2 s typically (p90 13–17 s);
  - in 15–18% of these spells the price came back and the order escaped unfilled, although in a real market
    the crossing quote would have traded with it;
  - taker trades on the other side that printed at or through our price, proving a crossing between
    snapshots, were also ignored.
- **Effect** (tune re-test, n 1000, REVIEW_PLAN "T8 stage 1"):
  - it hit TWAP more than the re-peg system, so it inflated the headline: B − TWAP is −0.297 under the old
    model and −0.125 (2.7 SE) under realistic fills, and +0.03 with impact;
  - the waiting rule W20 keeps a robust edge (−0.36 vs TWAP), and PPO adds −0.09 (report only);
  - every earlier number measured under the old model (headline, T1–T6, T14) is affected in size. The val
    headline in the README is now marked as superseded.
- **Fix:** `cross_fill: depth` (`configs/system_v3.yaml`). The crossing liquidity (opposite visible size at or
  through our price, counted once per crossing, plus opposite taker trades through our price) trades with the
  orders at our price, queue ahead first, then us. `full` is a stress setting. Default `off`, so old results
  stay reproducible.
- **Date found:** 2026-12-03
