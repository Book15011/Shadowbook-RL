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
| R-006 | **Confirmed and sized** (Bybit trade tape, 2026-11-24): ≥94% of near-touch "trade" volume is cancels; the sim's near-touch trade volume is ~11× the market's whole daily volume | Fix: **tape-driven (decided 2026-11-24)**; tape for all 441 days installed and verified; design in R-006 Stage 2 |
| R-007 | Confirmed as stated | — |
| R-008 | **Answered (2026-11-24): no.** On the tape model, passive placement fills far more in volatile/longer cells but costs more than TWAP in all 4 cells (p < 0.03). Also found the old model's opposite bias on sweeps, and that ±5 ticks is only ±0.04 bps (see REVIEW_LOG) | Offset scale → new retrain design question (D7) |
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

### L3 retrain bundle: design proposal (draft 2026-11-24; needs agreement before any code)

**Order of work:**
1. Tape-driven fill fix (R-006) and its checks.
2. New TWAP baseline.
3. R-008 probe.
4. This bundle.
5. L3 retrain.
6. L2 retrain.

Steps 1–3 come first because the reward weights below have to be tuned against the corrected
fill rates. Training L3 earlier would waste a long run. The code for this bundle can be written
and unit-tested while steps 1–3 run, once the decisions below are agreed.

**Principle (R-001/R-011):** urgency and target must change what is *optimal* for L3, not just
appear in its observation. Making them inputs to the objective turns L3 into a goal-conditioned
executor: one policy that is right for every (target, urgency) L2 can send.
- *Not* potential-based shaping: that leaves the optimal policy unchanged by design, so L3 would
  still have no reason to follow L2. Potential-based shaping is the right tool for R-010 (making
  IS reach L3 earlier), not for this.

Decisions to make together:

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | What the target means | (a) soft penalty for lagging behind it; (b) (a) plus a hard ceiling: orders are sized so fills can't run more than a band ahead of the target; (c) a hard band on both sides | **(b)**. Lagging costs reward in proportion to urgency, and running far ahead is blocked mechanically. This makes L2's multiplier a real lever (R-011) without a second obedience weight to tune. |
| D2 | What urgency means | (a) scales the lag/inventory penalty, `λ_eff = λ·4^(2u−1)` (0.25× at u=0, 1× at 0.5, 4× at 1); (b) caps how passive L3 may be (max price offset) | **(a)**. It is the standard risk-aversion knob (Almgren–Chriss style), stays continuous and keeps L3 free to choose tactics. (b) hard-codes tactics. |
| D3 | The lag/inventory term itself (R-004) | Replace `r_inv`'s constant-`dt` inventory² with a schedule-lag term `−λ_eff·((target − filled)/Q)₊²` per tick | **Yes**. Deadline pressure then comes from the target reaching 1 near the horizon, not from a separate clock. |
| D4 | End of horizon (R-004: 15% of episodes unfinished) | (a) force completion with a market sweep at the horizon (what real execution algos do); (b) keep the current terminal IS penalty only | **(a)**. It removes the "leave it unfinished" failure mode and makes IS comparable across policies. |
| D5 | What L3 sees during training | A synthetic L2 that, every 50 ticks, samples `m ~ U[0,2]`, `u ~ U[0,1]` and builds the target with the **same function** the L2 wrapper uses (end-of-window, R-003). 20% of episodes stay neutral (m=1, u=0.5). | **Yes**. One shared function rules out any train/serve mismatch. |
| D6 | Rebalance (R-010/R-005) | Lower `zeta` so `r_stale` stops being 92% of the reward. Add potential-based IS shaping (as already done for L2 in `l2_reward.py`). Re-check `r_queue`'s share early in training. | Weights chosen by a short sweep on the fixed sim (R-007), comparing component shares and val IS. Not set by judgment alone. |

**D7 (added 2026-11-24, from R-008):** L3's price offsets span only ±5 ticks, which is
±$0.50 or about ±0.04 bps on BTC, so every passive offset prices almost identically. Options:
(a) keep ticks; (b) express offsets in bps (e.g. −2…+2 bps); (c) keep ticks but add a coarser
"how far behind the touch" choice. Recommendation: **(b)**, so the price lever L3 learns is
economically meaningful. It changes the action space, so it belongs in this one retrain.

**Starting choices agreed with the user (2026-11-24). Provisional, not final.** The user's
words: neither of us can say in advance which will work, so these are the first configuration
to test. Any of them can be revisited once results are in, using the alternatives in the table
above as the fallbacks.
- **What triggers a revisit:** the D6 sweep and the acceptance checks below. Example triggers:
  - L2's levers don't produce consistent, significant effects (D1, D2, D5);
  - neutral L3 is worse than TWAP on the tape sim (D3, D4, D6, D7);
  - unfinished episodes or end-of-horizon sweeps carry an outsized share of IS (D3, D4);
  - one reward component still dominates (D6).
- **Change one decision at a time where possible**, so the cause of a change stays readable.

The starting choices:

| # | Decision |
|---|---|
| D1 | **Lag penalty + ceiling** (user delegated the choice; fallback rule below) |
| D2 | **Urgency scales the lag penalty**, `λ_eff = λ·4^(2u−1)` |
| D3 | **Schedule-lag term replaces `r_inv`** |
| D4 | **Force-complete at the horizon** (market sweep of the remainder), keeping D3's lag penalty as planning pressure (user delegated the choice) |
| D5 | **Random synthetic L2 during L3 training** (shared target function, 20% neutral episodes) |
| D6 | **Short weight sweep first**, then one long run |
| D7 | **Offsets in bps** (e.g. −2…+2 bps from the touch) |

Why D1 and D4, which the user asked me to choose with support from the literature:
- **D1.** Splitting "how much" (a schedule) from "how" (RL execution) is the standard
  hierarchical setup:
  - Hendricks & Wilcox (2014) have an RL agent choose how much of an Almgren–Chriss schedule to
    trade.
  - Nevmyvaka, Feng & Kearns (2006) have RL choose limit-order placement for a fixed parent
    order within a fixed horizon.

  The ceiling makes L2's multiplier binding without a second obedience weight.
  **Fallback rule (user: "if it does not work, try the other"):** if the acceptance checks below
  fail, retry with (a) soft lag penalty only, then (c) a hard band on both sides.
- **D4.** Both reference papers liquidate the remainder at market at the end:
  - Nevmyvaka et al. (2006), RL formulation, "Rewards": inventory left at time H is executed at
    market prices.
  - Ning, Lin & Jaimungal (2021, arXiv 1812.06600), §4.5: an extra final step liquidates all
    remaining shares, with the same quadratic impact penalty.

  On the user's worry that a forced sweep could reward luck: end-of-horizon price moves help or
  hurt whatever is still held under *either* scheme, and are zero-mean over episodes, so they
  cannot be learned as a strategy. Today's mid-price mark charges leftover no spread or impact.
  That makes *not finishing* look cheaper than finishing, the likely driver of the 9–15%
  unfinished episodes. The forced sweep charges the real cost, and D3's lag penalty keeps the
  pressure to plan and finish on time throughout the episode.

**Implementation status (2026-11-24, branch `feat/l3-v2-retrain`, not merged):**
- **Commits:**
  - `055c69e`: D1–D8 as opt-in switches, plus the shared `l2_target`, `SyntheticL2`, the env
    config (`configs/env_l3_v2.yaml`, `src/envs/env_config.py`) and
    `train_l3 --env-config/--cache-days`;
  - next commit: `scripts/eval_l3_v2.py` (paired TWAP vs L3 under 7 fixed L2 arms, forced-sweep
    share, reward-component shares).
- **Checks:**
  - **All switches off:** bit-identical to master on 20 real val episodes, and on 50 seeds × 4
    arms of the n=500 re-baseline (0/200 differ).
  - **Tests:** 26 new tests pass. The full suite matches master; the only failures are the same
    4 pre-existing ones (download and book-capture tests).
  - **TWAP shadow = real TWAP** with all switches on.
- **Smoke run:** 20k steps on the v2 config, then the eval script on it, end to end.
  - Training speed ~300 env steps/s with 8 envs, so 2M steps ≈ 2 h.
  - At 20k steps `r_queue` is ~80% of the reward signal (the early-training pattern from R-005;
    sweep S5 drops it).
  - The levers already act mechanically, e.g. mult 0 → target 0 → the ceiling blocks trading →
    95% of the order is swept at the end.
- **Independent review (2026-11-24),** before any sweep compute. Two fresh reviewers worked
  separately: one on the env/reward logic, one on the training/eval wiring. Every finding was
  checked against the code. Confirmed and fixed:
  - **The saved env config ignored CLI `--reward-*` overrides.** It now records the exact
    reward weights used.
  - **The eval's reward-share table compared per-tick gross terms with the episode's net IS.**
    It now measures the dense IS increment per tick too. Result: in the 20k-step smoke run, the
    "r_queue ≈ 80%" reading was partly this artefact. In the 8k-step re-run, IS is 64% of the
    signal, lag 23%, staleness 11%.
  - **First-observation mismatch.** SyntheticL2 set the target before reset, so training saw a
    different first observation than FrozenL3Wrapper gives at serving time. It now matches.
  - **Eval wrapped L3 in a synthetic L2 even when the config disabled it.**
  - **Horizon and window were hard-coded in eval.** They now come from config, and mismatched
    windows are rejected.
  - **Forced sweep fills skipped `r_slip`** when dense IS was off, which made waiting for the
    sweep look cheap.
  - **Quantity beyond visible depth was priced at the 20th level,** a cheap exit. It is now
    priced by extending the book at the visible density.
  - **Out-of-view queue estimate was never corrected** once the level became visible.
  - **The ceiling did not trim already-resting orders when L2 lowered its target,** and could
    place dust orders.
  - **The lag reference ramped down from the old target** when L2 lowered it.
  - **Safety gaps:**
    - a run config could be overwritten with a different one;
    - resume and warm-start did not check the source run's config;
    - a stale config could be paired with a canonical model;
    - checkpoint/VecNormalize pairs were not checked;
    - the env config had no type checks (YAML reads `1e-2` as a string);
    - the cache limit did not reach the eval env.
  - **`train_l2.py`** now refuses an L3 v2 checkpoint, until the L2 plan wires the config through.

  Rejected after checking:
  - "FrozenL3Wrapper shows a stale target at reset": its `reset()` clears the target and
    urgency first.
  - "TWAP shadow diverges with the ceiling": it needed a target set before reset, which the
    SyntheticL2 fix removes.

  After the fixes:
  - 39 L3 v2 tests pass (13 new, covering the fixes and the test gaps the reviewers found).
  - Full suite: 239 passed, with the same 4 pre-existing failures as master.
  - All switches off: still bit-identical to master (0/20 episodes, 0/200 re-baseline results).
  - The smoke train and eval re-ran end to end.
  - Reusing a run name with a different config is refused.

**Sweep 1 (2026-11-24/25; configs/sweep, flat 1 bps fee), result: superseded by R-012.**
- **Setup:** 6 configs × 2M steps; val n=200 paired; TWAP 1.772 bps in the same env.
- **Headline:** L3 neutral 0.970–1.142 bps, i.e. 0.63–0.80 bps better than TWAP (p < 1e-6
  everywhere). IS is 88–100% of the reward signal.
- **Diagnostics (100 seeds):**
  - **Robust to the modelling shortcuts:** the pessimistic queue/sweep re-run changed nothing.
  - **L3 follows L2's multiplier:** completion takes 1,425 ticks at mult 2, ~1,900 at 1.5,
    ~2,850 at neutral and the full horizon at 0.5. S0/S3/S4/S5 track within ~0.05 of the target.
  - **Urgency is inert,** because L3 sits at the ceiling and is never behind.
  - **Every model is a pure taker,** and with real maker/taker fees all six lose to TWAP
    (R-012). So mean-IS lever tests were the wrong acceptance check: under zero-drift prices,
    pace changes risk more than mean cost. Lever acceptance now uses tracking error and
    completion time (scripts/eval_l3_v2.py plus the sweep diagnostics).
- **Next:** sweep 2 (configs/sweep2) = the same six reward variants with
  `maker_fee_bps: 2.0`, `taker_fee_bps: 5.5` (Bybit non-VIP perpetuals). Provisional, like D1–D7:
  the user's own fee tier can replace these values.

**Sweep 2 (2026-11-25; configs/sweep2, maker 2 / taker 5.5 bps): every config loses.**

Val n=200, paired; TWAP 4.70 bps. Columns: neutral L3 − TWAP, p (t-test), share of quantity filled by the forced sweep.

| Config | L3 − TWAP | p | Forced share |
|---|---|---|---|
| S0 | +0.45 | 0.04 | 13.5% |
| S1 | +0.97 | 5e-4 | — |
| S2 | +0.77 | 4e-14 | 0% |
| S3 | +0.87 | 0.004 | — |
| S4 | +1.07 | 4e-5 | 36% |
| S5 | +0.65 | 2e-10 | 0.5% |

- **Urgency is inert** (< 0.2 bps, not significant).
- **Two independent reviews** (a code/equation audit and forensics on 60 seeds; scripts in `/tmp/review_checks/{audit_agent,forensics}/`) found no fee, fill or IS bug. Maker flags are right on every path, and the IS components and the dense sum close exactly.
- **What the models do:** two failure modes.
  - **Pure taker** (S2, S5): 0.3% maker, fees 5.5 vs TWAP's 3.9. Identical to a scripted always-market policy.
  - **Procrastinate into the forced sweep** (S0, S1, S3, S4): the sweep costs ~12 bps per unit.

  TWAP fills 46% passively and nets ~2.2 bps per passive unit after adverse selection; no L3 learned that.
- **Causes** (REVIEW_LOG R-014…R-017):
  - **Main: the reward was not the objective** (R-014, R-015).
  - **Secondary: training.**
    - Only ~667 episodes.
    - Large updates: clip_fraction rises to 0.38.
    - Deterministic decoding of a high-entropy policy costs +0.1 to +0.55 bps.
  - **Small: the terminal flag** (R-016).
  - **Not the ceiling:** TWAP run under it costs +0.035 ± 0.21. Removing the ceiling makes the L3s worse.

**Sweep 3 (planned 2026-11-25; configs/sweep3): fix the reward first.**
- **Code (opt-in; defaults unchanged):**
  - `mtm_completion_mark` (R-014): the dense potential charges unfilled quantity the cost of finishing it now. `touch` = taker fill at the touch; `liquidation` = the forced-sweep price walk. Φ(0) is set at reset, so the sum telescopes to −κ·IS − Φ(0).
  - `terminated=True` after the forced sweep (R-016).
  - The eval adds `--stochastic` and maker/taker/forced shares.
- **Checks:**
  - 55/55 L3 v2 tests pass. The full suite has only the 4 failures that also fail on master.
  - Legacy is bit-identical to master (0/20 episodes, 0/200 re-baseline results).
  - Sweep-2 configs are bit-identical to f27346e in reward and IS (12 real episodes). Only `terminated` changes, on the 6 forced-sweep episodes.
- **Pre-training gate** (40 val seeds, scripted policies, return discounted from t=0):
  - **Old S1 reward fails:** at γ 0.995 it ranks hold-then-sweep *best*, though that policy is the worst on IS.
  - **`touch` passes:** TWAP ranks best. At γ 0.999 the ranking equals IS's exactly, with or without lag.
  - **`liquidation` fails:** at γ 0.995 it ranks always-market above TWAP. Marking the whole order at the convex sweep price rewards early taking. It is dropped from the sweep but kept in the code.
- **Arms** (6 × 2M steps; all shaping off; S1 env):

  | Arm | Reward | PPO |
  |---|---|---|
  | T0 | IS, touch | γ 0.995 |
  | T1 | IS + lag, touch | γ 0.995 |
  | T2 | IS, touch | γ 0.999 |
  | T3 | IS + lag, touch | γ 0.999 |
  | T4 | IS + lag, touch | lr 1e-4 |
  | T5 | T1 | seed 1042 (seed noise) |

- **Independent review (2026-11-25), before the sweep:** no bug that would invalidate the sweep.
  - **Fixed:**
    - **The seed-noise arm would have shared most of its data with T1.** SB3 seeds worker i with seed + i, so seeds 42 and 43 share 7 of 8 episode streams. T5 now uses seed 1042.
    - **The completion mark could be set without forced completion,** which breaks the telescoping. It is now rejected (env and config).
  - **Watch item:** `touch` still shows the forced sweep's *depth* cost only at the last tick. Liquidation minus touch, measured on 40 val seeds for the full remainder: median 0.8–1.4 bps, p90 4–5 bps, which is the size of the TWAP gap. If procrastination returns on large orders, revisit the mark (for example, price only the depth beyond about one level, or the remainder spread over the windows left).
  - **Noted:**
    - The γ, lr and seed of each run are recorded only in its config description and run name.
- **Result (2026-11-25, commit d88cf18): the reward fix worked, but every arm still loses.**

  Val n=200, paired; TWAP 4.70 bps with 45% maker. Columns: L3 − TWAP (deterministic / stochastic decoding), then the maker share of L3's quantity (deterministic).

  | Arm | Det | Stoch | Maker |
  |---|---|---|---|
  | T0 | +0.75 | +0.77 | 1.7% |
  | T1 | +0.76 | +0.76 | 0.6% |
  | T2 | +0.66 | +0.75 | 6.9% |
  | T3 | +0.68 | +0.76 | 4.2% |
  | T4 | +0.64 | +0.75 | 8.0% |
  | T5 | +0.77 | +0.77 | 0.2% |

  p < 1e-6 everywhere.
  - **Fixed:**
    - **Procrastination is gone:** forced share ≈ 0–3%, down from 13–36%.
    - **L3 follows the multiplier:** completion at tick 1,430–1,690 with mult 2, ~1,900–2,100 with 1.5, ~2,850–2,950 at neutral, and the full horizon with 0.5. Tracking error is ~0.05.
    - **The pessimistic fill model changes nothing,** and the seed spread (T1 vs T5) is 0.01 bps.
  - **Not fixed:**
    - **Every arm is still a near-pure taker.** Only γ 0.999 (T2, T3) and lr 1e-4 (T4) raise the maker share a little.
    - **Urgency is still inert.**
  - **Reading:** the reward now ranks resting best (gate), so the obstacle is exploration and action design (R-018). This led to D9, the L3 decision interval (sweep 4).

**Sweep 4 (planned 2026-11-26; configs/sweep4): D9, L3 decides every k ticks.**
- **Code (opt-in; k=1 = unchanged):**
  - `src/envs/decision_interval.py` `DecisionInterval(env, k)`: the action on the first tick of each block, then HOLD; rewards summed.
  - Env config top-level `l3_decision_ticks` (must divide the 50-tick window).
  - `train_l3` applies it after the synthetic L2, in both training and its val callback.
  - `FrozenL3Wrapper(l3_decision_ticks=k)` serves with the same cadence, and `eval_l3_v2` passes k from the saved config.
- **Checks:**
  - 86 tests pass (L3 v2, wrappers, train_l3; 6 new). The full suite has only the 4 failures that also fail on master.
  - Legacy is bit-identical to master (0/20, 0/200).
  - The sweep-3 T1 eval reproduces exactly through the k=1 path (0/96).
  - Exploration gate passed (R-018): about 10× more passive fills for untrained policies at k=10.
- **Arms:** sweep-3 T1 reward (touch + lag) unless noted; γ per decision = 0.999^k, so every arm keeps the ~1000-tick horizon that passed the reward gate.

  | Arm | k | Change | Decisions | Ticks |
  |---|---|---|---|---|
  | V1 | 10 | — (control: sweep-3 T3) | 600k | 6M |
  | V2 | 10 | T0 reward (no lag) | 600k | 6M |
  | V3 | 5 | — | 800k | 4M |
  | V4 | 25 | — | 320k | 8M |
  | V5 | 10 | lr 1e-4 | 600k | 6M |
  | V6 | 10 | seed 1042 | 600k | 6M |

  The budgets give roughly equal wall time per arm (smoke: ~75 decisions/s at k=10). That is still ~2,000 episodes per arm, against ~667 in sweep 3.
- **Independent review (2026-11-26):** no bug in the D9 path.
  - **Verified on real data:** for k = 5, 10 and 25, the training stack and FrozenL3Wrapper feed identical observations to the policy, give identical fills and identical IS, and handle episodes ending mid-block.
  - **Fixed:**
    - the diagnostics now count action shares per decision, not per tick (otherwise they are ≤ 1/k);
    - `train_l2` passes k through (that path is unreachable for v2 checkpoints today).
  - **Noted confound:** `gae_lambda` 0.95 now applies per decision, so the advantage horizon grows with k: ~91 / 168 / 339 ticks at k = 5 / 10 / 25.
- **Result (2026-11-26, commit 22cbf36): D9 helps only marginally; every arm still loses.**

  Val n=200, paired; TWAP 4.70 bps with 45% maker. Columns: L3 − TWAP (deterministic / stochastic), maker share (deterministic), forced share (deterministic).

  | Arm | Det | Stoch | Maker | Forced |
  |---|---|---|---|---|
  | V1 (k10) | +0.73 | +0.72 | 2.4% | 0.3% |
  | V2 (k10, no lag) | +0.59 | +0.65 | 10.4% | 6.1% |
  | V3 (k5) | +0.64 | +0.72 | 6.2% | 2.3% |
  | V4 (k25) | +0.87 | +0.63 | 4.6% | 8.3% |
  | V5 (k10, lr 1e-4) | +0.66 | +0.70 | 4.7% | 0.3% |
  | V6 (k10, seed 1042) | +0.64 | +0.69 | 5.8% | 1.2% |

  p < 0.003 everywhere.
  - **Compared with sweep 3:** the gap is about the same (+0.64…+0.77 then) and maker share only slightly higher (≤ 8% then). The V1-vs-V6 seed spread is 0.09 bps.
  - **The best maker share (V2) comes with costs:**
    - it is the arm most hurt by the pessimistic fill model (+0.29 bps);
    - it stops following the multiplier: completion at tick 2,225 with mult 2, against ~1,500 for the lag arms.
  - **V4 (k25) is unstable** and barely follows the multiplier.
  - **Urgency is still inert** in the lag arms.
  - **Reading:** more passive-fill experience (gate: ~10×) is not enough. Training from scratch still converges to taking liquidity. Per the plan, the next single change is a warm start: imitate TWAP-under-ceiling (+0.035 bps vs TWAP), then PPO fine-tuning. That separates "PPO can't find the resting strategy" from "PPO actively moves away from it".

**Signal check (2026-11-26; no training): L3's own features predict short-term price and fills.**
- **Script and data:** `/tmp/review_checks/signal/signal_check.py`. Train-split days only: fit on 2025-02-01…05-31 (100 days), test on 06-01…07-15 (43 days). 145k mid-move samples and 146k passive-order probes from 3,000 episodes. Features use trailing windows only (checked in the code).
- **Mid move** (gradient-boosted model, held-out days):

  | Horizon | Correlation | Direction right | Top-10% − bottom-10% predictions |
  |---|---|---|---|
  | 50 ticks | 0.28 | 73% | 1.2 bps |
  | 300 ticks | 0.25 | 63% | 2.6 bps |
  | 500 ticks | 0.29 | 64% | 4.2 bps |

- **Passive fill at the touch within 300 ticks:** base rate 86%. AUC 0.85 (logistic 0.71). Top-20% predictions fill 99%, bottom-20% 57%.
- **Reading:** the information to beat TWAP is in L3's observations. The trained L3s don't use it, so the failure is in learning, not in the inputs.

**Signal-aware TWAP (2026-11-26; scripted, no RL; `/tmp/review_checks/signal/signal_exec.py`).**
- **Policy:** TWAP on a cumulative 10-slice schedule, resting at the touch, plus a 300-tick mid-move predictor that uses market features only.
  - It is fit on 2025-02…05 train days (held-out corr 0.25).
  - **Rules:** take the slice shortfall now if the predicted adverse move > θ_take; skip a slice-end top-up if the predicted favourable move > θ_wait.
  - **Tuning:** a 12-point grid on held-out train days (06-01…07-15, n=300). Chosen by lowest IS: θ_take = θ_wait = 1 bps, which scored −0.32 ± 0.08 vs TWAP there.
- **Val, paired with TWAP (the same seeds used for L3 evals):**

  | Run | Rules on (L − TWAP) | Rules off (control) | Maker |
  |---|---|---|---|
  | n=200 | −0.19 ± 0.11 (p 0.07) | −0.005 | — |
  | **n=500** | **−0.22 ± 0.07 (t p 0.001, Wilcoxon 2e-4)** | −0.01 | 34% vs TWAP 45% |
  | **n=500, under the L3 ceiling at the neutral L2 action** | **−0.25 ± 0.08 (p 0.002)** | +0.05 | — |

  Almost all of the gain comes from *taking early* ahead of predicted adverse moves; the wait rule rarely fires.
- **Reading:**
  - **First policy that beats TWAP** on val under real fees and the tape fill model, by ~0.2–0.25 bps (~5% of IS), with only a crude two-rule use of the signal. The edge is real in this simulator. R-013 (no self-impact) still makes acting on the signal cheaper than live.
  - **Next:** it becomes the teacher for the L3 warm start, replacing TWAP-under-ceiling. Alternatively, give L3 the predictor's output as an observation feature.
- **SUPERSEDED (2026-11-26): the edge was the R-019 look-ahead leak.**
  - The predictor's strength came mostly from obs idx 3/4 (recent returns), which are z-scored with whole-episode statistics.
  - Rebuilt on leak-free features (idx 3/4/5 replaced by trailing raw values) and re-tuned the same way (held-out corr 0.14):
    - **tune:** best −0.02 ± 0.08;
    - **val n=500:** −0.05 ± 0.06 (p 0.42), with the control at −0.01.
  - **No edge over TWAP.**

**Honest signal (2026-11-26; leak-free by construction; `/tmp/review_checks/signal/signal_lab.py`).**
- **Data:** simple microstructure signals from past ticks and the tape only. Train split: fit Feb–May, test Jun–Jul 2025, 150k samples.
- **Results:**

  | Horizon | Linear model (14 signals) | Small GBM | Top-vs-bottom decile |
  |---|---|---|---|
  | 50 ticks | corr 0.245 | 0.242 | 1.15 bps |
  | 300 ticks | 0.147 | 0.138 | 1.5 bps |
  | 500 ticks | 0.114 | 0.119 | 1.5 bps |

  The plain linear equation matches the GBM.
- **The signal is queue imbalance:**
  - queue imbalance at the touch (qi1) alone gives corr 0.24 / 0.15 / 0.115 at the three horizons;
  - top-5 imbalance and micro-price are close behind;
  - OFI(1 s) adds a little;
  - trade flow and past returns add ≈ nothing;
  - linear equation at 300 ticks: ≈ +0.37 bps per 1 std of qi1, +0.12 per std of qi5, +0.10 per std of OFI(10 ticks).
- **Passive-fill predictability** (AUC 0.84) is genuine.
- **Why the signal does not beat TWAP:**
  - the honest predicted moves are ~1–1.5 bps at the extremes, smaller than the 3.5 bps maker/taker fee gap plus spread that "take early" gives up;
  - so timing aggressive orders on it cannot pay, except in rare extremes.
  - What remains usable is the fill side: where and when a resting order will fill.
- **Pick by:** neutral IS vs TWAP (n=200, deterministic and stochastic), then maker share and the V1-vs-V6 spread.
- **Then:**
  - **Matches or beats TWAP:** the long run.
  - **Maker share up but still losing:** a finer passive grid (R-017).
  - **Maker share still low:** a warm start from TWAP-under-ceiling.
    - Runs started together may share a TensorBoard folder. Results come from stdout logs and evals, so this doesn't affect them.

- **Pick by:** neutral IS vs TWAP (n=200, both deterministic and stochastic decoding), then maker share, forced share, and the T1-vs-T5 spread.
- **If maker share rises but IS still loses:** revisit one decision at a time.
  1. A finer passive grid near the touch (R-017).
  2. The size of the synthetic L2 target jumps.

**Acceptance checks after the L3 retrain**, before L2 is trained:
- Re-run the R-011 fixed-lever probe (7 arms, n=500 paired). Pass means the levers have
  **monotone, significant** effects: higher urgency or multiplier finishes earlier, with a
  measurable IS trade-off.
- Neutral (m=1, u=0.5) L3 is no worse than TWAP on the fixed sim.
- Component shares: terminal IS is a substantial share of the signal (R-010's criterion).

**Files** (once agreed):
- `src/envs/reward.py` (D3, D6)
- `src/envs/lob_execution_env.py` (D1 sizing cap, D4 sweep, D5 hook)
- `src/envs/wrappers.py` (shared target function, R-003)
- `src/train/train_l3.py` (D5 sampler, sweep flags)
- tests for each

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

**Decision (user, 2026-11-24): (a) tape-driven.** The server can't reach Bybit: its proxy exits
in mainland China and the connection is reset once the server names `public.bybit.com`. So the
tape is fetched on another machine, packed, and moved through a private GitHub release
(`Book15011/bybit-btcusdt-trades-packed`, tag `data-v1`), which the server can download from
quickly.

Data (**installed and verified 2026-11-24**):
- 441/441 days, 2.1 GB.
- Every file matches its manifest md5, and the day set matches `raw_l2_bybit_numeric` exactly.
- Content checks pass: every trade inside its day, timestamps sorted, valid sides and sizes,
  sane prices.
- 0.26M–8.8M trades/day (median 1.48M); 16k–563k BTC/day (median 100k); no RPI trades on any day.
- Two val days packed on GitHub's servers are array-identical to independently packed copies.
Layout:
- `data/raw_trades_bybit/BTCUSDT/trades-YYYY-MM-DD.npz`, one file per L2 day, plus
  `manifest.tsv`. Git-ignored via `data/raw*`.
- Arrays: `ts_01ms` (int64, 0.1 ms), `side` (+1 taker Buy → hits asks, −1 taker Sell → hits
  bids), `pkey` (int64, price/0.1), `size` (float64 BTC), `rpi` (int8; 0 for files that predate
  the RPI column).
- `manifest.tsv` records each day's raw size and md5 and the packed md5. The pack is exact (a
  float parse with on-grid assertions, identical arrays to a string parse on a test day).

**Implemented 2026-11-24** on branch `fix/r006-tape-fills`; not merged into master:
- **Code:** `src/envs/lob_execution_env.py` has a new opt-in `trade_tape_dir` argument;
  `trade_tape_dir=None` keeps the original model.
  - `_load_tape_day` and `_prepare_tape_for_ticks` load the tape and map trades to tick
    intervals.
  - `_tape_fill_inputs` returns `(v_trade, v_cancel, q_p_before)`.
  - `_evolve_resting` is one shared helper used by both `step()` and the TWAP shadow.
- **Refinement of design item 3:** trades beyond our price add their *volume* to `v_trade`
  (it reaches our better-priced level first). They no longer fill the whole order outright, so
  fills are capped by what actually traded.
- **Tests:** new `tests/test_lob_execution_env_tape.py` with 16 tests: cancel-only, trades at
  price, hidden refill, trade-through cap, inside-spread order, wrong side / RPI,
  out-of-view freeze, level gone in view, interval boundaries, missing tape, seed → window
  unchanged, and TWAP shadow = real TWAP policy in tape mode with real maker fills (5 seeds).
  The env test files went from 98 passed / 1 skipped before the change to 114 passed / 1 skipped
  after.
- **Real-data validation:**
  - *Replay:* the env's own `_tape_fill_inputs` on the three val days reproduces the tape
    check exactly: 0.0527 / 0.0565 / 0.0454 traded at the unchanged touch, over the same
    504,320 / 452,214 / 562,761 tick pairs.
  - *Legacy identity:* `master` vs the branch with `trade_tape_dir=None`, 20 val episodes with
    random actions: observations, rewards, TWAP shadow and IS are bit-identical (0/20 differ).
  - *TWAP shadow on real data:* matches the real TWAP policy exactly (max diff 0.0) with and
    without the tape.
- **First look, not a baseline** (TWAP, 20 val seeds only): IS 1.50 → 2.50 bps, fill
  0.988 → 0.970, and the passive (maker) share of filled quantity 0.60 → 0.45 with the tape.
  Too small a sample to quote; superseded by the n=500 re-baseline below.
- **n=500 re-baseline (2026-11-24):** val, paired seeds 5,000,000–5,000,499, horizon 3000.
  Pure TWAP (`TWAPPolicy(n_slices=10)`) and the frozen L3 unsteered (FrozenL3Wrapper, neutral
  action (1.0, 0.5), deterministic: the `eval_l2_n500` "TWAP-passthrough" arm). The legacy
  columns reproduce the recorded n=500 values **exactly** (difference 0.0 for both arms), so the
  harness is the project's own.

  | Arm | IS bps (legacy → tape) | fill ratio | episodes < 95% filled | maker share of filled qty |
  |---|---|---|---|---|
  | Pure TWAP | 0.889 → **1.733** | 0.996 → 0.989 | 2.0% → 6.6% | 64% → 45% |
  | Frozen L3 (unsteered) | 1.024 → **1.605** | 0.919 → 0.953 | 15.0% → 9.0% | 9.6% → 16.5% |

  Paired tests (t / Wilcoxon):
  - **TWAP, tape vs legacy:** +0.84 bps (p = 6.5e-56 / 2.2e-61).
  - **L3, tape vs legacy:** +0.58 bps (p = 1.3e-7 / 6.8e-12).
  - **L3 vs TWAP, legacy:** +0.13 (p = 0.42 / 0.51).
  - **L3 vs TWAP, tape:** −0.13 (p = 0.43 / 0.48).

  What this says:
  - Real fills make execution clearly more expensive for both policies.
  - TWAP loses more (+0.84 vs +0.58) because it relied on passive fills more (64% maker
    share).
  - **The L3-vs-TWAP result is still a tie on the fixed sim.** L3 is nominally ahead by
    0.13 bps, but not significant. The project's headline negative result stands; it was not
    an artefact of the fill model.
  - L3's fill ratio and maker share *rise* with the tape. Two likely reasons, neither verified:
    (a) its unfilled resting orders make it re-place or go aggressive sooner, and (b) the tape
    model now fills orders placed inside the spread (offset +1) from taker flow at the touch,
    which the old model never did because those prices are not visible levels.
  - Per-seed results: `/tmp/review_checks/rebase_n500_episodes.jsonl` on the server, outside
    the repo.
  - Implication for the retrain: the reward weights and the 40.4% passive ceiling were tuned
    against fill rates that are now known to be wrong, so the L3 bundle should be tuned on the
    tape sim. R-008's probe should be re-run on it first.

Fix design as originally written:
1. **Load the tape with each L2 day**, outside the per-tick loop. Assign each trade to the tick
   interval `ts[j-1] < t ≤ ts[j]` (the rule R-006's check validated: lag-0 peak). Store sparse
   per-interval `{(book side, pkey): volume}`. Skip RPI trades: they are not in the visible book.
2. **`_estimate_trade_volume`** returns `(v_trade, v_cancel, q_p_before)`. `v_trade` is the
   tape volume at our price and book side in the interval; `v_cancel = max(0, decrease −
   v_trade)`. `update_queue` is unchanged: it already drains `q_ahead` with proportional cancels
   and fills only from trades. Change both call sites: `step` (`:1135`) and the TWAP shadow
   (`:814`).
3. **Edge cases**, each with a unit test:
   - **Trade-through:** if any trade on our book side printed at a price *beyond* ours, the whole
     level was consumed, so fill the rest of our order. The tape alone wouldn't do this, because
     the real trade at our price never included our hypothetical size.
   - **Hidden refills** (trades > decrease): use the full tape `v_trade`. Real trades consume the
     queue ahead first. This recovers the ~15% of touch trades the old estimator missed.
   - **Price not visible at t−1** (inside the spread, offset +1, or deep): `q_ahead` stays as
     seeded, and tape trades at that price can still fill us. Re-check the existing "outside
     top-20 seeds Q_ahead=0" rule against the tape.
   - **Level drops out of view without trades:** all cancels, no fill. This fixes the
     `qty_at_price → 0` problem.
4. **Observation features, same root cause:** idx 12/40 (trade flow / taker ratio) currently
   come from the same "every decrease is a trade" assumption, and idx 10–11 (cancel/add ratio)
   are hard-coded 0 because cancels were unknowable. Switching 12/40 to real tape flow is cheap,
   and the L3 retrain makes it free. 10–11 become computable too. Whether to include them in the
   bundle is a decision to make together.
5. **Checks before any training:**
   - unit tests for the cases above;
   - a regression that replays the three R-006 val days through the env path and reproduces the
     tape check's numbers;
   - re-run pure TWAP and the TWAP shadow on val (no training) to get the new baseline;
   - then the R-008 probe on the fixed sim;
   - only then tune the L3 reward bundle against the new fill rates.
6. **Reproducibility:** add the fetch and pack scripts (now outside the repo) under `scripts/`
   with the manifest, so the tape can be rebuilt from Bybit's public archive.
- Test split: the tape covers test days too. Use it only in final evaluation, as now.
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


**Leak fix and fill-aware resting (2026-11-27).**
- **Part A, R-019 fixed:** `causal_obs_norm`. Details in REVIEW_LOG. 114 tests pass; the full suite has only the 4 failures that also fail on master; legacy is bit-identical.
- **Part B, fill-aware resting:** scripted, no RL; `/tmp/review_checks/signal/fill_exec.py`.
  - **Setup:**
    - env = sweep-3 T1 with `causal_obs_norm` on;
    - TWAP's cumulative 10-slice schedule;
    - fill model: P(fill within 300 ticks | placed at the touch), a GBM on leak-free features, fit on train days 2025-02…05 (held-out AUC 0.844).
  - **Tune** (held-out train days 2025-06-01…07-15, n=300, 17 variants; TWAP 5.01 bps):
    - R1i (re-peg at once when stranded off the touch): −0.21 ± 0.07 (p 0.002), maker 0.52 vs 0.40.
    - **Chosen by the pre-set rule (lowest IS): R3i_0.5_0.8** = re-peg + take the shortfall when P(fill) < 0.5 and side × OBI_1 > 0.8. Score: −0.41 ± 0.16 (p 0.009).
    - Fill-gated top-up skipping (R2) does not help.
  - **Guards (tune days):**
    - **Random-timing take placebos** at matching rates: −0.08 and +0.07 (n.s.), so the gain needs the signal.
    - **Pessimistic fill model:** R1i −0.18 (t p 0.06, Wilcoxon 6e-4), R3 −0.72 ± 0.43 (t p 0.09, Wilcoxon 5e-7). The direction holds.
  - **Val, one look** (n=500, paired; TWAP 4.73):

    | Policy | Bare env | Under the L3 ceiling at the neutral L2 action |
    |---|---|---|
    | R0 control | +0.005 | +0.03 |
    | **R1i** | **−0.28 ± 0.06 (p 5e-6), maker 0.59** | **−0.34 ± 0.07** |
    | **R3i_0.5_0.8** | **−0.30 ± 0.06 (p 2e-6), maker 0.50** | **−0.41 ± 0.07 (p 2e-8)** |

  - **Reading:**
    - **First honest edge over TWAP: ~0.3 bps (~6% of IS).**
    - **It comes almost entirely from re-pegging** (R1i, model-free, so little room to overfit). TWAP leaves its order stranded when price moves away and later pays the taker top-up; re-pegging keeps it at the touch and lifts maker share from 45% to 59%.
    - The fill- and imbalance-gated take (R3) adds little on val.
  - **Caveats:**
    - A re-pegged order joins the back of the visible queue at the next 100 ms snapshot, with zero latency. That is optimistic against real competition for queue position.
    - The edge depends on the tape-driven queue model.
  - **Next:** R1 (and optionally R3) becomes the scripted L3 baseline and the RL warm-start teacher. Make it follow L2's target, then run the L2 + L3 system benchmark vs TWAP with neutral L1.


**Scripted re-peg L3 that follows L2; L2 trained on it (2026-11-27).**
- **Code:**
  - `src/agents/scripted_l3.py` `RepegExecutor`: follows L2's window target; rests at the touch; re-pegs when stranded; tops up at checkpoints every c(u) = 50·12^(1−u) ticks (urgency = patience), and only for material shortfalls (≥ 10% of what is left and ≥ 0.01% of the order).
  - `NaiveScheduleExecutor`: the same schedule without re-pegging (the fair L3 benchmark).
  - `FrozenL3Wrapper` accepts a scripted L3 (no VecNormalize).
  - `src/train/train_l2_system.py`: SAC on the scripted L3. Trains on days ≤ 2025-05-31 and scores checkpoints on held-out train days 2025-06-01…07-15 vs TWAP and vs the neutral L2.
  - `configs/system_v1.yaml`: sweep-3 env + `causal_obs_norm` + the touch completion mark; dense IS reward, no shaping; L1 neutral.
- **Independent review:** no leakage or wiring bug.
  - **Fixed:**
    - an immaterial checkpoint shortfall (even float dust) used to snap to a 20%-of-remaining market order (≈ 8.5% of the order needlessly taken at neutral urgency, ~0.3 bps, worst at high urgency); now material top-ups only;
    - tune evals n = 100 (from 30) to reduce winner's-curse bias; the top checkpoints are re-scored on fresh tune seeds before val;
    - guards (eval days must lie inside the train split; cadence must be a multiple of the window; unsupported config keys are refused);
    - SAC thread oversubscription on CPU (training runs on the GPU).
- **L3 benchmark** (tune days n=300; FrozenL3Wrapper at fixed L2 arms; TWAP 5.01):
  - **Re-peg beats the naive executor on the same schedule at every arm:** neutral −0.29 / −0.35 (c(u) / c=300), mult 0.5 −0.28, mult 2 −0.18, urgency 0 −0.76, urgency 1 −0.19 (all p < 1e-6).
  - **Neutral re-peg (c=150) vs TWAP:** −0.30 ± 0.09 (p 0.001).
  - **Urgency is monotone:** maker 58 / 47 / 39% and tracking error 0.076 / 0.031 / 0.023 at u = 0 / 0.5 / 1.
  - **Benchmark B** = the neutral L2 action (1.0, 0.5).
- **L2 reward gate** (40 tune seeds, constant L2 actions): return = −IS exactly (corr 1.000; discounted 0.998). The "patient urgency −0.51 vs neutral" figure from this gate was measured *before* the material-top-up fix and is stale. With the fixed executor no constant action beats neutral (see below).
- **Pre-registered for the system benchmark:**
  - if the best tune `d_vs_neutral` is not below 0 by more than ~2 SE after the fresh-seed re-score, C (trained L2) is reported as "no gain over neutral";
  - val (n=500, day-clustered SE alongside paired tests) answers C vs B and C vs TWAP once.
  - Val has already seen arm B's kind of policy once (the R1i result).

- **L2 training** (`sys1`, 600k SAC steps, 2026-11-27 11:24–18:07, ~24 L2 steps/s on the GPU):
  - the trained L2 **never beat the neutral L2 on tune days**: d_vs_neutral +0.11…+0.36 at all 12 evaluations (SE ≈ 0.2); best checkpoint at 200k steps, +0.11 ± 0.21;
  - **pre-registered verdict: "no gain"**;
  - on the same 100 tune episodes, neutral L2 + re-peg L3 beat TWAP by −0.17.
- **System benchmark** (val, once, n=500 paired, 18 days; `/tmp/review_checks/system/system_bench.py`):

  | Arm | IS (bps) | Maker | L2 actions |
  |---|---|---|---|
  | A: TWAP | 4.720 | 45% | — |
  | **B: neutral L2 + re-peg L3** | **4.321** | 54% | — |
  | C: trained L2 (best checkpoint) + re-peg L3 | 4.853 | 33% | mean mult 1.55, urgency 0.59 |
  | C_final | 4.767 | 37% | mean mult 1.78 |

  | Comparison | Difference | SE (paired / day-clustered) | p (t / Wilcoxon) |
  |---|---|---|---|
  | **B − A** | **−0.40** | 0.08 / 0.12 | 6e-7 / 2e-5 |
  | C − A | +0.13 | 0.08 / 0.08 | 0.10 / 2e-4 |
  | **C − B** | **+0.53** | 0.13 / 0.19 | 3e-5 / 2e-6 |

  Pessimistic fill model: B − A = −0.44 ± 0.08, C − B = +0.53. Unchanged.
- **Reading:**
  - **The system beats TWAP by ~0.4 bps (~8.5% of IS)** with the neutral L2 and the scripted re-peg L3. All of the edge is L3's fill tactic.
  - **The learned L2 hurts (+0.53 vs neutral).** It front-loads and takes liquidity (mult ≈ 1.6–1.8, higher urgency, maker 33%), consistent with the weak honest predictability at L2's 30–300 s horizons: there is no reliable signal to time the pace on, so SAC fits noise.
  - **Without L1 (or another slow-horizon signal), L2 should stay neutral.**


**Learned-L2 sweep with learning aids (2026-11-27/28; commit 0ac0d9b).**
- **Aids** (opt-in, `src/envs/l2_wrappers.py`):
  - `PairedNeutralReward` rewards L2 relative to a neutral shadow run on the same episode; the real episode is unchanged (tested), and the total is exactly −κ·(IS − IS_neutral).
  - `ResidualL2Action` gives multiplier 1 ± 0.3 and urgency 0.5 ± 0.3; action 0 = neutral.
  - PPO is the learner without a pessimistic twin critic. γ = 1.0 throughout.
- **Independent review:** no bug. It flagged that the sweep's motivation was stale. **Constant-action grid** (200 fresh tune seeds 8,100,000+, day-clustered SE): no constant beats neutral; the best, (1.0, 0.2), is −0.06 ± 0.03. The bar was raised to "beat neutral AND the best constant by > 2 SE".
- **Runs:** 200k L2 steps each, tune evals every 25k on 100 episodes.
  - **On the selection seeds, no checkpoint of any run beat neutral.** Best per run: P1 +0.23, P2 +0.08, P3 +0.03, P4 +0.09.
  - **Re-score of each run's best checkpoint on the 200 fresh tune seeds** (day-clustered SE):

    | Run | Setup | vs neutral | vs best constant | Actions |
    |---|---|---|---|---|
    | sys1 | SAC, no aids | +0.46 ± 0.20 | +0.53 | mean mult 1.56 |
    | P1 | SAC + paired | +0.56 ± 0.13 | +0.62 | mult 1.12, within-episode sd 0.64 |
    | P2 | SAC + residual | +0.23 ± 0.06 | +0.30 | — |
    | P3 | SAC + both | +0.19 ± 0.05 | +0.25 | — |
    | P4 | PPO + both | +0.13 ± 0.03 | +0.20 | mean (1.02, 0.48), within-episode sd 0.09 |

- **Verdict (pre-registered): no run passes; val is not used; L2 stays neutral.**
  - **The aids work as intended but cannot create signal.** The residual action and PPO cut the damage from +0.46 to +0.13, and P4 stays close to neutral on average.
  - **Every state-dependent adjustment the learners make costs money.** There is no exploitable slow-horizon signal in L2's (causal) observations, consistent with the weak honest predictability at 30–300 s.
- **Final system:** neutral L2 + scripted re-peg L3 (L1 neutral). Val: −0.40 ± 0.08 bps vs TWAP (day-clustered SE 0.12); pessimistic fills −0.44.


**Market impact (R-013; 2026-11-28).** Our own orders never moved the replayed market. Added an opt-in impact model and re-ran TWAP vs the system. Both arms are scripted, so no retraining was needed.
- **Model** (`env.impact`, `src/envs/market_impact.py`; off = bit-identical, verified on 500 val seeds):
  - **Price impact:** after each step's fills, I = Y·σ_D·sqrt(Q/V_D), where σ_D is the day's volatility (1-min mid returns × √1440), V_D the day's tape volume and Q our counted fills (all fills by default, or taker only), optionally decaying. The whole book and the mid shift against us by I. A resting order at absolute price p is matched against the historical book and tape at p − S. Queue priority at our absolute price is kept when the book moves. Only crossing caused by the impact relaxing (decay) trades with the orders at our price.
  - **Depth depletion:** liquidity we take refills with half-life τ_r. The mid is not moved by it.
  - Observations stay historical (fine for scripted policies; RL under impact would need them recomputed). σ_D and V_D are whole-day simulator parameters, invisible to policies.
- **Calibration** (train days only, every 3rd day Jan–May 2025, 50 days; rules fixed in advance):
  - **Y = 1.29 ± 0.03** from a 5-min fit of the mid move on signed taker volume (R² 0.48; the 1-min fit gives 1.02). Inside [0.3, 2], so it is used as is.
  - **τ_r = 0.3 s:** the median top-5 depth deficit after touch-consuming trades halves within 2–3 snapshots.
  - Implied impact: ~4 bps for a median order (2× touch depth), ~8 bps for the largest (8×).
- **Fixes during development** (smoke runs on tune days, before val):
  - With decay, the relaxing book moved through resting orders that kept a stale queue and never filled. This led to the decay-only crossing rule.
  - A first attempt that capped the queue ahead at the level's size made fills easier under impact (TWAP maker share 0.41 → 0.56). It was replaced by keeping queue priority.
- **Independent review:** no bug favouring the system. Notes:
  - **Our own passive fills shift the book away from the rest of the same order.** That works against the re-peg system, which then chases. I4 (taker-only counting) bounds this.
  - **Depletion is nearly inert:** the price shift moves the book past the depleted levels (2 of 241 BTC of taker volume affected).
  - **A pre-existing queue bug (R-020) flatters TWAP slightly.**
  - The τ_r estimate is biased short. It doesn't matter, given that depletion is nearly inert.
- **Results** (A = TWAP, B = neutral L2 + re-peg L3; paired seeds; day-clustered bootstrap SE):

  | Config | Tune n=300: B − A | **Val n=500: A IS** | **Val: B IS** | **Val: B − A** (day SE) | Impact cost A / B |
  |---|---|---|---|---|---|
  | I0 off | −0.21 (0.08) | 4.72 | 4.32 | −0.40 (0.12) | — |
  | **I1 main: Y, all fills, depletion** | −0.15 (0.08) | 7.96 | 7.68 | **−0.28 (0.115), −2.5 SE** | +3.24 / +3.36 |
  | I2 0.5·Y | −0.19 (0.08) | 6.36 | 6.02 | −0.34 (0.12) | +1.64 / +1.70 |
  | I3 2·Y | −0.08 (0.08) | 11.13 | 10.98 | −0.15 (0.11), −1.4 SE | +6.41 / +6.66 |
  | I4 taker fills only | −0.53 (0.10) | 6.97 | 6.19 | −0.78 (0.16) | +2.24 / +1.87 |
  | I5 decay, half-life 120 s | −0.52 (0.10) | 6.49 | 5.79 | −0.70 (0.12) | +1.77 / +1.47 |

  Maker share on val, A / B: I0 45% / 54%; I1 41% / 53%; I5 62% / 78%.
- **Verdict (pre-registered rule on val I1: B − A < 0 by > 2 day-clustered SE): passes. The edge survives impact, but smaller.**
  - **Impact is the biggest cost in the simulator:** ~3.3 bps per episode for both arms, 6–8× the edge. Any absolute IS from the replay without impact is optimistic by about that much.
  - **With all fills moving the price (I1–I3), the system pays slightly more impact than TWAP** (+0.1–0.25 bps). The re-peg tactic chases a price that its own fills push away. The edge shrinks to −0.28, and at double strength (I3) it is no longer significant (−0.15, −1.4 SE).
  - **If passive fills move the price less** (I4, taker only) **or impact decays** (I5), the edge grows to −0.7/−0.8: TWAP's extra taker volume is what impact punishes.
  - **Honest summary:** the system beats TWAP by ~0.15–0.8 bps depending on how impact really works. The main, conservative case is −0.28 ± 0.12.
- **Files:** `src/envs/market_impact.py`; `src/envs/lob_execution_env.py` (`_view`, `_hist_price`, `_impact_reconcile`); `src/envs/env_config.py`; `src/agents/scripted_l3.py` (stranded check reads the impacted book); `tests/test_market_impact.py` (12 tests); `configs/system_v1_impact.yaml` (I1). Scripts: `/tmp/review_checks/impact/calibrate.py`, `impact_bench.py`; outputs `calib.json`, `tune300.json`, `val500.json`.

**Next-step analyses T4 and T3 (2026-11-30; no new val runs, nothing selected).** From the external
next-step proposal (T1–T14). Scripts in `benchmarks/` (`t4_moves.py`, `t3_regime.py`,
`t3_mechanism.py`), outputs in `results/regime_*.json`.
- **T4, how big are mid moves?** Train days only (121 days, every 3rd, 2024-04-18…2025-05-30), 10 s grid.
  Fee gap 3.5 bps; median spread 0.014 bps.

  | Horizon | mean abs move | median | p90 | share > 3.5 bps | perfect-oracle value | break-even hit rate p* |
  |---|---|---|---|---|---|---|
  | 5 s | 1.13 | 0.56 | 3.01 | 7% | 0.08 | > 1 (impossible) |
  | 30 s | 3.25 | 2.08 | 7.47 | 32% | 0.60 | 1.04 (impossible) |
  | 60 s | 4.69 | 3.08 | 10.55 | 45% | 1.14 | 0.87 |
  | 300 s | 10.50 | 7.04 | 23.21 | 72% | 3.75 | 0.67 |

  - p* = 0.5·(1 + 3.5/E|m|) is the hit rate a "cross early on a direction call" rule needs on an
    average move (D8's formula). Perfect-oracle value = 0.5·E[(|m| − 3.5)+] per unit moved: crossing only
    before adverse moves larger than the gap.
  - **Reading:** the honest signal (corr 0.147 at 30 s, 0.114 at 50 s) implies a hit rate of about
    0.55 (Gaussian: p = 0.5 + asin(ρ)/π). At 30 s even a perfect direction call loses on an average move;
    at 300 s it needs p ≈ 0.67, i.e. corr ≈ 0.5. This replaces the illustrative "4 bps" in D8 and
    sets the bar for T5.
- **T3, where does the edge come from?** Each benchmark episode re-created with `env.reset(seed)` only
  (day matches the recorded results on all 800 seeds); the recorded paired B − A split into terciles
  within each split. Exploratory. Day-clustered SE in brackets.

  | Split, impact | Price moved our way | Flat | Price moved against us | High window volatility | Low window volatility |
  |---|---|---|---|---|---|
  | tune I0 (n 300) | −1.42 (0.13) | −0.03 (0.07) | +0.81 (0.08) | −0.57 (0.22) | +0.05 (0.09) |
  | tune I1 | −1.31 (0.13) | −0.00 (0.08) | +0.85 (0.10) | −0.46 (0.23) | +0.02 (0.09) |
  | val I0 (n 500) | −1.88 (0.17) | −0.19 (0.08) | +0.87 (0.15) | −0.90 (0.25) | −0.10 (0.07) |
  | val I1 | −1.71 (0.16) | −0.09 (0.07) | +0.95 (0.13) | −0.69 (0.24) | −0.01 (0.06) |

  Order size and side show no consistent pattern; high-volatility days favour the system on val
  (−0.86) more than on tune (−0.31).
- **Mechanism check** (tune, impact off, current code; every fill logged with the mid at its step).
  Per-unit "maker cost" = side·(fill − mid)/mid over passive fills (> 0 = our resting order traded
  through a moved market). The TWAP arm differs from the recorded tune run on 50 seeds only because
  that run predates the R-020 fix (mean +0.015 bps); the system arm matches exactly.

  | Drift tercile | TWAP IS | System IS | maker share A / B | taker share A / B | maker cost A / B |
  |---|---|---|---|---|---|
  | our way | 1.39 | −0.02 | 0.56 / 0.62 | 0.44 / 0.38 | 1.11 / 0.88 |
  | flat | 5.37 | 5.34 | 0.30 / 0.33 | 0.68 / 0.67 | 0.81 / 0.69 |
  | against us | 7.99 | 8.75 | 0.38 / 0.51 | 0.61 / 0.49 | 1.00 / 0.88 |

- **Reading (R-021):** the edge is not "TWAP's order is stranded and pays to catch up". It is
  **stale-quote avoidance**. When the price moves our way, TWAP's resting order stays at the old
  price and is filled there, giving the favourable move away; the re-peg order moves with the market
  and captures it (≈ −1.4 to −1.9 bps). When the price moves against us, re-pegging chases it and costs
  ≈ +0.8 to +0.9 bps against TWAP, whose stranded order still catches the dips. Net: −0.2 (tune) to
  −0.4 (val).
  - **Consequence for T1:** in a real market a stale order is picked off within milliseconds, faster
    than our 100 ms reaction, so latency attacks exactly the part of the edge that wins. T1 stays first,
    and its design must model the old order staying live (and fillable) until a cancel arrives.
  - README, report and REVIEW_LOG updated (R-021).

**T1, order latency (2026-11-30; branch `feat/t1-latency`).** Motivated by R-021: the edge is stale-quote
avoidance, which is what latency attacks.
- **Model** (opt-in `latency_ticks` d, ticks of 100 ms; `src/envs/lob_execution_env.py` `_make_order` /
  `_apply_arrival`):
  - an order decided on the book at tick t reaches the venue at t + d; limit prices and sizes are fixed
    at decision;
  - the resting order being replaced or cancelled stays live, and can fill at its old price, until the
    cancel lands;
  - a passive limit that became marketable meanwhile takes liquidity only up to its own price; the rest
    rests;
  - an amend for an order that filled meanwhile is rejected; orders still in flight at the horizon are
    dropped and the forced sweep finishes;
  - both policies (TWAP and the re-peg L3) hold instead of sending a new LIMIT / CANCEL_REPLACE while an
    order is in flight; MARKET orders are always sent; TWAP's slice accounting counts an in-flight slice-end
    MARKET to the slice that sent it;
  - d = 0 is bit-identical to the old code: checked against golden episodes recorded from the
    pre-latency commit (`tests/data/latency_golden.json`, four modes, with and without impact).
- **Modelling note:** d delays order entry only; fills and market data arrive instantly, so d is closer
  to a round trip than a one-way delay. A stale order is also already exposed for the whole 100 ms
  interval in which the price jumps, even at d = 0.
- **Tests:** 22 in `tests/test_latency.py`, including the stale order filling at its old price mid-flight.
  Full suite 320 passed, the 4 known failures.
- **Independent review:** no bias toward either arm and no blockers. It found two semantic gaps (a
  CANCEL_REPLACE with nothing resting, and the ceiling not re-applied to MARKET on arrival) and two test
  gaps (identity compared with itself; the key effect untested). All four fixed before the val run.
- **Pass rule (fixed before any run):** the edge survives latency if B − A < 0 by more than 2
  day-clustered SE at both d = 1 and d = 2 with impact off.
- **Results** (B − A in bps; day-clustered SE; both arms with the same latency; `benchmarks/latency_bench.py`,
  `results/latency_*.json`):

  | Latency | tune, no impact | tune, I1 | **val, no impact** | val, I1 |
  |---|---|---|---|---|
  | 0 | −0.23 (0.08) | −0.17 (0.08) | −0.42 (0.12) | −0.30 (0.12) |
  | 100 ms | −0.22 (0.08) | −0.12 (0.09) | **−0.40 (0.12), 3.3 SE** | −0.25 (0.12), 2.2 SE |
  | 200 ms | −0.19 (0.08) | −0.09 (0.09) | **−0.36 (0.11), 3.1 SE** | −0.19 (0.11), 1.8 SE |
  | 500 ms | −0.12 (0.08) | −0.03 (0.09) | −0.32 (0.11), 3.0 SE | −0.15 (0.11), 1.4 SE |

  At latency 0 the system arm reproduces the earlier runs exactly; TWAP is higher by ~0.02 because those
  runs predate R-020, so the val edge at 0 is −0.42 / −0.30 instead of the recorded −0.40 / −0.28.
- **Verdict (pre-registered): passes. The edge survives realistic latency in this simulator,** shrinking
  by about 0.02–0.03 bps per 100 ms of delay without impact. With impact it stays significant at 100 ms
  (2.2 SE) but not at 200 ms (1.8 SE) or 500 ms.
  - TWAP is hurt by latency too (its stale slice orders live longer), which is why the gap shrinks slowly.
  - The system's marketable-on-arrival share rises with d (3% at 100 ms, 10% at 500 ms): re-pegged orders
    increasingly land on a book that has moved through them.

**T2, fee sensitivity (2026-11-30; exact recomputation, no new simulation; `benchmarks/t2_fees.py`,
`results/fees_t2.json`).** Neither TWAP nor the re-peg L3 reads fees, so every fill is identical under any
fee schedule. Each episode's IS is recomputed from its recorded maker / taker / forced shares. Because the
shares sum to 1, B − A depends only on the fee gap (taker − maker): B − A = price part − Δmaker · gap.

| Data (current code) | Δ maker share | price part of B − A | gap 3.5 (ours) | gap 3.0 | gap 0 | break-even gap |
|---|---|---|---|---|---|---|
| tune, no impact | +0.07 | +0.02 (0.09) | −0.23 (2.9 SE) | −0.19 (2.4 SE) | +0.02 | 0.3 |
| tune, I1 | +0.09 | +0.17 (0.10) | −0.17 (2.0 SE) | −0.12 (1.4 SE) | +0.17 | 1.7 |
| val, no impact | +0.10 | −0.07 (0.09) | −0.42 (3.5 SE) | −0.37 (3.2 SE) | −0.07 (0.8 SE) | none |
| val, I1 | +0.12 | +0.12 (0.09) | −0.30 (2.6 SE) | −0.24 (2.1 SE) | +0.12 | 1.0 |
| val, 100 ms latency | +0.09 | −0.08 (0.09) | −0.40 (3.3 SE) | −0.35 (3.1 SE) | −0.08 | none |

- **Reading:** the net edge is a **fee saving**. Re-pegging fills about 7–12 points more of the order
  passively, worth about Δmaker × 3.5 ≈ 0.3–0.4 bps. On price alone (fees removed) the system ties TWAP
  without impact and is slightly worse with impact (+0.12 to +0.17: it fills more, earlier, and pays more
  of its own impact).
  - This refines R-021: the favourable-drift gain (stale quotes avoided) and the adverse-drift loss
    (chasing) roughly cancel on price; what is left is the extra passive share.
  - **Consequence:** the edge needs a meaningful maker/taker fee gap. It survives at a 3 bps gap; with
    impact on it disappears below a gap of about 1–1.7 bps. Traders with a small fee gap (high VIP tiers,
    maker rebates with low taker fees) would see little or no benefit.

**T5, oracle-signal test (2026-11-30; tune days only; `benchmarks/t5_oracle.py`, `results/t5_*.json`).** How
good would a price signal have to be for signal-driven rules to beat the plain system B? THE SCRIPT READS THE
FUTURE ON PURPOSE: the signal is the real future mid move plus noise, tuned to correlation ρ. Plan agreed
and fixed before running (selection and evaluation on disjoint seeds; decision rule below).
- **Signal:** m = side·(mid(t+h) − mid(t)) (bps, > 0 = adverse), horizon capped at the time left in the episode;
  s = ρ·m/σ + √(1−ρ²)·ε; forecast m̂ = ρσs. σ = the day's own std of h-moves (a train-day constant gave far
  too low correlations on the calmer tune days; caught by the smoke check). Measured pooled correlation is
  ≈ 0.91·ρ (ρ = 0.15 / 0.3 / 0.5 → 0.14 / 0.27 / 0.45; `results/t5_corr.json`), measured the same pooled way
  as our honest signal's 0.15 at 30 s.
- **Rules on top of B:** L3 tactics (h = 30 / 60 s, once per 5 s window): *take* (cross early for what the
  schedule would trade over the next h; the env's target ceiling caps this at target + 5% of the order),
  *wait* (skip a checkpoint top-up), *both*; θ ∈ {1.75, 3.5, 5.25} bps. L2 pacing (h = 300 s): multiplier
  clip(1 + k·m̂/σ, 0.5, 2) each window, k ∈ {0.25, 0.5, 1}. ρ = 0 is a noise-only placebo of the size of a
  ρ = 0.5 forecast.
- **Independent review before the selection run:** no future leak outside the signal, pairing correct. Fixed:
  an eval crash (0/0), the placebo (it was exactly 0 and could not act), the take rule (a top-up materiality
  test stopped it firing) and horizons running past the episode end.
- **Results** (evaluation seeds 8,400,000+, n = 300, selected variant per ρ minus B, bps, day-clustered SE):

  | Nominal ρ (measured) | L3 tactics, no impact | L2 pacing, no impact | L2 pacing, I1 |
  |---|---|---|---|
  | 0 (placebo) | −0.004 (0.009) | **+0.092 (0.024)**, noise hurts | +0.065 (0.025) |
  | 0.15 (0.14) | −0.003 (0.003) | −0.005 (0.022) | −0.005 (0.022) |
  | 0.3 (0.27) | −0.006 (0.003) | −0.046 (0.023), 2.0 SE | −0.051 (0.023) |
  | 0.5 (0.45) | −0.050 (0.010) | −0.246 (0.067) | −0.369 (0.063) |
  | 0.7 (0.64) | −0.091 (0.037) | −0.633 (0.082) | −0.746 (0.078) |
  | 1.0 (0.95) | −0.429 (0.033) | −1.721 (0.116) | −1.754 (0.117) |

  B's mean IS on these seeds: 4.14 (no impact), 7.13 (I1). At low ρ the selected L3 variants are "wait" rules
  that almost never fire; the "take" rules only pay with near-perfect foresight.
- **Decision (pre-registered):**
  - **L3 tactics: ρ* = 0.5 (measured 0.45) → stop signal hunting for execution tactics.** The honest 30 s
    signal (0.15) is worth essentially nothing (−0.003 bps); even ρ = 0.5 is worth only 0.05 bps.
  - **L2 pacing: ρ* = 0.3 (measured 0.27), only just (exactly 2.0 SE, −0.05 bps).** Meaningful gains need
    ρ ≈ 0.5 at a 5-minute horizon (−0.25 bps). By the rule this keeps T10 alive for the strategist, but only
    if new data could predict 5-minute moves with corr ≈ 0.3–0.5. Our honest features reach 0.11 at 50 s and
    were never measured at 5 min; cross-venue lead-lag (T10) is a seconds-scale effect. T9 (a new L2 lever)
    waits for such a signal.
  - **Next:** T14 (1-hour orders with a VWAP baseline), where the strategist has a schedule to follow, not a
    price to predict.

**Signal horizon and market regime (2026-11-30; train-split days only; `benchmarks/signal_horizon_regime.py`,
`results/signal_horizon_regime.json`).** Question from the T5 discussion: should the prediction horizon adapt to
market conditions (e.g. 5 min in one market, 30 s in another)? That only helps if the honest signal is much
better at some horizon in some condition. Checked directly, with the rule fixed and committed (e7f6326) before
the run.
- **Design:** the same 14 leak-free features as the honest-signal lab, whole days, a sample every 5 s.
  FIT = train days Feb–May 2025 (100), CHECK = train days Jun 1–Jul 15 (43); val/test never read. Horizons
  5 s … 5 min. Causal conditions: realised vol, traded volume, touch depth, |5-min trend| (terciles, edges
  from FIT) and UTC hour (4 buckets): 96 cells. Signals: one global linear model per horizon, a per-cell refit
  (the "adaptive" version, judged out of sample), and queue imbalance alone.
- **Pass rule (all five):** CHECK corr ≥ 0.30; day-clustered 95% lower bound ≥ 0.20; FIT corr ≥ 0.25; positive
  on ≥ 80% of CHECK days; ≥ 20 days and ≥ 10% of samples in the cell. Two placebos (targets rolled by half a
  day and by 30 min) must not pass anything. Rule 5 was added after a one-day smoke run on FIT days showed a
  placebo reaching 0.59 on 57 samples; an independent review found no leakage and the same small-cell gap.
- **Results (CHECK days, corr with the future move):**

  | Horizon | All conditions | Calm (low vol) | Mid vol | Volatile (high vol) | Best of 16 cells |
  |---|---|---|---|---|---|
  | 5 s | 0.255 | 0.322 | 0.307 | 0.195 | 0.329 (vol low, refit) |
  | 10 s | 0.220 | 0.311 | 0.248 | 0.140 | 0.315 (vol low, refit) |
  | 30 s | 0.152 | 0.235 | 0.149 | 0.088 | 0.236 (vol low, refit) |
  | 60 s | 0.111 | 0.179 | 0.102 | 0.058 | 0.179 (vol low) |
  | 2 min | 0.077 | 0.124 | 0.071 | 0.036 | 0.124 (vol low) |
  | 5 min | 0.048 | 0.078 | 0.040 | 0.022 | 0.078 (vol low) |

  (High-vol tercile holds 13% of CHECK samples, since the tune days are calmer than FIT. Full per-cell table
  in the JSON.) The signal fades fast (about half its strength by 30 s) and is strongest
  in calm, quiet markets, i.e. in high volatility it is drowned by noise. A per-regime refit adds nothing over
  the global model (0.236 vs 0.235 at 30 s): a regime-specific model would only fit noise. Placebos: best 0.012
  (half day) and 0.064 (30 min), nothing passes.
- **Decision (pre-registered): close the adaptive-horizon idea.** No cell at 30 s or longer passes (best 0.24 at
  30 s in calm markets, vs 0.30 for the rule and ≈ 0.45 that T5 says tactics need). Only 5–10 s cells pass,
  report-only: those moves (≈ 1–2 bps) are smaller than the fee gap, and short-horizon passive placement is
  what the re-peg executor already exploits. The "flexible time" idea moves to T14 as a volume clock.

**T14: 1-hour orders, and does a volume-shaped schedule help? (2026-12-01; `benchmarks/t14_hour.py`;
`results/t14_profile.json`, `results/t14_tune.json`, `results/t14_val.json`).** Two questions: does the re-peg
edge survive a 12× longer order (Q1), and does pacing the order with the market's volume beat an even pace
(Q2, the "flexible time" idea from the signal-horizon check)? Rules committed before tune (31fc6bd).
- **Design:** H = 36,000 ticks (1 h), `configs/system_v1.yaml`. Two order sizes: the default draw (median
  0.8% of the hour's expected volume) and 3% of it. Impact off, I1 and I5 (I1 with a 2-minute decay).
  Arms, all using the same executor family:
  - **A, same-schedule TWAP:** the naive executor (never re-pegs) on the even schedule.
  - **B, the system:** the re-peg executor on the even schedule.
  - **V:** B on the average intraday volume profile (built from FIT days only).
  - **C:** B on a volume clock that also scales the profile by the last 10 minutes of traded volume.
  - **P, placebo:** V with the profile shifted by about 12 hours.
  - **Aold, report only:** the old TWAPPolicy(60). It front-loads (R-022): at 1 h it finishes about 99% of the
    order in the first quarter. So it was replaced as the benchmark by A, agreed with the user before tune.
- **Pass rules:** Q1: B − A < −2 day-clustered SE on tune (impact off). Q2: V or C − B < −2 SE with I5 the
  same sign, while the placebo does not pass. Val runs once if Q1 or Q2 passes, with A, B and any winner.
- **Tune (n = 300, 43 days, default size):**

  | Arm | IS, no impact | vs B | vs B, I1 | vs B, I5 | Maker |
  |---|---|---|---|---|---|
  | A, same-schedule TWAP | 4.20 | +0.72 (11.7 SE) | +0.69 | +0.59 | 66% |
  | **B, system** | **3.48** | | | | 94% |
  | V, volume profile | 3.54 | +0.06 (1.0 SE) | +0.10 | +0.10 | 94% |
  | C, volume clock | 3.63 | +0.16 (1.2 SE) | +0.18 | +0.19 | 88% |
  | P, placebo | 3.50 | +0.02 (0.3 SE) | +0.03 | +0.02 | 94% |

  Q1 passes. Q2 fails: both volume schedules are slightly *worse* than an even pace, at every size and impact
  setting. No winner, so val runs A and B only.
- **Val, once (n = 300, 18 days), B − A:**

  | Size | No impact | I1 | I5 | Days B cheaper |
  |---|---|---|---|---|
  | Default (median 0.8%) | **−0.56** (CI −0.69 to −0.44, 8.8 SE) | −0.50 (−0.63 to −0.37) | −0.64 (−0.74 to −0.54) | 18 / 16 / 17 of 18 |
  | 3% of hour volume | −0.43 (−0.52 to −0.34, 9.0 SE) | −0.38 (−0.49 to −0.27) | −0.64 (−0.77 to −0.51) | 17 / 16 / 17 of 18 |

  B's IS 2.88 bps (no impact), 96% maker, 3.3 top-ups per hour. Against the hour's market VWAP, B pays
  +3.45 bps (A +4.01); the 2 bps maker fee is most of that. Aold (report only): 4.08, +1.20 vs B (1.6 SE);
  its spread is large because it trades almost entirely in the first 15 minutes.
- **Decision (pre-registered): the edge holds at 1 hour,** a little larger than at 5 minutes, and it does not
  depend on order size or the impact model. **Volume-shaped pacing does not help:** the even pace is best among
  the schedules tried, so the strategist stays neutral at 1 h as well.

**T6: cross now or wait at a top-up? (2026-12-01; `benchmarks/t6_topup.py`; `results/t6_stage1.json`,
`results/t6_w20_tune.json`, `results/t6_w20_val.json`).** At 5 minutes the system still pays the taker fee on
about half the order, through about 6 market top-ups per episode when it falls behind schedule. Question from
the external proposal: can a classifier tell, at each top-up, whether to cross now or keep resting k seconds
and cross only what is still missing? Rules committed before each stage (f739f88, ee23610).
- **Stage 1 (FIT days only, n = 600, 3.7 top-ups per episode):** each top-up was replayed with only that one
  deferred by 5 / 10 / 20 s. A day-grouped cross-fit of the planned classifier saved −0.108 bps (SE 0.020),
  which met the pre-registered futility bar. **But the same classifier trained on shuffled labels saved
  −0.114 (SE 0.021).** It learned nothing beyond "defer most top-ups" (it deferred 84%), and the plain
  "always defer" arms did as well: 5 s −0.060, 10 s −0.087, 20 s −0.144 (SE 0.024). The planned classifier
  would also have failed its own random-deferral placebo.
- **Amendment (agreed with the user, committed before tune):** the classifier is dropped, never trained. One
  fixed rule is tested instead: **W20 = at every top-up, wait 20 s, then cross what is still missing of the
  target at that moment.** 20 s was the largest wait tried and the gain was still growing, so it is the edge
  of the grid, not a tuned optimum. An independent review found no blockers (one crash-safety fix applied).
- **Tune, once (n = 300, 43 days):** W20 − B = **−0.19 bps (−5.1 SE)** without impact, −0.20 (−5.8 SE) with I1.
  Pass.
- **Val, once (fresh seeds 5,600,000+, n = 500, 18 days):**

  | Arm (val) | IS, no impact | vs B | IS, I1 | vs B | Maker | Taker | Forced | Top-ups | p95 IS |
  |---|---|---|---|---|---|---|---|---|---|
  | TWAPPolicy(10), report only | 4.76 | | 8.05 | | 44% | 54% | 1.5% | | 13.6 |
  | A: same-schedule TWAP | 4.86 | +0.36 (7.9 SE) | 8.22 | +0.34 | 36% | 63% | 0.3% | 7.7 | 15.4 |
  | B: system | 4.50 | | 7.88 | | 53% | 47% | 0.3% | 6.0 | 14.2 |
  | **W20** | **4.36** | **−0.14 (4.4 SE)** | **7.74** | **−0.14 (4.4 SE)** | 64% | 34% | 1.8% | 3.0 | 14.6 |

  95% CI of W20 − B: −0.21 to −0.08 (no impact). W20 is cheaper on 14 of 18 days (15 with I1) and in 64% of
  episodes. Against the README's TWAP (report only, day-clustered): B −0.26 (CI −0.43 to −0.10), W20 −0.41
  (−0.60 to −0.21); with I1, B −0.17, W20 −0.31.
- **Decision (pre-registered): W20 improves the system.** Waiting lets the resting order fill about half of
  each catch-up as maker, so top-ups halve. **The cost is a slightly wider tail:** more of the order is left
  to the forced end-of-horizon sweep (1.8% vs 0.3%), and SD (6.27 vs 6.07) and the 95th percentile
  (14.6 vs 14.2) are a little worse. Mean cost falls, but the bad cases get slightly worse.
- **Not done:** W20 is not yet the default executor (no `src/` change), and the README headline stays the
  plain system. W20 was not tested with order latency (T1); that check would come before adopting it.
- **Follow-up (2026-12-01, T7 step 0; `benchmarks/t7_step0.py` on branch `feat/t7-learn`,
  `results/t7_w20_latency_tune.json`): W20 is NOT adopted as the default.** Pre-registered check on fresh tune
  seeds (8,700,000+, n = 300): keep W20 only if W20 − B < −2 SE at 100 ms latency. Result: −0.06 (0 ms),
  −0.04 (100 ms, 0.4 SE), −0.01 (200 ms). Fail.
  - The cause is one episode in 300: a thin market where B already paid 50 bps with 45% of the order in the
    forced sweep. Waiting pushed W20 to 62% forced and +35 to +40 bps more, at every latency. Without it, W20 −
    B = −0.18 / −0.16 / −0.14 bps (6.6 / 5.7 / 4.9 SE) at 0 / 100 / 200 ms: the typical gain is real and
    survives latency, but waiting has a rare, large tail that the T6 tune and val episodes did not contain
    (their worst W20 − B was +3.5 / +4.2 bps).
  - `RepegExecutor(topup_wait_ticks=200)` / `configs/system_v2.yaml` stay available as an option. The official
    system remains B. T7 (learning when to wait) uses B as its baseline.

**T7: a last, fair attempt at learning on top of the scripted rule (2026-12-01 .. 12-03; branch
`feat/t7-learn`; `benchmarks/t7_learn.py`, `t7_audit*.py`; `results/t7_*.json`, `results/t7_audit/`).**
Rules committed before each run (c37536f, 9208aea, 3b5b28b).
- **Step 0:** W20 became an executor option (`RepegExecutor(topup_wait_ticks=200)`, `configs/system_v2.yaml`).
  Its pre-registered latency check on fresh tune seeds failed: W20 − B = −0.04 bps at 100 ms (0.4 SE), because
  one thin-market order in 300 cost +35..+40 bps. Without that order: −0.16 (5.7 SE). The user chose B as the
  baseline.
- **Design:** the re-peg executor stays the skeleton; a policy takes three event decisions:
  - chase: re-peg now / hold 1, 3, 10 s;
  - catch-up: cross now / wait 10, 20, 40, 60 s;
  - deadline: cross / wait 10 s more, once.

  The policy is a linear softmax on 19 causal features (`src/agents/event_executor.py`, `exec_features.py`),
  about 44 decisions per order. Learners:
  - an exhaustive grid over 36 constant rules (CONST);
  - an evolution strategy (ES-ctx) started at CONST;
  - a numpy PPO (gradient-checked) started at CONST.

  All train on FIT-a (Feb–Apr) with a paired reward against the same seed's CONST run, and are selected on
  FIT-b (May).
- **Training:** CONST = W20 exactly (FIT-b vs B −0.18, 9 SE). ES gen 40: −0.012 vs CONST (SE 0.015). PPO
  update 100: −0.027 (SE 0.009; best of 10 checkpoints).
- **Tune, once** (n 500, vs B):
  - CONST −0.115 (3.9 SE), ES −0.099 (2.3 SE), PPO −0.136 (4.6 SE): claim A passes for all three;
  - claim B (context beats CONST) fails: PPO −0.021 (1.2 SE), ES +0.016;
  - the market-only placebo equals PPO (−0.004 ± 0.020).

  Winner: CONST.
- **Val, once** (fresh seeds 5,700,000+, n 500): CONST − B = −0.132 (3.5 SE), with I1 −0.151 (4.4 SE). The
  first val run crashed after computing (claim B evaluated for a non-context winner). The one-line fix and a
  deterministic re-run reproduced every number.
- **Behaviour audit** (expectations committed before any learner existed; `docs/t7_audit_expectations.md`).
  Old learned policies, on tune days:
  - the SAC strategist's pace had no implied-forecast skill (AUC 0.49–0.50 at 5–60 s; queue imbalance alone
    0.71). It followed time left and shortfall only;
  - the old RL executor's market orders were untimed (AUC 0.50) and came from its own order state.

  New learners, on FIT-b:
  - PPO learned trader-like patience: it waits less with high volatility, large size against depth, large
    shortfall or a long queue ahead (10 of 13 expected signs). Its waits pay in replays (+0.050, 3 SE);
  - ES's rare crosses reproduce queue imbalance (AUC 0.80 vs 0.80);
  - neither times the chase.

  An independent reviewer found the same: the gain comes from the order's own state, not market reading. They
  also found the crossed-order flaw (R-023, T8).

**T8 stage 1: realistic fills for crossed resting orders (2026-12-03; R-023; `cross_fill` in
`src/envs/lob_execution_env.py`, `configs/system_v3.yaml`, `benchmarks/t8_crossfill.py`,
`results/t8_crossfill_*.json`).** Plan agreed with the user (T8 = T7 stage 2: fix the simulator, then
market-aware execution with gates).
- **Fix:** opt-in `cross_fill`, default off and bit-identical. **depth** (main): when the historical market
  crosses a resting order, these trade with the orders at our price, queue ahead first, then us, at our limit
  price:
  - the opposite visible size at or through our price, counted once per crossing, excluding liquidity standing
    at placement, restarting when the book uncrosses;
  - opposite-side taker trades that printed at or through our price.

  **full:** any new crossing fills the remainder (a stress setting).
- **Checks:** 15 new tests; full suite unchanged (the 4 known failures); identity with `off` against
  latency_tune300 and t7_tune. Independent review: no blockers; fixes applied.
- **FIT-b diagnostic (n 200):**
  - crossed ticks 19–24% → 0.4%;
  - escaped crossing spells 15–18% → 0.04%;
  - IS of B 3.59 → 3.22 and W20 3.38 → 2.94 (realistic crossing fills are cheaper than escaping and paying
    later).
- **Re-test, once** (tune days, fresh seeds 8,970,000+, n 1000; bps, day-clustered SE):

  | Comparison | old model | **depth** | depth + I1 | depth + 100 ms | depth + I1 + 100 ms |
  |---|---|---|---|---|---|
  | B − TWAP | −0.297 (6.1) | **−0.125 (2.7)** | +0.028 (0.6) | −0.095 (1.9) | +0.063 (1.2) |
  | W20 − TWAP | −0.416 (7.5) | **−0.364 (6.8)** | −0.224 (4.4) | −0.302 (5.1) | −0.170 (2.9) |
  | W20 − B | −0.119 (4.4) | **−0.239 (7.3)** | −0.252 (7.7) | −0.207 (6.3) | −0.232 (7.3) |
  | PPO-ctx − W20 (report only) | −0.054 (5.6) | **−0.093 (4.6)** | −0.097 (5.4) | −0.083 (3.8) | −0.091 (4.4) |
  | Same-schedule TWAP − TWAP | +0.027 (0.5) | +0.250 (4.5) | +0.413 (7.1) | | |

  Further numbers:
  - **maker share:** TWAP 41% → 59%, B 48% → 60%;
  - **worst episode vs B:** W20 +25 bps, PPO +7 bps;
  - **`full` agrees with `depth`** to within 0.02 bps.
- **Gate 1 (pre-registered): passes narrowly** (B − TWAP −0.125, 2.7 SE). W20 survives (−0.239, 7.3 SE).
- **Reading:**
  - Most of the old headline (B vs TWAP) came from TWAP's crossed orders escaping in the old model. Under
    realistic fills the re-peg edge over TWAP is small, and it disappears once impact is modelled. Re-pegging
    still beats a same-schedule TWAP by 0.37 bps; our front-loading TWAP is a tougher baseline under realistic
    fills.
  - The robust edge is **waiting before catching up** (W20: −0.36 vs TWAP; −0.22 with impact).
  - **PPO's learned patience now beats W20 clearly,** with a far smaller tail. This is report-only: it was
    trained on the old model and this run was not its pre-registered test.
  - The user chose: correct the README with these tune numbers now; the final numbers come from the one-shot
    test split at the end (B, the best constant, the best learner). Val is not used again.
- **Next (T8 stage 2):** re-run the 36-rule grid under `system_v3`, then decision-relevant predictors with a
  headroom gate; a PPO + predictor hybrid only if that gate passes; finalists on the test split once.

**T8 stage 2: market-aware action selection (2026-12-03 .. 12-05; `benchmarks/t8_predict.py`,
`t8_grid_wide.py`, `t8_diagnose.py`, `t8_ablation.py`; `results/t8_grid.json`, `t8_predict.json`,
`t8_grid_wide.json`, `t8_diagnose.json`, `t8_ablation.json`). Closed.** FIT days only; val and test untouched.
- **Grid under `system_v3`:** **CONST3** (re-peg now, wait 60 s at a catch-up, then 10 s more, once) is the
  best constant rule: CONST3 − B = −0.385 bps on FIT-b (SE 0.027).
- **Gate 2 (pre-registered): fails.** Per-decision cost models choosing the action at each event lost to
  CONST3 on FIT-b: LightGBM −0.054 (SE 0.009), XGBoost −0.032 (0.008), ridge −0.007 (0.005). The gate picked
  "never override" (saving 0.0).
- **Diagnosis (report only, asked for by the user):**
  - the hindsight oracle over the existing actions is only 0.12–0.16 bps per order, and the shares of
    decisions where an alternative is better or worse by 0.5 / 1 / 2 bps are about equal (noise-like);
  - ML overrides were right only 8–13% of the time;
  - selective "override only when the predicted saving exceeds τ" rules converge to never intervening;
  - **the wider grid** (catch-up wait up to the end of the order, extension up to 60 s, 30 rules) found no
    rule better than CONST3 (best FIT-b −0.333 vs B; CONST3 −0.385).
- **Analysis A (report only):** the predictive information is real and mostly comes from market features,
  not our order's state (FIT-a fit, FIT-b score):

  | Target | Market | Order state | All |
  |---|---|---|---|
  | Passive fill within 10 s (AUC) | 0.71 | 0.66 | 0.72 |
  | Forced sweep at a catch-up / deadline (AUC) | 0.76 / 0.78 | 0.65 / 0.69 | 0.78 / 0.79 |
  | Cost of crossing now (rank correlation) | 0.25 | 0.36 | 0.40 |

- **Reading:** good predictions did not turn into better decisions at the existing decision points and
  actions. The user asked whether the framework, not the predictions, was the bottleneck (few decision
  points, no way to reconsider a running wait, no choice of size). T9 tests that before any new training.

**T9: headroom study for a reassessing, volume-aware agent (2026-12-05 .. 12-06; `benchmarks/t9_headroom.py`;
`results/t9_construles.json`, `results/t9_headroom.json`; pre-registered in d69e362, amended after two
independent reviews in e67d5c1 before any result was read). Both gates fail.** FIT days only; val and test
untouched.
- **Design:** CONST3 as the base policy. Every 5 s, while the order is "in play" (a wait is running or the
  shortfall is material) plus up to 2 on-schedule points, one of five alternatives is applied at that point
  only, then CONST3 resumes: (1) cross the shortfall, aborting a running wait; (2) cross a 20% slice;
  (3 / 4) rest 10% / 20% of the order ahead of schedule for 30 s (ceiling band lifted); (5) rest 2 bps behind
  the touch for 10 s. Each label is a paired replay (path asserted identical up to the point).
- **Data:** 3000 orders (FIT-a 2000, FIT-b 1000), 15,044 sampled points; on average 18 in-play and 40
  on-schedule eligible points per order; 512 orders (17%) never in play.
- **Gate 3b (fixed rules, each applied at every point; fresh seeds FIT-a n 300, FIT-b n 500; saving vs CONST3
  in bps, positive = better, day-clustered SE):**

  | Rule | FIT-a | FIT-b | Maker share (FIT-b) | Worst order vs CONST3 (FIT-b) |
  |---|---|---|---|---|
  | R1 always cross the shortfall | −0.398 (0.048) | −0.497 (0.051) | 68% | +4.9 |
  | R2 always cross a slice | −0.543 (0.060) | −0.658 (0.062) | 61% | +4.3 |
  | R3 always rest 10% ahead | −0.072 (0.102) | +0.037 (0.045) | 97% | +4.8 |
  | R4 always rest 20% ahead | −0.107 (0.184) | +0.030 (0.082) | 98% | +9.5 |
  | R5 always rest 2 bps back | −0.950 (0.218) | −1.498 (0.156) | 38% | +49.7 |

  No rule passes. Crossing earlier swaps maker fills for taker fills and costs more; stepping back raises the
  forced-sweep share to 9%; resting ahead lifts the maker share to 97–98%, yet the net is zero within noise
  (not measured here, but consistent with the extra passive fills being adversely selected), with a larger
  tail.
- **Per-point mean cost of each alternative** (bps, positive = worse than continuing; FIT-b in-play):
  cross shortfall +0.120, cross slice +0.100, rest 10% ahead −0.002, rest 20% ahead +0.001, step back +0.021.
- **Symmetry:** for resting ahead, the shares of points where it is better or worse by 0.5 / 1 / 2 bps are
  nearly equal (20% ahead: 14.1 / 6.2 / 1.6% better vs 13.5 / 5.7 / 1.4% worse): noise. The crosses and the
  step back are worse more often than better. The per-order hindsight oracle (about 20 bps) is the sum of the
  best of five noisy alternatives over ~58 points, so it measures noise, not reachable headroom.
- **Gate 3 (selective policy; day-grouped 5-fold over all FIT points, τ chosen inside the training folds):**

  | Family | Saving per point | SE | Intervenes | Optimistic per-order size |
  |---|---|---|---|---|
  | Ridge | −0.0015 | 0.0027 | 29% | −0.33 |
  | **LightGBM (selected)** | **+0.0014** | 0.0018 | 4% | +0.16 |
  | Feature-shuffled control | +0.0001 | | | |

  Real − shuffled +0.0013 (SE 0.0018). **Fails** the > 2 SE conditions. Override accuracy (LightGBM): right
  45–47% of the time for crossing and resting ahead, 20% for stepping back, with losses when wrong about the
  size of gains when right.
- **Report only:**
  - **Feature-group ablation (ridge):** market features alone −0.0031 (SE 0.0023); order-state features alone
    **+0.011 (SE 0.0049, 2.3 SE)**, intervening on 67% of points, almost all "rest ahead". This is one of
    several report-only comparisons and not a test. It also points the same way as R3 / R4, which a direct
    simulation (fixed rules on fresh seeds) found to be zero within noise; the per-point estimate ignores
    overlapping 30 s windows, so it is not evidence of an end-to-end gain.
  - **Condition buckets:** every bucket "confirmed" on both halves (thin opposite depth, little time left,
    mid volatility, no running wait, small resting order) favours resting ahead by 0.00–0.06 bps per point:
    the same small, noisy effect as above.
- **Expectation check:** expected a small asymmetric gain from aborting a wait in high sweep-risk states. Not
  found: crossing early is worse on average and in every bucket. "Rest ahead" had an uncertain sign; it is
  zero. "Cross a slice" and "step back" were expected near zero; both are clearly worse.
- **Conclusion (pre-registered branch "fail"):** with these actions and this fee structure, there is no
  measurable headroom over CONST3 for a market-aware agent, even with reassessment every 5 s and control of
  size and price. Predictions of fills, sweeps and adverse moves are real (analysis A), but the decisions
  they could change are worth less than the noise. **Learning experiments stop here.** The remaining step is
  the one-shot test split, when the user decides (finalists so far: B, CONST3, TWAP; W20 and PPO report only).

**T9 diagnostics (pre-registered 2026-12-06; `benchmarks/t9_diag.py`; report only).** Asked for by the user
after both T9 gates failed: understand *why* before closing the learning experiments. The T9 gate results stand
unchanged. FIT days only; val and test untouched.
- **Questions:**
  - D1: how the 20 bps oracle was built, and what is left after hindsight and noise;
  - D2: did adverse selection cause "rest ahead" to fail?
  - D3: a behaviour audit of the Gate 3 selective policy, with tick-by-tick case figures;
  - D4: tails (p95 / p99 / worst / CVaR95, forced-sweep losses), with the selective policy simulated end to
    end on whole orders for the first time;
  - D5: fee sensitivity (maker − taker gap 0–7 bps, re-priced exactly from recorded fills);
  - **F:** "Can ML predict whether we actually want our order to fill at this moment, at this price and
    quantity?"
- **Read before this note was written:** the D1 oracle breakdown on the existing T9 data (sum of weighted
  point gains 20.0 bps per order; best single real deviation 0.73 bps; per-point gain 0.26 vs a noise null of
  0.35; held-out R² ≤ 0 for rest-ahead and step-back, 0.11–0.19 for crossing). Nothing else.
- **Runs:**
  - `record`: the T9 dataset orders again, with every stored T9 cost and feature asserted to reproduce;
  - `tails`: the Gate 3b orders again, with R1–R5 asserted to reproduce;
  - `fitpolicy`: asserted to reproduce the Gate 3 choices;
  - `cases`: the case figures.
- **Pre-registered readings** (full definitions in the script docstring):
  - **D2:**
    - adverse selection **exists** if the extra passive fills of R4 have a 30 s markout < 0 by > 2 SE and below
      CONST3's own passive fills by > 2 SE;
    - it **explains** the null result if, in addition, the net value per extra passive unit (markout plus the
      fee saved) is within 2 SE of 0.
  - **D5:** the failure is called economic if, at some fee gap, the selective policy saves > 2 SE per point
    and beats its shuffled control by > 2 SE.
  - **F (lead 1 s, LightGBM, FIT-a → FIT-b):**
    - "yes, usefully": AUC(30 s markout < −3.5 bps) ≥ 0.60 and ≥ shuffled + 0.05, **and** the worst
      predicted decile's mean markout is < −3.5 bps and < 0 by > 2 SE;
    - "predictable but not worth acting on": the AUC conditions hold, the decile condition does not;
    - "no": otherwise.
- **F is judged on CONST3's own fills only.** R4 / R5 fills are reported separately. A control (the same
  models predicting the 30 s price move at resting moments when no fill followed) tests whether any signal is
  specific to fills.
- **Checks:**
  - a self-check: the recorder reproduces T9 exactly, the policy path equals T9's forced replays, and 4 real
    orders reproduce their stored costs;
  - a smoke run of every mode;
  - a blind independent review (code and plan only; no results or data), which found 2 blockers, both fixed:
    - fills of orders that finish early were tagged at the end of the order;
    - fills were not stored;
  - also fixed from that review: censoring in the markouts, pooled runs in F, weighting, a criterion for
    whether adverse selection "explains" the result, and the self-check coverage.

**T9 diagnostics: results (2026-12-06; `results/t9_diag.json`, `results/t9_diag/`, `results/t9_diag_cases/`; commit
683fd37).** All identity checks held: every T9 cost reproduced, the Gate 3 choices reproduced 100%, and the
Gate 3b savings reproduced.

**D1: the oracle.**
- The 20 bps is a sum of about 58 overlapping hindsight gains per order (80% of it from on-schedule points
  weighted ×20). It is not reachable.
- The best single real deviation is 0.73 bps per order, still in hindsight.
- Per point, the hindsight gain (0.26) is below an independent-actions null (0.35).
- The outcomes carrying most of the oracle cannot be predicted: held-out R² ≤ 0 for resting ahead and stepping
  back. Crossing is predictable (R² 0.13–0.19) but predictably bad.

**D2: adverse selection, measured.**
- CONST3's own passive fills mark out at −1.14 bps after 30 s: after a passive fill the price usually keeps
  moving against us (65% of fills). With a 3.5 bps fee saving per passive unit, passive still wins by ~2.4 bps
  per unit, which is why CONST3 is 94% maker.
- **The extra passive fills from resting 20% ahead are worse:** −2.88 bps at 30 s (SE 0.54), 1.74 bps (SE 0.54)
  below CONST3's own, and −3.60 at 60 s. Per extra unit, the net value (markout plus the fee saved) is
  +0.62 bps (SE 0.54).
- Pre-registered verdict: adverse selection **exists and explains** the null result of resting ahead.
- At the T9 points, the extra fills of resting 10% / 20% ahead are worse still: −3.75 / −4.30 bps at 30 s.
- **Stepping back 2 bps** does not buy better fill quality (−1.18 vs −1.14). It halves the maker share and adds
  8% forced sweeps: +1.48 bps.

**D3: behaviour.**
- The selective policy mostly rests 20% ahead (502 of 618 interventions). It does so in high-volatility moments
  (rv60 SMD +1.1).
- Its rest-ahead models run on market features (73–86% of contributions: rv60, OFI, recent returns). Its crossing
  models run on order state (shortfall, time left, resting size).
- For resting ahead (566 of the 618 interventions), right and wrong interventions are barely distinguishable:
  all SMDs at or below 0.68.
- The case figures show why. Resting ahead is a bet on the next 30–90 s price direction. The same action at
  similar-looking moments saved 7.8 bps (a sell before a 50 bps drop) or lost 6.5 bps (a buy filled
  immediately as the market fell 40 bps).

**D4: tails** (800 Gate 3b orders; bps; day-bootstrap SE):

| Policy | Mean (vs CONST3) | p95 (diff) | p99 (diff) | CVaR95 (diff) | Worst |
|---|---|---|---|---|---|
| CONST3 | 3.08 | 14.19 | 26.58 | 21.32 | 43.8 |
| R1 always cross | +0.46 (0.04) | −0.36 (0.36) | −0.66 (0.20) | −0.02 (0.13) | 43.8 |
| R3 rest 10% ahead | +0.00 (0.05) | −1.63 (0.39) | −2.48 (1.07) | −2.34 (0.33) | 40.0 |
| **R4 rest 20% ahead** | **+0.02 (0.09)** | **−2.52 (0.57)** | **−5.71 (1.53)** | **−4.41 (0.62)** | 35.8 |
| R5 2 bps back | +1.29 (0.13) | +5.12 (0.67) | +9.97 (2.31) | +7.51 (1.14) | 60.6 |
| SEL (Gate 3 policy, end to end) | +0.02 (0.05) | −0.70 (0.60) | −2.65 (1.90) | −1.04 (0.60) | 45.7 |

- **The tail is price drift, not execution failure.** CONST3's forced-sweep cost is 0.05 bps on average and
  1.5 at p99, against an IS p99 of 26.6.
- Resting ahead finishes the order sooner, so it carries less drift. R4 cuts CVaR95 by 4.4 bps at an unchanged
  mean: lower risk at no average cost. This holds also on R4's own worst 5% (−3.9), so it is not regression to
  the mean.
- **Caveats:** impact is off in these runs; this is report only, on FIT days; the result was not
  pre-registered as a hypothesis.
- **Tail guard:** forced sweeps are very predictable (AUC 0.84; the top decile has a 27% sweep rate vs 6%).
  Acting on that does not pay: crossing at those points costs +0.13 bps (SE 0.01) and cuts the sweep rate only
  from 27% to 23%.

**D5: fees** (taker fee 5.5; selective LightGBM saving per point, SE, real − shuffled):
- **Gap 0** (maker = taker): +0.053 (0.005). Real − shuffled +0.023 (0.004). The policy crosses almost
  everywhere; R1 "always cross" saves +0.34.
- **Gap 1:** +0.007 (0.005).
- **Gaps 2 and 3.5 (current):** about 0.
- **Gap 5:** +0.011 (0.005). Real − shuffled +0.011 (0.005), a marginal pass with 12 looks.
- **Gap 7** (rebate): +0.020 (0.006), but not above shuffled. Resting ahead wins as a constant rule
  (R4 +0.13, 1.4 SE).
- **Reading:** the current fees sit near the break-even point where crossing, waiting and resting ahead cost
  about the same. Away from it, a different constant rule wins, and ML adds a measurable but small amount only
  where one choice is clearly cheaper. The T9 null is mainly economic and structural. Market prediction is not
  the missing piece.

**F: "Can ML predict whether we want this fill?" Pre-registered verdict: no.**
- On CONST3's fills (FIT-a → FIT-b, 1 s lead), AUC for "this fill loses more than the fee gap within 30 s" is
  0.590 (SE 0.015), against 0.465 shuffled. That is below the 0.60 bar.
- The realised markout is flat across predicted deciles (−1.21 in the worst decile, −1.21 in the best).
- With a 5 s lead: AUC 0.59, Spearman 0.01–0.02. The run's own replacement-cost label: AUC 0.50–0.51.
- **Control:** the same models predict the 30 s price move at no-fill resting moments better (AUC 0.64–0.65)
  than at fills. Once a fill happens, the information that predicts price moves is largely already in it. That
  is adverse selection itself, and there is no fill-specific signal left to use.
- **Price and quantity:**
  - larger resting size → worse fills (CONST3 terciles −1.03 / −1.15 / −1.28 bps);
  - resting 2 bps back → no better fills (R5 −1.10 vs CONST3 −1.15).

**Overall:**
- The learning experiments failed for a structural reason, not for lack of model capacity. At these fees the
  passive edge (fee saving minus adverse selection, ~2.4 bps per unit) is already captured by CONST3. The levers
  left (when to cross, how much to rest, where to price) are either break-even or directional bets on the next
  30–90 s, which the book does not predict well enough after the fill-selection effect.
- **The one practical lever found is risk, not mean:** resting ahead cuts tail cost substantially at no
  average cost (impact off).
- **Possible follow-ups, not started:** a pre-registered tune test of R4 as a risk reducer, with the
  I1 impact model and latency, scored on CVaR95 and the mean; and the final test split, when the user decides.

**T15: risk-aware execution (pre-registered 2026-12-06; `benchmarks/t15_risk.py`).** A new research hypothesis
after the T9 diagnostics, asked for by the user: the learning experiments failed on the mean, but resting ahead
looked like a risk lever. The T9 gates stand unchanged. Val and test are untouched. Full definitions are in the
script docstring.

**Settings.**
- S0 = impact off, latency 0 (continuity: CONST3, R3, R4 and SEL must reproduce the D4 run exactly).
- S1 = impact I1 + 100 ms order latency (realistic).
- Every arm and setting runs the same orders.

**Stage A (report only; FIT days).** The D4 orders (FIT-a 9,760,000+ n 300, FIT-b 9,560,000+ n 500).
- **A1, benchmark ladder.**
  - Arms: TWAP, same-schedule TWAP (A), B, CONST3, R3, R4, SEL (the Gate 3 policy end to end), and 5 matched
    random placebos of SEL.
  - **The placebo** acts at its own consultation points (same rule as SEL). In each stratum (in play / on
    schedule) it uses SEL's per-order intervention rate and action mix, and it uses no information. It tests
    timing within an order, not which orders to act on.
  - Measures:
    - mean, SD, p95, p99, CVaR90/95/99, worst;
    - the fees / capture / timing decomposition (in S1 our own impact lands in "capture": approximate);
    - a taker replica (the arm's own fill times, crossed): separates *when* from *how*;
    - an Almgren–Chriss exposure check: realised variance faced by the unfilled inventory, Σ R² dm², vs the
      realised SD of the timing cost;
    - S1 latency side effects per arm.
  - **Readings (S0 primary):**
    - "SEL shows timing skill" iff SEL beats the mean of its placebos by > 2 SE.
    - Risk: if SEL's CVaR95 differs from CONST3's by > 2 SE, its risk change is "mechanical" iff it is not
      distinguishable from the placebos' (< 2 SE; CI reported).
    - Also the share of SEL's change that the placebos reproduce.
- **A2, fee re-optimisation.**
  - Grid of 31 fixed rules: wait W ∈ {0…120 s} × extension E ∈ {0, 10, 30 s}, plus rest-ahead x ∈ {0.1, 0.2,
    0.3}. Simulated once, re-priced exactly at fee gaps 0–7.
  - Per gap: the FIT-a-best rule's FIT-b saving vs CONST3, compared with the T9 selective policy re-fitted at
    that gap (optimistic per-order estimate).
  - **Readings** (absence-of-difference readings, reported with their CIs; 6 gaps = multiple looks):
    - "ML's gain is absorbed by a re-optimised fixed rule" iff ML − fixed < 2 SE;
    - "CONST3 is near-optimal at the current fees" iff the re-optimised rule saves < max(0.03, 2 SE) on FIT-b.
  - **Disclosed: not apples-to-apples.** The ML number is the optimistic T9 per-order estimate (biased up) on
    the T9 orders. The fixed number is a whole-order saving on the FIT-b ladder orders.
- **A3, effective passive edge by state.**
  - Every 5 s while CONST3 rests: the value of resting R units vs crossing them now, over the next 30 s.
    - Fills in the interval ending at the decision tick are removed from R: the env applies them before the
      decision, so they cannot be avoided.
    - Filled units count their price and the maker fee.
    - Unfilled units count the far touch 30 s later and the taker fee (no depth walk).
  - Also: the fill share and the break-even fee gap.
  - Buckets: terciles cut on FIT-a, right-closed, so a 1-tick spread forms its own bucket. The "level not
    visible" sentinel of own_rel / q_ahead_rel gets its own reported cell. 8 variables in all.
  - **Readings:**
    - "the state changes the edge" iff the top − bottom difference is > 2 SE on FIT-a and the same sign
      > 2 SE on FIT-b;
    - a FIT-a → FIT-b LightGBM model of the edge: "identifiable states where crossing beats resting" iff the
      FIT-b states predicted negative have a realised edge < 0 by > 2 SE.
- **A4, coherent sequential oracle** (FIT-b, n 200).
  - Method: greedy with hindsight along ONE realised path. At each point, try the 5 T9 actions on top of the
    committed plan, keep the best, and continue on that path.
  - This avoids D1's overlapping replays (no double counting). It is still anticipative.
  - Compared with: SEL; the same models at τ = 0 (the "predicted greedy"); and the placebos.

**Stage B (pre-registered, decisive): R4 as a risk reducer.**
- **Setup:** tune days, fresh seeds 8,980,000+, n 2000, S1 decisive (S0 reported). Arms: CONST3 vs R4; R3, B,
  A and TWAP reported. Day-clustered bootstrap SE (2000 resamples).
- **R4 passes only if all three hold:**
  - (a) ΔCVaR95 ≤ −1.0 bps and < 0 by > 2 SE;
  - (b) ΔU = Δmean + 0.1 × ΔCVaR95 < 0 by > 2 SE (λ = 0.1, agreed with the user: pay at most 0.1 bps of
    mean cost per 1 bps of CVaR95);
  - (c) Δmean + 2 SE ≤ +0.20 bps.
- **Pass:** R4 joins the finalists of the final test-split run as a risk reducer.
- **Fail:** reported; no re-tuning on tune days.
- R3 under the same rule is reported, not decisive.

**Checks before the runs:**
- **A self-check:**
  - D4 reproduced, including the ladder's own S0 arms on an order where SEL intervenes;
  - B equals the env's L3, and fill tagging is passive;
  - the generalised rest-ahead path equals R3 / R4;
  - the policy, placebo and plan paths equal T9's forced replays;
  - TWAP / A / B equal T8's own code path in both settings;
  - hand-computed edge labels, including a fill at the decision tick;
  - one Stage-B order on FIT days.
- **A smoke run of every mode.**
- **A blind independent review** (code and plan only; it confirmed it read no results or data and ran
  nothing).
  - It found 1 blocker, now fixed: the SE behind the A3 model reading was computed on the wrong rows.
  - Should-fixes applied: the fill-tick label; spread / sentinel buckets; per-stratum placebo matching; CIs
    for absence-of-difference readings and the A2 disclosure; S1 latency side effects; duplicate grid rules;
    smoke seeds moved off the Stage A orders.
  - The earlier smoke run had printed aggregate readings on 6 of the 800 Stage A orders. That is meaningless at
    that size, and disclosed here.
  - The review confirmed that Stage B's rule, the seed guard, the fold choice, the oracle's single path and the
    exposure identity are correct.
- **A second blind review of the fixes** found no blocker. Its two should-fixes were checked against the env
  code and needed no change: the env fills a resting order over (t−1, t] before it applies the decision at t,
  and latency stats reset each episode. Two wording nits were fixed.

**Expectations (stated before the run):**
- Stage B: R4 passes, with a smaller tail benefit once impact is on;
- A2 absorbs ML's gains at other fee gaps;
- the placebo explains most of SEL's risk change;
- the greedy oracle shows a few bps with hindsight and about 0 with predictions.

**T15: results (2026-12-07; `results/t15_risk.json`, `results/t15/`; pre-registration committed first as 50fe1ab).**
Units are bps; SEs are day-clustered bootstrap.
- **Identity checks held:**
  - The ladder's S0 CONST3 / R3 / R4 / SEL reproduce D4 exactly (R4 vs CONST3 +0.021 mean, −4.41 CVaR95).
  - TWAP / A / B match T8's code path.
  - The oracle's committed plans replay exactly.

**Stage B (decisive): R4 PASSES as a risk reducer.** Tune days, fresh seeds 8,980,000+, 2,000 orders on 43 days,
S1 = impact I1 + 100 ms latency.

| Arm | Mean | SD | p99 | CVaR95 | Worst | Δmean vs CONST3 (SE) | ΔCVaR95 (SE) |
|---|---|---|---|---|---|---|---|
| TWAP | 7.27 | 5.24 | 22.0 | 19.86 | 87.8 | +0.44 (0.05) | −1.61 (0.33) |
| A (same-schedule TWAP) | 7.72 | 6.28 | 24.6 | 22.45 | 87.6 | +0.89 (0.03) | +0.98 (0.17) |
| B | 7.35 | 6.08 | 23.6 | 21.35 | 84.5 | +0.52 (0.03) | −0.11 (0.11) |
| CONST3 | 6.83 | 6.19 | 23.5 | 21.47 | 84.5 | — | — |
| R3 rest 10% ahead | 6.60 | 5.48 | 21.8 | 19.71 | 78.0 | −0.23 (0.02) | −1.75 (0.16) |
| **R4 rest 20% ahead** | **6.40** | **4.83** | **20.2** | **18.16** | **71.0** | **−0.43 (0.04)** | **−3.31 (0.31)** |

- **The rule:**
  - (a) ΔCVaR95 −3.31 ≤ −1.0, and < 0 by 10.6 SE;
  - (b) ΔU = −0.76 (SE 0.06) < 0;
  - (c) Δmean + 2 SE = −0.34 ≤ +0.20.
  - All three hold. R3 also passes (report only).
  - S0 on the same orders: R4 Δmean −0.19 (0.05), ΔCVaR95 −3.01 (0.32).
- **R4 is better than TWAP on both mean and tail** (6.40 vs 7.27; CVaR95 18.16 vs 19.86). CONST3 has a lower mean
  than TWAP but a worse tail.
- **Mechanism:** less inventory exposure, not information.
  - The Almgren–Chriss exposure Σ R² dm² falls from 16.9 (CONST3) to 9.4 (R4). TWAP's is 10.5.
  - The unfilled share averaged over the order falls from 0.56 to 0.41.
  - On the worst 5% of orders, the timing cost falls from 14.8 to 11.8.
  - The SD of timing cost tracks √(exposure) in every arm.
- **Not pre-registered: R4 also lowered the mean.**
  - The size of the gain depends on the setting:

    | | S0 | S1 |
    |---|---|---|
    | Tune days | −0.19 | −0.43 |
    | FIT days | +0.02 | −0.22 (0.09) |

  - In S1 most of it is fewer late forced sweeps: forced-sweep cost 0.39 vs 0.94, since latency makes CONST3's
    end-of-order sweeps dearer. R4 also pays lower fees (2.39 vs 2.64).
  - The pre-registered claim is only "risk reducer at no material mean cost". The mean gain is a secondary
    observation for the test split to confirm.
- **Latency side effects** (FIT, S1): R4 sends fewer orders than CONST3 (43 vs 52 per order). There were no
  limit skips, and replace rejections were about 0.19 per order in every arm.
- **Expectation check:** the tail benefit did *not* shrink once impact was on (−3.31 in S1 vs −3.01 in S0 on tune
  days). I had expected it to shrink.

**Stage A (report only; FIT days, 800 orders).**
- **A1, skill vs luck.** SEL, the Gate 3 policy, shows **no timing skill**.
  - In S0, SEL − its matched random placebos = −0.03 mean (SE 0.03; 2-SE CI −0.08 to +0.02).
  - The placebos match SEL's intervention rate: 1.19 vs 1.20 per order, with the same in-play / on-schedule split.
  - **Risk.**
    - S0: SEL's CVaR95 change vs CONST3 (−1.04, SE 0.60) is not detectable.
    - S1: the change is −1.20 (SE 0.58), and it is "mechanical". The placebos cut the tail as much or more
      (SEL − placebo +0.39, SE 0.32), so random timing reproduces 124% (S0) and 132% (S1) of it.
  - SEL's small tail gain comes from resting ahead (its main action) at all, not from choosing when.
  - In S1, R4 is the lowest-mean and lowest-tail arm on the ladder (figure `ladder_frontier.png`).
- **A2, fees.** At the current fees (gap 3.5), **CONST3 is near-optimal**.
  - The FIT-a-best rule (wait 120 s, extend 10 s) saves 0.017 on FIT-b (SE 0.005; CI 0.008 to 0.026). That is
    detectable, but below the pre-registered 0.03 bar.
  - Re-optimised per gap:
    - at gaps 0 and 1, never waiting (= B) wins: it saves 0.31 (0.03) and 0.11 (0.03) vs CONST3;
    - at gaps 5 and 7, longer waits win slightly (0.03 and 0.05).
  - **ML vs the re-optimised fixed rule:**
    - At gap 0 the optimistic ML re-fit beats the fixed rule by 2.1 (CI 1.2 to 3.0): there ML is not absorbed.
    - At gaps 1–7 the difference is not distinguishable from 0. The CIs are ±0.5–1.0, so this is mostly absence
      of evidence, and the ML number is optimistic and not apples-to-apples (see the pre-registration).
- **A2, risk frontier** (FIT, S0, post hoc, no SEs). Across the 31 fixed rules, the tail is set almost entirely by how
  far ahead the order rests. Wait times barely matter.

  | Rest ahead | CVaR95 | Mean |
  |---|---|---|
  | none | ≈21.3 | 3.07–3.44 |
  | 10% | ≈19.0 | 3.07–3.24 |
  | 20% | ≈16.9 | 3.09–3.21 |
  | 30% | ≈15.0 | 3.15–3.25 |

  Each step of 10 points cuts CVaR95 by about 2 bps. The mean cost begins to rise at 30%.
- **A3, effective passive edge** (19,927 snapshots of CONST3 resting):
  - Resting R units for 30 s beats crossing them now by **1.35 bps per unit (SE 0.08)** at the current fees.
    55% of R fills.
  - **Break-even fee gap: 1.47 bps.** Below it, crossing wins; at gap 0 the edge is −0.97.
  - **The state changes the edge** (replicated FIT-a → FIT-b): it is higher in volatile markets (1.0 → 1.8) and with
    deep opposite-side liquidity (0.8 → 1.9). It is lower when the book (qi1: 2.1 → 0.6) or order flow leans
    against us, and with a long queue ahead (1.8 → 1.0).
  - Time left and our order's relative size make no replicated difference. The spread is almost always 1 tick,
    so it gives no reading.
  - **No identifiable states where crossing beats resting** at the current fees:
    - a FIT-a → FIT-b LightGBM edge model reaches R² 0.05 (shuffled −0.05);
    - its predicted-negative states (9% of weight) realise +0.25 (SE 0.17).
    - In the worst tercile (book against us) the break-even gap is 2.3. With a fee gap near 2 bps, the state
      would decide.
- **A4, coherent sequential oracle** (200 FIT-b orders; one realised path; no double counting):
  - **Greedy hindsight saves 2.02 bps per order** (SE 0.10; median 1.72), with 9.5 committed deviations per order,
    mostly stepping back (732) or resting 20% ahead (727). D1's overlapping 20 bps sum is not reachable.
  - **The same models acting greedily on predictions (τ = 0) capture 0.01 (SE 0.11).** SEL gets −0.13 (0.06) and
    the placebos −0.08 (0.04).
  - Honest hindsight headroom of about 2 bps exists. None of it is predictable with the current features.

**Overall:**
- **Practical result:** resting 20% ahead (R4) is a pre-registered, robust risk reducer. Under impact and latency
  on fresh tune orders it cuts CVaR95 by 3.3 bps (15%) and also lowers the mean by 0.43. It beats TWAP on both.
  Per the pre-registration, **R4 joins the test-split finalists** (B, CONST3, TWAP, R4; W20 and PPO report-only).
  When to run the test split remains the user's decision.
- The mechanism is Almgren–Chriss exposure: finishing sooner with passive orders. It is not timing skill.
- The ML policy's timing is no better than random. The fee structure explains where fixed rules win. Coherent
  headroom with hindsight is about 2 bps, but predicted headroom is about 0.
- **Natural next step (Stage C, not started; needs the user's OK):**
  - a simple cost–risk optimiser over the rest-ahead amount / trading speed, with λ fixed in advance (Almgren–Chriss
    style);
  - possibly state-dependent, using the A3 edge-by-state results.
  - The frontier above suggests the tail can be cut further (x = 0.3) for a small mean cost.


**T16: Phase A of Stage C, why R4 wins (pre-registered 2026-12-07; `benchmarks/t16_r4_mech.py`).**
- Report only, on FIT days. Val, tune and test are untouched.
- The plan behind it was agreed with the user: Stage C goes in phases A–G. Phase A audits R4 and separates its
  mechanisms before any optimiser or ML is built.
- Full definitions are in the script docstring.

**Code audit of R4 (from the code; summary).**
- **Neutral schedule:** G(t) = min(1, (⌊t/50⌋+1)/60). Catch-up checkpoints every 150 ticks (urgency 0.5), each
  followed by a 60 s wait and one 10 s extension.
- **Passive placement:**
  - Target at the next checkpoint: projected target + x, with x = 0.2 **of the parent order** for R4.
  - Rounded to the nearest of {20 … 100%} of what is left.
  - Capped by the env's ceiling: (G + 0.05 + x)·q − filled. **The cap is usually what binds.** At t = 0, R4 rests
    about 27% of the order and CONST3 about 7%.
  - The order is re-pegged when stranded. It is never upsized while at the touch.
- **Catch-ups** compare fills with G(t), not G + x. So rest-ahead changes aggressive trading only indirectly.
- **No safety buffer:** a wait can run into the horizon. The final catch-up is sent on the last tick, so under latency
  it arrives too late and the env's forced sweep executes the remainder.
- **Impact I1 depends only on cumulative quantity (no decay).** Its permanent cost is therefore schedule-independent,
  up to discretisation.

**Design.**
- **Orders:** 1,000 FIT orders, each run by every arm in every setting:
  - FIT-a 9,760,000+ n 500, whose first 300 are the D4 orders;
  - FIT-b 9,560,000+ n 500, which are the D4 orders.

  On the 800 D4 orders, TWAP / A / B / CONST3 / R4 in S0 and S1 must reproduce the T15 ladder exactly (asserted).
- **Settings:**
  - the 2×2: S0, impact only, latency only, S1;
  - sensitivity: impact ½× and 2×, taker-only impact, **decaying impact (half-life 120 s)**, and 200 ms latency.
- **Arms** (hard deadline 300 s in all):
  - TWAP, A, B, CONST3, R4;
  - **C3-LAND:** the final catch-up is timed to arrive before the horizon;
  - **C3-DAs:** deadline-aware with b = 30 s. Waits and the extension end by T − b, no new waits after T − b, plus
    LAND. Passive resting continues to the end;
  - **C3-DAh:** as C3-DAs, and it crosses everything left at T − b;
  - **R4-DAs;**
  - **PACE-0.9 / 0.8 / 0.7:** a compressed target G/α, with the deadline unchanged.
  - Sensitivity settings run CONST3, R4, C3-LAND and C3-DAs only.
- **Logged per order:** the exact IS decomposition (T15), x(t) every 5 s, remaining at T − 60/30/10 s, end-of-order
  and late-taker cost, waits, latency drops, and arrival features.

**Pre-registered readings** (report only; day-clustered 2 SE; "no difference" readings carry a CI):
- **R1:** R4 − CONST3 by cost component in each setting, and the 2×2 interaction.
  - **Selfcheck finding (10 FIT orders, before the run):** C3-LAND usually leaves the cost unchanged, because the
    env's forced sweep is priced like the last-tick market order. So under latency the "forced" label largely
    relabels end-of-order taker cost. The readings therefore use taker + forced combined (cap_tf) and the
    last-tick cost (term_cost), not the forced share alone.
- **R2:**
  - **Deadline handling:** the share of R4's mean gain reproduced by C3-LAND, C3-DAs and C3-DAh. Also, as in the
    expectation, the share of R4's **extra gain over S0**: [(arm − C3)_X − (arm − C3)_S0] / [(R4 − C3)_X − (R4 − C3)_S0].
  - **Latency side effects** per arm in LAT and S1: orders sent, skipped, rejected and dropped at the horizon.
  - R4 − C3-DAs paired (reported).
  - "R4 still wins once deadlines are handled" iff R4-DAs − C3-DAs has ΔU < 0 by > 2 SE.
  - **Pace:** "pace alone is not worse than R4" iff some PACE has ΔU(PACE − R4) not > 2 SE above 0. This is lenient
    (three alphas, and it means "not distinguishable"), so the CIs are reported.
  - **Passive volume:** net value per extra passive unit = the 30 s markout of the extra fills + 3.5.
- **R3:** x(t) bands; end-of-order cost by remaining at T − 60 s; late waits.
- **R4:** arrival conditions (size vs depth, rv60, spread, qi1, ofi_50, opposite depth, UTC hour). Terciles are cut on
  FIT-a. "Changes R4's mean gain" iff top − bottom > 2 SE on FIT-a and the same sign > 2 SE on FIT-b. Hour bins
  (16–24 h minus 0–8 h) are not ordinal. Ex-post drift buckets are explanation only.
- **R5:** extra-fill net value by the same conditions.
- **R6:** "R4's benefit is robust" iff R4's ΔU vs CONST3 < 0 by > 2 SE in every sensitivity setting.
- **R7:** 8 case orders chosen by rule (2 per category, next candidate if categories overlap), with tick traces
  for CONST3, R4 and TWAP.

**Disclosed.**
- FIT-b and the first 300 FIT-a orders were already used by T15 and T9 diagnostics to characterise R4. So the
  FIT-a → FIT-b replication is not on fully fresh orders.
- Markouts (mk30) are truncated at the order's end, which slightly works against late extra fills.

**Independent review (blind, before the run): no blockers.** The six should-fixes were applied:
- the arrival-feature length check;
- the S1 − S0 extra-gain share;
- combined taker + forced cost;
- latency side effects analysed;
- a check that the PACE multiplier reaches the executor's target;
- clearing a stale wait after a closing market order.

Nits applied: the renamed pace reading, R4 vs C3-DAs, always 8 cases, and the disclosures above.

**Expectations (stated before the run):**
- Latency, not impact, explains most of the larger S1 gain, through the end of the order.
- C3-LAND recovers at least half of R4's extra S1 mean gain, but little of its tail cut.
- R4 still beats C3-DAs on U.
- Pace alone cuts the tail at a higher mean cost.
- R4's mean gain is larger in calm markets, and its tail cut larger in volatile ones.
- Under decaying impact, R4's mean gain shrinks but stays negative.

**Selfcheck and smoke (before the run).**
- The selfcheck passed. MEx arms reproduce T15's executors in S0 and S1. The PACE multiplier reaches the executor's
  target. LAND fixed 6 of 8 dropped final orders. C3-DAh finished within 5 s of T − b in 20/20 orders.
- The smoke run (6 other FIT orders) ran the full pipeline and wrote the JSON and figures.
- Noted from the smoke run: under impact or latency, some taker fills come from resting limit orders that became
  marketable, with no market order sent. C3-DAh keeps crossing on each tick after T − b until visible depth
  completes the order.

**T16: results (2026-12-07; `results/t16_r4_mech.json`, `results/t16/`; pre-registration committed first as ed71c38).**
- FIT days only: 1,000 orders on 100 days, every arm on the same orders.
- Units are bps. SEs are day-clustered bootstrap. Δ is R4 − CONST3 unless stated.
- **Identity held:** on the 800 D4 orders, TWAP / A / B / CONST3 / R4 in S0 and S1 reproduce the T15 ladder
  exactly (asserted).

**Headline: R4 wins by cutting inventory exposure. Deadline handling plays no part. Its mean gain appears only
under impact, and depends on how impact is modelled.**

**R1, the 2×2: impact, not latency.**

| Setting | Δmean (SE) | ΔCVaR95 (SE) | ΔU (SE) |
|---|---|---|---|
| S0 (none) | −0.05 (0.07) | −4.64 (0.57) | −0.51 (0.10) |
| impact only | −0.30 (0.08) | −4.92 (0.52) | −0.80 (0.10) |
| latency only | −0.05 (0.08) | −4.73 (0.57) | −0.52 (0.11) |
| S1 (both) | −0.30 (0.08) | −4.96 (0.53) | −0.79 (0.10) |

- The interaction (S1 − IMP − LAT + S0) is +0.012 (0.004): negligible.
- **Components:**
  - S0: fees −0.14 (0.015). R4 fills 4.1% more of the order passively (q_m 0.983 vs 0.942), so it pays fewer
    taker fees. Passive price is +0.03 (0.004): slightly more adverse selection. Timing is +0.07 (0.075).
  - S1: fees −0.13, passive price −0.05 (0.017), **taker price incl. end sweep −0.18 (0.017)**, timing +0.07 (0.076).
  - Last-tick cost: S0 −0.19 (0.018), S1 −0.34 (0.031).
- **The extra S1 gain over S0 is −0.25 (0.01), and it is all impact.** How much a strategy pays for impact
  (S1 − S0 mean) differs by schedule, against the audit's "schedule-independent" expectation:
  - CONST3 / B / C3-* 3.09–3.13;
  - PACE 3.06–3.12;
  - TWAP 2.92;
  - R4 2.88.
- **Sensitivity:**
  - The gain scales with impact strength: Δmean ½× −0.18, 1× −0.30, 2× −0.53.
  - Taker-only impact: −0.15.
  - **It vanishes when impact decays** (half-life 120 s): −0.05 (0.08), the same as S0.
- **Likely explanation, not yet verified:** I1 prices a fill at the shift caused by our fills *before* it, so
  large early fills, such as R4's 27% resting order or TWAP's slices, pay less than ∫S(Q)dQ.
- **Conclusion: R4's mean gain under impact is a property of the impact model.** It should not be relied on until
  the model mechanics are traced.

**R2, mechanisms.**
- **Deadline handling explains none of R4's gain.**
  - **C3-LAND** (time the final market order to arrive before the horizon) changes the S1 mean by −0.002
    (0.0005). That is 0.7% of R4's extra S1 gain (CI 0.2–1.2%). As the selfcheck found, the forced sweep is priced
    like the market order it replaces.
  - **C3-DAs** (no waits in the last 30 s) *costs* +0.031 (0.007), with ΔCVaR95 +0.01.
  - **C3-DAh** (cross everything at T − 30 s) costs +0.17 (0.015), with ΔCVaR95 +0.22.
  - Shares of R4's mean gain: −11% (C3-DAs) and −59% (C3-DAh). Shares of R4's *extra* S1 gain over S0: 1.3%
    (CI −0.7 to 3.4%) and 13% (CI 10–16%).
  - R4 − C3-DAs: ΔU −0.82 (0.10), ΔCVaR95 −4.97. R4-DAs − C3-DAs: ΔU −0.81 (0.10). So **"R4 still wins once
    deadlines are handled": yes.** R4-DAs ≈ R4: R4 rarely has a deadline problem.
  - **Latency side effects** (S1, per order): CONST3 sends 52 orders with 0.36 dropped at the horizon; R4 44 and
    0.06; C3-DAs 54 and 0.04. Replace rejections are about 0.2 in every arm, and there are no limit skips.
    Dropped orders cost almost nothing, because the forced sweep replaces them at the same price.
- **Pace alone is not enough: "pace alone is not worse than R4" is false.** Compressing CONST3's schedule cuts the
  tail, but by about half as much as R4.

  | S0 (S1) vs R4 | Δmean | ΔCVaR95 | ΔU |
  |---|---|---|---|
  | PACE-0.9 | +0.02 (+0.26) | +3.78 (+4.09) | +0.39 (+0.67) |
  | PACE-0.8 | +0.02 (+0.23) | +3.01 (+3.35) | +0.32 (+0.57) |
  | PACE-0.7 | +0.04 (+0.22) | +2.23 (+2.53) | +0.26 (+0.48) |

  - All ΔU > 2 SE (SE 0.05–0.08). Versus CONST3, PACE costs nothing in mean (−0.01 to −0.07, n.s.) and cuts the
    tail by 0.9 / 1.6 / 2.4. So pace helps; it is just weaker than R4 at these α.
- **Passive volume:** R4's extra passive fills have a 30 s markout of −1.56 (0.65) bps (adverse selection), but
  each saves the 3.5 bps fee gap. **Net +1.94 (0.65) per extra unit (S0):** resting more is worth it.

**R3, inventory: the tail cut is exposure, as in T15.**
- Every arm's SD lines up with its Almgren–Chriss exposure Σ R² dm² (S0):
  - R4 16.7 → SD 5.67;
  - TWAP 19.2 → 6.29;
  - PACE-0.7 22.9 → 6.64;
  - PACE-0.8 25.9 → 6.99;
  - PACE-0.9 28.8 → 7.34;
  - B 31.4 → 7.71;
  - CONST3 31.7 → 7.72;
  - A 33.1 → 8.01.
- **R4 has the lowest exposure of all arms while staying 98% passive** (S0). TWAP gets near that exposure only by
  crossing 29% of the order.
- **Why R4 beats PACE-0.7 at similar average inventory** (0.353 vs 0.385): R4's 27% resting order fills in the
  first seconds (median path 1.0 → 0.74 within 10 s; figure `inventory_paths.png`). That cuts exposure early,
  when the most remains. PACE-0.7 also has a lower remainder at T − 60 s (0.03 vs R4's 0.05), but more mid-order
  exposure.
- **CONST3's end-of-order cost is concentrated in late waits:**
  - 59% of orders have a catch-up wait running into the last 60 s;
  - their last-tick cost is 0.39 vs 0.03 without (S0), and 0.69 vs 0.06 (S1).
  - R4 reaches T − 60 s with 5% of the order left; CONST3 with 23%.
- Figure note: in `inventory_paths.png` the CONST3 line is hidden under C3-DAs, because the paths are identical
  until the last 30 s.

**R4, arrival conditions: none replicate.**
- No condition changes R4's mean gain by > 2 SE on FIT-a with the same sign on FIT-b. Top − bottom on FIT-a / FIT-b:
  - size vs depth +0.17 / −0.45;
  - rv60 +0.39 / +0.35;
  - qi1 −0.50 / −0.22;
  - ofi_50 −0.34 / −0.08;
  - opposite depth +0.07 / +0.39;
  - hour −0.20 / −0.25.
  - Spread is 1 tick in almost all orders, so it has no top tercile.
- **Reported, no reading:** R4's tail cut is larger in high-rv60 orders on both splits (ΔCVaR95 −8.0 vs −2.0 on
  FIT-a; −5.2 vs −2.3 on FIT-b). That is consistent with exposure: more volatility means more value in holding
  less.
- **Ex-post drift (explanation only):** R4 is worse in 97.5% of the best-drift 20% of orders (+2.66). It is better
  in 94.5% of the worst-drift 20% (−2.87), and by −5.28 in the worst 5%. Insurance, as in T15.

**R6, robustness: "R4's benefit is robust": yes.** ΔU < 0 by > 2 SE in every sensitivity setting:
- ½× impact −0.67;
- 2× −1.03;
- taker-only −0.63;
- decaying −0.53;
- 200 ms latency −0.76.
- ΔCVaR95 is −4.8 to −5.0 in all of them. Only the mean part is impact-dependent (see R1).

**R7, cases** (`case_1..8.png`, impact + latency):
- The R4-best cases are strong adverse trends: 33.7 → 22.5 bps, and 34.0 → 27.1.
- The R4-worst cases are favourable drifts where CONST3's late inventory gained: −17.4 → −7.8, and −4.3 → +5.2.
- The two highest CONST3 end-cost orders: 23.7 → 20.2 and 9.8 → 8.8.

**Expectation check (stated before the run):**
- "Latency, not impact, explains the larger S1 gain": **wrong.** It is impact; latency adds about 0.
- "C3-LAND recovers at least half of R4's extra S1 mean gain": **wrong.** It recovers 0.7%.
- "R4 still beats C3-DAs on U": **right** (−0.82, SE 0.10).
- "Pace alone cuts the tail at a higher mean cost": **half right.** It cuts the tail at no mean cost vs CONST3,
  but less than R4, and its mean is higher than R4's under impact.
- "Mean gain larger in calm markets, tail cut larger in volatile ones": the mean part is **not supported** (no
  replication). The tail part is consistent descriptively, but untested.
- "Under decaying impact, R4's mean gain shrinks but stays negative": it shrinks to **−0.05 (0.08), not
  distinguishable from 0.**

**What this means for Stage C (Phase B onward).**
- The defensible R4 claim is **risk: about −4.6 to −5.0 CVaR95 at no mean cost** in every setting tested.
- Its mean gain under impact needs the impact-model check before it is used anywhere.
- Deadline-aware variants are not worth carrying into the frontier as R4 substitutes. They cost money, because
  they replace cheap passive fills with late taker fills. A safety buffer may still be useful for operational
  reasons, but it is not where R4's value comes from.
- The lever is **early passive volume**: how much to rest ahead, and how early. Pure pace compression is a weaker
  version of the same lever. The Phase B frontier should therefore search rest-ahead size × pace jointly, using
  Σ R² dm² as the exposure measure.
- **Next, before Phase B:** a small diagnostic of how I1 prices fills (impact cost per arm vs fill-chunk size,
  and under decay), so the frontier is not tuned to a modelling artifact.

**T17: how the impact model prices our fills (diagnostic, 2026-12-07; `benchmarks/t17_impact_fills.py`,
`results/t17_impact_fills.json`).**
- **Why:** T16 found that impact adds a different amount to each arm's mean (S1 − S0: CONST3 3.13, R4 2.88, TWAP
  2.92). Under I1 the permanent cost was expected to be schedule-independent. R4's mean gain also vanished when
  impact decayed.
- **Scope:** report only, no gate. FIT days: the first 150 FIT-a and 150 FIT-b T16 orders, reused on purpose
  because the question is about T16's result. 300 orders on 84 days.
- **Arms and settings:** CONST3, R4, TWAP, PACE-0.7 and B, under I1 without latency (IMP), I1 with 100 ms (S1),
  and decaying impact without latency (I5L0).
- **No change to `src/`.** `MarketImpact.on_fills` is wrapped to log each step's fills with the impact state
  before the update, and the step is wrapped to note the resting order's placement shift.
- **Identity asserted:** IMP and S1 IS equal T16's on the same orders. The logged quantity covers the whole order.
- No independent review was run: it is a small diagnostic whose behaviour is pinned by the identity check.

**How I1 prices fills (from the code):**
- A step's fills are all priced on the book shifted by S(Q before the step). The shift updates only after the step.
- A resting order keeps the price it was placed at. It is matched against history at p − S(now), so when our own
  fills push the shift up, it fills only if the historical price comes back to it.
- The D4 forced sweep is priced on the terminal view and does not update Q.

**Per fill, three costs are measured:**
- **paid:** the shift embedded in the price (the placement shift for maker fills, the pre-step shift for taker fills);
- **at_fill:** the pre-step shift;
- **cont:** the square-root law's continuous charge S(Q_mid). Summed over the order this is ≈ ∫S(Q)dQ, the
  same for every schedule (checked: arms within 0.015).

They split into stale = at_fill − paid and chunk = cont − at_fill.

**Result: R4's impact advantage is entirely the step-level ("chunk") pricing.**

| IMP, mean per order | paid | cont | chunk discount | impact cost (T16: IMP − S0) | residual |
|---|---|---|---|---|---|
| CONST3 | 2.82 | 3.06 | 0.25 | 2.89 | 0.07 |
| R4 | 2.58 | 3.08 | 0.49 | 2.65 | 0.07 |
| TWAP | 2.66 | 3.07 | 0.39 | 2.74 | 0.08 |
| PACE-0.7 | 2.76 | 3.07 | 0.30 | 2.82 | 0.06 |
| B | 2.87 | 3.06 | 0.19 | 2.93 | 0.06 |

- **R4 − CONST3 (IMP):**
  - impact cost −0.235 (SE 0.012);
  - paid −0.233 (0.009), of which chunk discount +0.248 (0.009), stale +0.001, continuous +0.015 (0.001);
  - residual −0.002 (0.007).
- **S1 is the same:** impact cost −0.222 (0.015), paid −0.232, chunk +0.246, residual +0.010 (0.010).
- **Stale placement prices play no part** (≤ 0.02 in every arm). Most likely, a resting order left behind by the
  shift is stranded and re-pegged before it fills again.
- **Why R4 gets the biggest discount:** its fills are lumpier (mean 5.0% of the order vs 4.0%), and the lumpiest
  fill comes at t = 0, when Q = 0. That is where the square-root curve is steepest, so the part of the order that
  fills in that step pays no impact, against (2/3)·S(ΔQ)·ΔQ under the continuous law.
  - TWAP's 20% slices give the second-largest discount. B's small re-pegged fills give the smallest.
- **Under every arm, step pricing undercharges impact by 6–16%** of the continuous charge (0.19–0.49 of about 3.06).
- **With decaying impact (I5L0):**
  - the continuous charge is no longer schedule-independent: R4 +0.11 (0.004) vs CONST3, because front-loaded
    impact has less time to decay before later fills;
  - the chunk discount (+0.23) still applies, so R4 pays −0.12;
  - R4 − CONST3 IS is +0.15 (0.16), n.s. That is consistent with T16's I5 result (−0.05, 0.08).

**Reading.**
- **R4's mean gain under impact (−0.23 to −0.26 in T16, and most of T15's tune-day S1 gain over S0) comes from how
  the simulator discretises impact,** not from a market mechanism. With the square-root law's continuous charge,
  every schedule pays the same (within 0.015), and R4's mean advantage under I1 would be about −0.235 + 0.248 ≈ +0.01.
- Whether real markets charge a large single fill less than the continuous law is an open empirical question. A
  block filled at once does trade at the pre-trade price, but large passive fills usually come with selling pressure
  that the replay cannot show. **The conservative reading is to not credit it.**
- **R4's defensible claim is the tail cut:** −4.6 to −5.0 CVaR95 in every setting, including no impact, at about
  zero mean cost. On FIT days the no-impact mean is −0.05 (0.07); on tune days it was −0.19 (0.05), from fees.
- **Correction to T15's write-up:** "in S1 most of [R4's mean gain] is fewer late forced sweeps" should read: most
  of the S1 gain over S0 is the step-level impact discount (T17). Latency adds about 0 (T16). The T15 pass itself
  was about the tail and is unaffected.

**Consequence for Phase B onward (needs a decision):** comparisons under impact should not reward lumpy or
front-loaded fills for a discretisation effect. The options:
1. report a continuous-charge adjustment (IS − paid + cont) next to the raw IS, with no simulator change;
2. change `src/` so a step's fills are charged progressively (∫S over the step). That would change all impact
   results, so T15 and T16 would need re-running in their impact settings.
3. leave it as is and state the caveat.

---

### T18 · Market-impact audit (FIT only, report-only)

**Why:** before correcting T17's step-pricing artefact or starting Phase B, separate the numerical artefact from
real, state- and action-dependent impact, and find what the data can and cannot support. The full write-up is in
`docs/IMPACT_AUDIT.md`. Script `benchmarks/t18_impact_audit.py`; results `results/t18_impact_audit.json` and
`results/t18/`.

**Findings:**
- **Mechanical cost is negligible.** Walking the visible book costs < 0.1 bps, and depth refills within about 1–2 s.
  The env's 0.3 s depletion half-life is about right. A separate E1 is not worth building.
- **Our orders are outside the visible book.** The median order is 2.3× the 20-level depth; 49% exceed 10% of
  5-minute volume.
- **Taker bursts:** the response is concave in size (43 BTC → about 3.4 bps at 5 s) and 70–95% persists at 300 s.
  Minute-scale flow shows no reversal.
- **State dependence is real but moderate, and replicates on May:** the 5-minute flow coefficient is +20–25% in a
  thin book and +25–35% at high intraday volatility.
- **Confounding:** controls for pre-existing pressure halve the persistent size effect. I1's amplitude is more
  likely too high than too low for an uninformed trader (plausibly 0.5–1.0× I1).
- **Models:** linear-with-state ≥ LightGBM beyond the next snapshot. Classifiers mostly learn state (drift already in
  the replay). ML adds nothing for impact.
- **R4 under corrected accounting** (FIT, 300 orders): ΔCVaR95 about −4.8 (a passes); Δmean +0.17 (0.16), so b and c
  fail.

**Recommendation (needs a decision):**
- **E2** (I1 with fill-sequential charging) as the deciding environment.
- **A robustness ensemble:** ×0.5 / ×1.5 amplitude, taker-only, and E3 (transient share about 0.2–0.25 plus a state
  multiplier, fitted on FIT-a and frozen).
- **E0** as a guard rail.
- **Next:** build E2, then E3; re-measure on T16's 1000 FIT orders with counterfactual plots. The corrected tune
  re-measurement is only for a formal claim, and only with your approval.

---

### T19 · E2: integrated impact charge (src change, opt-in)

**Why:**
- T17 showed that every fill in one env step is matched on the book shifted by S(Q before the step), so a step's own
  fills never pay for the impact they cause.
- The undercharge is 6–16% of the impact charge. It favours lumpy and front-loaded schedules and the forced sweep.
- The user approved E2 first (T18 follow-up).

**What changed:**
- **`src/envs/market_impact.py`:**
  - new `impact.charge`: `"shift"` (default, the original behaviour) or `"integrated"` (E2);
  - new `MarketImpact.integrated_adjust(fills, ts)`.
  - Each step's counted quantity q pays the square-root integral
    arrival·(2/3)·y·σ_D/√V_D·[(Q0+q)^{3/2} − Q0^{3/2}].
  - The adjust is that integral minus the shift the fills were matched under (side·S0·tick·q).
- **Matching and fill prices are unchanged:** passive limit prices, fill selection and the book walk.
- **`src/envs/lob_execution_env.py`:**
  - the adjust is accumulated per step (`_impact_account`), including the end-of-horizon forced sweep;
  - it is added to IS as `ImplementationShortfall.impact_adj_bps` (included in `is_total_bps`);
  - it enters the dense MTM potential, and the completion mark foresees the integral that finishing would pay;
  - `info["impact_acct_bps"]` reports adj, integral, embedded and the forced-sweep share.
- **`src/envs/reward.py`:** the new IS field and argument, defaulting to 0.
- **`benchmarks/t9_diag.py`:** the exact IS reconstruction includes the adjust.

**Impact resets between parent orders.** `MarketImpact` is created afresh at every `reset`, which is right for
independent counterfactual episodes. A continuous desk simulation would need impact carried forward, which is not
modelled.

**Tests** (`tests/test_market_impact.py`, 25 pass):
- the step charge equals (2k/3)·[(Q+q)^{3/2} − Q^{3/2}];
- invariance to 24 random subdivisions of the fills, buy and sell;
- count="taker" and decay;
- `"shift"` vs `"integrated"`: identical fills (prices, quantities, maker flags, forced), and the IS differs by
  exactly `impact_adj_bps`;
- **end to end against no impact** (MARKET-only, front-loaded / sliced / sweep-only, both sides):
  IS(E2) − IS(off) = (2/3)·k·Q^{3/2} exactly;
- the dense reward telescopes, and Φ(0) includes the completion integral.

**Independent blind review:** no correctness bug in the accounting (math, sign, units, the matched-under shift
for maker, taker, latency, cross-fill and forced fills, decay timestamps, reset).
- **Fixed:** the dense completion mark now foresees the E2 charge; `charge: null` is accepted; the info key
  appears only when impact is on; the end-to-end test was added.
- **Noted, unchanged:**
  - the TWAP-shadow baseline has no impact (impact + `subtract_twap_baseline` is already refused);
  - `is_exec_bps` and `p_avg` exclude the adjust, and only `is_total_bps` includes it;
  - **modelling:** a large market order pays both the walk through visible depth and the full integral. See the
    overlap discussion in the T19 report.

**Full suite:** 355 pass. The 6 failures (bulk backfill, L2 capture, orchestrator) fail identically on the
unchanged code, so they were already there.

**FIT smoke check** (T17's first 6 orders × CONST3 / R4 / TWAP; `/tmp/review_checks/e2_smoke.py`):
- the I1 IS reproduces T17 exactly, and fills are identical with and without E2;
- the impact integral is identical across strategies for each order;
- the adjust is within 0.04 bps of T17's discount;
- R4 − CONST3 rises by +0.17 bps under E2.

**Review of the user's T18 follow-up proposals:** see `docs/IMPACT_AUDIT.md` §5. In short:
- **Build:** a bounded, mean-1 state multiplier on previous-5-min depth, 60 s volatility and volume / time of day;
  causal σ_D / V_D with y refitted; depletion recorded in historical coordinates.
- **Quantify, then bracket:** forced-sweep extrapolation, which overlaps with the E2 integral.
- **Sensitivity members only:** a participation term on taker fills (P-weak / P-strong), never stacked with E3's
  transient component.
- **Required before RL under impact:** observations consistent with the impacted book.
- **Opportunity study:** extend T9 only where it differs (impact, reducing quantity, pace, the directional
  signal); first re-score T9's points with the state-only signal.

### T20 · Step 2: causal σ/V, E3, participation variants, depletion and sweep options (src change, opt-in)

**Why:** the user's Step 2 approval (T19 follow-up): remove the same-day σ/V leak; build E3 (state multiplier +
transient share); add P-weak / P-strong (participation term with the user's corrections); record depletion in
historical coordinates; add a sweep-overlap bracket and a fixed order size; compare speed penalties.

**Calibration** (`benchmarks/t20_impact_calib.py` → `results/t20_impact_calib.json`, FIT-a fit, FIT-b check):
- causal y = 1.396 (SE 0.046) vs same-day 1.419; FIT-b R² equal (0.476);
- multiplier on depth5m / vol60 / gross5m / time-of-day volume, bounded [0.75, 1.35], flow-weighted mean 1;
  FIT-b R² 0.4762 → 0.4837 (FIT-b also used for the sign check: not clean out-of-sample);
- transient share 0.14, half-life 60 s (confounded; sensitivity anchor); E3 y = 1.330 / 0.900 (level match);
- conditional response distributions by size × state: imbalance is drift (analyst only); volatility moves the
  tails, not the mean.

**Code:** `src/envs/impact_state.py` (new, shared by calibration and simulator), `src/envs/market_impact.py`
(level model, participation term, historical depletion), `src/envs/lob_execution_env.py` (`sweep_beyond`,
`fixed_qty_btc`, causal σ/V, per-day state, tape-seeded market volume). Defaults unchanged.

**Tests:** `tests/test_impact_step2.py` 19 + `tests/test_market_impact.py` 25 pass. Full suite 374 pass; the 6
old failures unchanged.

**Independent blind review:** no sign, unit or leak error. Fixed: participation volume warm-up, E3 level match,
day-start state, `last_level` validation, argument checks, `causal_sv` guards, a test that passed on a constant
multiplier. Disclosed: FIT-b selection, `causal_sv` covers FIT days only, historical depletion as the
conservative bracket.

**Speed comparison** (`benchmarks/t20_members.py` → `results/t20_speed.json`, 40 FIT orders, report only):
- SWEEP − TWAP penalty vs E2: E3 +0.67, P-weak +0.33, P-strong +1.33 bps → P-strong covers E3 + P-weak; no further
  taker-speed variant;
- R4 − CONST3: unchanged in every member (≤ 0.06 bps); both are 95–99% passive, so no member prices passive speed —
  this goes to the liquidity-realism check;
- E3 raises TWAP's maker share 0.64 → 0.76 (mechanism to verify);
- sweep extrapolation: 0.92 ± 0.33 bps on the SWEEP arm only.

**Critical review of the benchmark and research directions:** `docs/IMPACT_AUDIT.md` §6.6. In short: 5 min / 8 BTC
is 3.5% median participation, 30 min / 20 BTC 1.4%; equal power at 30 min costs roughly 14× the compute; 30-min
headroom depends partly on the speed assumptions; headroom = menu oracle minus a placebo menu oracle.

Val and test untouched; the reserved tune confirmation unused.
