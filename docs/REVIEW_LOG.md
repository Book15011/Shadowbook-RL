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

## R-002 · Frozen L3 `VecNormalize` sample count is ~1.0M, not ~20M

- **Status:** suspected, not investigated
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

## R-003 · Cumulative target is 0 at tick 0, so L2's first decision cannot set a target

- **Status:** confirmed (design limit); fix undecided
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

- **Status:** open question, not a defect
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
