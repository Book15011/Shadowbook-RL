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
