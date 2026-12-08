# T18: Market-impact audit (FIT only, report-only)

Branch `feat/t7-learn`. Val and test untouched. No simulator change, no training.

## Short answers

| Question | Answer |
|---|---|
| What does the simulator model correctly? | Book mechanics, tape-driven passive fills, fees, latency, replenishment speed, I1's 5-minute amplitude and its permanence. |
| What is calculable from the book? | Fill price, levels, slippage, size vs depth, immediate best-price change, spread, visible refill. Already computed; the mechanical cost is < 0.1 bps. |
| What is estimable from history? | The response curve 0–300 s by size and state; a modest state multiplier (thin book +20–25%, high intraday volatility +25–35%, replicated on May); a small transient share (about 20–25%, 1–5 min). All confounded: about half of the persistent response is explained by pre-existing pressure. |
| What is not identifiable? | The causal impact of our orders at our sizes (2–9× visible depth), other traders' reaction, permanent vs transient for an uninformed trader, the impact of our resting quotes. Bound with an ensemble. |
| Are simple models enough? | Yes. A linear model with state matches or beats LightGBM beyond the next snapshot. |
| Do classifiers or ML add value? | Not for impact. Their power is mostly state (drift), which the replay already contains. |
| How should T17 be corrected? | Charge impact fill-sequentially within a step (E2). Under I1 this removes no legitimate advantage; legitimate ones come from drift timing, passive vs aggressive execution, and E3's transient and state terms. |
| Which environment decides? | E2 (corrected I1) decides, and claims must keep their sign across an ensemble (×0.5 / ×1.5 amplitude, taker-only, E3). E0 stays as a guard rail. |
| R4 after correction | The tail cut survives (ΔCVaR95 about −4.8, criterion a); the mean edge does not (b and c fail on FIT, n = 300). |

## 1. What the simulator does today (code audit)

Files: `src/envs/lob_execution_env.py`, `src/envs/matching_engine.py`, `src/envs/market_impact.py`.

| Mechanism | What the code does | Verdict |
|---|---|---|
| Data | L2 snapshots every 100 ms, exactly 20 levels a side; Bybit trade tape (RPI dropped). No order IDs, so no individual traders and no metaorders. | Fixed limit of the data |
| Market / IOC orders | Walk the visible 20 levels level by level (`walk_market_fill`). Anything the visible book can't hold stays unfilled; it is never given an invented price. | Correct mechanically |
| End-of-horizon forced sweep | Walks the visible book. The remainder beyond 20 levels is priced by extending the book at its visible density (`_sweep_fills`). | An assumption, but reasonable |
| Resting orders | Queue position comes from the visible size at the price. Fills come only from real tape trades (R-006). Cancels are spread pro rata (R-020). Crossing liquidity trades with us (R-023). | Correct; the best-supported part |
| Latency | 0 / 100 / 200 ms, applied on arrival. | Correct |
| Fees | Maker 2.0, taker 5.5 bps. | Correct |
| **Liquidity we take, without impact (E0)** | The next snapshot is the untouched historical book, so our taker volume fully refills within 100 ms. | **Unrealistic for large orders** |
| Depth depletion (I1) | Taker volume is removed at its absolute price and refills with a 0.3 s half-life. In practice nearly inert, because the price shift moves the book past the depleted levels. | Weak; overlaps the price shift |
| Price impact (I1) | I = y·σ_D·√(Q/V_D), with σ_D and V_D taken over the whole day. Permanent, no decay (I5 adds decay). The whole book shifts. All fills count (I4 counts taker fills only). | See below |
| Step pricing (T17) | The shift updates only after a step's fills, so a step's fills are all priced at the shift from before the step. | **Numerical artefact** |
| State dependence | None: the impact doesn't depend on the current depth, spread, volatility, imbalance or flow. | **Missing** |
| Other traders' reaction | The historical flow is replayed unchanged: nobody reacts to our orders except through the whole-book shift. | Not identifiable from this data |
| Observations under impact | Stay historical (documented). Fine for fixed rules; a learner would need the impacted book. | Known limit |

**The key point about I1.** With permanent impact and no decay, the total impact an order pays (charged continuously)
is ∫ y·σ_D·√(Q/V_D) dQ = ⅔·y·σ_D·Q_total^{3/2}/√V_D. It depends only on the total quantity, not on when or how it was traded.
So "every schedule pays the same impact" (T17) is **a property of the I1 model**, not of the correction. Fixing the step
pricing removes a numerical error. Schedule- and state-dependent impact can only come from a richer model: transient (decaying)
impact, and an impact size that depends on the market state. That is exactly the distinction you asked for.

## 2. What the order book and tape show (T18 diagnostics, FIT only)

**Scope:**
- 100 FIT days (FIT-a: 79 days, Feb–Apr; FIT-b: 21 days, May).
- 5.3M taker-flow events, 1.35M limit add/cancel events, 144k 1-minute and 29k 5-minute flow buckets.
- Script `benchmarks/t18_impact_audit.py`; results `results/t18_impact_audit.json`; figures `results/t18/`.
- Everything is **observational and report-only**. Val and test were not touched, and nothing is simulated.

### 2.1 The book against our orders (`book_vs_orders.png`)

| Quantity (one side) | p5 | median | p95 |
|---|---|---|---|
| Touch depth, BTC | 1.6 | 5.1 | 11.9 |
| 20-level depth, BTC | 3.7 | 8.4 | 18.1 |
| Span of the 20 levels, bps | 0.47 | 0.67 | 0.98 |
| Our order size, BTC | 4.4 | 19.1 | 81.9 |
| Our order / 20-level depth | 0.54 | 2.3 | 9.6 |
| Our order / 5-min market volume | 0.8% | 9.6% | 88% |

- **The spread is one tick 99.7% of the time.** The whole visible book spans less than 1 bp.
- **A typical order is 2.3× the visible 20-level depth.** 49% of orders exceed 10% of the 5-minute volume, and 21%
  exceed 30%.
- **So most of our size is outside what the visible book can price.** Its cost is set by replenishment and price
  response, not by the levels we can see.

**Walking the visible book** (market orders sampled once a minute):

| Q (BTC) | 0.5 | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Book holds Q | 98% | 95% | 89% | 68% | 35% | 9% | 0.6% |
| Mean slippage beyond the touch when it holds, bps | 0.03 | 0.04 | 0.04 | 0.05 | 0.05 | 0.06 | 0.14 |
| Mean levels used | 2.2 | 3.0 | 4.6 | 9.3 | 15.2 | 18.8 | 19.9 |

**The mechanical cost of walking the book is tiny,** under 0.1 bps whenever the book holds the order. It cannot be
what separates strategies.

### 2.2 Price response to taker flow (`event_response.png`)

**Method:**
- Events are 100 ms intervals with net taker flow.
- The response is the mid move in the trade's direction, measured from the snapshot before.
- Standard errors are day-clustered bootstrap.

Response by the burst's size relative to the typical (60 s mean) touch depth:

| Size / typical touch | Share of events | Median BTC | Next snapshot | 1 s | 5 s | 60 s | 300 s | I1 as the env applies it |
|---|---|---|---|---|---|---|---|---|
| < 0.1 | 87% | 0.05 | 0.07 | 0.16 | 0.20 | 0.22 | 0.15 | 0.18 |
| 0.1–0.3 | 7% | 0.7 | 0.33 | 0.63 | 0.74 | 0.72 | 0.55 | 0.90 |
| 0.3–1 | 4% | 1.9 | 0.53 | 0.91 | 1.02 | 0.97 | 0.90 | 1.52 |
| 1–3 | 1.4% | 5.0 | 0.84 | 1.23 | 1.33 | 1.32 | 1.26 | 2.58 |
| 3–10 | 0.4% | 13.6 | 1.40 | 1.79 | 1.90 | 1.62 | 1.42 | 4.37 |
| > 10 | 0.09% | 43 | 2.86 | 3.42 | 3.46 | 2.67 | 2.77 | 8.08 |

Standard errors are 0.01–0.10 bps up to 60 s and 0.1–0.85 bps at 300 s. The full table, including BTC bins and
standard errors, is in the JSON.

**What it shows:**
1. **The response is strongly concave in size.** A 43 BTC burst moves the mid about 3.4 bps; a 0.7 BTC burst about
   0.7 bps.
2. **Part of the 5 s peak is already in the next snapshot:** about 35% for the smallest bursts, rising to 85% for
   the largest. The rest builds over about 1–5 s.
3. **Little of the move reverts.** At 300 s, 70–95% of the peak remains.
   - For 1-minute and 5-minute buckets, the previous bucket's flow does not predict the next bucket's move
     (correlation −0.002 and −0.009).
   - At these horizons the response is close to permanent.
   - In I1-like terms, the transient part is about 20–25% of the peak and decays over 1–5 minutes.
4. **I1 applied to a single burst overstates it about 2–3×** (8.1 vs 3.4 bps for the largest bursts).
   - That comparison is not quite fair to I1, which was calibrated on *5-minute aggregated flow* (see 2.4).
   - It is a warning, though: the env's impact for a fast, lumpy order is above anything a single historical burst
     shows.
5. **Probability of a move against the trader** (next snapshot / 60 s):
   - more than 1 bp: 1% / 43% for the smallest bursts and 81% / 55% for the largest;
   - more than 3 bps: about 0% / 30% and 36% / 48%;
   - more than 5 bps: about 0% / 21% and 15% / 41%.
   - At 60 s the probabilities barely depend on size. Background volatility dominates.

### 2.3 Liquidity replenishment (`replenishment.png`)

- **Hit-side top-5 depth drops by about 20–30% on bursts above 0.3× the typical touch,** and is back at or above its
  typical level within about 1–2 s.
- **After the largest bursts the spread is 7–18 ticks in the burst's own snapshot,** 2–3 ticks 100 ms later and
  about 2.5 ticks after 1 s.
- **The env's depletion half-life of 0.3 s is therefore about right,** and E0's full refill by the next 100 ms
  snapshot is only slightly optimistic.
- **So a separate "mechanical depletion" environment would add little.** At our pace, the visible book has refilled
  before our next child order.
- **The economically relevant cost is the price response, not missing depth.**

### 2.4 Same flow, different market state (`flow_impact_by_state.png`)

- **Fit:** 5-minute bucket mid move regressed on the I1 form σ_D·√(net flow / V_D).
- **Overall coefficient:**
  - 5-minute buckets: 1.42 on FIT-a, out-of-sample R² 0.48 on FIT-b (1.28 when refitted on FIT-b);
  - 1-minute buckets: 1.06.
  - The env uses 1.29.

**The coefficient by state** (tercile cuts set on FIT-a and applied to both halves):

| State in the previous 5 min | Low | Mid | High |
|---|---|---|---|
| 20-level depth, FIT-a / FIT-b | 1.53 / 1.55 | 1.41 / 1.27 | 1.21 / 1.26 |
| Touch depth, FIT-a / FIT-b | 1.56 / 1.45 | 1.30 / 1.30 | 1.20 / 1.24 |
| 60 s volatility, FIT-a / FIT-b | 1.11 / 1.17 | 1.19 / 1.20 | 1.56 / 1.44 |

**Reading:**
- **The same flow moves the price about 20–25% more in a thin book than in a deep one,** and about 25–35% more when
  intraday volatility is high.
- **Both effects replicate on the held-out May days.** That is a real, legitimate, state-dependent impact difference
  of the kind you described.
- **It is moderate:** ±15–25% around the I1 level, not a factor of several.

### 2.5 Causal impact versus informed or pre-existing flow

Regression of the event response on √(size / typical touch), with and without controls for book imbalance and the
5 s and 60 s flow before the event:

| Horizon | Next snapshot | 1 s | 5 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|---|---|
| Size coefficient, raw | 0.18 | 0.29 | 0.32 | 0.32 | 0.32 | 0.31 |
| Size coefficient, with controls | 0.17 | 0.21 | 0.19 | 0.17 | 0.16 | 0.15 |

- **The immediate response is mechanical and survives the controls.**
- **About half of the persistent response is explained by pressure that existed before the trade.** Book imbalance
  alone has a coefficient of about 0.6–0.7.
- So historical "impact" at 5 s and beyond mixes the causal effect of the trade with informed flow and momentum.
- **The 5-minute regression in 2.4 is exposed to the same confounding, so I1's amplitude is more likely too high
  than too low** for an uninformed trader like ours.
  - A plausible causal range is about 0.5–1.0× I1.
  - The data cannot narrow it further.

### 2.6 Passive orders

- **Large touch adds and cancels** (≥ 2 BTC, median 3.1 BTC, with no trade on that side) are followed by mid moves
  of about 0.17 bps at 1 s and 0.24 bps at 60 s, in the direction the quote change implies.
  - Adds and cancels show almost the same pattern (0.24 / 0.24 bps).
  - That suggests other traders' quoting reacts to the same information rather than causing the move.
- **For our resting orders this gives an upper bound of about 0.2–0.25 bps** of "passive impact" per resting
  clip. That is small next to the 2 bps maker fee.
- **The I1 (all fills) vs I4 (taker fills only) pair already brackets it.**

### 2.7 Models: equations, regressions, classifiers, ML

- **Train:** FIT-a, with LightGBM on ≤ 1.5M rows.
- **Evaluate:** FIT-b.
- **"Incremental"** = prediction(Q) − prediction(Q → 0): the part due to our size, not the state.

**Out-of-sample R² on FIT-b:**

| Model | Next snapshot | 5 s | 60 s |
|---|---|---|---|
| Constant (trade sign only) | −0.04 | 0.00 | 0.00 |
| I1 form, daily σ / V | 0.29 | 0.016 | 0.001 |
| √(size / touch) | 0.32 | 0.024 | 0.002 |
| √(size / g60) × vol | 0.29 | 0.016 | 0.001 |
| Linear with state (size × 7 state variables) | 0.48 | **0.065** | **0.007** |
| LightGBM (size + state) | **0.56** | 0.062 | 0.005 |

**Mean incremental impact on FIT-b, bps** (all models give about the same at 5 s):

| Model | 5 s |
|---|---|
| I1 form | 0.133 |
| Linear with state | 0.141 |
| LightGBM | 0.132 |

**AUC on FIT-b, P(move against > 3 bps) at 5 s:**

| Model | AUC |
|---|---|
| Size only | 0.65 |
| State only | 0.77 |
| Size + state (logistic) | 0.78 |
| LightGBM | 0.79 |

**Reading:**
- **Beyond the next snapshot, a linear model with state matches or beats LightGBM.** LightGBM's only win is the
  immediate move, which is mechanical and which the simulator's book walk computes exactly anyway.
- **Classifiers mostly learn *state*, not impact:**
  - "state only" is almost as good as "size + state";
  - at 60 s, size adds about 0.00–0.01 AUC;
  - so their predictive power is about the market's drift, which **is already in the replay**.
- **Pricing it again as impact would double-count it.**
- **Calibration by size on FIT-b** (5 s, 1–3× touch: realised 1.14, linear 1.05, LightGBM 1.23, I1 0.54):
  - the I1 form is too flat across single bursts;
  - √(size / touch) with state terms is the better shape at the burst level.
- **Verdict on ML:** it adds no predictive or economic value for impact here. Use analytic forms with a few state
  multipliers.

## 3. Assessment

### 3.1 What the simulator models correctly
- **Book mechanics:**
  - walking the visible book;
  - queue position;
  - fills only from real tape trades;
  - pro-rata cancels;
  - crossing liquidity;
  - fees;
  - latency.
- **Replenishment speed** (0.3 s half-life). This matches the observed refill within about 1 s.
- **The I1 amplitude at the 5-minute aggregate level** (1.29 vs 1.28–1.42 observed). As an upper bound for an
  uninformed trader, I1 is reasonable.
- **Permanence:** the data show little reversion within 5 minutes, consistent with I1's lack of decay.

### 3.2 What is wrong or missing
1. **Step pricing (T17).** A numerical artefact worth 6–16% of the impact charge, favouring lumpy and front-loaded
   fills. It must be fixed.
2. **No state dependence.** The data support ±20–25% for depth and ±25–35% for intraday volatility, replicated on
   held-out days.
3. **No transient component.** It is small, about 20–25% of the peak, decaying over 1–5 minutes, but it is the only
   source of genuine schedule dependence.
4. **The impact of lumpy fills is uncertain.** I1 charges a burst of Q more than any historical single burst shows,
   while the continuous I1 charge treats lumps and slices alike.

### 3.3 What is calculable from the book (exact, no model)
- Liquidity per level.
- Fill price, levels used and slippage for any visible quantity.
- Quantity relative to touch and depth.
- The immediate best-price change after consumption.
- Spread.
- Replenishment of the levels we can see.

All of this is already computed by the matching engine. There is nothing to add.

### 3.4 What is estimable from history (observationally)
- The response curve over 0–300 s by size and state.
- The share of the response that persists.
- Probabilities of adverse moves.
- State multipliers for depth and volatility.
- The association of passive quote changes with later moves.

All of these come with the confounding caveat in 2.5.

### 3.5 What is not identifiable without a reactive simulator (or real trading)
- **The causal impact of *our* orders at our sizes.** 2–9× the visible depth and 10–90% of 5-minute volume is far
  outside the support of single historical events.
- **How other traders react to us:** front-running, liquidity withdrawal, quote fading.
- **The split between permanent and transient impact for an uninformed trader.**
- **The causal impact of our resting quotes.**

The honest treatment is to **bound** these with an ensemble of environments, not to estimate them.

### 3.6 Challenge to the proposal

I agree with the goal, but would cut the programme down. The data answer several parts already:

- **E1 (mechanical depletion) as a separate environment is not worth building.**
  - Book refill is fast and visible slippage is under 0.1 bps.
  - E1 would be E0 plus about 0.05 bps.
  - The existing depletion code already covers it.
- **E3 cannot be calibrated causally from this data.**
  - The data support only *bounded*, modest extensions of I1: a state multiplier and a small transient component.
  - A rich learned impact model, or a classifier-driven environment, would mostly encode the market's drift.
    That drift is already in the replay, so it would be counted twice.
  - It would also hand the agent a detailed evaluator to over-fit.
- **The "state- and action-dependent advantage" that remains is small:**
  - state multiplier ±20–25%;
  - schedule dependence ≤ 20–25% of the impact charge, and only the part that decays within a few minutes.
  - For a median order (I1 total about 3.9 bps, continuous charge about 2.6 bps), the largest legitimate impact
    difference between reasonable schedules is a few tenths of a bp.
  - Strategies should not expect large impact-driven gains.
- **A learned action-dependent impact head in the analyst risks circularity.**
  - Incremental impact is almost a closed-form function of size and state.
  - A learned head would just re-learn the evaluator.
  - Better: give the strategist an analytic impact *estimate* fitted on FIT-a history, separate from the frozen
    evaluation model. Keep the state-drift predictors the analyst already has.
  - Treat it as a hypothesis to test in Phase B, not a prerequisite.
- **R4's mean advantage does not survive the correction; its tail advantage does.** See 3.8.
  - The correction removes an advantage that I1 itself never justified. It does **not** remove any legitimate
    advantage: under I1 the continuous charge is schedule-independent by construction.
  - Legitimate advantages remain available through timing with the drift (already in the replay), passive versus
    aggressive execution (the I1/I4 bracket), and the transient and state terms of E3.

### 3.7 Recommended environments

| Name | Definition | Role |
|---|---|---|
| E0 | Replay, no impact | Guard rail and report only |
| E1 | E0 + existing depletion | Not built separately (≈ E0) |
| **E2** | **I1 with fill-sequential (continuous) charging inside a step;** σ_D and V_D as now | **Primary deciding environment** |
| E3 | E2 + transient share 0.2–0.25 (decay τ fitted on FIT-a event curves, 1–5 min) + state multiplier on previous-5-min depth and 60 s volatility (fitted on FIT-a, checked on FIT-b, then frozen) | Robustness member |
| Ensemble | E2 amplitude ×0.5 and ×1.5; E2 taker-only (I4); E3 | Claims must keep their sign in every member |

**Why E2 decides, not E3:**
- E2 is simple, already calibrated and not tuned to the agent.
- E3's extra terms are modest and partly uncertain.
- A claim should not depend on them, but it must not be reversed by them either.

**Implementation** reuses `MarketImpact`:
- the sequential charge is a change inside its fill loop;
- E3 adds two config fields.

### 3.8 R4 under corrected accounting (FIT, T17's 300 orders, R4 − CONST3)

| Setting | Δmean (SE) | ΔCVaR95 (SE) | ΔU (SE) | Stage B criteria |
|---|---|---|---|---|
| IMP raw | −0.08 (0.16) | −5.10 (0.71) | −0.59 (0.20) | (a), (b) pass; (c) fails |
| IMP corrected | +0.17 (0.16) | −4.84 (0.72) | −0.31 (0.20) | (a) only |
| S1 corrected | +0.18 (0.16) | −4.87 (0.77) | −0.31 (0.20) | (a) only |
| I5L0 corrected | +0.39 (0.16) | −4.81 (0.74) | −0.10 (0.20) | (a) only |

- **n is small here** (300 orders).
  - On T16's 1000 FIT orders, the corrected Δmean is about −0.30 + 0.25 ≈ −0.05.
  - On tune days, the uncorrected S0 (no impact) result already passed all three criteria.
- **A formal corrected recompute on the T15 tune seeds needs one re-run with fill logging.** It would be a disclosed
  re-measurement with no selection.
- **Whether that counts as the reserved tune re-use is your decision.**
- I recommend running it on FIT first (cheap, no tune use) and spending the tune use only if a formal claim needs it.

### 3.9 Safeguards
- **The evaluation impact model (E2, E3, ensemble) is fitted on FIT-a only,** checked on FIT-b and frozen before any
  agent is trained against it.
- **The agent never observes the impact shift directly.** Observations stay historical (a known limit).
- **The analyst's impact estimate is a separate fit on history,** never the evaluator's own function.
- **Only *incremental* impact (Q vs Q → 0) is charged.** State-only drift is never priced as impact, because the
  replay already contains it.
- **The mechanical immediate move is not added on top of depletion.**
- **Future information is used only as labels** (as in T18).
- **Equations, regressions and ML are compared on held-out days** (done here; ML lost).
- **Val and test stay untouched.**

### 3.10 Next steps and cost

| # | Step | Cost | Uses |
|---|---|---|---|
| 1 | E2: fill-sequential impact charging in `src/` + unit test that splitting a step's fills doesn't change the cost + identity check with impact off | about half a day + blind review | FIT |
| 2 | E3 as a config variant (transient share and τ, state multiplier), fitted on FIT-a and frozen | about 1 day + review | FIT |
| 3 | Re-measure R4 / CONST3 / TWAP / B on T16's 1000 FIT orders under E0, E2 and the ensemble, with the counterfactual trajectory plots from section 4 of the request (mid path, displacement, cumulative quantity, passive vs aggressive, costs, tails; simulated and observed clearly labelled) | about 2 h of compute (yolo stopped during the run) | FIT |
| 4 | Only if a formal claim needs it: one corrected re-measurement on the T15 tune seeds | about 1 h | The reserved tune use (your call) |

**Then Phase B,** with E2 as the deciding environment and the ensemble as robustness.

## 4. Disclosures
- **FIT days only and observational.** The impact numbers are associations, with the confounding quantified in 2.5.
- **σ_D and V_D are same-day,** as in the env (blind review finding 4: deliberate, disclosed).
- **The first full analysis run stalled** because LightGBM oversubscribed the CPU alongside two other processes.
  - It was re-run with LightGBM capped at 4 threads and progress logging added.
  - The calculations were unchanged.
- **The blind review raised 10 findings:**
  - 1, 2, 5, 6, 7 and 8 were fixed;
  - 3 was checked on the data: no missing levels;
  - 4 is disclosed above;
  - 9 and 10 were acknowledged with no change.
- **The participation histogram clips values below 10⁻³** into its first bin.

## 5. Follow-up (T19): E2 built; review of the proposed additions

### 5.1 E2 is in `src/` (opt-in, `impact.charge: "integrated"`)

- **What it does:** each env step's counted quantity q pays the integral
  ΔC = arrival·(2k/3)·[(Q0+q)^{3/2} − Q0^{3/2}], with k = y·σ_D/√V_D.
  - The env adds the part the fill prices don't already embed (the integral minus the matched-under shift) as a
    separate synthetic accounting term, `impact_adj_bps`.
  - The end-of-horizon forced sweep is included.
- **Matching is untouched:** passive limit prices, fill selection, the book walk and maker/taker flags are all the
  same as before.
- **The default `"shift"` keeps every earlier result reproducible.**
- **Impact resets at every `reset`,** so parent orders are independent counterfactual episodes. Carrying impact
  across orders (a desk simulation) is not modelled.

**Verification:**

| Check | Result |
|---|---|
| Unit: subdivision invariance (24 random splittings, buy and sell) | Exact |
| End to end, MARKET-only, front-loaded / sliced / sweep-only, both sides: IS(E2) − IS(no impact) = (2/3)·k·Q^{3/2} | Exact to 1e-9 |
| `"shift"` vs `"integrated"`: identical fills; IS gap = `impact_adj_bps` | Holds |
| Dense reward telescopes; Φ(0) includes the completion integral | Holds |
| Full test suite | All impact / env / reward tests pass. The 6 failures (bulk backfill, L2 capture, orchestrator) also fail on the unchanged code, so they were already there. |
| Independent blind review | No accounting bug. The completion-mark gap and the missing end-to-end test it found are fixed. |

**FIT smoke check** (T17's first 6 orders, CONST3 / R4 / TWAP):
- fills are identical with and without E2;
- the impact integral is identical across the three strategies for each order (schedule-independent);
- the adjust is within 0.04 bps of T17's measured discount. T17 is slightly higher because its midpoint
  approximation overstates the integral of a concave curve.
- **R4 − CONST3 rises by +0.17 bps under E2** (n = 6; T17's 300 orders gave +0.25).

### 5.2 Review of the additions: supported by data, needs a sensitivity assumption, or not worth it

| Addition | What the data support | What needs an assumption | Verdict |
|---|---|---|---|
| **State multiplier** (recent depth, 60 s volatility, volume, time of day) | Previous-5-min depth and 60 s volatility (±20–35%, replicated on May). Volume and time of day are not tested yet; this is cheap from T18's bucket data. | Functional form and bounds | **Build** (E3). Normalise so its FIT-a mean is 1, so it redistributes impact across states without changing the average. Bound it to about [0.75, 1.35]. No instantaneous touch: it refills in 1–2 s. |
| **Causal σ_D / V_D** | The same-day values use the future. Causal versions are easy: trailing-24 h volatility and a 7-day volume with a time-of-day profile. | y must be refitted with the causal inputs (T18-style regression on FIT-a, checked on FIT-b) | **Build.** This is a real leak in I1 that should be removed. |
| **Depletion consistent with the shifted book** | Refill within about 1–2 s; a 0.3 s half-life fits. | None beyond the half-life | **Fix cheaply.** Record depletion at the *historical* price level (price − shift), so the same liquidity stays depleted after the book shifts. Expect a small effect: walking the visible book costs < 0.1 bps. |
| **Forced-sweep extrapolation** | It matters for large remainders. Pricing r× the visible depth beyond the book costs about 0.34·r bps more, *and* E2 charges the integral on the same quantity. | How much of the walk is already in the impact integral | **Quantify first** (step 3: cost share by parent size, child size, fill size and participation). Add one ensemble member *without* the extrapolated walk (the last visible level + the integral), because the two overlap. |
| **Participation-sensitive term** | **Not identifiable.** We cannot see metaorders. T18's burst-vs-aggregate comparison points the other way but is confounded. | η and β entirely | **Add as a sensitivity member only, not in the deciding environment.** Details below. |
| **Observations consistent with the simulated book** | — | — | **Required before RL trains under impact** (today the obs stay historical). Not needed for Phase B's fixed rules. |
| **Directional signal (state-only classifier, AUC about 0.77 at 5 s)** | It was measured at *market taker events*, base rate 6% for > 3 bps. It is not yet measured at our decision points. | — | **Carry it into the opportunity study as an input.** Re-measure calibration, magnitude and decay at our decision points first. |
| **Opportunity study** | Mostly done already: T9 and its diagnostics tested reassessment every 5 s with cross shortfall / cross slice / rest ahead +10% / +20% / step back. Both gates failed. The oracle was symmetric, and resting ahead was worse (−3.75 / −4.30 bps at 30 s). | — | **Don't repeat T9.** Extend it only where it differs (below). |

### 5.3 The participation-sensitive term: critique and a concrete specification

- **You are right that the "few tenths of a bp" bound was conditional on I1/E3, not an upper bound.** Under E2,
  permanent impact is speed-independent by construction, so speed is rewarded purely through lower inventory
  exposure. That favours front-loading, R4 included.
- **The proposed term is the standard Almgren–Chriss temporary-impact cost.** The model class is well founded, but
  **these data cannot calibrate it:** there are no metaorders, and observed impact at 5 s or more is half explained
  by pre-existing pressure.
- **It overlaps with E3's transient component.** A decaying impact also makes fast trading dearer, because impact
  builds faster than it decays (the propagator view). Stacking both double-counts speed.
  - **Proposal:** one speed mechanism per ensemble member. E3 uses the data-motivated transient share; P-weak and
    P-strong use the participation term instead of a transient.
- **Specification** (simple, transparent, causal):
  - ρ = our **taker** volume over the trailing 30 s ÷ market taker volume over the same 30 s (from the tape).
  - The extra per-unit charge on **taker** fills is η·ρ^β·(the I1 average per-unit cost of the median order),
    with β = 0.5.
  - Weak: η such that the term is 10% of I1's average per-unit cost at ρ = 10%. Strong: 30%.
  - **Passive fills are exempt.** They supply liquidity, and their adverse selection is already in the replay's
    fill selection.
  - It is a pure charge with no book shift, so it cannot interact with matching or depletion.
- **How to use it:** a Phase B claim must hold in P-weak. P-strong is a stress test and is reported. That gives
  the balance you want between speed, impact and exposure, without making speed look arbitrarily expensive.

### 5.4 The opportunity study: what would be new compared with T9

T9 did not cover:
1. impact (E2 / E3);
2. **reducing** passive quantity and changing the pace;
3. the directional signal as an input;
4. the cost of switching (queue loss, latency) separated from the value of re-forecasting.

**Cheapest first step:** re-score the existing T9 decision points with the state-only signal. It needs no new
replays, and it tells us whether the signal separates T9's (symmetric) oracle gains at all. Only if it does is a new
replay study with the extra actions under E2 worth its cost (about 2–3 h of compute).

**Expectation (stated in advance):** small. T9 found the null mainly economic and structural, not a lack of
prediction.

### 5.5 Final ensemble (overlaps resolved)

| Member | Definition | Role |
|---|---|---|
| E0 | No own impact | Guard rail |
| **E2** | Integrated I1, causal σ / V, depletion in historical coordinates | **Deciding** |
| E2 ×0.5 / ×1.5 | Amplitude | Robustness |
| E2-taker | Only taker fills count | Passive vs aggressive bracket |
| E3 | E2 + bounded state multiplier + transient share 0.2–0.25 | Robustness (state and speed) |
| P-weak / P-strong | E2 + participation term (no transient) | Robustness (speed) |
| E2-noext | E2 with the sweep beyond depth at the last visible level | Sweep-overlap bracket |

**A claim** keeps its sign in every member, and passes Stage B in E2.

## 6. Step 2 (T20): causal inputs, E3, participation variants, sweep bracket

FIT only (2025-02-01 .. 05-31: FIT-a Feb–Apr for fitting, FIT-b May for checking; January is used only as history
for the causal inputs). Val and test untouched. The reserved tune confirmation is unused.

### 6.1 Calibration (`benchmarks/t20_impact_calib.py` → `results/t20_impact_calib.json`)

**Causal σ_D / V_D.** For day d: RMS σ and mean V over the up-to-3 most recent usable days before d, within
7 calendar days (else the latest usable day within 30 days, else an error).

| | Same-day (leaks the future) | Causal |
|---|---|---|
| y, 5-min buckets (FIT-a fit, SE clustered by day) | 1.419 (0.033) | **1.396** (0.046) |
| R² on FIT-b | 0.476 | **0.476** |
| causal ÷ same-day, p5 / p50 / p95 | — | σ 0.55 / 1.07 / 2.18; V 0.45 / 0.99 / 3.41 |

**Removing the leak costs no fit.** The causal inputs are noisier day by day, but just as predictive on May.

**State multiplier (E3).** m = clip(1 + z·c, 0.75, 1.35) / norm. The z inputs are log ratios to FIT-a references
of the previous-5-min depth, the 60 s volatility, the previous-5-min tape volume and the hour-of-day volume.

| Input | Interaction, FIT-a (SE) | FIT-b refit | Relative coefficient |
|---|---|---|---|
| log depth5m | −0.281 (0.064) | −0.289 | −0.232 |
| log vol60 | +0.163 (0.035) | +0.037 | +0.134 |
| log gross5m | +0.102 (0.036) | +0.029 | +0.084 |
| log time-of-day volume | +0.149 (0.048) | +0.262 | +0.123 |

- All four keep their sign on FIT-b, so all four are kept (the pre-stated rule).
- **FIT-b R² rises only from 0.4762 to 0.4837.** Across m terciles on FIT-b, y is 1.14 / 1.25 / 1.46.
- About 21% of FIT-a points sit at a clip bound. m has p5 0.70, median 0.92, p95 1.26. It is normalised so its
  **flow-weighted** FIT-a mean is 1.
- y refitted with m: 1.330.
- **Caveat (review):** FIT-b was used for the sign check, so the FIT-b R² is not a clean out-of-sample number.
  Because nothing was dropped, the selection effect is small, but it is not zero.
- **Caveat (confounding):** the positive volume and time-of-day signs run *against* a naive local square-root
  law, under which quiet hours should cost more per BTC. The likely reason is that busy-period market flow is more
  informed. **E3 is therefore a robustness member, not a better model.**

**Transient share.** It is fitted to the observed decay of all taker flow, which is confounded: share 0.14,
half-life 60 s. It is a sensitivity anchor.
- **Review fix:** y is fitted to the 5-minute response, by which time most of the transient part has decayed,
  but the simulator applies the full k at once. The simulator's own level recursion, for flow spread evenly over
  5 minutes, ends at 0.900 of k√X.
- **E3 therefore uses y = 1.330 / 0.900 = 1.478,** which matches the fitted 5-minute level
  (`impact_state.transient_level_factor`, tested against the simulator).

### 6.2 Conditional responses: distributions, not just means (report-only)

These are taker events on FIT. The mid move is signed in the trade's direction, by size (0.3–1, 1–3, ≥ 3 BTC)
× state tercile, separately on FIT-a and FIT-b (`conditional` in the results file).

- **Size dominates the mean:** about 1, 1.3 and 2.1 bps at 5 s for the three sizes.
- **Depth:** thin books respond more. At ≥ 3 BTC the 5 s response is 2.8 bps in the thinnest tercile vs 2.0 in
  the deepest (FIT-a; FIT-b 2.4 vs 2.0).
- **Volatility drives the tails, not the mean.**
  - P(move > 3 bps at 5 s) goes 9% → 34% from the calm to the volatile tercile (0.3–1 BTC). The 60 s p10–p90
    range goes from ±6 to ±23 bps.
  - **The mean changes by only 0.1–0.3 bps.**
- **Imbalance has a large main effect but almost no size interaction:**
  - main effect +0.38 / +0.35 bps per SD at 5 s (FIT-a / FIT-b), +0.45 / +0.46 at 60 s;
  - size × imbalance +0.07 / +0.12 at 5 s, +0.02 / +0.03 at 60 s.
  - **So imbalance is drift.** It goes to the analyst and stays out of the simulator.
- **Recent same-direction flow lowers the incremental response:** size × flow60 is −0.13 / −0.10 at 5 s.
- **The 60 s spread is far wider than the mean:** p10–p90 is about ±10–25 bps around a 1–2 bp mean.

**What this means for the simulator.** Own impact enters only as a conditional **mean**. The replay already
carries the market's noise, so adding a random impact component would count it twice. The distributions are
inputs for the analyst (risk forecasts), not simulator parameters.

### 6.3 What is in `src/` (all opt-in; every default reproduces the earlier env bit for bit)

- **`src/envs/impact_state.py`** (new): the causal state inputs. It is **one definition, shared by the calibration
  and the simulator.** It contains `causal_sv`, the multiplier, and `transient_level_factor`.
- **`src/envs/market_impact.py`.** The new options all require `charge="integrated"`:
  - **`sv: "causal"`**, with `calib`;
  - **`state: true`:** k_t = y·σ/√V·m(state_t) prices *increments*. A change of state never moves the existing
    level.
  - **`transient_share` / `transient_half_life_s`:**
    - P += (1−φ)k_t(√(Q+q) − √Q); Tr += φ·k_t(√(Qd+q) − √Qd); Tr and Qd decay; I = P + Tr;
    - the step integral is closed-form;
    - with m = 1 and φ = 0 it reduces exactly to E2.
  - **`participation`** (pure accounting, taker fills only, the forced sweep included):
    - c = a·1e-4·arrival·(ρ/ρ_ref)^β with ρ = (X0+x)/(max(M, floor) + X0 + x);
    - integrated over the current fill (32-point Gauss–Legendre);
    - X and M are EWMAs with the same half-life;
    - M is seeded from the day's tape before the episode (review fix);
  - **`depletion_coords: "historical"`:** consumed liquidity stays consumed after the book shifts.
- **`src/envs/lob_execution_env.py`:**
  - **`sweep_beyond="last_level"`:** the sweep-overlap bracket. It is allowed only with the integrated charge
    (review fix).
  - **`fixed_qty_btc`:** the same RNG draw, so a seed selects the same window and side.
  - The per-day state cache. **The multiplier is neutral for the first 5 minutes of a UTC day**, while its windows
    are not yet full; the calibration never sees those points either (review fix).
  - **`causal_sv` exists only for FIT days.** The env raises an error for any other date. The table has to be
    extended, causally, before any tune or val use.

### 6.4 Speed-penalty comparison (40 FIT orders, 20 FIT-a + 20 FIT-b, fresh seeds, depth-scaled sizes)

`benchmarks/t20_members.py` → `results/t20_speed.json`. The same order is used across members and arms.

**IS in bps; brackets show the difference from E2 (SE):**

| Member | SWEEP (hold, then sweep at the horizon) | TWAP | CONST3 | R4 |
|---|---|---|---|---|
| E0 | 9.40 | 4.12 | 3.90 | 3.63 |
| **E2** | **12.48** | **7.40** | **7.06** | **6.83** |
| E3 | 12.30 (−0.18 ± 0.09) | 6.55 (−0.85 ± 0.14) | 5.95 (−1.11 ± 0.18) | 5.75 (−1.08 ± 0.20) |
| P-weak | 12.91 (+0.43) | 7.50 (+0.10) | 7.08 (+0.02) | 6.83 (+0.00) |
| P-strong | 14.20 (+1.72) | 7.79 (+0.39) | 7.12 (+0.07) | 6.84 (+0.01) |
| E2NX | 11.56 (−0.92 ± 0.33) | 7.40 | 7.06 | 6.83 |

**Speed penalty relative to E2:**

| Member | SWEEP − TWAP | R4 − CONST3 |
|---|---|---|
| E3 | +0.67 | +0.02 ± 0.10 |
| P-weak | +0.33 | −0.01 |
| P-strong | **+1.33** | −0.06 |

Maker share: TWAP 0.64 (E2) / 0.76 (E3) / 0.68 (E0); CONST3 0.95; R4 0.99.

**What this shows:**
1. **P-strong covers a plausible combined penalty for taker speed.**
   - E3's transient plus P-weak give about 1.0 bps on the fastest possible execution; P-strong charges 1.33.
   - By your rule, **no further taker-speed variant is needed.**
2. **None of the speed members penalises *passive* speed.**
   - CONST3 and R4 fill 95–99% passively, so the participation term (maker-exempt, as specified) is inert for
     them. E3's transient changes R4 − CONST3 by only +0.02 ± 0.10.
   - **If R4's edge comes from passive fills arriving faster than is realistic, these members cannot detect it.**
     That is a liquidity-realism question (our passive fills vs the opposite-side taker flow and the queue), and
     it is the first item of the Step 2 verification, not another impact member.
3. **E3 changes fills, not just charges.**
   - TWAP's maker share rises from 0.64 to 0.76 under E3. As the transient decays, the shifted book drifts back
     towards our resting orders.
   - The direction is realistic (a partly reverting price returns to a stale bid). **The size is a mechanism to
     check before E3 is trusted** (Step 2 verification).
   - E3's average level is also about 6% below E2 at our order times (the integral is 2.90 vs 3.08 on SWEEP).
     That is expected, not a bug: m is normalised on flow-weighted FIT-a points, and our orders start at random
     times, which are quieter on average.
4. **The extrapolated sweep matters only for the SWEEP arm.**
   - 48% of SWEEP's quantity lies beyond 20 levels, and pricing it at the last visible level instead saves
     0.92 ± 0.33 bps.
   - CONST3 and R4 have ≤ 0.3% forced quantity, so E2NX doesn't change them.
5. **Statistical power at 5 min:** the paired per-order SD under E2 is 2.2 bps for R4 − CONST3 and also for
   TWAP − CONST3. An SE of 0.05 bps would need about 1,900 orders; an SE of 0.1 bps, about 480.

### 6.5 Tests and independent review

**Tests:** `tests/test_impact_step2.py`, 19 tests; with `tests/test_market_impact.py`, 44 pass. Full suite:
374 pass, plus the 6 old failures (bulk backfill ×3, L2 capture, orchestrator ×2), which fail the same way on the
unchanged code.
- **New invariants:**
  - splitting one step into sub-fills leaves the E3 integral unchanged, with φ > 0 and m ≠ 1, for both sides;
  - sell mirrors buy for E3 and participation;
  - perturbing the snapshots or tape at k or later leaves the state at k unchanged (causality);
  - the market volume equals the tape per interval, plus the warm-up seed;
  - the forced sweep pays participation;
  - `transient_level_factor` equals the simulator's level;
  - `causal_sv` skips unusable and stale days;
  - neutral day start;
  - argument validation.

**Independent blind review** (it saw no results and ran nothing): no sign, unit or future-data errors. The E3
integral reduces to E2 exactly.

| Finding | Action |
|---|---|
| The participation market volume M started at 0 shortly before the episode, so early fills were overcharged | **Fixed:** seeded from the day's tape (causal). The effect on these 40 orders was < 0.01 bps, because the 20 s half-life is well inside the 60 s buffer. |
| E3's y did not account for the transient decaying within the 5-min fitting bucket | **Fixed:** y / 0.900 (6.1) |
| FIT-b used for selection, then reported as out-of-sample | **Disclosed** (6.1) |
| State at the start of a UTC day was outside the calibrated range | **Fixed:** neutral for the first 5 minutes |
| `causal_sv` covers only FIT days | **Disclosed.** The table must be extended causally before tune or val use. |
| Historical-coordinate depletion overlaps with the shift for 0.3 s | **Disclosed:** treated as the conservative bracket. T18 measured the visible walk at < 0.1 bps. |
| `last_level` allowed without the integrated charge | **Fixed** (refused) |
| `fixed_qty_btc` accepted `True` / inf; σ = 0 or stale days could enter `causal_sv`; a CRLF rewrite hid the diff | **Fixed.** The FIT `causal_sv` table is unchanged (recomputed and compared, 0 mismatches). |
| A test passed with a constant multiplier | **Fixed:** it now asserts that the multiplier varies. (It had been clipped at 0.75 throughout.) |
| Parquet path: slow rebuild; level count | Noted. It is used only by the synthetic tests. |
### 6.6 Critical review of the benchmark proposal and the research directions

#### The two benchmarks in numbers (FIT, 100 days, from the calibration's day statistics)

| | 5 min / 8 BTC | 30 min / 20 BTC |
|---|---|---|
| Our share of market volume (p10 / median / p90 over hours) | 1.1% / **3.5%** / 8.8% | 0.4% / **1.4%** / 3.6% |
| Order impact I1 at the median day (y = 1.40; E2 charges 2/3 of it) | 2.8 bps (E2 1.9) | 4.4 bps (E2 2.9) |
| Price noise over the horizon (σ_D·√(T/1 day), median day) | 12.9 bps | 31.5 bps |
| Env steps per episode | 3,000 | 18,000 |
| Measured cost per episode (fixed strategy, E2, 1 core) | about 1.1 s at 8–9 BTC (the median was 1.07 s; 0.26 s per member arm in the 40-order run) | not measured yet; expect about 6–7 s |
| Non-overlapping windows on FIT | about 28,800 | about 4,800 |

**What follows from this:**
1. **Neither benchmark reaches Talos's 5–10% bucket at the median.** 5 min / 8 BTC reaches it only in its top
   decile (quiet hours). 30 min / 20 BTC is a low-participation problem (1.4%), where a passive schedule should
   be easy and its fill rate is less informative. **The Talos comparison should be done by participation bucket**
   (as you asked), and mainly on the 5-minute benchmark.
2. **Detectability probably favours 5 minutes.**
   - Strategy differences are dominated by how differently two schedules are exposed to drift. That exposure
     grows like √T (2.4× from 5 to 30 min).
   - The economic effects we can act on grow more slowly: impact like √Q (1.6×); spread capture and fees are
     constant per BTC.
   - Rough arithmetic: equal statistical power needs about (2.4 / 1.6)² ≈ 2.3× as many 30-min orders, each costing
     6×, so about **14× the compute** for the same t-statistic. Overlapping 30-min windows give more samples but
     not more independent information.
   - **Step 4 will measure this rather than assume it:** the per-order SD of paired differences (R4 − CONST3,
     TWAP − CONST3) under E2 at both horizons.
3. **The 30-min headroom is partly circular.** Under E2 permanent impact does not depend on speed, so the main
   extra lever at 30 min (spreading execution further) is paid for only through the speed-sensitive members (E3,
   P-weak, P-strong), whose sizes are assumptions. A 30-min edge that exists only under P-strong would be an
   assumption, not a finding. **Rule:** at 30 min a claim must hold in E2 **and** keep its sign in E3 and P-weak.
4. **The "hindsight-optimal benchmark" has to be a menu oracle.** The true hindsight optimum (knowing the future
   path) is about the price range over the horizon: tens of bps, mostly unreachable, so meaningless as headroom.
   - Define headroom as **best-of-menu in hindsight** (the fixed strategies + their parameter grid), **minus the
     same quantity on a placebo** (the same menu, with the per-order choice made on a different order's outcome),
     the T9 lesson that a symmetric oracle is mostly noise.
   - Report it per participation bucket and with its SE.
5. **Compute budget:** Step 3 at both horizons with about 600 FIT orders × 4 strategies × 3 members is about
   10 min (5 min) and about 1 h (30 min) on 10 workers. Fine. **An RL run at 30 min** is 6× fewer episodes per
   CPU-hour than at 5 min, which matters only if Step 8 is reached.
6. **Recommendation, to be decided in Step 4 by the measurements:**
   - 5 min / 8 BTC as primary unless the measured 30-min menu-oracle headroom per unit SE is at least as large.
   - 30 min as the reference.
   - **The reserved tune confirmation** applies to whichever benchmark Step 4 selects, and to one pre-registered
     comparison only.

#### The research directions: feasibility, economic case, cost

| Direction | Feasible with our data? | Economic case | Cost | Verdict |
|---|---|---|---|---|
| **Conditional impact distributions** (done in T20) | Yes | The own-impact mean is 1–2 bps, while the 60 s p10–p90 is ±10–25 bps. **The spread is the market, not us.** | Done | **The simulator gets only the conditional mean of own impact.** The replay already supplies the noise; adding impact noise would double-count it. The distributions (P(> 3 bps) rising 13% → 38% with volatility) go to the analyst as risk forecasts. |
| **State multiplier** | Yes, but confounded | Impact per unit of flow is higher in thin, volatile, busy periods. Part of that is that busy-period flow is more informed. | Done | **Keep only as a robustness member (E3).** The volume and time-of-day signs (+) go *against* a naive local square-root law, a sign of confounding. |
| **Participation variants** | Assumption only (no metaorders) | Sets the price of speed for **taker** flow | Done | See 6.4. They do not touch passive speed. |
| **Quantity / liquidity realism** (fills vs depth, queue, sweep beyond 20 levels) | Mostly yes, from existing runs | It decides whether R4's passive edge needs unrealistic liquidity. **This is the most important check before Step 3.** | about 1 h | **Do next (Step 2 verification).** |
| **An independent 1% depth measure** | **Not from our history:** we store 20 levels | It tests whether the extrapolated sweep overstates deep liquidity | A forward capture of deeper books (days of recording, not a backfill) or a paid vendor history. Both need your permission. | **Bound it instead:** E2NX (the last visible level) is the cheap-exit bracket, and the extrapolation is the other. A deep-book capture is only worth it if the sweep share matters for a strategy we would choose. Today it matters for the SWEEP arm (48% of quantity beyond 20 levels) and hardly for CONST3 / R4 (≤ 0.3% forced). |
| **Benchmark at two horizons** | Yes | See above | Step 3: about 1.5 h | Yes, with the menu-oracle and placebo definition |
| **Sizing vs signal strength** (several sizes per signal group, uncertainty-aware sizing, shrinkage, noisy / delayed / shuffled controls) | Yes | Only if Step 5 finds headroom. T9's oracle was symmetric. | One replay study about 2–3 h (5 min); about 6× at 30 min | Run it **after** the behaviour reports, on the chosen benchmark only |
| **Analyst, tier 1: volume, volatility, spread forecasts** | Yes (our data) | Directly useful: they size participation and the passive / aggressive split | Small | Yes |
| **Tier 2: order flow, directional pressure** | Yes | Imbalance is the largest effect we found (≈ 0.4 bps per SD), replicated | Small | Yes. It belongs **only** to the analyst, never to the simulator. |
| **Tier 3: funding, basis, cross-exchange** | Funding: yes but slow (8-hourly). Basis and cross-exchange: need spot / other-venue data we don't have | Cross-exchange lead–lag is the only one likely to matter at 5 min | A download (permission and size first) | **Defer** until tiers 1–2 show economic value |
| **Tier 4: momentum, RSI, VWAP** | Yes | Weak. These are functions of the price path the other features already see. | Small | Last, and only as a control |
| **Options data** | **Not checked yet** (no download without permission). Deribit publishes a volatility index; whether its history is free is to be checked. | Daily implied vol adds little at 5 min; maybe for 30-min volatility | — | Check availability only, at the analyst stage |
| **Behaviour reports before anything new** | Yes | Explains the mechanism before trusting it | Cheap (from the Step 3 runs) | **Agreed.** It is a standing rule. |

### 6.7 Next (Step 2 verification, then Step 3); nothing adaptive yet

1. **Liquidity realism, R4 first:**
   - our passive fills as a share of the opposite-side taker flow and of the queue ahead;
   - child and fill sizes vs depth;
   - rolling participation by bucket;
   - forced-sweep cost and its implied depth beyond 20 levels;
   - TWAP maker share by participation bucket vs Talos (single venue, perp).
   - If R4's passive fill rate needs more liquidity than the tape shows, a passive-participation cap is the fix,
     not an impact member.
2. **E3 fill mechanism:** why TWAP's maker share rises from 0.64 to 0.76 (crossed or stale resting orders as the
   transient decays).
3. **Step 3:** the fixed strategies at 5 min / 8 BTC and 30 min / 20 BTC, with R4 and CONST3 re-tuned per
   horizon on FIT only. Then the behaviour reports, then the benchmark choice in Step 4 with the menu-oracle,
   placebo and power numbers from 6.6.
