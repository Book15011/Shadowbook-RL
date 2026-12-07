# Shadowbook-RL

**Hierarchical trade execution on a real BTCUSDT limit order book: can a learned or scripted
execution stack beat TWAP once fills, fees and market impact are modelled honestly?**

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-298%20passing-2a78d6)
![Data](https://img.shields.io/badge/data-Bybit%20L2%20%2B%20trade%20tape%2C%20441%20days-8d8b85)
![Status](https://img.shields.io/badge/status-research-eb6834)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-52514e)](LICENSE)

<p align="center">
  <img src="docs/figures/headline_is.png" alt="Implementation shortfall: TWAP vs our system, with and without market impact" width="900">
</p>

## TL;DR

- **Task.** Sell or buy a block of BTCUSDT perpetual within 5 minutes at the lowest
  implementation shortfall (IS), measured against the arrival mid price.
- **Result (corrected 2026-12-03, R-023).** The first version of this README reported 0.40 bps vs TWAP on
  18 held-out days. A later-found fill-model flaw (resting orders the market crossed could escape their fill)
  flattered that. With realistic fills, on 1,000 fresh tune episodes, the re-peg system beats TWAP by only
  **0.12 bps** (2.7 SE), and not at all once market impact is modelled. The robust gain is **waiting before
  catching up**: the W20 rule beats TWAP by **0.36 bps** (6.8 SE; 0.22 with impact), and a learned PPO policy
  adds a further **0.09 bps** (4.6 SE, report only). Final numbers will come from the untouched test split.
- **Longer orders.** On 1-hour orders the edge holds: **0.56 bps** cheaper than a TWAP on the same schedule
  (95% CI 0.44–0.69), on all 18 val days (old fill model, not yet re-checked). Pacing with the market's
  volume did not help.
- **Where the edge comes from.** Not from prediction. The executor keeps its limit order at the
  touch (it *re-pegs* whenever the touch moves). When the price moves in our favour, TWAP's old order
  is still filled at the stale price and gives the move away; the re-pegged order captures it. When the
  price moves against us, re-pegging chases and costs a little. On price alone these roughly cancel; the
  net gain is that more of the order fills passively, which saves fees (maker 2 bps vs taker 5.5 bps). It
  survives 100–200 ms of order latency, but it needs a real maker/taker fee gap (see "Fees").
- **What did not work.** Reinforcement learning. The trained RL executors and the trained SAC
  strategist all did worse than this simple rule. The repository documents why, with evidence.
- **How much to trust it.** Pre-registered pass rules, a val split that each evaluation touches
  once, a test split that was never used, day-clustered confidence intervals, and independent code
  reviews before every expensive run. Every confirmed simulator bug is logged in
  [`docs/REVIEW_LOG.md`](docs/REVIEW_LOG.md).

## The problem

An execution algorithm receives a parent order (side, quantity) and must complete it by a
deadline. It can post passive limit orders (cheaper, 2 bps maker fee, but they may not fill) or
cross the spread (certain, 5.5 bps taker fee plus the spread). The standard benchmark is **TWAP**:
split the order into equal slices over the horizon (ours only approximately; see R-022 under Results).

**Implementation shortfall** (bps) = side × (average fill price − arrival mid) / arrival mid × 10⁴,
including fees. Lower is better.

| Setting | Value |
|---|---|
| Instrument | BTCUSDT linear perpetual, Bybit |
| Market data | 20-level order book every 100 ms, plus the full public trade tape |
| Horizon | 3,000 steps of 100 ms (5 minutes); any unfinished quantity is swept at the deadline |
| Order size | 0.5×–8× the median touch depth, drawn log-uniformly |
| Fees | maker 2.0 bps, taker 5.5 bps |

## System

```mermaid
flowchart LR
    subgraph Agents
        L1["L1 macro analyst<br/>local LLM, slow cadence"]
        L2["L2 strategist<br/>SAC, every 5 s<br/>sets pace + urgency"]
        L3["L3 executor<br/>every 100 ms<br/>places / re-pegs / tops up"]
    end
    subgraph Simulator["Replay simulator (Gymnasium)"]
        BOOK["Historical L2 book<br/>100 ms, 20 levels"]
        TAPE["Trade tape<br/>drives queue fills"]
        IMP["Market impact<br/>square-root law, opt-in"]
    end
    L1 -- regime view --> L2
    L2 -- window target, urgency --> L3
    L3 -- limit / market orders --> Simulator
    Simulator -- fills, book, IS --> L3
    Simulator -- progress, features --> L2
```

The architecture is hierarchical: each layer runs on its own clock. After the experiments, the
**final configuration is deliberately simple**:

| Layer | Final choice | Why |
|---|---|---|
| L1 (LLM) | neutral | no evidence that its regime calls improve execution at this horizon |
| L2 (strategist) | neutral (even pace, medium urgency) | trained SAC policies lost money (see results) |
| L3 (executor) | scripted re-peg rule ([`src/agents/scripted_l3.py`](src/agents/scripted_l3.py)) | beat every trained RL executor |

## How the edge works

<p align="center">
  <img src="docs/figures/example_episode.png" alt="One episode: TWAP vs the system, price path and fills" width="820">
</p>

In this typical episode (a sell, chosen by a fixed rule: the paired difference closest to the
median), the price rises, which is good for a seller. TWAP's resting order stays at the old, lower
price and keeps getting filled there: a stale quote that gives the favourable move away. The system
moves its order up with the touch and sells at the better prices.

Splitting all episodes by how the price moved during the order shows that this is the whole story:

<p align="center">
  <img src="docs/figures/edge_by_drift.png" alt="System minus TWAP by price drift during the order" width="760">
</p>

The system wins big when the price moves our way and loses some when it moves against us (it chases
the price while TWAP's stranded order still catches the dips). The winning half relies on moving the
order before anyone trades against the stale price. Our simulator reacts at the next 100 ms snapshot
with zero delay; real markets pick off stale quotes within milliseconds. So we tested latency next.

### Order latency

Every order and cancel now reaches the market `d` steps after it was decided, and the old order stays
live (and can be filled at its stale price) until its cancel arrives. Both strategies get the same delay.

<p align="center">
  <img src="docs/figures/edge_vs_latency.png" alt="System minus TWAP as order latency grows" width="720">
</p>

The edge shrinks by only about 0.02–0.03 bps per 100 ms, because TWAP's stale orders suffer from latency
too. It passes the pre-registered rule (more than 2 standard errors at both 100 and 200 ms, no impact). With
market impact added, it stays significant at 100 ms but not at 200 ms. Delay here applies to sending orders;
fills and market data arrive instantly, so the test is slightly generous to the faster-reacting system.

### Fees

Neither strategy looks at fees, so the fills are identical under any fee schedule and the edge can be
recomputed exactly for other fee levels. Only the gap between taker and maker fees matters:

<p align="center">
  <img src="docs/figures/edge_vs_fee_gap.png" alt="System minus TWAP as a function of the taker-maker fee gap" width="720">
</p>

On price alone the system ties TWAP; **the whole net edge is the fee saving** from filling about 10 points
more of the order passively. It holds at a 3 bps gap, but with market impact modelled it disappears below a
gap of about 1–1.7 bps, so it matters most for traders who pay the standard (non-VIP) fees.

## Results

All numbers are on the **val split**: 18 days (2025-07-16 to 2025-08-02) that no model or rule
was fitted on, 500 episodes, with the same seeds for every arm. Confidence intervals resample whole
days, because episodes on the same day are correlated.

(Old fill model; superseded in size by the correction below.)

| Arm (val, n = 500) | IS, bps | vs TWAP, bps | 95% CI | Maker share |
|---|---|---|---|---|
| TWAP | 4.72 | — | — | 45% |
| **Neutral L2 + scripted re-peg L3 (final)** | **4.32** | **−0.40** | −0.64 to −0.18 | 54% |
| Trained SAC L2 + re-peg L3 (best checkpoint) | 4.85 | +0.13 | −0.02 to +0.29 | 33% |
| Final system, pessimistic fill model | — | −0.44 | — | — |

**Note on the TWAP baseline (R-022).** Our TWAP sizes each slice from the executor's size grid (20% … 100% of
what is left), so it runs ahead of an even schedule. At 5 minutes it has filled about 38 / 73 / 97% of the order
a quarter / half / three-quarters of the way through (even pace: 25 / 50 / 75%). Against a TWAP on exactly the
system's schedule (the same executor with re-pegging switched off), the edge is larger, not smaller: −0.36 bps
(7.9 SE) vs −0.26 against our TWAP, on 500 fresh val episodes. The headline above keeps the original baseline.

**Correction (R-023): realistic fills for crossed orders.** The table above was measured with a fill model in
which a resting order that the market crossed (without a printed trade reaching it) kept resting and could
escape its fill; in a real market the crossing quote would have traded with it. With that fixed
(`cross_fill: depth`), on 1,000 fresh tune episodes (bps, SE in brackets):

| | Old fill model | **Realistic fills** | + market impact | + 100 ms latency |
|---|---|---|---|---|
| Re-peg system − TWAP | −0.30 (6.1) | **−0.12 (2.7)** | +0.03 (0.6) | −0.10 (1.9) |
| Wait-20s rule (W20) − TWAP | −0.42 (7.5) | **−0.36 (6.8)** | −0.22 (4.4) | −0.30 (5.1) |
| Learned PPO − W20 (report only) | −0.05 (5.6) | **−0.09 (4.6)** | −0.10 (5.4) | −0.08 (3.8) |

Most of the original re-peg edge came from TWAP's crossed orders escaping. Waiting before catching up survives,
and the learned policy adds to it, with a much smaller worst case than W20. Numbers elsewhere in this README
were measured under the old fill model unless they say otherwise.

<p align="center">
  <img src="docs/figures/learned_vs_scripted.png" alt="Learned vs scripted strategist, difference vs TWAP" width="720">
</p>

The edge is consistent across days, not driven by one or two outliers:

<p align="center">
  <img src="docs/figures/edge_by_day.png" alt="System minus TWAP by day" width="820">
</p>

### 1-hour orders

The same system on 1-hour orders (12× longer), against a TWAP that follows exactly the same even schedule, so the
only difference is re-pegging:

<p align="center">
  <img src="docs/figures/hour_orders.png" alt="1-hour orders: system minus same-schedule TWAP" width="720">
</p>

The edge holds and is a little larger than at 5 minutes: **−0.56 bps** (95% CI −0.69 to −0.44) on 18 of 18 val
days, 96% of the order filled as maker. It survives a 3% participation rate and both impact models. Pacing the
order with the market's volume (the usual intraday profile, or a clock driven by recent volume) did *not* help on
tune days. Both were slightly worse than an even pace, so the strategist stays neutral here too. Details:
[`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T14").

### Waiting before catching up

When the executor falls behind schedule it crosses the spread at once (a "top-up", about 6 per 5-minute order).
A learned "cross now or wait?" classifier added nothing: trained on shuffled labels it saved just as much, so it
had only learned to wait. The plain rule does the work. **Wait 20 s, then cross only what is still missing**
saves a further **0.14 bps** (95% CI 0.08–0.21) on fresh val episodes, with or without impact, and wins on 14
of 18 days. Top-ups halve and the maker share rises from 53% to 64%. The price: slightly more of the order is
left to the forced final sweep (1.8% vs 0.3%), so the worst cases get a little worse (95th percentile 14.6 vs
14.2 bps). Pass rules were fixed before each run; the details are in
[`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T6"). The headline above is still the plain system.

**But it is not the default.** A later check on fresh tune episodes, with order latency, failed its
pre-registered rule because of one thin-market order in 300 where waiting cost an extra 35–40 bps.
Without that order the gain is the same (about 0.16 bps at 100 ms latency), so waiting usually helps
but can occasionally go badly wrong. Knowing *when* waiting is safe is the job of T7.

### Learning on top of the rule (T7)

A learned policy was given only the few decisions that matter, at the moments they happen: hold or chase a
stranded order, how long to wait before catching up, and whether to wait again. It used a small linear model
on 19 causal features, trained by evolution strategies and by PPO, starting from the best fixed rule. It
learned trader-like patience: it waits less when volatility is high, when our order is large against the
queue, or when the shortfall is big. On the original fill model that added only about 0.02 bps over the best
fixed rule (not significant). On the corrected fill model it adds about 0.09 bps (report only, to be
confirmed on the test split). A behaviour audit (expectations written before training) found that the old
RL policies ignored the order book completely: their implied forecasts were coin flips. The new learners use
the book in the expected direction, but their gain comes from the order's own state, not from predicting
prices. Details: [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T7", "T8").

### Can market prediction improve the decisions? (T8, T9)

Short-term predictions from the order book are real: on held-out practice days a simple model predicts
whether a passive order fills within 10 s (AUC 0.72) and whether the order will need a costly forced sweep
(AUC 0.78), mostly from market features rather than our own order's state. They did not translate into
cheaper execution. Per-decision models choosing actions lost to the best fixed rule (wait 60 s at a
catch-up, then 10 s more). A follow-up study then gave a market-aware agent much more freedom:
- reassess every 5 s;
- cross all or part of the shortfall, aborting a wait;
- rest more ahead of schedule;
- step back from the touch.

Replaying every alternative at about 15,000 decision points found no headroom. Each action, used as a fixed
rule, was worse or no better. The best selective policy was indistinguishable from one trained on shuffled
features (+0.001 bps per point, SE 0.002), and for every alternative the points where it helped by a given
margin were matched or outnumbered by points where it hurt by as much (noise). With these fees, the best fixed rule is hard to improve on. Learning experiments stopped
there; pre-registered and reported in [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T8 stage 2", "T9").

**Why it fails** (follow-up diagnostics, report only):
- **Adverse selection, measured.** After one of our passive fills, the price on average keeps moving against us
  (−1.1 bps over 30 s). The extra fills gained by resting more ahead are worse (−2.9 bps), which cancels about
  80% of the 3.5 bps fee saving.
- **Can a model tell, a second before a fill, whether we will regret it? No.**
  - AUC 0.59.
  - The realised quality is flat across the model's deciles.
  - The same features predict price moves better at moments when nothing fills: the information is already
    "in" the fill.
- **Fees.** At the current fees, crossing, waiting and resting ahead cost about the same. With very different
  fees a different fixed rule wins, and only then does a model add a little.
- **Risk, not mean.** The one practical lever is risk. The worst outcomes come from price drift during the order,
  not from forced sweeps. Resting 20% ahead of schedule cuts the average of the worst 5% of orders by 4.4 bps
  (21.3 → 16.9) at an unchanged mean (practice days, impact off). A pre-registered test confirmed it (next section).

Details and figures: [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T9 diagnostics"),
[`results/t9_diag/`](results/t9_diag/), [`results/t9_diag_cases/`](results/t9_diag_cases/).

### Cutting tail risk: rest ahead of schedule (T15)

A pre-registered test on 2,000 fresh tune-day orders, with market impact and 100 ms order latency on. It compared
the best fixed rule (CONST3) with the same rule resting 20% ahead of schedule (R4).

| | Mean IS | Mean of worst 5% (CVaR95) | Worst |
|---|---|---|---|
| TWAP | 7.27 | 19.86 | 87.8 |
| CONST3 | 6.83 | 21.47 | 84.5 |
| **R4** | **6.40** (−0.43, SE 0.04) | **18.16** (−3.31, SE 0.31) | **71.0** |

R4 passed all three pre-registered conditions:
- a real tail cut;
- a better cost + 0.1 × tail score;
- no material mean cost.

It is better than TWAP on both mean and tail. The mechanism is exposure, not prediction: by finishing sooner with
passive orders, R4 leaves less inventory exposed to price drift (Almgren–Chriss).

*Update (T16, T17):* R4's lower mean cost under impact comes almost entirely from how the simulator prices impact
within a 100 ms step (see "Why R4 wins" below), not from avoiding end-of-order sweeps. The tail result stands.

Companion diagnostics on practice days (report only):
- **No timing skill.** Random interventions at the ML policy's rate and action mix do as well as the ML policy.
- **CONST3 is near-optimal at these fees.** At a lower fee gap, never waiting wins. Resting beats crossing by
  1.35 bps per unit at these fees, and the break-even fee gap is about 1.5 bps.
- **About 2 bps per order of hindsight headroom exists** when actions are chosen sequentially along one path.
  The models capture about 0 of it.

Details: [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T15"), [`results/t15/`](results/t15/).

### Why R4 wins (T16)

A pre-registered mechanism study on 1,000 practice-day orders (report only). Every arm ran on the same orders.

| R4 − CONST3 | Mean (SE) | CVaR95 (SE) |
|---|---|---|
| No impact, no latency | −0.05 (0.07) | −4.64 (0.57) |
| Impact only | −0.30 (0.08) | −4.92 (0.52) |
| Latency only | −0.05 (0.08) | −4.73 (0.57) |
| Impact + latency | −0.30 (0.08) | −4.96 (0.53) |

- **The tail cut is inventory exposure.** Every arm's cost SD lines up with Σ R² dm². R4 has the lowest exposure of
  all arms, because its 27% resting order fills in the first seconds, while it stays 98% passive.
- **Deadline handling explains none of it.**
  - Timing the last order to arrive before the deadline changes nothing: the forced sweep is priced like the order
    it replaces.
  - Stopping waits, or crossing everything, 30 s before the deadline *costs* +0.03 / +0.17.
  - R4 still beats those variants by ΔU −0.82.
- **Pace alone is weaker.** Compressing CONST3's schedule to finish at 70–90% of the horizon cuts the tail by
  0.9–2.4, about half of R4's cut.
- **R4's mean gain appears only with market impact, and it is a simulator effect** (T17).
  - The impact model prices all of a 100 ms step's fills at the shift before that step.
  - R4's large first fill, at t = 0, therefore pays almost no impact.
  - Under the square-root law's continuous charge, every schedule pays the same impact (within 0.015 bps). R4's
    mean gain under impact would then be about 0 (−0.235 + 0.248).
  - The tail cut holds in every setting, with or without impact.
- **No arrival condition** (size vs depth, volatility, imbalance, order flow, depth, hour) reliably changes R4's
  mean gain on a second split.

Details: [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) ("T16", "T17"), [`results/t16/`](results/t16/),
[`results/t17_impact_fills.json`](results/t17_impact_fills.json).

### Market impact

A replay simulator lets you trade without moving the market, which flatters every strategy. We
added an opt-in impact model ([`src/envs/market_impact.py`](src/envs/market_impact.py)):

- **Price impact.** Each fill shifts the whole book against us by the square-root law,
  `I = Y · σ_day · sqrt(Q / V_day)`. Resting orders are matched against the shifted book, so a
  price that runs away from us also costs us fills.
- **Depth depletion.** Liquidity we take is missing for a while, then refills (half-life 0.3 s).
- **Calibration.** Fitted on training days only: Y = 1.29 from 5-minute windows of signed tape
  volume, close to the value of about 1 usually reported for the square-root law. The rule for
  accepting Y was fixed in advance.

<p align="center">
  <img src="docs/figures/cost_breakdown.png" alt="Cost breakdown: base cost and own market impact" width="720">
</p>

Impact adds about **3.3 bps** per order for both strategies: the largest single cost, and
8–12× the edge. Because nobody knows exactly how much passive fills move the price, all six
settings were fixed before the val run:

<p align="center">
  <img src="docs/figures/edge_under_impact.png" alt="Edge under each market-impact setting" width="720">
</p>

The edge survives the pre-registered main setting (−0.28 bps, 2.5 standard errors). It is not
significant if impact is twice as strong as calibrated. It grows to −0.7 to −0.8 bps if passive
fills move the price less than market orders do, or if impact fades.

## Simulator realism

| Modelled | Not modelled (or only approximated) |
|---|---|
| Real 100 ms L2 snapshots, 20 levels | Latency: orders act on the next snapshot with zero delay |
| Queue position; fills driven by the real trade tape, not by depth changes (cancels never fill us) | Other traders reacting to us, beyond the impact model |
| Level-by-level market-order walks; sweep beyond visible depth | Hidden liquidity and iceberg orders |
| Maker / taker fees | Funding, borrow and inventory risk after the episode |
| Own market impact and depth depletion (opt-in, calibrated) | Observations under impact stay historical (fine for scripted policies, not for RL) |

## Methodology

- **Splits.** 441 days of data. Train: 405 days up to 2025-07-15; its last 43 days
  (2025-06-01 to 07-15) serve as the *tune* set for model selection. Val: 18 days. Test:
  18 days, never used in this phase.
- **Pre-registration.** Every val run has its arms, metric and pass rule written into
  [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md) before it runs, and is run once.
- **Statistics.** Paired seeds; paired t-test and Wilcoxon; day-clustered bootstrap standard
  errors.
- **Reviews.** Before every long training or evaluation run, an independent reviewer audits the
  new code. Confirmed problems, each with a size and a fix, are logged in
  [`docs/REVIEW_LOG.md`](docs/REVIEW_LOG.md) (R-001 … R-020). Examples:
  - **Cancels counted as fills (R-006).** The original fill model treated cancels as trades. It
    was replaced by a model driven by the real trade tape.
  - **Look-ahead leak (R-019).** A feature normaliser leaked future information. It was caught
    and fixed, and it erased an apparent edge.

### How good would a price signal need to be?

We gave the system a synthetic signal built from the *real* future price move plus noise, at a chosen
correlation, and asked how much simple rules gain over the plain system (tune days only; the test reads the
future on purpose):

<p align="center">
  <img src="docs/figures/edge_vs_signal.png" alt="Gain over the plain system as a function of signal correlation" width="720">
</p>

Execution tactics gain almost nothing until the correlation reaches about 0.45, far above the 0.15 our
honest features reach at 30 s. Slowing down or speeding up the whole order (the strategist's lever) pays at
lower correlations, but only meaningfully (≈ 0.25 bps) at about 0.45 over 5 minutes. That is why the
learned strategist could not help: there is no signal of that quality in the data it sees.

Could the horizon adapt to the market instead (say, 5 minutes in one regime, 30 s in another)? We measured our
honest signal at every horizon from 5 s to 5 min, split by volatility, volume, depth, trend and time of day,
with the pass rule fixed before the run:

<p align="center">
  <img src="docs/figures/signal_decay.png" alt="Honest signal correlation by horizon and market regime" width="720">
</p>

The signal fades within seconds and is best in calm markets, but no regime lifts it anywhere near the level
execution needs at 30 s or longer, and a separate model per regime adds nothing. So the horizon stays simple.

## What did not work, and why

| Attempt | Outcome |
|---|---|
| RL executor (RecurrentPPO), several reward and decision-interval sweeps | Every arm lost to TWAP on tune days. The policies collapsed to pure taker behaviour, or waited and paid the forced sweep at the deadline. |
| Signal-aware TWAP (short-horizon mid-move predictor) | The apparent edge came from the R-019 look-ahead leak. With causal features it is gone. |
| RL strategist (SAC L2) on top of the re-peg executor, with and without learning aids | Trades too aggressively. +0.13 bps vs TWAP; +0.53 vs the neutral strategist. |
| Learned "cross now or wait" classifier at top-ups (T6) | Learned nothing: with shuffled labels it saved the same. Replaced by the fixed "wait 20 s" rule above, which passed tune and val but has a rare large tail, so it is not the default. |

Our reading: the information that predicts passive fills is real (AUC ≈ 0.84), but at the
30–300 s horizons the strategist works on, there is no reliable price signal to time the pace
on. Learned state-dependent adjustments therefore fit noise. The robust gain is mechanical:
stay at the touch.

## Limitations

- Results come from a replay simulator, not live trading. The impact model's strength is
  calibrated but uncertain, and it decides whether the edge is about 0.15 or about 0.8 bps. Only
  live or paper orders can settle that.
- Re-pegging assumes zero latency and joining the back of the visible queue instantly. That is
  optimistic against real competition for queue position. Order latency is now tested (it survives
  100–200 ms), but competition from faster traders for the same stale quotes is not modelled.
- There is one instrument and one venue, and the val period covers 18 days in summer 2025.

## Reproduce

```bash
# 1. Environment (Python 3.11)
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Data (see data/README.md; tens of GB)
#    - L2 book:    scripts/collect_l2_bybit.py, then scripts/convert_l2_to_numeric_parallel.py
#                  -> data/raw_l2_bybit_numeric/BTCUSDT/
#    - Trade tape: Bybit public trading archive, packed to one .npz per day
#                  -> data/raw_trades_bybit/BTCUSDT/trades-YYYY-MM-DD.npz

# 3. Tests
PYTHONPATH=. pytest -q tests

# 4. Benchmarks (val split; results in results/)
PYTHONPATH=. python benchmarks/system_bench.py 500 12 results/system_val500.json   # needs the trained L2 checkpoints for arm C
PYTHONPATH=. python benchmarks/impact_calibrate.py 12 results/impact_calib.json     # train days only
PYTHONPATH=. python benchmarks/impact_bench.py val 500 12 results/impact_val500.json

# 5. Figures in this README
PYTHONPATH=. python scripts/make_readme_figures.py --episode
```

The raw results of every benchmark shown here (per-episode rows, seeds and days) are committed
in [`results/`](results/), so the figures can be redrawn without the market data.

## Repository layout

```
src/
  envs/        lob_execution_env.py (simulator), matching_engine.py (queue + fills),
               market_impact.py, reward.py, l2_reward.py, wrappers
  agents/      scripted_l3.py (re-peg executor), l1_macro_analyst.py (LLM), orchestrator
  train/       train_l3.py (RecurrentPPO), train_l2.py / train_l2_system.py (SAC)
  data/        Bybit capture, numeric format, features, train/val/test split
configs/       YAML configs (system_v1.yaml, system_v1_impact.yaml, sweeps)
benchmarks/    system benchmark, impact calibration and impact benchmark
results/       per-episode benchmark outputs (JSON)
scripts/       data collection, evaluation, figure generation
tests/         unit and integration tests
docs/          review log and plan, architecture guide, reports, figures
```

## Documentation

- [`docs/REVIEW_PLAN.md`](docs/REVIEW_PLAN.md): every experiment, its pre-registered rule and
  its result, in order.
- [`docs/REVIEW_LOG.md`](docs/REVIEW_LOG.md): every suspected or confirmed issue, with evidence
  and fix.
- [`docs/PROJECT_ARCHITECTURE.md`](docs/PROJECT_ARCHITECTURE.md): a file-by-file guide to the
  code.
- [`docs/reports/PROJECT_FINAL_REPORT.md`](docs/reports/PROJECT_FINAL_REPORT.md): the report on
  the first project phase (RL L3 and L2), before the review. Some of its numbers were later
  invalidated; see the review log.

## Disclaimer

This is a research project. Nothing here is financial advice or a recommendation to trade real
money. Simulated results do not guarantee live performance.

## Citation

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff). BibTeX:

```bibtex
@misc{shadowbook_rl_2026,
  title  = {Shadowbook-RL: Hierarchical trade execution on a real BTCUSDT limit order book},
  author = {Book15011},
  year   = {2026},
  url    = {https://github.com/Book15011/Shadowbook-RL}
}
```

## License

[Apache License 2.0](LICENSE). You may use, modify and redistribute the code, including
commercially, as long as you keep the copyright and license notices and state any changes.
Market data is not included; Bybit's own terms apply to it.
