# T7 behaviour audit: expectations written before any learned policy exists

Written 2026-12-02 while the T7 learners were still training. It is committed before any ES/PPO result is
read, so the audit cannot bend the expectations to fit what the policies turn out to do.

## The question

The learners see the order book, the trade flow and their own order state at each decision. That does not mean
they can predict the market. Our honest measurements:

| Horizon | Correlation with the future move | Typical size of the move |
|---|---|---|
| 5 s | about 0.25 | about 1 bps |
| 30 s | about 0.15 | about 3 bps |

Both are small next to the 3.5 bps maker/taker fee gap (T4, T5, the signal-horizon check). So the yardstick is
a skilled **execution trader**, not someone who knows the next move. That trader's edge is queue position,
fees, and not being picked off.

The audit judges each action by the **belief it implies**, checked over the right time window and across many
decisions. It never judges by the next tick or by a hand-picked episode.

## Sign convention

The features are side-signed, so for every feature **> 0 means "the market is moving or pressing against
us"**:
- for a buy, the price is rising;
- for a sell, the price is falling.

## Implied beliefs and what a skilled execution trader would do

### E1 chase: our resting order was just stranded (the touch moved away)

| Action | Belief it implies | Outcome that would confirm it |
|---|---|---|
| Hold h (1 / 3 / 10 s) | "The price will come back to my order within h, or it fills anyway." | Within h: the touch returns to our price, or our stranded order fills |
| Re-peg now | "The move will last; waiting at the old price just loses queue time." | Within h and 50 / 100 ticks: no return to our level, and the mid keeps moving against us |

**A trader would hold** when the move looks like noise:
- a one-tick move;
- imbalance or OFI at the new touch pointing back towards us (qi1, qi5, ofi_10 ≤ 0);
- low recent adverse flow (flow5 ≤ 0);
- a wide spread;
- plenty of time left and a small shortfall.

**A trader would re-peg at once** when the move has pressure behind it:
- qi1, ofi_10 and flow5 > 0;
- a fast trend (ret_10, ret_50 > 0);
- little time left or a large shortfall.

### E2 catch-up: a checkpoint finds us materially behind schedule

| Action | Belief it implies | Outcome that would confirm it |
|---|---|---|
| Cross now | "Waiting will cost more than the fee: the price runs away, or my passive order won't fill." | Over k (10–60 s) and 50–600 ticks: an adverse mid move larger than about 3.5 bps, or little passive fill |
| Wait k | "The price won't run away within k, and much of the shortfall will fill passively." | Within k: a large share of the shortfall fills passively, and the adverse move stays below the fee gap |

**A trader would wait longer** when:
- the book leans our way (qi1, qi5, micro_dev ≤ 0);
- our order is near the front of its queue (low q_ahead_rel);
- our order covers the shortfall (cover ≥ 1);
- volatility is low (rv60);
- plenty of time is left (time_left).

**A trader would cross** when:
- there is adverse pressure (qi1, ofi_50, flow60 > 0, a positive trend);
- volatility is high;
- the queue ahead is long;
- the shortfall is large (short_rem, short_q);
- time is short.

**Thin-market caution (the W20 lesson):** with a large order against little depth (large own_rel or short_q)
and little time left, waiting risks the forced sweep. A trader would cross early in that state.

### E3 deadline: a wait ran out, still short

| Action | Belief it implies | Outcome that would confirm it |
|---|---|---|
| Wait 10 s more | "A fill is imminent." | Our order fills within 100 ticks; we are near the front (low q_ahead_rel) |
| Cross | "The fill is not coming." | No passive fill within 100 ticks |

## How it is measured (at scale)

1. **Implied-forecast skill.** For each event and horizon (10, 50, 100, 300 ticks, and the action's own h or
   k), compare realised outcomes between the policy's action groups:
   - reversion rate;
   - fill share;
   - adverse mid move.

   Use the policy's own action probability as a score: AUC against the outcome, plus a calibration curve. The
   reference points are:
   - the same policy with market features shuffled (market-blind);
   - the honest linear signal (the best predictor we have);
   - chance.
2. **Weight reading.** Per event and action, the standardised weight of each feature. Each sign is compared
   with the table above (agree / disagree / unused).
3. **Value of the choice.** For a random sample of decisions, replay the episode with the other action at that
   decision only. This shows whether the choice paid, by market state, and separates good judgement from good
   luck.
4. **Case studies.** About 6 episodes chosen by a fixed rule:
   - the best, median and worst episode against B;
   - the 2 largest-order (thin-market) episodes;
   - 1 random episode.

   Each gets a tick-by-tick timeline that shows the window after every decision. The narrative says what a
   trader would do, what the policy did, and whether its implied forecast came true.
5. **An independent reviewer** reads 1–4 and writes their own judgement before reading ours.

## Data

- **Before tune:** FIT-b days (May 2025) only, so the audit cannot influence the one-shot tune and val tests.
- **Val episodes:** audited only after the single val run, for the write-up. The audit changes no decision.
