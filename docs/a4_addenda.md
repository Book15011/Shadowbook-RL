# Addenda after the Amendment 5 freeze (user, 2026-12-11)

These addenda are descriptive diagnostics and documented requirements. No frozen test, threshold or rule changes,
and the simulator does not change before A4. Sealed data stay sealed: Bybit V2, HL 2025-12-15..2026-03-31, and
Part B's val and test.

## O. Observation consistency (D2-T addition; Part B requirement)

### O1. Which observations follow the impacted book today

- **The finding:** the env's 42-feature observation (`_build_obs`, `src/envs/lob_execution_env.py`) is computed
  from the historical book and tape, except for agent-state features. Under E2 / E3 the execution book differs from
  history in three ways:
  - (i) a shift of S ticks applied to every price, permanent in E2 and partly decaying in E3;
  - (ii) depletion of the levels we consumed, which refills with a 0.3-s half-life;
  - (iii) our own trades, which are absent from the historical tape.
- **The comparison target is live parity:** what a live feed would show the agent.

| Index | Feature | Source today | Differs from the impacted book through | Class |
|---|---|---|---|---|
| 0, 1, 14, 15, 41 | time left, inventory left, time since own fill, schedule target, own open orders | agent state | — | already consistent |
| 13 | queue position ratio | simulator queue at the absolute price | — | already consistent |
| 2 | spread | historical touch | (ii) only: a uniform shift leaves it unchanged; depletion at the touch widens the view's spread for about a second | book-derived |
| 3, 4 | 1-s and 5-s mid returns | historical mid | (i): changes in S (our own impact, and E3's decay) are missing | book-derived; **the largest systematic gap** |
| 5 | 60-s realised volatility | historical mid | (i) | book-derived |
| 6–8, 9 | order-book imbalance (1 / 5 / 10 levels), microprice deviation | historical sizes | (ii): sizes move with the shift, but depletion lowers the side we consumed | book-derived |
| 19–38 | sizes at the 10 best levels per side | historical sizes | (ii) | book-derived |
| 12, 40 | trade-flow imbalance (5 s), taker buy / sell ratio (1 min) | historical tape | (iii): a live tape would include our own trades | tape-derived |
| 10, 11 | cancel / add ratios | historical depth changes vs tape | Depletion and refill must not be read as cancels or adds | exogenous background |
| 16–18 | L2 urgency, L1 risk score, L1 confidence | constructor inputs (per episode) | depends on what feeds them | exogenous / hierarchical |
| 39 | funding rate | exogenous | — | exogenous background |

- **Not in the vector:** the resting order's distance to the touch, the mid-price level, and cumulative executable
  depth within a basis-point distance. If Part B adds any of them, they must be computed against the view's book: a
  resting order at absolute price p is S ticks nearer to or further from the view's touch than history implies.

### O2. D2-T addition (descriptive; part of D2-T's smoke run, no new programme)

- **What is logged:** at every 100-ms step of D2-T's two probes, alongside the historical observation vector, a
  **counterfactual vector**. This is a diagnostic computed from the env's state and does not affect the dynamics.
  - indices 2–9 and 19–38 are computed from the view's book with the outstanding depletion applied;
  - indices 12 and 40 are computed with our own trades included;
  - every other index is unchanged.
- **What is reported**, per feature, environment and probe:
  - the share of steps with |counterfactual − historical| > 0.1 in the feature's own normalised units;
  - the 99th percentile and the maximum of that difference;
  - how long after each of our taker fills the difference persists.
  - E0 is the control: only the tape features can differ there.
- **Code:** the diagnostic is reviewed independently before it runs, like all new code.
- **What the trace says:** what the simulator's observations do, not whether they are realistic.

- **Status (2026-12-13):** ran on 2 FIT-a windows with D2-T. Results: `results/sim/a4_d2t_o2.json`, F-70. They were read before any
  exemption threshold was set, so O3's blind threshold is no longer possible (`docs/a5_protocol.md` §5.1).

### O3. Part B requirement (the user's lean, recorded as a provisional requirement)

- **Before final Part B training:**
  - the book-derived features are computed from the counterfactual book;
  - the tape-derived features include our own trades;
  - exogenous background signals stay historical, and agent-state features are already consistent.
- **Exemption:** a feature may stay historical only if D2-T's O2 report shows a negligible difference for it. The
  threshold is set before the O2 numbers are seen, when the Part B protocol is written.
- **Challenge (the team's):** consistency makes the simulator's own mechanics observable: E3's 60-s transient decay,
  the 0.3-s refill, and the size of the shift.
  - A learning agent can then exploit those mechanics. If they are wrong, it learns artefacts (for example, trading
    against its own predicted impact reversion).
  - So consistent observations should go together with training and evaluating across the impact ensemble (E0, E2,
    E3, × 0.33), and with D2's check that strategy rankings do not depend on the impact model.
- The E4 order stands (5.35): counterfactual observations first, then state-dependent net refill, then
  counterfactual price formation, then probabilistic reactions.

## X. Cross-exchange state transferability (assessment; diagnostics documented for A5 and later work)

### X0. What existing experiments cover

| Question | Covered by | Coverage |
|---|---|---|
| Are venue differences a matter of scale? | V0 → V1 → V2 ladder (5.8): Bybit everything → HL state references → one amplitude | Yes, for the levels of state and cost |
| Do state–impact relationships transfer? | V3 (5.8, 5.11): HL-local refit of E3's multiplier coefficients against Bybit's; secondary, Pillar 3 part 2 in A4 | Partly: a coefficient comparison on HL realised costs, which include selection and drift (F-57) |
| Different measurement (tick 10×, snapshot frequency) | 5.16 local normalisation (log ratio to each venue's own median); depth5m noise noted | Scale only. It does not make the features economically comparable: 20 levels span about ten times more price range on HL |
| Does state structure help on HL? | P-1 (E3 vs SQ-cal) | Weak: both frozen refit amplitudes are negative, so P-1 compares two predictions near zero; its positive θ may reflect E3's smaller amplitude rather than its structure |
| Conditional responses by size, style and participation | D1 (Bybit bursts by size; HL trajectories during execution), 5.24 participation models, the strata of 5.36 | Different event types on each venue (anonymous bursts vs address-level parent orders), so not like for like |

- **Conclusion:** the existing design separates scale from shape and handles measurement scale. It does **not**
  establish that state features mean the same thing economically on both venues, or that impact responds to them in
  the same way. The three diagnostics below are documented for A5 and for any later state-dependent model.
- They cannot change the frozen R1 candidate (k_R1 = 0.364) or its confirmation tests.

### X1. Matched-timestamp comparison

- **What:** compare Bybit and HL over the same timestamps:
  - price co-movement and lead–lag at 1 s to 5 min;
  - volatility;
  - depth within a common basis-point distance (X2);
  - trading activity (volume relative to each venue's V_D).
- **Data without breaking a seal:**
  - Bybit V1 (2025-08-21..2026-02-28, open in A4) overlaps only the sealed HL confirmation period. So X1 needs
    either HL data for 2025-08-21..12-14 (not downloaded; Hugging Face mirror, if available),
  - or Bybit V2 against HL April–August, **after** A5's frozen confirmation tests have been scored.

### X2. Economically comparable state definitions

- **Depth:** depth within 1 and 2 bp of the mid instead of a fixed number of levels.
  - Bybit's 200-level book reaches a median of 2.7 bp (5th percentile 2.3 bp; F-28).
  - HL's 20 levels reach a median of 3.0 bp (5th percentile 2.6 bp). This was measured on 4,320 one-minute
    snapshots from 2026-04-15, 06-15 and 08-15 (open data).
  - So depth within 2 bp is measurable on both venues.
- **Activity:** measured relative to V_D, and the time-of-day profile on UTC hours on both venues.
- **What is compared:** the distributions, and E3's multiplier computed on these definitions.
- **Data:** Bybit calibration days or V1; HL April–August.

### X3. Like-for-like conditional responses

- **What:** HL aggressive bursts defined exactly as P2-B, measured on the trade tape (HL's books are 1-minute
  snapshots, so responses at 60 s and 300 s use trade prices). Compared with Bybit's P2-B, matched on:
  - size relative to V_D;
  - participation;
  - state terciles (X2's definitions).
- **How to read it:**
  - matched responses differing by a scalar point to venue scale;
  - different state slopes point to state relationships that do not transfer;
  - matched bursts but not matched metaorders point to the event-type difference, i.e. the aggregation issue of
    F-55 and the reason E2 × k_R1 is a modelling choice.
- **Data:** HL April–August (open) and Bybit FIT-a / V1.
- **Not a calibration:** X3 is never used to choose or adjust k_R1.
