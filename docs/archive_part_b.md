# Part B archive index (paused 2026-12-08)

Everything parked for Part B, with paths, so nothing has to be rediscovered. Part B restarts only on the frozen
**sim-v1.0** (`docs/plan.md`, B0).

**Where it lives:**
- the tag **`archive/agent-phase1`** (annotated; commit fe182dc);
- the branch **`feat/t7-learn`** (same commit).

The paths below are valid on that commit. `sim-v1` starts from the same commit, so they also exist there until
Part A changes them.

**Not durable:**
- `/tmp/review_checks/` on the server (about 3.7 GB): per-day calibration pickles, replay run logs, reviewer
  staging copies. Everything needed to reproduce a result is a script in `benchmarks/` plus its `results/` file;
  `/tmp` holds only intermediates.

## Strategies and executor code

| What | Path |
|---|---|
| Scripted re-peg executor, CONST3 and the hooks R3 / R4 build on | `src/agents/scripted_l3.py`, `tests/test_scripted_l3.py` |
| Event-level policy executor (T7 / T8) | `src/agents/event_executor.py`, `tests/test_event_executor.py` |
| Causal execution features (19) | `src/agents/exec_features.py` |
| Crossed-resting-order fills (R-023, `cross_fill`) | `src/envs/lob_execution_env.py`, `tests/test_cross_fill.py` |
| System configs (v3 = `cross_fill: depth`) | `configs/system_v2.yaml`, `configs/system_v3.yaml` |
| L1 analyst / orchestrator (earlier multi-track system) | `src/agents/l1_macro_analyst.py`, `src/agents/orchestrator_graph.py` |

## Studies, scripts and results

| Task | Question | Script | Results | Write-up |
|---|---|---|---|---|
| T1 | Order latency | `benchmarks/latency_bench.py` | `results/latency_tune300.json`, `results/latency_val500.json` | RP, README "Order latency" |
| T2 | Fee sensitivity: the net edge is a fee saving | `benchmarks/t2_fees.py` | `results/fees_t2.json` | RP, README "Fees" |
| T3 / T4 | Regime split; the re-peg edge is stale-quote avoidance (R-021) | `benchmarks/t3_*.py`, `benchmarks/t4_moves.py` | `results/regime_t3*.json`, `results/regime_t4_moves.json` | RP |
| T5 | Oracle-signal test: no realistic signal helps | `benchmarks/t5_*.py` | `results/t5_*.json` | RP, README "How good would a price signal need to be?" |
| T6 | Cross now or wait at top-ups (W20) | `benchmarks/t6_topup.py` | `results/t6_*.json` | RP "T6" |
| T7 | Learning on top of the scripted rule | `benchmarks/t7_*.py` | `results/t7_*.json`, `results/t7_audit/` | RP "T7", `docs/t7_audit_expectations.md` |
| T8 | Realistic crossed fills; market-aware action selection (Gate 2 fails); analysis A | `benchmarks/t8_*.py` | `results/t8_*.json` | RP "T8 stage 1 / 2" |
| T9 | Headroom study (Gates 3 and 3b fail) and diagnostics | `benchmarks/t9_headroom.py`, `t9_diag.py`, `t9_oracle_check.py` | `results/t9_headroom.json`, `t9_construles.json`, `t9_diag.json`, `t9_diag/`, `t9_diag_cases/` | RP "T9", "T9 diagnostics" |
| T14 | 1-hour orders; volume pacing | `benchmarks/t14_hour.py` | `results/t14_*.json` | RP "T14", README "1-hour orders" |
| T15 | Risk-aware execution; R4 Stage B (tune) | `benchmarks/t15_risk.py` | `results/t15_risk.json`, `results/t15/` | RP "T15", README "Cutting tail risk" |
| T16 | Why R4 wins (Phase A) | `benchmarks/t16_r4_mech.py` | `results/t16_r4_mech.json`, `results/t16/` | RP "T16", README "Why R4 wins" |
| T17 | Step-pricing artefact | `benchmarks/t17_impact_fills.py` | `results/t17_impact_fills.json` | RP "T17" |
| T18 | Market-impact audit | `benchmarks/t18_impact_audit.py` | `results/t18_impact_audit.json`, `results/t18/*.png` | IA §1–4 |
| T19 | E2 integrated charge | (src + tests) | — | IA §5, RP "T19" |
| T20 | Step 2 options; speed comparison; benchmark review | `benchmarks/t20_impact_calib.py`, `benchmarks/t20_members.py` | `results/t20_impact_calib.json`, `results/t20_speed.json` | IA §6, RP "T20" |

RP = `docs/REVIEW_PLAN.md`; IA = `docs/IMPACT_AUDIT.md`. Copies of the T17–T20 write-ups are in `docs/reports/`.

## Parked analyses and designs

- **R4 analysis.** Tail cut vs mean edge under corrected impact: IA §3.8, RP "T15 / T16 / T17", findings F-15, F-16.
  - Open: whether R4's high passive fill rate and tail advantage depend on unrealistic liquidity. No impact member
    prices passive speed (IA §6.4, F-20). That is the first item of B1.
  - The liquidity-realism checks themselves move to Part A (A4, Pillar 2).
- **Benchmark discussion (5 min / about 8 BTC vs 30 min / 20 BTC):** IA §6.6, covering:
  - participation by benchmark;
  - power arithmetic;
  - circularity of the 30-min headroom under E2;
  - headroom = menu oracle minus a placebo menu oracle;
  - compute cost.

  Decision deferred to B1.
- **Opportunity and sizing study design:** IA §5.4 (what would be new compared with T9), IA §6.6 table (sizing vs
  signal strength, uncertainty-aware sizing, shrinkage, noisy / delayed / shuffled controls), T9 design (the
  T9 plan in RP "T9").
- **Analyst feature list:** IA §6.6 table, in priority order:
  1. volume, volatility and spread forecasts;
  2. order flow and directional pressure (book imbalance: analyst only, never the simulator; F-19);
  3. funding, basis, cross-exchange (deferred; needs data and download permission);
  4. momentum, RSI, VWAP (last, as a control).

  Options data: availability to be checked only. The directional state-only signal (AUC about 0.77 at 5 s): IA §2.7,
  §5.2.
- **Speed-penalty members and their results:** `benchmarks/t20_members.py` (MEMBERS: E0, E2, E2x05, E2x15, E2T,
  E3, PW, PS, E2NX), `results/t20_speed.json`, IA §6.4.
- **Behaviour-report requirements:** cost decomposition, execution profile, wins and losses by state and
  participation bucket, worst and best orders, mechanism checks (R4 first). See `docs/plan.md` B1.
- **Earlier result to re-test on sim-v1.0 (B0):** the re-peg system vs TWAP on val (README "Results"; R-022 /
  R-023 corrections in RP).
