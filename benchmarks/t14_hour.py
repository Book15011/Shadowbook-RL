"""T14: 1-hour orders (docs/REVIEW_PLAN.md, "T14"). Does the edge over TWAP survive at 1 hour, and does a
volume-aware schedule beat the flat one? Everything below is fixed BEFORE the tune run (pre-registered).

Episodes: horizon 36,000 ticks (1 h), 720 L2 windows of 50 ticks, forced sweep at the end. Config
configs/system_v1.yaml. No src/ changes: the env and both executors are frozen.
Sizes (same seed = same window and side):
  def  the env's default size (0.5-8x touch depth; FIT smoke: median ~0.3% of the hour's expected volume)
       -> ALL DECISIONS.
  p3   3% of the hour's expected volume (FIT profile, causal), set right after reset -> report only.

Arms:
  A     same-schedule TWAP: TWAP's resting tactic on the exact linear schedule (NaiveScheduleExecutor: rest
        at the touch, no re-peg, top up at the same checkpoints). Replaces the pre-planned TWAPPolicy arm:
        the FIT smoke showed TWAPPolicy front-loads (its smallest order is 20% of what is left; at 1 h it
        has filled 99% of the order after 15 minutes, at 5 min 38/73/97% at the quarter marks).
  Aold  TWAPPolicy(n_slices=60), default size only: report only, for continuity with earlier results.
  B     flat schedule (the neutral L2) + re-peg executor
  V  VWAP profile: target(t_e) = E[V(t0, t_e)] / E[V(t0, t0 + 1 h)]                     + re-peg
  C  volume clock (causal): today's activity ratio s from the LAST 10 MINUTES,
     s = clip(V_real(t - 10 min, t) / E[V(t - 10 min, t)], 0.25, 4) (before 10 min have passed: the ratio
     since the episode start, and s = 1 while E[V(t0, t)] < 5% of the hour's expected volume);
     target = (V_real(t0, t) + s E[V(t, t_e)]) / (V_real(t0, t) + s E[V(t, t0 + 1 h)]), made non-decreasing
     (a running max; filled quantity cannot be unfilled). (With s taken over the whole episode so far this
     formula collapses algebraically to V; the recent window is what makes it follow volume surprises.)
                                                                                           + re-peg
  P  placebo VWAP: the profile shifted by 12 h 17.5 min (wrong hours AND wrong minutes)    + re-peg
E[V(a, b)] = expected taker volume (non-RPI trades) between UTC times a and b, from the mean volume per
5-minute bucket of the UTC day over FIT days only (train days 2025-02-01 .. 05-31), linear within buckets.
Times inside an episode are nominal (t0 + ticks x 100 ms), so no future timestamp is read. V_real = tape
volume from the episode start up to the current tick. A schedule reaches the executor by stepping the
existing FrozenL3Wrapper with mult = target / baseline (baseline = the end-of-window line of l2_target), so
l2_target reproduces the target exactly and the flat schedule is arm B bit-for-bit.

Impact: off (main), I1 (calibrated square-root, no decay), I5 (I1 with a 120 s decay half-life).
Metrics: IS vs arrival (main), slippage vs the market VWAP of the episode (IS minus the market VWAP's own
move from arrival, signed), maker / taker / forced-sweep shares, the share filled beyond the visible 20 levels
(an optimistic floor price; matters at p3), top-ups, re-pegs, and the mean filled fraction over the episode
(fill_mean; 0.5 = on a linear path). "Exact linear schedule" refers to the TARGET: fills may run up to the
env's ceiling band (target_ceiling_band 0.05 = 5% of the order) ahead of it.

PASS RULES (default size only; p3 and Aold are report only; day-clustered bootstrap SE):
  Q1 (tune, n = 300, impact off): B - A < 0 by more than 2 SE -> the edge survives at 1 h; B goes to val.
  Q2 (tune, impact off): V - B and C - B judged separately: pass if < 0 by more than 2 SE AND the I5
     difference has the same sign. The placebo P - B must NOT pass (< 0 by more than 2 SE); if it does,
     nothing from Q2 goes to val. If both V and C pass, only the one with the lower tune mean goes to val.
  VAL (one run, n = 300; ONLY if Q1 passes or a Q2 winner exists, otherwise no val run at all): arms A, B
     and the Q2 winner (if any), x {off, I1, I5}. Headline: the pre-registered arm (the Q2 winner, else B)
     - A < 0 by more than 2 SE (impact off). Winner - B is claimed only if < 0 by more than 2 SE.
     Aold is also computed on val, report only (it changes no decision).
  Always reported: slippage vs market VWAP, results by participation tercile (size / expected hour volume).
  Run checks: the target handed to the executor equals the schedule's target (max abs gap reported), every
  episode window is exactly H ticks, every episode day belongs to the intended split.

usage: python -I benchmarks/t14_hour.py profile
       python -I benchmarks/t14_hour.py identity <workers>
       python -I benchmarks/t14_hour.py run <smoke|tune|val> <n> <workers> <out.json>
"""
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

CFG = "configs/system_v1.yaml"
H, LB, WIN, TICK_S = 36_000, 10, 50, 0.1
FIT_DAYS = ("2025-02-01", "2025-05-31")
TUNE_DAYS = ("2025-06-01", "2025-07-15")
SEED0 = {"smoke": 9_100_000, "tune": 8_500_000, "val": 5_000_000}
PROFILE = "results/t14_profile.json"
TUNE_OUT = "results/t14_tune.json"
TAPE_DIR = "data/raw_trades_bybit/BTCUSDT"
L2_DIR = "data/raw_l2_bybit_numeric/BTCUSDT"
BUCKET_S = 300
S_CLIP, S_MIN_SHARE, S_RECENT_S, PLACEBO_SHIFT_S = (0.25, 4.0), 0.05, 600.0, 43_200 + 1_050
N_FIXED = {"tune": 300, "val": 300}
SIZES, P3 = ("def", "p3"), 0.03
SCHED_ARMS = ("A", "B", "V", "C", "P")   # all driven through FrozenL3Wrapper; A uses the naive executor
_W, _A = {}, {}


# ---------------------------------------------------------------------------------------------
# volume profile (FIT days only)
# ---------------------------------------------------------------------------------------------
def build_profile():
    from src.data.split import load_split
    days = [d.isoformat() for d in load_split("train") if FIT_DAYS[0] <= d.isoformat() <= FIT_DAYS[1]]
    days = [d for d in days if os.path.exists(f"{TAPE_DIR}/trades-{d}.npz") and os.path.exists(f"{L2_DIR}/l2-BTCUSDT-{d}.npzst")]
    nb = 86_400 // BUCKET_S
    vols = []
    for d in days:
        with np.load(f"{TAPE_DIR}/trades-{d}.npz") as z:
            keep = z["rpi"] == 0
            ts_s = z["ts_01ms"][keep] / 1e4
            size = z["size"][keep]
        day0 = dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp()
        b = np.clip(((ts_s - day0) // BUCKET_S).astype(int), 0, nb - 1)
        vols.append(np.bincount(b, weights=size, minlength=nb))
    vols = np.array(vols)
    prof = vols.mean(0)
    out = {"bucket_s": BUCKET_S, "days": days, "mean_volume": prof.tolist(),
           "share": (prof / prof.sum()).tolist(), "day_volume_mean": float(vols.sum(1).mean())}
    json.dump(out, open(PROFILE, "w"), indent=1)
    hourly = prof.reshape(24, -1).sum(1)
    print(f"profile from {len(days)} FIT days; mean day volume {out['day_volume_mean']:.0f}; hourly volume "
          f"min {hourly.min():.0f} (UTC {hourly.argmin()}h) max {hourly.max():.0f} (UTC {hourly.argmax()}h)")


class Profile:
    """Cumulative expected volume over two consecutive days (handles the 12 h placebo shift)."""

    def __init__(self, path=PROFILE, shift_s=0):
        p = json.load(open(path))
        v = np.asarray(p["mean_volume"], dtype=float)
        self.bs = int(p["bucket_s"])
        v2 = np.concatenate([v, v, v])
        self.cum = np.concatenate([[0.0], np.cumsum(v2)])
        self.shift = shift_s

    def cumv(self, sec_of_day):
        x = (np.asarray(sec_of_day, dtype=float) + self.shift) / self.bs
        return np.interp(x, np.arange(len(self.cum)), self.cum)

    def ev(self, a, b):
        return float(self.cumv(b) - self.cumv(a))


# ---------------------------------------------------------------------------------------------
# schedules
# ---------------------------------------------------------------------------------------------
class Schedule:
    def __init__(self, arm, env, prof, prof_shift):
        self.arm, self.env = arm, env
        self.p = prof_shift if arm == "P" else prof
        t0_ms = env._ticks[env._episode_start].ts
        self.t0 = (t0_ms // 1000) % 86_400 + (t0_ms % 1000) / 1000.0  # UTC second of day at episode start
        self.H = env.horizon_ticks
        self.T = self.t0 + self.H * TICK_S
        self.e_total = self.p.ev(self.t0, self.T)
        self.lo = int(env._tape_bounds[env._episode_start])
        self.prev = 0.0
        self.targets = []

    def _vreal(self, from_tick=None):
        """Tape volume from tick `from_tick` (default: the episode start) up to the current tick."""
        e = self.env
        lo = self.lo if from_tick is None else int(e._tape_bounds[from_tick])
        hi = int(e._tape_bounds[e._tick_idx])
        return float(e._tape["size"][lo:hi].sum()) if hi > lo else 0.0

    def target(self, elapsed):
        H_ = self.H
        te_ticks = min(H_, elapsed + WIN)
        if self.arm in ("A", "B"):
            tgt = te_ticks / H_
        else:
            t, te = self.t0 + elapsed * TICK_S, self.t0 + te_ticks * TICK_S
            if self.arm in ("V", "P"):
                tgt = self.p.ev(self.t0, te) / self.e_total if self.e_total > 0 else te_ticks / H_
            else:  # C
                vr = self._vreal()
                e_done = self.p.ev(self.t0, t)
                rec_ticks = int(round(S_RECENT_S / TICK_S))
                if elapsed >= rec_ticks:
                    e_rec = self.p.ev(t - S_RECENT_S, t)
                    v_rec = self._vreal(from_tick=self.env._tick_idx - rec_ticks)
                    s = float(np.clip(v_rec / e_rec, *S_CLIP)) if e_rec > 0 else 1.0
                elif e_done < S_MIN_SHARE * self.e_total:
                    s = 1.0
                else:
                    s = float(np.clip(vr / e_done, *S_CLIP))
                num = vr + s * self.p.ev(t, te)
                den = vr + s * self.p.ev(t, self.T)
                tgt = num / den if den > 0 else te_ticks / H_
            if te_ticks >= H_:
                tgt = 1.0
        tgt = float(np.clip(max(tgt, self.prev) if self.arm == "C" else tgt, 0.0, 1.0))
        self.prev = tgt
        self.targets.append(tgt)
        return tgt


# ---------------------------------------------------------------------------------------------
# episodes
# ---------------------------------------------------------------------------------------------
def _impact_cfgs():
    from impact_bench import configs
    c = configs()
    return {"off": None, "I1": c["I1"], "I5": c["I5"]}


def _setup():
    if _W:
        return _W
    from src.data.split import load_split
    from src.envs.env_config import load_env_config
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config(CFG)
    train = {d.isoformat() for d in load_split("train")}
    if _A["split"] == "val":
        d = load_split("val")
        dr = (d[0].isoformat(), d[-1].isoformat())
        allowed = {x.isoformat() for x in d}
    elif _A["split"] == "tune":
        dr = TUNE_DAYS
        allowed = {x for x in train if dr[0] <= x <= dr[1]}
    else:
        dr = FIT_DAYS
        allowed = {x for x in train if dr[0] <= x <= dr[1]}
    from src.agents.scripted_l3 import NaiveScheduleExecutor
    from src.envs.env_config import window_ticks
    fw = make_system_env(cfg, dr, _A.get("H", H), LB, None, cache_days=1)
    _W.update(fw=fw, repeg=fw.l3_model, naive=NaiveScheduleExecutor(fw.unwrapped, window=window_ticks(cfg)),
              imp=_impact_cfgs(), prof=Profile(), prof_shift=Profile(shift_s=PLACEBO_SHIFT_S), allowed_days=allowed)
    return _W


def _stats(env, is_bps, vwap_move_bps):
    q = env.qty_total
    f = env._episode_fills
    maker = sum(x["qty"] for x in f if x.get("is_maker")) / q
    forced = sum(x["qty"] for x in f if x.get("forced")) / q
    return {"is": float(is_bps), "vwap_slip": float(is_bps - vwap_move_bps), "maker": maker, "forced": forced,
            "taker": 1.0 - maker - forced, "left": float(env.qty_remaining / q),
            # filled beyond the visible 20 levels at the deepest visible price (optimistic floor; matters at p3)
            "beyond": float(getattr(env, "_forced_beyond_depth_qty", 0.0) / q)}


def _market_vwap_move(env):
    """side * (market VWAP over the episode - arrival) / arrival in bps (from the tape, non-RPI trades)."""
    lo, hi = int(env._tape_bounds[env._episode_start]), int(env._tape_bounds[-1])
    from src.envs.lob_execution_env import TICK_SIZE
    sz = env._tape["size"][lo:hi]
    px = env._tape["pkey"][lo:hi] * TICK_SIZE
    vwap = float((px * sz).sum() / sz.sum())
    return env.side * (vwap - env.arrival_price) / env.arrival_price * 1e4


def _set_size(env, qty):
    """Override the parent order size right after reset (nothing size-dependent is cached at reset
    except an informational ratio; qty_total is read live everywhere)."""
    if qty is None:
        return
    env._scenario_depth_ratio *= qty / env.qty_total
    env.qty_total = env.qty_remaining = float(qty)


def run_sched(fw, w, seed, arm, qty=None):
    env = fw.unwrapped
    fw.l3_model = w["naive"] if arm == "A" else w["repeg"]
    _, info = fw.reset(seed=seed)
    _set_size(env, qty)
    ex = fw.l3_model
    ex.reset()
    sch = Schedule(arm, env, w["prof"], w["prof_shift"])
    gap, filled_path = 0.0, []
    try:
        while True:
            el = info["ticks_elapsed"]
            base = float(np.clip((el + WIN) / env.horizon_ticks, 0.0, 1.0))
            tgt = sch.target(el)
            mult = 1.0 if arm in ("A", "B") else (tgt / base if base > 0 else 1.0)
            _, _, term, trunc, info = fw.step(np.array([mult, 0.5], dtype=np.float64))
            gap = max(gap, abs(float(env.l2_target_slice_ratio_override) - tgt))  # target really reached L3
            filled_path.append(1.0 - env.qty_remaining / env.qty_total)
            if term or trunc:
                break
    finally:
        fw.l3_model = w["repeg"]
    st = _stats(env, info["implementation_shortfall"].is_total_bps, _market_vwap_move(env))
    tg = np.array(sch.targets)
    st.update(repeg=ex.n_repeg, topup=ex.n_topup, tgt_min=float(tg.min()), tgt_last=float(tg[-1]),
              tgt_mono=bool(np.all(np.diff(tg) >= -1e-12)), tgt_gap=gap,
              tgt_mean=float(tg.mean()),            # mean cumulative target: < 0.5 back-loaded, > 0.5 front-loaded
              fill_mean=float(np.mean(filled_path)))  # the same for the REALISED fill path
    return st


def run_seed(seed):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    from src.envs.market_impact import parse_impact
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    out = {"seed": seed}
    sched_arms = _A.get("sched_arms", SCHED_ARMS)
    for iname, imp in w["imp"].items():
        env.impact_params = parse_impact(imp)
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        res = run_episode(env, TWAPPolicy(n_slices=60), seed=seed, horizon_ticks=env.horizon_ticks)
        aold = _stats(env, res["is_result"].is_total_bps, _market_vwap_move(env))
        if "day" not in out:
            t0 = env._ticks[env._episode_start].ts
            out["day"] = dt.datetime.fromtimestamp(t0 / 1000, dt.timezone.utc).date().isoformat()
            assert out["day"] in w["allowed_days"], f"episode day {out['day']} not in split {_A['split']}"
            assert len(env._ticks) - env._episode_start == env.horizon_ticks, "episode window is not H ticks"
            sch = Schedule("V", env, w["prof"], w["prof_shift"])
            lo, hi = int(env._tape_bounds[env._episode_start]), int(env._tape_bounds[-1])
            out.update(utc_hour=float(sch.t0 / 3600), side=int(env.side), qty=float(env.qty_total),
                       exp_hour_vol=sch.e_total, participation=float(env.qty_total / sch.e_total),
                       real_hour_vol=float(env._tape["size"][lo:hi].sum()),  # diagnostic only (future data)
                       n_ticks=len(env._ticks) - env._episode_start, qty_p3=float(P3 * sch.e_total))
        for size in SIZES:
            r = {"Aold": aold} if size == "def" else {}
            for arm in sched_arms:
                r[arm] = run_sched(fw, w, seed, arm, qty=None if size == "def" else out["qty_p3"])
            out.setdefault(size, {})[iname] = r
    env.impact_params = None
    return out


# ---------------------------------------------------------------------------------------------
# identity checks
# ---------------------------------------------------------------------------------------------
def identity(workers):
    """(1) flat schedule through the driver == plain neutral stepping, H = 36,000, 3 FIT seeds;
    (2) H = 3000: driver B and TWAP(10) reproduce results/latency_tune300.json (config L0) on 10 seeds."""
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    _A["split"] = "smoke"
    w = _setup()
    fw = w["fw"]
    for seed in (SEED0["smoke"], SEED0["smoke"] + 1, SEED0["smoke"] + 2):
        a = run_sched(fw, w, seed, "B")["is"]
        fw.reset(seed=seed)
        fw.l3_model.reset()
        while True:
            _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
            if term or trunc:
                break
        b = info["implementation_shortfall"].is_total_bps
        q = fw.unwrapped.qty_total
        c = run_sched(fw, w, seed, "B", qty=q)["is"]
        ra = run_sched(fw, w, seed, "A")                       # arm order must not matter
        d = run_sched(fw, w, seed, "B")["is"]
        assert ra["repeg"] == 0, "same-schedule TWAP must never re-peg"
        print(f"  seed {seed}: B after A {d:.6f} diff {d - b:+.2e}; A repeg {ra['repeg']} fill_mean {ra['fill_mean']:.3f}")
        print(f"  H=36000 seed {seed}: driver B {a:.6f} plain {b:.6f} diff {a - b:+.2e} | size set to its own "
              f"value {c:.6f} diff {c - b:+.2e}")
    _W.clear()
    _A.update(split="tune", H=3000)
    w = _setup()
    fw = w["fw"]
    env = fw.unwrapped
    rec = {r["seed"]: r for r in json.load(open("results/latency_tune300.json"))["rows"]}
    mism = {"A": 0, "B": 0}
    for seed in range(8_200_000, 8_200_010):
        b = run_sched(fw, w, seed, "B")["is"]
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        a = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=3000)["is_result"].is_total_bps
        ra, rb = rec[seed]["L0"]["A"]["is"], rec[seed]["L0"]["B"]["is"]
        mism["A"] += abs(a - ra) > 1e-9
        mism["B"] += abs(b - rb) > 1e-9
    print(f"  H=3000 vs results/latency_tune300.json L0 on 10 seeds: mismatches {mism}")


# ---------------------------------------------------------------------------------------------
# run + summary
# ---------------------------------------------------------------------------------------------
def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def _val_arms():
    t = json.load(open(TUNE_OUT))
    assert t["split"] == "tune" and len(t["rows"]) == N_FIXED["tune"], "TUNE_OUT is not the registered tune run"
    assert "def" in t["summary"] and "val_arms" in t["decision"], "TUNE_OUT has an unexpected layout"
    arms = t["decision"]["val_arms"]
    if not arms:
        raise SystemExit("pre-registered: nothing passed on tune, so there is no val run")
    return arms


def summarize(rows, split, arms, size):
    """arms: the arms present at this size ('Aold' only at the default size, report only)."""
    days = np.array([r["day"] for r in rows])
    g = lambda i, arm, f="is": np.array([r[size][i][arm][f] for r in rows])  # noqa: E731
    sched = [a for a in arms if a != "Aold"]
    summ = {}
    part = np.array([r["participation"] if size == "def" else P3 for r in rows])
    print(f"[{split} | size {size}] n={len(rows)} on {len(set(days))} days; participation median {100 * np.median(part):.2f}%")
    for i in ("off", "I1", "I5"):
        print(f"  impact {i}:")
        summ[i] = {}
        for arm in arms:
            line = {f: float(g(i, arm, f).mean()) for f in ("is", "vwap_slip", "maker", "forced", "left", "beyond")}
            if arm != "Aold":
                line.update(topup=float(g(i, arm, "topup").mean()), repeg=float(g(i, arm, "repeg").mean()),
                            fill_mean=float(g(i, arm, "fill_mean").mean()))
            for ref in ("A", "B"):
                if arm == ref or ref not in arms:
                    continue
                d = g(i, arm) - g(i, ref)
                se = _cluster_se(d, days)
                line[f"d_vs_{ref}"], line[f"se_vs_{ref}"] = float(d.mean()), se
            summ[i][arm] = line
            dv = "  ".join(f"vs {ref} {line[f'd_vs_{ref}']:+.3f} ({line[f'd_vs_{ref}'] / max(line[f'se_vs_{ref}'], 1e-12):+.1f} SE)"
                           for ref in ("A", "B") if f"d_vs_{ref}" in line)
            print(f"    {arm:<4}: IS {line['is']:7.3f}  vs-VWAP {line['vwap_slip']:+7.3f}  maker {line['maker']:.2f} "
                  f"forced {line['forced']:.3f} beyond {line['beyond']:.4f} fill_mean {line.get('fill_mean', float('nan')):.3f}  {dv}")
    terc = {}
    if size == "def":
        q = np.quantile(part, [1 / 3, 2 / 3])
        for k, m in (("low", part <= q[0]), ("mid", (part > q[0]) & (part <= q[1])), ("high", part > q[1])):
            terc[k] = {arm: float((g("off", arm)[m] - g("off", "A")[m]).mean()) for arm in sched if arm != "A"}
            terc[k]["participation_range"] = [float(part[m].min()), float(part[m].max())]
        print("  by participation tercile (impact off, arm - A):", json.dumps(terc))
    imps = ("off", "I1", "I5")
    checks = {"max_left": float(max(r[size][i][a]["left"] for r in rows for i in imps for a in arms))}
    for a in sched:
        checks[f"{a}_tgt_last_min"] = float(min(r[size][i][a]["tgt_last"] for r in rows for i in imps))
        checks[f"{a}_tgt_min"] = float(min(r[size][i][a]["tgt_min"] for r in rows for i in imps))
        checks[f"{a}_monotone_share"] = float(np.mean([r[size][i][a]["tgt_mono"] for r in rows for i in imps]))
        checks[f"{a}_max_target_gap"] = float(max(r[size][i][a]["tgt_gap"] for r in rows for i in imps))
        checks[f"{a}_mean_target"] = float(np.mean([r[size]["off"][a]["tgt_mean"] for r in rows]))
    if all(a in arms for a in ("V", "C")):
        dvc = np.array([r[size]["off"]["C"]["tgt_mean"] - r[size]["off"]["V"]["tgt_mean"] for r in rows])
        checks["C_vs_V_mean_target_absdiff"] = float(np.abs(dvc).mean())
    print("  checks:", checks)
    return summ, terc, checks


def decide_tune(s):
    off, i5 = s["off"], s["I5"]
    sig = lambda x, ref: x[f"d_vs_{ref}"] < -2 * x[f"se_vs_{ref}"]  # noqa: E731
    q1 = sig(off["B"], "A")
    q2 = {a: bool(sig(off[a], "B") and np.sign(i5[a]["d_vs_B"]) == np.sign(off[a]["d_vs_B"])) for a in ("V", "C")}
    placebo_pass = bool(sig(off["P"], "B"))
    passing = [a for a in ("V", "C") if q2[a]] if not placebo_pass else []
    winner = min(passing, key=lambda a: off[a]["is"]) if passing else None
    val_arms = (["A", "B"] + ([winner] if winner else [])) if (q1 or winner) else []
    return {"Q1_edge_survives_1h": bool(q1), "Q2_pass": q2, "placebo_passes": placebo_pass, "winner": winner,
            "val_arms": val_arms}


def decide_val(s, arms):
    off = s["off"]
    best = arms[-1]
    head = off[best]["d_vs_A"] < -2 * off[best]["se_vs_A"]
    out = {"headline_arm": best, "headline_beats_twap": bool(head)}
    if best not in ("A", "B"):
        out["winner_beats_B"] = bool(off[best]["d_vs_B"] < -2 * off[best]["se_vs_B"])
    return out


def run(split, n, workers, out):
    _A["split"] = split
    if not os.path.exists(PROFILE):
        raise SystemExit("build the profile first: python -I benchmarks/t14_hour.py profile")
    if split in N_FIXED and n != N_FIXED[split]:
        raise SystemExit(f"pre-registered n for {split} is {N_FIXED[split]}")
    if split == "tune" and out != TUNE_OUT:
        raise SystemExit(f"the tune run must write {TUNE_OUT}")
    arms = list(SCHED_ARMS) if split != "val" else _val_arms()
    _A["sched_arms"] = tuple(arms)  # val runs only its pre-registered arms
    t0 = time.time()
    seeds = [SEED0[split] + i for i in range(n)]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=10) as pool:
        rows = pool.map(run_seed, seeds, chunksize=1)
    res = {"split": split, "arms": arms, "rows": rows, "impact": _impact_cfgs(), "summary": {}, "terciles": {},
           "checks": {}}
    for size in SIZES:
        size_arms = (["Aold"] + arms) if size == "def" else arms
        res["summary"][size], res["terciles"][size], res["checks"][size] = summarize(rows, split, size_arms, size)
    main = res["summary"]["def"]
    if split in ("tune", "smoke"):
        res["decision"] = decide_tune(main)
    else:
        res["decision"] = decide_val(main, arms)
    print("  DECISION:", json.dumps(res["decision"]))
    json.dump(res, open(out, "w"))
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "profile":
        build_profile()
    elif mode == "identity":
        identity(int(sys.argv[2]))
    else:
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
