"""A4 D2 (prereg 5.34): controlled intervention -- does the impact model change what a backtest concludes about
strategies? Self-injection: NOT evidence that any impact model is right. Readings of the frozen text are A-15 in
docs/a4_inventory.md. Nothing here changes the simulator: episodes are pinned to a window by wrapping the env's
own random generator (the same draws are consumed; only the drawn start index and side are replaced).

Windows (`windows`): 5-minute P2-A units (A4 extracts for V1; F2's cached extracts for the FIT-a smoke run) whose
next 30 minutes (6 consecutive units) are gap-free; tercile of depth5m at s0 by F2's frozen 5-minute cuts
(half-open, searchsorted side='right'); one random permutation of all candidates (seed 20261212), accepted in that
order while the tercile has < 100, the (day, tercile) has < 2 and every accepted window of that day is >= 36,000
snapshots (60 min) away. FIT-a: the first 2 accepted windows are the smoke run (full grid, A-2); the first 24 measure
the pair SDs (E2 only).
Grid per window (`run`): sizes 5 / 20 / 50 BTC, buy and sell; environments E0, E2, E3, PW (P-weak), PS (P-strong),
E2x033 (benchmarks/t20_members.py); schedules SWEEP (the forced sweep at s0: an episode of 1 tick, HOLD, the env's
end sweep), TWAP / CONST3 / R4 with 5- and 30-minute horizons (t16_r4_mech harness, as t20_members; no tuning).
One episode seed per window (9,300,000 + window index), shared by every cell (common random numbers).
I(t): the env's continuous impact level, 1e4 * impact_frac(t) (bp of the arrival mid; P_treat - P_ctrl =
side * impact_frac * arrival; 5.34 divides by P_ctrl(t), a difference of the mid's move times I), every 1 s during execution, then every 10 s for 30 minutes after completion from a
copy of the env's impact state with the end sweep entered by the env's own on_fills (the env charges the end
sweep but does not enter it, as the episode is over). For a schedule that completes before its horizon, the 1-s
grid continues to the horizon from that copy, so every path has the horizon's length. Implementation check (E2, E2x033, E3; PW / PS too, as they
carry E2's price impact): separate code recomputes the model's formula from the logged fills and must match to 1e-9 bp at
every point; a mismatch raises. It checks the fill bookkeeping and the recursion, not sigma / V or the state
multipliers, which it reads from the env.
Analysis (`analyse`): per (size, horizon, environment, schedule) mean IS (bp of arrival, fees included),
p10 / p50 / p90 / p99, passive-fill share, forced-sweep share, ranking; 24 ranking pairs per environment (TWAP vs
CONST3, R4 vs CONST3, R4 vs TWAP, SWEEP vs CONST3 per size x horizon); per window the buy / sell mean; SE clustered
by day (CR1, t with G-1 df), two-sided 5%; Holm over the 24 pairs within each environment and within each
environment pair (difference-in-differences). Frozen rules: differs, decision-relevant, robust, sensitive (5.34).
30-minute power rule (A-15 reading): the rule's test is "SE above 0.25 bp with 300 windows", so its SD is that of the
analysis unit, the window (buy / sell mean), per pair type in E2, pooled within size; measured on 24 FIT-a windows and
stored in results/sim/d2_smoke_sd.json, so V1 never decides its own rule. A pair type above 4.4 bp has its 30-minute
cells reported descriptively (no ranking claim). Realised standard errors above 0.25 bp are listed beside the claims.
Sensitivities: the per-order SD reading, and the "any pair" reading (every 30-minute cell descriptive if any pair
type exceeds 4.4 bp). TWAP I(t) averages by size and horizon are
written beside D1's Bybit curves (P2 output; reported, no rule).
usage: d2_intervention.py windows <FITA|V1>
       d2_intervention.py run <FITA|V1> <workers>
       d2_intervention.py analyse <FITA|V1> [p2_score json for D1]
"""
import copy
import hashlib
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.chdir(ROOT)
for p in (ROOT, os.path.join(ROOT, "benchmarks"), HERE):
    sys.path.insert(0, p)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

CFG = "configs/system_v3.yaml"              # cross_fill: depth (R-023), as the t20_members harness and F2
F2 = "results/sim/f2_frozen.json"
F2_MD5 = "9358a0152bdfc93cc42fc68540fb29d3"
BLOCKS = "results/sim/a1_blocks.json"
SEED_WIN, SEED_EP0 = 20261212, 9_300_000
N_PER_TERCILE, MAX_PER_DAY_TERCILE, MIN_APART = 100, 2, 36000
UNIT, NUNITS = 3000, 6
SIZES = (5.0, 20.0, 50.0)
SIDES = (1, -1)
ENVS = ("E0", "E2", "E3", "PW", "PS", "E2x033")
CHECK_ENVS = ("E2", "E3", "PW", "PS", "E2x033")
SCHED = (("SWEEP", 1), ("TWAP", 3000), ("CONST3", 3000), ("R4", 3000),
         ("TWAP", 18000), ("CONST3", 18000), ("R4", 18000))
PAIRS = (("TWAP", "CONST3"), ("R4", "CONST3"), ("R4", "TWAP"), ("SWEEP", "CONST3"))
POST_S, POST_STEP_S = 1800, 10
SD30_MAX, SE30_MAX = 4.4, 0.25
N_SMOKE, N_SD = 2, 24                           # FIT-a: 2 smoke windows (full grid); 24 windows (E2 only) for the SDs
SMOKE_SD = "results/sim/d2_smoke_sd.json"      # written by `analyse FITA`; `analyse V1` reads it, never V1's own SDs
TOL_BP = 1e-9
LB = 10
OUTDIR = "/tmp/review_checks/a4/d2_{s}"
DIRS = {"FITA": None,
        "V1": {"data_dir": "data/raw_simval_bybit/l2_numeric", "trade_tape_dir": "data/raw_simval_bybit/trades"}}
CODE = ("scripts/sim/d2_intervention.py", "benchmarks/t20_members.py", "benchmarks/t16_r4_mech.py",
        "benchmarks/t15_risk.py", "benchmarks/t9_headroom.py", "benchmarks/t9_diag.py", "benchmarks/t7_learn.py",
        "src/agents/scripted_l3.py", "scripts/phase2a_sanity_suite.py", "src/envs/wrappers.py",
        "src/envs/env_config.py", "src/train/train_l2_system.py", "src/envs/lob_execution_env.py",
        "src/envs/market_impact.py", "src/envs/impact_state.py", "results/t20_impact_calib.json", CFG)


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def _allowed(d, set_name):
    if set_name == "FITA":
        return "2025-02-01" <= d <= "2025-04-30"
    return "2025-08-21" <= d <= "2026-02-28"


# ----------------------------------------------------------------------------------------------- windows
def day_list(set_name):
    assert md5(F2) == F2_MD5
    if set_name == "FITA":
        days = list(json.load(open(F2))["days"]["fit_a"])
        src = "/tmp/review_checks/f2/day_{d}.pkl"
    else:
        bl = json.load(open(BLOCKS))["periods"]["V1"]["blocks"]
        days = sorted(d for b in bl for d in b["eval"])
        assert len(days) == 91
        src = "/tmp/review_checks/a4/p2_V1/day_{d}.pkl"
    assert all(_allowed(d, set_name) for d in days)
    return days, src


def windows(set_name):
    days, src = day_list(set_name)
    cuts = json.load(open(F2))["cuts"]["A_5m"]["depth5m_terciles"]
    cand = []
    for d in days:
        with open(src.format(d=d), "rb") as fh:
            U = pickle.load(fh)["A"]["5m"]
        s0, gap, dep = np.asarray(U["s0"], int), np.asarray(U["gap"], bool), np.asarray(U["depth5m"], float)
        for i in range(len(s0) - NUNITS + 1):
            if gap[i:i + NUNITS].any() or s0[i + NUNITS - 1] != s0[i] + (NUNITS - 1) * UNIT or s0[i] < LB:
                continue
            if not np.isfinite(dep[i]):
                continue
            cand.append((d, int(s0[i]), float(dep[i]), int(np.searchsorted(cuts, dep[i], side="right"))))
    rng = np.random.default_rng(SEED_WIN)
    order = rng.permutation(len(cand))
    acc, n_t, n_dt, by_day = [], [0, 0, 0], {}, {}
    for j in order:
        d, s0, dep, t = cand[j]
        if n_t[t] >= N_PER_TERCILE or n_dt.get((d, t), 0) >= MAX_PER_DAY_TERCILE:
            continue
        if any(abs(s0 - x) < MIN_APART for x in by_day.get(d, [])):
            continue
        acc.append({"day": d, "s0": s0, "depth5m": dep, "tercile": t})
        n_t[t] += 1
        n_dt[(d, t)] = n_dt.get((d, t), 0) + 1
        by_day.setdefault(d, []).append(s0)
        if min(n_t) >= N_PER_TERCILE:
            break
    if set_name == "FITA":
        acc = acc[:N_SD]
    for i, w in enumerate(acc):
        w["idx"], w["seed"] = i, SEED_EP0 + i
    out = {"set": set_name, "n_candidates": len(cand), "per_tercile": [sum(w["tercile"] == t for w in acc)
                                                                         for t in range(3)],
           "shortfall": [max(0, N_PER_TERCILE - sum(w["tercile"] == t for w in acc)) for t in range(3)]
           if set_name == "V1" else None, "cuts": cuts, "windows": acc}
    os.makedirs(OUTDIR.format(s=set_name), exist_ok=True)
    json.dump(out, open(f"{OUTDIR.format(s=set_name)}/windows.json", "w"), indent=1)
    print(set_name, "candidates", len(cand), "accepted", len(acc), "per tercile", out["per_tercile"])
    return out


# ----------------------------------------------------------------------------------------------- pinning
class PinRNG:
    """The env's generator with the same draws consumed; the 2nd integers() draw (the start index) and the first
    choice([-1, 1]) (the side) are replaced by the pinned values."""

    def __init__(self, g, start, side):
        self.g, self.start, self.side, self.n_int, self.n_ch = g, start, side, 0, 0

    def integers(self, low, high=None, *a, **k):
        v = self.g.integers(low, high, *a, **k)
        self.n_int += 1
        if self.n_int == 2:
            assert low <= self.start < high, (low, self.start, high)
            return self.start
        return v

    def choice(self, arr, *a, **k):
        v = self.g.choice(arr, *a, **k)
        if self.n_ch == 0 and list(np.asarray(arr).ravel()) == [-1, 1]:
            self.n_ch += 1
            return self.side
        return v

    def __getattr__(self, n):
        return getattr(self.g, n)


def pin_class(env):
    base = type(env)

    class Pinned(base):
        _pin = None

        @property
        def np_random(self):
            g = base.np_random.fget(self)
            if self._pin is not None:
                if self._pin_rng is None or self._pin_rng.g is not g:
                    self._pin_rng = PinRNG(g, *self._pin)
                return self._pin_rng
            return g

        @np_random.setter
        def np_random(self, v):
            base.np_random.fset(self, v)

        def reset(self, *, seed=None, options=None):
            out = super().reset(seed=seed, options=options)
            if self._pin is not None:
                assert self._pin_rng.n_int >= 2 and self._pin_rng.n_ch == 1, "pin not applied"
                self._pin, self._pin_rng = None, None
            return out

    Pinned.__name__ = "Pinned" + base.__name__
    env.__class__ = Pinned
    env._pin_rng = None


# ----------------------------------------------------------------------------------------------- episodes
_W = {}


def _fw(set_name, day, H):
    key = (day, H)
    if key not in _W:
        if any(k[0] != day for k in _W):            # one day's environments at a time (memory)
            _W.clear()
        from src.envs.env_config import load_env_config, window_ticks
        from src.train.train_l2_system import make_system_env
        cfg = load_env_config(CFG)
        if DIRS[set_name]:
            cfg["env"].update(DIRS[set_name])
        fw = make_system_env(cfg, (day, day), H, LB, None, cache_days=1)
        env = fw.unwrapped
        assert env.l2_target_slice_ratio_override is None and float(env.l2_urgency) == 0.5
        import t16_r4_mech as M
        assert env.cross_fill == "depth" and M.L.CFG == CFG, "not the harness's config"
        pin_class(env)
        _W[key] = dict(fw=fw, base=fw.l3_model, window=window_ticks(cfg))
    return _W[key]


def _formula(imp0, steps, ts_grid, incl):
    """Independent recomputation of the impact level (fraction of arrival) at each ts in ts_grid (ascending) from
    the logged steps [(ts, fills)], with the model's frozen formula. An event counts at t if its ts < t, or ts <= t
    where incl is True (points at or after completion). imp0 supplies only the parameters, sigma / V and the state
    multiplier series (read, not updated)."""
    p = imp0.p
    k0 = p.y * imp0.sigma_d / math.sqrt(imp0.v_d)
    lvl = p.level_model
    phi, hl = p.transient_share, p.transient_half_life_s
    out = np.zeros(len(ts_grid))
    Q = P = tr = qd = 0.0
    t_last = None
    j = 0
    ev = sorted(steps, key=lambda x: x[0])
    for i, (t, inc) in enumerate(zip(ts_grid, incl)):
        while j < len(ev) and (ev[j][0] < t or (inc and ev[j][0] <= t)):
            ts, fills = ev[j]
            q = sum(f["qty"] for f in fills if p.count == "all" or not f.get("is_maker"))
            if q > 0:
                if lvl:
                    if t_last is not None and phi > 0:
                        f_ = 0.5 ** (max(0, ts - t_last) / 1000.0 / hl)
                        tr, qd = tr * f_, qd * f_
                    k = k0 * (float(imp0._mult[imp0._idx(ts)]) if p.state else 1.0)
                    P += (1 - phi) * k * (math.sqrt(Q + q) - math.sqrt(Q))
                    tr += phi * k * (math.sqrt(qd + q) - math.sqrt(qd))
                    qd += q
                    t_last = ts
                Q += q
            j += 1
        if lvl:
            dec = 0.5 ** (max(0, t - t_last) / 1000.0 / hl) if (t_last is not None and phi > 0) else 1.0
            out[i] = P + tr * dec
        else:
            out[i] = p.y * imp0.sigma_d * math.sqrt(Q / imp0.v_d) if Q > 0 else 0.0
    return out


def episode(set_name, win, mem, arm, H, side, qty, ts_day, sv):
    import t16_r4_mech as M
    import t15_risk as T
    import t20_members as TM
    from src.envs.lob_execution_env import ORDER_TYPE_HOLD
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    w = _fw(set_name, win["day"], H)
    fw = w["fw"]
    env = fw.unwrapped
    TM.set_member(env, mem)
    if env._impact_calib is not None and sv is not None:
        env._impact_calib = copy.deepcopy(env._impact_calib)
        env._impact_calib["causal_sv"].update(sv)
    env.fixed_qty_btc = float(qty)
    env._pin, env._pin_rng = (win["s0"], side), None
    steps, rec = [], {}
    orig = env.step

    def step(a, _o=orig):
        tb = env._ticks[env._tick_idx].ts
        n0 = len(env._episode_fills)
        r = _o(a)
        new = env._episode_fills[n0:]
        if new:
            steps.append((int(tb), [dict(x) for x in new]))
        off = env._tick_idx - env._episode_start
        if env._impact is not None and off % 10 == 0 and not (r[2] or r[3]):
            rec[off] = env._impact.impact_frac(int(env._ticks[env._tick_idx].ts))
        return r

    env.step = step
    band = env.target_ceiling_band
    try:
        if arm == "SWEEP":
            fw.reset(seed=win["seed"])
            while True:
                _, _, term, trunc, info = env.step(np.array([ORDER_TYPE_HOLD, 5, 0]))
                if term or trunc:
                    break
            isr = info["implementation_shortfall"]
        elif arm == "TWAP":
            env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
            res = run_episode(env, T._TagPol(TWAPPolicy(n_slices=10)), seed=win["seed"], horizon_ticks=H)
            isr = res["is_result"]
        else:
            ex = M.MEx(env, w["window"], **({"const": 4} if arm == "R4" else {}))
            fw.l3_model = ex
            try:
                fw.reset(seed=win["seed"])
                ex.reset()
                while True:
                    _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
                    if term or trunc:
                        break
            finally:
                fw.l3_model = w["base"]
            isr = info["implementation_shortfall"]
    finally:
        del env.step
        env.target_ceiling_band = band
    st = env._ticks[env._episode_start]
    assert int(st.ts) == int(ts_day[win["s0"]]) and env.side == side and env.qty_total == qty, "pin failed"
    assert len(env._ticks) - env._episode_start == H
    F = env._episode_fills
    o = {"is": float(isr.is_total_bps), "is_exec": float(isr.is_exec_bps), "fees": float(isr.fees_bps),
         "impact_adj": float(isr.impact_adj_bps), "fill_ratio": float(isr.fill_ratio),
         "q_m": sum(f["qty"] for f in F if f.get("is_maker")) / qty,
         "q_f": sum(f["qty"] for f in F if f.get("forced")) / qty,
         "q_beyond": sum(f["qty"] for f in F if f.get("beyond_depth")) / qty,
         "acct": {k: v / (env.arrival_price * qty) * 1e4 for k, v in env._impact_acct.items()}
         if env._impact is not None else {}}
    imp = env._impact
    if imp is not None:
        if mem != "E0":
            assert abs(imp.p.y - TM.MEMBERS[mem][0]["y"]) < 1e-15
        i_end = min(env._tick_idx, len(env._ticks) - 1)
        ts_end = int(env._ticks[i_end].ts)
        forced = [f for f in F if f.get("forced")]
        imp2 = copy.deepcopy(imp)                      # the env's state, plus the end sweep it did not enter
        if forced:
            imp2.on_fills(forced, ts_end)
        g_ts, g_v, g_in = [], [], []
        for k in range(10, H, 10):                     # every 1 s of the horizon: recorded, or after completion
            ts = int(env._ticks[env._episode_start + k].ts)
            done = k not in rec
            g_ts.append(ts)
            g_v.append(imp2.impact_frac(ts) if done else rec[k])
            g_in.append(done)
        post = [ts_end + 1000 * s_ for s_ in range(POST_STEP_S, POST_S + 1, POST_STEP_S)]
        p_v = [imp2.impact_frac(t) for t in post]
        if mem in CHECK_ENVS:
            ev = [(ts, [f for f in fl if not f.get("forced")]) for ts, fl in steps]
            if forced:
                ev.append((ts_end, forced))
            fv = _formula(imp, ev, g_ts + post, g_in + [True] * len(post))
            dmax = float(np.max(np.abs(np.asarray(g_v + p_v) - fv))) * 1e4
            if dmax > TOL_BP:
                raise AssertionError(f"I(t) check failed: {mem} {arm} H{H} {win['day']} {win['s0']} max {dmax} bp")
            o["check_max_bp"] = dmax
        o["completion_s"] = round((ts_end - int(st.ts)) / 1000.0, 1)
        o["I_post_bp"] = (np.asarray(p_v) * 1e4).astype(np.float32)
        if arm == "TWAP":
            o["I_exec_bp"] = (np.asarray(g_v) * 1e4).astype(np.float32)
    return o


def v1_causal_sv():
    """V1 sigma_D / V_D with the frozen T20 definition, as p2_score (A-3): history and evaluation days' p2_extract
    statistics, impact_state.causal_sv defaults, T20 rounding."""
    from src.envs import impact_state as IS
    bl = json.load(open(BLOCKS))["periods"]["V1"]["blocks"]
    days = sorted(d for b in bl for d in b["eval"])
    allday = sorted({b["history"] for b in bl} | set(days))
    ds = {}
    for d in allday:
        with open(f"/tmp/review_checks/a4/p2_V1/day_{d}.pkl", "rb") as fh:
            r = pickle.load(fh)
        assert r["set"] == "V1"
        ds[d] = (r["sigma_d"], r["v_d"])
    sv = {}
    for d in days:
        s, v, _ = IS.causal_sv(d, ds)
        sv[d] = (round(s, 8), round(v, 3))
    return sv


def run_window(args):
    set_name, win, sv_day = args
    from src.data.l2_numeric_format import read_day
    base = "data/raw_l2_bybit_numeric/BTCUSDT" if set_name == "FITA" else DIRS["V1"]["data_dir"]
    ts_day = np.asarray(read_day(f"{base}/l2-BTCUSDT-{win['day']}.npzst")["ts"], np.int64)
    sv = None if sv_day is None else {win["day"]: sv_day}
    t0 = time.time()
    rec = {"idx": win["idx"], "day": win["day"], "s0": win["s0"], "tercile": win["tercile"], "cells": {}}
    for mem in ENVS if (set_name == "V1" or win["idx"] < N_SMOKE) else ("E2",):
        for arm, H in SCHED:
            for qty in SIZES:
                for side in SIDES:
                    rec["cells"][f"{mem}|{arm}|{H}|{qty:g}|{side}"] = episode(set_name, win, mem, arm, H, side, qty,
                                                                            ts_day, sv)
    rec["secs"] = round(time.time() - t0, 1)
    return rec


def run(set_name, workers):
    od = OUTDIR.format(s=set_name)
    W = json.load(open(f"{od}/windows.json"))["windows"]
    sv = v1_causal_sv() if set_name == "V1" else None
    rd = f"{od}/runs.pkl.d"
    os.makedirs(rd, exist_ok=True)
    code = {p: md5(p) for p in CODE}
    done = set()
    for f in os.listdir(rd):
        if f.endswith(".tmp"):
            os.remove(f"{rd}/{f}")
            continue
        with open(f"{rd}/{f}", "rb") as fh:
            old = pickle.load(fh)["code_md5"]
        assert old == code, f"{f} was computed with other code: use a fresh folder"
        done.add(int(f.split(".")[0]))
    todo = [w for w in W if w["idx"] not in done]
    print("windows", len(W), "todo", len(todo), flush=True)
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(run_window, (set_name, w, None if sv is None else sv[w["day"]])): w for w in todo}
        for f in as_completed(futs):
            w = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001  (listed and raised after the good windows are saved)
                failed.append((w["idx"], w["day"], repr(e)[:300]))
                print("FAILED window", w["idx"], w["day"], repr(e)[:300], flush=True)
                continue
            r["code_md5"] = code
            with open(f"{rd}/{r['idx']}.pkl.tmp", "wb") as fh:
                pickle.dump(r, fh)
            os.replace(f"{rd}/{r['idx']}.pkl.tmp", f"{rd}/{r['idx']}.pkl")
            print("window", r["idx"], r["day"], r["secs"], "s", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} windows failed: {failed}")
    assert {p: md5(p) for p in CODE} == code, "the code changed during the run"


# ----------------------------------------------------------------------------------------------- analysis
def _cr1(x, g):
    """Mean, CR1 SE clustered by g, p (two-sided, t with G-1 df)."""
    from scipy import stats
    x, g = np.asarray(x, float), np.asarray(g)
    n = len(x)
    m = float(x.mean())
    labs = np.unique(g)
    G = len(labs)
    if G < 2:
        return m, float("nan"), float("nan")
    e = x - m
    s = np.array([e[g == lab].sum() for lab in labs])
    var = (G / (G - 1)) * float(np.sum(s ** 2)) / n ** 2
    se = math.sqrt(var)
    p = float(2 * stats.t.sf(abs(m) / se, G - 1)) if se > 0 else float("nan")
    return m, se, p


def _holm(p):
    p = np.asarray(p, float)
    p = np.where(np.isfinite(p), p, 1.0)
    o = np.argsort(p)
    out = np.empty(len(p))
    run_ = 0.0
    for r, i in enumerate(o):
        run_ = max(run_, min(1.0, (len(p) - r) * p[i]))
        out[i] = run_
    return out


def _r(x, k=4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def analyse(set_name, p2json=None):
    od = OUTDIR.format(s=set_name)
    recs = []
    nw = len(json.load(open(f"{od}/windows.json"))["windows"])
    for i in range(nw):                                     # a missing window raises
        with open(f"{od}/runs.pkl.d/{i}.pkl", "rb") as fh:
            recs.append(pickle.load(fh))
    code = recs[0]["code_md5"]
    assert all(r["code_md5"] == code for r in recs), "windows computed with different code"
    recs_sd = recs
    if set_name == "FITA":                                  # full grid: the smoke windows; SDs: all FIT-a windows
        assert nw == N_SD
        recs = recs[:N_SMOKE]
    days = np.array([r["day"] for r in recs])
    cells = [(sz, H) for sz in SIZES for H in (3000, 18000)]
    pair_keys = [(a, b, sz, H) for sz, H in cells for a, b in PAIRS]

    def isv(r, mem, arm, H, sz):
        Hs = 1 if arm == "SWEEP" else H
        return np.mean([r["cells"][f"{mem}|{arm}|{Hs}|{sz:g}|{sd}"]["is"] for sd in SIDES])

    res = {"set": set_name, "n_windows": len(recs), "n_days": int(len(set(days))), "rules": __doc__.split("usage:")[0],
           "code_md5": code,
           "code_changed_since_run": sorted(p for p in code if md5(p) != code[p]), "strategy_stats": {}, "pairs": {}, "did": {}}
    # (ii) strategy statistics
    for mem in ENVS:
        for arm, H in SCHED:
            for sz in SIZES:
                v = [r["cells"][f"{mem}|{arm}|{H}|{sz:g}|{sd}"] for r in recs for sd in SIDES]
                x = np.array([c["is"] for c in v])
                res["strategy_stats"][f"{mem}|{arm}|{H}|{sz:g}"] = {
                    "n": len(x), "mean_is": _r(x.mean()), "p10": _r(np.percentile(x, 10)),
                    "p50": _r(np.percentile(x, 50)), "p90": _r(np.percentile(x, 90)), "p99": _r(np.percentile(x, 99)),
                    "passive_share": _r(np.mean([c["q_m"] for c in v])),
                    "forced_share": _r(np.mean([c["q_f"] for c in v])),
                    "beyond_share": _r(np.mean([c["q_beyond"] for c in v]))}
    for mem in ENVS:
        for sz in SIZES:
            for H in (3000, 18000):
                ms = {a: res["strategy_stats"][f"{mem}|{a}|{1 if a == 'SWEEP' else H}|{sz:g}"]["mean_is"]
                      for a in ("SWEEP", "TWAP", "CONST3", "R4")}
                res["strategy_stats"][f"{mem}|ranking|{H}|{sz:g}"] = sorted(ms, key=lambda a: ms[a])
    # per-window pair differences (buy / sell mean)
    D = {mem: {k: np.array([isv(r, mem, k[0], k[3], k[2]) - isv(r, mem, k[1], k[3], k[2]) for r in recs])
               for k in pair_keys} for mem in ENVS}
    lab = lambda k: f"{k[0]}-{k[1]}|{k[3]}|{k[2]:g}"  # noqa: E731
    # 30-minute power rule (A-15): SDs in E2 per pair type, from this set's windows. Governing unit: the window (buy /
    # sell mean), the unit the rule's "SE above 0.25 bp with 300 windows" refers to; also per order.
    sdw, sdo = {}, {}
    for H in (3000, 18000):
        for a, b in PAIRS:
            df = np.array([[[r["cells"][f"E2|{a}|{1 if a == 'SWEEP' else H}|{sz:g}|{sd}"]["is"]
                             - r["cells"][f"E2|{b}|{H}|{sz:g}|{sd}"]["is"] for sd in SIDES] for sz in SIZES]
                           for r in recs_sd])               # windows x sizes x sides
            sdw[f"{a}-{b}|{H}"] = _r(math.sqrt(np.mean(np.var(df.mean(2), 0, ddof=1))))       # within size
            sdo[f"{a}-{b}|{H}"] = _r(np.std(df.ravel(), ddof=1))
    res["pair_sd_E2"] = {"window_mean_within_size": sdw, "per_order": sdo, "n_windows": len(recs_sd)}
    if set_name == "FITA":
        with open(SMOKE_SD, "w") as fh:
            json.dump({"source": f"d2_intervention.py analyse FITA: the first {N_SD} windows of D2's FIT-a draw (the first "
                                 f"{N_SMOKE} are the smoke windows), E2, sizes 5 / 20 / 50 BTC, both sides",
                       "windows": [[r["day"], int(r["s0"])] for r in recs_sd],
                       "rule": f"30-minute pair type descriptive if its SD > {SD30_MAX} bp (SE > {SE30_MAX} bp with 300 "
                               "windows)", "governing_unit": "window_mean_within_size",
                       "window_mean_within_size": sdw, "per_order": sdo}, fh, indent=1)
        rw, ro = sdw, sdo
    else:
        sm = json.load(open(SMOKE_SD))
        assert len(sm["windows"]) == N_SD and all(w[0] <= "2025-04-30" for w in sm["windows"]), "not the FIT-a file"
        rw, ro = sm["window_mean_within_size"], sm["per_order"]
        assert set(rw) == set(ro) == set(sdw)
        res["smoke_sd_md5"] = md5(SMOKE_SD)
    over = lambda v: sorted(k.split("|")[0] for k, x in v.items() if k.endswith("|18000") and x > SD30_MAX)  # noqa: E731
    desc_w, desc_o = over(rw), over(ro)
    res["rule_pair_sd_fit_a"] = {"window_mean_within_size": rw, "per_order": ro}
    res["descriptive_30min_pairs"] = {"governing_window_unit": desc_w, "per_order_reading": desc_o,
                                      "any_pair_reading": sorted(f"{a}-{b}" for a, b in PAIRS) if desc_w else []}
    sig = {}
    for mem in ENVS:
        st = [_cr1(D[mem][k], days) for k in pair_keys]
        hp = _holm([s[2] for s in st])
        res["pairs"][mem] = {lab(k): {"mean": _r(s[0]), "se": _r(s[1]), "p": _r(s[2], 6), "p_holm": _r(h, 6)}
                             for k, s, h in zip(pair_keys, st, hp)}
        sig[mem] = {k: (s[0], h < 0.05) for k, s, h in zip(pair_keys, st, hp)}
    # the rule's own precision target, checked on the realised standard errors (reported; changes no claim)
    res["realised_se30_above_0.25"] = {mem: sorted(lab(k) for k in pair_keys if k[3] == 18000
                                                  and not (res["pairs"][mem][lab(k)]["se"] or math.inf) <= SE30_MAX)
                                       for mem in ENVS}
    differs = {}
    for i, e1 in enumerate(ENVS):
        for e2 in ENVS[i + 1:]:
            st = [_cr1(D[e1][k] - D[e2][k], days) for k in pair_keys]
            hp = _holm([s[2] for s in st])
            res["did"][f"{e1}-{e2}"] = {lab(k): {"did": _r(s[0]), "se": _r(s[1]), "p_holm": _r(h, 6)}
                                        for k, s, h in zip(pair_keys, st, hp)}
            for k, s, h in zip(pair_keys, st, hp):
                opp = np.sign(sig[e1][k][0]) * np.sign(sig[e2][k][0]) < 0
                differs[(e1, e2, k)] = bool(opp and h < 0.05)
    d30 = lambda ds_: (lambda k: not (k[3] == 18000 and f"{k[0]}-{k[1]}" in ds_))  # noqa: E731
    READ = {nm: d30(v) for nm, v in (("", desc_w), ("_per_order_reading", desc_o),
                                     ("_any_pair_reading", res["descriptive_30min_pairs"]["any_pair_reading"]))}
    res["differs"] = [{"envs": [e1, e2], "pair": lab(k), **{"claim_allowed" + nm: ok(k) for nm, ok in READ.items()}}
                      for (e1, e2, k), v in differs.items() if v]
    for nm, ok in READ.items():
        res["decision_relevant" + nm] = sorted({lab(k) for (e1, e2, k), v in differs.items()
                                                if v and e1 == "E0" and e2 in ("E2", "E3") and ok(k)})
        res["robust" + nm] = sorted(lab(k) for k in pair_keys if len({np.sign(sig[m][k][0]) for m in ENVS}) == 1
                                    and sig["E2"][k][1] and ok(k))
    res["sensitive"] = sorted(lab(k) for k in pair_keys
                              if len({np.sign(sig[m][k][0]) for m in ("E2", "E3", "PW", "PS", "E2x033")}) > 1)
    # (i) TWAP I(t) by size and horizon, per environment (buy / sell and windows averaged)
    it = {}
    for mem in ENVS:
        if mem == "E0":
            continue
        for H in (3000, 18000):
            for sz in SIZES:
                ex = [r["cells"][f"{mem}|TWAP|{H}|{sz:g}|{sd}"]["I_exec_bp"] for r in recs for sd in SIDES]
                po = np.mean([r["cells"][f"{mem}|TWAP|{H}|{sz:g}|{sd}"]["I_post_bp"] for r in recs for sd in SIDES], 0)
                it[f"{mem}|{H}|{sz:g}"] = {"exec_1s": [_r(v) for v in np.mean(ex, 0)],
                                           "post_10s": [_r(v) for v in po]}
    res["twap_I_t"] = it
    if p2json:
        res["d1_bybit"] = json.load(open(p2json))["analyses"]["ALL"]["d1"]
    res["check_max_bp"] = _r(max(c.get("check_max_bp", 0.0) for r in recs for c in r["cells"].values()), 12)
    json.dump(res, open(f"{od}/d2_results.json", "w"), indent=1)
    print("wrote", f"{od}/d2_results.json", md5(f"{od}/d2_results.json"))
    print("descriptive 30-min pairs", res["descriptive_30min_pairs"], "pair SDs", res["pair_sd_E2"], "check_max_bp",
          res["check_max_bp"])


def main():
    import numpy
    assert numpy.__version__ == "1.26.4"
    mode, set_name = sys.argv[1], sys.argv[2]
    assert set_name in ("FITA", "V1")
    if mode == "windows":
        windows(set_name)
    elif mode == "run":
        run(set_name, int(sys.argv[3]))
    elif mode == "analyse":
        analyse(set_name, sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
