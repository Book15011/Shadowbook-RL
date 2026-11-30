"""T5 (docs/REVIEW_PLAN.md, "T5"): how good must a price signal be to beat the plain system?

!!! THIS SCRIPT READS THE FUTURE ON PURPOSE. !!!  The "oracle" signal is built from the real future mid
move plus noise, tuned to a chosen correlation rho. It answers "what signal quality would pay", never
"what pays". Tune days only. Nothing in src/ reads the future.

Signal at decision tick t for horizon h (seconds):
    m     = side * (mid(ts_t + h) / mid_t - 1) * 1e4        bps, > 0 = the price moves AGAINST us
    s     = rho * m / sigma_h + sqrt(1 - rho^2) * eps       eps ~ N(0, 1), seeded by (seed, t, h)
    m_hat = rho * sigma_h * s                               best linear forecast of m
sigma_h = std of signed h-moves on the episode's own day (10 s grid). The plan's train-day constant
(results/t5_sigma.json) made corr(s, m) far below rho on the calmer tune days (smoke check), so the
noise is scaled by the day instead. mid(ts) is read from the full day file, so horizons may run past
the episode end.

Rules on top of the plain system B (neutral L2 + scripted re-peg L3):
  All horizons are capped at the time left in the episode; rho = 0 is a noise-only placebo of the size of
  a rho = 0.5 forecast (both changed after the independent review, before any selection run).
  L3 family (h in {30, 60}), decided once per L2 window (50 ticks):
    take  if m_hat > theta: MARKET for what the schedule would trade over the next h seconds (the env's
          target ceiling still caps fills at target + 5% of the order, so takes are small by design)
    wait  if m_hat < -theta at a checkpoint top-up: skip it (stay passive)
    both  take and wait
  L2 family (h = 300): every L2 window, action [clip(1 + k * m_hat / sigma_300, 0.5, 2), 0.5]
Selection (seeds 8,300,000+): every variant, impact off; pick the lowest mean IS per (family, rho).
Evaluation (fresh seeds 8,400,000+): the selected variants vs B, impact off and I1.
Decision rule (impact off, evaluation seeds): rho* = smallest rho whose selected variant beats B by more
than 2 day-clustered SE. Placebo rho = 0 must not; rho = 1 must clearly.

usage:
  python -I t5_oracle.py smoke  <n> <workers> <out.json>
  python -I t5_oracle.py select <n> <workers> <out.json>
  python -I t5_oracle.py eval   <n> <workers> <select.json> <out.json>
"""
import datetime as dt
import json
import math
import os
import sys
import time

sys.path.insert(0, os.getcwd())
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

H, LB, WINDOW = 3000, 10, 50
TUNE_DAYS = ("2025-06-01", "2025-07-15")
SEED0 = {"smoke": 8_300_000, "select": 8_300_000, "eval": 8_400_000}
RHOS = (0.0, 0.15, 0.3, 0.5, 0.7, 1.0)
L3_H, L2_H = (30, 60), 300
RULES = ("take", "wait", "both")
THETAS = (1.75, 3.5, 5.25)
KS = (0.25, 0.5, 1.0)
SIGMA = {int(k): float(v) for k, v in json.load(open("results/t5_sigma.json"))["sigma_bps"].items()}
CALIB = "results/impact_calib.json"
PLACEBO_SCALE = 0.5      # rho = 0: m_hat = 0.5 * sigma * eps, the size of a rho = 0.5 forecast, pure noise
_W, _A = {}, {}


# ---- the oracle -----------------------------------------------------------------------------
class Oracle:
    """Future mid lookups for the current episode (full day file) and the noisy signal."""

    def __init__(self, env, seed):
        from src.envs.lob_execution_env import _extract_date
        self.env, self.seed = env, seed
        ts0 = env._ticks[env._episode_start].ts
        date = dt.datetime.fromtimestamp(ts0 / 1000, dt.timezone.utc).date().isoformat()
        path = next(p for p in env._files if _extract_date(p) == date)
        day = env._load_day_numeric(path)
        self.day_ts = np.asarray(day["ts"], dtype=np.int64)
        self.day_mid = np.asarray(day["mid_price"], dtype=float)
        j0 = int(np.searchsorted(self.day_ts, ts0))
        assert j0 < len(self.day_ts) and self.day_ts[j0] == ts0, "oracle day file does not hold the episode"
        self.t_end_ms = env._ticks[min(env._episode_start + env.horizon_ticks, len(env._ticks) - 1)].ts
        # sigma_h of THIS day (10 s grid): scaling the noise by the day's own volatility keeps
        # corr(s, m) = rho on calm and busy days alike (a train-day constant does not: tune days are
        # calmer, which the smoke check caught). The oracle may use the day; nothing deployable does.
        cache = _W.setdefault("day_sigma", {})
        if date not in cache:
            ts, lm = self.day_ts, np.log(self.day_mid)
            g = np.arange((ts[0] // 10_000 + 1) * 10_000, ts[-1] - 300_000, 10_000)
            i0 = np.searchsorted(ts, g, side="right") - 1
            cache[date] = {h: float(np.std((lm[np.searchsorted(ts, g + h * 1000, side="right") - 1] - lm[i0]) * 1e4))
                           for h in (30, 60, 300)}
        self.sigma = cache[date]
        self.log = []

    def move(self, h_ms):
        e = self.env
        tk = e._ticks[e._tick_idx]
        j = int(np.searchsorted(self.day_ts, tk.ts + h_ms, side="right")) - 1
        j = min(max(j, 0), len(self.day_mid) - 1)
        return e.side * (self.day_mid[j] / tk.mid_price - 1.0) * 1e4

    def forecast(self, h, rho):
        """m_hat for the move over min(h, time left in the episode): moves after the order is done
        do not matter (review). sigma scales with sqrt(horizon) for a shortened horizon.
        rho = 0 is a real placebo: a noise-only forecast of the same size as a rho = 0.5 forecast
        (with m_hat = rho * sigma * s it would be exactly 0 and never act -- review)."""
        e = self.env
        tk = e._ticks[e._tick_idx]
        t = e._tick_idx - e._episode_start
        h_ms = max(100.0, min(h * 1000.0, float(self.t_end_ms - tk.ts)))
        m = self.move(h_ms)
        eps = np.random.default_rng([self.seed, t, h]).standard_normal()
        sig = self.sigma[h] * math.sqrt(h_ms / (h * 1000.0))
        s = rho * m / sig + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps
        self.log.append((h, rho, m, s))
        return rho * sig * s if rho > 0 else PLACEBO_SCALE * sig * eps


def make_oracle_executor(env, seed, rule, h, rho, theta):
    from src.agents.scripted_l3 import (
        MIN_TOPUP_FRAC_OF_ORDER, ORDER_TYPE_CANCEL_REPLACE, ORDER_TYPE_HOLD, ORDER_TYPE_MARKET,
        RepegExecutor, TOUCH_IDX, _size_idx,
    )

    class OracleRepegExecutor(RepegExecutor):
        def reset(self):
            super().reset()
            self.n_take = self.n_skip = 0
            self.oracle = None

        def act(self):
            e = self.env
            if self.oracle is None:
                self.oracle = Oracle(e, seed)
            t = e._tick_idx - e._episode_start
            a = super().act()
            base_was_repeg = int(a[0]) == ORDER_TYPE_CANCEL_REPLACE
            if rule == "none" or e.qty_remaining <= 1e-9 or (t + 1) >= e.horizon_ticks:
                return a
            c = self._c()
            is_cp = (t + 1) % c == 0
            if rule in ("wait", "both") and is_cp and int(a[0]) == ORDER_TYPE_MARKET:
                if self.oracle.forecast(h, rho) < -theta:
                    self.n_topup -= 1
                    self.n_skip += 1
                    return np.array([ORDER_TYPE_HOLD, TOUCH_IDX, 0])
                return a
            if rule in ("take", "both") and t % self.window == 0 and not is_cp:
                if self.oracle.forecast(h, rho) > theta:
                    # take now what the schedule would trade over the signal's horizon (the env's
                    # target ceiling still caps it at target + 5% of the order). No top-up materiality
                    # test: it made takes almost never fire (review).
                    q, rem = e.qty_total, e.qty_remaining
                    ahead = min(e.horizon_ticks, t + int(round(h / e.tick_interval_s)))
                    short = self._projected(t, ahead) * q - (q - rem)
                    if short >= MIN_TOPUP_FRAC_OF_ORDER * q:
                        self.n_take += 1
                        if base_was_repeg:
                            self.n_repeg -= 1
                        return np.array([ORDER_TYPE_MARKET, TOUCH_IDX, _size_idx(min(1.0, short / rem))])
            return a

    return OracleRepegExecutor(env, window=WINDOW)


# ---- episodes -------------------------------------------------------------------------------
def _setup():
    if _W:
        return _W
    from src.envs.env_config import load_env_config
    from src.envs.market_impact import parse_impact
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config("configs/system_v1.yaml")
    fw = make_system_env(cfg, TUNE_DAYS, H, LB, None, cache_days=1)
    c = json.load(open(CALIB))
    i1 = parse_impact({"y": float(c["Y_main"]), "count": "all", "depletion_half_life_s": float(c["tau_r_s"])})
    _W.update(fw=fw, base_ex=fw.l3_model, i1=i1)
    return _W


def variants(mode, selected=None):
    if mode == "eval":
        return ["B"] + sorted(set(selected.values()))
    out = ["B"]
    if mode == "smoke":
        out.append("L3_none")
    for h in L3_H:
        for rho in RHOS:
            for rule in RULES:
                for th in THETAS:
                    out.append(f"L3_h{h}_r{rho}_{rule}_t{th}")
    for rho in RHOS:
        for k in KS:
            out.append(f"L2_r{rho}_k{k}")
    return out


def run_episode(name, seed, impact):
    w = _setup()
    fw, env = w["fw"], w["fw"].unwrapped
    env.impact_params = w["i1"] if impact else None
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    pacing = None
    if name.startswith("L3_"):
        if name == "L3_none":
            ex = make_oracle_executor(env, seed, "none", 30, 0.0, 0.0)
        else:
            _, hs, rs, rule, ts = name.split("_")
            ex = make_oracle_executor(env, seed, rule, int(hs[1:]), float(rs[1:]), float(ts[1:]))
    else:
        ex = w["base_ex"]
        if name.startswith("L2_"):
            _, rs, ks = name.split("_")
            pacing = (float(rs[1:]), float(ks[1:]))
    fw.l3_model = ex
    fw.reset(seed=seed)
    ex.reset()
    oracle = Oracle(env, seed) if pacing else None
    while True:
        if pacing:
            m_hat = oracle.forecast(L2_H, pacing[0])
            act = np.array([float(np.clip(1.0 + pacing[1] * m_hat / oracle.sigma[L2_H], 0.5, 2.0)), 0.5],
                           dtype=np.float32)
        else:
            act = np.array([1.0, 0.5], dtype=np.float32)
        _, _, term, trunc, info = fw.step(act)
        if term or trunc:
            break
    fw.l3_model = w["base_ex"]
    log = (oracle.log if oracle else getattr(ex, "oracle", None).log if getattr(ex, "oracle", None) else [])
    q = env.qty_total
    maker = sum(f["qty"] for f in env._episode_fills if f.get("is_maker")) / q
    return {"is": float(info["implementation_shortfall"].is_total_bps), "maker": maker,
            "take": getattr(ex, "n_take", 0), "skip": getattr(ex, "n_skip", 0)}, log


def run_seed(seed):
    w = _setup()
    env = w["fw"].unwrapped
    out = {"seed": seed, "res": {}}
    logs = []
    for impact in _A["impacts"]:
        for name in _A["variants"]:
            r, log = run_episode(name, seed, impact)
            out["res"][f"{name}|{'I1' if impact else 'off'}"] = r
            if _A["mode"] == "smoke" and impact is False:
                logs.extend(log)
    out["day"] = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
    if _A["mode"] == "smoke":
        out["logs"] = logs
    return out


def cluster_se(x, days, n=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: x[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n)]))


def family(name):
    return "L3" if name.startswith("L3_") else "L2"


def rho_of(name):
    return float(name.split("_")[2 if name.startswith("L3_") else 1][1:])


def main():
    mode, n, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    selected = None
    if mode == "eval":
        selected = json.load(open(sys.argv[4]))["selected"]
    out = sys.argv[-1]
    _A.update(mode=mode, variants=variants(mode, selected), impacts=(False, True) if mode == "eval" else (False,))
    t0 = time.time()
    seeds = [SEED0[mode] + i for i in range(n)]
    with mp.get_context("fork").Pool(workers, maxtasksperchild=10) as pool:
        rows = pool.map(run_seed, seeds, chunksize=1)
    days = np.array([r["day"] for r in rows])
    res = {"mode": mode, "n": n, "sigma": SIGMA, "variants": _A["variants"]}
    print(f"[{mode}] n={n} on {len(set(days))} tune days, {len(_A['variants'])} variants, {time.time() - t0:.0f} s")
    if mode == "smoke":
        b = np.array([r["res"]["B|off"]["is"] for r in rows])
        nn = np.array([r["res"]["L3_none|off"]["is"] for r in rows])
        print(f"  identity: rule-off oracle executor vs B, max |diff| = {np.abs(b - nn).max():.2e}")
        logs = [x for r in rows for x in r["logs"]]
        for h in (30, 60, 300):
            for rho in RHOS:
                pts = np.array([(m, s) for hh, rr, m, s in logs if hh == h and rr == rho])
                if len(pts) > 30:
                    c = np.corrcoef(pts[:, 0], pts[:, 1])[0, 1]
                    print(f"  corr(s, m) h={h}s rho={rho}: {c:+.3f} (n={len(pts)}, sd(m)={pts[:, 0].std():.2f})")
        for r in rows:
            r.pop("logs", None)
    for impact in (("off", "I1") if mode == "eval" else ("off",)):
        b = np.array([r["res"][f"B|{impact}"]["is"] for r in rows])
        stats = {}
        for name in _A["variants"][1:]:
            x = np.array([r["res"][f"{name}|{impact}"]["is"] for r in rows]) - b
            stats[name] = {"mean": float(x.mean()), "se": cluster_se(x, days),
                           "take": float(np.mean([r["res"][f"{name}|{impact}"]["take"] for r in rows])),
                           "skip": float(np.mean([r["res"][f"{name}|{impact}"]["skip"] for r in rows]))}
        res[f"stats_{impact}"] = stats
        print(f"  impact {impact}: B mean IS {b.mean():.3f}")
        if mode in ("select", "eval"):
            for fam in ("L3", "L2"):
                for rho in RHOS:
                    cands = {k: v for k, v in stats.items() if family(k) == fam and rho_of(k) == rho}
                    if not cands:
                        continue
                    best = min(cands, key=lambda k: cands[k]["mean"])
                    v = cands[best]
                    print(f"    {fam} rho={rho:<4} best {best:<26} {v['mean']:+.3f} (day SE {v['se']:.3f}, "
                          f"{v['mean'] / v['se'] if v['se'] else 0:+.1f} SE) take {v['take']:.1f} skip {v['skip']:.1f}")
    if mode == "select":
        stats = res["stats_off"]
        res["selected"] = {}
        for fam in ("L3", "L2"):
            for rho in RHOS:
                cands = {k: v for k, v in stats.items() if family(k) == fam and rho_of(k) == rho}
                res["selected"][f"{fam}|{rho}"] = min(cands, key=lambda k: cands[k]["mean"])
    if mode == "eval":
        st = res["stats_off"]
        for fam in ("L3", "L2"):
            star = next((rho for rho in RHOS if rho > 0 and st[selected[f"{fam}|{rho}"]]["mean"]
                         < -2 * st[selected[f"{fam}|{rho}"]]["se"]), None)
            plc = st[selected[f"{fam}|0.0"]]
            z = plc["mean"] / plc["se"] if plc["se"] > 0 else 0.0
            print(f"  DECISION {fam}: rho* = {star}; placebo (rho 0) {plc['mean']:+.3f} ({z:+.1f} SE)")
            res[f"placebo_{fam}"] = {"mean": plc["mean"], "se": plc["se"], "z": z}
            res[f"rho_star_{fam}"] = star
    res["rows"] = rows
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
