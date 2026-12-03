"""T8 stage 1b: do the passive edges survive realistic fills of crossed resting orders? (REVIEW_LOG R-023;
docs/REVIEW_PLAN.md "T8"). Everything below is fixed BEFORE the run (committed with this file).

cross_fill (src/envs/lob_execution_env.py): off = the original tape model (a resting order the historical
market crosses keeps resting until a printed trade reaches it, and escapes if the price comes back);
depth = the crossing liquidity trades with the orders at our price (queue ahead first, then us): the opposite
visible size at or through our price (counted once per crossing; liquidity standing when the order was placed
is not counted; the count restarts when the book uncrosses) plus opposite-side taker trades that printed at
or through our price (MAIN, realistic); full = on any new crossing, the order fills its whole remainder at
once (a stress setting for passive fills -- it bounds how aggressively crossed orders fill, not IS itself).

RE-TEST: tune days 2025-06-01 .. 07-15, fresh seeds 8,970,000+, n = 1000, configs/system_v1.yaml env.
  Settings: cross_fill {off, depth, full} x impact {off, I1} x latency {0, 1 tick = 100 ms}, all arms alike.
  Arms: TWAP = TWAPPolicy(10) (the README baseline); A = same-schedule TWAP (naive executor, never re-pegs);
  B = the system (re-peg executor); W20 = B + wait 20 s at a material checkpoint; PPO / ESC = the T7 learners
  (results/t7_ppo.json / t7_es.json selected policies, results/t7_norm.json statistics), evaluated only.
  PRE-REGISTERED READING (cross_fill depth, impact off, latency 0):
    "the headline edge survives"  iff  B - TWAP < 0 by more than 2 day-clustered SE;
    "W20 survives"                iff  W20 - B < 0 by more than 2 SE.
  Everything else (A, PPO, ESC, I1, 100 ms, full) is reported as robustness / bounds, with worst episode and
  99th percentile of (arm - B).
  GATE 1: if the headline edge does not survive, stop and discuss before any further T8 stage.
IDENTITY (before the run): with cross_fill off, B and TWAP reproduce results/latency_tune300.json (L0) on 10
  seeds, and W20 / PPO / ESC reproduce results/t7_tune.json (impact off and I1) on 5 seeds, exactly.
DIAG: the crossed-order diagnostic (FIT-b days, seeds 9,850,000+, n 200, B and W20): share of ticks crossed,
  crossing spells and how they end, under off and depth (report only).

usage: python -I benchmarks/t8_crossfill.py identity
       python -I benchmarks/t8_crossfill.py diag <workers>
       python -I benchmarks/t8_crossfill.py run <workers>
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

H, LB = 3000, 10
CFG = "configs/system_v1.yaml"
TUNE_DAYS = ("2025-06-01", "2025-07-15")
FITB_DAYS = ("2025-05-01", "2025-05-31")
SEED0, N = 8_970_000, 1000
DIAG_SEED0, DIAG_N = 9_850_000, 200
CROSS = ("off", "depth", "full")
IMPACTS = ("off", "I1")
LATENCY = (0, 1)
ARMS = ("TWAP", "A", "B", "W20", "PPO", "ESC")
OUT = "results/t8_crossfill_tune.json"
OUT_DIAG = "results/t8_crossfill_diag.json"
_W = {}


def _setup(days):
    if days in _W:
        return _W[days]
    from src.agents.event_executor import LinearEventPolicy  # noqa: F401
    from src.agents.scripted_l3 import NaiveScheduleExecutor, RepegExecutor
    from src.data.split import load_split
    from src.envs.env_config import load_env_config, window_ticks
    from src.train.train_l2_system import make_system_env
    from impact_bench import configs
    cfg = load_env_config(CFG)
    assert "cross_fill" not in cfg["env"] and int(cfg.get("l3_topup_wait_ticks", 0)) == 0
    fw = make_system_env(cfg, days, H, LB, None, cache_days=1)
    env = fw.unwrapped
    assert env.trade_tape_dir is not None and not env.reward_weights.subtract_twap_baseline, \
        "cross_fill needs the tape model and no TWAP shadow; switching the attribute would silently do nothing"
    win = window_ticks(cfg)
    train = {d.isoformat() for d in load_split("train")}
    nz = json.load(open("results/t7_norm.json"))
    th = {"PPO": json.load(open("results/t7_ppo.json"))["selected"]["theta"],
          "ESC": json.load(open("results/t7_es.json"))["selected"]["theta"]}
    _W[days] = dict(fw=fw, env=env, B=fw.l3_model, A=NaiveScheduleExecutor(env, window=win),
                    W20=RepegExecutor(env, window=win, topup_wait_ticks=200), win=win, I1=configs()["I1"],
                    mu=np.array(nz["mu"]), sd=np.array(nz["sd"]), theta=th,
                    allowed={d for d in train if days[0] <= d <= days[1]})
    return _W[days]


def _executor(w, arm):
    if arm in ("A", "B", "W20"):
        return w[arm]
    from src.agents.event_executor import EventPolicyExecutor, LinearEventPolicy
    pol = LinearEventPolicy(np.asarray(w["theta"][arm]), True, w["mu"], w["sd"])
    return EventPolicyExecutor(w["env"], pol, window=w["win"])


def _episode(w, arm, seed):
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    fw, env = w["fw"], w["env"]
    if arm == "TWAP":
        env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
        is_bps = float(run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=H)["is_result"].is_total_bps)
        ex = None
    else:
        ex = _executor(w, arm)
        fw.l3_model = ex
        try:
            fw.reset(seed=seed)
            ex.reset()
            while True:
                _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
                if term or trunc:
                    break
        finally:
            fw.l3_model = w["B"]
        is_bps = float(info["implementation_shortfall"].is_total_bps)
    q = env.qty_total
    f = env._episode_fills
    return {"is": is_bps, "maker": float(sum(x["qty"] for x in f if x.get("is_maker")) / q),
            "forced": float(sum(x["qty"] for x in f if x.get("forced")) / q)}


def _set(w, cross, imp, lat):
    from src.envs.market_impact import parse_impact
    env = w["env"]
    env.cross_fill = cross
    env.impact_params = parse_impact(w["I1"] if imp == "I1" else None)
    env.latency_ticks = lat


def run_seed(seed):
    w = _setup(TUNE_DAYS)
    env = w["env"]
    out = {"seed": seed}
    try:
        for cross in CROSS:
            for imp in IMPACTS:
                for lat in LATENCY:
                    _set(w, cross, imp, lat)
                    out[f"{cross}|{imp}|{lat}"] = {arm: _episode(w, arm, seed) for arm in ARMS}
                    if "day" not in out:
                        out["day"] = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000,
                                                               dt.timezone.utc).date().isoformat()
                        assert out["day"] in w["allowed"], out["day"]
    finally:
        _set(w, "off", "off", 0)
    return out


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    days = np.asarray(days)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def identity():
    w = _setup(TUNE_DAYS)
    rec = {r["seed"]: r for r in json.load(open("results/latency_tune300.json"))["rows"]}
    t7 = json.load(open("results/t7_tune.json"))
    names = t7["names"]
    t7r = {r["seed"]: r for r in t7["rows"]}
    mism = 0
    for seed in range(8_200_000, 8_200_010):
        _set(w, "off", "off", 0)
        for arm, k in (("B", "B"), ("TWAP", "A")):
            got = _episode(w, arm, seed)["is"]
            mism += abs(got - rec[seed]["L0"][k]["is"]) > 1e-9
    for seed in range(8_800_000, 8_800_005):
        for imp in IMPACTS:
            _set(w, "off", imp, 0)
            for arm in ("W20", "PPO", "ESC", "B"):
                got = _episode(w, arm, seed)["is"]
                ref = t7r[seed][imp][names.index(arm)]["is"]
                mism += abs(got - ref) > 1e-9
    _set(w, "off", "off", 0)
    print(f"identity: {mism} mismatches (10 latency_tune300 seeds x B/TWAP; 5 t7_tune seeds x 2 impacts x 4 arms)")
    assert mism == 0
    print("identity OK")


def run(workers):
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists: run once")
    t0 = time.time()
    os.makedirs("/tmp/review_checks", exist_ok=True)
    rows = []
    with open("/tmp/review_checks/t8_crossfill_rows.jsonl", "w") as fl, \
            mp.get_context("fork").Pool(workers, maxtasksperchild=10) as pool:
        for r in pool.imap_unordered(run_seed, [SEED0 + i for i in range(N)], chunksize=1):
            fl.write(json.dumps(r) + "\n")                  # streamed: a late crash loses nothing
            fl.flush()
            rows.append(r)
    rows.sort(key=lambda r: r["seed"])
    days = [r["day"] for r in rows]
    summ = {}
    for cross in CROSS:
        for imp in IMPACTS:
            for lat in LATENCY:
                k = f"{cross}|{imp}|{lat}"
                g = lambda arm, f="is": np.array([r[k][arm][f] for r in rows])  # noqa: E731
                line = {}
                for arm in ARMS:
                    x = g(arm)
                    e = {"is": float(x.mean()), "maker": float(g(arm, "maker").mean()), "forced": float(g(arm, "forced").mean())}
                    for ref in ("TWAP", "B", "W20"):
                        if arm != ref:
                            d = x - g(ref)
                            e[f"d_{ref}"], e[f"se_{ref}"] = float(d.mean()), _cluster_se(d, days)
                    if arm != "B":
                        d = x - g("B")
                        e["worst_vs_B"], e["p99_vs_B"] = float(d.max()), float(np.quantile(d, 0.99))
                    line[arm] = e
                summ[k] = line
                z = lambda d, se: d / max(se, 1e-12)  # noqa: E731
                print(f"[{k}] " + "  ".join(f"{a} {line[a]['is']:.3f}" for a in ARMS)
                      + f" | B-TWAP {line['B']['d_TWAP']:+.3f} ({z(line['B']['d_TWAP'], line['B']['se_TWAP']):+.1f} SE)"
                      + f" W20-B {line['W20']['d_B']:+.3f} ({z(line['W20']['d_B'], line['W20']['se_B']):+.1f} SE)"
                      + f" maker B {line['B']['maker']:.2f} TWAP {line['TWAP']['maker']:.2f}", flush=True)
    m = summ["depth|off|0"]
    dec = {"headline_edge_survives": bool(m["B"]["d_TWAP"] < -2 * m["B"]["se_TWAP"]),
           "W20_survives": bool(m["W20"]["d_B"] < -2 * m["W20"]["se_B"]),
           "B_minus_TWAP": m["B"]["d_TWAP"], "se": m["B"]["se_TWAP"],
           "W20_minus_B": m["W20"]["d_B"], "se_W20": m["W20"]["se_B"]}
    with open(OUT + ".tmp", "w") as fo:
        json.dump({"summary": summ, "decision": dec, "n": len(rows), "days": len(set(days)),
                   "seconds": time.time() - t0}, fo)
    os.replace(OUT + ".tmp", OUT)
    print("  DECISION:", json.dumps(dec))
    print("done in", round(time.time() - t0), "s")


# ---------------------------------------------------------------------------------------------
# crossed-order diagnostic (report only)
# ---------------------------------------------------------------------------------------------
def diag_seed(seed):
    from src.agents.scripted_l3 import RepegExecutor

    class Probe(RepegExecutor):
        def reset(self):
            super().reset()
            self.ticks = self.cross_ticks = 0
            self.spells, self._sp, self._nf = [], None, 0

        def act(self):
            e = self.env.unwrapped
            fills = e._episode_fills
            new_maker = sum(x["qty"] for x in fills[self._nf:] if x.get("is_maker"))
            self._nf = len(fills)
            tk = e._ticks[e._tick_idx]
            crossed = e._resting is not None and e._resting_price is not None and (
                (e.side == 1 and e._resting_price >= tk.best_ask - 1e-9)
                or (e.side == -1 and e._resting_price <= tk.best_bid + 1e-9))
            self.ticks += 1
            if self._sp is not None:
                self._sp[2] += new_maker
            if crossed:
                self.cross_ticks += 1
                if self._sp is None:
                    self._sp = [0, 0, 0.0]
                self._sp[1] += 1
            elif self._sp is not None:
                self._sp[0] = 1 if e._resting is None else 2          # 1 filled, 2 escaped (still resting)
                self.spells.append(self._sp)
                self._sp = None
            return super().act()

    w = _setup(FITB_DAYS)
    env = w["env"]
    out = {"seed": seed}
    for cross in ("off", "depth"):
        _set(w, cross, "off", 0)
        for name, wait in (("B", 0), ("W20", 200)):
            ex = Probe(env, window=w["win"], topup_wait_ticks=wait)
            fw = w["fw"]
            fw.l3_model = ex
            try:
                fw.reset(seed=seed)
                ex.reset()
                while True:
                    _, _, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
                    if term or trunc:
                        break
            finally:
                fw.l3_model = w["B"]
            if ex._sp is not None:                                    # a spell still open at the end
                ex._sp[0] = 3
                ex.spells.append(ex._sp)
            out[f"{cross}|{name}"] = {"is": float(info["implementation_shortfall"].is_total_bps),
                                      "cross_share": ex.cross_ticks / max(ex.ticks, 1),
                                      "spells": len(ex.spells), "escaped": sum(s[0] == 2 for s in ex.spells),
                                      "spell_ticks": [s[1] for s in ex.spells]}
    _set(w, "off", "off", 0)
    return out


def diag(workers):
    with mp.get_context("fork").Pool(workers, maxtasksperchild=10) as pool:
        rows = pool.map(diag_seed, [DIAG_SEED0 + i for i in range(DIAG_N)], chunksize=1)
    rep = {}
    for k in ("off|B", "off|W20", "depth|B", "depth|W20"):
        st = [t for r in rows for t in r[k]["spell_ticks"]]
        rep[k] = {"is": float(np.mean([r[k]["is"] for r in rows])),
                  "share_of_ticks_crossed": float(np.mean([r[k]["cross_share"] for r in rows])),
                  "spells_per_order": float(np.mean([r[k]["spells"] for r in rows])),
                  "escaped_share_of_spells": float(sum(r[k]["escaped"] for r in rows) / max(1, sum(r[k]["spells"] for r in rows))),
                  "spell_ticks_median_p90": [float(np.median(st)), float(np.quantile(st, 0.9))] if st else None}
    with open(OUT_DIAG, "w") as fo:
        json.dump(rep, fo, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "identity":
        identity()
    elif mode == "diag":
        diag(int(sys.argv[2]))
    elif mode == "run":
        run(int(sys.argv[2]))
