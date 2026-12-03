"""T7: a last, fair attempt at learning on top of the scripted system (docs/REVIEW_PLAN.md, "T7").
Everything below is fixed BEFORE any learner runs (committed with this file).

SYSTEM. configs/system_v1.yaml (neutral L2 + re-peg L3 = B, the official system), H = 3000 (5 min). W20 is
NOT the default: its pre-registered latency check failed (results/t7_w20_latency_tune.json; one thin-market
episode in 300 cost W20 +35..+40 bps), so the baseline for every claim is B and W20 is a reported arm (user's
decision, 2026-12-01, before any T7 learner ran). The learned part is an
EventPolicyExecutor (src/agents/event_executor.py): the re-peg executor, with three decisions handed to a
policy -- chase (stranded: re-peg now / hold 1, 3, 10 s), catchup (material checkpoint shortfall: cross now /
wait 10, 20, 40, 60 s) and deadline (still short when a wait ends: cross / wait 10 s more, once). B = the
constant policy (re-peg now, cross now, -); W20 = (re-peg now, wait 20 s, cross). Policy class for every
learner: per event, a linear softmax on 19 causal features (src/agents/exec_features.py), normalised with
FIT-a statistics and clipped to +-5. The context features include time left, shortfall size and our size vs
the level, i.e. what a learner needs to avoid W20's rare tail.

DAYS / SEEDS (train split only until tune; tune and val each run once; the test split is never read):
  FIT-a = 2025-02-01 .. 04-30 (training), FIT-b = 2025-05-01 .. 05-31 (selection), tune = 06-01 .. 07-15.
  norm 9,390,000+ (n 300) | grid 9,400,000+ (n 300) | ES 9,410,000 + 200*gen + i | FIT-b 9,500,000+ (n 500)
  | PPO 9,600,000 + 1000*update + i | tune 8,800,000+ (n 500) | val 5,700,000+ (n 500, fresh episodes).

STAGES
  identity  EventPolicyExecutor with the B constant policy reproduces the system_v1 executor, and with the W20
            constant policy the W20 executor (RepegExecutor topup_wait_ticks 200), exactly, with and without
            context weights (10 FIT-a seeds x impact off / I1); real-data feature causality.
  norm      W20 rollouts on FIT-a (so that deadline events occur): per-feature mean / sd over all decision events
            (sd floor 1e-6) and up to 3000 recorded raw feature vectors per event type (the placebo's pool).
  grid      CONST, the best constant rule, by exhaustive search: all 36 distinct constant policies (4 chase x
            5 catchup x 2 deadline, where the deadline choice only exists when the catch-up waits) on the same
            300 FIT-a seeds, paired with B; the 5 best FIT-a means are re-scored on FIT-b (n 500) and the lowest
            FIT-b mean is CONST (B and W20 are both among the 36).
  es        ES-ctx: OpenAI-style evolution strategy over all 220 parameters, started at CONST (margin 1, W = 0).
            Antithetic, population 24 (12 pairs), 200 common FIT-a seeds per generation, fitness = -(IS - IS_CONST)
            on the same seed, centred-rank utilities (ties share their average rank), Adam lr 0.03, sigma 0.15,
            weight decay 0.005 on W,
            40 generations. Every 5 generations the greedy centre is scored on FIT-b (n 500, paired with CONST);
            the selected ES-ctx is the checkpoint with the lowest FIT-b mean.
  ppo       PPO-ctx: clipped policy gradient on the same policy class (own implementation: SB3 cannot host
            event-level decisions inside the tick loop), started at CONST (margin 1). Each update: 1000 FIT-a
            episodes, sampled actions (per-episode seeded RNG); every decision of an episode gets the episode's
            paired advantage -(IS - IS_CONST) (no discount; standardised per batch); 4 epochs, minibatch 4096,
            clip 0.2, Adam lr 0.01 (state kept across updates), entropy 0.003; 100 updates. Every 10 updates the greedy policy is scored on
            FIT-b (n 500, paired with CONST); the selected PPO-ctx is the checkpoint with the lowest FIT-b mean.
  tune      ONCE (n 500; impact off and I1). Arms: B, W20 (report only), CONST, ES-ctx, PPO-ctx, and placebos
            (per-episode seeded; feature vectors drawn from the FIT-a pool of the same event type, recorded under
            W20, so they are realistic but unrelated to the current episode):
              PLC_ESC / PLC_PPO = that learner with ALL 19 features replaced (same weights, context link cut);
              PLC_MKT = the context learner with the lower FIT-b mean with only the 12 MARKET features replaced
                        (its own order state -- shortfall, time left, queue position, cover -- kept). Report only.
            Claim A ("learning beats the scripted system"): arm - B < -2 day-clustered SE (off), I1 same sign.
            Claim B ("the learned policy uses the order's context"): context arm - CONST < -2 SE (off), I1 same
            sign, and its own placebo (PLC_ESC / PLC_PPO) - CONST is not < -2 SE (off).
            Reported, no pass rule: learner - PLC_MKT ("does market state add to the order's own state?"); the
            worst episode and the 99th percentile of (arm - B), so a rare tail like W20's is visible.
            Eligible: CONST if A; a context arm if A and B. Winner = the eligible arm with the lowest tune mean
            (off). Nothing eligible -> no val run.
  val       ONCE, only with a winner (n 500, fresh seeds 5,700,000+; impact off and I1): B, W20 (report only),
            the winner, and CONST if the winner is a context arm. Claim A on val: winner - B < -2 SE (off). For a
            context winner, claim B on val: winner - CONST < -2 SE (off).

usage: python -I benchmarks/t7_learn.py identity
       python -I benchmarks/t7_learn.py {norm|grid|es|ppo|tune|val} <workers>
"""
import datetime as dt
import itertools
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

from src.agents.event_executor import (  # noqa: E402
    ACTIONS, EVENTS, W20_ACTION, EventPolicyExecutor, LinearEventPolicy, constant_theta, n_params,
)
from src.agents.exec_features import FEATS, STATE_FEATS, features  # noqa: E402

CFG = "configs/system_v1.yaml"
B_ACTION = {"chase": 0, "catchup": 0, "deadline": 0}
MARKET_MASK = np.array([k not in STATE_FEATS and k != "time_left" for k in FEATS])   # 12 market features
H, LB = 3000, 10
DAYS = {"fita": ("2025-02-01", "2025-04-30"), "fitb": ("2025-05-01", "2025-05-31"),
        "tune": ("2025-06-01", "2025-07-15")}
SEED = {"norm": 9_390_000, "grid": 9_400_000, "es": 9_410_000, "fitb": 9_500_000, "ppo": 9_600_000,
        "tune": 8_800_000, "val": 5_700_000}
N = {"norm": 300, "grid": 300, "fitb": 500, "tune": 500, "val": 500}
GRID_TOP = 5
MARGIN = 1.0
ES = dict(pairs=12, n=200, gens=40, sigma=0.15, lr=0.03, wd=0.005, every=5)
PPO = dict(batch=1000, updates=100, epochs=4, minibatch=4096, clip=0.2, lr=0.01, ent=0.003, every=10)
POOL_MAX = 3000
OUT = {k: f"results/t7_{k}.json" for k in ("norm", "grid", "es", "ppo", "tune", "val")}
SPLIT = {"tune": "tune", "val": "val"}
if os.environ.get("T8"):                # T8 stage 2a: the same stages under realistic crossing fills (R-023)
    CFG = "configs/system_v3.yaml"
    OUT = {k: f"results/t8_{k}.json" for k in OUT}
if os.environ.get("T7_SMOKE"):          # code-path smoke run: tiny sizes, scratch outputs, FIT days ONLY
    OUT = {k: f"/tmp/review_checks/t7smoke/t7_{k}.json" for k in OUT}
    os.makedirs("/tmp/review_checks/t7smoke", exist_ok=True)
    N = {"norm": 12, "grid": 8, "fitb": 8, "tune": 8, "val": 8}
    GRID_TOP = 2
    ES.update(pairs=2, n=6, gens=2, every=1)
    PPO.update(batch=12, updates=2, every=1, minibatch=64)
    SPLIT = {"tune": "fitb", "val": "fitb"}                     # never touch tune / val days in a smoke run
    SEED.update(tune=9_900_000, val=9_950_000)
_W, _A = {}, {}


# ---------------------------------------------------------------------------------------------
# worker side
# ---------------------------------------------------------------------------------------------
def _setup(split):
    if split in _W:
        return _W[split]
    from src.data.split import load_split
    from src.envs.env_config import load_env_config, window_ticks
    from src.train.train_l2_system import make_system_env
    cfg = load_env_config(CFG)
    assert int(cfg.get("l3_topup_wait_ticks", 0)) == 0, "the base executor must be B"
    train = {d.isoformat() for d in load_split("train")}
    if split == "val":
        v = load_split("val")
        dr, allowed = (v[0].isoformat(), v[-1].isoformat()), {d.isoformat() for d in v}
    else:
        dr = DAYS[split]
        allowed = {d for d in train if dr[0] <= d <= dr[1]}
    fw = make_system_env(cfg, dr, H, LB, None, cache_days=1)
    _W[split] = dict(fw=fw, base=fw.l3_model, window=window_ticks(cfg), allowed=allowed, split=split)
    return _W[split]


def _norm():
    if "norm" not in _W:
        z = json.load(open(OUT["norm"]))
        _W["norm"] = dict(mu=np.array(z["mu"]), sd=np.array(z["sd"]),
                          pool={e: [np.array(f) for f in z["pool"][e]] for e in EVENTS})
    return _W["norm"]


def _policy(spec, seed):
    """spec: {'kind': 'base'} (= B, the system_v1 executor) or {'kind': 'lin', 'theta', 'ctx', 'mode'?,
    'shuffle'?, 'rng'?}."""
    if spec["kind"] == "base":
        return None
    ctx = bool(spec["ctx"])
    mu = sd = pool = mask = None
    if ctx:
        nz = _norm()
        mu, sd = nz["mu"], nz["sd"]
        sh = spec.get("shuffle")
        if sh:
            assert sh in ("all", "market")
            pool = nz["pool"]
            mask = MARKET_MASK if sh == "market" else None
    rng = np.random.default_rng([seed, int(spec.get("rng", 0))])
    return LinearEventPolicy(np.asarray(spec["theta"], dtype=float), ctx, mu, sd, mode=spec.get("mode", "greedy"),
                             rng=rng, shuffle_pool=pool, shuffle_mask=mask)


def _episode(w, ex, seed):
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
        fw.l3_model = w["base"]
    env = fw.unwrapped
    day = dt.datetime.fromtimestamp(env._ticks[env._episode_start].ts / 1000, dt.timezone.utc).date().isoformat()
    assert day in w["allowed"], f"episode day {day} is not in split {w['split']}"
    assert len(env._ticks) - env._episode_start == H
    return float(info["implementation_shortfall"].is_total_bps), day


def _executor(w, spec, seed, record=False, record_raw=False):
    pol = _policy(spec, seed)
    if pol is None:
        return w["base"]
    return EventPolicyExecutor(w["fw"].unwrapped, pol, window=w["window"], record=record, record_raw=record_raw)


def _stats(env, ex, is_bps):
    q = env.qty_total
    f = env._episode_fills
    out = {"is": is_bps, "maker": float(sum(x["qty"] for x in f if x.get("is_maker")) / q),
           "forced": float(sum(x["qty"] for x in f if x.get("forced")) / q),
           "topup": int(ex.n_topup), "repeg": int(ex.n_repeg), "deferred": int(ex.n_deferred),
           "held": int(ex.n_held), "extended": int(ex.n_extended)}
    if hasattr(ex, "counts"):
        out["counts"] = {e: ex.counts[e].tolist() for e in EVENTS}
    return out


def t_eval(task):
    """(split, seed, specs, impacts, full) -> {'seed', 'day', impact: [IS or stats per spec]}."""
    from impact_bench import configs
    from src.envs.market_impact import parse_impact
    split, seed, specs, impacts, full = task
    w = _setup(split)
    env = w["fw"].unwrapped
    imp = {"off": None, "I1": configs()["I1"]}
    out = {"seed": seed}
    try:
        for iname in impacts:
            env.impact_params = parse_impact(imp[iname])
            res = []
            for spec in specs:
                ex = _executor(w, spec, seed)
                is_bps, out["day"] = _episode(w, ex, seed)
                res.append(_stats(env, ex, is_bps) if full else is_bps)
            out[iname] = res
    finally:
        env.impact_params = None
    return out


def t_norm(seed):
    w = _setup("fita")
    ex = _executor(w, {"kind": "lin", "theta": constant_theta(W20_ACTION, False).tolist(), "ctx": False}, seed,
                   record=True, record_raw=True)
    _episode(w, ex, seed)
    return [(e, f) for e, _x, _a, _lp, f in ex.log]


def t_ppo(task):
    """(seed, theta, base_spec, upd) -> paired advantage and the sampled episode's decisions."""
    seed, theta, base_spec, upd = task
    w = _setup("fita")
    base_is, day = _episode(w, _executor(w, base_spec, seed), seed)
    ex = _executor(w, {"kind": "lin", "theta": theta, "ctx": True, "mode": "sample", "rng": 1000 + upd}, seed,
                   record=True)
    is_bps, _ = _episode(w, ex, seed)
    ev = np.array([EVENTS.index(e) for e, *_ in ex.log], dtype=np.int8)
    X = np.array([x for _e, x, *_ in ex.log], dtype=np.float32).reshape(-1, len(FEATS))
    a = np.array([a for _e, _x, a, *_ in ex.log], dtype=np.int8)
    lp = np.array([lp for *_, lp, _f in ex.log], dtype=np.float64)
    return {"seed": seed, "day": day, "adv": -(is_bps - base_is), "ev": ev, "X": X, "a": a, "lp": lp}


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _pool(workers):
    return mp.get_context("fork").Pool(workers, maxtasksperchild=25)


def _cluster_se(d, days, n_boot=2000):
    rng = np.random.default_rng(0)
    days = np.asarray(days)
    ud = sorted(set(days))
    by = {u: d[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n_boot)]))


def _save(name, obj):
    with open(OUT[name] + ".tmp", "w") as fo:
        json.dump(obj, fo)
    os.replace(OUT[name] + ".tmp", OUT[name])


def _once(name):
    """Each stage runs once. A partial ES / PPO file (done = False, left by a crash) may be rerun from the start;
    the runs are deterministic, so a rerun reproduces the same result."""
    if os.path.exists(OUT[name]):
        if name in ("es", "ppo") and json.load(open(OUT[name])).get("done") is False:
            print(f"{OUT[name]} is a partial run (crash); rerunning from the start", flush=True)
            return
        raise SystemExit(f"{OUT[name]} exists: each stage runs once")


def _lin(theta, ctx, **kw):
    return dict(kind="lin", theta=np.asarray(theta, dtype=float).tolist(), ctx=ctx, **kw)


def _const_spec():
    g = json.load(open(OUT["grid"]))
    return _lin(constant_theta(g["const"], True, MARGIN), True), g["const"]


def _fitb(pool, specs, base_spec):
    """Greedy FIT-b score of each spec, paired with base_spec: mean and day-clustered SE of (IS - IS_base)."""
    seeds = [SEED["fitb"] + i for i in range(N["fitb"])]
    rows = pool.map(t_eval, [("fitb", s, [base_spec] + specs, ("off",), False) for s in seeds], chunksize=1)
    days = [r["day"] for r in rows]
    out = []
    for j in range(len(specs)):
        d = np.array([r["off"][j + 1] - r["off"][0] for r in rows])
        out.append({"mean": float(d.mean()), "se": _cluster_se(d, days)})
    return out


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------
def identity():
    from impact_bench import configs
    from src.envs.market_impact import parse_impact
    from src.agents.scripted_l3 import RepegExecutor
    w = _setup("fita")
    env = w["fw"].unwrapped
    w20 = RepegExecutor(env, window=w["window"], topup_wait_ticks=200)
    mism = 0
    for seed in range(SEED["norm"] - 10, SEED["norm"]):
        for iname, imp in (("off", None), ("I1", configs()["I1"])):
            env.impact_params = parse_impact(imp)
            for name, refex, choice in (("B", w["base"], B_ACTION), ("W20", w20, W20_ACTION)):
                ref, _ = _episode(w, refex, seed)
                for ctx in (False, True):
                    ex = EventPolicyExecutor(env, LinearEventPolicy(constant_theta(choice, ctx, MARGIN), ctx),
                                             window=w["window"], record=True, record_raw=True)
                    got, _ = _episode(w, ex, seed)
                    mism += abs(got - ref) > 0
                    if seed == SEED["norm"] - 10:
                        print(f"  seed {seed} {iname} ctx={ctx}: {name} {ref:.6f} event-policy {got:.6f} "
                              f"decisions {len(ex.log)}")
            # real-data causality: market features at the first catch-up event, recomputed on truncated ticks
            ev = [(i, f) for i, (e, *_r, f) in enumerate(ex.log) if e == "catchup"]
            if ev and iname == "off":
                fw = w["fw"]
                ex2 = EventPolicyExecutor(env, LinearEventPolicy(constant_theta(W20_ACTION, False), False),
                                          window=w["window"], record=True, record_raw=True)

                class _Stop(Exception):
                    pass

                def hook(t, short, rem, _ex=ex2):
                    f = features(env, short, rem, t)
                    ticks = env._ticks
                    env._ticks = ticks[: env._tick_idx + 1]
                    try:
                        g = features(env, short, rem, t)
                    finally:
                        env._ticks = ticks
                    same = all(a == b for a, b, k in zip(f, g, FEATS) if k not in STATE_FEATS)
                    print(f"  seed {seed}: market features unchanged on truncated ticks: {same}")
                    assert same
                    raise _Stop

                ex2._wait_before_topup = hook
                try:
                    _episode(w, ex2, seed)
                except _Stop:
                    pass
                finally:
                    fw.l3_model = w["base"]
    env.impact_params = None
    print(f"identity: {mism} mismatches (10 seeds x 2 impacts x 2 rules (B, W20) x 2 policy forms)")
    assert mism == 0
    print("identity OK")


def norm(workers):
    _once("norm")
    with _pool(workers) as pool:
        recs = pool.map(t_norm, [SEED["norm"] + i for i in range(N["norm"])], chunksize=1)
    allf = np.array([f for r in recs for _e, f in r], dtype=float)
    mu, sd = allf.mean(0), np.maximum(allf.std(0), 1e-6)
    rng = np.random.default_rng(0)
    pool_out, counts = {}, {}
    for e in EVENTS:
        fe = [f for r in recs for ee, f in r if ee == e]
        counts[e] = len(fe)
        idx = rng.permutation(len(fe))[:POOL_MAX]
        pool_out[e] = [fe[i] for i in idx]
    _save("norm", {"mu": mu.tolist(), "sd": sd.tolist(), "pool": pool_out, "counts": counts, "feats": FEATS})
    _log("norm: events per type", counts, "per episode", {e: c / N["norm"] for e, c in counts.items()})


def grid(workers):
    _once("grid")
    combos = [c for c in itertools.product(*(range(len(ACTIONS[e])) for e in EVENTS))
              if not (ACTIONS["catchup"][c[1]] == 0 and c[2] != 0)]   # deadline only matters if catch-up waits
    assert len(combos) == 36
    specs = [_lin(constant_theta(dict(zip(EVENTS, c)), False), False) for c in combos]
    base = {"kind": "base"}
    seeds = [SEED["grid"] + i for i in range(N["grid"])]
    t0 = time.time()
    with _pool(workers) as pool:
        rows = pool.map(t_eval, [("fita", s, [base] + specs, ("off",), False) for s in seeds], chunksize=1)
        days = [r["day"] for r in rows]
        fita = []
        for j, c in enumerate(combos):
            d = np.array([r["off"][j + 1] - r["off"][0] for r in rows])
            fita.append({"combo": list(c), "mean": float(d.mean()), "se": _cluster_se(d, days)})
        top = sorted(range(len(combos)), key=lambda j: fita[j]["mean"])[:GRID_TOP]
        _log("grid FIT-a top:", [(combos[j], round(fita[j]["mean"], 3)) for j in top])
        fb = _fitb(pool, [specs[j] for j in top], base)
    best = min(range(GRID_TOP), key=lambda k: fb[k]["mean"])
    const = dict(zip(EVENTS, combos[top[best]]))
    res = {"fita": fita, "top": [combos[j] for j in top], "fitb": fb, "const": const,
           "const_ticks": {e: ACTIONS[e][const[e]] for e in EVENTS}, "seconds": time.time() - t0}
    _save("grid", res)
    _log("grid: CONST =", res["const_ticks"], "FIT-b vs B", fb[best])


def es(workers):
    _once("es")
    const_spec, const = _const_spec()
    theta = np.array(const_spec["theta"])
    ctxmask = np.ones_like(theta, dtype=bool)                   # weight decay on W only
    k = 0
    for e in EVENTS:
        a = len(ACTIONS[e])
        ctxmask[k:k + a] = False
        k += a * (len(FEATS) + 1)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    from scipy.stats import rankdata
    P = 2 * ES["pairs"]
    hist, ckpts = [], []
    t0 = time.time()
    with _pool(workers) as pool:
        for g in range(1, ES["gens"] + 1):
            rng = np.random.default_rng(1234 + g)
            eps = rng.normal(size=(ES["pairs"], len(theta)))
            cands = [theta + ES["sigma"] * s * e for e in eps for s in (1, -1)]
            seeds = [SEED["es"] + 200 * g + i for i in range(ES["n"])]
            specs = [const_spec] + [_lin(c, True) for c in cands]
            rows = pool.map(t_eval, [("fita", s, specs, ("off",), False) for s in seeds], chunksize=1)
            fit = np.array([-np.mean([r["off"][j + 1] - r["off"][0] for r in rows]) for j in range(P)])
            u = (rankdata(fit) - 1) / (P - 1) - 0.5                 # centred ranks; ties share the average
            grad = sum(u[2 * i] * eps[i] - u[2 * i + 1] * eps[i] for i in range(ES["pairs"])) / (P * ES["sigma"])
            grad = grad - ES["wd"] * theta * ctxmask
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            theta = theta + ES["lr"] * (m / (1 - 0.9 ** g)) / (np.sqrt(v / (1 - 0.999 ** g)) + 1e-8)
            hist.append({"gen": g, "fit_mean": float(fit.mean()), "fit_best": float(fit.max()),
                         "theta_norm": float(np.linalg.norm(theta - np.array(const_spec["theta"])))})
            _log(f"ES gen {g}: population mean saving vs CONST {fit.mean():+.4f} best {fit.max():+.4f} "
                 f"|dtheta| {hist[-1]['theta_norm']:.3f}  ({time.time() - t0:.0f} s)")
            if g % ES["every"] == 0:
                sc = _fitb(pool, [_lin(theta, True)], const_spec)[0]
                ckpts.append({"gen": g, "theta": theta.tolist(), "fitb": sc})
                _log(f"  checkpoint gen {g}: FIT-b vs CONST {sc['mean']:+.4f} (SE {sc['se']:.4f})")
                _save("es", {"hist": hist, "ckpts": ckpts, "const": const, "done": False})
    sel = min(ckpts, key=lambda c: c["fitb"]["mean"])
    _save("es", {"hist": hist, "ckpts": ckpts, "const": const, "selected": sel, "done": True,
                 "seconds": time.time() - t0})
    _log("ES selected gen", sel["gen"], "FIT-b vs CONST", sel["fitb"])


def _slices():
    """(bias start, bias end = W start, W end, n actions) per event, matching event_executor._split."""
    out, k, nf = [], 0, len(FEATS)
    for e in EVENTS:
        na = len(ACTIONS[e])
        out.append((k, k + na, k + na + na * nf, na))
        k += na * (nf + 1)
    return out


def ppo_grad(theta, ev, X, a, lp0, A):
    """Gradient (ascent) of mean[min(r A, clip(r) A) + ent * H] over the samples, for the linear softmax
    policy, plus the clip fraction. r = pi(a|x) / pi_old(a|x); H = entropy of pi(.|x)."""
    g = np.zeros_like(theta)
    n, clipped, nf = len(ev), 0, len(FEATS)
    for ei, (b0, b1, w1, na) in enumerate(_slices()):
        m = ev == ei
        if not m.any():
            continue
        x, act, l0, adv = X[m], a[m], lp0[m], A[m]
        W = theta[b1:w1].reshape(na, nf)
        z = theta[b0:b1] + x @ W.T
        z = z - z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        p = np.exp(logp)
        r = np.exp(logp[np.arange(len(act)), act] - l0)
        c = PPO["clip"]
        active = ~(((adv > 0) & (r > 1 + c)) | ((adv < 0) & (r < 1 - c)))
        clipped += int((np.abs(r - 1) > c).sum())
        onehot = np.zeros_like(p)
        onehot[np.arange(len(act)), act] = 1.0
        dz = (active * r * adv)[:, None] * (onehot - p)
        H = -(p * logp).sum(1, keepdims=True)
        dz += PPO["ent"] * (-p * (logp + H))
        g[b0:b1] += dz.sum(0)
        g[b1:w1] += (dz.T @ x).ravel()
    return g / max(n, 1), clipped / max(n, 1)


def ppo_obj(theta, ev, X, a, lp0, A):
    """The objective ppo_grad differentiates (for the finite-difference check)."""
    tot, nf = 0.0, len(FEATS)
    for ei, (b0, b1, w1, na) in enumerate(_slices()):
        m = ev == ei
        if not m.any():
            continue
        z = theta[b0:b1] + X[m] @ theta[b1:w1].reshape(na, nf).T
        z = z - z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        r = np.exp(logp[np.arange(m.sum()), a[m]] - lp0[m])
        surr = np.minimum(r * A[m], np.clip(r, 1 - PPO["clip"], 1 + PPO["clip"]) * A[m])
        tot += float(surr.sum() + PPO["ent"] * (-(np.exp(logp) * logp).sum(1)).sum())
    return tot / len(ev)


def gradcheck():
    rng = np.random.default_rng(0)
    n = 400
    theta = rng.normal(scale=0.3, size=n_params(True))
    ev = rng.integers(0, 3, n)
    a = np.array([rng.integers(len(ACTIONS[EVENTS[e]])) for e in ev])
    X = rng.normal(size=(n, len(FEATS)))
    lp0 = np.log(rng.uniform(0.2, 0.6, n))
    A = rng.normal(size=n)
    g, _ = ppo_grad(theta, ev, X, a, lp0, A)
    num = np.zeros_like(theta)
    for i in range(len(theta)):
        d = np.zeros_like(theta)
        d[i] = 1e-6
        num[i] = (ppo_obj(theta + d, ev, X, a, lp0, A) - ppo_obj(theta - d, ev, X, a, lp0, A)) / 2e-6
    err = np.abs(g - num).max() / max(np.abs(num).max(), 1e-12)
    print(f"PPO gradient vs finite differences: max relative error {err:.2e}")
    assert err < 1e-5
    print("gradcheck OK")


def _ppo_update(theta, batch, u, opt):
    """One PPO update; `opt` = [m, v, step] Adam state, kept across updates."""
    adv = np.array([b["adv"] for b in batch])
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ev = np.concatenate([b["ev"] for b in batch]).astype(np.int64)
    X = np.concatenate([b["X"] for b in batch]).astype(np.float64)
    a = np.concatenate([b["a"] for b in batch]).astype(np.int64)
    lp0 = np.concatenate([b["lp"] for b in batch])
    A = np.concatenate([np.full(len(b["ev"]), adv[i]) for i, b in enumerate(batch)])
    theta = theta.copy()
    m, v, step = opt
    rng = np.random.default_rng(5000 + u)
    n, clipfrac = len(ev), []
    for _ in range(PPO["epochs"]):
        perm = rng.permutation(n)
        for s in range(0, n, PPO["minibatch"]):
            idx = perm[s:s + PPO["minibatch"]]
            g, cf = ppo_grad(theta, ev[idx], X[idx], a[idx], lp0[idx], A[idx])
            step += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g ** 2
            theta = theta + PPO["lr"] * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            clipfrac.append(cf)
    opt[:] = [m, v, step]
    return theta, float(np.mean(clipfrac)) if clipfrac else 0.0, n


def ppo(workers):
    _once("ppo")
    const_spec, const = _const_spec()
    theta = np.array(const_spec["theta"])
    opt = [np.zeros_like(theta), np.zeros_like(theta), 0]
    hist, ckpts = [], []
    t0 = time.time()
    with _pool(workers) as pool:
        for u in range(1, PPO["updates"] + 1):
            seeds = [SEED["ppo"] + PPO["batch"] * u + i for i in range(PPO["batch"])]
            batch = pool.map(t_ppo, [(s, theta.tolist(), const_spec, u) for s in seeds], chunksize=4)
            adv = np.array([b["adv"] for b in batch])
            theta, cf, nd = _ppo_update(theta, batch, u, opt)
            hist.append({"update": u, "sampled_saving_vs_const": float(adv.mean()), "clipfrac": cf, "decisions": nd,
                         "theta_norm": float(np.linalg.norm(theta - np.array(const_spec["theta"])))})
            _log(f"PPO update {u}: sampled-policy saving vs CONST {adv.mean():+.4f}  clipfrac {cf:.3f}  "
                 f"decisions {nd}  |dtheta| {hist[-1]['theta_norm']:.3f}  ({time.time() - t0:.0f} s)")
            if u % PPO["every"] == 0:
                sc = _fitb(pool, [_lin(theta, True)], const_spec)[0]
                ckpts.append({"update": u, "theta": theta.tolist(), "fitb": sc})
                _log(f"  checkpoint update {u}: greedy FIT-b vs CONST {sc['mean']:+.4f} (SE {sc['se']:.4f})")
                _save("ppo", {"hist": hist, "ckpts": ckpts, "const": const, "done": False})
    sel = min(ckpts, key=lambda c: c["fitb"]["mean"])
    _save("ppo", {"hist": hist, "ckpts": ckpts, "const": const, "selected": sel, "done": True,
                  "seconds": time.time() - t0})
    _log("PPO selected update", sel["update"], "FIT-b vs CONST", sel["fitb"])


def _arms():
    """Arm name -> spec, fixed from the committed grid / es / ppo outputs."""
    const_spec, _ = _const_spec()
    e, p = json.load(open(OUT["es"])), json.load(open(OUT["ppo"]))
    assert e["done"] and p["done"], "ES / PPO did not finish"
    es_sel, ppo_sel = e["selected"], p["selected"]
    mkt_of = "ESC" if es_sel["fitb"]["mean"] <= ppo_sel["fitb"]["mean"] else "PPO"
    sel = {"ESC": es_sel, "PPO": ppo_sel}
    arms = {"B": {"kind": "base"}, "W20": _lin(constant_theta(W20_ACTION, False), False), "CONST": const_spec,
            "ESC": _lin(es_sel["theta"], True), "PPO": _lin(ppo_sel["theta"], True),
            "PLC_ESC": _lin(es_sel["theta"], True, shuffle="all", rng=7),
            "PLC_PPO": _lin(ppo_sel["theta"], True, shuffle="all", rng=8),
            "PLC_MKT": _lin(sel[mkt_of]["theta"], True, shuffle="market", rng=9)}
    return arms, mkt_of


REFS = ("B", "CONST")


def _summary(rows, names):
    days = [r["day"] for r in rows]
    s = {}
    for i in ("off", "I1"):
        s[i] = {}
        for j, a in enumerate(names):
            x = np.array([r[i][j]["is"] for r in rows])
            line = {"is": float(x.mean())}
            for f in ("maker", "forced", "topup", "repeg", "deferred", "held", "extended"):
                line[f] = float(np.mean([r[i][j][f] for r in rows]))
            for ref in REFS:
                if ref in names and a != ref:
                    d = x - np.array([r[i][names.index(ref)]["is"] for r in rows])
                    line[f"d_{ref}"], line[f"se_{ref}"] = float(d.mean()), _cluster_se(d, days)
                    if ref == "B":                               # report only: the tail vs B
                        line["worst_vs_B"], line["p99_vs_B"] = float(d.max()), float(np.quantile(d, 0.99))
            s[i][a] = line
            dv = "  ".join(f"vs {ref} {line[f'd_{ref}']:+.3f} ({line[f'd_{ref}'] / max(line[f'se_{ref}'], 1e-12):+.1f} SE)"
                           for ref in REFS if f"d_{ref}" in line)
            tail = f"  worst {line['worst_vs_B']:+.1f} p99 {line['p99_vs_B']:+.2f}" if "worst_vs_B" in line else ""
            print(f"  {i:<3} {a:<8} IS {line['is']:6.3f}  maker {line['maker']:.3f} forced {line['forced']:.4f} "
                  f"topup {line['topup']:.2f} held {line['held']:.1f}  {dv}{tail}", flush=True)
    return s


def _sig(s, arm, ref):
    off, i1 = s["off"][arm], s["I1"][arm]
    return bool(off[f"d_{ref}"] < -2 * off[f"se_{ref}"] and np.sign(i1[f"d_{ref}"]) == np.sign(off[f"d_{ref}"]))


def tune(workers):
    _once("tune")
    arms, mkt_of = _arms()
    names = list(arms)
    seeds = [SEED["tune"] + i for i in range(N["tune"])]
    with _pool(workers) as pool:
        rows = pool.map(t_eval, [(SPLIT["tune"], s, [arms[a] for a in names], ("off", "I1"), True) for s in seeds],
                        chunksize=1)
    s = _summary(rows, names)
    A = {a: _sig(s, a, "B") for a in ("CONST", "ESC", "PPO")}
    plc = {a: bool(s["off"][f"PLC_{a}"]["d_CONST"] < -2 * s["off"][f"PLC_{a}"]["se_CONST"]) for a in ("ESC", "PPO")}
    B = {a: bool(_sig(s, a, "CONST") and not plc[a]) for a in ("ESC", "PPO")}
    elig = (["CONST"] if A["CONST"] else []) + [a for a in ("ESC", "PPO") if A[a] and B[a]]
    winner = min(elig, key=lambda a: s["off"][a]["is"]) if elig else None
    days = [r["day"] for r in rows]
    d = np.array([r["off"][names.index(mkt_of)]["is"] - r["off"][names.index("PLC_MKT")]["is"] for r in rows])
    market = {"learner": mkt_of, "learner_minus_plc_mkt": float(d.mean()), "se": _cluster_se(d, days)}
    dec = {"claim_A": A, "claim_B": B, "placebo_beats_const": plc, "eligible": elig, "winner": winner,
           "report_market_state": market}
    _save("tune", {"arms": arms, "names": names, "rows": rows, "summary": s, "decision": dec})
    print("  DECISION:", json.dumps(dec), flush=True)


def val(workers):
    _once("val")
    t = json.load(open(OUT["tune"]))
    assert len(t["rows"]) == N["tune"], "tune output is not the registered run"
    win = t["decision"]["winner"]
    if os.environ.get("T7_SMOKE") and not win:
        win = "ESC"                                             # smoke: exercise the val code path anyway
    if not win:
        raise SystemExit("pre-registered: nothing passed on tune, so there is no val run")
    names = ["B", "W20", win] + (["CONST"] if win in ("ESC", "PPO") else [])
    seeds = [SEED["val"] + i for i in range(N["val"])]
    with _pool(workers) as pool:
        rows = pool.map(t_eval, [(SPLIT["val"], s, [t["arms"][a] for a in names], ("off", "I1"), True) for s in seeds],
                        chunksize=1)
    s = _summary(rows, names)
    off = s["off"][win]
    dec = {"winner": win, "claim_A": bool(off["d_B"] < -2 * off["se_B"])}
    if win in ("ESC", "PPO"):                                   # claim B exists only for a context winner
        dec["claim_B"] = bool(off["d_CONST"] < -2 * off["se_CONST"])
    _save("val", {"names": names, "rows": rows, "summary": s, "decision": dec})
    print("  DECISION:", json.dumps(dec), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "identity":
        identity()
    elif mode == "gradcheck":
        gradcheck()
    else:
        assert n_params(True) == 220
        {"norm": norm, "grid": grid, "es": es, "ppo": ppo, "tune": tune, "val": val}[mode](int(sys.argv[2]))
