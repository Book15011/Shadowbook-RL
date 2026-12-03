"""T8 stage 2: decision-relevant supervised predictors and a headroom gate (docs/REVIEW_PLAN.md, "T8").
Everything below is fixed BEFORE the dataset is built (committed with this file). FIT days only.

SYSTEM. configs/system_v3.yaml (cross_fill depth, R-023). Base policy = CONST3, the best constant rule from the
36-rule grid re-run under system_v3 (results/t8_grid.json), as an EventPolicyExecutor.

DATASET (2b). FIT-a 2025-02-01 .. 04-30, seeds 9,720,000+, n 2000; FIT-b 2025-05-01 .. 05-31, seeds 9,520,000+,
n 1000. At every CATCH-UP and DEADLINE decision of the CONST3 rollout (chase decisions are left out: the T7
audit and replays found them worth ~0), record 27 causal features: the 19 of src/agents/exec_features.py plus
8 extra (side-signed where directional): OFI over 30 s; log(opposite / own-side depth, 5 levels, relative to
what is left); taker volume hitting our side / the other side in the last 5 s (relative to what is left);
seconds since the last trade; queue imbalance at cumulative depth 2 and 3. Labels, from paired replays (the
episode is replayed with only this decision forced; the path is asserted identical up to it):
  (i)   cost of every action vs CONST3's own choice: IS(forced action, then CONST3) - IS(CONST3)  [bps]
        catch-up: cross now / wait 10 / 20 / 40 / 60 s; deadline: cross / wait 10 s more;
  (ii)  catch-up only: did >= 90% of the shortfall fill passively within 10 / 20 / 40 s when waiting that long;
  (iii) sweep risk: forced end-of-order sweep > 5% of the order, for each action;
  (iv)  reference: adverse mid move > 3.5 bps (the fee gap) within 5 / 10 / 30 s (action-independent).

MODELS (2c), fitted on FIT-a, scored on FIT-b, fixed hyperparameters (no tuning):
  cost (i), per event and non-base action: Ridge (alpha 1, standardised) | LightGBM | XGBoost | qi1-only Ridge;
  (ii)-(iv): LogisticRegression (C 1, standardised) | LightGBM | XGBoost | qi1-only logistic.
  LightGBM: 300 trees, lr 0.05, 15 leaves, min_child_samples 50, subsample 0.8 (freq 1), colsample 0.8, lambda 1.
  XGBoost:  300 trees, lr 0.05, depth 4, subsample 0.8, colsample 0.8, lambda 1, min_child_weight 5.
  Reported: FIT-b MSE and Spearman for (i); AUC and log-loss for (ii)-(iv); and the FIT-b policy saving of each
  cost-model family (train FIT-a; at each FIT-b decision take the action with the lowest predicted cost).
  BEST family = the one with the largest FIT-b policy saving (ties -> the simpler: qi1 < Ridge < LightGBM < XGBoost).

HEADROOM GATE (2d), the decision for stage 3:
  the best family, day-grouped 5-fold cross-fit over ALL FIT decisions (FIT-a and FIT-b); at each decision take
  the action with the lowest predicted cost; realised saving per order vs CONST3 = - sum of the chosen actions'
  single-decision costs (orders without decisions count as 0); day-clustered SE.
  CONTROL: the same with the cost labels shuffled across decisions of the same event type.
  GATE 2 passes only if: saving >= 0.03 bps per order AND saving > 2 SE AND (saving - shuffled saving) > 2 SE
  (paired per order). Otherwise stage 3 does not run: "market prediction cannot improve on CONST3 here".
  Caveat: single-decision labels ignore interactions between decisions (as in T6 stage 1); stage 3 measures the
  real effect.

usage: python -I benchmarks/t8_predict.py dataset <workers>     (writes /tmp/review_checks/t8_dataset_*.jsonl)
       python -I benchmarks/t8_predict.py models                 (writes results/t8_predict.json)
"""
import json
import os
import sys
import time

os.environ.setdefault("T8", "1")
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t7_learn as L  # noqa: E402
from src.agents.event_executor import ACTIONS, EVENTS, constant_theta  # noqa: E402
from src.agents.exec_features import FEATS, features  # noqa: E402
from src.envs.lob_execution_env import TICK_SIZE  # noqa: E402

assert L.CFG == "configs/system_v3.yaml", "T8 must run under system_v3"
EXTRA = ["ofi_300", "log_opp_depth5", "log_own_depth5", "taker_ours_5s", "taker_opp_5s", "secs_since_trade",
         "qi2", "qi3"]
ALL_FEATS = FEATS + EXTRA
SEEDS = {"fita": (9_720_000, 2000), "fitb": (9_520_000, 1000)}
DATA = {s: f"/tmp/review_checks/t8_dataset_{s}.jsonl" for s in SEEDS}
OUT = "results/t8_predict.json"
FILL_K = {1: 100, 2: 200, 3: 400}          # catch-up action index -> wait ticks for the fill label
ADV_H = (50, 100, 300)
FEE_GAP = 3.5
if os.environ.get("T7_SMOKE"):
    SEEDS = {"fita": (9_980_000, 12), "fitb": (9_985_000, 8)}
    DATA = {s: f"/tmp/review_checks/t7smoke/t8_dataset_{s}.jsonl" for s in SEEDS}
    OUT = "/tmp/review_checks/t7smoke/t8_predict.json"


def extra_features(env, rem, t):
    """8 causal extras at the current tick (only ticks <= now and the tape up to now)."""
    T, i, s = env._ticks, env._tick_idx, env.side
    tk = T[i]
    own_sz, opp_sz = (tk.bid_sizes, tk.ask_sizes) if s == 1 else (tk.ask_sizes, tk.bid_sizes)
    lo = max(1, i - 300 + 1)
    tot = dep = 0.0
    for k in range(lo, i + 1):
        p, c = T[k - 1], T[k]
        e = ((c.best_bid >= p.best_bid) * c.bid_sizes[0] - (c.best_bid <= p.best_bid) * p.bid_sizes[0]
             - (c.best_ask <= p.best_ask) * c.ask_sizes[0] + (c.best_ask >= p.best_ask) * p.ask_sizes[0])
        tot += float(e)
        dep += (c.bid_sizes[0] + c.ask_sizes[0]) / 2.0
    ofi_300 = s * tot / max(dep / max(1, i + 1 - lo), 1e-12)
    b = env._tape_bounds
    a0, a1 = int(b[max(0, i - 50)]), int(b[i])
    side_arr, size_arr = env._tape["side"][a0:a1], env._tape["size"][a0:a1]
    hit_ours = -1 if s == 1 else 1                     # taker sells hit a buyer's side
    taker_ours = float(size_arr[side_arr == hit_ours].sum())
    taker_opp = float(size_arr[side_arr == -hit_ours].sum())
    j = i
    while j > max(0, i - 600) and int(b[j]) == int(b[j - 1]):
        j -= 1
    since = (i - j) / 10.0

    def qik(k):
        bb, aa = float(np.sum(tk.bid_sizes[:k])), float(np.sum(tk.ask_sizes[:k]))
        return s * (bb - aa) / max(bb + aa, 1e-12)

    r = max(rem, 1e-9)
    return [ofi_300, float(np.log(np.sum(opp_sz[:5]) / r + 1e-9)), float(np.log(np.sum(own_sz[:5]) / r + 1e-9)),
            taker_ours / r, taker_opp / r, since, qik(2), qik(3)]


def _const3():
    g = json.load(open(L.OUT["grid"]))
    return g["const"]


class Exec:
    """Builds the CONST3 EventPolicyExecutor with decision logging, optional forced action and fill trace."""

    @staticmethod
    def make(w, const, seed, force=None):
        from t7_audit import AuditExec
        spec = L._lin(constant_theta(const, False), False)

        class _E(AuditExec):
            def _ask(self, event, t, short, rem):
                out = super()._ask(event, t, short, rem)
                if event in ("catchup", "deadline"):
                    e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
                    self.dec[-1]["x2"] = extra_features(e, rem, t)
                return out
        return _E(w["fw"].unwrapped, L._policy(spec, seed), w["window"], force=force, trace=True)


def _maker_within(ex, t0, k):
    return float(sum(row[5] for row in ex.trace if t0 < row[0] <= t0 + k))


def _forced_share(env):
    q = env.qty_total
    return float(sum(x["qty"] for x in env._episode_fills if x.get("forced")) / q)


def dataset_seed(task):
    split, seed = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    const = _const3()
    ex = Exec.make(w, const, seed)
    base, day = L._episode(w, ex, seed)
    base_forced = _forced_share(env)
    T, i0, s = env._ticks, env._episode_start, env.side
    n = len(T) - i0
    rows = []
    for d in [d for d in ex.dec if d["event"] in ("catchup", "deadline")]:
        ev, j, t = d["event"], d["j"], d["t"]
        base_a = const[ev]
        cost, sweep, fill = {}, {}, {}
        for a in range(len(ACTIONS[ev])):
            if a == base_a:
                cost[a], sweep[a], ex_a = 0.0, base_forced > 0.05, ex
            else:
                ex_a = Exec.make(w, const, seed, force=(j, a))
                is_a, _ = L._episode(w, ex_a, seed)
                assert ex_a.dec[j]["t"] == t and ex_a.dec[j]["event"] == ev, "replay path differs before the decision"
                cost[a], sweep[a] = is_a - base, _forced_share(env) > 0.05
            if ev == "catchup" and a in FILL_K:
                fill[a] = _maker_within(ex_a, t, FILL_K[a]) >= 0.9 * d["short"]
        m0 = T[i0 + t].mid_price
        adv = {h: (bool(s * (T[i0 + t + h].mid_price - m0) / m0 * 1e4 > FEE_GAP) if t + h < n else None) for h in ADV_H}
        rows.append({"seed": seed, "day": day, "event": ev, "j": j, "t": t, "x": list(d["f"]) + d["x2"],
                     "cost": [cost[a] for a in range(len(ACTIONS[ev]))],
                     "sweep": [bool(sweep[a]) for a in range(len(ACTIONS[ev]))],
                     "fill": {str(k): bool(v) for k, v in fill.items()}, "adv": {str(h): v for h, v in adv.items()}})
    return {"seed": seed, "day": day, "base": base, "rows": rows}


def dataset(workers):
    for split, (s0, n) in SEEDS.items():
        if os.path.exists(DATA[split]):
            raise SystemExit(f"{DATA[split]} exists")
        os.makedirs(os.path.dirname(DATA[split]), exist_ok=True)
        t0 = time.time()
        with open(DATA[split], "w") as fl, L._pool(workers) as pool:
            for r in pool.imap_unordered(dataset_seed, [(split, s0 + i) for i in range(n)], chunksize=1):
                fl.write(json.dumps(r) + "\n")
                fl.flush()
        print(f"{split}: {n} orders in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------
# models and gate
# ---------------------------------------------------------------------------------------------
def _load(split):
    eps = [json.loads(line) for line in open(DATA[split])]
    eps.sort(key=lambda e: e["seed"])
    return eps


def _family(name, kind):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name in ("ridge", "qi1"):
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0) if kind == "reg" else LogisticRegression(C=1.0, max_iter=2000))
    if name == "lgbm":
        import lightgbm as lgb
        kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, verbose=-1, n_jobs=4)
        return lgb.LGBMRegressor(**kw) if kind == "reg" else lgb.LGBMClassifier(**kw)
    import xgboost as xgb
    kw = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
              reg_lambda=1.0, min_child_weight=5, random_state=0, n_jobs=4)
    return xgb.XGBRegressor(**kw) if kind == "reg" else xgb.XGBClassifier(**kw, eval_metric="logloss")


FAMILIES = ("qi1", "ridge", "lgbm", "xgb")
QI1 = ALL_FEATS.index("qi1")


def _X(rows, fam):
    X = np.array([r["x"] for r in rows], dtype=float)
    return X[:, [QI1]] if fam == "qi1" else X


def _fit_cost(train, fam, ev, const):
    """One regressor per non-base action of event `ev`; returns predict(rows) -> (n, n_actions) costs."""
    tr = [r for r in train if r["event"] == ev]
    models = {}
    for a in range(len(ACTIONS[ev])):
        if a == const[ev] or not tr:
            continue
        m = _family(fam, "reg")
        m.fit(_X(tr, fam), np.array([r["cost"][a] for r in tr]))
        models[a] = m

    def predict(rows):
        P = np.zeros((len(rows), len(ACTIONS[ev])))
        for a, m in models.items():
            P[:, a] = m.predict(_X(rows, fam))
        return P
    return predict


def _policy_saving(eps, rows_by_ev, preds_by_ev):
    """Per-order saving (bps, > 0 = cheaper than CONST3) of taking argmin predicted cost at every decision."""
    saving = {e["seed"]: 0.0 for e in eps}
    for ev, rows in rows_by_ev.items():
        if not rows:
            continue
        choice = preds_by_ev[ev].argmin(1)
        for r, c in zip(rows, choice):
            saving[r["seed"]] -= r["cost"][c]
    days = [e["day"] for e in eps]
    v = np.array([saving[e["seed"]] for e in eps])
    return v, days


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, dtype=bool)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def models():
    from sklearn.metrics import log_loss, mean_squared_error
    from scipy.stats import spearmanr
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists: run once")
    const = _const3()
    A, B = _load("fita"), _load("fitb")
    ra = [r for e in A for r in e["rows"]]
    rb = [r for e in B for r in e["rows"]]
    rep = {"const3": const, "n_orders": {"fita": len(A), "fitb": len(B)}, "n_decisions": {
        "fita": {ev: sum(r["event"] == ev for r in ra) for ev in ("catchup", "deadline")},
        "fitb": {ev: sum(r["event"] == ev for r in rb) for ev in ("catchup", "deadline")}},
        "cost_label_means_fitb": {ev: np.mean([r["cost"] for r in rb if r["event"] == ev], 0).round(4).tolist()
                                  for ev in ("catchup", "deadline") if any(r["event"] == ev for r in rb)},
        "cost": {}, "fill": {}, "sweep": {}, "adv": {}, "policy_fitb": {}}
    # (i) cost models
    for fam in FAMILIES:
        preds = {}
        for ev in ("catchup", "deadline"):
            f = _fit_cost(ra, fam, ev, const)
            rows = [r for r in rb if r["event"] == ev]
            P = f(rows)
            preds[ev] = P
            for a in range(len(ACTIONS[ev])):
                if a == const[ev] or not rows:
                    continue
                y = np.array([r["cost"][a] for r in rows])
                rep["cost"][f"{fam}|{ev}|{a}"] = {"mse": float(mean_squared_error(y, P[:, a])),
                                                  "spearman": float(spearmanr(P[:, a], y)[0])}
        v, days = _policy_saving(B, {ev: [r for r in rb if r["event"] == ev] for ev in preds}, preds)
        rep["policy_fitb"][fam] = {"saving": float(v.mean()), "se": L._cluster_se(v, days)}
        print(f"cost family {fam}: FIT-b policy saving vs CONST3 {v.mean():+.4f} (SE {rep['policy_fitb'][fam]['se']:.4f})",
              flush=True)
    # (ii)-(iv) classifiers
    def clf(task, rows_tr, rows_te, ylab):
        out = {}
        ytr = np.array([ylab(r) for r in rows_tr])
        yte = np.array([ylab(r) for r in rows_te])
        for fam in FAMILIES:
            if ytr.all() or (~ytr).all():
                out[fam] = None
                continue
            m = _family(fam, "clf")
            m.fit(_X(rows_tr, fam), ytr.astype(int))
            p = m.predict_proba(_X(rows_te, fam))[:, 1]
            out[fam] = {"auc": _auc(yte, p), "logloss": float(log_loss(yte.astype(int), np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
                        "base_rate": float(yte.mean())}
        rep[task[0]][task[1]] = out
    cu_a = [r for r in ra if r["event"] == "catchup"]
    cu_b = [r for r in rb if r["event"] == "catchup"]
    for a, k in FILL_K.items():
        clf(("fill", f"wait{k // 10}s"), cu_a, cu_b, lambda r, a=a: r["fill"][str(a)])
    for ev in ("catchup", "deadline"):
        for a in range(len(ACTIONS[ev])):
            clf(("sweep", f"{ev}|{a}"), [r for r in ra if r["event"] == ev], [r for r in rb if r["event"] == ev],
                lambda r, a=a: r["sweep"][a])
    for h in ADV_H:
        ta = [r for r in ra if r["adv"][str(h)] is not None]
        tb = [r for r in rb if r["adv"][str(h)] is not None]
        clf(("adv", f"{h // 10}s"), ta, tb, lambda r, h=h: r["adv"][str(h)])
    # best family and the headroom gate
    order = {f: i for i, f in enumerate(FAMILIES)}
    best = max(FAMILIES, key=lambda f: (rep["policy_fitb"][f]["saving"], -order[f]))
    rep["best_family"] = best
    eps = A + B
    rows_all = [r for e in eps for r in e["rows"]]
    days_all = sorted({e["day"] for e in eps})
    rng = np.random.default_rng(1)
    fold = {d: i % 5 for i, d in enumerate(rng.permutation(days_all))}

    def crossfit(rows_all, shuffle):
        rows_all = [dict(r) for r in rows_all]
        if shuffle:
            for ev in ("catchup", "deadline"):
                idx = [i for i, r in enumerate(rows_all) if r["event"] == ev]
                perm = np.random.default_rng(2).permutation(idx)
                costs = [rows_all[i]["cost"] for i in perm]
                for i, c in zip(idx, costs):
                    rows_all[i]["cost"] = c
        preds = {ev: np.zeros((0, len(ACTIONS[ev]))) for ev in ("catchup", "deadline")}
        chosen = {}
        for f in range(5):
            tr = [r for r in rows_all if fold[r["day"]] != f]
            te = [r for r in rows_all if fold[r["day"]] == f]
            for ev in ("catchup", "deadline"):
                rte = [r for r in te if r["event"] == ev]
                if not rte:
                    continue
                P = _fit_cost(tr, best, ev, const)(rte)
                for r, c in zip(rte, P.argmin(1)):
                    chosen[(r["seed"], r["j"])] = r["cost"][c]
        sav = {e["seed"]: 0.0 for e in eps}
        for (seed, _j), c in chosen.items():
            sav[seed] -= c
        return np.array([sav[e["seed"]] for e in eps])
    real = crossfit(rows_all, False)
    shuf = crossfit(rows_all, True)
    days = [e["day"] for e in eps]
    se_r, se_d = L._cluster_se(real, days), L._cluster_se(real - shuf, days)
    gate = bool(real.mean() >= 0.03 and real.mean() > 2 * se_r and (real - shuf).mean() > 2 * se_d)
    rep["gate"] = {"saving": float(real.mean()), "se": se_r, "shuffled_saving": float(shuf.mean()),
                   "real_minus_shuffled": float((real - shuf).mean()), "se_diff": se_d, "pass": gate}
    with open(OUT + ".tmp", "w") as fo:
        json.dump(rep, fo, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(json.dumps({k: rep[k] for k in ("const3", "n_decisions", "cost_label_means_fitb", "policy_fitb",
                                           "best_family", "gate")}, indent=1))
    print("fill:", json.dumps(rep["fill"]))
    print("adv:", json.dumps(rep["adv"]))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dataset":
        dataset(int(sys.argv[2]))
    elif mode == "models":
        models()
