"""T7 behaviour audit (docs/t7_audit_expectations.md, committed before any learned policy existed).
REPORT ONLY: nothing here feeds back into selection, tune or val.

For the selected context learners (ES-ctx, PPO-ctx) and CONST, on fresh episodes:
  1. every decision is logged with the book state, the policy's action probabilities and the features;
  2. the market outcome after it (action-independent with impact off) over 10 / 50 / 100 / 300 ticks:
     side-signed mid move (> 0 = against us) and, for chase decisions, whether the touch came back to our
     stranded price within 10 / 30 / 50 / 100 ticks;
  3. implied-forecast skill: AUC of the policy's own score (P(hold) at chase, P(cross now) at catch-up) for that
     outcome, against reference scores (qi1, ofi_10, flow5) and chance 0.5, plus calibration by score quintile;
  4. weight reading: the standardised log-odds effect of each feature on "wait / hold" vs "cross / re-peg",
     compared with the expected signs written down in advance;
  5. value of the choice: for up to 2 decisions per event type per episode (seeded), the episode is replayed with
     the opposite action at that decision only; value = IS(other) - IS(policy) (> 0 = the policy chose well);
  6. case studies, chosen by a fixed rule (best / median / worst ESC - B, the 2 largest orders vs touch depth,
     1 random): tick-by-tick timelines with the window after every decision.

usage: python -I benchmarks/t7_audit.py fitb <workers>   (before tune: fresh FIT-b seeds 9,800,000+, n 300)
       python -I benchmarks/t7_audit.py val <workers>    (ONLY after the single val run: the val run's own seeds)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t7_learn as L  # noqa: E402
from src.agents.event_executor import ACTIONS, EVENTS, EventPolicyExecutor  # noqa: E402
from src.agents.exec_features import FEATS, features  # noqa: E402

N_AUDIT = 300
SEED_AUDIT = {"fitb": 9_800_000, "val": 5_700_000}
HORIZONS = (10, 50, 100, 300)
REVERT_H = (10, 30, 50, 100)
POLICIES = ("CONST", "ESC", "PPO")
OUT_DIR = "results/t7_audit"
if os.environ.get("T7_SMOKE"):          # code-path check on the smoke outputs; FIT days only
    N_AUDIT, OUT_DIR = 8, "/tmp/review_checks/t7smoke/audit"
    SEED_AUDIT = {"fitb": 9_990_000}
# expected sign of a feature's effect on the log-odds of WAITING / HOLDING (vs crossing / re-pegging),
# from docs/t7_audit_expectations.md (features > 0 = market against us)
EXPECT = {
    "chase": {"qi1": -1, "qi5": -1, "ofi_10": -1, "flow5": -1, "ret_10": -1, "ret_50": -1, "spread_ticks": +1,
              "time_left": +1, "short_rem": -1, "short_q": -1},
    "catchup": {"qi1": -1, "qi5": -1, "micro_dev": -1, "ofi_50": -1, "flow60": -1, "ret_50": -1, "rv60": -1,
                "q_ahead_rel": -1, "cover": +1, "time_left": +1, "short_rem": -1, "short_q": -1, "own_rel": -1},
    "deadline": {"q_ahead_rel": -1, "own_rel": -1, "time_left": +1, "short_rem": -1},
}


class AuditExec(EventPolicyExecutor):
    """Logs every decision with the book state; optionally forces action `force[1]` at decision `force[0]`;
    optionally keeps a per-tick trace (mid, touch, our resting price, new maker / taker fill qty)."""

    def __init__(self, env, policy, window, force=None, trace=False):
        self.force, self.trace_on = force, trace
        super().__init__(env, policy, window=window)

    def reset(self):
        super().reset()
        self.dec, self.trace, self._nf = [], [], 0

    def _ask(self, event, t, short, rem):
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        f = features(e, short, rem, t)
        a, x, _ = self.policy.act(event, f)
        p = self.policy.probs(event, x)
        j = len(self.dec)
        if self.force is not None and j == self.force[0]:
            a = int(self.force[1])
        tk = e._ticks[e._tick_idx]
        self.dec.append({"j": j, "t": int(t), "event": event, "a": a, "p": p.tolist(), "f": f,
                         "short": float(short), "rem": float(rem), "q": float(e.qty_total),
                         "rest": (float(e._resting_price) if e._resting is not None and e._resting_price is not None
                                  else None),
                         "bid": float(tk.best_bid), "ask": float(tk.best_ask), "mid": float(tk.mid_price)})
        self.counts[event][a] += 1
        return ACTIONS[event][a]

    def act(self):
        if self.trace_on:
            e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
            fills = e._episode_fills
            new = fills[self._nf:]
            self._nf = len(fills)
            tk = e._ticks[e._tick_idx]
            self.trace.append((int(e._tick_idx - e._episode_start), float(tk.mid_price), float(tk.best_bid),
                               float(tk.best_ask),
                               float(e._resting_price) if e._resting is not None and e._resting_price is not None
                               else np.nan,
                               float(sum(x["qty"] for x in new if x.get("is_maker"))),
                               float(sum(x["qty"] for x in new if not x.get("is_maker")))))
        return super().act()


def _arm_specs():
    const, _ = L._const_spec()
    e, p = json.load(open(L.OUT["es"])), json.load(open(L.OUT["ppo"]))
    return {"CONST": const, "ESC": L._lin(e["selected"]["theta"], True), "PPO": L._lin(p["selected"]["theta"], True)}


def _run(w, spec, seed, force=None, trace=False):
    ex = AuditExec(w["fw"].unwrapped, L._policy(spec, seed), w["window"], force=force, trace=trace)
    is_bps, day = L._episode(w, ex, seed)
    return is_bps, day, ex


def _outcomes(env, d):
    """Action-independent market outcomes after decision d (impact off; capped at the episode end)."""
    T, s, t0 = env._ticks, env.side, env._episode_start
    n = len(T) - t0
    i = t0 + d["t"]
    m0 = T[i].mid_price
    out = {}
    for h in HORIZONS:
        out[f"adv_{h}"] = float(s * (T[i + h].mid_price - m0) / m0 * 1e4) if d["t"] + h < n else None
    if d["event"] == "chase" and d["rest"] is not None:
        p = d["rest"]
        for h in REVERT_H:
            if d["t"] + h >= n:
                out[f"rev_{h}"] = None
                continue
            back = False
            for k in range(i + 1, i + h + 1):
                if (s == 1 and T[k].best_bid <= p + 1e-9) or (s == -1 and T[k].best_ask >= p - 1e-9):
                    back = True
                    break
            out[f"rev_{h}"] = back
    return out


def _flip(event, a):
    """The opposite choice used for the value-of-choice replay."""
    if event == "chase":
        return 2 if a == 0 else 0          # re-peg <-> hold 3 s
    if event == "catchup":
        return 2 if a == 0 else 0          # cross now <-> wait 20 s
    return 1 - a                           # deadline: cross <-> wait 10 s more


def audit_seed(task):
    split, seed, specs = task
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    b_is, day = L._episode(w, w["base"], seed)
    out = {"seed": seed, "day": day, "B": b_is, "qty": float(env.qty_total),
           "depth5": float(np.sum(env._ticks[env._episode_start].bid_sizes[:5]) if env.side == -1
                           else np.sum(env._ticks[env._episode_start].ask_sizes[:5])), "arms": {}}
    rng = np.random.default_rng(seed)
    for name, spec in specs.items():
        is_bps, _, ex = _run(w, spec, seed)
        decs = ex.dec
        for d in decs:
            d.update(_outcomes(env, d))
        cf = []
        if name != "CONST":
            for ev in EVENTS:
                idx = [d["j"] for d in decs if d["event"] == ev]
                for j in rng.choice(idx, size=min(2, len(idx)), replace=False) if idx else []:
                    alt = _flip(ev, decs[j]["a"])
                    is_alt, _, ex2 = _run(w, spec, seed, force=(int(j), alt))
                    assert ex2.dec[j]["t"] == decs[j]["t"], "replay path differs before the forced decision"
                    cf.append({"j": int(j), "event": ev, "a": decs[j]["a"], "alt": alt, "value": is_alt - is_bps})
        out["arms"][name] = {"is": is_bps, "dec": decs, "cf": cf,
                             "counts": {e: ex.counts[e].tolist() for e in EVENTS}}
    return out


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
def _auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return None
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _effects(theta, event):
    """Standardised log-odds effect of each feature on WAIT/HOLD vs CROSS/RE-PEG (action 0): mean of W over
    the waiting actions minus W of action 0 (features are already standardised)."""
    p = L._lin(theta, True)
    from src.agents.event_executor import _split
    _b, W = _split(np.asarray(p["theta"]), True)[event]
    return dict(zip(FEATS, (W[1:].mean(0) - W[0]).tolist()))


def analyse(rows, specs):
    rep = {}
    days = [r["day"] for r in rows]
    for name in specs:
        R = {}
        decs = [(r["day"], d) for r in rows for d in r["arms"][name]["dec"]]
        R["is_minus_B"] = float(np.mean([r["arms"][name]["is"] - r["B"] for r in rows]))
        R["freq"] = {e: (np.sum([r["arms"][name]["counts"][e] for r in rows], 0)
                         / max(1, np.sum([r["arms"][name]["counts"][e] for r in rows]))).round(4).tolist()
                     for e in EVENTS}
        fi = {k: FEATS.index(k) for k in ("qi1", "ofi_10", "flow5")}
        # chase: does P(hold) anticipate the touch coming back?
        ch = [d for _, d in decs if d["event"] == "chase" and d.get("rev_30") is not None]
        if ch:
            s_hold = [1 - d["p"][0] for d in ch]
            R["chase"] = {"n": len(ch), "hold_share": float(np.mean([d["a"] > 0 for d in ch]))}
            for h in REVERT_H:
                y = [d[f"rev_{h}"] for d in ch if d.get(f"rev_{h}") is not None]
                sc = [1 - d["p"][0] for d in ch if d.get(f"rev_{h}") is not None]
                R["chase"][f"rev_rate_{h}"] = float(np.mean(y))
                R["chase"][f"auc_policy_rev_{h}"] = _auc(sc, y)
                for k, ix in fi.items():   # pressure back towards us (feature < 0) should predict a return
                    R["chase"][f"auc_{k}_rev_{h}"] = _auc([-d["f"][ix] for d in ch if d.get(f"rev_{h}") is not None], y)
                g = [d for d in ch if d.get(f"rev_{h}") is not None]
                R["chase"][f"rev_{h}_if_hold"] = float(np.mean([d[f"rev_{h}"] for d in g if d["a"] > 0])) if any(d["a"] > 0 for d in g) else None
                R["chase"][f"rev_{h}_if_repeg"] = float(np.mean([d[f"rev_{h}"] for d in g if d["a"] == 0])) if any(d["a"] == 0 for d in g) else None
            q = np.quantile(s_hold, [0.2, 0.4, 0.6, 0.8])
            R["chase"]["calib_rev_30"] = [float(np.mean([d["rev_30"] for d, s in zip(ch, s_hold) if lo <= s < hi]))
                                          if any(lo <= s < hi for s in s_hold) else None
                                          for lo, hi in zip([-1, *q], [*q, 2])]
        # catch-up: does P(cross now) anticipate an adverse move?
        cu = [d for _, d in decs if d["event"] == "catchup"]
        if cu:
            R["catchup"] = {"n": len(cu), "cross_share": float(np.mean([d["a"] == 0 for d in cu]))}
            for h in HORIZONS:
                g = [d for d in cu if d.get(f"adv_{h}") is not None]
                y = [d[f"adv_{h}"] > 0 for d in g]
                R["catchup"][f"auc_policy_adv_{h}"] = _auc([d["p"][0] for d in g], y)
                R["catchup"][f"auc_policy_adv_{h}_gt_fee"] = _auc([d["p"][0] for d in g], [d[f"adv_{h}"] > 3.5 for d in g])
                for k, ix in fi.items():
                    R["catchup"][f"auc_{k}_adv_{h}"] = _auc([d["f"][ix] for d in g], y)
                R["catchup"][f"adv_{h}_if_cross"] = float(np.mean([d[f"adv_{h}"] for d in g if d["a"] == 0])) if any(d["a"] == 0 for d in g) else None
                R["catchup"][f"adv_{h}_if_wait"] = float(np.mean([d[f"adv_{h}"] for d in g if d["a"] > 0])) if any(d["a"] > 0 for d in g) else None
        # value of the choice (replays)
        cf = [(r["day"], c) for r in rows for c in r["arms"][name]["cf"]]
        if cf:
            R["value"] = {}
            for e in EVENTS:
                for lab, cond in (("chose_wait", lambda c: c["a"] > 0), ("chose_cross", lambda c: c["a"] == 0)):
                    g = [(dd, c) for dd, c in cf if c["event"] == e and cond(c)]
                    if len(g) >= 10:
                        v = np.array([c["value"] for _, c in g])
                        R["value"][f"{e}_{lab}"] = {"n": len(g), "mean": float(v.mean()),
                                                    "se": L._cluster_se(v, [dd for dd, _ in g]),
                                                    "share_good": float((v > 0).mean()), "share_tie": float((v == 0).mean())}
        if name != "CONST":
            R["weights"] = {}
            for e in EVENTS:
                eff = _effects(specs[name]["theta"], e)
                exp = EXPECT[e]
                agree = {k: ("agree" if np.sign(eff[k]) == exp[k] else "disagree") if abs(eff[k]) > 0.05 else "unused"
                         for k in exp}
                top = sorted(eff, key=lambda k: -abs(eff[k]))[:6]
                R["weights"][e] = {"top": {k: round(eff[k], 3) for k in top}, "vs_expectation": agree}
        rep[name] = R
    rep["days"] = len(set(days))
    return rep


# ---------------------------------------------------------------------------------------------
# case studies
# ---------------------------------------------------------------------------------------------
def _case_seeds(rows):
    d = sorted(rows, key=lambda r: r["arms"]["ESC"]["is"] - r["B"])
    big = sorted(rows, key=lambda r: -(r["qty"] / max(r["depth5"], 1e-9)))
    rng = np.random.default_rng(0)
    pick = [("best", d[0]), ("median", d[len(d) // 2]), ("worst", d[-1]), ("largest_1", big[0]),
            ("largest_2", big[1]), ("random", rows[int(rng.integers(len(rows)))])]
    seen, out = set(), []
    for lab, r in pick:
        if r["seed"] not in seen:
            seen.add(r["seed"])
            out.append((lab, r["seed"]))
    return out


def plot_case(split, lab, seed, specs, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = L._setup(split)
    env = w["fw"].unwrapped
    env.impact_params = None
    b_is, _ = L._episode(w, w["base"], seed)
    is_bps, _, ex = _run(w, specs["ESC"], seed, trace=True)
    tr = np.array(ex.trace, dtype=float)
    t, mid, bid, ask, rest, mk, tk = tr.T
    T, i0 = env._ticks, env._episode_start
    s = env.side
    qi = np.array([s * (T[i0 + int(k)].bid_sizes[0] - T[i0 + int(k)].ask_sizes[0])
                   / max(T[i0 + int(k)].bid_sizes[0] + T[i0 + int(k)].ask_sizes[0], 1e-12) for k in t])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(t, bid, color="#2a78d6", lw=0.8, label="best bid")
    a1.plot(t, ask, color="#eb6834", lw=0.8, label="best ask")
    a1.step(t, rest, where="post", color="#0b0b0b", lw=1.4, label="our resting order")
    a1.scatter(t[mk > 0], (bid if s == 1 else ask)[mk > 0], s=18, color="#1e9e5a", zorder=4, label="maker fill")
    a1.scatter(t[tk > 0], (ask if s == 1 else bid)[tk > 0], s=26, marker="x", color="#c0392b", zorder=4,
               label="taker fill")
    col = {"chase": "#8d8b85", "catchup": "#7b3fbf", "deadline": "#c0392b"}
    for d in ex.dec:
        if d["event"] == "chase" and d["a"] == 0:
            continue                                   # plain re-pegs are visible in the order line
        a1.axvline(d["t"], color=col[d["event"]], lw=0.8, alpha=0.6)
        wait = ACTIONS[d["event"]][d["a"]]
        a1.text(d["t"], a1.get_ylim()[1], f"{d['event'][:5]}:{'wait ' + str(wait // 10) + 's' if wait else 'cross'}",
                rotation=90, fontsize=7, va="top", color=col[d["event"]])
        if wait:
            a1.axvspan(d["t"], d["t"] + wait, color=col[d["event"]], alpha=0.06)
    a1.legend(loc="lower left", fontsize=8, ncol=3)
    a1.set_ylabel("price")
    a1.set_title(f"{split} seed {seed} ({lab}): {'buy' if s == 1 else 'sell'}, ESC IS {is_bps:.2f} vs B {b_is:.2f} bps")
    a2.plot(t, qi, color="#52514e", lw=0.6)
    a2.axhline(0, color="#8d8b85", lw=0.6)
    a2.set_ylabel("queue imbalance\n(>0 against us)")
    a2.set_xlabel("ticks (100 ms)")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return {"label": lab, "seed": seed, "png": out_png, "esc_is": is_bps, "b_is": b_is,
            "decisions": [{k: d[k] for k in ("t", "event", "a", "p", "rest", "bid", "ask")}
                          | {"feat": dict(zip(FEATS, np.round(d["f"], 4).tolist()))} for d in ex.dec
                          if not (d["event"] == "chase" and d["a"] == 0)]}


def main(split, workers):
    if split == "val":
        v = os.path.exists(L.OUT["val"]) or (os.path.exists(L.OUT["tune"]) and not json.load(open(L.OUT["tune"]))["decision"]["winner"])
        if not v:
            raise SystemExit("val audit only after the single val run (or after tune showed no winner)")
    specs = _arm_specs()
    seeds = [SEED_AUDIT[split] + i for i in range(N_AUDIT)]
    t0 = time.time()
    with L._pool(workers) as pool:
        rows = pool.map(audit_seed, [(split, s, specs) for s in seeds], chunksize=1)
    rep = analyse(rows, specs)
    cases = [plot_case(split, lab, s, specs, f"{OUT_DIR}/{split}_{lab}_{s}.png") for lab, s in _case_seeds(rows)]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/{split}_summary.json", "w") as fo:
        json.dump({"report": rep, "cases": cases, "n": len(rows), "seconds": time.time() - t0}, fo, indent=1)
    with open(f"/tmp/review_checks/t7_audit_{split}_rows.json", "w") as fo:    # full decision logs (large)
        json.dump(rows, fo)
    print(json.dumps(rep, indent=1)[:6000])
    print("cases:", [(c["label"], c["seed"]) for c in cases], "done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
