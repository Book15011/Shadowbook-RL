"""T20: the Step 2 impact-environment ensemble (frozen from results/t20_impact_calib.json) and the speed-penalty
smoke check (FIT only, report only).

MEMBERS -- impact dict (+ env options) per member. E2 decides; the rest are robustness members:
  E0     no own impact
  E2     integrated I1, causal sigma / V (y refitted with them), depletion 0.3 s in historical coordinates
  E2x05 / E2x15   E2 at half / 1.5x amplitude
  E2x033 E2 at 0.33x amplitude (prereg 5.33 C4: the expanded envelope; a D2 environment)
  E2T    E2 counting taker fills only
  E3     E2 + bounded state multiplier (y refitted with it) + transient share / half-life (fitted, confounded)
  PW/PS  E2 + participation term, weak / strong (assumptions, NOT fitted: a = 0.25 / 1.0 bps per unit at 10%
         participation, beta 0.5, 20 s half-life, 2 BTC floor); never stacked with E3's transient
  E2NX   E2 with the sweep beyond the visible 20 levels at the deepest visible price (sweep-overlap bracket)

`speed`: arms SWEEP (hold, then the forced sweep takes everything at the horizon), TWAP, CONST3, R4 on fresh FIT
seeds, every member; reports each member's extra cost over E2 per arm, i.e. how much each speed-sensitive member
charges a fast execution relative to a slow one.
Usage: t20_members.py speed <workers> | analyse
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

CALIB = "results/t20_impact_calib.json"
_F = json.load(open(CALIB))["frozen_params"]
DEPL = 0.3
PW = {"a_bps": 0.25, "rho_ref": 0.1, "beta": 0.5, "half_life_s": 20.0, "floor_btc": 2.0}
PS = dict(PW, a_bps=1.0)
# E3's y is fitted to the 5-minute response; the simulator applies the transient part at once (review 2)
sys.path.insert(0, os.getcwd())
from src.envs.impact_state import transient_level_factor  # noqa: E402
_TLF = transient_level_factor(_F["transient"]["share"], _F["transient"]["half_life_s"])


def _e2(y=None, **kw):
    d = {"y": float(_F["y_causal"] if y is None else y), "count": "all", "charge": "integrated", "sv": "causal",
         "calib": CALIB, "depletion_half_life_s": DEPL, "depletion_coords": "historical"}
    d.update(kw)
    return d


MEMBERS = {
    "E0": (None, {}),
    "E2": (_e2(), {}),
    "E2x05": (_e2(0.5 * _F["y_causal"]), {}),
    "E2x15": (_e2(1.5 * _F["y_causal"]), {}),
    "E2x033": (_e2(0.33 * _F["y_causal"]), {}),   # prereg 5.33 C4 / 5.34 D2 (A4)
    "E2T": (_e2(count="taker"), {}),
    "E3": (_e2(_F["y_e3"] / _TLF, state=True, transient_share=_F["transient"]["share"],
               transient_half_life_s=_F["transient"]["half_life_s"]), {}),
    "PW": (_e2(participation=PW), {}),
    "PS": (_e2(participation=PS), {}),
    "E2NX": (_e2(), {"sweep_beyond": "last_level"}),
}
SPEED_MEMBERS = ("E0", "E2", "E3", "PW", "PS", "E2NX")
ARMS = ("SWEEP", "TWAP", "CONST3", "R4")
SEEDS = {"fita": (9_720_000, 20), "fitb": (9_520_000, 20)}
D = "/tmp/review_checks/t20"
RUNS = f"{D}/speed_runs.jsonl"
OUT = "results/t20_speed.json"


def set_member(env, name):
    from src.envs.market_impact import parse_impact
    imp, opts = MEMBERS[name]
    env.impact_params = parse_impact(imp)
    env.latency_ticks = 0
    env.sweep_beyond = opts.get("sweep_beyond", "extrapolate")
    p = env.impact_params
    env._impact_calib = json.load(open(p.calib))["frozen_params"] if p is not None and p.calib else None
    env._impact_state_cache = {}


def _sweep_arm(w, seed):
    """Hold everything, the forced sweep takes the whole order at the horizon (the fastest execution)."""
    from src.envs.lob_execution_env import ORDER_TYPE_HOLD
    import t16_r4_mech as M
    fw = w["fw"]
    fw.reset(seed=seed)
    env = fw.unwrapped
    while True:
        _, _, term, trunc, info = env.step(np.array([ORDER_TYPE_HOLD, 5, 0]))
        if term or trunc:
            break
    assert len(env._ticks) - env._episode_start == M.HZ
    return float(info["implementation_shortfall"].is_total_bps)


def _summ(env, is_bps):
    F = env._episode_fills
    q = env.qty_total
    a = {k: v / (env.arrival_price * q) * 1e4 for k, v in env._impact_acct.items()} if env._impact is not None else {}
    return {"is": is_bps, "q_m": sum(f["qty"] for f in F if f.get("is_maker")) / q,
            "q_f": sum(f["qty"] for f in F if f.get("forced")) / q,
            "q_beyond": sum(f["qty"] for f in F if f.get("beyond_depth")) / q,
            "qty": q, "arrival": env.arrival_price, "side": env.side, "acct": a}


def order_seed(task):
    import t16_r4_mech as M
    split, seed = task
    w = M.L._setup(split)
    env = w["fw"].unwrapped
    out = {"seed": seed, "split": split}
    orig = M._set
    try:
        M._set = lambda e, name: set_member(e, name)       # the harness's settings -> our members
        for mem in SPEED_MEMBERS:
            M.SETS[mem] = (mem, 0)
            r = {}
            for arm in ARMS:
                if arm == "SWEEP":
                    set_member(env, mem)
                    is_bps = _sweep_arm(w, seed)
                    day = None
                else:
                    day, o = M._arm(w, seed, mem, arm)
                    is_bps = o["is"]
                r[arm] = _summ(env, is_bps) | {"day": day}
            out[mem] = r
        # same order in every arm and member
        keys = {(round(out[m][a]["qty"], 9), round(out[m][a]["arrival"], 4), out[m][a]["side"])
                for m in SPEED_MEMBERS for a in ARMS}
        assert len(keys) == 1, keys
    finally:
        M._set = orig
        set_member(env, "E0")
    return out


def speed(workers):
    import t15_risk as T
    os.makedirs(D, exist_ok=True)
    tasks = [(sp, s0 + i) for sp, (s0, n) in SEEDS.items() for i in range(n)]
    T._drive(RUNS, tasks, order_seed, workers)


def analyse():
    rows = [json.loads(line) for line in open(RUNS)]
    res = {"n_orders": len(rows), "members": {m: MEMBERS[m][0] for m in SPEED_MEMBERS}}
    tab = {}
    for mem in SPEED_MEMBERS:
        t = {}
        for arm in ARMS:
            x = np.array([r[mem][arm]["is"] for r in rows])
            d = x - np.array([r["E2"][arm]["is"] for r in rows])
            t[arm] = {"mean_is": round(float(x.mean()), 3), "minus_E2": round(float(d.mean()), 3),
                      "minus_E2_se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 3),
                      "maker_share": round(float(np.mean([r[mem][arm]["q_m"] for r in rows])), 3),
                      "forced_share": round(float(np.mean([r[mem][arm]["q_f"] for r in rows])), 3),
                      "beyond_depth_share": round(float(np.mean([r[mem][arm]["q_beyond"] for r in rows])), 3),
                      "part_bps": round(float(np.mean([r[mem][arm]["acct"].get("part", 0.0) for r in rows])), 3),
                      "impact_integral_bps": round(float(np.mean([r[mem][arm]["acct"].get("integral", 0.0) for r in rows])), 3)}
        # speed penalty: extra cost over E2 of the fastest (SWEEP) / front-loaded (R4) vs slower schedules
        g = lambda a: np.array([r[mem][a]["is"] - r["E2"][a]["is"] for r in rows])
        t["penalty_SWEEP_minus_TWAP"] = round(float((g("SWEEP") - g("TWAP")).mean()), 3)
        t["penalty_R4_minus_CONST3"] = round(float((g("R4") - g("CONST3")).mean()), 3)
        t["penalty_R4_minus_CONST3_se"] = round(float((g("R4") - g("CONST3")).std(ddof=1) / np.sqrt(len(rows))), 3)
        tab[mem] = t
    res["by_member"] = tab
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "speed":
        speed(int(sys.argv[2]))
    else:
        analyse()
