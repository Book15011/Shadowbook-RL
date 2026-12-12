"""A4 Pillar 1 (prereg sections 4 and 11; F2 `pillar1`): the simulator's execution mechanics against hftbacktest 2.4.4, on
FIT-a, impact off. Deterministic replays; no claim about real fill rates. Choices of the frozen text: A-19 in
docs/a4_inventory.md.

Order sets (F2): 316 starts x { market 0.5 / 2 / 5 / 10 / 20 BTC; passive at the touch 1 / 5 BTC, read after 10 / 60 / 300 s;
  TWAP and CONST3 parents of 5 / 20 / 50 BTC over 3,000 snapshots } x latency 0 / 100 ms.
Open loop: the env runs each order once (E0, configs/system_v3.yaml). Every order message its venue accepted is logged
  (send time, kind, price, quantity; cancels) and the same messages are sent to hftbacktest. So a difference comes from
  matching, queue or data handling (in `sent` also from latency), never from a policy reacting to a different fill.
  A message is cut to what hftbacktest's parent still needs; what is left at the end is swept on its book (as the env does).
hftbacktest: partial_fill_exchange; constant order latency (entry L, response 0); fees 2.0 / 5.5 bp; queue models
  pow1 = power_prob(1): share of a cancel ahead of us = our share of the queue, the env's own rule while the level is visible
         (PRIMARY, like for like),
  log  = log_prob (the library's other probabilistic form), risk = risk_adverse (a cancel moves us only when the displayed
         size falls below the queue ahead of us: the bracket).
  100 ms: the message is sent 100 ms before the snapshot at which the env lets it arrive, so both sides meet the same book
  (PRIMARY, like for like; it takes the arrival snapshot from the env, so it does not test latency). Sensitivity `sent` (pow1): sent at the env's decision snapshot, 100 ms before it arrives. Steps
  are 63-400 ms, and hftbacktest's book moves only at snapshots, so an order that arrives 100 ms after the decision, in a
  longer step, rests on a book 100 ms old, even if the tape has already traded through its price.
  Takers are immediate-or-cancel limits at the last level visible at the snapshot they meet (the env takes the 20 visible
  levels only; the library's MARKET type scans 100 ticks only). Sensitivity `beyond_visible` (pow1, 0 ms): a far price
  instead, so that levels which left the visible range are taken at their last size; the result then depends on how long
  the book was built up before the start (here 2 snapshots).
  The return code of every step is checked: 2.4.4 stops for good (InvalidOrderStatus) when the volume that reaches a
  resting order equals its remainder exactly and another trade follows. Resting orders are sent 1.5e-6 BTC larger, which
  avoids the equality; the extra is never counted as a fill. score() refuses any run with an error code.
  Known differences that remain: within one snapshot step the env applies cancels before trades, hftbacktest trades before
  cancels; a trade through our price, a crossed book, or a limit that is marketable on arrival fills hftbacktest's whole
  order, the env's order only up to the volume there; the env freezes the queue while its level is out of view (and starts it
  at the median level size for an order that arrives out of view), hftbacktest re-estimates it when the level returns; an end sweep larger than the
  visible book is priced beyond it by the env's extrapolation, here at the last visible level; the env cancels a remainder
  below 0.1% of the parent before it credits the last interval's trades, the log has that cancel after them (`dust_cancels`).
  Its account state is not used: 2.4.4 books only the last piece of a multi-level or partial fill there. Quantities come from
  the order records; a taker order's cost is its walk over hftbacktest's own book, checked against the last level reported.
  Fees: the same formula on both sides; the library's own fee is checked on single-piece fills (self-test) only.
Data for hftbacktest: differences between the project's 20-level snapshots (deletions first; a level that was traded is
  re-sent; a level that leaves the visible range keeps its last size, so that the queue of an order resting there is not
  reset) and the tape (RPI trades dropped, as in the env) at each trade's own time, before a snapshot with the same time.
Metrics per order (env minus hftbacktest): implementation shortfall with fees (bp of arrival value; fees on the traded
  value on both sides; the env itself charges them on quantity at the arrival price, and that gap is reported; what is
  unfilled is marked at the mid, so a difference in filled share is part of it); maker share of the parent; filled share;
  time of the first and of the last fill (hftbacktest's times rounded up to the snapshot at which the env can see them);
  queue at the first fill = volume traded at our price since arrival, over the size displayed there at arrival (hftbacktest
  does not expose its queue position, so this only restates the time of the first fill in queue units).
Materiality (section 11): |mean IS difference| >= 0.10 bp with its 95% CI excluding 0, or |maker-share difference| >= 2
  percentage points. It is applied to every configuration. CIs: day bootstrap, 2,000 resamples, seed 20261209.
usage: p1_crosscheck.py env <out dir> <workers> [n days]      (.venv)
       p1_crosscheck.py selftest | hft <out dir> <workers>     (hftbtenv)
       p1_crosscheck.py score <out dir> <out json>             (.venv)
"""
import glob
import hashlib
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

F2, F2_MD5 = "results/sim/f2_frozen.json", "9358a0152bdfc93cc42fc68540fb29d3"
L2 = "data/raw_l2_bybit_numeric/BTCUSDT/l2-BTCUSDT-{d}.npzst"
TAPE = "data/raw_trades_bybit/BTCUSDT/trades-{d}.npz"
H, PRE, POST, TICK = 3000, 2, 3, 0.1
MKT, PASS, PAR = (0.5, 2.0, 5.0, 10.0, 20.0), (1.0, 5.0), (5.0, 20.0, 50.0)
HOLD = (100, 600, 3000)                                   # snapshots: 10, 60, 300 s
PARENTS = [("market", q) for q in MKT] + [("passive", q) for q in PASS] + [(f, q) for f in ("twap", "const3") for q in PAR]
LATS = (0, 1)
CFGS = [(0, "pow1", ""), (0, "log", ""), (0, "risk", ""), (1, "pow1", ""), (1, "log", ""), (1, "risk", ""),
        (1, "pow1", "sent"), (0, "pow1", "beyond_visible")]
PAD = 1.5e-6                                              # BTC, 1.5 lots
STATS = ("taker_orders", "walk_mismatches", "refused_requests", "skipped_messages", "error_codes", "first_error_code",
         "first_error_snapshot", "cancels_sent_again")
MAKER, TAKER = 2.0, 5.5
SEED, NB = 20261209, 2000
EPS = 1e-9
CODE = ("scripts/sim/p1_crosscheck.py", "scripts/sim/d2_intervention.py", "benchmarks/t20_members.py",
        "benchmarks/t16_r4_mech.py", "src/agents/scripted_l3.py", "scripts/phase2a_sanity_suite.py",
        "src/envs/lob_execution_env.py", "src/envs/matching_engine.py", "configs/system_v3.yaml", F2,
        "benchmarks/t15_risk.py", "benchmarks/t9_headroom.py", "benchmarks/t9_diag.py", "benchmarks/t7_learn.py",
        "src/envs/wrappers.py", "src/envs/env_config.py", "src/envs/reward.py", "src/train/train_l2_system.py",
        "src/data/l2_numeric_format.py", "src/envs/market_impact.py", "src/envs/impact_state.py", "src/envs/l2_reward.py",
        "src/agents/event_executor.py", "src/agents/exec_features.py", "benchmarks/t8_predict.py")


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


# =============================================================================================== env side
class Log:
    """Order messages and fills of one env episode, read off the env's own state around each step (no change to it)."""

    def __init__(self, env, lat, le):
        self.env, self.lat, self.le = env, lat, le
        self.msgs, self.fills = [], []                    # (send offset, kind 0 cancel / 1 taker / 2 limit, px, qty, target)
        self.cur, self.trims, self.dust, self.walks, self.arr, self.sweeping = None, 0, 0, [], [], False
        self.walk0 = le.walk_market_fill
        self.step0, self.sweep0, self.arr0 = env.step, env._sweep_fills, env._apply_arrival

        def walk(q, p, s):
            out = self.walk0(q, p, s)
            if not self.sweeping:
                self.walks.append((float(q), float(out[1])))
            return out

        def sweep(*a):
            self.sweeping = True
            try:
                return self.sweep0(*a)
            finally:
                self.sweeping = False

        def arrival(o, tick, flags):
            self.arr.append(o)
            return self.arr0(o, tick, flags)
        le.walk_market_fill = walk
        env._sweep_fills, env._apply_arrival, env.step = sweep, arrival, self.step

    def close(self):
        self.le.walk_market_fill = self.walk0
        for k in ("_sweep_fills", "_apply_arrival", "step"):
            self.env.__dict__.pop(k, None)

    def step(self, a):
        env = self.env
        i, off = env._tick_idx, env._tick_idx - env._episode_start
        r0 = env._resting
        rem0 = r0.own_qty_remaining if r0 is not None else 0.0
        n0 = len(env._episode_fills)
        self.walks, self.arr = [], []
        out = self.step0(a)
        new = env._episode_fills[n0:]
        mk = 0.0
        for f in new:
            fo = bool(f.get("forced"))
            self.fills.append((H - 1 if fo else off, f["price"], f["qty"], bool(f["is_maker"]), fo, bool(f.get("beyond_depth"))))
            mk += f["qty"] if f["is_maker"] else 0.0
        r1, last = env._resting, bool(out[2] or out[3])
        placed = r1 is not None and env._resting_placed_tick_idx == i
        if r0 is not None and not placed and r1 is not None and r1.own_qty_remaining < rem0 - mk - EPS:
            self.trims += 1
        if r0 is not None and rem0 - mk > EPS and (placed or (r1 is None and not last) or (r1 is None and self.walks)):
            self.msgs.append((off - self.lat, 0, 0.0, 0.0, self.cur))
            self.dust += r1 is None and not self.walks and rem0 - mk < 1e-3 * env.qty_total
        assert len(self.walks) <= 1 and len(self.arr) <= 1, "more than one order in a step"
        kind = self.arr[0]["kind"] if self.arr else ("market" if self.walks else "passive")
        assert kind in ("market", "passive"), kind        # these policies send no immediate-or-cancel limit
        taken = self.walks[0][0] - self.walks[0][1] if self.walks else 0.0
        if kind == "market" and self.walks:
            assert not placed
            self.msgs.append((off - self.lat, 1, 0.0, self.walks[0][0], -1))
        elif placed or self.walks:
            px = env._resting_price if placed else self.arr[0]["price"]
            self.msgs.append((off - self.lat, 2, float(px), taken + (r1.own_qty_remaining if placed else 0.0), -1))
            self.cur = len(self.msgs) - 1
        return out


def env_episode(w, s0, side, fam, qty, lat, seed):
    import src.envs.lob_execution_env as LE
    import t15_risk as T
    import t16_r4_mech as M
    import t20_members as TM
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    fw = w["fw"]
    env = fw.unwrapped
    TM.set_member(env, "E0")
    env.fixed_qty_btc, env.latency_ticks = float(qty), lat
    env._pin, env._pin_rng = (s0, side), None
    log = Log(env, lat, LE)
    isr = None
    try:
        if fam in ("market", "passive"):
            fw.reset(seed=seed)
            env._ceiling_cap = lambda: math.inf
            act = [LE.ORDER_TYPE_MARKET if fam == "market" else LE.ORDER_TYPE_LIMIT, 5, 4]
            _, _, te, tr, _ = env.step(np.array(act))
            for _ in range(lat if fam == "market" else H):
                if te or tr:
                    break
                _, _, te, tr, _ = env.step(np.array([LE.ORDER_TYPE_HOLD, 5, 0]))
        elif fam == "twap":
            env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
            isr = run_episode(env, T._TagPol(TWAPPolicy(n_slices=10)), seed=seed, horizon_ticks=H)["is_result"]
        else:
            ex = M.MEx(env, w["window"])
            fw.l3_model = ex
            try:
                fw.reset(seed=seed)
                ex.reset()
                while True:
                    _, _, te, tr, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
                    if te or tr:
                        break
            finally:
                fw.l3_model = w["base"]
            isr = info["implementation_shortfall"]
    finally:
        log.close()
        env.latency_ticks = 0
        env.__dict__.pop("_ceiling_cap", None)
    assert env.side == side and env.qty_total == qty
    f = [x for x in log.fills if not (fam in ("market", "passive") and x[4])]   # no end sweep in these families
    return {"msgs": log.msgs, "fills": f, "trims": log.trims, "dust": int(log.dust), "arrival": float(env.arrival_price),
            "ts0": int(env._ticks[env._episode_start].ts), "env_is": None if isr is None else float(isr.is_total_bps),
            "env_fees": None if isr is None else float(isr.fees_bps)}


def env_day(a):
    import d2_intervention as D2
    from src.data.l2_numeric_format import read_day
    day, starts, od = a
    t0 = time.time()
    assert "2025-02-01" <= day <= "2025-04-30"
    L = read_day(L2.format(d=day))
    ts = np.asarray(L["ts"], np.int64)
    with np.load(TAPE.format(d=day)) as z:
        k = z["rpi"] == 0
        tape = {q: np.asarray(z[q][k]) for q in ("ts_01ms", "side", "pkey", "size")}
    w = D2._fw("FITA", day, H)
    recs = []
    for sid, st in starts:
        s0, side = int(st["k_start"]), int(st["side"])
        assert len(ts) == st["n_snap_day"]
        a_, b_ = s0 - PRE, s0 + H + POST
        j0, j1 = np.searchsorted(tape["ts_01ms"], ts[[a_, b_ - 1]] * 10, side="right")
        win = {"ts": ts[a_:b_], **{q: np.rint(np.asarray(L[f"{q}_prices"][a_:b_], float) / TICK).astype(np.int64) for q in ("bid", "ask")},
               **{f"{q}_sz": np.asarray(L[f"{q}_sizes"][a_:b_], float) for q in ("bid", "ask")},
               "mid": np.asarray(L["mid_price"][a_:b_], float), "tt": tape["ts_01ms"][j0:j1].astype(np.int64),
               "tside": tape["side"][j0:j1].astype(np.int64), "tkey": tape["pkey"][j0:j1].astype(np.int64),
               "tsz": tape["size"][j0:j1].astype(float)}
        runs = {(lat, f, q): env_episode(w, s0, side, f, q, lat, 9_400_000 + sid) for lat in LATS for f, q in PARENTS}
        assert all(r["ts0"] == ts[s0] for r in runs.values())
        recs.append({"id": sid, "day": day, "side": side, "win": win, "runs": runs})
    with open(f"{od}/env_{day}.pkl", "wb") as fh:
        pickle.dump(recs, fh, protocol=4)
    return day, len(recs), round(time.time() - t0, 1)


def env_main(od, workers, ndays=None):
    assert md5(F2) == F2_MD5 and np.__version__ == "1.26.4"
    P = json.load(open(F2))["pillar1"]
    assert len(P["starts"]) == 316 and P["families"]["market"]["size_btc"] == list(MKT) and P["latency_ms"] == [0, 100] \
        and P["families"]["passive_touch"] == {"size_btc": list(PASS), "hold_s": [10, 60, 300]} \
        and all(P["families"][f]["parent_btc"] == list(PAR) and P["families"][f]["episode_ticks"] == H for f in ("twap", "const3"))
    by = {}
    for i, s in enumerate(P["starts"]):
        by.setdefault(s["day"], []).append((i, s))
    days = sorted(by)
    if ndays:
        days = days[:: max(1, len(days) // int(ndays))][:int(ndays)]
    os.makedirs(od, exist_ok=True)
    assert not glob.glob(f"{od}/*.pkl"), "output folder is not empty"
    with ProcessPoolExecutor(int(workers)) as ex:
        for r in ex.map(env_day, [(d, by[d], od) for d in days]):
            print(*r, flush=True)
    json.dump({"days": days, "code_md5": {p: md5(p) for p in CODE}, "numpy": np.__version__}, open(f"{od}/env_meta.json", "w"), indent=1)


# =============================================================================================== hftbacktest side
def build_events(win):
    """Depth differences and trades as hftbacktest events (a list in time order)."""
    from hftbacktest import BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT
    from hftbacktest.types import event_dtype
    D, T = EXCH_EVENT | LOCAL_EVENT | DEPTH_EVENT, EXCH_EVENT | LOCAL_EVENT | TRADE_EVENT
    sd = {1: BUY_EVENT, -1: SELL_EVENT}
    ts, b = win["ts"], np.searchsorted(win["tt"], win["ts"] * 10, side="right")
    live = {1: {}, -1: {}}
    R = []
    for k in range(len(ts)):
        t = int(ts[k]) * 1_000_000
        traded = set()
        if k:
            for j in range(b[k - 1], b[k]):
                key = int(win["tkey"][j])
                traded.add(key)
                R.append((T | sd[int(win["tside"][j])], int(win["tt"][j]) * 100_000, key, win["tsz"][j]))
        new = {}
        for s, q in ((1, "bid"), (-1, "ask")):
            m = win[f"{q}_sz"][k] > 0
            P = win[q][k][m]
            new[s] = dict(zip(P.tolist(), win[f"{q}_sz"][k][m].tolist()))
            far = P.min() if s == 1 else P.max()
            for p in [p for p in live[s] if (p >= far if s == 1 else p <= far) and p not in new[s]]:
                R.append((D | sd[s], t, p, 0.0))
                del live[s][p]
        for s in (1, -1):
            for p, q in new[s].items():
                if live[s].get(p) != q or p in traded:
                    R.append((D | sd[s], t, p, q))
                    live[s][p] = q
    e = np.zeros(len(R), event_dtype)
    ev, t, p, q = zip(*R)
    e["ev"], e["exch_ts"], e["px"], e["qty"] = np.array(ev, np.uint64), t, np.array(p) * TICK, q
    e["local_ts"] = e["exch_ts"]
    assert np.all(np.diff(e["exch_ts"]) >= 0)
    return e


_PLAY = None


def player():
    """The compiled replay loop (compiled once per process)."""
    global _PLAY
    if _PLAY is not None:
        return _PLAY
    from hftbacktest import GTC, LIMIT
    from hftbacktest.order import IOC
    from numba import njit

    @njit
    def walk(d, side, cap, qty, rest_at_cap):
        """Value of `qty` taken from the book d on the opposite side, up to price tick cap (included). rest_at_cap is
        hftbacktest's rule for a resting-type order that is marketable: what is left is filled at cap (a buy skips the
        size shown at cap and fills all of the rest there at once; a sell takes that size first)."""
        v, rem, lp, lq = 0.0, qty, 0, 0.0
        t = d.best_ask_tick if side > 0 else d.best_bid_tick
        while rem > 1e-9:
            if (side > 0 and (t > cap or (rest_at_cap and t == cap))) or (side < 0 and t < cap):
                break
            q = d.ask_qty_at_tick(t) if side > 0 else d.bid_qty_at_tick(t)
            if q > 0:
                x = min(q, rem)
                v += x * t
                rem -= x
                lp, lq = t, x
            t += side
        if rem > 1e-9 and rest_at_cap:
            v += rem * cap
            lp, lq, rem = cap, rem, 0.0
        return v, rem, lp, lq

    @njit
    def play(h, stops, grid, mt, mk, mp, ms, mpx, mq, mtg, lat, parQ, parS, sweep, swcap):
        nm, npar, ng = len(mt), len(parQ), len(grid)
        out = np.zeros((npar, ng, 4))                      # maker qty, maker value, taker qty, taker value (price ticks)
        fin = np.zeros((npar, 4))                          # swept qty, value, beyond the book, last level tick
        st, lv, filled = np.zeros(nm, np.int64), np.zeros(nm), np.zeros(npar)
        need, again = np.zeros(nm), np.zeros(nm, np.int64)  # what each order still has to fill; cancels to send again
        stat = np.zeros(8, np.int64)                       # STATS
        h.elapse(0)
        mi = 0
        for s in stops:
            for rnd in range(2):
                if rnd == 0:
                    rc = h.elapse(s - h.current_timestamp) if s > h.current_timestamp else 0
                    if rc > 1:                             # 1 = end of the data
                        stat[4] += 1
                        if stat[5] == 0:
                            stat[5], stat[6] = rc, np.searchsorted(grid, s)
                    d = h.depth(0)
                else:
                    sent = False
                    while mi < nm and mt[mi] == s:
                        p = mp[mi]
                        if mk[mi] == 0:
                            if st[mtg[mi]] == 1 and h.cancel(0, mtg[mi] + 1, False) != 0:
                                stat[2] += 1
                                again[mtg[mi]] = 1         # refused while the order itself is in flight
                        else:
                            q = min(mq[mi], parQ[p] - filled[p])
                            if q <= 1e-9:
                                st[mi] = 2
                                stat[3] += 1
                            else:
                                if mk[mi] == 1:
                                    if mpx[mi] == 0:       # beyond_visible
                                        mpx[mi] = d.best_ask_tick + 20000 if ms[mi] > 0 else d.best_bid_tick - 20000
                                    tif, sz = IOC, q
                                else:
                                    tif, sz = GTC, q + PAD
                                if ms[mi] > 0:
                                    r = h.submit_buy_order(0, mi + 1, mpx[mi] * 0.1, sz, tif, LIMIT, False)
                                else:
                                    r = h.submit_sell_order(0, mi + 1, mpx[mi] * 0.1, sz, tif, LIMIT, False)
                                stat[2] += r != 0
                                st[mi], lv[mi], need[mi] = 1, sz, q
                        sent = True
                        mi += 1
                    if not (sent and lat == 0):
                        break
                    rc = h.elapse(0)
                    if rc > 1:
                        stat[4] += 1
                        if stat[5] == 0:
                            stat[5], stat[6] = rc, np.searchsorted(grid, s)
                g = np.searchsorted(grid, s)
                for i in range(mi):
                    if st[i] != 1:
                        continue
                    o = h.orders(0).get(i + 1)
                    if o is None or o.status == 0:
                        continue
                    if again[i] == 1 and h.cancel(0, i + 1, False) == 0:
                        again[i] = 0
                        stat[7] += 1
                    dq = min(lv[i] - o.leaves_qty, need[i])
                    if dq > 1e-12:
                        p = mp[i]
                        if o.arr[0].maker:
                            out[p, g, 0] += dq
                            out[p, g, 1] += dq * mpx[i]
                        else:
                            v, rem, lp, lq = walk(d, ms[i], mpx[i], dq, mk[i] == 2)
                            stat[0] += 1
                            if abs(rem) > 1e-6 or lp != o.exec_price_tick or abs(lq - o.exec_qty) > 2 * PAD:
                                stat[1] += 1
                            out[p, g, 2] += dq
                            out[p, g, 3] += v
                        filled[p] += dq
                        need[i] -= dq
                        lv[i] = o.leaves_qty
                        if need[i] <= 1e-9:
                            st[i] = 2
                    if o.status == 2 or o.status == 3 or o.status == 4:
                        st[i] = 2
        for p in range(npar):
            rem = parQ[p] - filled[p]
            if sweep[p] and rem > 1e-9:
                far = swcap
                if far == 0:
                    far = d.best_ask_tick + 20000 if parS[p] > 0 else d.best_bid_tick - 20000
                v, left, lp, lq = walk(d, parS[p], far, rem, False)
                fin[p, 0], fin[p, 1], fin[p, 2], fin[p, 3] = rem, v + left * lp, left, float(lp)
        fee = h.state_values(0).fee
        h.close()
        return out, fin, stat, fee
    _PLAY = play
    return play


def hft_run(ev, win, orders, side, lat, queue, variant=""):
    """orders: list of (Q, messages, swept at the end?). Offsets in the messages count from the window's snapshot PRE."""
    from hftbacktest import BacktestAsset, HashMapMarketDepthBacktest
    assert variant in ("", "sent", "beyond_visible")
    MS = 1_000_000
    tn = np.asarray(win["ts"], np.int64) * MS
    grid = tn[PRE:PRE + H]
    L = lat * 100 * MS
    q = "ask" if side > 0 else "bid"
    pxs = np.where(win[f"{q}_sz"] > 0, win[q], -1 if side > 0 else 1 << 40)
    last = pxs.max(1) if side > 0 else pxs.min(1)          # the last visible opposite level at every snapshot
    M = []
    base = []
    for p, (_, msgs, _) in enumerate(orders):
        base.append(len(M))
        for k, (off, kind, px, q, tg) in enumerate(msgs):
            t = grid[off] if variant == "sent" else grid[off + lat] - L
            tick = int(round(px / TICK))
            if kind == 1:                                  # a taker: its price is the last level visible when it arrives
                tick = 0 if variant == "beyond_visible" else int(last[np.searchsorted(tn, t + L, side="right") - 1])
            M.append((int(t), len(M), kind, p, tick, q, base[p] + tg if tg >= 0 else -1))
    o = sorted(range(len(M)), key=lambda i: (M[i][0], i))
    new = {old: i for i, old in enumerate(o)}
    M = [M[i] for i in o]
    c = lambda j, t: np.array([m[j] for m in M], t)        # noqa: E731
    tg = np.array([new[m[6]] if m[6] >= 0 else -1 for m in M], np.int64)
    mt = c(0, np.int64)
    stops = np.unique(np.concatenate([grid, mt, mt + L]))
    stops = stops[stops <= grid[-1]]
    a = BacktestAsset().data([ev]).linear_asset(1.0).constant_order_latency(L, 0)
    a = {"pow1": lambda: a.power_prob_queue_model(1.0), "log": lambda: a.log_prob_queue_model(),
         "risk": lambda: a.risk_adverse_queue_model()}[queue]()
    a = a.partial_fill_exchange().trading_value_fee_model(MAKER * 1e-4, TAKER * 1e-4).tick_size(TICK).lot_size(1e-6)
    out, fin, stat, fee = player()(HashMapMarketDepthBacktest([a]), stops, grid, mt, c(2, np.int64), c(3, np.int64),
                              np.full(len(M), side, np.int64), c(4, np.int64), c(5, float), tg, L,
                              np.array([q for q, _, _ in orders], float), np.full(len(orders), side, np.int64),
                              np.array([s for _, _, s in orders]), 0 if variant == "beyond_visible" else int(last[PRE + H - 1]))
    res = []
    for p in range(len(orders)):
        k = np.nonzero(out[p].any(1))[0]
        res.append({"off": k.astype(np.int32), "f": out[p][k], "sweep": fin[p]})
    return res, stat, fee


def hft_day(a):
    f, od = a
    t0 = time.time()
    recs = pickle.load(open(f, "rb"))
    out = []
    for r in recs:
        ev = build_events(r["win"])
        res = {}
        for lat, q, vn in CFGS:
            od_ = [(Q, r["runs"][(lat, f_, Q)]["msgs"], f_ in ("twap", "const3")) for f_, Q in PARENTS]
            z, stat, _ = hft_run(ev, r["win"], od_, r["side"], lat, q, vn)
            res[(lat, q, vn)] = {"orders": dict(zip(PARENTS, z)), "stat": stat.tolist()}
        out.append({"id": r["id"], "events": len(ev), "res": res})
    g = f"{od}/hft_" + os.path.basename(f)[4:]
    with open(g, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    return os.path.basename(f), len(out), round(time.time() - t0, 1)


def hft_main(od, workers):
    import hftbacktest
    import numba
    assert hftbacktest.__version__ == "2.4.4"
    fs = sorted(glob.glob(f"{od}/env_2025-*.pkl"))
    with ProcessPoolExecutor(int(workers)) as ex:
        for r in ex.map(hft_day, [(f, od) for f in fs]):
            print(*r, flush=True)
    json.dump({"hftbacktest": hftbacktest.__version__, "numpy": np.__version__, "numba": numba.__version__,
               "python": sys.version.split()[0], "code_md5": md5(os.path.join(HERE, "p1_crosscheck.py")),
               "env_files_md5": {os.path.basename(f): md5(f) for f in fs}},
              open(f"{od}/hft_meta.json", "w"), indent=1)


def selftest():
    """Small books with answers worked out by hand. Prices in ticks; snapshots every 100 ms from t = 1,000 ms."""
    n = PRE + H + POST
    ts = 1000 + 100 * np.arange(n)

    def mk(bid, ask, changes=(), trades=()):
        """bid / ask: {tick: size} (three levels); changes: (offset, side, {tick: size}) from that offset on."""
        W = {"ts": ts}
        for s, q, b in ((1, "bid", bid), (-1, "ask", ask)):
            lv = [dict(b) for _ in range(n)]
            for off, sd, nb in changes:
                if sd == s:
                    for k in range(PRE + off, n):
                        lv[k] = dict(nb)
            W[q] = np.array([sorted(x, reverse=s == 1) for x in lv], np.int64)
            W[f"{q}_sz"] = np.array([[x[p] for p in sorted(x, reverse=s == 1)] for x in lv], float)
        tr = sorted(trades)
        W.update(tt=np.array([int((ts[PRE] + t) * 10) for t, *_ in tr], np.int64), tside=np.array([s for _, s, _, _ in tr], np.int64),
                 tkey=np.array([p for _, _, p, _ in tr], np.int64), tsz=np.array([q for *_, q in tr], float))
        return W
    B, A = {999: 5.0, 998: 7.0, 997: 9.0}, {1000: 1.0, 1001: 2.0, 1002: 3.0}

    def go(W, side, Q, msgs, lat=0, queue="pow1", sweep=False, variant="", refused=0):
        res, stat, _ = hft_run(build_events(W), W, [(Q, msgs, sweep)], side, lat, queue, variant)
        assert stat[1] == 0 and stat[2] == refused == stat[7] and stat[4] == 0, stat
        r = res[0]
        return {int(k): [round(float(x), 6) for x in v] for k, v in zip(r["off"], r["f"])}, [round(float(x), 6) for x in r["sweep"]], stat
    buy = lambda q, off=0: [(off, 1, 0.0, q, -1)]          # noqa: E731
    rest = lambda px, q, off=0: [(off, 2, px, q, -1)]      # noqa: E731
    W = mk(B, A)
    assert go(W, 1, 2.5, buy(2.5))[0] == {0: [0, 0, 2.5, 1000 + 1.5 * 1001]}                        # walk up
    assert go(W, -1, 6.0, buy(6.0))[0] == {0: [0, 0, 6.0, 5 * 999 + 998]}                           # walk down
    assert go(W, 1, 10.0, buy(10.0))[0] == {0: [0, 0, 6.0, 1000 + 2 * 1001 + 3 * 1002]}             # more than the book
    r = go(W, 1, 10.0, [], sweep=True)                                                              # end sweep beyond the book
    assert r[0] == {} and r[1] == [10.0, 1000 + 2 * 1001 + 3 * 1002 + 4 * 1002, 4.0, 1002]
    # queue of 5: trades of 3 and 4 leave 2 for us; the book shows 2, then 1; a trade through our price fills the rest
    q_ = [(150, -1, 999, 3.0), (250, -1, 999, 4.0), (350, -1, 998, 0.1)]
    W = mk(B, A, [(2, 1, {999: 2.0, 998: 7.0, 997: 9.0}), (3, 1, {999: 1.0, 998: 7.0, 997: 9.0})], q_)
    for m in ("pow1", "log", "risk"):
        assert go(W, 1, 5.0, rest(99.9, 5.0), queue=m)[0] == {3: [2.0, 2 * 999, 0, 0], 4: [3.0, 3 * 999, 0, 0]}, m
    # 5 ahead, 5 join behind, 4 of 10 cancelled without a trade, then 4 trade. pow1: 5 - 4 x 5/10 = 3 ahead -> 1 for us.
    # log: equal halves, also 3 -> 1. risk: the cancel moves nothing until the displayed size falls below 5 -> none for us
    W = mk(B, A, [(1, 1, {999: 10.0, 998: 7.0, 997: 9.0}), (2, 1, {999: 6.0, 998: 7.0, 997: 9.0})], [(250, -1, 999, 4.0)])
    assert go(W, 1, 5.0, rest(99.9, 5.0))[0] == {3: [1.0, 999, 0, 0]}
    assert go(W, 1, 5.0, rest(99.9, 5.0), queue="log")[0] == {3: [1.0, 999, 0, 0]}
    assert go(W, 1, 5.0, rest(99.9, 5.0), queue="risk")[0] == {}
    # uneven: 5 ahead of us, 15 join behind; 4 of 20 cancelled. pow1 removes 4 x 5/20 = 1 from the queue ahead -> 4 left
    W = mk(B, A, [(1, 1, {999: 20.0, 998: 7.0, 997: 9.0}), (2, 1, {999: 16.0, 998: 7.0, 997: 9.0})], [(250, -1, 999, 4.5)])
    assert go(W, 1, 5.0, rest(99.9, 5.0))[0] == {3: [0.5, 499.5, 0, 0]}
    pb = math.log(16) / (math.log(16) + math.log(6))                                                # log: share from behind
    x = 4.5 - (5 - 4 * (1 - pb))
    assert abs(go(W, 1, 5.0, rest(99.9, 5.0), queue="log")[0][3][0] - round(x, 6)) < 2e-6
    # the same rule in the env's own code
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from src.envs.matching_engine import QueueState, update_queue
    s = update_queue(QueueState(5.0, 5.0), v_trade=0.0, v_cancel=4.0, q_p_before=20.0)
    assert abs(s.q_ahead - 4.0) < 1e-12 and abs(update_queue(s, v_trade=4.5, v_cancel=0.0, q_p_before=16.0).filled_qty - 0.5) < 1e-12
    # a level traded and refilled within one step shows no change: the trade alone must move the queue
    W = mk(B, A, [], [(150, -1, 999, 4.0), (250, -1, 999, 2.0)])
    assert go(W, 1, 5.0, rest(99.9, 5.0))[0] == {3: [1.0, 999, 0, 0]}
    # latency: sent at 0, arrives at 100 ms and meets that snapshot's book
    W = mk(B, A, [(1, -1, {1003: 2.0, 1004: 2.0, 1005: 2.0})])
    assert go(W, 1, 1.0, buy(1.0), lat=1)[0] == {1: [0, 0, 1.0, 1003]}
    assert go(W, 1, 1.0, buy(1.0), lat=1, variant="sent")[0] == {1: [0, 0, 1.0, 1003]}
    # a limit that is marketable on arrival: hftbacktest fills all of it at once, the rest at the limit price
    W = mk(B, A, [(1, -1, {998: 1.0, 999: 1.0, 1000: 1.0}), (1, 1, {997: 9.0, 996: 1.0, 995: 1.0})])
    assert go(W, 1, 5.0, rest(99.9, 5.0), lat=1)[0] == {1: [0, 0, 5.0, 998 + 4 * 999]}
    W_ = mk(B, A, [(1, 1, {1001: 1.0, 1000: 1.0, 999: 1.0}), (1, -1, {1002: 9.0, 1003: 1.0, 1004: 1.0})])     # and a sell
    assert go(W_, -1, 5.0, rest(100.0, 5.0), lat=1)[0] == {1: [0, 0, 5.0, 1001 + 4 * 1000]}
    # the ask falls to our resting bid: all of it fills at our price, as maker
    assert go(W, 1, 5.0, rest(99.9, 5.0))[0] == {1: [5.0, 5 * 999, 0, 0]}
    # cancel and replace: the first order is gone before the trade at its price; the second is at the back of its queue (7)
    W = mk(B, A, [], [(250, -1, 999, 9.0), (350, -1, 998, 8.0)])
    m = [(0, 2, 99.9, 5.0, -1), (1, 0, 0.0, 0.0, 0), (1, 2, 99.8, 2.0, -1)]
    assert go(W, 1, 5.0, m)[0] == {4: [1.0, 998, 0, 0]}
    # the same cancel with latency: in flight until 200 ms, so the trade at 250 ms does not reach the first order
    assert go(W, 1, 5.0, m, lat=1)[0] == {4: [1.0, 998, 0, 0]}
    # a volume that fills our order exactly (queue 5, order 5, trade 10), then more trades: the replay must go on, and the
    # second parent (behind 7 at 998) gets its 1 from a trade of 8. Without PAD, 2.4.4 stops here with error code 14
    W = mk(B, A, [], [(150, -1, 999, 10.0), (250, -1, 999, 1.0), (350, -1, 998, 8.0)])
    res, stat, _ = hft_run(build_events(W), W, [(5.0, rest(99.9, 5.0), False), (2.0, rest(99.8, 2.0), False)], 1, 0, "pow1")
    assert stat[4] == 0 and [r["off"].tolist() for r in res] == [[2], [4]], (stat, res)
    assert abs(res[0]["f"][0, 0] - 5.0) < 1e-12 and abs(res[1]["f"][0, 0] - 1.0) < 1e-9, res
    # a level that leaves the visible range: a taker stops at the last visible one, and the sweep too; the sensitivity goes on
    W = mk(B, {1000: 1.0, 1001: 2.0, 1002: 3.0}, [(1, -1, {998: 1.0, 999: 1.0, 1000: 1.0}), (1, 1, {997: 9.0, 996: 1.0, 995: 1.0})])
    assert go(W, 1, 9.0, buy(9.0, 2))[0] == {2: [0, 0, 3.0, 998 + 999 + 1000]}
    assert go(W, 1, 9.0, buy(9.0, 2), variant="beyond_visible")[0] == {2: [0, 0, 8.0, 998 + 999 + 1000 + 2 * 1001 + 3 * 1002]}
    assert go(W, 1, 9.0, [], sweep=True)[1] == [9.0, 998 + 999 + 1000 + 6 * 1000, 6.0, 1000]
    # the library's own fee on one-piece fills: taker 1 at 100.0, maker 2 at 99.9 (traded through)
    for msgs, Q, fee in ((buy(1.0), 1.0, TAKER * 1e-4 * 100.0), (rest(99.9, 2.0), 2.0, MAKER * 1e-4 * 2 * 99.9)):
        W = mk(B, A, [], [(150, -1, 998, 0.1)])
        assert abs(hft_run(build_events(W), W, [(Q, msgs, False)], 1, 0, "pow1")[2] - fee) < 1e-6
    # a cancel sent while its order is still in flight is refused, then sent again on arrival (steps of 50 ms here)
    W = mk(B, A, [], [(400, -1, 998, 0.1)])
    W["ts"] = ts[0] + 50 * np.arange(n)
    assert go(W, 1, 5.0, [(0, 2, 99.9, 5.0, -1), (1, 0, 0.0, 0.0, 0)], lat=1, variant="sent", refused=1)[0] == {}
    # a message is cut to what the parent still needs
    W = mk(B, {1000: 9.0, 1001: 2.0, 1002: 3.0})
    r = go(W, 1, 3.0, buy(2.0) + [(1, 1, 0.0, 2.0, -1), (2, 1, 0.0, 1.0, -1)])
    assert r[0] == {0: [0, 0, 2.0, 2000], 1: [0, 0, 1.0, 1000]} and r[2][3] == 1
    print("all P1 self-tests pass")


# =============================================================================================== score
def collect(fills, parent, side, arrival, win, hold=None):
    """One order's result from its fills [(offset, maker qty, maker value, taker qty, taker value)] (values in USD)."""
    Q = parent[1]
    end = H - 1 if hold is None else hold
    qm = vm = qt = vt = 0.0
    t1 = t2 = None
    for off, a, b, c, d in fills:
        if off > end or a + c <= 0:
            continue
        room = Q - qm - qt
        if room <= EPS:
            break
        k = min(1.0, room / (a + c))
        qm, vm, qt, vt = qm + k * a, vm + k * b, qt + k * c, vt + k * d
        t1 = off if t1 is None else t1
        if qm + qt >= Q - 1e-6:
            t2 = off
            break
    q = qm + qt
    mid = win["mid"][PRE + min(end, H - 1)]
    is_ = side * ((vm + vt - arrival * q) + max(0.0, Q - q) * (mid - arrival)) / (arrival * Q) * 1e4
    return {"is": is_ + (MAKER * vm + TAKER * vt) / (arrival * Q), "is_qty_fees": is_ + (MAKER * qm + TAKER * qt) / Q,
            "qm": qm / Q, "fill": q / Q, "t1": t1, "t2": t2}


def dboot(v, day, extra=None):
    """Mean of v over orders with a day-bootstrap 95% CI."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return {"est": None, "ci": [None, None], "n": 0}
    d = np.unique(day, return_inverse=True)[1]
    nd = d.max() + 1
    s, n = np.bincount(d, v, nd), np.bincount(d, minlength=nd).astype(float)
    g = np.random.default_rng(SEED).integers(0, nd, (NB, nd))
    b = s[g].sum(1) / n[g].sum(1)
    return {"est": float(v.mean()), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": int(len(v))}


def name(c):
    return f"{c[0] * 100}ms|{c[1]}" + (f"|{c[2]}" if c[2] else "")


def score(od, outp):
    assert np.__version__ == "1.26.4"
    em, hm = json.load(open(f"{od}/env_meta.json")), json.load(open(f"{od}/hft_meta.json"))
    assert em["code_md5"]["scripts/sim/p1_crosscheck.py"] == hm["code_md5"] == md5(os.path.join(HERE, "p1_crosscheck.py")), "code changed"
    assert hm["env_files_md5"] == {f"env_{d}.pkl": md5(f"{od}/env_{d}.pkl") for d in em["days"]}, "other env files"
    rows, stat = [], {c: np.zeros(len(STATS), int) for c in CFGS}
    chk = {"max_abs_IS_gap_to_env_bp": 0.0, "max_abs_fee_definition_gap_bp": 0.0, "resting_trims": 0, "dust_cancels": 0, "messages": 0, "starts": 0}
    for day in em["days"]:
        E = pickle.load(open(f"{od}/env_{day}.pkl", "rb"))
        Z = {r["id"]: r["res"] for r in pickle.load(open(f"{od}/hft_{day}.pkl", "rb"))}
        for r in E:
            w, side = r["win"], r["side"]
            chk["starts"] += 1
            b = np.searchsorted(w["tt"], w["ts"] * 10, side="right")
            for c in CFGS:
                lat = c[0]
                stat[c] += np.array(Z[r["id"]][c]["stat"])
                for par in PARENTS:
                    fam, Q = par
                    e, z = r["runs"][(lat, fam, Q)], Z[r["id"]][c]["orders"][par]
                    ef = [(o, q if m else 0.0, p * q if m else 0.0, 0.0 if m else q, 0.0 if m else p * q) for o, p, q, m, _, _ in e["fills"]]
                    hf = [(int(o), x[0], x[1] * TICK, x[2], x[3] * TICK) for o, x in zip(z["off"], z["f"])]
                    sw = z["sweep"]
                    if sw[0] > 0:
                        hf.append((H - 1, 0.0, 0.0, sw[0], sw[1] * TICK))
                    over = max(0.0, sum(x[1] + x[3] for x in hf) - Q)
                    if c == (lat, "pow1", ""):
                        chk["messages"] += len(e["msgs"])
                        chk["resting_trims"] += e["trims"]
                        chk["dust_cancels"] += e["dust"]
                    base = {"day": r["day"], "cfg": c, "fam": fam, "Q": Q, "over": over, "beyond_env": sum(x[2] for x in e["fills"] if x[5]),
                            "beyond_hft": sw[2], "sweep_env": sum(x[2] for x in e["fills"] if x[4]) / Q, "sweep_hft": sw[0] / Q}
                    if fam == "passive":
                        px = int(round([m for m in e["msgs"] if m[1] == 2][0][2] / TICK)) if any(m[1] == 2 for m in e["msgs"]) else None
                        assert px is not None, "no passive order was placed"
                        own, opp = ("bid", "ask") if side == 1 else ("ask", "bid")
                        k0 = PRE + lat
                        at = (w["tside"] == -side) & (w["tkey"] == px)
                        thr = (w["tside"] == -side) & ((w["tkey"] < px) if side == 1 else (w["tkey"] > px))
                        cv = np.concatenate([[0.0], np.cumsum(np.where(at, w["tsz"], 0.0))])
                        ct = np.concatenate([[0], np.cumsum(thr)])
                        q0 = float(w[f"{own}_sz"][k0][w[own][k0] == px].sum())
                        bo = w[opp][:, 0]
                        cr = np.concatenate([[0], np.cumsum((bo <= px) if side == 1 else (bo >= px))])
                        for hd in HOLD:
                            end = min(lat + hd, H - 1)
                            a = collect(ef, par, side, e["arrival"], w, end)
                            h = collect(hf, par, side, e["arrival"], w, end)
                            rw = dict(base, hold=hd, a=a, h=h, through=bool(ct[b[PRE + end]] > ct[b[k0]]),
                                      crossed=bool(cr[PRE + end + 1] > cr[k0]))
                            for nm, x in (("a", a), ("h", h)):
                                rw["queue_" + nm] = (cv[b[PRE + x["t1"]]] - cv[b[k0]]) / q0 if x["t1"] is not None and q0 > 0 else None
                            rows.append(rw)
                    else:
                        # an order sent 100 ms ago can arrive after the env's next snapshot (steps are 63-400 ms in these
                        # windows), so at 100 ms both sides are read 5 snapshots after the decision
                        end = None if fam != "market" else 5 if lat else 0
                        a = collect(ef, par, side, e["arrival"], w, end)
                        h = collect(hf, par, side, e["arrival"], w, end)
                        if e["env_is"] is not None:       # with the env's fee rule the cost function must give its own number
                            chk["max_abs_IS_gap_to_env_bp"] = max(chk["max_abs_IS_gap_to_env_bp"], abs(a["is_qty_fees"] - e["env_is"]))
                            chk["max_abs_fee_definition_gap_bp"] = max(chk["max_abs_fee_definition_gap_bp"], abs(a["is"] - a["is_qty_fees"]))
                        rows.append(dict(base, hold=None, a=a, h=h))
    assert chk["max_abs_IS_gap_to_env_bp"] < 1e-6, chk
    bad = {name(c): {k: int(v) for k, v in zip(STATS, s) if not k.startswith("first_")} for c, s in stat.items()
           if s[4] or s[1] or s[2] != s[7]}
    assert not bad, ("hftbacktest errors, walk mismatches, or refused requests not sent again", bad)
    cells, mat = {}, {name(c): [] for c in CFGS}
    keys = sorted({(x["cfg"], x["fam"], x["Q"], x["hold"] or 0) for x in rows})
    for c, fam, Q, hd in keys:
        R = [x for x in rows if x["cfg"] == c and x["fam"] == fam and x["Q"] == Q and (x["hold"] or 0) == hd]
        day = np.array([x["day"] for x in R])
        g = lambda f: np.array([f(x) for x in R], float)  # noqa: E731,B023
        dis, dm = g(lambda x: x["a"]["is"] - x["h"]["is"]), g(lambda x: x["a"]["qm"] - x["h"]["qm"])
        o = {"orders": len(R), "IS_env_bp": float(g(lambda x: x["a"]["is"]).mean()), "IS_hft_bp": float(g(lambda x: x["h"]["is"]).mean()),
             "IS_difference_bp": dboot(dis, day), "IS_abs_difference_p50_p90_max_bp": [float(v) for v in np.percentile(np.abs(dis), [50, 90, 100])],
             "maker_share_env": float(g(lambda x: x["a"]["qm"]).mean()), "maker_share_hft": float(g(lambda x: x["h"]["qm"]).mean()),
             "maker_share_difference_pp": {k: ([100 * v for v in u] if k == "ci" else 100 * u if k == "est" else u)
                                           for k, u in dboot(dm, day).items()},
             "filled_share_env": float(g(lambda x: x["a"]["fill"]).mean()), "filled_share_hft": float(g(lambda x: x["h"]["fill"]).mean()),
             "identical_orders": float(np.mean((np.abs(dis) < 1e-6) & (np.abs(dm) < 1e-6))),
             "overfill_cut_orders": int(np.sum(g(lambda x: x["over"]) > 1e-6))}
        for q, t in (("first", "t1"), ("last", "t2")):
            both = [x for x in R if x["a"][t] is not None and x["h"][t] is not None]
            o[f"{q}_fill_time_difference_s"] = dboot([(x["a"][t] - x["h"][t]) / 10 for x in both], np.array([x["day"] for x in both]))
            o[f"{q}_fill_only_in_env_or_hft"] = [sum(x["a"][t] is not None and x["h"][t] is None for x in R),
                                                 sum(x["a"][t] is None and x["h"][t] is not None for x in R)]
        if fam == "passive":
            both = [x for x in R if x["queue_a"] is not None and x["queue_h"] is not None]
            o["queue_traded_at_first_fill"] = {
                "env_p50": float(np.median([x["queue_a"] for x in both])) if both else None,
                "hft_p50": float(np.median([x["queue_h"] for x in both])) if both else None,
                "difference": dboot([x["queue_a"] - x["queue_h"] for x in both], np.array([x["day"] for x in both]))}
            for nm, f in (("neither_traded_through_nor_crossed", lambda x: not x["through"] and not x["crossed"]),
                          ("traded_through_or_crossed", lambda x: x["through"] or x["crossed"])):
                m = np.array([f(x) for x in R])
                o[nm] = {"orders": int(m.sum()), "IS_difference_bp": dboot(dis[m], day[m]),
                         "identical": float(np.mean(np.abs(dm[m]) < 1e-6)) if m.any() else None,
                         "maker_share_difference_pp": float(100 * dm[m].mean()) if m.any() else None}
        if fam in ("twap", "const3"):
            o["end_sweep_share_env_hft"] = [float(g(lambda x: x["sweep_env"]).mean()), float(g(lambda x: x["sweep_hft"]).mean())]
            o["orders_swept_beyond_the_book_env_hft"] = [int(np.sum(g(lambda x: x["beyond_env"]) > 0)), int(np.sum(g(lambda x: x["beyond_hft"]) > 0))]
        i, m = o["IS_difference_bp"], o["maker_share_difference_pp"]
        o["material"] = bool((abs(i["est"]) >= 0.10 and (i["ci"][0] > 1e-6 or i["ci"][1] < -1e-6)) or abs(m["est"]) >= 2.0)
        cells[f"{name(c)}|{fam}|{Q:g}" + (f"|{hd // 10}s" if hd else "")] = o
        mat[name(c)] += [f"{fam}|{Q:g}" + (f"|{hd // 10}s" if hd else "")] if o["material"] else []
    res = {"rules": __doc__.split("usage:")[0], "env": em, "hft": hm, "checks": chk,
           "hft_counts": {name(c): {k: int(v) for k, v in zip(STATS, s) if not k.startswith("first_")} for c, s in stat.items()},
           "primary_configurations": ["0ms|pow1", "100ms|pow1"], "material_cells": mat, "cells": cells}
    json.dump(res, open(outp, "w"), indent=1, allow_nan=False)
    print("wrote", outp, md5(outp))
    print(json.dumps({k: res[k] for k in ("checks", "hft_counts", "material_cells")}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "env":
        sys.path.insert(0, HERE)
        import d2_intervention  # noqa: F401  (chdir to the repo root and the benchmark paths)
        env_main(sys.argv[2], sys.argv[3], *sys.argv[4:5])
    elif cmd == "selftest":
        selftest()
    elif cmd == "hft":
        hft_main(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3])
