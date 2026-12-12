"""Checks for scripts/sim/p2ce.py (calibration data and synthetic books only; nothing from V1 is read).
1. P2-E core on a synthetic uniform book with a known answer (incl. censored and inside-visible rows).
2. P2-C model: the walk + top-5 rule equals the frozen formula 1 - min(q, D5)/D5 * 0.5^(h/0.3); walk() equals
   the env's walk_market_fill level by level.
3. P2-C's V1 code path on fake blocks made of FIT-b days (paths and set label redirected to FIT-b)."""
import json, os, pickle, shutil, sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/test/lob-execution-hma-t7/scripts/sim")
import p2ce as P
from src.envs.matching_engine import walk_market_fill
rng = np.random.default_rng(1)
# ---- 1. synthetic uniform book
T, s_, n = 0.1, 2.0, 400
mid = np.full(n, 100000.0); mid[300:] = 100000.0
bb, ba = mid - 0.05, mid + 0.05
step = np.where(np.arange(n) < 350, T, 2.0)            # rows 350+: 2.0 spacing -> 20 levels reach 38 > both bands
L = {"ts": np.arange(n) * 1000, "mid_price": mid,
     "bid_prices": bb[:, None] - step[:, None] * np.arange(20), "ask_prices": ba[:, None] + step[:, None] * np.arange(20),
     "bid_sizes": np.full((n, 20), s_), "ask_sizes": np.full((n, 20), s_)}
bands = np.array([1.0, 2.0, 5.0])
far = np.where(np.arange(n) < 300, 2.7, 1.5)            # rows 300-349: 1 bps band uncensored, 2 bps censored
def cum(X, stp):
    dist = X * mid * 1e-4 - 0.05
    return s_ * (np.floor(dist / stp + 1e-9) + 1)
z = {"ts": np.arange(n) * 1000 + 40, "bands_bps": bands,
     "bid_cum": np.stack([cum(X, step) for X in bands], 1), "ask_cum": np.stack([cum(X, step) for X in bands], 1),
     "bid_far_bps": far, "ask_far_bps": far, "bid_nlev": np.full(n, 200), "ask_nlev": np.full(n, 200)}
o = P.p2e_core(L, z)
for side in ("bid", "ask"):
    for X, exp_used, exp_cens in ((1.0, 350, 0), (2.0, 300, 50)):
        c = o[f"{side}_{X:g}"]
        assert c["rows"] == 400 and c["inside_visible"] == 50 and c["used"] == exp_used and c["censored"] == exp_cens, c
        dist = X * 100000 * 1e-4 - 0.05
        pred = 20 * s_ * dist / (19 * T)
        assert np.allclose(c["pred"], pred) and np.allclose(c["obs"], s_ * (np.floor(dist / T + 1e-9) + 1))
print("1 ok: P2-E core; uniform book obs/pred at 1 bps =", round(float(o["bid_1"]["obs"][0] / o["bid_1"]["pred"][0]), 6),
      "(the env's V/D uses 20 levels over 19 ticks)")
# ---- 2. P2-C model vs the frozen formula; walk vs the env
mx = 0
for _ in range(20000):
    sz = rng.exponential(1.0, 20) + 1e-3
    q = rng.exponential(2.0)
    c = P.walk(q, sz)
    lv, unf = walk_market_fill(q, list(100 + 0.1 * np.arange(20)), list(sz))
    ce = np.zeros(20); ce[:len(lv)] = [x[1] for x in lv]
    assert np.allclose(c, ce) and abs(unf - max(q - sz.sum(), 0)) < 1e-9
    D5 = sz[:5].sum()
    for h in P.HS:
        d = 0.5 ** (h / P.HL_DEPL)
        mx = max(mx, abs(P.top5_after(sz, c, d) / D5 - (1 - min(q, D5) / D5 * d)))
assert mx < 1e-9
print("2 ok: model = frozen formula (max abs diff %.1e); walk = walk_market_fill" % mx)
# ---- 2b. isolated flag, trailing state and control sample against a brute-force recomputation on one FIT-b day
from src.data.l2_numeric_format import read_day
day = "2025-05-02"
o = P.p2c_day((f"/tmp/review_checks/a4/p2_FITB/day_{day}.pkl", "FITB"))
r = pickle.load(open(f"/tmp/review_checks/a4/p2_FITB/day_{day}.pkl", "rb"))
L = read_day(P.AX.PATHS["FITB"][0].format(d=day))
a5 = np.asarray(L["ask_sizes"], float)[:, :5].sum(1); b5 = np.asarray(L["bid_sizes"], float)[:, :5].sum(1)
n = len(a5); B = r["B"]
bigset = np.zeros(n + 200, bool); bigset[B["k"][B["w"] == 1.0]] = True
kp = np.where(~B["gap"])[0]
iso = 0; W_b = np.zeros(10)
for i in kp:
    k = int(B["k"][i]); lo = max(k - 50, 0)
    others = bigset[lo:k + 51].sum() - int(bigset[k])
    iso += others == 0
    d5 = a5 if B["s"][i] > 0 else b5
    st = d5[k - 1] / d5[max(k - 601, 0):k - 1].mean()
    W_b[sum(st >= e for e in P.CTL_EDGES)] += B["w"][i] * d5[k - 1]
assert o["n_dropped"] == 0 and list(o["g"]["isolated"]["n"]) == [len(kp) - iso, iso]
assert np.allclose(o["g"]["all"]["bin_w"][0], W_b, rtol=1e-9)
near = np.convolve(bigset[:n].astype(int), np.ones(101, int), mode="same") > 0
cand = np.array([j for j in range(2, n - 50) if not near[j]])
g = np.random.default_rng(int(day.replace("-", "")) + 7)
j = g.choice(cand, min(P.NCTL, len(cand)), replace=False); sd = g.integers(0, 2, len(j))
pre = np.where(sd == 1, a5[j - 1], b5[j - 1])
assert len(j) == o["n_control"] and abs(pre.sum() - o["ctl"]["pre"]) < 1e-6 * pre.sum()
assert o["ctl"]["bin_n"].sum() == len(j)
print("2b ok: isolated events", iso, "of", len(kp), "; control", len(j), "drawn from", len(cand), "clean snapshots")
# ---- 2c. P2-E aggregation over 14 synthetic days with known ratios; the CAL guard
REAL_DAY = P.p2e_day
def fake_p2e_day(args):
    d = args[0]; rg = np.random.default_rng(int(d.replace("-", "")))
    out = {"day": d}
    for side, X, rat in (("bid", 1.0, 1.0), ("bid", 2.0, 1.5), ("ask", 1.0, 0.7), ("ask", 2.0, None)):
        m = 0 if rat is None else 2000
        V = rg.exponential(10, m); pred = V * rg.uniform(1, 3, m)
        obs = pred * (rat or 1) * np.exp(rg.normal(0, 0.1, m) - 0.005)
        out[f"{side}_{X:g}"] = {"rows": m, "inside_visible": 0, "censored": 0, "mismatched": 0, "used": m,
                                "obs": obs, "pred": pred, "V": V}
    return out
real_blocks = P.AX.BLOCKS
labels = sorted(d for b in json.load(open(real_blocks))["periods"]["V1"]["blocks"] for d in b["eval"])[:14]   # labels only
tmp = "/tmp/review_checks/a4/p2e_fake"; os.makedirs(tmp, exist_ok=True)
json.dump({"periods": {"V1": {"blocks": [{"history": "x", "eval": labels}]}}}, open(f"{tmp}/b.json", "w"))
real_ds = P.AX.day_set
P.AX.BLOCKS, P.AX.day_set, P.p2e_day = f"{tmp}/b.json", (lambda name: list(labels)), fake_p2e_day
P.p2e("V1", 4, f"{tmp}/o.json")
P.AX.BLOCKS, P.AX.day_set, P.p2e_day = real_blocks, real_ds, REAL_DAY
e = json.load(open(f"{tmp}/o.json"))["cells"]
for key, rat, flag in (("bid_1", 1.0, False), ("bid_2", 1.5, True), ("ask_1", 0.7, True)):
    c = e[key]["all:0"]
    assert c["ratio_of_sums_ci"][0] < rat < c["ratio_of_sums_ci"][1] or abs(c["ratio_of_sums"] - rat) < 0.01, (key, c)
    assert c["exploratory_material"] is flag
    assert sum(e[key][f"V_tercile:{t}"]["n"] for t in range(3)) == c["n"] == 28000
assert e["ask_2"]["all:0"]["ratio_of_sums"] is None
shutil.rmtree(tmp)
for cal in (("x/l2-BTCUSDT-2025-02-04.npzst", "y/depth-BTCUSDT-2025-02-05.npz"),
            ("x/l2-BTCUSDT-2025-09-04.npzst", "y/depth-BTCUSDT-2025-09-04.npz"),
            ("x/l2-BTCUSDT-2025-02-04.npzst", "data/raw_simval_bybit/depth/depth-BTCUSDT-2025-02-04.npz")):
    try:
        P.p2e("CAL", 1, "/dev/null", cal); raise SystemExit("CAL guard failed")
    except AssertionError as ex_:
        assert "CAL" in str(ex_)
print("2c ok: P2-E aggregation recovers 1.0 / 1.5 / 0.7, empty cells are null, the CAL guard refuses bad files")
# ---- 3. fake V1 path
import multiprocessing as mp
assert mp.get_start_method() == "fork", "this test redirects the V1 paths in memory and needs fork"
ref = json.load(open("/tmp/review_checks/a4/p2c_FITB.json"))
fit = ref["days"]
tmp = "/tmp/review_checks/a4/p2c_fakeV1"
os.makedirs(tmp, exist_ok=True)
for d in fit:
    r = pickle.load(open(f"/tmp/review_checks/a4/p2_FITB/day_{d}.pkl", "rb")); r["set"] = "V1"
    pickle.dump(r, open(f"{tmp}/day_{d}.pkl", "wb"))
blk = {"periods": {"V1": {"blocks": [{"history": "x", "eval": fit[i:i + 7]} for i in range(0, len(fit), 7)]}}}
json.dump(blk, open(f"{tmp}/blocks.json", "w"))
P.AX.BLOCKS = f"{tmp}/blocks.json"
P.AX.PATHS["V1"] = P.AX.PATHS["FITB"]
P.AX.day_set = lambda name: list(fit)
P.p2c("V1", 8, f"{tmp}/out.json", tmp)
f = json.load(open(f"{tmp}/out.json"))
assert f["n_events"] == ref["n_events"] and f["groups"]["all"]["all:0"]["h"] == ref["groups"]["all"]["all:0"]["h"]
print("3 ok: V1 path on fake blocks reproduces the FIT-b run; events", f["n_events"], "dropped", f["n_dropped"])
shutil.rmtree(tmp)
