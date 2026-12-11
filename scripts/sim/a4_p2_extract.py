"""A4 Pillar 2 unit extraction: the frozen F2 definition (scripts/sim/p2_extract.py, unchanged) on a named day set.

Day sets (asserted; nothing else can be read):
  FITB  the F2 FIT-b days (2025-05-01..05-31), for the smoke run S. Calibration data only.
  V1    the V1 history and evaluation days of results/sim/a1_blocks.json (2025-08-21..2026-02-28).
Refused: V2 (2026-03-01 onward), Part B tune / val / test (2025-06-01..2025-08-20), anything after 2026-02-28.

Per day this writes the p2_extract output plus two report-only extras that p2_extract does not compute:
  spread1  True when the book's spread at the unit's state time is one tick (0.1 USDT): s0 for P2-A, k-1 for P2-B
           (prereg §8 spread buckets);
  part     P2-A participation |N| / G (prereg §8), stored for convenience (also derivable from N and G).
The P2-B subsample seed is the day's YYYYMMDD and depends on numpy's version, so this must run under numpy 1.26.4
(F2's version; asserted).
usage: a4_p2_extract.py <FITB|V1> <workers> [outdir]
"""
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

import p2_extract as X  # noqa: E402

F2 = "results/sim/f2_frozen.json"
F2_MD5 = "9358a0152bdfc93cc42fc68540fb29d3"
BLOCKS = "results/sim/a1_blocks.json"
PATHS = {"FITB": ("data/raw_l2_bybit_numeric/BTCUSDT/l2-BTCUSDT-{d}.npzst", "data/raw_trades_bybit/BTCUSDT/trades-{d}.npz"),
         "V1": ("data/raw_simval_bybit/l2_numeric/l2-BTCUSDT-{d}.npzst", "data/raw_simval_bybit/trades/trades-{d}.npz")}
TICK = 0.1
EXTRACT_CODE = ("scripts/sim/p2_extract.py", "src/envs/impact_state.py", "src/envs/market_impact.py",
                "src/data/l2_numeric_format.py", "scripts/sim/a4_p2_extract.py")


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def allowed(d):
    """True only for FIT-b and V1 dates; everything Part A must not read is refused."""
    if "2025-06-01" <= d <= "2025-08-20":
        return False                      # Part B tune / val / test
    if d >= "2026-03-01":
        return False                      # V2 and later (A5 only)
    return ("2025-05-01" <= d <= "2025-05-31") or ("2025-08-21" <= d <= "2026-02-28")


def day_set(name):
    assert md5(F2) == F2_MD5, "f2_frozen.json changed"
    if name == "FITB":
        days = list(json.load(open(F2))["days"]["fit_b"])
        assert all("2025-05-01" <= d <= "2025-05-31" for d in days)
    elif name == "V1":
        bl = json.load(open(BLOCKS))["periods"]["V1"]
        assert bl["window"] == ["2025-08-21", "2026-02-28"]
        days = sorted({b["history"] for b in bl["blocks"]} | {d for b in bl["blocks"] for d in b["eval"]})
        assert len(days) == 104 and sum(len(b["eval"]) for b in bl["blocks"]) == 91
    else:
        raise SystemExit(f"unknown day set {name}")
    assert all(allowed(d) for d in days), "a refused day is in the set"
    return days


def _one(args):
    name, day = args
    assert allowed(day)
    t0 = time.time()
    lp, tp = (p.format(d=day) for p in PATHS[name])
    L, tt, side, size = X.load_day(lp, tp)
    r = X.extract(L, tt, side, size, seed=int(day.replace("-", "")))
    sp = np.asarray(L["spread"], dtype=float)
    one = sp <= TICK + 1e-6
    for h in X.HB:
        U = r["A"][h]
        U["spread1"] = one[U["s0"]]
        U["part"] = np.abs(U["N"]) / np.maximum(U["G"], 1e-12)
    r["B"]["spread1"] = one[r["B"]["k"] - 1]
    r["day"], r["set"] = day, name
    r["code_md5"] = {p: md5(p) for p in EXTRACT_CODE[:4]}       # the F2 stale-extract check uses these four
    r["driver_md5"] = md5(EXTRACT_CODE[4])
    r["share_spread1"] = float(one.mean())
    r["secs"] = round(time.time() - t0, 1)
    return r


def main():
    name, workers = sys.argv[1], int(sys.argv[2])
    assert np.__version__ == "1.26.4", f"numpy {np.__version__}: the P2-B subsample needs F2's numpy 1.26.4"
    out = sys.argv[3] if len(sys.argv) > 3 else f"/tmp/review_checks/a4/p2_{name}"
    os.makedirs(out, exist_ok=True)
    days = day_set(name)
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(_one, [(name, d) for d in days])):
            with open(f"{out}/day_{r['day']}.pkl", "wb") as fh:
                pickle.dump(r, fh)
            print(f"[{i + 1}/{len(days)}] {r['day']} {r['secs']}s gaps={r['n_gaps']} spread1={r['share_spread1']:.4f}",
                  flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
