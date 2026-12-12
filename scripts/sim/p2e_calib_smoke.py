"""P2-E on one real calibration archive day (A-14): runs scripts/sim/ob_process.py, unchanged, on a Bybit ob500 archive
of a calibration day, and again with the stored book cut to its best 200 levels per side before the depth row is
computed, which imitates the ob200 archives of V1. Same stream, so the two differ only in reach. No V1 file is read.
  1. the numeric top-20 day must equal the project's own numeric file of that day (built earlier from the same archive);
  2. p2ce.py's CAL mode runs on both depth files (the file-reading path that V1 uses);
  3. selection by censoring: on the rows that ob200's reach censors, and on those it keeps, observed / predicted depth
     from the full ob500 book.
usage: p2e_calib_smoke.py <archive.zip> <day> <outdir> <existing numeric day>
"""
import heapq
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ob_process as OP  # noqa: E402
import p2ce as P  # noqa: E402  (chdir to the repo root)


def main(zp, day, od, ref):
    assert "2025-02-01" <= day <= "2025-05-31" and day in os.path.basename(zp), "calibration days only"
    for p in ("full500", "cut200"):
        os.makedirs(f"{od}/{p}", exist_ok=True)
    f = {p: (f"{od}/{p}/l2-BTCUSDT-{day}.npzst", f"{od}/{p}/depth-BTCUSDT-{day}.npz") for p in ("full500", "cut200")}
    full = OP._depth
    info = {"full500": OP.process(zp, day, *f["full500"])}

    class Cut:
        def __init__(self, b):
            self.bids = dict(heapq.nlargest(200, b.bids.items(), key=lambda kv: kv[0]))
            self.asks = dict(heapq.nsmallest(200, b.asks.items(), key=lambda kv: kv[0]))
    OP._depth = lambda book, mid: full(Cut(book), mid)
    info["cut200"] = OP.process(zp, day, *f["cut200"])
    OP._depth = full
    a, b = P.read_day(f["full500"][0]), P.read_day(ref)
    same = {k: bool(a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True)) for k in OP.ARRAY_ORDER}
    for p in f:
        subprocess.run([sys.executable, f"{HERE}/p2ce.py", "p2e", "CAL", "1", f"{od}/p2e_{p}.json", *f[p]], check=True)
    Z = {p: np.load(f[p][1]) for p in f}
    L = P.read_day(f["full500"][0])
    ts = np.asarray(L["ts"], np.int64)
    z5, z2 = Z["full500"], Z["cut200"]
    assert np.array_equal(z5["ts"], z2["ts"])
    i = np.searchsorted(ts, z5["ts"], side="right") - 1
    mid = np.asarray(L["mid_price"], float)[i]
    sel = {}
    for side, pk, sk in (("bid", "bid_prices", "bid_sizes"), ("ask", "ask_prices", "ask_sizes")):
        px, V = np.asarray(L[pk], float)[i], np.asarray(L[sk], float)[i].sum(1)
        D = np.maximum(np.abs(px[:, -1] - px[:, 0]), 0.1)
        for X in P.BANDS:
            c = list(z5["bands_bps"]).index(X)
            dist = X * mid * 1e-4 - np.abs(px[:, 0] - mid)
            base = (dist > D) & (z5[f"{side}_far_bps"] > X)
            kept = z2[f"{side}_far_bps"] > X
            pred, obs = V * dist / D, z5[f"{side}_cum"][:, c]
            k = base & kept
            assert np.allclose(z2[f"{side}_cum"][k, c], obs[k])
            sel[f"{side}_{X:g}"] = {
                nm: {"rows": int(m.sum()), "obs_over_pred": float(obs[m].sum() / pred[m].sum()) if m.any() else None,
                     "mean_log_ratio": float(np.mean(np.log(obs[m] / pred[m]))) if m.any() else None}
                for nm, m in (("all_rows_with_ob500", base), ("kept_with_200_levels", k), ("censored_with_200_levels", base & ~kept))}
    res = {"day": day, "rules": __doc__.split("usage:")[0], "archive_md5": P.md5(zp), "process_info": info,
           "numeric_equal_to_project_file": same, "selection_by_the_200_level_reach": sel,
           "p2e": {p: json.load(open(f"{od}/p2e_{p}.json"))["cells"] for p in f},
           "code_md5": {q: P.md5(q) for q in ("scripts/sim/p2e_calib_smoke.py", "scripts/sim/p2ce.py", "scripts/sim/ob_process.py")}}
    json.dump(res, open(f"{od}/p2e_calib_smoke.json", "w"), indent=1, allow_nan=False)
    print(json.dumps({k: res[k] for k in ("numeric_equal_to_project_file", "selection_by_the_200_level_reach")}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
