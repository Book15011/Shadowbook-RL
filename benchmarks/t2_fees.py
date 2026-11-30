"""T2: how does the edge depend on the fee schedule? Exact recomputation, no new simulation.
Neither TWAP nor the re-peg L3 reads fees, so every fill is the same under any fee schedule; only the fee
part of IS changes. Per episode and arm, from the recorded maker / taker / forced shares:
    IS(m, t) = IS_base - (maker * 2.0 + (taker + forced) * 5.5) + maker * m + (taker + forced) * t
(forced sweep fills are taker fills). Uses results/latency_{tune300,val500}.json (current code, R-020 in).
The edge also splits exactly into a price part (fees removed) and a fee part = d_maker * (m - t).
usage: python -I t2_fees.py <out.json>
"""
import json
import sys

import numpy as np

BASE_M, BASE_T = 2.0, 5.5
CASES = [("Bybit non-VIP (our setting)", 2.0, 5.5), ("lower tier, illustrative", 1.0, 4.0),
         ("zero maker fee, illustrative", 0.0, 3.0), ("maker rebate, illustrative", -0.5, 2.5),
         ("equal fees", 2.0, 2.0), ("no fees", 0.0, 0.0)]


def cluster_se(x, days, n=2000):
    rng = np.random.default_rng(0)
    ud = sorted(set(days))
    by = {u: x[days == u] for u in ud}
    return float(np.std([np.concatenate([by[u] for u in rng.choice(ud, len(ud))]).mean() for _ in range(n)]))


def main(out):
    res = {}
    for split, path in (("tune", "results/latency_tune300.json"), ("val", "results/latency_val500.json")):
        rows = json.load(open(path))["rows"]
        days = np.array([r["day"] for r in rows])
        res[split] = {}
        for cfg in ("L0", "L0i", "L1"):
            g = lambda arm, k: np.array([r[cfg][arm][k] for r in rows])
            price, maker, take = {}, {}, {}
            for arm in ("A", "B"):
                maker[arm] = g(arm, "maker")
                take[arm] = g(arm, "taker") + g(arm, "forced")
                price[arm] = g(arm, "is") - (maker[arm] * BASE_M + take[arm] * BASE_T)
            dm = (maker["B"] - maker["A"]).mean()
            dprice = price["B"] - price["A"]
            print(f"[{split} {cfg}] maker share A {maker['A'].mean():.3f} B {maker['B'].mean():.3f} (B-A {dm:+.3f}); "
                  f"price part of B-A {dprice.mean():+.3f} (day SE {cluster_se(dprice, days):.3f})")
            out_cases = []
            for name, m, t in CASES:
                d = (price["B"] + maker["B"] * m + take["B"] * t) - (price["A"] + maker["A"] * m + take["A"] * t)
                se = cluster_se(d, days)
                out_cases.append({"case": name, "maker": m, "taker": t, "gap": t - m, "mean": float(d.mean()), "se": se})
                print(f"    {name:<30} maker {m:+.1f} taker {t:.1f} gap {t - m:.1f}: B-A {d.mean():+.3f} "
                      f"(day SE {se:.3f}, {d.mean() / se:+.1f} SE)")
            gaps = np.linspace(0, 4, 9)
            curve = []
            for gap in gaps:          # maker fee fixed at 2.0, taker = 2.0 + gap (only the gap matters for B-A)
                d = (price["B"] - price["A"]) + (maker["B"] - maker["A"]) * 2.0 + (take["B"] - take["A"]) * (2.0 + gap)
                curve.append({"gap": float(gap), "mean": float(d.mean()), "se": cluster_se(d, days)})
            be = -dprice.mean() / (-(dm)) if dm != 0 else float("nan")
            print(f"    break-even fee gap (edge = 0): {be:.2f} bps")
            res[split][cfg] = {"cases": out_cases, "curve": curve, "price_part": float(dprice.mean()),
                               "price_part_se": cluster_se(dprice, days), "d_maker": float(dm), "breakeven_gap": be}
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
