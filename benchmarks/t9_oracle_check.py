"""Report-only check of the T9 hindsight oracle (existing FIT dataset, no new simulation).
usage (repo root): .venv/bin/python -I benchmarks/t9_oracle_check.py (report only; run once 2026-12-06, read before t9_diag.py was written)
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
os.environ.setdefault("T8", "1")
import numpy as np  # noqa: E402

import t9_headroom as H  # noqa: E402

A, B = H._load("fita"), H._load("fitb")
eps = A + B
rows = [r for e in eps for r in e["rows"]]
C = np.array([r["cost"] for r in rows])
W = np.array([r["w"] for r in rows])
inplay = np.array([r["in_play"] for r in rows])
seeds = np.array([r["seed"] for r in rows])
gain = np.maximum(0.0, -C.min(1))                      # per-point hindsight gain (best of 5 vs continue)
out = {}
out["per_point_gain"] = {"mean_all": gain.mean(), "mean_in_play": gain[inplay].mean(),
                         "mean_on_schedule": gain[~inplay].mean(),
                         "share_zero": float((gain == 0).mean())}
out["weights"] = {"mean_w_in_play": W[inplay].mean(), "mean_w_on_schedule": W[~inplay].mean()}
# the published 20 bps: sum_k w_k * gain_k per order
per_order_sum = {}
per_order_max = {}
for e in eps:
    per_order_sum[e["seed"]] = 0.0
    per_order_max[e["seed"]] = 0.0
for g, w, s in zip(gain, W, seeds):
    per_order_sum[s] += g * w
    per_order_max[s] = max(per_order_max[s], g)
ps = np.array(list(per_order_sum.values()))
pm = np.array(list(per_order_max.values()))
out["oracle_published_sum_w_gain"] = ps.mean()
out["share_from_on_schedule"] = float(sum(g * w for g, w, i in zip(gain, W, inplay) if not i) / (gain * W).sum())
out["realisable_best_single_deviation_per_order"] = {"mean": pm.mean(), "median": float(np.median(pm)),
                                                      "p90": float(np.quantile(pm, 0.9))}
# which action wins in hindsight
best = C.argmin(1)
out["hindsight_best_action_share"] = {H.ACTION_NAMES[a]: float((best == a).mean()) for a in range(6)}
# noise null: shuffle each action's cost column independently across points (keeps every action's
# distribution, removes any link between state, point and outcome)
rng = np.random.default_rng(0)
Cp = C.copy()
for a in range(1, 6):
    Cp[:, a] = rng.permutation(Cp[:, a])
gp = np.maximum(0.0, -Cp.min(1))
out["noise_null_per_point_gain"] = gp.mean()
# a single action's oracle: only "rest ahead 20%", only "continue or that"
for a in range(1, 6):
    out[f"oracle_only_{H.ACTION_NAMES[a]}_per_point"] = float(np.maximum(0, -C[:, a]).mean())
# predictable part: out-of-fold R^2 of each action's cost (day-grouped 5-fold, both families)
from sklearn.metrics import r2_score  # noqa: E402
folds = H._folds(rows, 5, 1)
r2 = {}
pred_gain = {}
for fam in ("ridge", "lgbm"):
    Pm = np.zeros_like(C)
    for f in range(5):
        tr = [r for r, g in zip(rows, folds) if g != f]
        te = [r for r, g in zip(rows, folds) if g == f]
        Pm[folds == f] = H._fit_predict(tr, te, fam, H.FEATS9)
    r2[fam] = {H.ACTION_NAMES[a]: float(r2_score(C[:, a], Pm[:, a])) for a in range(1, 6)}
    pg = np.maximum(0.0, -Pm.min(1))
    pred_gain[fam] = {"model_believed_gain_per_point": pg.mean(),
                      "realised_if_always_follow_model": float(-C[np.arange(len(C)), np.where(Pm.min(1) < 0, Pm.argmin(1), 0)].mean())}
out["oof_r2"] = r2
out["model_gain"] = pred_gain
out["cost_sd_per_action"] = {H.ACTION_NAMES[a]: float(C[:, a].std()) for a in range(1, 6)}
print(json.dumps(out, indent=1, default=float))
