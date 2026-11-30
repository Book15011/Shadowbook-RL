"""T5 check: empirical corr(s, m) of the oracle signal on many tune episodes (no trading needed:
with impact off, mid moves do not depend on our orders). Decision ticks every 50 ticks, as the rules use.
usage: python -I t5_corrcheck.py <n_seeds>
"""
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import numpy as np  # noqa: E402

import t5_oracle as T  # noqa: E402

n = int(sys.argv[1])
w = T._setup()
env = w["fw"].unwrapped
env.impact_params = None
logs = []
for seed in range(8_300_000, 8_300_000 + n):
    env.reset(seed=seed)
    o = T.Oracle(env, seed)
    for t in range(0, T.H, T.WINDOW):
        env._tick_idx = env._episode_start + t
        for h in (30, 60, 300):
            for rho in T.RHOS:
                o.forecast(h, rho)
    logs.extend(o.log)
a = np.array(logs)
out = {}
for h in (30, 60, 300):
    for rho in T.RHOS:
        m = a[(a[:, 0] == h) & (a[:, 1] == rho)]
        c = float(np.corrcoef(m[:, 2], m[:, 3])[0, 1])
        out[f"{h}|{rho}"] = c
        print(f"h={h:>3}s rho={rho:<4}: corr {c:+.3f}  (n={len(m)})")
if len(sys.argv) > 2:
    import json
    json.dump(out, open(sys.argv[2], "w"), indent=1)
