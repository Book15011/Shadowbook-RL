"""Figures for the README (docs/figures/). Reads the committed benchmark results in results/;
`--episode` also replays one val episode (TWAP vs the system) to draw the example trajectory.

usage: PYTHONPATH=. python scripts/make_readme_figures.py [--episode]
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "docs/figures"
SYS = "results/system_val500.json"
IMP = "results/impact_val500.json"

# palette (light surface): system = series blue, TWAP = neutral gray, learned L2 = series orange
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8d8b85"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


def boot_ci(x, days, n=4000, seed=0):
    """Day-clustered bootstrap 95% CI of the mean (days resampled with replacement)."""
    rng = np.random.default_rng(seed)
    ud = sorted(set(days))
    by = {d: x[days == d] for d in ud}
    m = [np.concatenate([by[d] for d in rng.choice(ud, len(ud))]).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}", dpi=180, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}")


def hbars(ax, labels, vals, cis, colors, fmt="{:.2f}", zero=False):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.55, color=colors, zorder=2)
    lo = [v - c[0] for v, c in zip(vals, cis)]
    hi = [c[1] - v for v, c in zip(vals, cis)]
    ax.errorbar(vals, y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
    for yi, v, c in zip(y, vals, cis):
        x = (c[1] if v >= 0 else c[0])
        pad = 0.015 * (ax.get_xlim()[1] - ax.get_xlim()[0])   # callers set xlim first
        ax.text(x + (pad if v >= 0 else -pad), yi, fmt.format(v).replace("-", "−"),
                va="center", ha="left" if v >= 0 else "right", color=INK, fontsize=10.5)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, zorder=0)
    if zero:
        ax.axvline(0, color=INK2, lw=1, zorder=1)


def fig_headline(sys_rows, imp_rows):
    days = np.array([r["day"] for r in sys_rows])
    a = np.array([r["A"]["is"] for r in sys_rows])
    b = np.array([r["B"]["is"] for r in sys_rows])
    idays = np.array([r["day"] for r in imp_rows])
    a1 = np.array([r["I1"]["A"]["is"] for r in imp_rows])
    b1 = np.array([r["I1"]["B"]["is"] for r in imp_rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), sharex=True)
    for ax in axes:
        ax.set_xlim(0, 9.5)
    for ax, (ta, tb, dd, title) in zip(axes, [(a, b, days, "Replay simulator (no own impact)"),
                                              (a1, b1, idays, "With calibrated market impact")]):
        hbars(ax, ["TWAP", "Our system"], [ta.mean(), tb.mean()],
              [boot_ci(ta, dd), boot_ci(tb, dd)], [GRAY, BLUE])
        d = tb - ta
        ci = boot_ci(d, dd)
        ax.set_title(title, fontsize=12, pad=24)
        sub = f"Our system − TWAP: {d.mean():+.2f} bps  (95% CI {ci[0]:+.2f} to {ci[1]:+.2f})"
        ax.text(0.0, 1.03, sub.replace("-", "−").replace("− TWAP", "− TWAP"),
                transform=ax.transAxes, color=INK2, fontsize=10)
        ax.set_xlabel("")
    axes[0].set_xlim(0, 9.5)
    fig.suptitle("Implementation shortfall on held-out days, bps (lower is better)", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", y=1.19)
    fig.text(0.01, -0.04, "Val split: 500 paired episodes on 18 unseen days (BTCUSDT, Bybit). "
             "Error bars: 95% day-clustered bootstrap CI.", color=INK2, fontsize=9.5)
    save(fig, "headline_is.png")


def fig_arms(sys_rows):
    days = np.array([r["day"] for r in sys_rows])
    a = np.array([r["A"]["is"] for r in sys_rows])
    arms = [("Scripted re-peg L3 + neutral L2\n(final system)", "B", BLUE),
            ("Trained SAC L2 + re-peg L3\n(best checkpoint)", "C", ORANGE),
            ("Trained SAC L2 + re-peg L3\n(last checkpoint)", "C_final", ORANGE)]
    vals, cis = [], []
    for _, k, _ in arms:
        d = np.array([r[k]["is"] for r in sys_rows]) - a
        vals.append(d.mean())
        cis.append(boot_ci(d, days))
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.set_xlim(-0.85, 0.65)
    hbars(ax, [x[0] for x in arms], vals, cis, [x[2] for x in arms], fmt="{:+.2f}", zero=True)
    ax.set_xlim(-0.85, 0.65)
    ax.set_title("Difference vs TWAP, bps (left of 0 = beats TWAP)")
    ax.text(0.0, -0.22, "Val, n = 500 paired episodes; 95% day-clustered CI. The learned strategist trades "
            "too aggressively and loses its edge.", transform=ax.transAxes, color=INK2, fontsize=9.5)
    save(fig, "learned_vs_scripted.png")


IMP_LABELS = {
    "I0": "No impact (replay)",
    "I1": "Main: calibrated, all fills move price",
    "I2": "Half strength",
    "I3": "Double strength",
    "I4": "Only taker fills move price",
    "I5": "Impact fades (half-life 2 min)",
}


def fig_impact(imp_rows):
    days = np.array([r["day"] for r in imp_rows])
    keys = list(IMP_LABELS)
    vals, cis, cols = [], [], []
    for k in keys:
        d = np.array([r[k]["B"]["is"] - r[k]["A"]["is"] for r in imp_rows])
        ci = boot_ci(d, days)
        vals.append(d.mean())
        cis.append(ci)
        cols.append(BLUE if ci[1] < 0 else "#9dc0ea")
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.set_xlim(-1.35, 0.3)
    hbars(ax, [IMP_LABELS[k] for k in keys], vals, cis, cols, fmt="{:+.2f}", zero=True)
    ax.set_title("Our system − TWAP under each market-impact setting, bps")
    ax.text(0.0, -0.17, "Val, n = 500. Pale bar: 95% CI crosses zero (not significant). "
            "Settings fixed before any val run.", transform=ax.transAxes, color=INK2, fontsize=9.5)
    save(fig, "edge_under_impact.png")


def fig_costs(imp_rows):
    fig, ax = plt.subplots(figsize=(8.5, 2.6))
    labels, y = ["TWAP", "Our system"], np.array([1, 0])
    for yi, arm, col in zip(y, ("A", "B"), (GRAY, BLUE)):
        base = np.mean([r["I0"][arm]["is"] for r in imp_rows])
        tot = np.mean([r["I1"][arm]["is"] for r in imp_rows])
        ax.barh(yi, base, height=0.5, color=col, zorder=2)
        ax.barh(yi, tot - base, left=base + 0.04, height=0.5, color=col, alpha=0.35, hatch="////",
                edgecolor=col, linewidth=0, zorder=2)
        ax.text(base / 2, yi, f"spread, fees, timing  {base:.2f}", ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
        ax.text(base + (tot - base) / 2, yi, f"own impact  {tot - base:.2f}", ha="center", va="center",
                color=INK, fontsize=10)
        ax.text(tot + 0.12, yi, f"{tot:.2f}", va="center", color=INK, fontsize=10.5)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, zorder=0)
    ax.set_xlim(0, 9)
    ax.set_title("Where the cost comes from: mean implementation shortfall, bps")
    ax.text(0.0, -0.32, "Val, n = 500, main impact setting. Market impact is the largest single cost "
            "for both strategies.", transform=ax.transAxes, color=INK2, fontsize=9.5)
    save(fig, "cost_breakdown.png")


def fig_days(sys_rows):
    by = defaultdict(list)
    for r in sys_rows:
        by[r["day"]].append(r["B"]["is"] - r["A"]["is"])
    items = sorted(((np.mean(v), d, len(v)) for d, v in by.items()))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(items))
    vals = [m for m, _, _ in items]
    ax.bar(x, vals, width=0.7, color=[BLUE if v < 0 else ORANGE for v in vals], zorder=2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [d[5:] for _, d, _ in items], rotation=60, fontsize=9)
    ax.yaxis.grid(True, zorder=0)
    ax.set_ylabel("bps")
    wins = sum(v < 0 for v in vals)
    ax.set_title(f"Our system − TWAP by day: better on {wins} of {len(vals)} held-out days")
    ax.text(0.0, -0.36, "Val (2025, MM-DD), no-impact simulator, mean of ~28 episodes per day. "
            "Blue = system cheaper, orange = TWAP cheaper.", transform=ax.transAxes, color=INK2, fontsize=9.5)
    save(fig, "edge_by_day.png")


def fig_episode(sys_rows):
    """Replay one val episode under TWAP and the system (no impact) and plot price + fills."""
    from scripts.phase2a_sanity_suite import TWAPPolicy, run_episode
    from src.data.split import load_split
    from src.envs.env_config import load_env_config
    from src.envs.lob_execution_env import LOBExecutionEnv
    from src.train.train_l2_system import make_system_env

    # a typical episode: paired difference closest to the median, both arms mixing maker and taker
    cand = [r for r in sys_rows if 0.3 < r["A"]["maker"] < 0.8 and 0.3 < r["B"]["maker"] < 0.9]
    med = np.median([r["B"]["is"] - r["A"]["is"] for r in sys_rows])
    seed = min(cand, key=lambda r: abs((r["B"]["is"] - r["A"]["is"]) - med))["seed"]

    log = []
    orig = LOBExecutionEnv.step

    def rec(self, action):
        n0 = len(self._episode_fills)
        out = orig(self, action)
        i = min(self._tick_idx, len(self._ticks) - 1)
        log.append((self._tick_idx - self._episode_start, self._ticks[i].mid_price,
                    list(self._episode_fills[n0:])))
        return out

    LOBExecutionEnv.step = rec
    cfg = load_env_config("configs/system_v1.yaml")
    d = load_split("val")
    fw = make_system_env(cfg, (d[0].isoformat(), d[-1].isoformat()), 3000, 10, None, cache_days=1)
    env = fw.unwrapped
    runs = {}
    env.l2_target_slice_ratio_override, env.l2_urgency = None, 0.5
    log.clear()
    res = run_episode(env, TWAPPolicy(n_slices=10), seed=seed, horizon_ticks=3000)
    runs["TWAP"] = (list(log), float(res["is_result"].is_total_bps))
    log.clear()
    fw.reset(seed=seed)
    fw.l3_model.reset()
    while True:
        *_, term, trunc, info = fw.step(np.array([1.0, 0.5], dtype=np.float32))
        if term or trunc:
            break
    runs["Our system"] = (list(log), float(info["implementation_shortfall"].is_total_bps))
    LOBExecutionEnv.step = orig
    arrival, side, q = env.arrival_price, env.side, env.qty_total

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.12})
    steps, mids, _ = zip(*runs["TWAP"][0])
    t = np.array(steps) * 0.1
    ax1.plot(t, (np.array(mids) / arrival - 1) * 1e4, color=INK2, lw=1.2, label="Mid price", zorder=1)
    for name, col, dy in (("TWAP", GRAY, 0), ("Our system", BLUE, 0)):
        lg, isb = runs[name]
        for s, _, fills in lg:
            for f in fills:
                ax1.scatter(s * 0.1, (f["price"] / arrival - 1) * 1e4 + dy, s=14 + 60 * f["qty"] / q,
                            marker="o" if f.get("is_maker") else "^",
                            facecolor=col if f.get("is_maker") else "none", edgecolor=col, lw=1.2, zorder=3)
        cum = np.cumsum([sum(f["qty"] for f in fl) for _, _, fl in lg]) / q
        ax2.step(np.array([s for s, _, _ in lg]) * 0.1, cum, where="post", color=col, lw=2,
                 label=f"{name}  (IS {isb:.2f} bps)")
    ax2.plot([0, 300], [0, 1], color=INK2, lw=1, ls=":", label="Even pace")
    ax1.set_ylabel("Price vs arrival, bps")
    ax1.yaxis.grid(True, zorder=0)
    ax1.set_title(f"One typical episode: {'buy' if side > 0 else 'sell'} order over 5 minutes (val seed {seed})", pad=20)
    ax1.text(0, 1.01, "TWAP leaves its order where it was when the price moves; the system re-pegs to the new touch.",
             transform=ax1.transAxes, color=INK2, fontsize=9.5, va="bottom")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK2, lw=1.2, label="Mid price"),
         Line2D([], [], marker="o", ls="", color=INK2, label="Passive (maker) fill"),
         Line2D([], [], marker="^", ls="", mfc="none", color=INK2, label="Aggressive (taker) fill"),
         Line2D([], [], marker="s", ls="", color=GRAY, label="TWAP"),
         Line2D([], [], marker="s", ls="", color=BLUE, label="Our system")]
    ax1.legend(handles=h, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.0), fontsize=9, handletextpad=0.3,
               columnspacing=1.0)
    ax2.set_ylabel("Fraction filled")
    ax2.set_xlabel("Seconds since order arrival")
    ax2.yaxis.grid(True, zorder=0)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlim(0, 305)
    ax2.legend(loc="lower right", fontsize=9.5)
    save(fig, "example_episode.png")


def fig_drift():
    """System - TWAP by the price drift inside each episode (T3, results/regime_t3.json)."""
    t3 = json.load(open("results/regime_t3.json"))
    names = ["Price moved our way", "Flat", "Price moved against us"]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    x = np.arange(3)
    for k, (split, col, lab) in enumerate([("tune", "#9dc0ea", "Tune days (n = 300)"), ("val", BLUE, "Val days (n = 500)")]):
        g = t3[split]["groups"]["I0"]["drift_adv"]
        vals = [r["mean"] for r in g]
        err = [1.96 * r["se"] for r in g]
        xs = x + (k - 0.5) * 0.36
        ax.bar(xs, vals, width=0.34, color=col, label=lab, zorder=2)
        ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
        for xi, v, e in zip(xs, vals, err):
            ax.text(xi + 0.03, v + (e + 0.06 if v >= 0 else -e - 0.06), f"{v:+.2f}".replace("-", "\u2212"), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-2.6, 1.6)
    ax.yaxis.grid(True, zorder=0)
    ax.set_ylabel("bps")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("Our system \u2212 TWAP, split by how the price moved during the order")
    ax.text(0.0, -0.2, "Terciles of side \u00d7 price change over the 5 minutes; no market impact; 95% day-clustered CI. "
            "Below 0 = system cheaper.", transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "edge_by_drift.png")


def fig_latency():
    """System - TWAP as order latency grows (T1, results/latency_val500.json)."""
    rows = json.load(open("results/latency_val500.json"))["rows"]
    days = np.array([r["day"] for r in rows])
    delays = [0, 1, 2, 5]
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    for suffix, col, lab, dx, dy in (("", BLUE, "No market impact", -7, -0.045),
                                     ("i", ORANGE, "With calibrated market impact", 7, 0.045)):
        vals, lo, hi = [], [], []
        for d in delays:
            x = np.array([r[f"L{d}{suffix}"]["B"]["is"] - r[f"L{d}{suffix}"]["A"]["is"] for r in rows])
            c = boot_ci(x, days)
            vals.append(x.mean())
            lo.append(x.mean() - c[0])
            hi.append(c[1] - x.mean())
        ms = [d * 100 + dx for d in delays]
        ax.errorbar(ms, vals, yerr=[lo, hi], color=col, lw=2, marker="o", ms=7, capsize=3, label=lab, zorder=3)
        for m, v in zip(ms, vals):
            ax.text(m + 2 * dx, v + dy, f"{v:+.2f}".replace("-", "\u2212"), va="center",
                    ha="left" if dx > 0 else "right", fontsize=9.5, color=col, fontweight="bold",
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=0.5), zorder=4)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks([0, 100, 200, 500])
    ax.set_xlabel("Order latency (ms)")
    ax.set_ylabel("bps")
    ax.set_xlim(-60, 600)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.set_title("Our system \u2212 TWAP as order latency grows (below 0 = system cheaper)")
    ax.text(0.0, -0.3, "Val, n = 500 paired episodes, both strategies with the same latency; 95% day-clustered CI.",
            transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "edge_vs_latency.png")


def fig_fees():
    """System - TWAP as a function of the taker-maker fee gap (T2, results/fees_t2.json)."""
    t2 = json.load(open("results/fees_t2.json"))["val"]
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    for key, col, lab in (("L0", BLUE, "No market impact"), ("L0i", ORANGE, "With calibrated market impact")):
        c = t2[key]["curve"]
        g = np.array([p["gap"] for p in c])
        m = np.array([p["mean"] for p in c])
        e = 1.96 * np.array([p["se"] for p in c])
        ax.fill_between(g, m - e, m + e, color=col, alpha=0.15, linewidth=0)
        ax.plot(g, m, color=col, lw=2, label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(3.5, color=INK2, lw=1, ls=":")
    ax.text(3.45, 0.35, "our setting\n(maker 2, taker 5.5)", ha="right", va="top", fontsize=9, color=INK2)
    ax.set_xlabel("Fee gap: taker fee \u2212 maker fee (bps)")
    ax.set_ylabel("bps")
    ax.set_xlim(0, 4)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("Our system \u2212 TWAP as the fee gap changes (below 0 = system cheaper)")
    ax.text(0.0, -0.3, "Val, n = 500, same fills recomputed under each fee schedule; shaded: 95% day-clustered CI.",
            transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "edge_vs_fee_gap.png")


def fig_signal():
    """Gain over the plain system vs measured signal correlation (T5, results/t5_eval.json)."""
    ev = json.load(open("results/t5_eval.json"))["stats_off"]
    corr = json.load(open("results/t5_corr.json"))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    for fam, h, col, lab in (("L3", 30, BLUE, "Execution tactics (30 s signal)"),
                             ("L2", 300, ORANGE, "Pacing the whole order (5 min signal)")):
        pts = []
        for name, v in ev.items():
            if not name.startswith(fam + "_"):
                continue
            rho = float(name.split("_")[2 if fam == "L3" else 1][1:])
            if rho == 0.0:
                continue
            pts.append((corr[f"{h}|{rho}"], v["mean"], 1.96 * v["se"]))
        pts.sort()
        x, y, e = (np.array(a) for a in zip(*pts))
        ax.fill_between(x, y - e, y + e, color=col, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=col, lw=2, marker="o", ms=6, label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(0.15, color=INK2, lw=1, ls=":")
    ax.text(0.16, -1.55, "our honest signal\n(corr 0.15 at 30 s)", fontsize=9, color=INK2, va="bottom")
    ax.set_xlabel("Correlation of the signal with the real future move")
    ax.set_ylabel("bps vs plain system")
    ax.set_xlim(0, 1.0)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("What a price signal of a given quality would be worth (below 0 = cheaper)")
    ax.text(0.0, -0.3, "Tune days, n = 300 fresh episodes, no impact; synthetic signal from the real future move; "
            "95% day-clustered CI.", transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "edge_vs_signal.png")


def fig_decay():
    """Honest signal correlation vs horizon, overall and by volatility regime (results/signal_horizon_regime.json)."""
    r = json.load(open("results/signal_horizon_regime.json"))["real"]
    hz = [("5s", 5), ("10s", 10), ("30s", 30), ("60s", 60), ("2min", 120), ("5min", 300)]
    x = np.array([s for _, s in hz])
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.axvspan(4, 20, color=GRID, alpha=0.6, linewidth=0)
    ax.text(5.2, 0.42, "moves smaller than\nthe fee gap", fontsize=9, color=INK2, va="top")
    for key, col, lab in (("all", INK, "All conditions"), ("vol:low", BLUE, "Calm market (low volatility)"),
                          ("vol:high", ORANGE, "Volatile market (high volatility)")):
        if key == "all":
            st = [r["all"][h]["global"] for h, _ in hz]
        else:
            st = [r["cells"][f"{h}|{key}"]["global"] for h, _ in hz]
        y = np.array([s["corr"] for s in st])
        lo, hi = np.array([s["lo"] for s in st]), np.array([s["hi"] for s in st])
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, linewidth=0)
        ax.plot(x, y, color=col, lw=2, marker="o", ms=5, label=lab)
    ax.axhline(0.30, color=INK2, lw=1, ls="--")
    ax.text(330, 0.305, "pass bar 0.30", fontsize=9, color=INK2, va="bottom")
    ax.axhline(0.45, color=INK2, lw=1, ls=":")
    ax.text(330, 0.455, "tactics need ~0.45", fontsize=9, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["5 s", "10 s", "30 s", "60 s", "2 min", "5 min"])
    ax.set_xlim(4, 900)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("Prediction horizon")
    ax.set_ylabel("Correlation with real move")
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper right", fontsize=9.5, bbox_to_anchor=(0.80, 1.0))
    ax.set_title("Our honest order-book signal fades within seconds, in every market regime")
    ax.text(0.0, -0.3, "Check days Jun 1 - Jul 15 2025 (model fit on Feb-May); 95% day-clustered CI. "
            "Leak-free features only.", transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "signal_decay.png")


def fig_hour():
    """1-hour orders (T14, results/t14_val.json): system - same-schedule TWAP by impact model and order size."""
    rows = json.load(open("results/t14_val.json"))["rows"]
    days = np.array([r["day"] for r in rows])
    imps = [("off", "No market impact"), ("I1", "Impact, permanent"), ("I5", "Impact, 2-min decay")]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    for size, col, lab, dx in (("def", BLUE, "Typical order (median 0.8% of the hour's volume)", -0.11),
                               ("p3", ORANGE, "Large order (3% of the hour's volume)", 0.11)):
        vals, lo, hi = [], [], []
        for imp, _ in imps:
            x = np.array([r[size][imp]["B"]["is"] - r[size][imp]["A"]["is"] for r in rows])
            c = boot_ci(x, days)
            vals.append(x.mean())
            lo.append(x.mean() - c[0])
            hi.append(c[1] - x.mean())
        xs = [i + dx for i in range(len(imps))]
        ax.errorbar(xs, vals, yerr=[lo, hi], color=col, lw=0, elinewidth=2, marker="o", ms=8, capsize=3,
                    label=lab, zorder=3)
        for xi, v in zip(xs, vals):
            ax.text(xi + (0.05 if dx > 0 else -0.05), v, f"{v:+.2f}".replace("-", "\u2212"), va="center",
                    ha="left" if dx > 0 else "right", fontsize=9.5, color=INK,
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=0.5), zorder=4)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(imps)), [n for _, n in imps])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(imps) - 0.4)
    ax.set_ylim(-0.85, 0.3)
    ax.set_ylabel("bps")
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.set_title("1-hour orders: our system \u2212 TWAP on the same schedule (below 0 = system cheaper)")
    ax.text(0.0, -0.22, "Val, n = 300 paired episodes on 18 days; 95% day-clustered CI. "
            "The only difference between the two is re-pegging.", transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "hour_orders.png")


def main():
    sys_rows = json.load(open(SYS))["rows"]
    imp_rows = json.load(open(IMP))["rows"]
    fig_headline(sys_rows, imp_rows)
    fig_arms(sys_rows)
    fig_impact(imp_rows)
    fig_costs(imp_rows)
    fig_days(sys_rows)
    fig_drift()
    fig_latency()
    fig_fees()
    fig_signal()
    fig_decay()
    fig_hour()
    if "--episode" in sys.argv:
        fig_episode(sys_rows)


if __name__ == "__main__":
    main()
