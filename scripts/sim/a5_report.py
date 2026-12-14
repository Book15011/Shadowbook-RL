"""A5-C report tables (markdown) from the raw outputs. It computes nothing new except counts and the joint verdict of
5.37: both tests pass -> E2 x 0.364 is the central amplitude candidate; otherwise the expanded ensemble is kept.
usage: a5_report.py <p2 json[.gz]> <hl confirm json> <hl table json>
"""
import gzip
import json
import sys


def rd(p):
    return json.load(gzip.open(p) if p.endswith(".gz") else open(p))


def f(x, n=2):
    return "—" if x is None else (x if isinstance(x, str) else f"{x:.{n}f}".replace("-", "−"))


def iv(c, n=2):
    return "—" if c is None else f"[{f(c[0], n)}, {f(c[1], n)}]"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def main(p2, hl, tb):
    P, Hc, T = rd(p2), rd(hl), rd(tb)
    t, h, A = P["test"], Hc["test"], P["analysis"]
    both = t["pass"] and h["pass"]
    unin = "the Bybit test was uninformative: " + "; ".join(t["uninformative_reasons"]) if t["uninformative"] else ""   # C2
    print(f"Bybit day set: {P['set']} ({P['note']}); Hyperliquid: {Hc['mode']}, scored {Hc['window_scored']}\n")
    print("## Verdict\n")
    c = t["models"]["E2xK_R1"]
    table(["Test", "Result", "Passed"], [
        ["Bybit, bursts at 300 s", f"{len(c['raw']['slope_weakness'])} (R-raw) and {len(c['ctl']['slope_weakness'])} (R-ctl) "
         f"slope weaknesses in {c['raw']['powered']} and {c['ctl']['powered']} powered buckets",
         ("yes" if t["pass"] else "**no**") + (", but **uninformative**: " + "; ".join(t["uninformative_reasons"])
                                                if t["uninformative"] else "")],
        ["Hyperliquid, reserved window", f"λ = {f(h['lambda'], 3)} {iv(h['ci95_reported'], 3)}; upper end {f(h['ci95_reported'][1], 5)}, "
         f"limit {f(h['limit'], 5)}",
         "yes" if h["pass"] else "**no**: " + "; ".join(h["reasons_not_passed"])]])
    print("**Joint (5.37):** " + ("both passed: E2 × 0.364 is the central amplitude candidate" if both else
                                  "not confirmed: the expanded ensemble is kept") + (f" ({unin})" if unin else "") + ".\n")
    print("## Bybit: the test by model\n")
    rows = []
    for m, lab in (("E2xK_R1", "E2 × 0.364 (candidate)"), ("E2", "E2 × 1"), ("E2xK_RAW", "E2 × 0.429 (sensitivity)")):
        for tg in ("raw", "ctl"):
            o = t["models"][m][tg]
            B = A["keys"][t["key"]]["targets"][tg]["buckets"]
            pe = [b for b in B if B[b]["models"]["E2"]["powered"]]
            rows.append([lab, "R-" + tg, f"{o['powered']} of {t['buckets']}", len(o["slope_weakness"]),
                         len(o["slope_weakness_broad_holm"]), len(o["bias_weakness"]),
                         f"{len(o['powered_for_E2_but_not_for_this_model'])} of {len(pe)}"])
    table(["Model", "Target", "Powered buckets", "Slope weaknesses", "of these, broad Holm", "Bias weaknesses",
           "Powered for E2 only"], rows)
    for tg in ("raw", "ctl"):
        for m in ("E2xK_R1", "E2"):
            o = t["models"][m][tg]
            print(f"- {m}, R-{tg}: slope weakness in {', '.join(o['slope_weakness']) or 'none'}; "
                  f"bias weakness in {', '.join(o['bias_weakness']) or 'none'}")
        print(f"- no power for the candidate, R-{tg}: {', '.join(t['models']['E2xK_R1'][tg]['unpowered_buckets']) or 'none'}")
    print()
    print("## Bybit: buckets with power for E2 but not for the candidate (no power: not a test)\n")
    rows = []
    for tg in ("raw", "ctl"):
        B = A["keys"][t["key"]]["targets"][tg]["buckets"]
        for b in t["models"]["E2xK_R1"][tg]["powered_for_E2_but_not_for_this_model"]:
            q, e = B[b]["models"]["E2xK_R1"], B[b]["models"]["E2"]
            rows.append(["R-" + tg, b, f"{B[b]['n']:,}", f(q["slope"][0]) + " " + iv(q["slope"][1:]), f(q["cost_err_at_median"]),
                         f(q["bias"][0]) + " " + iv(q["bias"][1:]), f(q["mdb"]) + " / " + f(q["threshold"]),
                         ", ".join(e["weakness"]) or "—"])
    table(["Target", "Bucket", "Units", "Slope, × 0.364", "Cost error at the median (bp)", "Bias (bp)",
           "Detectable bias / limit (bp)", "Weakness, E2"], rows)
    for key, title in ((t["key"], "Bursts at 300 s"), ("A_5m", "5-minute flow (P2-A)"), ("A_1m", "1-minute flow (P2-A)")):
        print(f"## {title}: realised and predicted by size\n")
        rows = []
        for tg in ("raw", "ctl"):
            for b, r in A["keys"][key]["targets"][tg]["buckets"].items():
                if b.split(":")[0] not in ("all", "size"):
                    continue
                q, e = r["models"]["E2xK_R1"], r["models"]["E2"]
                rows.append(["R-" + tg, b, f"{r['n']:,}", f(r["real_mean"]) + " " + iv(r["real_mean_ci"]), f(e["pred_mean"][0]),
                             f(q["pred_mean"][0]), f(q["bias"][0]) + " " + iv(q["bias"][1:]),
                             f(q["slope"][0]) + " " + iv(q["slope"][1:]), f(e["slope"][0]) + " " + iv(e["slope"][1:]),
                             "yes" if q["powered"] else "no", "yes" if e["powered"] else "no",
                             ", ".join(q["weakness"]) or "—", ", ".join(e["weakness"]) or "—"])
        table(["Target", "Bucket", "Units", "Realised (bp)", "E2", "E2 × 0.364", "Bias of × 0.364", "Slope, × 0.364",
               "Slope, E2", "Powered, × 0.364", "Powered, E2", "Weakness, × 0.364", "Weakness, E2"], rows)
    print("## Hyperliquid: gate, reliability and sensitivities\n")
    g, r, md = Hc["gate"], Hc["primary_iii"], Hc["master_day_weighting"]
    mp = T["mapping"]
    short = T["a5c"].get("structure", {}).get("days_below_1430_book_snapshots")
    table(["Item", "Value"], [
        ["Blind gate (30 effective clusters, 100 masters)", f"{f(g['iii']['effective_clusters_kish_estimand_weight'], 0)} clusters, "
         f"{g['iii']['masters']} masters: {'passed' if g['iii']['pass'] else 'FAILED'}"],
        ["Metaorders, days", f"{g['iii']['n']:,}, {g['iii']['days']}"],
        ["Reliability", f"{r['reliable']} (width ratio {f(r['width_ratio_jk_vs_wider_wcr'])}, without the 3 largest clusters "
         f"{f(r['lambda_without_3_largest_clusters'], 3)}, upper-reach ratio {f(r['upper_reach_ratio'])})"],
        ["λ, primary", f(r["lambda"], 3) + " " + iv(r["ci95_reported"], 3)],
        ["U below 1 / below 0.715 (the 0.429 sensitivity)", f"{h['U_below_1']} / {h['sensitivity_0.429']['U_below_limit']}"],
        ["λ, master-day weighting", f(md["lambda"], 3) + " " + iv(md["ci95_reported"], 3) +
         f"; gate {md['gate_pass']}, reliable {md['reliable']}, U below the limit {md['U_below_limit']}"],
        ["Taker volume with a mapped account (target 90%)", f"{100 * mp['taker_volume_share_with_role']:.1f}%" +
         ("" if mp["taker_volume_share_with_role"] >= 0.90 else " — **logged deviation from 5.4**")],
        ["Days below 1,430 book snapshots (kept)", "not checked" if short is None else "none" if not short else
         ", ".join(f"{k} ({v})" for k, v in short.items()) + " — **logged deviation from 5.13**"]])
    co = Hc["composition"]
    rows = [[k, v["n"], v["masters"], f(v["lambda"]) + " " + iv(v.get("ci95_reported") or v.get("ci95_jackknife_2w"))]
            for k, v in (("one-day masters", co["one_day_masters"]), ("multi-day masters", co["multi_day_masters"]),
                         *co["lambda_by_month"].items())]
    table(["Subset", "Metaorders", "Masters", "λ"], rows)
    print("## Hyperliquid: residual bias by stratum (bp; positive = the model under-predicts)\n")
    rows = []
    for k, v in Hc["strata"].items():
        if isinstance(v, dict) and "residual_bias" in v:
            b = v["residual_bias"]
            lam = v.get("lambda") or {"lambda": r["lambda"], "ci95_reported": r["ci95_reported"]}
            rows.append([k, v["n"], f"{100 * v['share_lambda_weight']:.0f}%", f(lam["lambda"]) + " " +
                         iv(lam.get("ci95_reported")), f(v["mean_cost_bp"]), f(v["mean_E2_prediction_bp"]),
                         *(f(b[m]["mean_residual_bp"]) + " " + iv(b[m]["ci95_jackknife_2w"]) for m in ("K_R1", "K_RAW", "E2"))])
    table(["Stratum", "Metaorders", "λ weight", "λ", "Mean cost", "E2 predicts", "Residual, × 0.364", "Residual, × 0.429",
           "Residual, E2"], rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:4])
