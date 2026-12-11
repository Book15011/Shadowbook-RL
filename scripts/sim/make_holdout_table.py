"""Builds p3_holdout_table.py from p3_calib.py's table code (lines 1-555), changed only in its date window and in
reading the lists frozen on April-May. Every edit is an asserted single replacement."""
import sys
# usage: make_holdout_table.py [scripts/sim/p3_calib.py] [scripts/sim/p3_holdout_table.py]
SRC = sys.argv[1] if len(sys.argv) > 1 else "p3_calib_repo.py"
DST = sys.argv[2] if len(sys.argv) > 2 else "p3_holdout_table.py"
src = open(SRC, encoding="utf-8").read().split("\n")
body = "\n".join(src[:555]) + "\n"
s = body
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:90], s.count(a))
    s = s.replace(a, b)

# ---- docstring head
i0 = s.index('"""Pillar 3 CALIBRATION-ONLY pre-analysis')
i1 = s.index("Population (primary cell, PROVISIONAL mapping):")
s = s[:i0] + '''"""Pillar 3 metaorder table for a WINDOW (amendment 5.36, "Code for June-August": "The table is built by
p3_calib.py's table code, changed only in its date window. It uses the frozen exclusion lists, mapping, b_floor,
D2-bc corrections, benchmark v2 and 5.28 rule"). This file is p3_calib.py lines 1-555 (the table code) with
asserted edits only (make_holdout_table.py); the power analysis and the pre-freeze checks are removed.
Modes:
  cal  2026-04-01..05-31, scoring from 04-02 (04-01 history only), exactly as p3_calib.py. It reproduces the stored
       April-May table and WRITES the frozen inputs (market-making masters, the HL state reference and norm,
       b_floor) to <frozen_json>.
  ja   loads 2026-05-22..08-31 (May 22-31 = history for the causal sigma_D / V_D, the previous day's spread, the
       60-min pre-start windows and the run reconstruction); scores metaorders starting 2026-06-01..08-31; READS
       <frozen_json>; asserts that nothing at or after 2026-09-01 is read. No cost statistic is computed or
       printed (blind gate, 5.36).
''' + s[i1:]
rep('usage: p3_calib.py <hl_btc_dir> <hl_meta_dir> <repo_root> <out_json> <table_npz> <bybit_benchmark_npz>\n"""',
    'usage: p3_holdout_table.py <cal|ja> <hl_btc_dir> <hl_meta_dir> <repo_root> <out_json> <table_npz> '
    '<bybit_benchmark_npz> <frozen_json>\n"""')
rep("  - starts on 2026-04-01 (history only);\n",
    "  - starts on a history day (cal: 2026-04-01; ja: 2026-05-22..31);\n")
rep("Power (rules written before the run):\n",
    "Power (p3_calib.py's rules, kept verbatim for reference; this file does not run the power analysis):\n")
# review 2026-12-11 (holdout code review): pin benchmark v2 and the metadata; report-only data checks; labels
rep('''    inputs_md5["hl_meta/twap_dir"] = hh.hexdigest()
''', '''    inputs_md5["hl_meta/twap_dir"] = hh.hexdigest()
    meta_md5 = {k: v for k, v in inputs_md5.items() if k.startswith("hl_meta/")}
    if mode == "ja":       # the frozen mapping, vault list and benchmark v2 (5.36)
        assert meta_md5 == FROZEN["hl_meta_md5"], "address metadata differ from the April-May run"
        assert inputs_md5["bybit_benchmark_npz"] == BENCH_V2_MD5, "not benchmark v2"
        assert float(FROZEN["b_floor"]) == B_FLOOR_FROZEN
    else:
        FROZEN["hl_meta_md5"] = meta_md5
''')
rep('"addresses_in_btc_apr_may"', '"addresses_in_btc_window"')
rep('''    out["pauses_apr_may"] = len(pauses)
''', '''    out["pauses_window"] = len(pauses)
    # report-only (review 2026-12-11; not applied, as in p3_calib): 5.13's day rule (>= 1,430 book snapshots) and
    # gaps > 60 s without trades in which the book mid moved (not pauses)
    nb_day = collections.Counter((bt // 86400000).tolist())
    out["report_only_data_checks"] = {
        "days_below_1430_book_snapshots": {datetime.fromtimestamp(k_ * 86400, timezone.utc).strftime("%Y-%m-%d"):
                                           int(v_) for k_, v_ in sorted(nb_day.items()) if v_ < 1430},
        "trade_gaps_over_60s_with_mid_change": int(len(gi) - len(pauses))}
''')
# ---- window constants
rep('''CAL0 = "2026-04-01"
S0 = int(datetime(2026, 4, 1, tzinfo=timezone.utc).timestamp() * 1000)
CAL_END = int(datetime(2026, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
NS = (CAL_END - S0) // 1000
''', '''def _ms(y_, m_, d_):
    return int(datetime(y_, m_, d_, tzinfo=timezone.utc).timestamp() * 1000)


# mode -> (first loaded day, first scored day, end of window (exclusive), month globs)
WINDOWS = {"cal": ("2026-04-01", _ms(2026, 4, 2), _ms(2026, 6, 1), ("2026-04-*", "2026-05-*")),
           "ja": ("2026-05-22", _ms(2026, 6, 1), _ms(2026, 9, 1),
                  ("2026-05-2[2-9]", "2026-05-3[01]", "2026-06-*", "2026-07-*", "2026-08-*"))}
CAL0 = S0 = CAL_END = NS = SCORE0 = None
BENCH_V2_MD5 = "98b8c665718b71db0b13756d0faba07e"     # results/sim/p3_bybit_benchmark.npz (v2, 5.36)
B_FLOOR_FROZEN = 0.4117619145045019                   # p3_power.json weights.b_floor_bps2 (April-May)
''')
rep('def main(d, meta, root, outp, tabp, benchp):\n    t_start = time.time()\n',
    '''def main(mode, d, meta, root, outp, tabp, benchp, frozenp):
    global CAL0, S0, CAL_END, NS, SCORE0
    t_start = time.time()
    CAL0, SCORE0, CAL_END, globs_ = WINDOWS[mode]
    S0 = _ms(*[int(v) for v in CAL0.split("-")])
    NS = (CAL_END - S0) // 1000
    assert CAL_END <= _ms(2026, 9, 1), "2026-09-01 onward is untouched"
    FROZEN = json.load(open(frozenp)) if mode == "ja" else {}
''')
rep('"scripts/sim/p3_calib.py")}', '"scripts/sim/p3_calib.py")}\n    inputs_md5["p3_holdout_table.py"] = md5(__file__)')
rep('''    F = f"{d}/fills/date=2026-0[45]-*.parquet"
    B = f"{d}/books/date=2026-0[45]-*.parquet"
''', '''    Fl = sorted(q for g_ in globs_ for q in glob.glob(f"{d}/fills/date={g_}.parquet"))
    Bl = sorted(q for g_ in globs_ for q in glob.glob(f"{d}/books/date={g_}.parquet"))
    assert len(Fl) == len(Bl) == (CAL_END - S0) // 86400000, (len(Fl), len(Bl))
    F = "[" + ", ".join(f"'{q}'" for q in Fl) + "]"
    B = "[" + ", ".join(f"'{q}'" for q in Bl) + "]"
''')
rep("FROM read_parquet('{F}')", "FROM read_parquet({F})", 2)
rep("FROM read_parquet('{B}')", "FROM read_parquet({B})")
rep('''    out = {"version": "P3 calibration pre-analysis v1", "window": [CAL0, "2026-05-31"],''',
    '''    out = {"version": "P3 metaorder table (p3_calib.py table code)", "mode": mode,
           "window_loaded": [CAL0, datetime.fromtimestamp(CAL_END / 1000 - 86400, timezone.utc).strftime("%Y-%m-%d")],
           "first_scored_day": datetime.fromtimestamp(SCORE0 / 1000, timezone.utc).strftime("%Y-%m-%d"),''')
rep('''    out["exclusion_lists"] = {"mm_masters": int(is_mm.sum()), "vault_masters": int(is_vault_m.sum())}
''', '''    if mode == "ja":       # 5.3: market makers decided on calibration days only, frozen as a list
        mm_set = set(FROZEN["mm_masters"])
        is_mm = np.array([str(v) in mm_set for v in mnames], dtype=bool)
    else:
        FROZEN["mm_masters"] = sorted(str(v) for v in mnames[is_mm])
    out["exclusion_lists"] = {"mm_masters": int(is_mm.sum()), "vault_masters": int(is_vault_m.sum())}
''')
rep('''           "rules": __doc__.split("Population")[1].replace(
               __doc__[__doc__.index("v3 additions"):__doc__.index("usage: p3_calib.py")], ""), "n_taker_fills": int(n_tape)}''',
    '''           "rules": __doc__.split("usage:")[0], "n_taker_fills": int(n_tape)}''')
# HL state reference: frozen from April-May in ja mode
rep('''    s0b = np.arange(S0 + 86400000, CAL_END - 300000, 300000)
    stb = state(s0b)
    hv = np.bincount(((tt // 3600000) % 24).astype(int), sz, minlength=24)
    ref_hl = {"depth5m": float(np.median(stb["depth5m"])), "vol60": float(np.median(stb["vol60"])),
              "gross5m": float(np.median(stb["gross5m"])), "tod": [float(x) for x in hv / hv.mean()]}
''', '''    s0b = np.arange(S0 + 86400000, CAL_END - 300000, 300000)
    stb = state(s0b)
    hv = np.bincount(((tt // 3600000) % 24).astype(int), sz, minlength=24)
    ref_hl = {"depth5m": float(np.median(stb["depth5m"])), "vol60": float(np.median(stb["vol60"])),
              "gross5m": float(np.median(stb["gross5m"])), "tod": [float(x) for x in hv / hv.mean()]}
    if mode == "ja":       # 5.8 V1: the HL state reference is the calibration medians (frozen)
        ref_hl = FROZEN["ref_hl"]
''')
rep('''    norm_hl = float(np.sum(mraw * Xb) / np.sum(Xb))
''', '''    norm_hl = float(np.sum(mraw * Xb) / np.sum(Xb))
    if mode == "ja":
        norm_hl = float(FROZEN["norm_hl"])
    else:
        FROZEN["ref_hl"], FROZEN["norm_hl"] = ref_hl, norm_hl
''')
# scoring window
rep("    keep = valid & ok_p0 & (gday > days[0]) & (~is_vault_m[gm]) & (~is_mm[gm]) & (~near_pause) & np.isfinite(sig)\n",
    "    keep = valid & ok_p0 & (gday >= SCORE0 // 86400000) & (~is_vault_m[gm]) & (~is_mm[gm]) & (~near_pause) & \\\n"
    "        np.isfinite(sig)\n    assert np.all(t1[keep] < CAL_END)\n"
    "    out[\"kept_ending_in_last_30_min_of_window\"] = int(np.sum(keep & (t1 >= CAL_END - 1800000)))\n")
rep('''    month = np.where(t0 < int(datetime(2026, 5, 1, tzinfo=timezone.utc).timestamp() * 1000), 4, 5)
''', "")
rep('''    out["counts"] = {"valid_primary_cell": int(valid.sum()),
                     "minus_day_2026_04_01": int((valid & (gday > days[0])).sum()),
                     "minus_vault_masters": int((valid & (gday > days[0]) & ~is_vault_m[gm]).sum()),
                     "minus_mm_masters": int((valid & (gday > days[0]) & ~is_vault_m[gm] & ~is_mm[gm]).sum()),
                     "minus_pause_windows": int((valid & (gday > days[0]) & ~is_vault_m[gm] & ~is_mm[gm]''',
    '''    sc_ = gday >= SCORE0 // 86400000
    out["counts"] = {"valid_primary_cell": int(valid.sum()),
                     "minus_history_days": int((valid & sc_).sum()),
                     "minus_vault_masters": int((valid & sc_ & ~is_vault_m[gm]).sum()),
                     "minus_mm_masters": int((valid & sc_ & ~is_vault_m[gm] & ~is_mm[gm]).sum()),
                     "minus_pause_windows": int((valid & sc_ & ~is_vault_m[gm] & ~is_mm[gm]''')
# blind: no cost statistics in the JSON
i0 = s.index("    qd = lambda x: [round(float(v), 4) for v in np.nanpercentile(x[K_], [10, 50, 90])]")
s = s[:i0] + '''    qd = lambda x: [round(float(v), 4) for v in np.nanpercentile(x[K_], [10, 50, 90])]
    out["descriptive_p10_p50_p90"] = {     # membership and predictions only: no realised cost (blind, 5.36)
        "Q_btc": qd(Q), "Q_over_VD": qd(Q / V), "duration_s": qd(Tsec), "participation": qd(eta),
        "n_orders": qd(nord.astype(float)), "E2_pred_bps": qd(pred["E2"]), "E3_pred_bps": qd(pred["E3"]),
        "half_spread_bps": qd(half_s), "sqrt_b_bps": qd(np.sqrt(b)), "m_hl": qd(m_hl), "m_bybitref": qd(m_bb)}

    # ---- weights (b_floor frozen on April-May) and the institutional regime (5.28 rule, benchmark v2)
    if mode == "ja":
        b_floor = float(FROZEN["b_floor"])
    else:
        b_floor = float(np.quantile(b[K_], B_FLOOR_Q))
        FROZEN["b_floor"] = b_floor
    wN = 1.0 / np.maximum(b, b_floor)
    BM = np.load(benchp)
    qv_lo, qv_hi = np.percentile(BM["qv"], [5, 95])
    et_lo, et_hi = np.percentile(BM["eta"], [5, 95])
    inst = keep & (Q / V >= qv_lo) & (Q / V <= qv_hi) & (eta >= et_lo) & (eta <= et_hi) & (Tsec >= 60) & (Tsec <= 1800)
    out["institutional"] = {"bounds": {"Q_over_VD": [float(qv_lo), float(qv_hi)],
                                       "participation": [float(et_lo), float(et_hi)], "duration_s": [60, 1800]},
                            "n": int(inst.sum()), "masters": int(len(np.unique(gm[inst])))}
    out["b_floor_bps2"] = b_floor
    out["inputs_md5"] = inputs_md5
    out["secs"] = round(time.time() - t_start, 1)
    if mode == "cal":
        FROZEN["source"] = "p3_holdout_table.py cal mode (April-May); amendment 5.3, 5.8 V1, 5.9"
        with open(frozenp, "w") as fh:
            json.dump(FROZEN, fh, indent=1)
    out["frozen_inputs_md5"] = md5(frozenp)
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=True, default=float)
    np.savez_compressed(tabp, keep=keep, t0=t0, t1=t1, eps=eps, Q=Q, V=V, sig=sig, y=y, y_raw=y_raw, b=b,
                        fee_bps=fee_bps, Tsec=Tsec, eta=eta, nord=nord, nfill=nfill, master=gm, day=gday,
                        m_hl=m_hl, m_bb=m_bb, omega=omega, dnext=dnext, s2=s2,
                        **{f"pred_{k}": v for k, v in pred.items()}, **{f"r_{h}": v for h, v in resp.items()},
                        **{f"pre_{h}": v for h, v in pre.items()}, **{f"e3lvl_{h}": v for h, v in e3_lvl.items()},
                        z_hl=z_hl, valid=valid, near_pause=near_pause, taker_share=taker_share, inst=inst,
                        wN=wN, depth5m=st0["depth5m"], master_name=mnames[gm].astype(str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rules",)}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main(*sys.argv[1:9])
'''
open(DST, "w", encoding="utf-8", newline="\n").write(s)
print("written", s.count("\n"))
