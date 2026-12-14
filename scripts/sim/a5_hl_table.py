"""A5-C, Hyperliquid: the frozen June-August table code (p3_holdout_table.py, unchanged) on another date window.
p3_holdout_table.main("ja", ...) is the branch that READS the frozen exclusion lists, mapping, state reference and
b_floor; only its WINDOWS["ja"] entry is replaced here (5.37: "the frozen June-August pipeline").
Windows:
  reserved   loads 2025-12-15..2026-03-31; 12-15 is history only, scoring starts on 12-16 (Amendment 7, C5); nothing
             from 2026-04-01 on is read. Sealed: needs a5_common.guard. A blind structural check runs first.
  check_ja   June-August unchanged: must reproduce the stored June-August table.
  check_cal  April-May through the replaced window (one history day, as the reserved window): must reproduce the
             stored April-May table.
Structural check (labels and counts only; no price, size or cost): 107 fill and 107 book files; every column that the
table code reads exists, with the same type as in a seen file (2026-06-01); every day has fills, TWAP-labelled rows and
book snapshots; `side` is exactly {buy, sell} on every day; every maker row has exactly one taker row with its trade id; the window
has liquidation rows. If it fails, the run stops before the table is built and the user is asked (Amendment 7). Days
below 1,430 book snapshots are reported and kept, as in the frozen pipeline.
  check_structure  the same check on 2026-05-22..08-31 (seen data); nothing else is done.
usage: a5_hl_table.py <reserved|check_ja|check_cal|check_structure> <hl_btc_dir> <hl_meta_dir> <repo_root> <out_json> <table_npz>
       <bybit_benchmark_npz> <frozen_json> [--open-sealed]
"""
import glob
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_MD5 = "773324a7b96ee850e14f758ee2d04cf3"        # the June-August run (results/sim/p3_holdout_table_ja.json)
GLOBS_RS = ("2025-12-1[5-9]", "2025-12-2[0-9]", "2025-12-3[01]", "2026-01-*", "2026-02-*", "2026-03-*")
FILL_COLS = ("timestamp", "address", "side", "direction", "price", "size", "crossed", "trade_id", "order_id", "twap_id",
             "fee", "is_liquidation")
BOOK_COLS = ("time", "bids", "asks")
GLOBS_JA = ("2026-05-2[2-9]", "2026-05-3[01]", "2026-06-*", "2026-07-*", "2026-08-*")


def load(name):
    spec = importlib.util.spec_from_file_location(name, f"{HERE}/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def structure(d, globs, n_days, ref):
    """Labels and counts only. ref = the folder of a seen period, for the column types. Returns (ok, report)."""
    import duckdb
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")

    def types(f, cols):
        t = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall()}
        return {c: t.get(c) for c in cols}
    fl = sorted(q for g in globs for q in glob.glob(f"{d}/fills/date={g}.parquet"))
    bl = sorted(q for g in globs for q in glob.glob(f"{d}/books/date={g}.parquet"))
    rep = {"fill_files": len(fl), "book_files": len(bl), "days": {}, "column_differences": {}}
    tf, tb = types(f"{ref}/fills/date=2026-06-01.parquet", FILL_COLS), types(f"{ref}/books/date=2026-06-01.parquet", BOOK_COLS)
    assert None not in tf.values() and None not in tb.values()
    for f, b in zip(fl, bl):
        df, db = types(f, FILL_COLS), types(b, BOOK_COLS)
        if df != tf or db != tb:
            rep["column_differences"][os.path.basename(f)[5:15]] = {c: [v, {**tf, **tb}[c]] for c, v in {**df, **db}.items()
                                                                    if v != {**tf, **tb}[c]}
            continue
        sides = sorted(str(r[0]) for r in con.execute(f"SELECT DISTINCT side FROM read_parquet('{f}')").fetchall())
        mk = con.execute(f"SELECT count(*) FROM read_parquet('{f}') WHERE NOT crossed").fetchone()[0]
        jn = con.execute(f"SELECT count(*) FROM (SELECT trade_id FROM read_parquet('{f}') WHERE NOT crossed) JOIN "
                         f"(SELECT trade_id FROM read_parquet('{f}') WHERE crossed) USING (trade_id)").fetchone()[0]
        q = con.execute(f"SELECT count(*), count(*) FILTER (WHERE crossed), count(*) FILTER (WHERE twap_id > 0), "
                        f"count(*) FILTER (WHERE is_liquidation), count(DISTINCT address) FROM read_parquet('{f}')").fetchone()
        nb = con.execute(f"SELECT count(*) FROM read_parquet('{b}')").fetchone()[0]
        rep["days"][os.path.basename(f)[5:15]] = {"rows": q[0], "taker_rows": q[1], "twap_rows": q[2], "liq_rows": q[3],
                                                  "addresses": q[4], "book_rows": nb, "sides": sides,
                                                  "maker_rows_minus_pairs": mk - jn}
    con.close()
    D = rep["days"].values()
    full = len(rep["days"]) == n_days
    rep["checks"] = {"files": len(fl) == len(bl) == n_days and [os.path.basename(q) for q in fl] ==
                     [os.path.basename(q) for q in bl], "columns_and_types": not rep["column_differences"],
                     "fills_every_day": full and all(r["rows"] > 0 and r["taker_rows"] > 0 for r in D),
                     "twap_labels_every_day": full and all(r["twap_rows"] > 0 for r in D),
                     "books_every_day": full and all(r["book_rows"] > 0 for r in D),
                     "sides_are_buy_and_sell": full and all(r["sides"] == ["buy", "sell"] for r in D),
                     "every_maker_row_has_one_taker_row": full and all(r["maker_rows_minus_pairs"] == 0 for r in D),
                     "liquidation_labels_in_window": sum(r["liq_rows"] for r in D) > 0}
    rep["days_below_1430_book_snapshots"] = {k: r["book_rows"] for k, r in rep["days"].items() if r["book_rows"] < 1430}
    return all(rep["checks"].values()), rep


def main():
    win, d, meta, root, outj, outz, bench, frozen = sys.argv[1:9]
    T, C = load("p3_holdout_table"), load("a5_common")
    assert C.md5(T.__file__) == TABLE_MD5, "p3_holdout_table.py changed since the June-August run"
    extra = {"window": win, "a5_hl_table.py": C.md5(os.path.abspath(__file__))}
    if win == "check_structure":
        assert os.path.basename(d.rstrip("/")) == "hl_btc"
        ok, rep = structure(d, GLOBS_JA, 102, d)
        with open(outj, "w") as fh:
            json.dump(rep, fh, indent=1)
        print("structure", "PASS" if ok else "FAIL", rep["checks"])
        raise SystemExit(0 if ok else 1)
    if win == "reserved":
        extra["commit"] = C.guard(sys.argv)
        assert os.path.basename(d.rstrip("/")) == "hl_btc_confirm"
        ok, extra["structure"] = structure(d, GLOBS_RS, 107, os.path.join(os.path.dirname(d.rstrip("/")), "hl_btc"))
        with open(outj + ".structure.json", "w") as fh:
            json.dump(extra["structure"], fh, indent=1)
        if not ok:                                     # before any cost is computed
            raise SystemExit("STRUCTURE CHECK FAILED: " + json.dumps(extra["structure"]["checks"]))
        T.WINDOWS["ja"] = (C.RS_FIRST, T._ms(2025, 12, 16), T._ms(2026, 4, 1), GLOBS_RS)
        assert T._ms(*map(int, C.RS_SCORED.split("-"))) == T.WINDOWS["ja"][1]
        assert T._ms(*map(int, C.RS_END.split("-"))) == T.WINDOWS["ja"][2]
    elif win == "check_cal":
        T.WINDOWS["ja"] = T.WINDOWS["cal"]
    else:
        assert win == "check_ja"
    T.main("ja", d, meta, root, outj, outz, bench, frozen)
    with open(outj) as fh:
        o = json.load(fh)
    o["a5c"] = {**extra, "note": "'mode': 'ja' is the table code's branch that reads the frozen inputs; the window is "
                                 "in window_loaded and first_scored_day"}
    with open(outj, "w") as fh:
        json.dump(o, fh, indent=1)


if __name__ == "__main__":
    main()
