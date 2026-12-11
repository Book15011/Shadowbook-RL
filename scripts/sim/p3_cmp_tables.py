"""Identity check: every array of the stored table equals the rebuilt one (NaN-equal); optional b_floor check.
usage: p3_cmp_tables.py <stored npz> <new npz> [<frozen_inputs json> <p3_power json>]
"""
import sys, json
import numpy as np
a = np.load(sys.argv[1]); b = np.load(sys.argv[2])
ka, kb = set(a.files), set(b.files)
print("only in stored:", sorted(ka - kb), "only in new:", sorted(kb - ka))
bad = []
for k in sorted(ka & kb):
    x, y = a[k], b[k]
    if x.shape != y.shape:
        bad.append((k, "shape", x.shape, y.shape)); continue
    eq = np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y)
    if not eq:
        bad.append((k, "values", int(np.sum(~((x == y) | (np.isnan(x) & np.isnan(y))))) if x.dtype.kind == "f" else int(np.sum(x != y))))
print("fields compared:", len(ka & kb), "mismatches:", bad)
if len(sys.argv) > 3:
    f = json.load(open(sys.argv[3])); pw = json.load(open(sys.argv[4]))
    print("b_floor frozen", f["b_floor"], "p3_power", pw["weights"]["b_floor_bps2"], "mm", len(f["mm_masters"]))
