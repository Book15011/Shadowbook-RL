"""A5-C, Bybit: the frozen P2 unit extraction (a4_p2_extract.py and p2_extract.py, unchanged) on the V2 days.
Only the allowed day set changes:
  V2  the 96 history and evaluation days of the 12 V2 blocks in results/sim/a1_blocks.json (2026-03-01..08-31; 84
      evaluation days). Sealed: needs a5_common.guard (--open-sealed, the freeze tag, clean and pushed).
  V1  a check on days already seen: a4_p2_extract.py exactly as in A4.
usage: a5_p2_extract.py <V1|V2> <workers> <outdir> [--open-sealed]
"""
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import a4_p2_extract as D  # noqa: E402  (changes to the repository root)
import a5_common as C  # noqa: E402

A4_DRIVER_MD5 = "dd0667b60dfbbcf4e22ea002237e9daa"


def v2_blocks():
    p = json.load(open(D.BLOCKS))["periods"]["V2"]
    assert tuple(p["window"]) == C.V2_WINDOW and len(p["blocks"]) == 12
    return p["blocks"]


def v2_days():
    bl = v2_blocks()
    days = sorted({b["history"] for b in bl} | {d for b in bl for d in b["eval"]})
    assert len(days) == 96 and sum(len(b["eval"]) for b in bl) == 84
    assert all(C.V2_WINDOW[0] <= d <= C.V2_WINDOW[1] for d in days)
    return days


def main():
    name = sys.argv[1]
    assert name in ("V1", "V2")
    assert C.md5(D.EXTRACT_CODE[4]) == A4_DRIVER_MD5, "a4_p2_extract.py changed since A4"
    if name == "V2":
        print("opened at", C.guard(sys.argv), flush=True)
        assert mp.get_start_method() == "fork"                # the workers inherit the three names replaced below
        days = v2_days()
        D.PATHS["V2"] = D.PATHS["V1"]                         # the same folder holds both periods
        D.allowed = lambda d: d in set(days)
        D.day_set = lambda n: {"V2": days}[n]
    sys.argv = [sys.argv[0], name, sys.argv[2], sys.argv[3]]
    D.main()


if __name__ == "__main__":
    main()
