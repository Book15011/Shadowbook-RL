"""A5-C (prereg Amendment 7): constants and the opening guard shared by the confirmation scripts. The frozen A4 and
Pillar 3 scripts are used unchanged; every a5_*.py file only changes a date window or adds a scaled E2.

K_R1 = 0.507809 / 1.396 = 0.36376 (5.37, unrounded, as p3_holdout.py); K_RAW = 0.599245 / 1.396 = 0.42926 (sensitivity).
guard(): the sealed data can be opened only with the flag --open-sealed, on the branch sim-v1, with no uncommitted
file, at a commit that is pushed and carries a tag a5c-freeze-v<n> (reviewed code). v1 is the freeze and is never moved;
v2 and later can only be reviewed fixes of an error after opening (C7).
"""
import hashlib
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TAG = re.compile(r"a5c-freeze-v\d+")
FLAG = "--open-sealed"
K_R1, K_RAW = 0.507809 / 1.396, 0.599245 / 1.396
HL_LIMIT = (1.0 + K_R1) / 2.0              # 0.68188 (5.37 prints 0.682; the unrounded value governs)
MIN_POWERED = 18                           # C6: half of V1's 36 powered buckets
V2_WINDOW = ("2026-03-01", "2026-08-31")
RS_FIRST, RS_SCORED, RS_END = "2025-12-15", "2025-12-16", "2026-04-01"     # C5; the end is exclusive


def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def _git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], check=True, capture_output=True, text=True).stdout.strip()


def guard(argv):
    """Raises unless the sealed data may be opened; returns the commit."""
    if FLAG not in argv:
        raise SystemExit(f"sealed data: {FLAG} is required")
    head = _git("rev-parse", "HEAD")
    checks = {"branch is sim-v1": _git("branch", "--show-current") == "sim-v1",
              "no uncommitted file": _git("status", "--porcelain") == "",
              "HEAD is pushed": _git("rev-parse", "origin/sim-v1") == head,
              "HEAD carries a tag a5c-freeze-v<n>": any(TAG.fullmatch(t) for t in
                                                        _git("tag", "--points-at", "HEAD").split())}
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit("sealed data stay closed: failed check: " + "; ".join(bad))
    return head
