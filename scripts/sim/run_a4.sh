#!/bin/bash
# The A4 holdout runs (prereg section 12; gate A-1 in docs/a4_inventory.md): one run per script, on committed code only.
# Refuses to start on uncommitted or unpushed code, and never overwrites a result. Figures go to files; nothing is tuned here.
# usage: run_a4.sh <workers>      (stages already done are skipped, so an interrupted run can be resumed)
# This server empties /tmp at boot, so inputs and outputs are copied to $B after every stage and every 10 minutes.
set -e
cd /home/ubuntu/test/lob-execution-hma-t7
W=${1:?workers}; P=.venv/bin/python; HFT="/home/ubuntu/test/hftbtenv/bin/python -I"; A=/tmp/review_checks/a4; O=$A/v1
exec 9> $A/.lock_run_a4; flock -n 9 || { echo "already running"; exit 1; }
export NUMPY_MADVISE_HUGEPAGE=0
git fetch -q origin sim-v1
[ -z "$(git status --porcelain)" ] || { echo "uncommitted files"; exit 1; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/sim-v1)" ] || { echo "HEAD is not pushed"; exit 1; }
[ "$(git branch --show-current)" = sim-v1 ] || { echo "wrong branch"; exit 1; }
export E=/tmp/review_checks/p3/p2y FI=/tmp/review_checks/p3/ho/frozen_inputs.json; B=/home/ubuntu/test/a4_backup
mkdir -p $O $B
save() { rsync -a --relative $(ls -d $O $A/p2_V1 $A/p4_V1 $A/d2_V1 $E $FI 2>/dev/null) $B/ 2>> $B/rsync.log || true; }
save; [ -s $B$FI ] || { echo "no backup of the frozen inputs"; exit 1; }
( exec 9>&- > /dev/null 2>&1; while sleep 600; do save; done ) & BK=$!; trap 'kill $BK 2>/dev/null' EXIT
stage() { n=$1; shift; [ -e $O/$n.done ] && { echo "skip $n"; return; }
  git diff --quiet HEAD -- scripts src benchmarks configs results || { echo "code changed, not committed: $n"; exit 1; }
  git rev-parse HEAD > $O/$n.commit
  echo "$(date +%T) start $n"; "$@" > $O/$n.log 2>&1 || { echo "$(date +%T) FAILED $n"; tail -5 $O/$n.log; exit 1; }
  mv $O/$n.commit $O/$n.done; echo "$(date +%T) done $n"; save; }
# Pillar 2 and what reads its extracts
stage p2_extract     $P scripts/sim/a4_p2_extract.py V1 $W
stage p2_score       $P scripts/sim/p2_score.py V1 $W $O/p2_score.json
stage p2c            $P scripts/sim/p2ce.py p2c V1 $W $O/p2c.json
stage p2e            $P scripts/sim/p2ce.py p2e V1 $W $O/p2e.json
stage p2_weakness    $P scripts/sim/a4_weakness_summary.py $O/p2_score.json $O/p2_weakness.json
# Pillar 4
stage p4_units       $P scripts/sim/p4_compare.py units V1 4 $O/p4_units.json
stage p4_latency     $P scripts/sim/p4_latency.py run V1 $W $O/p4_latency.json
stage p4_windows     $P scripts/sim/p4_compare.py windows V1
python3 - $A/p4_V1/runs <<'PY'
import glob, json, os, sys                                 # window files cut short by a kill are run again
for f in glob.glob(sys.argv[1] + "/*.json"):
    try:
        json.load(open(f))
    except ValueError:
        print("incomplete, removed:", f); os.remove(f)
PY
stage p4_twap        $P scripts/sim/p4_compare.py twap V1 $W
stage p4_twapstats   $P scripts/sim/p4_compare.py twapstats V1 $O/p4_twapstats.json
# Pillar 3 part 2 (Hyperliquid June-August 2026; the April-May cells in $E are the smoke run's)
ext() {                                                    # gap minutes, children, child, part
  T=ja_$1_$2_$3; [ $4 = full ] && T=ja_full
  D=/home/ubuntu/test/lob-execution-hma/data
  /home/ubuntu/test/hlenv/bin/python -I scripts/sim/p3_part2_extract.py ja $D/hl_btc $D/hl_meta $PWD $E/$T.json $E/$T.npz \
    $PWD/results/sim/p3_bybit_benchmark.npz $FI $1 $2 $3 $4 > $E/$T.log 2>&1 ||
    { echo "FAIL $T"; tail -5 $E/$T.log; return 1; }
  tail -1 $E/$T.log; }
export -f ext
grid() { for g in 15 30 60; do for c in 5 10; do for k in orders fills; do echo "$g $c $k"; done; done; done |
  xargs -P 2 -L 1 bash -c 'ext $0 $1 $2 grid'; }
stage p3_ja_full     ext 30 10 orders full
stage p3_ja_grid     grid
stage p3_part2       $P scripts/sim/p3_part2.py full $E $PWD $O/p3_part2.json $W
# Pillar 1 (FIT-a; deterministic cross-check)
[ -e $O/p1_env.done ] || rm -rf $O/p1                      # the script refuses a folder left by an interrupted run
stage p1_env         $P scripts/sim/p1_crosscheck.py env $O/p1 $W
stage p1_hft         $HFT scripts/sim/p1_crosscheck.py hft $O/p1 $W
stage p1_score       $P scripts/sim/p1_crosscheck.py score $O/p1 $O/p1.json
# D2 (the long run)
stage d2_windows     $P scripts/sim/d2_intervention.py windows V1
stage d2_run         $P scripts/sim/d2_intervention.py run V1 $W
stage d2_analyse     $P scripts/sim/d2_intervention.py analyse V1 $O/p2_score.json
echo "$(date +%T) A4 ALL DONE"
