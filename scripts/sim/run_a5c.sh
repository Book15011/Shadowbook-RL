#!/bin/bash
# A5-C (prereg Amendment 7): opens Bybit V2 and the reserved Hyperliquid window ONCE and scores both tests in one job.
# Runs only on a reviewed, pushed commit that carries a tag a5c-freeze-v<n>. Every blind stage comes before any result.
# A finished stage is never run again. A stage that stopped needs the word "resume" as second argument. This is allowed
#   - on the same commit, if the machine or the connection failed (logged in decisions.md), or
#   - on a new tagged commit that holds a reviewed fix of an error (C7).
# Partial outputs of a stopped stage are kept in $O/stopped_<time>. No result is printed: logs hold names, md5s, counts.
# If a reviewed fix changes a finished stage: rename <stage>.done to <stage>.started in $O and in $B/out, for that stage
# and for every later stage that uses its output, then start with "resume".
# While the job runs, nothing in the worktree may change: every stage checks the guard again.
# usage: run_a5c.sh <workers> [resume]      (start it inside tmux, output to a file, no pipe)
set -e
cd /home/ubuntu/test/lob-execution-hma-t7
W=${1:?workers}; RES=${2:-}; P=.venv/bin/python; HL="/home/ubuntu/test/hlenv/bin/python -I"; F=--open-sealed
A=/tmp/review_checks/a5c; O=$A/out; B=/home/ubuntu/test/a5c_backup; S=scripts/sim
D=/home/ubuntu/test/lob-execution-hma/data; FI=/tmp/review_checks/p3/ho/frozen_inputs.json; BM=$PWD/results/sim/p3_bybit_benchmark.npz
mkdir -p $O $B/out
exec 9> $A/.lock; flock -n 9 || { echo "already running"; exit 1; }
export NUMPY_MADVISE_HUGEPAGE=0
git fetch -q origin sim-v1
[ "$(md5sum < $FI | cut -c1-32)" = 9511bb26f1cb88d73a454c12aded5d91 ] || { echo "frozen inputs changed"; exit 1; }
for m in $(cd $B/out && ls *.done *.started 2>/dev/null); do     # /tmp was cleared: never start again from zero
  [ -e $O/$m ] || [ -e $O/${m%.started}.done ] || { echo "marker $m is in the backup but not in $O: ask first"; exit 1; }; done
$P -c "import sys; sys.path.insert(0,'$S'); import a5_common as C; print('guard ok', C.guard(['$F']))"
save() { rsync -a --delete --exclude p2_V2 --exclude '*.npz' $O/ $B/out/; }
stage() { n=$1; shift; [ -e $O/$n.done ] && { echo "skip $n"; return; }
  if [ -e $O/$n.started ]; then
    [ "$RES" = resume ] || { echo "$n started before and did not finish: see the header"; exit 1; }
    K=$O/stopped_${n}_$(date +%m%d_%H%M%S); mkdir $K; cp $O/$n.* $O/*.json $K/ 2>/dev/null || true
    if [ $n = p2_extract ]; then cp -r $O/p2_V2 $K/ 2>/dev/null || true; fi
    echo "$(date +%T) resume $n (first try on $(cat $O/$n.started))"; fi
  git rev-parse HEAD > $O/$n.started; save
  echo "$(date +%T) start $n"; "$@" > $O/$n.log 2>&1 || { echo "$(date +%T) FAILED $n"; save; exit 1; }
  mv $O/$n.started $O/$n.done; echo "$(date +%T) done $n"; save; }
# blind stages: no result exists before the gate is written
stage p2_extract  $P $S/a5_p2_extract.py V2 $W $O/p2_V2 $F
if [ ! -e $O/hl_table.done ]; then G=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  [ $G -ge 32 ] || { echo "only $G GB free, 32 needed for hl_table (no swap)"; exit 1; }; fi
stage hl_table    $HL $S/a5_hl_table.py reserved $D/hl_btc_confirm $D/hl_meta $PWD $O/a5c_hl_table.json $O/hl_table.npz $BM $FI $F
stage hl_gate     $HL $S/a5_hl_confirm.py gate $O/hl_table.npz $BM $O/a5c_hl_gate.json $F
# the two tests
stage p2_score    $P $S/a5_p2_score.py V2 $W $O/p2_V2 $O/a5c_p2.json $F
stage hl_full     $HL $S/a5_hl_confirm.py full $O/hl_table.npz $BM $O/a5c_hl.json $O/a5c_hl_gate.json $F
(cd $O && md5sum *.json) > $O/md5.txt; save
echo "$(date +%T) A5C ALL DONE"
