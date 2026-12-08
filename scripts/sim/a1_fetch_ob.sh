#!/usr/bin/env bash
# A1 forward-validation download: for each day in the list, fetch the Bybit ob200 archive zip directly,
# rebuild the book (scripts/sim/ob_process.py, identical rules to the original collector), keep the
# numeric top-20 file and the 1 s depth bands, delete the raw zip.  Days already processed are skipped.
# usage: a1_fetch_ob.sh <days_file> <data_dir> <n_parallel>
set -u
DAYS=$1; D=$2; P=${3:-4}
R=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$D/l2_numeric" "$D/depth" "$D/tmp" "$D/logs"
one() {
  d=$1; D=$2; R=$3
  num="$D/l2_numeric/l2-BTCUSDT-$d.npzst"; dep="$D/depth/depth-BTCUSDT-$d.npz"
  [ -s "$num" ] && [ -s "$dep" ] && { echo "{\"day\": \"$d\", \"skip\": true}"; return 0; }
  z="$D/tmp/ob-$d.zip"; ok=0
  for try in 1 2 3 4 5; do
    rm -f "$z"
    t0=$(date +%s)
    if curl -sS --fail -m 3600 -o "$z" "https://quote-saver.bycsi.com/orderbook/linear/BTCUSDT/${d}_BTCUSDT_ob200.data.zip" && unzip -tq "$z" >/dev/null; then ok=1; break; fi
    echo "{\"day\": \"$d\", \"download_try_failed\": $try}" >&2; sleep 20
  done
  if [ $ok -ne 1 ]; then rm -f "$z"; echo "{\"day\": \"$d\", \"fail\": \"download\"}"; return 0; fi
  dl=$(( $(date +%s) - t0 )); zb=$(stat -c %s "$z"); zmd5=$(md5sum < "$z" | cut -d' ' -f1)
  info=$(cd "$R" && .venv/bin/python -I scripts/sim/ob_process.py process "$z" "$d" "$D/tmp/part-$d.npzst" "$D/tmp/part-$d.npz" 2>"$D/logs/err-$d.txt" | tail -1)
  rc=$?
  rm -f "$z"
  if [ -s "$D/tmp/part-$d.npzst" ] && [ -s "$D/tmp/part-$d.npz" ] && [ -n "$info" ]; then
    mv "$D/tmp/part-$d.npzst" "$num"; mv "$D/tmp/part-$d.npz" "$dep"
    echo "{\"day\": \"$d\", \"zip_bytes\": $zb, \"zip_md5\": \"$zmd5\", \"dl_secs\": $dl, \"info\": $info}"
  else
    rm -f "$D/tmp/part-$d.npzst" "$D/tmp/part-$d.npz"; echo "{\"day\": \"$d\", \"fail\": \"process\", \"rc\": $rc}"
  fi
}
export -f one
grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2}$' "$DAYS" | xargs -P "$P" -I{} bash -c 'one "$@"' _ {} "$D" "$R" >> "$D/logs/fetch_ob.jsonl"
echo FETCH_DONE
