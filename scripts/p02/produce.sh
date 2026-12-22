#!/usr/bin/env bash
# Run with the pinned A2/P2 environment sourced and P02 pointing to this run only.
set -euo pipefail
: "${P02:?set P02 to the new run root}"
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
mkdir -p "$P02"/{logs,source,build}
run_stage() {
  local tag="$1" module="$2"
  shift 2
  local log="$P02/logs/$tag.log"
  printf '%s %s ' "$(date -Is)" "$tag" >>"$P02/commands.log"
  printf '%q ' uv run --offline --no-sync --with rosbags python -u -m "p02.$module" "$@" >>"$P02/commands.log"
  echo >>"$P02/commands.log"
  sha256sum scripts/p02/*.{py,cpp,sh} >"$P02/source/$tag.$(date +%s).sha256"
  echo "$(date -Is) start $tag $module $*" | tee -a "$log"
  if uv run --offline --no-sync --with rosbags python -u -m "p02.$module" "$@" >>"$log" 2>&1; then
    echo "$(date -Is) exit 0 $tag" | tee -a "$log"
  else
    tail -20 "$log"
    echo "$(date -Is) failed $tag" | tee -a "$log"
    return 1
  fi
}
for batch in "$@";do
  dir="$P02/formal/$batch"
  if [ -e "$dir/reviewed.json" ];then continue;fi
  test -f "$P02/review/recovery/severity.json"
  test -f "$P02/dev/DEV/reviewed.json"
  if [ ! -f "$dir/freeze.json" ]; then run_stage "$batch-generate" generate "$batch" 28; fi
  if [ "$(find "$dir" -path '*/native/*.npz.json' |wc -l)" -ne 7200 ]; then
    run_stage "$batch-score" slices "$batch" native 5 --watch & scoring=$!
    run_stage "$batch-native-0" simulate "$batch" 360 38 0 2 & first=$!
    sleep 11
    run_stage "$batch-native-1" simulate "$batch" 360 38 1 2 & second=$!
    wait "$first"
    wait "$second"
    wait "$scoring"
  else
    run_stage "$batch-score" slices "$batch" native 5
  fi
  if [ ! -f "$dir/anchors.json" ]; then run_stage "$batch-anchors" anchors "$batch"; fi
  run_stage "$batch-recovery" slices "$batch" forks 4 --watch & recovery=$!
  run_stage "$batch-forks-0" forks "$batch" 144 38 0 2 & pos=$!
  sleep 9
  run_stage "$batch-forks-1" forks "$batch" 144 38 1 2 & neg=$!
  run_stage "$batch-coverage" coverage "$batch" 6
  run_stage "$batch-pairs" pairs "$batch" 5
  run_stage "$batch-observations" validate "$batch" base
  wait "$pos"
  wait "$neg"
  wait "$recovery"
  run_stage "$batch-receipts" validate "$batch" forks
  run_stage "$batch-review" review "$batch"
done
