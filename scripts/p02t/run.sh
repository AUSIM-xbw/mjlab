#!/usr/bin/env bash
# Requires the frozen data env plus TT, XT, VD, SSD and TR for this run.
set -eo pipefail
: "${TT:?set TT to the training run root}" "${XT:?}" "${TR:?}"
cd "$TW"
run_step() {
  local label=$1 module=$2
  shift 2
  local path="$TT/logs/$label.log"
  local begin=$(date +%s)
  echo "$(date -Is) start $label"
  { date -Is|tr '\n' ' '; printf '%q ' uv run --offline --no-sync --with rosbags python -u -m "p02t.$module" "$@";echo; } >>"$TT/commands.log"
  sha256sum "$XT"/*.{py,sh,cpp} scripts/p01b/{fleet,learning,collect}.py scripts/p02/{generate,anchors}.py >"$TT/source/$label.$begin.sha256"
  echo "$(date -Is) start $label" >>"$path"
  local rc=0
  uv run --offline --no-sync --with rosbags python -u -m "p02t.$module" "$@" >>"$path" 2>&1 || rc=$?
  echo "$(date -Is) $label $rc $(($(date +%s)-begin))" >>"$TT/exit.log"
  tail -n 3 "$path" |cut -c1-190
  echo "$(date -Is) exit $rc $label"
  return "$rc"
}
train_to() {
  local tag
  printf -v tag "P02-%s-%s-%06d" "$1" "$2" "$3"
  if [ ! -f "$TR/train/states/$tag.json" ]; then run_step "$tag" train "$@"; fi
}
collect_round() {
  if [ ! -f "$TT/online/$1/round$2/index.json" ]; then run_step "$1-R$2" sim collect "$1" "$2"; fi
}
if [ "${1:-}" = wait ]; then
  while [ ! -f "$TR/preflight/train-audit.json" ]; do
    if grep -qE "Traceback|^.*exit [1-9]" "$TT/logs/index.log" "$TT/logs/audit.log"; then exit 2; fi
    sleep 15
  done
fi
test -f "$TR/preflight/train-audit.json"
if [ ! -f "$TR/preflight/orders.json" ]; then run_step orders sampling; fi
if [ ! -f "$TR/preflight/ready.json" ]; then run_step gate gate; fi
train_to B BC 8192
if [ ! -f "$TR/preflight/B-8192.json" ]; then
  run_step first sim fixed P02-B-BC-008192
  run_step score-first scores P02-B-BC-008192
  run_step check-first train audit
fi
train_to B BC 262144
series=(B C A D)
for i in 0 1 2 3; do
  current=${series[i]}
  collect_round "$current" 1 & job=$!
  train_to "$current" BCplus 278528
  if [ "$i" -lt 3 ]; then
    next=${series[i+1]}
    train_to "$next" BC 65536
  fi
  wait "$job"
  train_to "$current" DA 270336
  collect_round "$current" 2 & job=$!
  if [ "$i" -lt 3 ]; then train_to "$next" BC 262144; fi
  wait "$job"
  train_to "$current" DA 278528
  run_step "val-$current" offline "$current"
done
quick=()
final=()
for g in "${series[@]}";do
  for step in 008192 032768 065536 131072 196608;do
    if [ "$g-$step" != B-008192 ];then quick+=("P02-$g-BC-$step");fi
  done
  quick+=("P02-$g-BCplus-270336" "P02-$g-DA-270336")
  final+=("P02-$g-BC-262144" "P02-$g-BCplus-278528" "P02-$g-DA-278528")
done
run_step quick sim fixed "${quick[@]}"
run_step score-quick scores "${quick[@]}" & scoring=$!
run_step full sim fixed "${final[@]}"
wait "$scoring"
run_step score-full scores "${final[@]}"
run_step pairs scores pairs
echo "$(date -Is) FINISHED TRAIN AND EVALUATION"
