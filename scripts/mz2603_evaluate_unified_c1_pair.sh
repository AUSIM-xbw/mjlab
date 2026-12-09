#!/usr/bin/env bash
# Evaluate finished C1 weights while the other arm is preparing or training.
set -euo pipefail

study=$(realpath "${1:?Usage: $0 STUDY_ROOT NATIVE_DIR ARM_ANGLE_LIBRARY [PHASE1_PID]}")
native=$(realpath "${2:?Pass the frozen Teacher native library directory}")
angle=$(realpath "${3:?Pass the frozen measured-arm-angle library}")
owner=${4:-}
generation=
if [[ -n $owner ]]; then
  [[ $owner =~ ^[0-9]+$ ]]
  generation=$(awk '{print $22}' "/proc/$owner/stat")
  test -n "$generation"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
phase="$study/phase1"
out="$phase/physical-c1"
selection="$study/replay-validation/selection.json"
teacher="$study/replay-validation/teacher/validation"
historical="$study/historical-validation-e3"

wait_for_result() {
  local receipt=$1
  until [[ -s $receipt ]]; do
    if [[ -z $owner || $(awk '{print $22}' "/proc/$owner/stat" 2>/dev/null || :) != "$generation" ||
          $(ps -o stat= -p "$owner" || :) == Z* ]]; then
      printf 'Phase 1 ended before producing %s\n' "$receipt" >&2
      return 1
    fi
    sleep 30
  done
}

run() {
  local name=$1
  shift
  printf '%(%FT%T%z)T %s\n' -1 "$name"
  { printf '%q ' uv run --with rosbags python -u "$@"; printf '\n'; } > "$out/commands/$name.sh"
  uv run --with rosbags python -u "$@" > "$out/$name.log" 2>&1
}

jq -e '.finalized and .frozen_split=="validation" and (.episodes|length)==31 and all(.episodes[]; .status=="accepted")' \
  "$study/packs-validation/manifest.json" >/dev/null
mapfile -t inputs < <(jq -er '. | sort_by(.id) | .[] | select(.split == "validation") | .input' "$selection")
mapfile -t oracle < <(jq -er '.[] | select(.split == "validation" and (.id==365 or .id==467 or .id==1029)) | .input' "$selection")
[[ ${#inputs[@]} -eq 31 && ${#oracle[@]} -eq 3 ]]
mkdir "$out"
mkdir "$out/commands"

runs=(--run "historical=$historical")
for variant in c1-action c1-response; do
  dir="$phase/$variant"
  wait_for_result "$dir/result.json"
  selected=$(jq -er .selected_pretraining_checkpoint "$dir/result.json")
  last=$(jq -er '.[-1].checkpoint' "$dir/validation.json")
  mapfile -t choices < <(printf '%s\n' "$selected" "$last" | sort -u)
  for ck in "${choices[@]}"; do
    path="$dir/$ck"
    expected=$(jq -er --arg name "$ck" '.[]|select(.checkpoint==$name)|.checkpoint_sha256' "$dir/validation.json")
    [[ $(sha256sum "$path" | cut -d' ' -f1) == "$expected" ]]
    name="$variant-${ck%.pt}"
    run "$name" scripts/mz2603_evaluate_unified.py "${inputs[@]}" \
      --teacher-run "$teacher" --executor "$native/libmz2603_acceleration_executor.so" \
      --arm-angles "$angle" --device cuda:0 --policy-device cuda:0 --checkpoint "$path" \
      --out "$out/$name"
    runs+=(--run "$name=$out/$name")
  done
  run "$variant-oracle" scripts/mz2603_diagnose_unified_control.py "${oracle[@]}" \
    --checkpoint "$dir/$selected" --teacher "$native/libmz2603_distillation_native.so" \
    --executor "$native/libmz2603_acceleration_executor.so" --arm-angles "$angle" \
    --teacher-run "$teacher" --max-ticks 1600 --device cuda:0 --policy-device cuda:0 \
    --out "$out/$variant-oracle"
done

wait_for_result "$phase/c1-paired-audit.json"
run paired scripts/mz2603_compare_unified_eval.py "${runs[@]}" \
  --out "$out/paired.json" --markdown "$out/paired.md"
