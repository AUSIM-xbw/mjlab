#!/usr/bin/env bash
# Run the planned module epochs on the finalized full cohort, through paired C1.
set -euo pipefail

study=$(realpath "${1:?Usage: $0 STUDY_ROOT NATIVE_DIR ARM_ANGLE_LIBRARY [KINEMATIC_HANDOFF_JSON]}")
native=$(realpath "${2:?Pass the frozen Teacher native library directory}")
angle=$(realpath "${3:?Pass the frozen measured-arm-angle library}")
handoff=${4:-}
if [[ -n $handoff ]]; then handoff=$(realpath "$handoff"); fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uvp() { uv run --with rosbags python -u "$@"; }

train_packs="$study/packs-train"
validation_packs="$study/packs-validation"
output="$study/phase1"
cache="$study/array-cache"
normal="$train_packs/normalization.json"
seed=26031209

jq -e '.finalized and .frozen_split=="train" and (.episodes|length)==.expected_episodes' \
  "$train_packs/manifest.json" >/dev/null
jq -e '.finalized and .frozen_split=="validation" and (.episodes|length)==31 and all(.episodes[]; .status=="accepted")' \
  "$validation_packs/manifest.json" >/dev/null
[[ $(sha256sum "$normal" | cut -d' ' -f1) == $(jq -er .normalization_sha256 "$train_packs/manifest.json") ]]
[[ $(jq -er .frozen_sha256 "$train_packs/manifest.json") == $(jq -er .frozen_sha256 "$validation_packs/manifest.json") ]]
mapfile -t train < <(jq -er --arg root "$train_packs" '.episodes | sort_by(.id) | .[] | select(.status=="accepted") | $root+"/"+.path' "$train_packs/manifest.json")
mapfile -t validation < <(jq -er --arg root "$validation_packs" '.episodes | sort_by(.id) | .[] | $root+"/"+.path' "$validation_packs/manifest.json")
[[ ${#train[@]} -gt 0 && ${#validation[@]} -eq 31 ]]
cohort=(--train "${train[@]}" --validation "${validation[@]}" --storage-root "$cache")
scales=(--normalization "$normal")
arm=(--arm-angle-library "$angle")
cache_manifest="$output/response-cache/manifest.json"

hash() { sha256sum "$1" | cut -d' ' -f1; }

run() {
  local name=$1
  shift
  printf '%(%FT%T%z)T %s\n' -1 "$name"
  { printf '%q ' uv run --with rosbags python -u "$@"; printf '\n'; } > "$output/commands/$name.sh"
  uvp "$@" > "$output/$name.log" 2>&1
}

if [[ -n $handoff ]]; then
  test -d "$output/commands"
  test ! -e "$output/reference"
  [[ $(hash "$train_packs/manifest.json") == $(jq -er .train_pack_manifest_sha256 "$handoff") ]]
  [[ $(hash "$validation_packs/manifest.json") == $(jq -er .validation_pack_manifest_sha256 "$handoff") ]]
  [[ $(hash "$normal") == $(jq -er .normalization_sha256 "$handoff") ]]
  [[ $(hash "$train_packs/manifest.json") == $(jq -er .pack_manifest_sha256 "$cache_manifest") ]]
  kinematic=$(realpath "$study/$(jq -er .checkpoint "$handoff")")
  kinematic_history=$(realpath "$study/$(jq -er .history "$handoff")")
  [[ $(hash "$kinematic") == $(jq -er .checkpoint_sha256 "$handoff") ]]
  [[ $(hash "$kinematic_history/metrics.json") == $(jq -er .history_metrics_sha256 "$handoff") ]]
  [[ $(hash "$kinematic") == $(jq -er .checkpoint_sha256 "$kinematic_history/metrics.json") ]]
else
  mkdir "$output"
  mkdir "$output/commands"
  run response-cache scripts/mz2603_cache_unified_response.py \
    --packs "$train_packs/manifest.json" --native "$native/libmz2603_distillation_native.so" \
    --ticks-per-episode 128 --columns-per-tick 2 --seed "$seed" --out "$output/response-cache" &
  response_pid=$!

  run k1 scripts/mz2603_train_unified_policy.py "${cohort[@]}" "${scales[@]}" \
    --stage kinematic --epochs 3 --batch-size 1024 --seed "$seed" \
    --kinematic-temporal-gradient-ratio 0.15 --out "$output/k1"
  mapfile -t k1_checkpoints < <(jq -er '.[1:][].checkpoint' "$output/k1/validation.json")
  for checkpoint in "${k1_checkpoints[@]}"; do
    run "k1-${checkpoint%.pt}-e1" scripts/mz2603_measure_unified_history.py \
      "${validation[@]}" "${arm[@]}" --matmul-precision high --checkpoint "$output/k1/$checkpoint" \
      --out "$output/k1-${checkpoint%.pt}-e1"
  done
  rank_kinematic='[(.student_admitted_or_held.left_fk_mm.rmse + .student_admitted_or_held.right_fk_mm.rmse), -.student_admitted]'
  k1_metrics=$(jq -c '{path:input_filename} + .' "$output"/k1-*-e1/metrics.json \
    | jq -ser "sort_by($rank_kinematic) | .[0].path")
  k1_name=$(basename "$(dirname "$k1_metrics")")
  k1_name=${k1_name#k1-}
  k1_name=${k1_name%-e1}
  k1="$output/k1/$k1_name.pt"
  test -s "$k1"

  run k234 scripts/mz2603_retrain_unified_kinematic.py "${cohort[@]}" "${arm[@]}" \
    --checkpoint "$k1" --resume-optimizer --variant student_mix_temporal \
    --epochs 6 --student-history-fractions 0.5 0.5 0.75 0.75 1.0 1.0 \
    --batch-size 1024 --seed "$((seed + 1))" --replay-episode-batch 128 --out "$output/k234"
  k234="$output/k234/student_mix_temporal"
  kinematic=$({
    jq -c --arg checkpoint "$k1" "{checkpoint: \$checkpoint, rank: $rank_kinematic}" "$k1_metrics"
    jq -c --arg root "$k234/" ".[] | {checkpoint: (\$root + .checkpoint), rank: (.validation | $rank_kinematic)}" "$k234/validation.json"
  } | jq -ser 'sort_by(.rank) | .[0].checkpoint')
  kinematic_history="$output/kinematic-selected-e1"
  run kinematic-selected-e1 scripts/mz2603_measure_unified_history.py \
    "${validation[@]}" "${arm[@]}" --matmul-precision high --checkpoint "$kinematic" \
    --out "$kinematic_history"
fi
run kinematic-admission scripts/mz2603_audit_unified_ik_admission.py \
  --packs "$validation_packs/validation" --history "$kinematic_history" \
  --checkpoint "$kinematic" --out "$output/kinematic-admission.json"

run reference scripts/mz2603_reference_unified.py "${cohort[@]}" "${arm[@]}" \
  --checkpoint "$kinematic" --variant student_history --epochs 5 --batch-size 1024 \
  --consistency-weight 0.05 --replay-episode-batch 128 --seed "$((seed + 2))" --out "$output/reference"
reference="$output/reference/$(jq -er '.outcomes.student_history.best_student_history_epoch.checkpoint' "$output/reference/result.json")"

if [[ -n ${response_pid:-} ]]; then wait "$response_pid"; fi
held=$(jq -er '[.episodes[] | select(.path and ((.train_vectors_by_column[:16] | add) // 0) > 0 and ((.train_vectors_by_column[16:] | add) // 0) > 0) | .source_sha256] | sort | last' "$cache_manifest")
control=("${cohort[@]}" "${scales[@]}" --stage control --epochs 3 --batch-size 1024 --seed "$((seed + 3))"
  --initial-checkpoint "$reference" --response-cache "$cache_manifest" --response-held-source "$held"
  --response-batch-size 64 --keep-response-holdout-actions)
run c1-action scripts/mz2603_train_unified_policy.py "${control[@]}" --out "$output/c1-action"
run c1-response scripts/mz2603_train_unified_policy.py "${control[@]}" \
  --response-gradient-ratio 0.05 --out "$output/c1-response"
run c1-paired-audit scripts/mz2603_audit_unified_control_pair.py \
  --action-only "$output/c1-action" --response "$output/c1-response" \
  --initial-checkpoint "$reference" --out "$output/c1-paired-audit.json"
