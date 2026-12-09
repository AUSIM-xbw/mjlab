#!/usr/bin/env bash
# Compare C2 input adaptation and screened Joint arms on fixed Validation.
set -euo pipefail

study=$(realpath "${1:?Usage: $0 STUDY_ROOT NATIVE_DIR ARM_ANGLE_LIBRARY}")
native=$(realpath "${2:?Pass the frozen Teacher native library directory}")
angle=$(realpath "${3:?Pass the frozen measured-arm-angle library}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uvp() { uv run --with rosbags python -u "$@"; }
hash() { sha256sum "$1" | cut -d' ' -f1; }

frozen="$study/sources/frozen_sources.json"
selection="$study/replay-validation/selection.json"
teacher="$study/replay-validation/teacher/validation"
historical="$study/historical-validation-e3"
c1="$study/phase1/physical-c1"
train_packs="$study/packs-train"
valid_packs="$study/packs-validation"
normal="$train_packs/normalization.json"
phase2="$study/phase2"
phase3="$study/phase3"

jq -e '.finalized and .frozen_split=="train" and (.episodes|length)==.expected_episodes' \
  "$train_packs/manifest.json" >/dev/null
jq -e '.finalized and .frozen_split=="validation" and (.episodes|length)==31 and all(.episodes[]; .status=="accepted")' \
  "$valid_packs/manifest.json" >/dev/null
[[ $(hash "$normal") == $(jq -er .normalization_sha256 "$train_packs/manifest.json") ]]
[[ $(hash "$frozen") == $(jq -er .frozen_sha256 "$train_packs/manifest.json") ]]
[[ $(hash "$frozen") == $(jq -er .frozen_sha256 "$valid_packs/manifest.json") ]]
test -s "$c1/paired.json"
test -s "$study/phase1/c1-paired-audit.json"

mapfile -t train < <(jq -er --arg root "$train_packs" '.episodes | sort_by(.id) | .[] | select(.status=="accepted") | $root+"/"+.path' "$train_packs/manifest.json")
mapfile -t validation < <(jq -er --arg root "$valid_packs" '.episodes | sort_by(.id) | .[] | $root+"/"+.path' "$valid_packs/manifest.json")
mapfile -t stimulus < <(jq -er 'sort_by(.id) | .[] | select(.split=="validation") | .input' "$selection")
[[ ${#train[@]} -gt 0 && ${#validation[@]} -eq 31 && ${#stimulus[@]} -eq 31 ]]
cohort=(--train "${train[@]}" --validation "${validation[@]}" --storage-root "$study/array-cache")
physical=(--teacher-run "$teacher" --executor "$native/libmz2603_acceleration_executor.so"
  --arm-angles "$angle" --device cuda:0 --policy-device cuda:0)
choose=(--frozen "$frozen" --frozen-sha256 "$(hash "$frozen")" --validation "$selection"
  --teacher "$teacher")

run() {
  local folder=$1 name=$2
  shift 2
  printf '%(%FT%T%z)T %s\n' -1 "$name"
  { printf '%q ' uv run --with rosbags python -u "$@"; printf '\n'; } > "$folder/commands/$name.sh"
  uvp "$@" > "$folder/$name.log" 2>&1
}

mapfile -t c1_runs < <(jq -er '.primary.runs | to_entries[] | select(.key|test("^c1-(action|response)-")) | .key+"="+.value.result_directory' "$c1/paired.json")
[[ ${#c1_runs[@]} -ge 2 ]]
c1_args=()
for item in "${c1_runs[@]}"; do c1_args+=(--candidate "$item"); done
mkdir "$phase2"
mkdir "$phase2/commands"
run "$phase2" c1-choice scripts/mz2603_choose_unified_full_bc.py "${choose[@]}" \
  "${c1_args[@]}" --benchmark "historical=$historical" --out "$phase2/c1-choice.json"
c1_parent=$(jq -er .selected.checkpoint.path "$phase2/c1-choice.json")
c1_sha=$(jq -er .selected.checkpoint.sha256 "$phase2/c1-choice.json")
[[ $(hash "$c1_parent") == "$c1_sha" ]]
c1_config=$(dirname "$c1_parent")/config.yaml
uvp -c 'import json, pathlib, sys, yaml; print(json.dumps(yaml.safe_load(pathlib.Path(sys.argv[1]).read_text())["control_response"]))' \
  "$c1_config" > "$phase2/c1-response-settings.json"
settings="$phase2/c1-response-settings.json"
cache_manifest=$(jq -er .cache_manifest "$settings")
held=$(jq -er .held_source_sha256 "$settings")
[[ $(hash "$cache_manifest") == $(jq -er .cache_manifest_sha256 "$settings") ]]
response=(--response-cache "$cache_manifest" --response-held-source "$held"
  --response-batch-size "$(jq -er .batch_size_requested "$settings")"
  --response-gradient-ratio "$(jq -er .response_gradient_ratio_per_mode "$settings")")
if jq -e '.held_source_scope=="excluded_from_response_optimizer_samples_only"' "$settings" >/dev/null; then
  response+=(--keep-response-holdout-actions)
fi

run "$phase2" c2-inputs scripts/mz2603_prepare_unified_control_reference.py "${cohort[@]}" \
  --checkpoint "$c1_parent" --arm-angle-library "$angle" --out "$phase2/c2-inputs"
for variant in teacher mix; do
  fraction=0
  if [[ $variant == mix ]]; then fraction=0.5; fi
  run "$phase2" "c2-$variant" scripts/mz2603_train_unified_policy.py \
    "${cohort[@]}" "${response[@]}" --stage control --epochs 2 --batch-size 1024 \
    --seed 26031220 --learning-rate 0.00015 --resume-optimizer --initial-checkpoint "$c1_parent" \
    --normalization "$normal" --student-reference-cache "$phase2/c2-inputs" \
    --student-reference-fraction "$fraction" --out "$phase2/c2-$variant"
done
run "$phase2" c2-audit scripts/mz2603_audit_unified_control_pair.py \
  --teacher-reference "$phase2/c2-teacher" --student-reference "$phase2/c2-mix" \
  --initial-checkpoint "$c1_parent" --out "$phase2/c2-audit.json"

bc_runs=("${c1_runs[@]}")
for variant in teacher mix; do
  validation_log="$phase2/c2-$variant/validation.json"
  mapfile -t checkpoints < <(jq -er '.[]|select(.checkpoint)|.checkpoint' "$validation_log")
  [[ ${#checkpoints[@]} -eq 2 ]]
  for ck in "${checkpoints[@]}"; do
    path="$phase2/c2-$variant/$ck"
    expected=$(jq -er --arg name "$ck" '.[]|select(.checkpoint==$name)|.checkpoint_sha256' "$validation_log")
    [[ $(hash "$path") == "$expected" ]]
    name="c2-$variant-${ck%.pt}"
    run "$phase2" "$name" scripts/mz2603_evaluate_unified.py "${stimulus[@]}" \
      "${physical[@]}" --checkpoint "$path" --out "$phase2/$name"
    bc_runs+=("$name=$phase2/$name")
  done
done
bc_args=()
bc_compare=(--run "historical=$historical")
for item in "${bc_runs[@]}"; do bc_args+=(--candidate "$item"); bc_compare+=(--run "$item"); done
run "$phase2" bc-comparison scripts/mz2603_compare_unified_eval.py "${bc_compare[@]}" \
  --out "$phase2/bc-comparison.json" --markdown "$phase2/bc-comparison.md"
run "$phase2" bc-choice scripts/mz2603_choose_unified_full_bc.py "${choose[@]}" \
  "${bc_args[@]}" --benchmark "historical=$historical" --out "$phase2/bc-choice.json"
bc=$(jq -er .selected.checkpoint.path "$phase2/bc-choice.json")
bc_sha=$(jq -er .selected.checkpoint.sha256 "$phase2/bc-choice.json")
bc_e3=$(jq -er '.selected.metrics.path|split("/")[:-1]|join("/")' "$phase2/bc-choice.json")
[[ $(hash "$bc") == "$bc_sha" ]]

mkdir "$phase3"
mkdir "$phase3/commands"
run "$phase3" fit-plan scripts/mz2603_select_unified_joint_fit.py \
  --packs "$train_packs/manifest.json" --coverage "$study/audit/phase0-train.json" \
  --frozen "$frozen" --inventory "$study/sources/raw_inventory.json" --fraction 0.15 \
  --out "$phase3/fit-plan.json"
joint_args=(--benchmark "j0=$bc_e3" --benchmark "historical=$historical")
joint_compare=(--run "j0=$bc_e3" --run "historical=$historical")
layer_runs=("$bc_e3" "$historical")
previous_action_models=(--checkpoint "modular=$bc")
for item in "${c1_runs[@]}"; do
  path=${item#*=}
  previous_action_models+=(--checkpoint "${item%%=*}=$(jq -er .checkpoint "$path/metrics.json")")
done
for arm in j1 j2 j3 j4; do
  case $arm in
    j1) modules=(control) ;;
    j2) modules=(reference) ;;
    j3) modules=(kinematic reference) ;;
    j4) modules=(kinematic reference control) ;;
  esac
  run "$phase3" "$arm" scripts/mz2603_train_unified_joint.py "${cohort[@]}" \
    --checkpoint "$bc" --arm-angle-library "$angle" --fit-plan "$phase3/fit-plan.json" \
    --train-modules "${modules[@]}" --kinematic-lr-scale 0.01 --reference-lr-scale 0.03 \
    --control-lr-scale 0.01 --kinematic-bptt 4 --bptt 64 --episode-batch 64 \
    --gradient-audit-period 128 --epochs 1 --response-cache "$cache_manifest" \
    --response-held-source "$held" --response-batch-size 64 --keep-response-holdout-actions \
    --out "$phase3/$arm"
  [[ $(hash "$phase3/$arm/training_indices.json") == $(hash "$phase3/j1/training_indices.json") ]]
  checkpoint=$(jq -er '.[-1].checkpoint' "$phase3/$arm/validation_e1.json")
  [[ $(hash "$phase3/$arm/$checkpoint") == $(jq -er '.[-1].checkpoint_sha256' "$phase3/$arm/validation_e1.json") ]]
  run "$phase3" "$arm-e3" scripts/mz2603_evaluate_unified.py "${stimulus[@]}" \
    "${physical[@]}" --checkpoint "$phase3/$arm/$checkpoint" --out "$phase3/$arm-e3"
  joint_args+=(--candidate "$arm=$phase3/$arm-e3")
  joint_compare+=(--run "$arm=$phase3/$arm-e3")
  layer_runs+=("$phase3/$arm-e3")
  previous_action_models+=(--checkpoint "$arm=$phase3/$arm/$checkpoint")
done
run "$phase3" joint-comparison scripts/mz2603_compare_unified_eval.py "${joint_compare[@]}" \
  --out "$phase3/joint-comparison.json" --markdown "$phase3/joint-comparison.md"
run "$phase3" joint-choice scripts/mz2603_choose_unified_full_bc.py "${choose[@]}" \
  "${joint_args[@]}" --joint-baseline j0 --out "$phase3/joint-choice.json"

results="$study/results"
mkdir "$results"
mkdir "$results/commands"
finalists=(--candidate "modular=$bc_e3" --candidate "historical=$historical")
preferred_joint=$(jq -r '.joint_adoption.preferred // empty' "$phase3/joint-choice.json")
if [[ -n $preferred_joint ]]; then
  finalists+=(--candidate "$preferred_joint=$phase3/$preferred_joint-e3")
fi
run "$results" final-choice scripts/mz2603_choose_unified_full_bc.py "${choose[@]}" \
  "${finalists[@]}" --out "$results/final-choice.json"
final_ck=$(jq -er .selected.checkpoint.path "$results/final-choice.json")
final_e3=$(jq -er '.selected.metrics.path|split("/")[:-1]|join("/")' "$results/final-choice.json")
final_sha=$(jq -er .selected.checkpoint.sha256 "$results/final-choice.json")
[[ $(hash "$final_ck") == "$final_sha" ]]

run "$results" e3-layer-audit scripts/mz2603_audit_unified_e3_layers.py \
  "${layer_runs[@]}" --out "$results/e3-layer-audit.json"
run "$results" previous-action-response scripts/mz2603_audit_unified_previous_action.py \
  --packs "$train_packs/manifest.json" --native "$native/libmz2603_distillation_native.so" \
  --cache "$cache_manifest" --held-source "$held" "${previous_action_models[@]}" \
  --out "$results/previous-action-response.json"

nominal=(--teacher-run "$teacher" --executor "$native/libmz2603_acceleration_executor.so"
  --arm-angles "$angle" --policy-device cuda:0)
run "$results" modular-e2 scripts/mz2603_evaluate_unified_nominal.py "${stimulus[@]}" \
  "${nominal[@]}" --checkpoint "$bc" --out "$results/modular-e2"
best_joint=$(jq -r '.selected.checkpoint.path // empty' "$phase3/joint-choice.json")
if [[ -n $best_joint ]]; then
  run "$results" joint-e2 scripts/mz2603_evaluate_unified_nominal.py "${stimulus[@]}" \
    "${nominal[@]}" --checkpoint "$best_joint" --out "$results/joint-e2"
fi

# Fixed Validation cases used for the same-state diagnostics and export preflight.
mapfile -t probes < <(jq -er '.[] | select(.split=="validation" and (.id==365 or .id==467 or .id==1029)) | .input' "$selection")
[[ ${#probes[@]} -eq 3 ]]
run "$results" final-control-inputs scripts/mz2603_audit_unified_control_inputs.py \
  --full-bc --run "$final_e3" --checkpoint "$final_ck" --inputs "${probes[@]}" \
  --frozen "$frozen" --frozen-sha256 "$(hash "$frozen")" --selection "$selection" \
  --teacher-run "$teacher" --teacher-native "$native/libmz2603_distillation_native.so" \
  --arm-angles "$angle" --ticks 1600 --out "$results/final-control-inputs.json" \
  --graph-inputs-out "$results/final-graph-inputs.npz"
run "$results" onnx scripts/mz2603_verify_unified_export.py \
  --checkpoint "$final_ck" --observations "$results/final-graph-inputs.npz" \
  --cuda --out "$results/onnx"
