#!/usr/bin/env bash
set -eo pipefail

readonly source_root=/workspace/p1_12_stage1_clean_ws/src/controller
readonly baseline=/workspace/p1_10_baseline/install/mpc_controller/lib/mpc_controller/mpc
readonly candidate=/workspace/p1_12_stage1_clean_ws/build_stage1/mpc_controller/mpc
readonly params=/workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml
readonly bag=/workspace/p1_10_inputs/0807_wb_f_xxx4
readonly result=/workspace/p1_12_results/stage3_performance_v2

source /opt/ros/humble/setup.bash
source /workspace/ws/install/setup.bash
set -u

for required in "$baseline" "$candidate" "$params" "$bag/metadata.yaml"; do
  test -e "$required" || { echo "missing required input: $required" >&2; exit 2; }
done
test ! -e "$result" || { echo "result directory already exists: $result" >&2; exit 2; }
mkdir -p "$result"

for round in 1 2 3 4 5; do
  order=baseline-first
  if (( round % 2 == 0 )); then
    order=candidate-first
  fi
  python3 "$source_root/tools/p1_10_differential_test.py" \
    --baseline-executable "$baseline" \
    --candidate-executable "$candidate" \
    --params-file "$params" \
    --input-bag "$bag" \
    --bag-duration 20 \
    --performance-only \
    --variant-order "$order" \
    --output-dir "$result/round_$round" \
    --scenarios real_wb
done

python3 "$source_root/tools/p1_10_performance_summary.py" \
  "$result"/round_*/report.json \
  --output "$result/summary.json"
