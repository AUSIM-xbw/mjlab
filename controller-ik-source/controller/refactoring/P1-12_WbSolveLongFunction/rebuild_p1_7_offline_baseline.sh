#!/usr/bin/env bash
set -eo pipefail

readonly runner=/workspace/p1_10_p1_7_offline/build/mpc_controller/mpc_offline_runner
readonly input=/workspace/p1_10_inputs/real_wb.mpcbin
readonly params=/workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml
readonly comparator=/workspace/p1_12_stage3_offline_v2/src/tools/compare_mpc_offline_outputs.py
readonly result=/workspace/p1_12_results/p1_7_rebuilt_offline

source /opt/ros/humble/setup.bash
source /workspace/ws/install/setup.bash
set -u
for required in "$runner" "$input" "$params" "$comparator"; do
  test -e "$required" || { echo "missing required input: $required" >&2; exit 2; }
done
test ! -e "$result" || { echo "result directory already exists: $result" >&2; exit 2; }
mkdir -p "$result"

for run in 1 2; do
  "$runner" "$input" "$result/p1_7_run${run}.mpcout" \
    --ros-args --params-file "$params" -p use_sim_time:=true
done

python3 "$comparator" \
  "$result/p1_7_run1.mpcout" "$result/p1_7_run2.mpcout" \
  --report "$result/self_report.json"
