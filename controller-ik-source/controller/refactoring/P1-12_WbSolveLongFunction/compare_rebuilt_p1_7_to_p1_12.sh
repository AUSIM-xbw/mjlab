#!/usr/bin/env bash
set -eo pipefail

readonly baseline=/workspace/p1_12_results/p1_7_rebuilt_offline/p1_7_run1.mpcout
readonly candidate=/workspace/p1_12_results/stage3_offline/candidate_run1.mpcout
readonly comparator=/workspace/p1_12_stage3_offline_v2/src/tools/compare_mpc_offline_outputs.py
readonly report=/workspace/p1_12_results/p1_7_rebuilt_offline/p1_7_rebuilt_vs_p1_12_report.json

source /opt/ros/humble/setup.bash
source /workspace/ws/install/setup.bash
set -u
test -f "$baseline"
test -f "$candidate"
test -f "$comparator"
python3 "$comparator" "$baseline" "$candidate" --report "$report"
