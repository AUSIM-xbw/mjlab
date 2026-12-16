#!/bin/bash
set -euo pipefail
source /home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213/tools/env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
export R="$(dirname "$(dirname "$(realpath "$0")")")"
export OLD=/home/admins/mjlab_mz2603/artifacts/mz2603_mirror68_20261214
export O="$A/groups/joint/runs/e3"
export T="$R/tools"
test ! -e "$R/teacher" && test ! -e "$R/policies" || exit 2
scripts/mz2603_rl.sh teacher "$R/teacher" --threads 12 > "$R/logs/teacher.log" 2>&1 &
teacher=$!
scripts/mz2603_rl.sh e3 "$R/policies" "H50=/home/admins/mjlab_mz2603/artifacts/mz2603_rl_phase0_20261212/e3/initial_h50.pt" "Mirror_288=$OLD/training/Mirror/step-0288.pt" "J02_288=$A/training/J02/step-0288.pt" > "$R/logs/e3.log" 2>&1 &
policy=$!
wait "$policy"
wait "$teacher"
echo 'All replays complete'
study "$T/metrics.py" policies teacher > "$R/logs/metrics.log" 2>&1
cat "$R/logs/metrics.log"
