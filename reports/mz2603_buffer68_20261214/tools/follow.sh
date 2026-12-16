#!/bin/bash
set -euo pipefail
source /home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213/tools/env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
export R="$(dirname "$(dirname "$(realpath "$0")")")"
export T="$R/tools"
wait_for(){
  for ((i=0;i<460;i++));do
     if [[ -s "$1" ]];then return 0; fi
     sleep 4
  done
  echo "Missing file $1"
  exit 2
}
case "$1" in
  policies)
     wait_for "$R/policies/frozen.json"
     study "$T/verify_bundle.py" Mirror_288 H50 > "$R/logs/onnx.log" 2>&1 &
     a=$!
     wait_for "$R/policies/scores/J02_288.json"
     study "$T/verify_score.py" H50 Mirror_288 J02_288 > "$R/logs/independent.log" 2>&1
     wait "$a";;
  teacher)
     wait_for "$R/teacher/scores/Teacher.json"
     study "$T/verify_score.py" Teacher > "$R/logs/independent_teacher.log" 2>&1;;
esac

