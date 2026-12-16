#!/bin/bash
set -euo pipefail
source /home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213/tools/env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
export R="$(dirname "$(dirname "$(realpath "$0")")")" OLD=/home/admins/mjlab_mz2603/artifacts/mz2603_mirror68_20261214
export T="$R/tools" REVIEW_TMP="$R/stage"
export NODE_PATH="/home/admins/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules:/home/admins/workspace/kimodo/kimodo-viser/src/viser/client/node_modules"
export NODE_OPTIONS=--max-old-space-size=8192
mkdir -p "$R"/{stage,logs,qa}
if [[ ${1:-assemble} == assemble ]];then
   study -c 'import sys;sys.path.insert(0,sys.argv[1]);import compare,pack_player;compare.assemble();pack_player.produce()' "$T" > "$R/logs/compare.log" 2>&1
fi
if [[ ${1:-assemble} != html ]];then
   study "$T/report.py" > "$R/logs/report.log" 2>&1
fi
node "$R/viewer_src/build.cjs" > "$R/logs/build.log" 2>&1
node "$R/viewer_src/rig.cjs" > "$R/logs/rig.log" 2>&1 & r=$!
node "$R/viewer_src/check.cjs" > "$R/logs/browser.log" 2>&1 & b=$!
wait "$r"
wait "$b"
cat "$R/logs/build.log"
tail -5 "$R/logs/browser.log"

