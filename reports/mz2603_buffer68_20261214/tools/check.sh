#!/usr/bin/env bash
set -euo pipefail
source /home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213/tools/env.sh
export PYTHONPATH="$PWD:$PYTHONPATH"
out="$(dirname "$(dirname "$(realpath "$0")")")/logs"
Z=src/mjlab/tasks/mz2603_teleop
D=src/mjlab/tasks/mz2603_distillation
files=("$Z/native.py" "$D/unified/pure_mlp/"{observer_build,host,packed,training}.py scripts/mz2603_rl_{phase0,export,onnx,recovery_credit}.py scripts/mz2603_mlp_{run,host_check,cache,stage,export}.py tests/test_mz2603_{teleop,target_buffer,pure_mlp}.py)
lintcmd=(uv run --no-sync --offline --with ruff --with ty --with rosbags --with pytest)
"${lintcmd[@]}" ruff check "${files[@]}" > "$out/lint.log" 2>&1
"${lintcmd[@]}" ruff format --check "${files[@]}" >> "$out/lint.log" 2>&1
"${lintcmd[@]}" ruff check "${files[@]}" >> "$out/lint.log" 2>&1
packages=$("${lintcmd[@]}" python -c "import pytest,pathlib;print(pathlib.Path(pytest.__file__).resolve().parents[1])")
PYTHONPATH="$packages:$PYTHONPATH" "${lintcmd[@]}" ty check "${files[@]}" > "$out/types.log" 2>&1
"${lintcmd[@]}" python -m pytest -q tests/test_mz2603_{validation68,teleop,ppo,pure_mlp,target_buffer}.py > "$out/tests_final.log" 2>&1
tail -4 "$out/tests_final.log"
