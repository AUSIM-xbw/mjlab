#!/usr/bin/env bash
# Evaluation-only. No train command, historical wave resolver or cleanup entry.
set -euo pipefail
repo=$(cd "$(dirname "$0")"/.. && pwd)
root=""
args=("$@")
for ((i=0;i<${#args[@]};i++)); do
  case ${args[i]} in
    --out) root=${args[i+1]} ;;
    --out=*) root=${args[i]#--out=} ;;
  esac
done
if [[ -z "$root" ]]; then
  echo "Usage: scripts/benchmark_v1.sh all|generate|probe|verify|calibrate|simulate|score|view|package --out /data/NEW [--level L1|L2] [--models A1 H50] [--cases ID ...] [--manifest DIR] [--resume] [--start SEC --end SEC]"
  exit 2
fi
export RUN=$(realpath -m "$root")
cd "$repo"
export MZ2603_LAB_HOME=${MZ2603_LAB_HOME:-$HOME/mjlab_mz2603}
export T03=${T03:?set T03 to the T03 directory}
H=$MZ2603_LAB_HOME/artifacts
export UV_PROJECT_ENVIRONMENT="$MZ2603_LAB_HOME/.venv" UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONHASHSEED=42
export PYTHONPATH="$repo/src:$repo/scripts:$H/mz2603_distillation/cuda-local"
export NODE_PATH=${NODE_PATH:-$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules}
export MZ2603_A1_NATIVE="$H/mz2603_teacher_a1_union_20261215/native"
export MZ2603_RL_NATIVE="$H/mz2603_rl_phase0_20261212/native/teleop.so"
export MZ2603_H50_ROOT="$H/mz2603_pure_mlp_20261212"
export MZ2603_OBSERVER_CACHE="$T03/assets/observer_P1" MZ2603_VALIDATION_CACHE="$T03/assets/validation68_P1"
export MZ2603_P1_ASSETS="$RUN/assets/P1"
if [[ ! -e "$MZ2603_P1_ASSETS/meshes" ]];then
  MZ2603_PHYSICS=P0 uv run --offline --no-sync python src/mjlab/asset_zoo/robots/mz2603/profile.py "$MZ2603_P1_ASSETS"
fi
export MZ2603_PHYSICS=P1
exec uv run --offline --no-sync --with rosbags python -u -m benchmark_v1.run "$@" --out "$RUN"
