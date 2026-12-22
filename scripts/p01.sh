#!/usr/bin/env bash
set -eo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)
cd "$root"
: "${P01:?set P01 to the isolated output directory}"
export P01=$(realpath -m "$P01")
export RUN=${PILOT06:?set PILOT06 to the original 06 directory}
export BENCH=${BENCH:?set BENCH to the original Benchmark directory}
export T03=${T03:?set T03 to the T03 directory}
export MZ2603_LAB_HOME=${MZ2603_LAB_HOME:-$HOME/mjlab_mz2603}
H="$MZ2603_LAB_HOME/artifacts"
export UV_PROJECT_ENVIRONMENT="$MZ2603_LAB_HOME/.venv" UV_NO_SYNC=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/src:$root/scripts:$RUN/recorded:$H/mz2603_distillation/cuda-local"
export MZ2603_A1_NATIVE="$H/mz2603_teacher_a1_union_20261215/native"
export MZ2603_H50_ROOT="$H/mz2603_pure_mlp_20261212"
export MZ2603_P1_ASSETS="$P01/assets/P1"
if [[ ! -e "$MZ2603_P1_ASSETS/meshes" ]]; then
  MZ2603_PHYSICS=P0 uv run --offline --no-sync python src/mjlab/asset_zoo/robots/mz2603/profile.py "$MZ2603_P1_ASSETS"
fi
export MZ2603_PHYSICS=P1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=42 OMP_WAIT_POLICY=PASSIVE CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then return; fi
mkdir -p "$P01/logs" "$P01/review"
echo "$(date -Iseconds) scripts/p01.sh $*" >> "$P01/commands.log"
stage=$1;shift
exec uv run --offline --no-sync --with rosbags python -u -m "p01.$stage" "$@"
