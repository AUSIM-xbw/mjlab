#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
study="${MZ2603_DAGGER_STUDY:-/data/mz2603_unified_joint_dagger_20261210}"
main="${MZ2603_MAIN_REPO:-/home/admins/mjlab_mz2603}"
command="${1:-list}"
if (( $# )); then
  shift
fi

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$main/.venv}"
export UV_PYTHON="${UV_PYTHON:-3.12}"
export UV_NO_SYNC=1
export OPENBLAS_NUM_THREADS="${MZ2603_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${MZ2603_OMP_THREADS:-1}"
export MKL_NUM_THREADS="${MZ2603_MKL_THREADS:-1}"
export PYTHONPATH="$repo/src:$main/artifacts/mz2603_distillation/cuda-local:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo"
exec uv run --offline --with rosbags python scripts/mz2603_train_joint_dagger.py \
  "$command" --recipe "$study/recipe.json" "$@"
