#!/usr/bin/env bash
# Offline P2 only. Keep the mesh origin and native libraries from the same A2 run.
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
: "${MZ2603_RESET_SPACE:=$repo/scripts/reset_workspace}"
export MZ2603_RESET_SPACE
export V2_CALL_DIR="$PWD"
source "${MZ2603_A2_ENV:-/data/mz2603_a2_p2_ON5V1Mqi/env.sh}"
cd "$repo"
export PYTHONPATH="$repo/scripts:$W/src:$H/mz2603_distillation/cuda-local"
export PYTHONDONTWRITEBYTECODE=1
pyt -m benchmark_v2.run "$@"
