#!/usr/bin/env bash
# Commands are explicit. Validation and playback never start PPO or search.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
home="${MZ2603_LAB_HOME:-$HOME/mjlab_mz2603}"
out="${MZ2603_RL_OUT:-$home/artifacts/mz2603_rl_phase0_20261212}"
export MZ2603_H50_ROOT="${MZ2603_H50_ROOT:-$home/artifacts/mz2603_pure_mlp_20261212}"
export MZ2603_RL_NATIVE="${MZ2603_RL_NATIVE:-$out/native/teleop.so}"
export MZ2603_A1_NATIVE="${MZ2603_A1_NATIVE:-$home/artifacts/mz2603_teacher_a1_union_20261215/native}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$home/.venv}"
export PYTHONPATH="$repo/src:$repo/scripts:$home/artifacts/mz2603_distillation/cuda-local${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1
command=${1:-help}
if (($#)); then shift; fi
run=(uv run --offline --no-sync --with rosbags)
case "$command" in
  build-teacher)
    # Separate build tree. A0 and both existing executors stay frozen.
    deps="$home/artifacts/mz2603_distillation/deps/morphilog"
    cmake -S controller-ik-source/offline -B "$MZ2603_A1_NATIVE" \
      -DCMAKE_PREFIX_PATH="$deps;/opt/openrobots;$HOME/miniconda3" \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DMZ2603_BUILD_DISTILLATION=ON "$@"
    cmake --build "$MZ2603_A1_NATIVE" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}" \
      --target mz2603_distillation_native mz2603_elbow_outward_test \
      mz2603_student_receipt_test mz2603_offline_core_smoke force_preview_tests
    ctest --test-dir "$MZ2603_A1_NATIVE" --output-on-failure
    (
      cd "$MZ2603_A1_NATIVE"
      sha256sum libmz2603_distillation_native.so > teacher.sha256.tmp
      mv teacher.sha256.tmp teacher.sha256
    )
    ;;
  collect)
    exec "${run[@]}" python -u scripts/mz2603_mlp_collect.py "$MZ2603_H50_ROOT" "$@"
    ;;
  build-observer|build-recovery)
    exec "${run[@]}" python -c "import sys; from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import observer_dir; print(observer_dir(train_reacquire=sys.argv[1]=='build-recovery')/'observer.so')" "$command"
    ;;
  build)
    mkdir -p "$(dirname "$MZ2603_RL_NATIVE")"
    tmp=$(mktemp "$MZ2603_RL_NATIVE.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    g++ -O3 -std=c++17 -Wall -Wextra -fPIC -shared -fopenmp scripts/mz2603_rl_batch.cpp -o "$tmp"
    mv "$tmp" "$MZ2603_RL_NATIVE"
    ;;
  review68|standard|teacher|validation_score|validate|benchmark|compare|pairs|long|search|cem|finalists|e3|select|export|audit|waveforms|host_check|report)
    entry="$command"
    if [[ "$command" == validate ]]; then entry=phase0; fi
    exec "${run[@]}" python -u "scripts/mz2603_rl_$entry.py" "$@"
    ;;
  ppo)
    exec "${run[@]}" python -u scripts/mz2603_rl_train.py --lr 4e-7 --std .9 --critic-lr .00015 --entropy 0 --mask-guards --stop-kl .1 "$@"
    ;;
  play)
    exec "${run[@]}" play Mjlab-Teleop-MZ2603 --checkpoint-file "${MZ2603_RL_CHECKPOINT:-$out/e3/initial_h50.pt}" "$@"
    ;;
  *)
    echo "Usage: $0 build | validate NEW_DIR | compare E3_DIR | benchmark NEW_DIR [--sizes 1 8 64] | play"
    echo "Validation68 (200 Hz): build-teacher | teacher NEW_DIR [--teacher A1|A0] | validate NEW_DIR | e3 NEW_DIR NAME=MODEL ... | validation_score RUN_DIR"
    echo "Teacher demos (Train only): collect [--teacher A1|A0] [--limit N]"
    echo "Validation68 review: review68 all NEW_DIR --teacher A1 --baseline NAME=FILE --candidate NAME=FILE --fresh"
    echo "Standard synthetic motion: standard all NEW_DIR [--case S01_neutral]"
    echo "Training commands are ppo, search, cem and finalists. Use --help for arguments."
    echo "Observers build automatically. Prebuild with build-observer or build-recovery. Use long ROOT INITIAL for the Train ablations."
    echo "Paired replay and release commands are pairs, audit, waveforms, e3, select, export, host_check and report."
    ;;
esac
