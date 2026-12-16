#!/usr/bin/env bash
# Usage from the repository root:
# bash reports/mz2603_ppo_recovery_20261212/reproduce.sh eval NEW_DIRECTORY
# bash reports/mz2603_ppo_recovery_20261212/reproduce.sh train NEW_DIRECTORY
set -euo pipefail
mode=${1:?pass eval or train}
dest=$(realpath -m "${2:?choose a new destination}")
if [[ "$mode" != train && "$mode" != eval ]]; then exit 2; fi
src="${MZ2603_PPO_ARCHIVE:-$HOME/mjlab_mz2603/artifacts/mz2603_ppo_recovery_20261212}"
out="${MZ2603_RL_OUT:-$HOME/mjlab_mz2603/artifacts/mz2603_rl_phase0_20261212}"
initial="$out/e3/initial_h50.pt"
export MZ2603_REACQUIRE_DIR="$dest/native/train_reacquire"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/mjlab_mz2603/.venv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH="$PWD/src:$PWD/scripts:$HOME/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local${PYTHONPATH:+:$PYTHONPATH}"
py=(uv run --offline --no-sync --with rosbags python -u)
cmd=scripts/mz2603_rl.sh
test -x "$cmd"
test -f "$src/plan.json"
test -f "$initial"
test ! -e "$dest"
mkdir -p "$dest"/{runs,logs}
cp "$src/plan.json" "$dest/"
if [[ "$mode" == train ]]; then
  mkdir -p "$dest/training_src/scripts"
  cp scripts/mz2603_rl_train.py "$dest/training_src/scripts/"
  "$cmd" build-recovery
  pilot() {
    local group="$1"
    shift
    "$cmd" ppo "$dest/ablation/$group" --seed 42 --iterations 8 --envs 256 --steps 128 --save 8 "$@" >"$dest/logs/$group.log" 2>&1
  }
  pilot base --terms --acceleration-mismatch-weight 0
  pilot match --terms --acceleration-mismatch-weight .25
  for name in large_error recovery swivel swivel_rate braking elbow; do
    pilot "$name" --terms "$name" --acceleration-mismatch-weight 0
  done
  recovery=(--train-reacquire --perturb-probability .5)
  pilot augmented --terms --acceleration-mismatch-weight 0 "${recovery[@]}"
  pilot all "${recovery[@]}"
  "$cmd" long "$dest" "$initial" >"$dest/logs/train_long.log" 2>&1
  "$cmd" ppo "$dest/combined" --seed 42 --iterations 64 --envs 512 --steps 128 --save 8 16 32 48 64 "${recovery[@]}" >"$dest/logs/combined.log" 2>&1
  "${py[@]}" scripts/mz2603_rl_recovery_freeze.py "$dest" "$initial"
else
  mkdir -p "$dest/finalists" "$dest/train_long"
  cp "$src/finalists/freeze.json" "$dest/finalists/"
  cp "$src/train_long/recipe.json" "$dest/train_long/"
fi
"$cmd" e3 "$dest/runs/e3" --frozen "$dest/finalists/freeze.json" >"$dest/logs/e3.log" 2>&1
"$cmd" select "$dest"
"$cmd" waveforms "$dest"
"${py[@]}" scripts/mz2603_rl_recovery_probe.py "$dest"
"${py[@]}" "$src/review.py" "$dest" waves
"${py[@]}" "$src/review.py" "$dest" score --previous "$HOME/mjlab_mz2603/artifacts/mz2603_rl_20261212"
"${py[@]}" "$src/check_events.py" "$dest"
for split in fixed new; do
  "${py[@]}" "$src/check_waist.py" "$dest" "$split"
  "${py[@]}" "$src/check_axis.py" "$dest" "${MZ2603_H50_ROOT:-$HOME/mjlab_mz2603/artifacts/mz2603_pure_mlp_20261212}/release" "$split"
done
if [[ "$mode" == train ]]; then
  "${py[@]}" scripts/mz2603_rl_recovery_credit.py "$dest"
  "${py[@]}" "$src/review.py" "$dest" screen
fi

# This post-selection simulation changes only the source of waist requests.
"${py[@]}" "$src/intervene.py" "$dest"
"${py[@]}" "$src/sensitivity.py" "$dest"
"${py[@]}" "$src/intervention_summary.py" "$dest"
