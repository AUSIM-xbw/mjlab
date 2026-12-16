#!/usr/bin/env bash
# Replay an entire frozen E3 group into a fresh local directory, without PPO.
set -euo pipefail
root="${MZ2603_STUDY:-/home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213}"
group=${1:-joint}
dest=${2:-}
if [[ ! "$group" =~ ^[a-z][a-z0-9_]*$ || -z "$dest" || "$dest" != /* ]]; then
  printf 'Usage: bash replay.sh GROUP ABSOLUTE_NEW_DIRECTORY\n' >&2
  exit 2
fi
origin="$root/groups/$group"
target=$(realpath -m "$dest")
if [[ "$target/" == "$(realpath "$root")/"* || -e "$target" || -L "$dest" ]]; then
  echo "Choose a new directory outside the study" >&2
  exit 2
fi
test -s "$origin/selection.json"
test -s "$origin/finalists/freeze.json"
source "$root/tools/env.sh"
mkdir -p "$(dirname "$target")"
mkdir "$target"
mkdir "$target/finalists"
cp "$origin/plan.json" "$target/"
cp "$origin/finalists/freeze.json" "$target/finalists/"
scripts/mz2603_rl.sh e3 "$target/runs/e3" --frozen "$target/finalists/freeze.json"
scripts/mz2603_rl.sh select "$target"
scripts/mz2603_rl.sh waveforms "$target"
study scripts/mz2603_rl_smooth.py "$target/runs/e3" "$target/smooth" \
  --protocol "$MZ2603_H50_ROOT/freeze/protocol.json"
study "$root/tools/diagnose.py" "$target" "$target/diagnostics"
printf 'Evaluation saved to %s\n' "$target"
