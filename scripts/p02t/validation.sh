#!/usr/bin/env bash
set -eo pipefail
export P02="$VD"
run() {
  echo "$(date -Is) p02.$*"
  uv run --offline --no-sync --with rosbags python -u -m "p02.$1" "${@:2}"
}
run generate V99 20
run simulate V99 360 35 0 2 & a=$!
sleep 9
run simulate V99 360 35 1 2 & b=$!
wait "$a"
wait "$b"
run slices V99 native 6
run anchors V99
run forks V99 144 38 0 1
run slices V99 forks 6
run validate V99 base
run validate V99 forks
