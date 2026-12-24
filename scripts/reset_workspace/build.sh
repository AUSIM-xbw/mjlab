#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
case "${1:-validator}" in
  validator) engine_build validate-live; exit ;;
  fixed|live) ;;
  *) echo "Usage: $0 [validator|fixed|live]" >&2; exit 2 ;;
esac

engine_build validate-live
engine_build reach
engine_build sample
OMP_NUM_THREADS=10 "$MV/work/sample" "$IK" "$MV/work"
pyt "$MV/src/bake.py"

if [[ $1 == fixed ]]; then
  entry=fixed-view
  bundle=fixed
else
  entry=live
  bundle=live
fi
NODE_PATH="$JSROOT" "$JSROOT/.bin/esbuild" "$MV/src/$entry.js" --bundle --minify \
  --target=es2020 --outfile="$MV/work/$bundle.bundle.js" --legal-comments=inline
pyt "$MV/src/livepack.py"
if [[ $1 == fixed ]]; then
  # Keep the checked-in mask, viewer and hashes immutable during regeneration.
  mkdir -p "$MV/work/waist-ellipse"
  cp "$MV/waist-ellipse/input.json" "$MV/work/waist-ellipse/"
  pyt "$MV/src/check-ellipse.py"
  pyt "$MV/src/pack-fixed.py"
fi
