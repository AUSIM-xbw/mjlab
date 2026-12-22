#!/usr/bin/env bash
set -eo pipefail
for k in B01 B02 B03 B04;do
  echo "$(date -Is) $k"
  uv run --offline --no-sync --with rosbags python -u -m p02t.cache "$k" 10 base,fork
done
