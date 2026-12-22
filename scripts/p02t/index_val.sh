#!/usr/bin/env bash
set -eo pipefail
export P02="$VD"
uv run --offline --no-sync --with rosbags python -u -m p02t.cache V99 5 base,fork
uv run --offline --no-sync --with rosbags python -u -m p02t.audit val
