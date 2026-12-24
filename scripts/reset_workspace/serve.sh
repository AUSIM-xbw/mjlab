#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
exec uv run --offline --no-project --python /usr/bin/python3 python -I "$MV/src/web.py"
