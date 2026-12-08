#!/usr/bin/env bash
set -euo pipefail
lib=${1:?usage: check_force_fp32_artifact.sh path/to/libforce_acceleration_fp32.so.1}
prefix=${CROSS_COMPILE:-aarch64-buildroot-linux-gnu-}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${prefix}readelf" -h "$lib" > "$tmp/header"
grep -q 'AArch64' "$tmp/header"
"${prefix}nm" -D --defined-only "$lib" > "$tmp/exports"
if grep -Eq '[[:space:]](osqp_|QDLDL_|fq_neon_)' "$tmp/exports"; then
  echo 'ERROR: private solver ABI was exported' >&2; exit 1
fi
grep -q accelerationMpcBackendName "$tmp/exports"
"${prefix}objdump" -d "$lib" > "$tmp/disassembly"
grep -Eq '(fmul|fsub).*v[0-9]+\.4s' "$tmp/disassembly"
echo 'FORCE_FP32_AARCH64_NEON_EXPORT_CHECK_OK'
