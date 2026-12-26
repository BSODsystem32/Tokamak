#!/usr/bin/env bash
# Collect hardware metadata (`tkm doctor --json`) and built-in CUDA Graph
# benchmark numbers (`tkm bench`) into a paste-ready Markdown report for
# multi-GPU / datacenter community verification (RTX 4090, A100, H100, B200).
#
# Usage:
#   ./scripts/bench_report.sh [path-to-tkm]
set -euo pipefail

TKM_BIN="${1:-./tkm}"
if ! command -v "$TKM_BIN" >/dev/null 2>&1 && [ ! -x "$TKM_BIN" ]; then
  if command -v tkm >/dev/null 2>&1; then
    TKM_BIN="tkm"
  else
    echo "ERROR: tkm binary not found at '$TKM_BIN'. Build with 'make -j' or pass the binary path." >&2
    exit 1
  fi
fi

export CUDA_CACHE_DISABLE="${CUDA_CACHE_DISABLE:-1}"

DOCTOR_JSON="$("$TKM_BIN" doctor --json || true)"
BENCH_OUT="$("$TKM_BIN" bench 2>&1)"

extract_json_str() {
  printf '%s' "$DOCTOR_JSON" | sed -n "s/.*\"$1\":\"\([^\"]*\)\".*/\1/p"
}
extract_json_num() {
  printf '%s' "$DOCTOR_JSON" | sed -n "s/.*\"$1\":\([0-9.]*\).*/\1/p"
}

VER="$(extract_json_str version)"
GPU="$(extract_json_str gpu_name)"
SM_MAJ="$(extract_json_num sm_major)"
SM_MIN="$(extract_json_num sm_minor)"
SM_CNT="$(extract_json_num sm_count)"
VRAM="$(extract_json_num vram_total_mb)"
DRV="$(extract_json_num cuda_driver_version)"
NVRTC="$(extract_json_str nvrtc_version)"

cat <<EOF
### Tokamak Community Benchmark Report

| Field | Value |
| :--- | :--- |
| **Tokamak Version** | \`v${VER:-unknown}\` |
| **GPU** | ${GPU:-unknown} (\`sm_${SM_MAJ:-?}${SM_MIN:-?}\`, ${SM_CNT:-?} SMs, ${VRAM:-?} MB VRAM) |
| **CUDA Driver / NVRTC** | \`${DRV:-unknown}\` / \`${NVRTC:-unknown}\` |
| **OS / Host** | \`$(uname -srm)\` |

\`\`\`text
${BENCH_OUT}
\`\`\`
EOF
