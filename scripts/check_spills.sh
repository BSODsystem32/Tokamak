#!/usr/bin/env sh
# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# scripts/check_spills.sh -- Native Zero-Spill Multi-SM Gate & Static SMEM Bank-Conflict Lint
# Zero external dependencies (POSIX sh + awk + nvcc).

set -eu

LINT_ONLY=0
SKIP_LINT=0
STRICT=0
ARCHS=""

while [ $# -gt 0 ]; do
    case "$1" in
        --lint-only) LINT_ONLY=1 ;;
        --skip-lint) SKIP_LINT=1 ;;
        --strict)    STRICT=1 ;;
        --archs)     shift; ARCHS="${1:-}" ;;
        *)           break ;;
    esac
    shift
done

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT_DIR"

FAILS=0

# --- 1. Static 2D/3D Shared Memory Bank-Conflict Lint ---
if [ "$SKIP_LINT" -eq 0 ]; then
    echo "[Tokamak Lint] Scanning 2D/3D __shared__ declarations for unpadded 16/32-stride bank conflicts..."
    LINT_OUT="$(awk '
        /smem-row-only|smem-ok/ { next }
        /__shared__[[:space:]]+(float|int|unsigned[[:space:]]+int|uint32_t|__half2|half2)[[:space:]]+[A-Za-z_][A-Za-z0-9_]*([[:space:]]*\[[^]]+\])+[[:space:]]*\[[[:space:]]*[0-9]+[[:space:]]*\][[:space:]]*;/ {
            line = $0
            sub(/.*\[[[:space:]]*/, "", line)
            sub(/[[:space:]]*\][[:space:]]*;.*/, "", line)
            dim = line + 0
            if (dim >= 16 && (dim % 16) == 0) {
                printf "  [SMEM LINT] %s:%d: innermost dim [%d] is a multiple of 16 (pad to [%d] or annotate /* smem-row-only */)\n", FILENAME, FNR, dim, dim + 1
                hits++
            }
        }
        END { exit (hits > 0 ? 1 : 0) }
    ' src/*.cu src/*.cuh src/tkm_codegen.c 2>&1)" || {
        printf "%s\n" "$LINT_OUT"
        FAILS=$((FAILS + 1))
    }
    if [ "$FAILS" -eq 0 ]; then
        echo "[PASS] Static 2D __shared__ bank-conflict lint clean."
    fi
fi

if [ "$LINT_ONLY" -eq 1 ]; then
    exit "$FAILS"
fi

# --- 2. Multi-SM Cross-Arch PTXAS Zero-Spill Sweep ---
CUDA_MAJOR="$(nvcc --version | awk '/release/ { sub(/.*release /, ""); sub(/\..*/, ""); print $1; exit }')"
if [ -z "$ARCHS" ]; then
    if [ "${CUDA_MAJOR:-12}" -ge 13 ]; then
        ARCHS="75,80,86,89,90,100,120"
    else
        ARCHS="75,80,86,89,90"
    fi
fi

GENCODE=""
OLD_IFS="$IFS"
IFS=","
for a in $ARCHS; do
    a_clean="$(printf "%s" "$a" | sed 's/^sm_//')"
    GENCODE="$GENCODE -gencode arch=compute_${a_clean},code=sm_${a_clean}"
done
IFS="$OLD_IFS"

if [ $# -gt 0 ]; then
    FILES="$*"
else
    FILES="src/tkm_flash_attn_fwd.cu src/tkm_flash_attn_bwd_dq.cu src/tkm_flash_attn_bwd_dkv.cu src/tkm_kv_kernels.cu src/tkm_gdn_chunk.cu src/tkm_audio_gpu.cu src/tkm_gpu.cu src/tkm_quant_moe_kernels.cu src/tkm_kv_infer.cu src/tkm_paged_kv.cu src/tkm_diffusion.cu"
fi

TMP_DIR="build/spill_check"
mkdir -p "$TMP_DIR"
echo "[Tokamak Zero-Spill] Sweeping .cu files across sm_{$ARCHS} (CUDA ${CUDA_MAJOR}.x, nvcc --threads 0)..."

SPILL_FAILS=0
for src in $FILES; do
    base="$(basename "$src" .cu)"
    out_obj="$TMP_DIR/${base}.o"
    log_file="$TMP_DIR/${base}.log"
    # shellcheck disable=SC2086
    if ! nvcc -O3 --threads 0 -Xptxas=-v -Iinclude -Xcompiler -fPIC $GENCODE -c "$src" -o "$out_obj" >"$log_file" 2>&1; then
        echo "  [FAIL] $src failed to compile:"
        tail -n 25 "$log_file"
        SPILL_FAILS=$((SPILL_FAILS + 1))
        continue
    fi
    # Locked baseline of pre-existing spills pending dedicated kernel refactors.
    # NEVER add new kernels here; pass --strict to enforce zero-exception 0-spill.
    if ! awk -v src="$src" -v strict="$STRICT" '
        function is_legacy(ar, fn) {
            if (strict == 1) return 0
            if (fn ~ /k_gdn_recur_(fwd|bwd)(ILi128ELi128E|@\$0IA@\$0IA@)/) return 1
            if (fn ~ /k_gqa_flash_attn_tc_bwd_dkv/) return 1
            if (ar == "sm_100" && fn ~ /k_gqa_flash_attn_mma64_fwd(ILi128E|@\$0IA@)/) return 1
            return 0
        }
        /Compiling entry function/ {
            fn = $0; sub(/.*Compiling entry function \x27/, "", fn); sub(/\x27.*/, "", fn)
            ar = $0; sub(/.*for \x27/, "", ar); sub(/\x27.*/, "", ar)
        }
        /bytes spill stores/ {
            st = $0; sub(/ bytes spill stores.*/, "", st); sub(/.* /, "", st)
            ld = $0; sub(/ bytes spill loads.*/, "", ld); sub(/.* /, "", ld)
            if ((st + 0) > 0 || (ld + 0) > 0) {
                if (is_legacy(ar, fn)) {
                    printf "  [LEGACY-ALLOW] %s (%s) kernel \x27%s\x27: %d bytes spill stores, %d bytes spill loads\n", src, ar, fn, st + 0, ld + 0
                    legacy++
                } else {
                    printf "  [SPILL FAIL] %s (%s) kernel \x27%s\x27: %d bytes spill stores, %d bytes spill loads\n", src, ar, fn, st + 0, ld + 0
                    bad++
                }
            }
        }
        END {
            if (bad == 0 && legacy > 0) {
                printf "  [0-NEW-SPILL] %s (%d locked legacy hit(s))\n", src, legacy
            } else if (bad == 0) {
                printf "  [0-SPILL] %s\n", src
            }
            exit (bad > 0 ? 1 : 0)
        }
    ' "$log_file"; then
        SPILL_FAILS=$((SPILL_FAILS + 1))
    fi
done

rm -rf "$TMP_DIR"

if [ "$SPILL_FAILS" -gt 0 ] || [ "$FAILS" -gt 0 ]; then
    echo "[FAIL] Zero-spill / lint gate failed (lint=$FAILS, spills=$SPILL_FAILS)."
    exit 1
fi
echo "[PASS] All .cu files verified 0-new-spill across sm_{$ARCHS}."
exit 0
