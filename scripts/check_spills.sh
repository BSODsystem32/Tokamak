#!/usr/bin/env sh
# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# scripts/check_spills.sh -- Native Zero-Spill Multi-SM Gate & Static SMEM Bank-Conflict Lint
# Serial default: POSIX sh + awk + nvcc. Parallel Linux mode also uses Python 3.

set -eu

LINT_ONLY=0
SKIP_LINT=0
ARCHS=""
SCOPE=default

invalid() {
    echo "[FAIL] $*" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --lint-only) LINT_ONLY=1 ;;
        --skip-lint) SKIP_LINT=1 ;;
        --strict)    : ;;  # Zero exceptions, retained for CLI compatibility.
        --archs)
            shift
            [ -n "${1:-}" ] || invalid "--archs requires a non-empty list"
            ARCHS="$1"
            SCOPE=partial ;;
        --)          shift; break ;;
        -*)          invalid "unknown option $1" ;;
        *)           break ;;
    esac
    shift
done

[ $# -eq 0 ] || SCOPE=partial
[ "$LINT_ONLY$SKIP_LINT" != 11 ] || invalid "cannot skip the only check"
if [ "${TKM_EXPECTED_CUDA+x}" = x ]; then
    [ -n "$TKM_EXPECTED_CUDA" ] && [ "$SCOPE$LINT_ONLY$SKIP_LINT" = default00 ] ||
        invalid "hosted scan requires a CUDA version, lint and the full default sweep"
fi

ROOT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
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
export LC_ALL=C
jobs=${TKM_SPILL_JOBS-1}
threads=${TKM_SPILL_THREADS-0}
case "$jobs:$threads" in
    *[!0-9:]*|*:*:*|0*|:*|*:|*:0?*) invalid "invalid spill jobs or threads" ;;
esac
[ "$jobs" -le 16 ] && [ "$threads" -le 64 ] &&
    { [ "$jobs" -eq 1 ] || [ "$threads" -gt 0 ]; } ||
    invalid "use 1..16 spill jobs and 1..64 threads (0 only for a single job)"
version_text=$(nvcc --version 2>&1) || invalid "nvcc --version failed (exit $?): $version_text"
version=$(printf '%s\n' "$version_text" | awk '
    /release[[:space:]]/ {
        if (++n > 1 || !match($0, /release [0-9]+\.[0-9]+,/)) exit 1
        print substr($0, RSTART + 8, RLENGTH - 9)
    }
    END { if (n != 1) exit 1 }
') || invalid "unrecognized nvcc version: $version_text"
[ "${TKM_EXPECTED_CUDA:-$version}" = "$version" ] ||
    invalid "expected CUDA $TKM_EXPECTED_CUDA, found $version"
if [ -z "$ARCHS" ]; then
    case "$version" in
        12.*) ARCHS="75,80,86,89,90" ;;
        13.*) ARCHS="75,80,86,89,90,100,120" ;;
        *) invalid "no default SM list for CUDA $version (use --archs)" ;;
    esac
fi

# Validate before word splitting. Only fixed flags and normalized SM codes
# can reach the unquoted expansion below. Always quote source file names.
GENCODE=$(awk -v list="$ARCHS" 'BEGIN {
    n = split(list, targets, ",")
    if (!n) exit 1
    for (i = 1; i <= n; ++i) {
        a = targets[i]
        sub(/^sm_/, "", a)
        if (a !~ /^[1-9][0-9]+[af]?$/ || seen[a]++) exit 1
        printf " -gencode arch=compute_%s,code=sm_%s", a, a
    }
}') || invalid "invalid or duplicate target in --archs $ARCHS"

default_files=0
if [ $# -eq 0 ]; then
    default_files=1
    set -- src/tkm_flash_attn_fwd.cu src/tkm_flash_attn_bwd_dq.cu \
        src/tkm_flash_attn_bwd_dkv.cu src/tkm_kv_kernels.cu \
        src/tkm_gdn_chunk.cu src/tkm_audio_gpu.cu src/tkm_gpu.cu \
        src/tkm_quant_moe_kernels.cu src/tkm_kv_infer.cu \
        src/tkm_paged_kv.cu src/tkm_diffusion.cu src/tkm_multigpu.cu
fi

mkdir -p build
tmp=$(mktemp -d build/spill_check.XXXXXXXX)
supervisor=
cleanup() {
    trap '' HUP INT TERM
    if [ -n "$supervisor" ]; then
        kill -TERM "$supervisor" 2>/dev/null || :
        wait "$supervisor" || :
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
echo "[Tokamak Zero-Spill] $SCOPE sweep of $# file(s) across sm_{$ARCHS} (CUDA $version, jobs=$jobs, nvcc --threads $threads)..."

# File names remain separate arguments. Only the validated numeric options
# and the fixed compiler flags below go through shell word splitting.
common="-Xptxas=-v -Iinclude -Xcompiler -fPIC $GENCODE"
worker_error=0
if [ "$jobs" -gt 1 ]; then
    # shellcheck disable=SC2086
    python3 -B scripts/ci/spill_queue.py "$tmp" "$jobs" "$#" "$@" nvcc -O3 --threads "$threads" $common &
    supervisor=$!
    wait "$supervisor" || worker_error=1
    supervisor=
    if [ "$worker_error" -eq 0 ] && [ -f "$tmp/serial" ]; then
        jobs=1
        threads=0
    fi
fi

scan_file() {
    src=$1
    dir=$2
    rc=0
    if [ "$jobs" -eq 1 ]; then
        mkdir "$dir" || return 1
        # shellcheck disable=SC2086
        nvcc -O3 --threads "$threads" $common -c "$src" -o "$dir/out.o" >"$dir/nvcc.log" 2>&1 || rc=$?
    elif [ ! -s "$dir/status" ] || ! read -r rc <"$dir/status" || [ ! -f "$dir/nvcc.log" ]; then
        echo "  [INCONCLUSIVE] $src missing worker result"
        return 1
    fi
    if [ "$rc" != 0 ]; then
        echo "  [COMPILE FAIL] $src (nvcc exit $rc)"
        tail -n 25 "$dir/nvcc.log"
        return 1
    fi
    awk -v src="${src#./}" -v archs="$ARCHS" -v verbose="${TKM_SPILL_VERBOSE:-0}" \
        -v inventory=scripts/spill_entries.txt -v full="$default_files" \
        -f scripts/spill_report.awk "$dir/nvcc.log"
}

index=0
failed=0
for src do
    index=$((index + 1))
    scan_file "$src" "$tmp/$index" || failed=$((failed + 1))
done
if [ "$failed" -gt 0 ] || [ "$FAILS" -gt 0 ] || [ "$worker_error" -ne 0 ]; then
    echo "[FAIL] Zero-spill / lint gate failed (lint=$FAILS, failed files=$failed, queue=$worker_error)."
    exit 1
fi
echo "[PASS] Zero-spill $SCOPE sweep verified $# file(s) across sm_{$ARCHS}."
