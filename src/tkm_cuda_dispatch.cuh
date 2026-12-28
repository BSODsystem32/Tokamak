// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
#pragma once

#include "tkm.h"
#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

/* Split-KV owns grid.z for splits. Only unsplit prefill uses this mapping.
   Balance Y across Z so 65536 rows need exactly 2 x 32768 CTAs per head. */
static inline dim3 tkm_kv_grid(int batch, int heads, int length) {
    if (batch <= 0 || heads <= 0 || batch > INT_MAX / heads || length <= 0) {
        fprintf(stderr, "[CUDA Error] Invalid KV grid B=%d heads=%d rows=%d\n", batch, heads, length);
        exit(1);
    }
    unsigned z = 1u + (length - 1u) / 65535u;
    return dim3(batch * heads, 1u + (length - 1u) / z, z);
}

static __device__ __forceinline__ int tkm_kv_row() {
    unsigned row = blockIdx.z * gridDim.y + blockIdx.y;
    return row > INT_MAX ? INT_MAX : (int)row;
}

static inline unsigned tkm_kv_write_blocks(size_t items, unsigned per_block) {
    size_t blocks = items ? 1 + (items - 1) / per_block : 0;
    if (!blocks || blocks > INT_MAX) {
        fprintf(stderr, "[CUDA Error] Invalid KV write grid (%zu blocks)\n", blocks);
        exit(1);
    }
    return (unsigned)blocks;
}
