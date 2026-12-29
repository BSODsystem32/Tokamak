// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
#pragma once

#include "tkm.h"
#include <cuda.h>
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

/* Both decoders flatten spatial axes. Reject unsupported semantics before
   touching any existing cache, including RoPE carried by fused QKV prep. */
static inline bool tkm_kv_layout_supported(const TkmGraph *g, int last) {
    for (int i = 1; i <= last; ++i) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        const char *reason = NULL;
        if (n->op == OP_GQA_ATTN) {
            if (n->window_2d) reason = "window_2d";
            else if (TKM_HAS_HOOK(n->attn_score_spec_id) || TKM_HAS_HOOK(n->attn_mask_spec_id) ||
                     TKM_HAS_HOOK(n->attn_norm_spec_id)) reason = "programmable Attention hooks";
        } else if (n->rope_2d && (n->op == OP_ROPE || (n->op == OP_QKNORM && n->has_rope))) {
            reason = "2D RoPE";
        }
        if (reason) {
            fprintf(stderr, "[TKM KV-Cache Error] Node #%d (%s) uses %s, unsupported in KV and Paged-KV decode. Use standard forward.\n",
                    i, n->tag, reason);
            return false;
        }
    }
    return true;
}

/* Generic compute_XY targets only. Never round up or cross a dtype floor. */
static inline int tkm_nvrtc_target(int device_sm, TkmDType dtype, const int *supported, int count) {
    if (!supported || count <= 0) return 0;
    int floor_sm = dtype == TKM_DTYPE_BF16 ? 80 : 75;
    int best = 0;
    for (int i = 0; i < count; ++i) {
        int sm = supported[i];
        if (sm >= floor_sm && sm <= device_sm && sm > best) best = sm;
    }
    return best;
}

/* Per-call audit hook. Production passes NULL and uses the normal cache and driver. */
struct TkmNvrtcProbe {
    const char *cache_dir;
    void (*inspect)(const char *image, size_t bytes, uint32_t is_cubin, void *context);
    void *context;
    bool reject_load;
};

int tkm_compile_nvrtc_for_archs(int strict_ieee, TkmDType dtype, int infer_only,
                                const char *cuda_src, const char *unit_name, CUmodule *out_mod,
                                const int *supported, int count, const TkmNvrtcProbe *probe);
