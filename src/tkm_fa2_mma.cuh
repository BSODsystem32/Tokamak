// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_fa2_mma.cuh -- Ampere+ (sm_80+) Inline PTX mma.sync.m16n8k16, ldmatrix,
   and XOR-Swizzled Shared Memory Primitives for FlashAttention-2 Kernels (64x64 Fwd, 64x32/32x64 Bwd). */
#ifndef TKM_FA2_MMA_CUH
#define TKM_FA2_MMA_CUH

#include "tkm_gpu_internal.cuh"

// The element mask remains authoritative. Skip only tiles outside the union
// of every row's window in this CTA. In dKV the causal direction is reversed.
struct TkmFa2Tiles { int first, count; };

template<int ROWS, int TILE, bool DKV>
static __device__ __forceinline__ TkmFa2Tiles tkm_fa2_tiles(
        int block, int seq, int causal, int window) {
    static_assert(TILE > 0 && (TILE & (TILE - 1)) == 0, "Power-of-two loader tile");
    const int row = block * ROWS;
    if (DKV && row >= seq) return {0, 0};
    const int radius = window > 0 ? window - 1 : seq;
    const int left = DKV && causal ? 0 : radius;
    const int right = !DKV && causal ? 0 : radius;
    // Align down to a complete loader tile. Clip before adding a large radius.
    const int first = (row > left ? row - left : 0) & ~(TILE - 1);
    const int end = seq - row - ROWS <= right ? seq : row + ROWS + right;
    return {first, 1 + (end - first - 1) / TILE};
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

/* Convert generic shared-memory pointer to 32-bit shared address space offset */
static __device__ __forceinline__ unsigned int tkm_smem_u32addr(const void *smem_ptr) {
    unsigned long long addr64;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(addr64) : "l"(smem_ptr));
    return (unsigned int)addr64;
}

/* XOR-swizzled element index for [rows, HEAD_DIM] 16-bit SMEM tiles (HEAD_DIM in {64, 128}).
   Guarantees 0 bank conflicts for both 16-byte cp.async stores and ldmatrix.m8n8.x4 loads. */
template<int HEAD_DIM>
static __device__ __forceinline__ int tkm_fa2_swiz(int r, int c) {
    int c8 = (c >> 3) ^ (r & 7);
    return r * HEAD_DIM + (c8 << 3) + (c & 7);
}

/* Pack 2 FP32 values into a 32-bit register holding 2x ActT (__half2 or __nv_bfloat162) */
template<typename ActT>
static __device__ __forceinline__ uint32_t tkm_pack_f32x2(float a, float b);

template<>
__device__ __forceinline__ uint32_t tkm_pack_f32x2<__half>(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template<>
__device__ __forceinline__ uint32_t tkm_pack_f32x2<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

/* ldmatrix.sync.aligned.m8n8.x4.shared.b16 (normal, non-transposed) */
static __device__ __forceinline__ void tkm_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    unsigned int addr = tkm_smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

/* ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 (transposed for row-major B operand) */
static __device__ __forceinline__ void tkm_ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    unsigned int addr = tkm_smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

/* mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32 */
template<typename ActT>
static __device__ __forceinline__ void tkm_mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1);

template<>
__device__ __forceinline__ void tkm_mma_m16n8k16<__half>(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<>
__device__ __forceinline__ void tkm_mma_m16n8k16<__nv_bfloat16>(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Load a [16 x 16] row-major tile from swizzled SMEM into MMA A fragment {a0, a1, a2, a3} */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_ld_a_16x16(
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
    const ActT *smem, int row_off, int col_off, int lane) {
    int r = row_off + (lane & 15);
    int c = col_off + ((lane >> 4) << 3);
    tkm_ldmatrix_x4(a0, a1, a2, a3, &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)]);
}

/* Load two [16(K) x 8(N)] col-major B tiles from a [16(N) x 16(K)] row-major swizzled SMEM tile
   (used for K^T in Q*K^T, V^T in dO*V^T, Q^T in K*Q^T, dO^T in V*dO^T).
   Returns {b0, b1} for n_tile = n_off..n_off+7 and {b2, b3} for n_tile = n_off+8..n_off+15. */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_ld_bt_16x16(
    uint32_t &b0, uint32_t &b1, uint32_t &b2, uint32_t &b3,
    const ActT *smem, int n_off, int k_off, int lane) {
    int r = n_off + ((lane >> 4) << 3) + (lane & 7);
    int c = k_off + (((lane >> 3) & 1) << 3);
    tkm_ldmatrix_x4(b0, b1, b2, b3, &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)]);
}

/* Load two [16(K) x 8(N)] col-major B tiles from a [16(K) x 16(N)] row-major swizzled SMEM tile
   using hardware .trans (used for V in P*V, K in dS*K, dO in P^T*dO, Q in dS^T*Q).
   Returns {b0, b1} for n_tile = n_off..n_off+7 and {b2, b3} for n_tile = n_off+8..n_off+15. */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_ld_b_trans_16x16(
    uint32_t &b0, uint32_t &b1, uint32_t &b2, uint32_t &b3,
    const ActT *smem, int k_off, int n_off, int lane) {
    int r = k_off + (lane & 15);
    int c = n_off + ((lane >> 4) << 3);
    tkm_ldmatrix_x4_trans(b0, b1, b2, b3, &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)]);
}

/* Load a [64 x HEAD_DIM] tile from GMEM into swizzled SMEM using 128 threads (16B cp.async).
   Requires 16B-aligned src and (row_stride % 8) == 0. Caller calls tkm_cp_async_commit(). */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_fa2_load_tile64_async(
    ActT *smem, const ActT *gmem, int row_stride, int row_base, int Seq, int tid) {
    constexpr int TOTAL_CHUNKS = (64 * HEAD_DIM) / 8; /* 512 for HD=64, 1024 for HD=128 */
    constexpr int CHUNKS_PER_ROW = HEAD_DIM / 8;      /* 8 for HD=64, 16 for HD=128 */
    #pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
        int r = idx / CHUNKS_PER_ROW;
        int c = (idx % CHUNKS_PER_ROW) << 3;
        int g_r = row_base + r;
        ActT *dst = &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)];
        if (g_r < Seq) {
            tkm_cp_async_cg_16(dst, &gmem[(size_t)g_r * row_stride + c]);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/* Synchronous fallback loader for [64 x HEAD_DIM] into swizzled SMEM (handles unaligned strides). */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_fa2_load_tile64_sync(
    ActT *smem, const ActT *gmem, int row_stride, int row_base, int Seq, int tid) {
    constexpr int TOTAL_CHUNKS = (64 * HEAD_DIM) / 8;
    constexpr int CHUNKS_PER_ROW = HEAD_DIM / 8;
    const bool aligned16 = (((uintptr_t)gmem & 15u) == 0u) && ((row_stride & 7) == 0);
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
        int r = idx / CHUNKS_PER_ROW;
        int c = (idx % CHUNKS_PER_ROW) << 3;
        int g_r = row_base + r;
        ActT *dst = &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)];
        if (g_r < Seq) {
            const ActT *src = &gmem[(size_t)g_r * row_stride + c];
            if (aligned16) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; k++) dst[k] = src[k];
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/* Load a [32 x HEAD_DIM] tile from GMEM into swizzled SMEM using 128 threads (16B cp.async).
   Requires 16B-aligned src and (row_stride % 8) == 0. Caller calls tkm_cp_async_commit(). */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_fa2_load_tile32_async(
    ActT *smem, const ActT *gmem, int row_stride, int row_base, int Seq, int tid) {
    constexpr int TOTAL_CHUNKS = (32 * HEAD_DIM) / 8; /* 256 for HD=64, 512 for HD=128 */
    constexpr int CHUNKS_PER_ROW = HEAD_DIM / 8;      /* 8 for HD=64, 16 for HD=128 */
    #pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
        int r = idx / CHUNKS_PER_ROW;
        int c = (idx % CHUNKS_PER_ROW) << 3;
        int g_r = row_base + r;
        ActT *dst = &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)];
        if (g_r < Seq) {
            tkm_cp_async_cg_16(dst, &gmem[(size_t)g_r * row_stride + c]);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/* Synchronous fallback loader for [32 x HEAD_DIM] into swizzled SMEM (handles unaligned strides). */
template<int HEAD_DIM, typename ActT>
static __device__ __forceinline__ void tkm_fa2_load_tile32_sync(
    ActT *smem, const ActT *gmem, int row_stride, int row_base, int Seq, int tid) {
    constexpr int TOTAL_CHUNKS = (32 * HEAD_DIM) / 8;
    constexpr int CHUNKS_PER_ROW = HEAD_DIM / 8;
    const bool aligned16 = (((uintptr_t)gmem & 15u) == 0u) && ((row_stride & 7) == 0);
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
        int r = idx / CHUNKS_PER_ROW;
        int c = (idx % CHUNKS_PER_ROW) << 3;
        int g_r = row_base + r;
        ActT *dst = &smem[tkm_fa2_swiz<HEAD_DIM>(r, c)];
        if (g_r < Seq) {
            const ActT *src = &gmem[(size_t)g_r * row_stride + c];
            if (aligned16) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; k++) dst[k] = src[k];
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/* Vectorized 8-element FP16/BF16 dot product from two 16-byte uint4 loads */
template<typename ActT>
static __device__ __forceinline__ float tkm_fa2_dot8_u4(uint4 a, uint4 b) {
    const ActT *pa = reinterpret_cast<const ActT*>(&a);
    const ActT *pb = reinterpret_cast<const ActT*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        acc = fmaf(tkm_to_float<ActT>(pa[k]), tkm_to_float<ActT>(pb[k]), acc);
    }
    return acc;
}

/* Inline masking helper shared by Fwd, Bwd dQ, and Bwd dKV */
static __device__ __forceinline__ bool tkm_fa2_is_masked(
    int q_pos, int key_pos, int Seq, int causal, int window, int win_2d, int grid_w) {
    if (q_pos >= Seq || key_pos >= Seq) return true;
    if (causal && key_pos > q_pos) return true;
    if (window > 0) {
        if (causal ? ((q_pos - key_pos) >= window) : (abs(q_pos - key_pos) >= window)) return true;
    }
    if (win_2d > 0 && grid_w > 0) {
        if (((q_pos / grid_w) / win_2d != (key_pos / grid_w) / win_2d) ||
            ((q_pos % grid_w) / win_2d != (key_pos % grid_w) / win_2d)) return true;
    }
    return false;
}

#endif /* defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) */
#endif /* TKM_FA2_MMA_CUH */
