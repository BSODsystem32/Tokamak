// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_gpu.cu -- Complete GPU Execution Backend for Tokamak (tkm)
 *   1. Zero-Header In-Memory NVRTC Compilation (Multi-PRNG + NHWC Bilinear Prelude)
 *   2. Tensor Core (WMMA 16x16x16, 22KB SMEM) GQA FlashAttention-2 Forward & Backward
 *   3. First-Principles Numerical Finite-Difference GradCheck Probe Utilities
 *   4. Full-Step CUDA Graph Capture + Weight Save/Load & External Eval API
 */
#include "tkm.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cublas_v2.h>
#include <nvrtc.h>

using namespace nvcuda;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA Error] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while(0)

#define CU_CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char *_s; cuGetErrorString(_r, &_s); \
        fprintf(stderr, "[CU Driver Error] %s:%d: %s\n", __FILE__, __LINE__, _s); \
        exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[cuBLAS Error] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while(0)

#define NVRTC_CHECK(call) do { \
    nvrtcResult _r = (call); \
    if (_r != NVRTC_SUCCESS) { \
        fprintf(stderr, "[NVRTC Error] %s:%d: %s\n", __FILE__, __LINE__, nvrtcGetErrorString(_r)); \
        exit(1); \
    } \
} while(0)

#define TKM_DEQUANT_N_TILE 16384

__global__ void k_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_fill_f16(__half * __restrict__ dst, int n, float val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(val);
}

/* =========================================================================
 * v7.0.0 Group-Wise W4A16 Quantized Kernels (Canonical Row-Major [N, K/8])
 * ========================================================================= */
__global__ void k_w4a16_init_default(uint32_t * __restrict__ q4,
                                     __half * __restrict__ scales,
                                     uint8_t * __restrict__ zeros,
                                     int K, int N, int group_size, float init_scale) {
    int K8 = K >> 3;
    int ng = K / group_size;
    size_t n_words = (size_t)N * (size_t)K8;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_words; idx += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)idx * 2654435761u ^ 0x9E3779B9u;
        uint32_t packed = 0u;
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            h ^= h >> 13; h *= 1274126177u; h ^= h >> 16;
            uint32_t nib = 5u + (h % 7u); /* Symmetric in [5..11] around zero=8 */
            packed |= (nib << (4 * q));
        }
        q4[idx] = packed;
    }
    size_t n_grp = (size_t)N * (size_t)ng;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_grp; idx += (size_t)gridDim.x * blockDim.x) {
        scales[idx] = __float2half(init_scale);
        zeros[idx]  = (uint8_t)8;
    }
}

__global__ __launch_bounds__(256, 4)
void k_w4a16_gemv_fwd_h(const __half * __restrict__ X,
                        const uint32_t * __restrict__ W_q4,
                        const __half * __restrict__ scales,
                        const uint8_t * __restrict__ zeros,
                        __half * __restrict__ Y,
                        int rows, int K, int N_out, int group_size) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * 8 + warp_id;
    int r       = blockIdx.y;
    if (r >= rows || n >= N_out) return;

    int K8 = K >> 3;
    int ng = K / group_size;
    const __half   *x_row = X + (size_t)r * (size_t)K;
    const uint32_t *w_row = W_q4 + (size_t)n * (size_t)K8;
    const __half   *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t  *z_row = zeros  + (size_t)n * (size_t)ng;

    float acc = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint32_t pq = w_row[k8];
        int g = (k8 << 3) / group_size;
        float s = __half2float(s_row[g]);
        float z = (float)z_row[g];
        const __half2 *xh2 = (const __half2*)(x_row + (k8 << 3));
        __half2 h01 = xh2[0], h23 = xh2[1], h45 = xh2[2], h67 = xh2[3];
        float dot8 = 0.0f;
        dot8 = fmaf(__low2float(h01),  (float)((pq >>  0) & 0xFu) - z, dot8);
        dot8 = fmaf(__high2float(h01), (float)((pq >>  4) & 0xFu) - z, dot8);
        dot8 = fmaf(__low2float(h23),  (float)((pq >>  8) & 0xFu) - z, dot8);
        dot8 = fmaf(__high2float(h23), (float)((pq >> 12) & 0xFu) - z, dot8);
        dot8 = fmaf(__low2float(h45),  (float)((pq >> 16) & 0xFu) - z, dot8);
        dot8 = fmaf(__high2float(h45), (float)((pq >> 20) & 0xFu) - z, dot8);
        dot8 = fmaf(__low2float(h67),  (float)((pq >> 24) & 0xFu) - z, dot8);
        dot8 = fmaf(__high2float(h67), (float)((pq >> 28) & 0xFu) - z, dot8);
        acc = fmaf(dot8, s, acc);
    }
    for (int m = 16; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) Y[(size_t)r * (size_t)N_out + (size_t)n] = __float2half(acc);
}

__global__ __launch_bounds__(256, 4)
void k_w4a16_multirow_gemv_fwd_h(const __half * __restrict__ X,
                                 const uint32_t * __restrict__ W_q4,
                                 const __half * __restrict__ scales,
                                 const uint8_t * __restrict__ zeros,
                                 __half * __restrict__ Y,
                                 const int32_t * __restrict__ d_active_rows,
                                 int rows, int K, int N_out, int group_size) {
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int n        = blockIdx.x * 8 + warp_id;
    int act_rows = d_active_rows ? *d_active_rows : rows;
    if (act_rows < 0) act_rows = 0;
    if (act_rows > rows) act_rows = rows;
    if (act_rows > 8) act_rows = 8;
    if (n >= N_out || act_rows <= 0) return;

    int K8 = K >> 3;
    int ng = K / group_size;
    const uint32_t *w_row = W_q4   + (size_t)n * (size_t)K8;
    const __half   *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t  *z_row = zeros  + (size_t)n * (size_t)ng;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint32_t pq = __ldg(&w_row[k8]);
        int g = (k8 << 3) / group_size;
        float s = __half2float(__ldg(&s_row[g]));
        float z = (float)__ldg(&z_row[g]);
        float w0 = ((float)((pq >>  0) & 0xFu) - z) * s;
        float w1 = ((float)((pq >>  4) & 0xFu) - z) * s;
        float w2 = ((float)((pq >>  8) & 0xFu) - z) * s;
        float w3 = ((float)((pq >> 12) & 0xFu) - z) * s;
        float w4 = ((float)((pq >> 16) & 0xFu) - z) * s;
        float w5 = ((float)((pq >> 20) & 0xFu) - z) * s;
        float w6 = ((float)((pq >> 24) & 0xFu) - z) * s;
        float w7 = ((float)((pq >> 28) & 0xFu) - z) * s;

        int k_base = k8 << 3;
        for (int r = 0; r < act_rows; r++) {
            const __half2 *xh2 = (const __half2*)(X + (size_t)r * (size_t)K + k_base);
            __half2 h01 = __ldg(&xh2[0]), h23 = __ldg(&xh2[1]), h45 = __ldg(&xh2[2]), h67 = __ldg(&xh2[3]);
            float a = acc[r];
            a = fmaf(__low2float(h01),  w0, a);
            a = fmaf(__high2float(h01), w1, a);
            a = fmaf(__low2float(h23),  w2, a);
            a = fmaf(__high2float(h23), w3, a);
            a = fmaf(__low2float(h45),  w4, a);
            a = fmaf(__high2float(h45), w5, a);
            a = fmaf(__low2float(h67),  w6, a);
            a = fmaf(__high2float(h67), w7, a);
            acc[r] = a;
        }
    }
    for (int r = 0; r < act_rows; r++) {
        float ar = acc[r];
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) ar += __shfl_xor_sync(0xffffffffu, ar, m);
        if (lane == 0) Y[(size_t)r * (size_t)N_out + (size_t)n] = __float2half(ar);
    }
}

__global__ __launch_bounds__(256, 4)
void k_w4a16_dequant_to_f16(const uint32_t * __restrict__ W_q4,
                            const __half * __restrict__ scales,
                            const uint8_t * __restrict__ zeros,
                            __half * __restrict__ W_out,
                            int K, int N_out, int group_size) {
    int n  = blockIdx.x * blockDim.x + threadIdx.x;
    int k8 = blockIdx.y;
    int K8 = K >> 3;
    if (n >= N_out || k8 >= K8) return;
    int ng = K / group_size;
    int g  = (k8 << 3) / group_size;
    uint32_t pq = W_q4[(size_t)n * (size_t)K8 + (size_t)k8];
    float s     = __half2float(scales[(size_t)n * (size_t)ng + (size_t)g]);
    float z     = (float)zeros[(size_t)n * (size_t)ng + (size_t)g];
    int k_base  = k8 << 3;
    #pragma unroll
    for (int q = 0; q < 8; q++) {
        float w = ((float)((pq >> (4 * q)) & 0xFu) - z) * s;
        W_out[(size_t)(k_base + q) * (size_t)N_out + (size_t)n] = __float2half(w);
    }
}

__global__ __launch_bounds__(128, 4)
void k_w4a16_wmma_gemm_fwd_h(const __half * __restrict__ X,
                             const uint32_t * __restrict__ W_q4,
                             const __half * __restrict__ scales,
                             const uint8_t * __restrict__ zeros,
                             __half * __restrict__ Y,
                             int M, int K, int N_out, int group_size) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    int tid     = threadIdx.x; /* 0..127 (4 warps) */
    int warp_id = tid >> 5;
    int block_m = blockIdx.y * 32;
    int block_n = blockIdx.x * 64;
    if (block_m >= M || block_n >= N_out) return;

    __shared__ union {
        struct {
            __half x[32][24];
            __half w[64][24];
        } ab;
        float c[4][16][20];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    int K8 = K >> 3;
    int ng = K / group_size;
    int row_x  = tid >> 2;
    int col_x  = (tid & 3) * 4;
    int n_loc  = tid >> 1;
    int k8_loc = tid & 1;
    int n      = block_n + n_loc;
    int has_m1 = (block_m + 16 < M);

    for (int k0 = 0; k0 < K; k0 += 16) {
        if (block_m + row_x < M) {
            const __half *xr = X + (size_t)(block_m + row_x) * (size_t)K + k0 + col_x;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                smem.ab.x[row_x][col_x + q] = (k0 + col_x + q < K) ? __ldg(&xr[q]) : __float2half(0.0f);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; q++) smem.ab.x[row_x][col_x + q] = __float2half(0.0f);
        }

        int k8 = (k0 >> 3) + k8_loc;
        if (n < N_out && k8 < K8) {
            uint32_t pq = __ldg(&W_q4[(size_t)n * (size_t)K8 + (size_t)k8]);
            int g       = (k8 << 3) / group_size;
            float s     = __half2float(__ldg(&scales[(size_t)n * (size_t)ng + (size_t)g]));
            float z     = (float)__ldg(&zeros[(size_t)n * (size_t)ng + (size_t)g]);
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                float w = ((float)((pq >> (4 * q)) & 0xFu) - z) * s;
                smem.ab.w[n_loc][k8_loc * 8 + q] = __float2half(w);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; q++) smem.ab.w[n_loc][k8_loc * 8 + q] = __float2half(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
        wmma::load_matrix_sync(frag_b, &smem.ab.w[warp_id * 16][0], 24);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a0;
        wmma::load_matrix_sync(frag_a0, &smem.ab.x[0][0], 24);
        wmma::mma_sync(acc0, frag_a0, frag_b, acc0);
        if (has_m1) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a1;
            wmma::load_matrix_sync(frag_a1, &smem.ab.x[16][0], 24);
            wmma::mma_sync(acc1, frag_a1, frag_b, acc1);
        }
        __syncthreads();
    }

    int lane = tid & 31;
    int col_base = block_n + warp_id * 16;
    wmma::store_matrix_sync(&smem.c[warp_id][0][0], acc0, 20, wmma::mem_row_major);
    __syncwarp();
    for (int e = lane; e < 256; e += 32) {
        int r_loc = e >> 4;
        int c_loc = e & 15;
        int m = block_m + r_loc;
        int col = col_base + c_loc;
        if (m < M && col < N_out) {
            Y[(size_t)m * (size_t)N_out + (size_t)col] = __float2half(smem.c[warp_id][r_loc][c_loc]);
        }
    }
    if (has_m1) {
        __syncwarp();
        wmma::store_matrix_sync(&smem.c[warp_id][0][0], acc1, 20, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            int r_loc = e >> 4;
            int c_loc = e & 15;
            int m = block_m + 16 + r_loc;
            int col = col_base + c_loc;
            if (m < M && col < N_out) {
                Y[(size_t)m * (size_t)N_out + (size_t)col] = __float2half(smem.c[warp_id][r_loc][c_loc]);
            }
        }
    }
#else
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || n >= N_out) return;
    int K8 = K >> 3;
    int ng = K / group_size;
    const __half   *xr = X + (size_t)m * (size_t)K;
    const uint32_t *wr = W_q4 + (size_t)n * (size_t)K8;
    const __half   *sr = scales + (size_t)n * (size_t)ng;
    const uint8_t  *zr = zeros  + (size_t)n * (size_t)ng;
    float acc = 0.0f;
    for (int k8 = 0; k8 < K8; k8++) {
        uint32_t pq = wr[k8];
        int g = (k8 << 3) / group_size;
        float s = __half2float(sr[g]), z = (float)zr[g];
        for (int q = 0; q < 8; q++) {
            float w = ((float)((pq >> (4 * q)) & 0xFu) - z) * s;
            acc = fmaf(__half2float(xr[(k8 << 3) + q]), w, acc);
        }
    }
    Y[(size_t)m * (size_t)N_out + (size_t)n] = __float2half(acc);
#endif
}

/* =========================================================================
 * v7.1.0 Group-Wise Symmetric W8A16 Kernels (Canonical Row-Major [N, K])
 * ========================================================================= */
__global__ void k_w8a16_init_default(int8_t * __restrict__ q8,
                                     __half * __restrict__ scales,
                                     int K, int N, int group_size, float init_scale) {
    int ng = K / group_size;
    size_t n_elems = (size_t)N * (size_t)K;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_elems; idx += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)idx * 2654435761u ^ 0x9E3779B9u;
        h ^= h >> 13; h *= 1274126177u; h ^= h >> 16;
        int v = (int)(h % 127u) - 63;
        q8[idx] = (int8_t)v;
    }
    size_t n_grp = (size_t)N * (size_t)ng;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_grp; idx += (size_t)gridDim.x * blockDim.x) {
        scales[idx] = __float2half(init_scale / 63.0f);
    }
}

__global__ __launch_bounds__(256, 4)
void k_w8a16_gemv_fwd_h(const __half * __restrict__ X,
                        const int8_t * __restrict__ W_q8,
                        const __half * __restrict__ scales,
                        __half * __restrict__ Y,
                        int rows, int K, int N_out, int group_size) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * 8 + warp_id;
    int r       = blockIdx.y;
    if (r >= rows || n >= N_out) return;

    int K8 = K >> 3;
    int ng = K / group_size;
    const __half *x_row = X + (size_t)r * (size_t)K;
    const int2   *w_row = (const int2*)(W_q8 + (size_t)n * (size_t)K);
    const __half *s_row = scales + (size_t)n * (size_t)ng;

    float acc = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        int2 pw = w_row[k8];
        int g = (k8 << 3) / group_size;
        float s = __half2float(s_row[g]);
        const __half2 *xh2 = (const __half2*)(x_row + (k8 << 3));
        __half2 h01 = xh2[0], h23 = xh2[1], h45 = xh2[2], h67 = xh2[3];
        float dot8 = 0.0f;
        dot8 = fmaf(__low2float(h01),  (float)(int8_t)((pw.x >>  0) & 0xFF), dot8);
        dot8 = fmaf(__high2float(h01), (float)(int8_t)((pw.x >>  8) & 0xFF), dot8);
        dot8 = fmaf(__low2float(h23),  (float)(int8_t)((pw.x >> 16) & 0xFF), dot8);
        dot8 = fmaf(__high2float(h23), (float)(int8_t)((pw.x >> 24) & 0xFF), dot8);
        dot8 = fmaf(__low2float(h45),  (float)(int8_t)((pw.y >>  0) & 0xFF), dot8);
        dot8 = fmaf(__high2float(h45), (float)(int8_t)((pw.y >>  8) & 0xFF), dot8);
        dot8 = fmaf(__low2float(h67),  (float)(int8_t)((pw.y >> 16) & 0xFF), dot8);
        dot8 = fmaf(__high2float(h67), (float)(int8_t)((pw.y >> 24) & 0xFF), dot8);
        acc = fmaf(dot8, s, acc);
    }
    for (int m = 16; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) Y[(size_t)r * (size_t)N_out + (size_t)n] = __float2half(acc);
}

__global__ __launch_bounds__(256, 4)
void k_w8a16_multirow_gemv_fwd_h(const __half * __restrict__ X,
                                 const int8_t * __restrict__ W_q8,
                                 const __half * __restrict__ scales,
                                 __half * __restrict__ Y,
                                 const int32_t * __restrict__ d_active_rows,
                                 int rows, int K, int N_out, int group_size) {
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int n        = blockIdx.x * 8 + warp_id;
    int act_rows = d_active_rows ? *d_active_rows : rows;
    if (act_rows < 0) act_rows = 0;
    if (act_rows > rows) act_rows = rows;
    if (act_rows > 8) act_rows = 8;
    if (n >= N_out || act_rows <= 0) return;

    int K8 = K >> 3;
    int ng = K / group_size;
    const int2   *w_row = (const int2*)(W_q8 + (size_t)n * (size_t)K);
    const __half *s_row = scales + (size_t)n * (size_t)ng;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    for (int k8 = lane; k8 < K8; k8 += 32) {
        int2 pw = __ldg(&w_row[k8]);
        int g = (k8 << 3) / group_size;
        float s = __half2float(__ldg(&s_row[g]));
        float w0 = (float)(int8_t)((pw.x >>  0) & 0xFF) * s;
        float w1 = (float)(int8_t)((pw.x >>  8) & 0xFF) * s;
        float w2 = (float)(int8_t)((pw.x >> 16) & 0xFF) * s;
        float w3 = (float)(int8_t)((pw.x >> 24) & 0xFF) * s;
        float w4 = (float)(int8_t)((pw.y >>  0) & 0xFF) * s;
        float w5 = (float)(int8_t)((pw.y >>  8) & 0xFF) * s;
        float w6 = (float)(int8_t)((pw.y >> 16) & 0xFF) * s;
        float w7 = (float)(int8_t)((pw.y >> 24) & 0xFF) * s;

        int k_base = k8 << 3;
        for (int r = 0; r < act_rows; r++) {
            const __half2 *xh2 = (const __half2*)(X + (size_t)r * (size_t)K + k_base);
            __half2 h01 = __ldg(&xh2[0]), h23 = __ldg(&xh2[1]), h45 = __ldg(&xh2[2]), h67 = __ldg(&xh2[3]);
            float a = acc[r];
            a = fmaf(__low2float(h01),  w0, a);
            a = fmaf(__high2float(h01), w1, a);
            a = fmaf(__low2float(h23),  w2, a);
            a = fmaf(__high2float(h23), w3, a);
            a = fmaf(__low2float(h45),  w4, a);
            a = fmaf(__high2float(h45), w5, a);
            a = fmaf(__low2float(h67),  w6, a);
            a = fmaf(__high2float(h67), w7, a);
            acc[r] = a;
        }
    }
    for (int r = 0; r < act_rows; r++) {
        float ar = acc[r];
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) ar += __shfl_xor_sync(0xffffffffu, ar, m);
        if (lane == 0) Y[(size_t)r * (size_t)N_out + (size_t)n] = __float2half(ar);
    }
}

__global__ __launch_bounds__(256, 4)
void k_w8a16_dequant_to_f16(const int8_t * __restrict__ W_q8,
                            const __half * __restrict__ scales,
                            __half * __restrict__ W_out,
                            int K, int N_out, int group_size) {
    int n  = blockIdx.x * blockDim.x + threadIdx.x;
    int k8 = blockIdx.y;
    int K8 = K >> 3;
    if (n >= N_out || k8 >= K8) return;
    int ng = K / group_size;
    int g  = (k8 << 3) / group_size;
    float s = __half2float(scales[(size_t)n * (size_t)ng + (size_t)g]);
    int2 pw = ((const int2*)(W_q8 + (size_t)n * (size_t)K))[k8];
    int k_base = k8 << 3;
    W_out[(size_t)(k_base + 0) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.x >>  0) & 0xFF) * s);
    W_out[(size_t)(k_base + 1) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.x >>  8) & 0xFF) * s);
    W_out[(size_t)(k_base + 2) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.x >> 16) & 0xFF) * s);
    W_out[(size_t)(k_base + 3) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.x >> 24) & 0xFF) * s);
    W_out[(size_t)(k_base + 4) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.y >>  0) & 0xFF) * s);
    W_out[(size_t)(k_base + 5) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.y >>  8) & 0xFF) * s);
    W_out[(size_t)(k_base + 6) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.y >> 16) & 0xFF) * s);
    W_out[(size_t)(k_base + 7) * (size_t)N_out + (size_t)n] = __float2half((float)(int8_t)((pw.y >> 24) & 0xFF) * s);
}

struct TkmSchedule {
    float peak_lr;
    float min_lr_ratio;
    uint32_t total_steps;
    uint32_t warmup_steps;
};

__global__ void k_resident_gather(const __half * __restrict__ images,
                                  const uint8_t * __restrict__ labels,
                                  const uint32_t * __restrict__ order,
                                  __half * __restrict__ batch_images,
                                  uint8_t * __restrict__ batch_labels,
                                  const uint32_t * __restrict__ batch_idx,
                                  int sample_elems, int batch_size) {
    int sample = blockIdx.x;
    if (sample >= batch_size) return;
    uint32_t b = *batch_idx;
    uint32_t source = order[(size_t)b * (size_t)batch_size + (size_t)sample];
    if (threadIdx.x == 0)
        batch_labels[sample] = labels[source];

    const __half *src = images + (size_t)source * sample_elems;
    __half *dst = batch_images + (size_t)sample * sample_elems;
    if (sample_elems % 8 == 0) {
        const uint4 *src4 = (const uint4*)src;
        uint4 *dst4 = (uint4*)dst;
        int vec_elems = sample_elems / 8;
        for (int i = threadIdx.x; i < vec_elems; i += 256)
            dst4[i] = src4[i];
    } else if (sample_elems % 2 == 0) {
        const half2 *src2 = (const half2*)src;
        half2 *dst2 = (half2*)dst;
        int vec_elems = sample_elems / 2;
        for (int i = threadIdx.x; i < vec_elems; i += 256)
            dst2[i] = src2[i];
    } else {
        for (int i = threadIdx.x; i < sample_elems; i += 256)
            dst[i] = src[i];
    }
}

__global__ void k_resident_advance_lr(float * __restrict__ d_lr,
                                      uint32_t * __restrict__ batch_idx,
                                      uint32_t * __restrict__ global_step,
                                      const TkmSchedule * __restrict__ sched) {
    if (threadIdx.x != 0) return;
    uint32_t step = *global_step;
    float warmup = (sched->warmup_steps > 0 && step < sched->warmup_steps)
        ? (float)(step + 1u) / (float)sched->warmup_steps : 1.0f;
    float progress = sched->total_steps > 1
        ? fminf((float)step / (float)(sched->total_steps - 1u), 1.0f) : 1.0f;
    float cosine = 0.5f * (1.0f + cosf(3.14159265358979323846f * progress));
    *d_lr = sched->peak_lr * warmup *
        (sched->min_lr_ratio + (1.0f - sched->min_lr_ratio) * cosine);
    *batch_idx = *batch_idx + 1u;
    *global_step = step + 1u;
}

__global__ void k_perturb_f16(__half * __restrict__ ptr, int idx, float delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float v = __half2float(ptr[idx]);
        ptr[idx] = __float2half(v + delta);
    }
}

__global__ __launch_bounds__(256, 4)
void k_mixpool2x2_fwd_h2(const __half2 * __restrict__ in, __half2 * __restrict__ out,
                         uint16_t * __restrict__ mask, int N, int H_out, int W_out, int C2, float ratio) {
    int total = N * H_out * W_out * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c2 = idx % C2, rem = idx / C2;
    int ox = rem % W_out, tmp = rem / W_out;
    int oy = tmp % H_out, n = tmp / H_out;
    int H_in = H_out * 2, W_in = W_out * 2, ix = ox * 2, iy = oy * 2;

    const __half2 *base = in + ((size_t)n * H_in * W_in) * C2 + c2;
    float2 v0 = __half22float2(__ldg(&base[(iy * W_in + ix) * C2]));
    float2 v1 = __half22float2(__ldg(&base[(iy * W_in + ix + 1) * C2]));
    float2 v2 = __half22float2(__ldg(&base[((iy + 1) * W_in + ix) * C2]));
    float2 v3 = __half22float2(__ldg(&base[((iy + 1) * W_in + ix + 1) * C2]));

    float bx = v0.x; uint8_t mx = 0;
    if (v1.x > bx) { bx = v1.x; mx = 1; }
    if (v2.x > bx) { bx = v2.x; mx = 2; }
    if (v3.x > bx) { bx = v3.x; mx = 3; }

    float by = v0.y; uint8_t my = 0;
    if (v1.y > by) { by = v1.y; my = 1; }
    if (v2.y > by) { by = v2.y; my = 2; }
    if (v3.y > by) { by = v3.y; my = 3; }

    float aw = (1.0f - ratio) * 0.25f;
    float2 res = make_float2(ratio * bx + aw * (v0.x + v1.x + v2.x + v3.x),
                             ratio * by + aw * (v0.y + v1.y + v2.y + v3.y));
    out[idx]  = __float22half2_rn(res);
    if (mask) mask[idx] = (uint16_t)mx | ((uint16_t)my << 8);
}

__global__ __launch_bounds__(256, 4)
void k_mixpool2x2_bwd_h2(const __half2 * __restrict__ dout, const uint16_t * __restrict__ mask,
                         __half2 * __restrict__ din, int N, int H_out, int W_out, int C2, float ratio) {
    int total = N * H_out * W_out * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c2 = idx % C2, rem = idx / C2;
    int ox = rem % W_out, tmp = rem / W_out;
    int oy = tmp % H_out, n = tmp / H_out;
    int H_in = H_out * 2, W_in = W_out * 2, ix = ox * 2, iy = oy * 2;

    float2 g = __half22float2(__ldg(&dout[idx]));
    uint16_t m = mask ? __ldg(&mask[idx]) : 0;
    uint8_t mx = m & 0xFF, my = m >> 8;

    float aw = (1.0f - ratio) * 0.25f;
    float pw = ratio + aw;
    __half2 *base = din + ((size_t)n * H_in * W_in) * C2 + c2;
    int o0 = (iy * W_in + ix) * C2, o1 = (iy * W_in + ix + 1) * C2;
    int o2 = ((iy + 1) * W_in + ix) * C2, o3 = ((iy + 1) * W_in + ix + 1) * C2;
    float2 p0 = __half22float2(base[o0]), p1 = __half22float2(base[o1]);
    float2 p2 = __half22float2(base[o2]), p3 = __half22float2(base[o3]);
    base[o0] = __floats2half2_rn(p0.x + g.x * (mx == 0 ? pw : aw), p0.y + g.y * (my == 0 ? pw : aw));
    base[o1] = __floats2half2_rn(p1.x + g.x * (mx == 1 ? pw : aw), p1.y + g.y * (my == 1 ? pw : aw));
    base[o2] = __floats2half2_rn(p2.x + g.x * (mx == 2 ? pw : aw), p2.y + g.y * (my == 2 ? pw : aw));
    base[o3] = __floats2half2_rn(p3.x + g.x * (mx == 3 ? pw : aw), p3.y + g.y * (my == 3 ? pw : aw));
}

__global__ __launch_bounds__(256, 4)
void k_conv1_direct_c1_to_c32_fwd_h(const __half * __restrict__ in, const __half * __restrict__ W_h,
                                    __half * __restrict__ out, int N, int H, int W_dim) {
    int n = blockIdx.x; if (n >= N) return;
    int tid = threadIdx.x, c = tid & 31, sub = tid >> 5;
    __shared__ float s_img[30][30];
    for (int k = tid; k < 900; k += 256) s_img[k / 30][k % 30] = 0.0f;
    __syncthreads();
    const __half *img_in = in + (size_t)n * H * W_dim;
    for (int pid = tid; pid < H * W_dim; pid += 256)
        s_img[pid / W_dim + 1][pid % W_dim + 1] = __half2float(__ldg(&img_in[pid]));
    __syncthreads();

    float w0 = __half2float(__ldg(&W_h[0*32+c])), w1 = __half2float(__ldg(&W_h[1*32+c])), w2 = __half2float(__ldg(&W_h[2*32+c]));
    float w3 = __half2float(__ldg(&W_h[3*32+c])), w4 = __half2float(__ldg(&W_h[4*32+c])), w5 = __half2float(__ldg(&W_h[5*32+c]));
    float w6 = __half2float(__ldg(&W_h[6*32+c])), w7 = __half2float(__ldg(&W_h[7*32+c])), w8 = __half2float(__ldg(&W_h[8*32+c]));
    __half *img_out = out + (size_t)n * H * W_dim * 32;
    for (int pid = sub; pid < H * W_dim; pid += 8) {
        int y = pid / W_dim, x = pid % W_dim;
        float sum = s_img[y][x]*w0   + s_img[y][x+1]*w1   + s_img[y][x+2]*w2
                  + s_img[y+1][x]*w3 + s_img[y+1][x+1]*w4 + s_img[y+1][x+2]*w5
                  + s_img[y+2][x]*w6 + s_img[y+2][x+1]*w7 + s_img[y+2][x+2]*w8;
        img_out[pid * 32 + c] = __float2half(sum);
    }
}

__global__ __launch_bounds__(256, 4)
void k_conv1_direct_c1_to_c32_dW_h(const __half * __restrict__ in, const __half * __restrict__ dout,
                                   float * __restrict__ dW, int N, int H, int W_dim) {
    int n = blockIdx.x; if (n >= N) return;
    int tid = threadIdx.x, c = tid & 31, sub = tid >> 5;
    __shared__ float s_img[30][30];
    for (int k = tid; k < 900; k += 256) s_img[k / 30][k % 30] = 0.0f;
    __syncthreads();
    const __half *img_in = in + (size_t)n * H * W_dim;
    for (int pid = tid; pid < H * W_dim; pid += 256)
        s_img[pid / W_dim + 1][pid % W_dim + 1] = __half2float(__ldg(&img_in[pid]));
    __syncthreads();

    float dw[9] = {0,0,0,0,0,0,0,0,0};
    const __half *dout_n = dout + (size_t)n * H * W_dim * 32;
    for (int pid = sub; pid < H * W_dim; pid += 8) {
        int y = pid / W_dim, x = pid % W_dim;
        float dy = __half2float(__ldg(&dout_n[pid * 32 + c]));
        dw[0] = fmaf(dy, s_img[y][x],     dw[0]); dw[1] = fmaf(dy, s_img[y][x+1],   dw[1]); dw[2] = fmaf(dy, s_img[y][x+2],   dw[2]);
        dw[3] = fmaf(dy, s_img[y+1][x],   dw[3]); dw[4] = fmaf(dy, s_img[y+1][x+1], dw[4]); dw[5] = fmaf(dy, s_img[y+1][x+2], dw[5]);
        dw[6] = fmaf(dy, s_img[y+2][x],   dw[6]); dw[7] = fmaf(dy, s_img[y+2][x+1], dw[7]); dw[8] = fmaf(dy, s_img[y+2][x+2], dw[8]);
    }
    __shared__ float s_dw[8][9][33];
    for (int k = 0; k < 9; k++) s_dw[sub][k][c] = dw[k];
    __syncthreads();
    if (sub == 0) {
        for (int k = 0; k < 9; k++) {
            float sum = s_dw[0][k][c]+s_dw[1][k][c]+s_dw[2][k][c]+s_dw[3][k][c]
                      + s_dw[4][k][c]+s_dw[5][k][c]+s_dw[6][k][c]+s_dw[7][k][c];
            atomicAdd(&dW[k * 32 + c], sum);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_conv1_direct_c1_to_c32_din_h(const __half * __restrict__ dout, const __half * __restrict__ W_h,
                                    __half * __restrict__ din, int N, int H, int W_dim) {
    int total = N * H * W_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int x = idx % W_dim, tmp = idx / W_dim, y = tmp % H, n = tmp / H;
    const __half *dout_n = dout + (size_t)n * H * W_dim * 32;
    float acc = __half2float(din[idx]);
    for (int ky = -1; ky <= 1; ky++) {
        int oy = y - ky;
        if (oy < 0 || oy >= H) continue;
        for (int kx = -1; kx <= 1; kx++) {
            int ox = x - kx;
            if (ox < 0 || ox >= W_dim) continue;
            int tap = (ky + 1) * 3 + (kx + 1);
            const __half *dy_p = dout_n + (size_t)(oy * W_dim + ox) * 32;
            const __half *w_p  = W_h + tap * 32;
            #pragma unroll
            for (int c = 0; c < 32; c++) {
                acc = fmaf(__half2float(__ldg(&dy_p[c])), __half2float(__ldg(&w_p[c])), acc);
            }
        }
    }
    din[idx] = __float2half(acc);
}

__global__ __launch_bounds__(256, 4)
void k_im2col_general_h(const __half * __restrict__ in, __half * __restrict__ col,
                        int N, int H_in, int W_in, int C_in,
                        int H_out, int W_out, int k_sz, int stride_hw, int pad) {
    int total = N * H_out * W_out * C_in;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C_in, rem = idx / C_in;
    int ox = rem % W_out, tmp = rem / W_out;
    int oy = tmp % H_out, n = tmp / H_out;
    int row = (n * H_out + oy) * W_out + ox;
    int col_stride = k_sz * k_sz * C_in;
    const __half *src_n = in + (size_t)n * H_in * W_in * C_in + c;
    __half *dst_r = col + (size_t)row * col_stride + c;
    int tap = 0;
    for (int ky = 0; ky < k_sz; ky++) {
        int iy = oy * stride_hw - pad + ky;
        for (int kx = 0; kx < k_sz; kx++) {
            int ix = ox * stride_hw - pad + kx;
            dst_r[tap * C_in] = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
                ? __ldg(&src_n[(iy * W_in + ix) * C_in])
                : __float2half(0.0f);
            tap++;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_col2im_general_h(const __half * __restrict__ col, __half * __restrict__ din,
                        int N, int H_in, int W_in, int C_in,
                        int H_out, int W_out, int k_sz, int stride_hw, int pad) {
    int total = N * H_in * W_in * C_in;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C_in, rem = idx / C_in;
    int ix = rem % W_in, tmp = rem / W_in;
    int iy = tmp % H_in, n = tmp / H_in;
    int col_stride = k_sz * k_sz * C_in;
    float sum = __half2float(din[idx]);
    for (int ky = 0; ky < k_sz; ky++) {
        int nom_y = iy + pad - ky;
        if (nom_y < 0 || (nom_y % stride_hw) != 0) continue;
        int oy = nom_y / stride_hw;
        if (oy >= H_out) continue;
        for (int kx = 0; kx < k_sz; kx++) {
            int nom_x = ix + pad - kx;
            if (nom_x < 0 || (nom_x % stride_hw) != 0) continue;
            int ox = nom_x / stride_hw;
            if (ox >= W_out) continue;
            int tap = ky * k_sz + kx;
            int orow = (n * H_out + oy) * W_out + ox;
            sum += __half2float(__ldg(&col[(size_t)orow * col_stride + tap * C_in + c]));
        }
    }
    din[idx] = __float2half(sum);
}

__global__ __launch_bounds__(256, 4)
void k_pos_embed_2d_fwd_h2(const __half2 * __restrict__ in_ptr,
                           const __half * __restrict__ W_h,
                           __half2 * __restrict__ out_ptr,
                           int B, int H, int W, int G, int C2, int mode) {
    int total = B * H * W * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c2 = idx % C2, rem = idx / C2;
    int px = rem % W, tmp = rem / W;
    int py = tmp % H;
    const __half2 *W2 = reinterpret_cast<const __half2*>(W_h);
    float2 v = __half22float2(__ldg(&in_ptr[idx]));
    if (H == G && W == G) {
        float2 p = __half22float2(__ldg(&W2[(size_t)(py * G + px) * (size_t)C2 + (size_t)c2]));
        out_ptr[idx] = __float22half2_rn(make_float2(v.x + p.x, v.y + p.y));
    } else if (mode == 1) {
        float fh = fminf((float)py / (float)H, 1.0f - 1e-6f) * (float)G;
        float fw = fminf((float)px / (float)W, 1.0f - 1e-6f) * (float)G;
        int gh = (int)floorf(fh); if (gh < 0) gh = 0; if (gh >= G) gh = G - 1;
        int gw = (int)floorf(fw); if (gw < 0) gw = 0; if (gw >= G) gw = G - 1;
        float2 p = __half22float2(__ldg(&W2[(size_t)(gh * G + gw) * (size_t)C2 + (size_t)c2]));
        out_ptr[idx] = __float22half2_rn(make_float2(v.x + p.x, v.y + p.y));
    } else {
        float fy = (H > 1 && G > 1) ? ((float)py * (float)(G - 1) / (float)(H - 1)) : 0.0f;
        float fx = (W > 1 && G > 1) ? ((float)px * (float)(G - 1) / (float)(W - 1)) : 0.0f;
        int y0 = (int)floorf(fy); if (y0 < 0) y0 = 0; if (y0 >= G) y0 = G - 1;
        int x0 = (int)floorf(fx); if (x0 < 0) x0 = 0; if (x0 >= G) x0 = G - 1;
        int y1 = (y0 + 1 < G) ? (y0 + 1) : y0;
        int x1 = (x0 + 1 < G) ? (x0 + 1) : x0;
        float wy = fy - (float)y0, wx = fx - (float)x0;
        float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx),          w11 = wy * wx;
        float2 p00 = __half22float2(__ldg(&W2[(size_t)(y0 * G + x0) * (size_t)C2 + (size_t)c2]));
        float2 p01 = __half22float2(__ldg(&W2[(size_t)(y0 * G + x1) * (size_t)C2 + (size_t)c2]));
        float2 p10 = __half22float2(__ldg(&W2[(size_t)(y1 * G + x0) * (size_t)C2 + (size_t)c2]));
        float2 p11 = __half22float2(__ldg(&W2[(size_t)(y1 * G + x1) * (size_t)C2 + (size_t)c2]));
        float px_v = w00 * p00.x + w01 * p01.x + w10 * p10.x + w11 * p11.x;
        float py_v = w00 * p00.y + w01 * p01.y + w10 * p10.y + w11 * p11.y;
        out_ptr[idx] = __float22half2_rn(make_float2(v.x + px_v, v.y + py_v));
    }
}

__global__ __launch_bounds__(256, 4)
void k_pos_embed_2d_bwd_h2(const __half2 * __restrict__ dout,
                           __half2 * __restrict__ din,
                           float * __restrict__ dW_f32,
                           int B, int H, int W, int G, int C2, int mode) {
    int total = B * H * W * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c2 = idx % C2, rem = idx / C2;
    int px = rem % W, tmp = rem / W;
    int py = tmp % H;
    float2 g = __half22float2(__ldg(&dout[idx]));
    float2 prev = __half22float2(din[idx]);
    din[idx] = __float22half2_rn(make_float2(prev.x + g.x, prev.y + g.y));
    if (!dW_f32) return;
    int C = C2 * 2;
    if (H == G && W == G) {
        size_t base = (size_t)(py * G + px) * (size_t)C + (size_t)(c2 * 2);
        atomicAdd(&dW_f32[base + 0], g.x);
        atomicAdd(&dW_f32[base + 1], g.y);
    } else if (mode == 1) {
        float fh = fminf((float)py / (float)H, 1.0f - 1e-6f) * (float)G;
        float fw = fminf((float)px / (float)W, 1.0f - 1e-6f) * (float)G;
        int gh = (int)floorf(fh); if (gh < 0) gh = 0; if (gh >= G) gh = G - 1;
        int gw = (int)floorf(fw); if (gw < 0) gw = 0; if (gw >= G) gw = G - 1;
        size_t base = (size_t)(gh * G + gw) * (size_t)C + (size_t)(c2 * 2);
        atomicAdd(&dW_f32[base + 0], g.x);
        atomicAdd(&dW_f32[base + 1], g.y);
    } else {
        float fy = (H > 1 && G > 1) ? ((float)py * (float)(G - 1) / (float)(H - 1)) : 0.0f;
        float fx = (W > 1 && G > 1) ? ((float)px * (float)(G - 1) / (float)(W - 1)) : 0.0f;
        int y0 = (int)floorf(fy); if (y0 < 0) y0 = 0; if (y0 >= G) y0 = G - 1;
        int x0 = (int)floorf(fx); if (x0 < 0) x0 = 0; if (x0 >= G) x0 = G - 1;
        int y1 = (y0 + 1 < G) ? (y0 + 1) : y0;
        int x1 = (x0 + 1 < G) ? (x0 + 1) : x0;
        float wy = fy - (float)y0, wx = fx - (float)x0;
        float w[4] = { (1.0f - wy) * (1.0f - wx), (1.0f - wy) * wx, wy * (1.0f - wx), wy * wx };
        int ys[4] = { y0, y0, y1, y1 }, xs[4] = { x0, x1, x0, x1 };
        for (int t = 0; t < 4; t++) {
            if (w[t] != 0.0f) {
                size_t base = (size_t)(ys[t] * G + xs[t]) * (size_t)C + (size_t)(c2 * 2);
                atomicAdd(&dW_f32[base + 0], g.x * w[t]);
                atomicAdd(&dW_f32[base + 1], g.y * w[t]);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_pixel_shuffle_fwd_h2(const __half2 * __restrict__ in_ptr,
                            __half2 * __restrict__ out_ptr,
                            int B, int H_out, int W_out, int C_in2, int r) {
    int C_out2 = C_in2 * r * r;
    int total = B * H_out * W_out * C_out2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int oc2 = idx % C_out2, rem = idx / C_out2;
    int ow  = rem % W_out, tmp = rem / W_out;
    int oh  = tmp % H_out, b   = tmp / H_out;
    int tap = oc2 / C_in2, ic2 = oc2 % C_in2;
    int kh  = tap / r, kw = tap % r;
    int ih  = oh * r + kh, iw = ow * r + kw;
    size_t in_idx = (((size_t)b * (size_t)(H_out * r) + (size_t)ih) * (size_t)(W_out * r) + (size_t)iw) * (size_t)C_in2 + (size_t)ic2;
    out_ptr[idx] = __ldg(&in_ptr[in_idx]);
}

__global__ __launch_bounds__(256, 4)
void k_pixel_shuffle_bwd_h2(const __half2 * __restrict__ dout,
                            __half2 * __restrict__ din,
                            int B, int H_out, int W_out, int C_in2, int r) {
    int C_out2 = C_in2 * r * r;
    int total = B * H_out * W_out * C_out2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int oc2 = idx % C_out2, rem = idx / C_out2;
    int ow  = rem % W_out, tmp = rem / W_out;
    int oh  = tmp % H_out, b   = tmp / H_out;
    int tap = oc2 / C_in2, ic2 = oc2 % C_in2;
    int kh  = tap / r, kw = tap % r;
    int ih  = oh * r + kh, iw = ow * r + kw;
    size_t in_idx = (((size_t)b * (size_t)(H_out * r) + (size_t)ih) * (size_t)(W_out * r) + (size_t)iw) * (size_t)C_in2 + (size_t)ic2;
    float2 g = __half22float2(__ldg(&dout[idx]));
    float2 prev = __half22float2(din[in_idx]);
    din[in_idx] = __float22half2_rn(make_float2(prev.x + g.x, prev.y + g.y));
}

__global__ __launch_bounds__(256, 4)
void k_scatter_multimodal_embeds_h2(const int32_t * __restrict__ slot_map,
                                    const __half2 * __restrict__ vis_embeds,
                                    __half2 * __restrict__ out_h2,
                                    int rows, int C2, int num_vis) {
    int total = rows * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r  = idx / C2;
    int c2 = idx % C2;
    int slot = slot_map[r];
    if (slot >= 0 && slot < num_vis) {
        out_h2[idx] = __ldg(&vis_embeds[(size_t)slot * (size_t)C2 + (size_t)c2]);
    }
}

__global__ __launch_bounds__(256, 4)
void k_scatter_multimodal_embeds_ctrl_h2(const int32_t * __restrict__ d_ctrl,
                                         const int32_t * __restrict__ slot_map,
                                         const __half2 * __restrict__ vis_embeds,
                                         __half2 * __restrict__ out_h2,
                                         int rows, int C2) {
    if (!d_ctrl || d_ctrl[0] == 0) return;
    int num_vis = d_ctrl[1];
    int total = rows * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r  = idx / C2;
    int c2 = idx % C2;
    int slot = slot_map[r];
    if (slot >= 0 && slot < num_vis) {
        out_h2[idx] = __ldg(&vis_embeds[(size_t)slot * (size_t)C2 + (size_t)c2]);
    }
}

__global__ __launch_bounds__(256, 4)
void k_gather_multimodal_grads_ctrl_h2(const int32_t * __restrict__ d_ctrl,
                                       const int32_t * __restrict__ slot_map,
                                       const __half2 * __restrict__ dout_h2,
                                       float * __restrict__ out_vis_grads_f32,
                                       int rows, int C2,
                                       const float * __restrict__ d_loss_scale) {
    if (!d_ctrl || d_ctrl[0] == 0) return;
    int num_vis = d_ctrl[1];
    int total = rows * C2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r  = idx / C2;
    int c2 = idx % C2;
    int slot = slot_map[r];
    if (slot >= 0 && slot < num_vis) {
        float ls = (d_loss_scale && *d_loss_scale > 0.0f) ? *d_loss_scale : 1.0f;
        float inv_ls = 1.0f / ls;
        float2 dy = __half22float2(__ldg(&dout_h2[idx]));
        size_t base = (size_t)slot * (size_t)(C2 * 2) + (size_t)(c2 * 2);
        atomicAdd(&out_vis_grads_f32[base + 0], dy.x * inv_ls);
        atomicAdd(&out_vis_grads_f32[base + 1], dy.y * inv_ls);
    }
}

#define SMEM_PAD_16 24

template<int HEAD_DIM>
__global__ __launch_bounds__(64, 4)
void k_gqa_flash_attn_tc_fwd(const __half * __restrict__ Q_ptr,
                             const __half * __restrict__ K_ptr,
                             const __half * __restrict__ V_ptr,
                             __half * __restrict__ out,
                             float * __restrict__ save_lse,
                             int B, int Seq, int Q_H, int KV_H,
                             int q_row_stride, int kv_row_stride,
                             float scale, int causal, float softcap, int window,
                             int win_2d, int grid_w) {
    constexpr int HEAD_PAD = HEAD_DIM + 8;
    int q_h     = blockIdx.x % Q_H;
    int b       = blockIdx.x / Q_H;
    int q_blk   = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid     = threadIdx.x;

    int group_g = Q_H / KV_H;
    int kv_h    = q_h / group_g;
    int q_base  = q_blk * 32 + warp_id * 16;
    int out_stride = Q_H * HEAD_DIM;

    __shared__ __half s_q[32][HEAD_PAD];
    __shared__ __half s_k[16][HEAD_PAD];
    __shared__ __half s_v[16][HEAD_PAD];
    __shared__ float  s_scores[2][16][SMEM_PAD_16];
    __shared__ __half s_p[2][16][SMEM_PAD_16];
    __shared__ float  s_out[2][16][HEAD_PAD];

    const __half *b_q   = Q_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const __half *b_k   = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const __half *b_v   = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    __half       *b_out = out   + (size_t)b * Seq * out_stride;

    for (int i = tid * 2; i < 32 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = q_blk * 32 + r;
        if (g_r < Seq) {
            *reinterpret_cast<__half2*>(&s_q[r][c]) =
                *reinterpret_cast<const __half2*>(&b_q[(size_t)g_r * q_row_stride + c]);
        } else {
            *reinterpret_cast<__half2*>(&s_q[r][c]) = __float2half2_rn(0.f);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_q[HEAD_DIM / 16];
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        wmma::load_matrix_sync(frag_q[ks], &s_q[warp_id * 16][ks * 16], HEAD_PAD);
    }

    #pragma unroll
    for (int r = 0; r < 16; r++) {
        for (int c = lane * 2; c < HEAD_DIM; c += 64) {
            s_out[warp_id][r][c]     = 0.0f;
            s_out[warp_id][r][c + 1] = 0.0f;
        }
    }
    float m_row = -1e30f, l_row = 0.0f;

    for (int kv_base = 0; kv_base < Seq; kv_base += 16) {
        for (int i = tid * 2; i < 16 * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM, c = i % HEAD_DIM;
            int g_r = kv_base + r;
            if (g_r < Seq) {
                *reinterpret_cast<__half2*>(&s_k[r][c]) =
                    *reinterpret_cast<const __half2*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                *reinterpret_cast<__half2*>(&s_v[r][c]) =
                    *reinterpret_cast<const __half2*>(&b_v[(size_t)g_r * kv_row_stride + c]);
            } else {
                *reinterpret_cast<__half2*>(&s_k[r][c]) = __float2half2_rn(0.f);
                *reinterpret_cast<__half2*>(&s_v[r][c]) = __float2half2_rn(0.f);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s;
        wmma::fill_fragment(frag_s, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_k;
            wmma::load_matrix_sync(frag_k, &s_k[0][ks * 16], HEAD_PAD);
            wmma::mma_sync(frag_s, frag_q[ks], frag_k, frag_s);
        }
        wmma::store_matrix_sync(&s_scores[warp_id][0][0], frag_s, SMEM_PAD_16, wmma::mem_row_major);
        __syncwarp();

        if (lane < 16) {
            int q_pos = q_base + lane;
            float row_max = m_row;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                int key_pos = kv_base + c;
                int win_mask = (window > 0) ? (causal ? ((q_pos - key_pos) >= window) : (abs(q_pos - key_pos) >= window)) : 0;
                int win2d_mask = (win_2d > 0 && grid_w > 0)
                    ? (((q_pos / grid_w) / win_2d != (key_pos / grid_w) / win_2d) ||
                       ((q_pos % grid_w) / win_2d != (key_pos % grid_w) / win_2d))
                    : 0;
                float v;
                if (q_pos >= Seq || key_pos >= Seq || (causal && key_pos > q_pos) || win_mask || win2d_mask) {
                    v = -1e30f;
                } else {
                    float u = s_scores[warp_id][lane][c] * scale;
                    v = (softcap > 0.0f) ? (tanhf(u / softcap) * softcap) : u;
                }
                s_scores[warp_id][lane][c] = v;
                if (v > row_max) row_max = v;
            }
            float alpha = (m_row <= -1e29f && row_max <= -1e29f) ? 0.0f : __expf(m_row - row_max);
            float row_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                float sc = s_scores[warp_id][lane][c];
                float p = (sc <= -1e29f) ? 0.0f : __expf(sc - row_max);
                s_p[warp_id][lane][c] = __float2half(p);
                row_sum += p;
            }
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; d++) {
                s_out[warp_id][lane][d] *= alpha;
            }
            l_row = l_row * alpha + row_sum;
            m_row = row_max;
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_p;
        wmma::load_matrix_sync(frag_p, &s_p[warp_id][0][0], SMEM_PAD_16);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM / 16; d++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_o;
            wmma::load_matrix_sync(frag_o, &s_out[warp_id][0][d * 16], HEAD_PAD, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_v;
            wmma::load_matrix_sync(frag_v, &s_v[0][d * 16], HEAD_PAD);
            wmma::mma_sync(frag_o, frag_p, frag_v, frag_o);
            wmma::store_matrix_sync(&s_out[warp_id][0][d * 16], frag_o, HEAD_PAD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    if (lane < 16 && (q_base + lane) < Seq) {
        float safe_l = fmaxf(l_row, 1e-20f);
        float inv_l  = 1.0f / safe_l;
        if (save_lse) save_lse[(b * Q_H + q_h) * Seq + q_base + lane] = m_row + __logf(safe_l);
        __half *dst_row = b_out + (size_t)(q_base + lane) * out_stride + q_h * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d += 2) {
            *reinterpret_cast<__half2*>(&dst_row[d]) =
                __floats2half2_rn(s_out[warp_id][lane][d] * inv_l, s_out[warp_id][lane][d + 1] * inv_l);
        }
    }
}

/* Pass 1 of GQA FlashAttention-2 Backward: Query-Centric Exact dQ (Zero Atomics) */
template<int HEAD_DIM>
__global__ __launch_bounds__(64, 4)
void k_gqa_flash_attn_tc_bwd_dq(const __half * __restrict__ Q_ptr,
                                const __half * __restrict__ K_ptr,
                                const __half * __restrict__ V_ptr,
                                const __half * __restrict__ out,
                                const __half * __restrict__ dout,
                                const float * __restrict__ save_lse,
                                __half * __restrict__ dQ_ptr,
                                int B, int Seq, int Q_H, int KV_H,
                                int q_row_stride, int kv_row_stride,
                                float scale, int causal, float softcap, int window,
                                int win_2d, int grid_w) {
    constexpr int HEAD_PAD = HEAD_DIM + 8;
    int q_h     = blockIdx.x % Q_H;
    int b       = blockIdx.x / Q_H;
    int q_blk   = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid     = threadIdx.x;

    int group_g = Q_H / KV_H;
    int kv_h    = q_h / group_g;
    int q_base  = q_blk * 32 + warp_id * 16;
    int out_stride = Q_H * HEAD_DIM;

    __shared__ __half s_q[32][HEAD_PAD];
    __shared__ __half s_do[32][HEAD_PAD];
    __shared__ __half s_k[16][HEAD_PAD];
    __shared__ __half s_v[16][HEAD_PAD];
    __shared__ float  s_s[2][16][SMEM_PAD_16];
    __shared__ float  s_dp[2][16][SMEM_PAD_16];
    __shared__ __half s_ds[2][16][SMEM_PAD_16];
    __shared__ __half s_dq_h[2][16][HEAD_PAD];

    const __half *b_q    = Q_ptr  + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const __half *b_k    = K_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const __half *b_v    = V_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const __half *b_out  = out    + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    const __half *b_dout = dout   + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    __half       *b_dq   = dQ_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;

    for (int i = tid * 2; i < 32 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = q_blk * 32 + r;
        if (g_r < Seq) {
            *reinterpret_cast<__half2*>(&s_q[r][c]) =
                *reinterpret_cast<const __half2*>(&b_q[(size_t)g_r * q_row_stride + c]);
            *reinterpret_cast<__half2*>(&s_do[r][c]) =
                *reinterpret_cast<const __half2*>(&b_dout[(size_t)g_r * out_stride + c]);
        } else {
            *reinterpret_cast<__half2*>(&s_q[r][c])  = __float2half2_rn(0.f);
            *reinterpret_cast<__half2*>(&s_do[r][c]) = __float2half2_rn(0.f);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_q[HEAD_DIM / 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_do[HEAD_DIM / 16];
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        wmma::load_matrix_sync(frag_q[ks],  &s_q[warp_id * 16][ks * 16],  HEAD_PAD);
        wmma::load_matrix_sync(frag_do[ks], &s_do[warp_id * 16][ks * 16], HEAD_PAD);
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dq[HEAD_DIM / 16];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM / 16; d++) wmma::fill_fragment(frag_dq[d], 0.0f);

    float lse_row = 0.0f, D_row = 0.0f;
    if (lane < 16 && (q_base + lane) < Seq) {
        lse_row = save_lse[(b * Q_H + q_h) * Seq + q_base + lane];
        const __half *o_ptr  = b_out  + (size_t)(q_base + lane) * out_stride;
        const __half *do_ptr = b_dout + (size_t)(q_base + lane) * out_stride;
        float sum_d = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) sum_d += __half2float(o_ptr[d]) * __half2float(do_ptr[d]);
        D_row = sum_d;
    }

    for (int kv_base = 0; kv_base < Seq; kv_base += 16) {
        for (int i = tid * 2; i < 16 * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM, c = i % HEAD_DIM;
            int g_r = kv_base + r;
            if (g_r < Seq) {
                *reinterpret_cast<__half2*>(&s_k[r][c]) =
                    *reinterpret_cast<const __half2*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                *reinterpret_cast<__half2*>(&s_v[r][c]) =
                    *reinterpret_cast<const __half2*>(&b_v[(size_t)g_r * kv_row_stride + c]);
            } else {
                *reinterpret_cast<__half2*>(&s_k[r][c]) = __float2half2_rn(0.f);
                *reinterpret_cast<__half2*>(&s_v[r][c]) = __float2half2_rn(0.f);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s, frag_dp;
        wmma::fill_fragment(frag_s, 0.0f);
        wmma::fill_fragment(frag_dp, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_kt, frag_vt;
            wmma::load_matrix_sync(frag_kt, &s_k[0][ks * 16], HEAD_PAD);
            wmma::load_matrix_sync(frag_vt, &s_v[0][ks * 16], HEAD_PAD);
            wmma::mma_sync(frag_s,  frag_q[ks],  frag_kt, frag_s);
            wmma::mma_sync(frag_dp, frag_do[ks], frag_vt, frag_dp);
        }
        wmma::store_matrix_sync(&s_s[warp_id][0][0],  frag_s,  SMEM_PAD_16, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_dp[warp_id][0][0], frag_dp, SMEM_PAD_16, wmma::mem_row_major);
        __syncwarp();

        if (lane < 16) {
            int q_pos = q_base + lane;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                int key_pos = kv_base + c;
                int win_mask = (window > 0) ? (causal ? ((q_pos - key_pos) >= window) : (abs(q_pos - key_pos) >= window)) : 0;
                int win2d_mask = (win_2d > 0 && grid_w > 0)
                    ? (((q_pos / grid_w) / win_2d != (key_pos / grid_w) / win_2d) ||
                       ((q_pos % grid_w) / win_2d != (key_pos % grid_w) / win_2d))
                    : 0;
                int masked = (q_pos >= Seq) || (key_pos >= Seq) || (causal && key_pos > q_pos) || win_mask || win2d_mask;
                float ds_ij = 0.0f;
                if (!masked) {
                    float u = s_s[warp_id][lane][c] * scale;
                    float t_cap = (softcap > 0.0f) ? tanhf(u / softcap) : 0.0f;
                    float sc_eff = (softcap > 0.0f) ? (t_cap * softcap) : u;
                    float p_ij = __expf(sc_eff - lse_row);
                    float cap_d = (softcap > 0.0f) ? (1.0f - t_cap * t_cap) : 1.0f;
                    ds_ij = p_ij * (s_dp[warp_id][lane][c] - D_row) * cap_d * scale;
                }
                s_ds[warp_id][lane][c] = __float2half(ds_ij);
            }
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_ds;
        wmma::load_matrix_sync(frag_ds, &s_ds[warp_id][0][0], SMEM_PAD_16);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM / 16; d++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_k_row;
            wmma::load_matrix_sync(frag_k_row, &s_k[0][d * 16], HEAD_PAD);
            wmma::mma_sync(frag_dq[d], frag_ds, frag_k_row, frag_dq[d]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int d = 0; d < HEAD_DIM / 16; d++) {
        /* Fixed stride: SMEM_PAD_16 (24) matching s_s[2][16][SMEM_PAD_16] */
        wmma::store_matrix_sync(&s_s[warp_id][0][0], frag_dq[d], SMEM_PAD_16, wmma::mem_row_major);
        __syncwarp();
        if (lane < 16) {
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                s_dq_h[warp_id][lane][d * 16 + c] = __float2half(s_s[warp_id][lane][c]);
            }
        }
        __syncwarp();
    }

    if (lane < 16 && (q_base + lane) < Seq) {
        __half *dq_row = b_dq + (size_t)(q_base + lane) * q_row_stride;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d += 2) {
            float2 prev = __half22float2(*reinterpret_cast<const __half2*>(&dq_row[d]));
            float2 addv = __half22float2(*reinterpret_cast<const __half2*>(&s_dq_h[warp_id][lane][d]));
            *reinterpret_cast<__half2*>(&dq_row[d]) = __floats2half2_rn(prev.x + addv.x, prev.y + addv.y);
        }
    }
}

/* Pass 2 of GQA FlashAttention-2 Backward: KV-Centric Exact dK & dV with Cross-Group Reduction (Zero Atomics) */
template<int HEAD_DIM>
__global__ __launch_bounds__(64, 4)
void k_gqa_flash_attn_tc_bwd_dkv(const __half * __restrict__ Q_ptr,
                                 const __half * __restrict__ K_ptr,
                                 const __half * __restrict__ V_ptr,
                                 const __half * __restrict__ out,
                                 const __half * __restrict__ dout,
                                 const float * __restrict__ save_lse,
                                 __half * __restrict__ dK_ptr,
                                 __half * __restrict__ dV_ptr,
                                 int B, int Seq, int Q_H, int KV_H,
                                 int q_row_stride, int kv_row_stride,
                                 float scale, int causal, float softcap, int window,
                                 int win_2d, int grid_w) {
    constexpr int HEAD_PAD = HEAD_DIM + 8;
    int kv_h    = blockIdx.x % KV_H;
    int b       = blockIdx.x / KV_H;
    int kv_blk  = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int tid     = threadIdx.x;

    int group_g = Q_H / KV_H;
    int kv_base = kv_blk * 32 + warp_id * 16;
    int out_stride = Q_H * HEAD_DIM;

    __shared__ __half s_q[16][HEAD_PAD];
    __shared__ __half s_do[16][HEAD_PAD];
    __shared__ float  s_s[2][16][SMEM_PAD_16];
    __shared__ float  s_dp[2][16][SMEM_PAD_16];
    __shared__ __half s_pt[2][16][SMEM_PAD_16];
    __shared__ __half s_dst[2][16][SMEM_PAD_16];
    __shared__ float  s_lse[16];
    __shared__ float  s_D[16];

    const __half *b_k = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const __half *b_v = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    __half *b_dk      = dK_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    __half *b_dv      = dV_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;

    /* Reuse s_q (warp 0) and s_do (warp 1) to stage K_warp and V_warp into register WMMA fragments */
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_kt[HEAD_DIM / 16];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_vt[HEAD_DIM / 16];

    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        __half *dst_k = (warp_id == 0) ? &s_q[r][c] : &s_do[r][c];
        if (g_r < Seq) {
            *reinterpret_cast<__half2*>(dst_k) = *reinterpret_cast<const __half2*>(&b_k[(size_t)g_r * kv_row_stride + c]);
        } else {
            *reinterpret_cast<__half2*>(dst_k) = __float2half2_rn(0.f);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        const __half *src_k = (warp_id == 0) ? &s_q[0][ks * 16] : &s_do[0][ks * 16];
        wmma::load_matrix_sync(frag_kt[ks], src_k, HEAD_PAD);
    }
    __syncthreads();

    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        __half *dst_v = (warp_id == 0) ? &s_q[r][c] : &s_do[r][c];
        if (g_r < Seq) {
            *reinterpret_cast<__half2*>(dst_v) = *reinterpret_cast<const __half2*>(&b_v[(size_t)g_r * kv_row_stride + c]);
        } else {
            *reinterpret_cast<__half2*>(dst_v) = __float2half2_rn(0.f);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        const __half *src_v = (warp_id == 0) ? &s_q[0][ks * 16] : &s_do[0][ks * 16];
        wmma::load_matrix_sync(frag_vt[ks], src_v, HEAD_PAD);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dk[HEAD_DIM / 16];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dv[HEAD_DIM / 16];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM / 16; d++) {
        wmma::fill_fragment(frag_dk[d], 0.0f);
        wmma::fill_fragment(frag_dv[d], 0.0f);
    }

    for (int g_idx = 0; g_idx < group_g; g_idx++) {
        int q_h = kv_h * group_g + g_idx;
        const __half *b_q    = Q_ptr + (size_t)b * Seq * q_row_stride + q_h * HEAD_DIM;
        const __half *b_out  = out   + (size_t)b * Seq * out_stride   + q_h * HEAD_DIM;
        const __half *b_dout = dout  + (size_t)b * Seq * out_stride   + q_h * HEAD_DIM;

        for (int q_tile = 0; q_tile < Seq; q_tile += 16) {
            if (causal && (q_tile + 15) < (kv_blk * 32)) continue;

            for (int i = tid * 2; i < 16 * HEAD_DIM; i += 128) {
                int r = i / HEAD_DIM, c = i % HEAD_DIM;
                int g_r = q_tile + r;
                if (g_r < Seq) {
                    *reinterpret_cast<__half2*>(&s_q[r][c]) =
                        *reinterpret_cast<const __half2*>(&b_q[(size_t)g_r * q_row_stride + c]);
                    *reinterpret_cast<__half2*>(&s_do[r][c]) =
                        *reinterpret_cast<const __half2*>(&b_dout[(size_t)g_r * out_stride + c]);
                } else {
                    *reinterpret_cast<__half2*>(&s_q[r][c])  = __float2half2_rn(0.f);
                    *reinterpret_cast<__half2*>(&s_do[r][c]) = __float2half2_rn(0.f);
                }
            }
            if (tid < 16) {
                int g_r = q_tile + tid;
                if (g_r < Seq) {
                    s_lse[tid] = save_lse[(b * Q_H + q_h) * Seq + g_r];
                    const __half *o_p  = b_out  + (size_t)g_r * out_stride;
                    const __half *do_p = b_dout + (size_t)g_r * out_stride;
                    float sum_d = 0.0f;
                    for (int d = 0; d < HEAD_DIM; d++) sum_d += __half2float(o_p[d]) * __half2float(do_p[d]);
                    s_D[tid] = sum_d;
                } else {
                    s_lse[tid] = 0.0f;
                    s_D[tid]   = 0.0f;
                }
            }
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s, frag_dp;
            wmma::fill_fragment(frag_s, 0.0f);
            wmma::fill_fragment(frag_dp, 0.0f);
            #pragma unroll
            for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fq, fdo;
                wmma::load_matrix_sync(fq,  &s_q[0][ks * 16],  HEAD_PAD);
                wmma::load_matrix_sync(fdo, &s_do[0][ks * 16], HEAD_PAD);
                wmma::mma_sync(frag_s,  fq,  frag_kt[ks], frag_s);
                wmma::mma_sync(frag_dp, fdo, frag_vt[ks], frag_dp);
            }
            wmma::store_matrix_sync(&s_s[warp_id][0][0],  frag_s,  SMEM_PAD_16, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_dp[warp_id][0][0], frag_dp, SMEM_PAD_16, wmma::mem_row_major);
            __syncwarp();

            if (lane < 16) {
                int k_pos = kv_base + lane;
                #pragma unroll
                for (int r = 0; r < 16; r++) {
                    int q_pos = q_tile + r;
                    int win_mask = (window > 0) ? (causal ? ((q_pos - k_pos) >= window) : (abs(q_pos - k_pos) >= window)) : 0;
                    int win2d_mask = (win_2d > 0 && grid_w > 0)
                        ? (((q_pos / grid_w) / win_2d != (k_pos / grid_w) / win_2d) ||
                           ((q_pos % grid_w) / win_2d != (k_pos % grid_w) / win_2d))
                        : 0;
                    int masked = (q_pos >= Seq) || (k_pos >= Seq) || (causal && k_pos > q_pos) || win_mask || win2d_mask;
                    float p_rc = 0.0f, ds_rc = 0.0f;
                    if (!masked) {
                        float u = s_s[warp_id][r][lane] * scale;
                        float t_cap = (softcap > 0.0f) ? tanhf(u / softcap) : 0.0f;
                        float sc_eff = (softcap > 0.0f) ? (t_cap * softcap) : u;
                        p_rc = __expf(sc_eff - s_lse[r]);
                        float cap_d = (softcap > 0.0f) ? (1.0f - t_cap * t_cap) : 1.0f;
                        ds_rc = p_rc * (s_dp[warp_id][r][lane] - s_D[r]) * cap_d * scale;
                    }
                    /* Store transposed [16_kv, 16_q] in row-major SMEM */
                    s_pt[warp_id][lane][r]  = __float2half(p_rc);
                    s_dst[warp_id][lane][r] = __float2half(ds_rc);
                }
            }
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_pt, frag_dst;
            wmma::load_matrix_sync(frag_pt,  &s_pt[warp_id][0][0],  SMEM_PAD_16);
            wmma::load_matrix_sync(frag_dst, &s_dst[warp_id][0][0], SMEM_PAD_16);
            #pragma unroll
            for (int d = 0; d < HEAD_DIM / 16; d++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fq_row, fdo_row;
                wmma::load_matrix_sync(fq_row,  &s_q[0][d * 16],  HEAD_PAD);
                wmma::load_matrix_sync(fdo_row, &s_do[0][d * 16], HEAD_PAD);
                wmma::mma_sync(frag_dk[d], frag_dst, fq_row,  frag_dk[d]);
                wmma::mma_sync(frag_dv[d], frag_pt,  fdo_row, frag_dv[d]);
            }
            __syncthreads();
        }
    }

    int k_pos = kv_base + lane;
    #pragma unroll
    for (int d = 0; d < HEAD_DIM / 16; d++) {
        wmma::store_matrix_sync(&s_s[warp_id][0][0],  frag_dk[d], SMEM_PAD_16, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_dp[warp_id][0][0], frag_dv[d], SMEM_PAD_16, wmma::mem_row_major);
        __syncwarp();
        if (lane < 16 && k_pos < Seq) {
            __half *dk_row = b_dk + (size_t)k_pos * kv_row_stride + d * 16;
            __half *dv_row = b_dv + (size_t)k_pos * kv_row_stride + d * 16;
            #pragma unroll
            for (int c = 0; c < 16; c += 2) {
                float2 pk = __half22float2(*reinterpret_cast<const __half2*>(&dk_row[c]));
                float2 pv = __half22float2(*reinterpret_cast<const __half2*>(&dv_row[c]));
                *reinterpret_cast<__half2*>(&dk_row[c]) =
                    __floats2half2_rn(pk.x + s_s[warp_id][lane][c],  pk.y + s_s[warp_id][lane][c + 1]);
                *reinterpret_cast<__half2*>(&dv_row[c]) =
                    __floats2half2_rn(pv.x + s_dp[warp_id][lane][c], pv.y + s_dp[warp_id][lane][c + 1]);
            }
        }
        __syncwarp();
    }
}

/* =========================================================================
   Stateful KV-Cache Autoregressive Prefill & Decode Kernels (v6.0.0)
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_kvcache_write_h(const __half * __restrict__ K_src,
                       const __half * __restrict__ V_src,
                       __half * __restrict__ K_cache,
                       __half * __restrict__ V_cache,
                       const int32_t * __restrict__ d_base_pos,
                       const int32_t * __restrict__ d_dyn_clen,
                       int B, int chunk_len, int seq_cap, int max_seq_len,
                       int KV_H, int hd, int kv_row_stride) {
    int total_h2 = B * chunk_len * KV_H * (hd / 2);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_h2) return;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    int base_pos = *d_base_pos;
    int hd2 = hd / 2;
    int d2 = idx % hd2, rem = idx / hd2;
    int kv_h = rem % KV_H; rem /= KV_H;
    int s = rem % chunk_len;
    int b = rem / chunk_len;
    if (s >= act_clen) return;
    int dst_pos = base_pos + s;
    if (dst_pos < 0 || dst_pos >= max_seq_len) return;

    size_t src_off = ((size_t)b * seq_cap + s) * kv_row_stride + kv_h * hd + d2 * 2;
    size_t dst_off = (((size_t)b * max_seq_len + dst_pos) * KV_H + kv_h) * hd + d2 * 2;
    *reinterpret_cast<__half2*>(K_cache + dst_off) = *reinterpret_cast<const __half2*>(K_src + src_off);
    *reinterpret_cast<__half2*>(V_cache + dst_off) = *reinterpret_cast<const __half2*>(V_src + src_off);
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_kvcache_attn_fwd_h(const __half * __restrict__ Q_ptr,
                              const __half * __restrict__ K_cache,
                              const __half * __restrict__ V_cache,
                              __half * __restrict__ Out_ptr,
                              const int32_t * __restrict__ d_base_pos,
                              int B, int chunk_len, int seq_cap, int max_seq_len,
                              int Q_H, int KV_H, int q_row_stride,
                              float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = blockIdx.y;
    if (b >= B || s >= chunk_len) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + chunk_len - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * seq_cap + s) * q_row_stride + q_h * HEAD_DIM);
    float2 rq[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        float2 qv = __half22float2(__ldg(&q2[lane * H2_PER_LANE + u]));
        rq[u] = make_float2(qv.x * scale, qv.y * scale);
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float2 acc[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) acc[u] = make_float2(0.0f, 0.0f);

    for (int t = min_k + wid; t <= max_k; t += NUM_WARPS) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        const __half2 *k2 = reinterpret_cast<const __half2*>(
            K_cache + (((size_t)b * max_seq_len + t) * KV_H + kv_h) * HEAD_DIM);
        const __half2 *v2 = reinterpret_cast<const __half2*>(
            V_cache + (((size_t)b * max_seq_len + t) * KV_H + kv_h) * HEAD_DIM);
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            float2 kv = __half22float2(__ldg(&k2[lane * H2_PER_LANE + u]));
            dot = fmaf(rq[u].x, kv.x, dot);
            dot = fmaf(rq[u].y, kv.y, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            float2 vv = __half22float2(__ldg(&v2[lane * H2_PER_LANE + u]));
            acc[u].x = fmaf(p, vv.x, acc[u].x * alpha);
            acc[u].y = fmaf(p, vv.y, acc[u].y * alpha);
        }
    }

    __shared__ float  s_m[NUM_WARPS];
    __shared__ float  s_l[NUM_WARPS];
    __shared__ float2 s_acc[NUM_WARPS][HEAD_DIM / 2];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        s_acc[wid][lane * H2_PER_LANE + u] = acc[u];
    }
    __syncthreads();

    if (wid == 0) {
        float m_glob = -1e30f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);
        }
        float w_scale[NUM_WARPS];
        float l_glob = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_glob) : 0.0f;
            l_glob += s_l[w] * w_scale[w];
        }
        float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        __half2 *out2 = reinterpret_cast<__half2*>(
            Out_ptr + ((size_t)b * seq_cap + s) * (Q_H * HEAD_DIM) + q_h * HEAD_DIM);
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int idx2 = lane * H2_PER_LANE + u;
            float2 tot = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; w++) {
                float ws = w_scale[w];
                tot.x = fmaf(s_acc[w][idx2].x, ws, tot.x);
                tot.y = fmaf(s_acc[w][idx2].y, ws, tot.y);
            }
            out2[idx2] = __floats2half2_rn(tot.x * inv_l, tot.y * inv_l);
        }
    }
}

__global__ void k_kvcache_record_and_advance(int32_t * __restrict__ d_pos, int max_seq_len, int B,
                                             const int32_t * __restrict__ d_step_tok,
                                             int32_t * __restrict__ d_history) {
    int pos = *d_pos;
    if (d_step_tok && d_history && pos >= 0 && pos < max_seq_len) {
        for (int b = threadIdx.x; b < B; b += blockDim.x) {
            d_history[(size_t)b * max_seq_len + pos] = d_step_tok[b];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (pos < max_seq_len) *d_pos = pos + 1;
    }
}

/* Quantized KV-Cache Write & Decode Kernels: INT8 Symmetric & INT4 Group-32 (v7.1.0) */
template<int HEAD_DIM>
__global__ __launch_bounds__(256, 4)
void k_kvcache_write_q8(const __half * __restrict__ K_src,
                        const __half * __restrict__ V_src,
                        int8_t * __restrict__ K_q8,
                        int8_t * __restrict__ V_q8,
                        __half * __restrict__ K_sc,
                        __half * __restrict__ V_sc,
                        const int32_t * __restrict__ d_base_pos,
                        const int32_t * __restrict__ d_dyn_clen,
                        int B, int chunk_len, int seq_cap, int max_seq_len,
                        int KV_H, int kv_row_stride) {
    constexpr int E = HEAD_DIM / 32;
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int head_idx = blockIdx.x * 8 + warp_id;
    int total_h  = B * chunk_len * KV_H;
    if (head_idx >= total_h) return;

    int kv_h = head_idx % KV_H;
    int rem  = head_idx / KV_H;
    int s    = rem % chunk_len;
    int b    = rem / chunk_len;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (s >= act_clen) return;
    int dst_pos = (*d_base_pos) + s;
    if (dst_pos < 0 || dst_pos >= max_seq_len) return;

    size_t src_base = ((size_t)b * seq_cap + s) * kv_row_stride + (size_t)kv_h * HEAD_DIM;
    size_t dst_head = ((size_t)b * max_seq_len + dst_pos) * KV_H + kv_h;
    size_t dst_base = dst_head * HEAD_DIM;

    float k_vals[E], v_vals[E];
    float k_max = 0.0f, v_max = 0.0f;
    #pragma unroll
    for (int u = 0; u < E; u++) {
        k_vals[u] = __half2float(__ldg(&K_src[src_base + lane * E + u]));
        v_vals[u] = __half2float(__ldg(&V_src[src_base + lane * E + u]));
        k_max = fmaxf(k_max, fabsf(k_vals[u]));
        v_max = fmaxf(v_max, fabsf(v_vals[u]));
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        k_max = fmaxf(k_max, __shfl_xor_sync(0xffffffffu, k_max, m));
        v_max = fmaxf(v_max, __shfl_xor_sync(0xffffffffu, v_max, m));
    }
    __half hk_sc = __float2half((k_max > 0.0f) ? (k_max / 127.0f) : 0.0f);
    __half hv_sc = __float2half((v_max > 0.0f) ? (v_max / 127.0f) : 0.0f);
    float fk_sc = __half2float(hk_sc), fv_sc = __half2float(hv_sc);
    float fk_inv = (fk_sc > 0.0f) ? (1.0f / fk_sc) : 0.0f;
    float fv_inv = (fv_sc > 0.0f) ? (1.0f / fv_sc) : 0.0f;
    if (lane == 0) {
        K_sc[dst_head] = hk_sc;
        V_sc[dst_head] = hv_sc;
    }
    #pragma unroll
    for (int u = 0; u < E; u++) {
        int qk = __float2int_rn(k_vals[u] * fk_inv);
        if (qk < -127) qk = -127;
        if (qk >  127) qk =  127;
        int qv = __float2int_rn(v_vals[u] * fv_inv);
        if (qv < -127) qv = -127;
        if (qv >  127) qv =  127;
        K_q8[dst_base + lane * E + u] = (int8_t)qk;
        V_q8[dst_base + lane * E + u] = (int8_t)qv;
    }
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_kvcache_attn_fwd_q8(const __half * __restrict__ Q_ptr,
                               const int8_t * __restrict__ K_q8,
                               const int8_t * __restrict__ V_q8,
                               const __half * __restrict__ K_sc,
                               const __half * __restrict__ V_sc,
                               __half * __restrict__ Out_ptr,
                               const int32_t * __restrict__ d_base_pos,
                               int B, int chunk_len, int seq_cap, int max_seq_len,
                               int Q_H, int KV_H, int q_row_stride,
                               float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = blockIdx.y;
    if (b >= B || s >= chunk_len) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + chunk_len - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * seq_cap + s) * q_row_stride + q_h * HEAD_DIM);
    float2 rq[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        float2 qv = __half22float2(__ldg(&q2[lane * H2_PER_LANE + u]));
        rq[u] = make_float2(qv.x * scale, qv.y * scale);
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float2 acc[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) acc[u] = make_float2(0.0f, 0.0f);

    for (int t = min_k + wid; t <= max_k; t += NUM_WARPS) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        size_t head_off = ((size_t)b * max_seq_len + t) * KV_H + kv_h;
        float ks = __half2float(__ldg(&K_sc[head_off]));
        float vs = __half2float(__ldg(&V_sc[head_off]));
        const int8_t *kq = K_q8 + head_off * HEAD_DIM;
        const int8_t *vq = V_q8 + head_off * HEAD_DIM;

        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int c0 = (lane * H2_PER_LANE + u) * 2;
            float kx = (float)__ldg(&kq[c0 + 0]) * ks;
            float ky = (float)__ldg(&kq[c0 + 1]) * ks;
            dot = fmaf(rq[u].x, kx, dot);
            dot = fmaf(rq[u].y, ky, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int c0 = (lane * H2_PER_LANE + u) * 2;
            float vx = (float)__ldg(&vq[c0 + 0]) * vs;
            float vy = (float)__ldg(&vq[c0 + 1]) * vs;
            acc[u].x = fmaf(p, vx, acc[u].x * alpha);
            acc[u].y = fmaf(p, vy, acc[u].y * alpha);
        }
    }

    __shared__ float  s_m[NUM_WARPS];
    __shared__ float  s_l[NUM_WARPS];
    __shared__ float2 s_acc[NUM_WARPS][HEAD_DIM / 2];
    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) s_acc[wid][lane * H2_PER_LANE + u] = acc[u];
    __syncthreads();

    if (wid == 0) {
        float mg = -1e30f;
        for (int w = 0; w < NUM_WARPS; w++) if (s_l[w] > 0.0f && s_m[w] > mg) mg = s_m[w];
        float lg = 0.0f;
        float w_fac[NUM_WARPS];
        for (int w = 0; w < NUM_WARPS; w++) {
            w_fac[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            lg += s_l[w] * w_fac[w];
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        __half2 *out2 = reinterpret_cast<__half2*>(
            Out_ptr + ((size_t)b * seq_cap + s) * (Q_H * HEAD_DIM) + q_h * HEAD_DIM);
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int idx = lane * H2_PER_LANE + u;
            float2 tot = make_float2(0.0f, 0.0f);
            for (int w = 0; w < NUM_WARPS; w++) {
                float2 sa = s_acc[w][idx];
                tot.x = fmaf(sa.x, w_fac[w], tot.x);
                tot.y = fmaf(sa.y, w_fac[w], tot.y);
            }
            out2[idx] = __floats2half2_rn(tot.x * inv_l, tot.y * inv_l);
        }
    }
}

template<int HEAD_DIM>
__global__ __launch_bounds__(256, 4)
void k_kvcache_write_q4(const __half * __restrict__ K_src,
                        const __half * __restrict__ V_src,
                        uint8_t * __restrict__ K_q4,
                        uint8_t * __restrict__ V_q4,
                        __half * __restrict__ K_sc,
                        __half * __restrict__ V_sc,
                        __half * __restrict__ K_zp,
                        __half * __restrict__ V_zp,
                        __half2 * __restrict__ K_ex_val,
                        uint8_t * __restrict__ K_ex_idx,
                        const int32_t * __restrict__ d_base_pos,
                        const int32_t * __restrict__ d_dyn_clen,
                        int B, int chunk_len, int seq_cap, int max_seq_len,
                        int KV_H, int kv_row_stride) {
    constexpr int NG = HEAD_DIM / 32;
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int head_idx = blockIdx.x * 8 + warp_id;
    int total_h  = B * chunk_len * KV_H;
    if (head_idx >= total_h) return;

    int kv_h = head_idx % KV_H;
    int rem  = head_idx / KV_H;
    int s    = rem % chunk_len;
    int b    = rem / chunk_len;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (s >= act_clen) return;
    int dst_pos = (*d_base_pos) + s;
    if (dst_pos < 0 || dst_pos >= max_seq_len) return;

    size_t src_base = ((size_t)b * seq_cap + s) * kv_row_stride + (size_t)kv_h * HEAD_DIM;
    size_t dst_head = ((size_t)b * max_seq_len + dst_pos) * KV_H + kv_h;
    size_t dst_qoff = dst_head * (HEAD_DIM / 2);
    size_t dst_goff = dst_head * NG;
    int pair_id = lane >> 1;

    #pragma unroll
    for (int g = 0; g < NG; g++) {
        float kv = __half2float(__ldg(&K_src[src_base + g * 32 + lane]));
        float vv = __half2float(__ldg(&V_src[src_base + g * 32 + lane]));

        /* Preserve top-2 largest-magnitude RoPE half2 pairs in FP16 to protect K-cache from QKNorm outliers */
        float kv_partner = __shfl_xor_sync(0xffffffffu, kv, 1);
        float pmag = fmaxf(fabsf(kv), fabsf(kv_partner));
        float best_m1 = pmag;
        int   best_p1 = pair_id;
        #pragma unroll
        for (int m = 16; m >= 2; m >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, best_m1, m);
            int   op = __shfl_xor_sync(0xffffffffu, best_p1, m);
            if (om > best_m1 || (om == best_m1 && op < best_p1)) {
                best_m1 = om;
                best_p1 = op;
            }
        }
        float best_m2 = (pair_id == best_p1) ? -1.0f : pmag;
        int   best_p2 = (pair_id == best_p1) ? 16    : pair_id;
        #pragma unroll
        for (int m = 16; m >= 2; m >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, best_m2, m);
            int   op = __shfl_xor_sync(0xffffffffu, best_p2, m);
            if (om > best_m2 || (om == best_m2 && op < best_p2)) {
                best_m2 = om;
                best_p2 = op;
            }
        }
        if (lane == 0) {
            const __half2 *k_src_h2 = reinterpret_cast<const __half2*>(K_src + src_base + g * 32);
            K_ex_idx[dst_goff + g] = (uint8_t)((best_p1 & 0xF) | ((best_p2 & 0xF) << 4));
            K_ex_val[(dst_goff + g) * 2 + 0] = __ldg(&k_src_h2[best_p1]);
            K_ex_val[(dst_goff + g) * 2 + 1] = __ldg(&k_src_h2[best_p2]);
        }

        int is_ex = (pair_id == best_p1 || pair_id == best_p2);
        float kmin = is_ex ?  1e30f : kv;
        float kmax = is_ex ? -1e30f : kv;
        float vmin = vv, vmax = vv;
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            kmin = fminf(kmin, __shfl_xor_sync(0xffffffffu, kmin, m));
            kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, m));
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, m));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, m));
        }
        __half hk_sc = __float2half((kmax > kmin) ? ((kmax - kmin) / 15.0f) : 0.0f);
        __half hk_zp = __float2half(kmin);
        __half hv_sc = __float2half((vmax > vmin) ? ((vmax - vmin) / 15.0f) : 0.0f);
        __half hv_zp = __float2half(vmin);
        float fks = __half2float(hk_sc), fkz = __half2float(hk_zp);
        float fvs = __half2float(hv_sc), fvz = __half2float(hv_zp);
        if (lane == 0) {
            K_sc[dst_goff + g] = hk_sc; K_zp[dst_goff + g] = hk_zp;
            V_sc[dst_goff + g] = hv_sc; V_zp[dst_goff + g] = hv_zp;
        }
        int qk = (!is_ex && fks > 0.0f) ? __float2int_rn((kv - fkz) / fks) : 0;
        int qv = (fvs > 0.0f) ? __float2int_rn((vv - fvz) / fvs) : 0;
        if (qk < 0) qk = 0;
        if (qk > 15) qk = 15;
        if (qv < 0) qv = 0;
        if (qv > 15) qv = 15;
        int qk_odd = __shfl_down_sync(0xffffffffu, qk, 1);
        int qv_odd = __shfl_down_sync(0xffffffffu, qv, 1);
        if ((lane & 1) == 0) {
            K_q4[dst_qoff + g * 16 + (lane >> 1)] = (uint8_t)((qk & 0xF) | ((qk_odd & 0xF) << 4));
            V_q4[dst_qoff + g * 16 + (lane >> 1)] = (uint8_t)((qv & 0xF) | ((qv_odd & 0xF) << 4));
        }
    }
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_kvcache_attn_fwd_q4(const __half * __restrict__ Q_ptr,
                               const uint8_t * __restrict__ K_q4,
                               const uint8_t * __restrict__ V_q4,
                               const __half * __restrict__ K_sc,
                               const __half * __restrict__ V_sc,
                               const __half * __restrict__ K_zp,
                               const __half * __restrict__ V_zp,
                               const __half2 * __restrict__ K_ex_val,
                               const uint8_t * __restrict__ K_ex_idx,
                               __half * __restrict__ Out_ptr,
                               const int32_t * __restrict__ d_base_pos,
                               int B, int chunk_len, int seq_cap, int max_seq_len,
                               int Q_H, int KV_H, int q_row_stride,
                               float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    constexpr int NG = HEAD_DIM / 32;
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = blockIdx.y;
    if (b >= B || s >= chunk_len) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);
    int g_lane = (lane * H2_PER_LANE * 2) >> 5;

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + chunk_len - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * seq_cap + s) * q_row_stride + q_h * HEAD_DIM);
    float2 rq[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        float2 qv = __half22float2(__ldg(&q2[lane * H2_PER_LANE + u]));
        rq[u] = make_float2(qv.x * scale, qv.y * scale);
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float2 acc[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) acc[u] = make_float2(0.0f, 0.0f);

    for (int t = min_k + wid; t <= max_k; t += NUM_WARPS) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        size_t head_off = ((size_t)b * max_seq_len + t) * KV_H + kv_h;
        size_t goff = head_off * NG + g_lane;
        float ks = __half2float(__ldg(&K_sc[goff]));
        float kz = __half2float(__ldg(&K_zp[goff]));
        float vs = __half2float(__ldg(&V_sc[goff]));
        float vz = __half2float(__ldg(&V_zp[goff]));
        uint8_t p12 = __ldg(&K_ex_idx[goff]);
        int p1 = (int)(p12 & 0xFu);
        int p2 = (int)((p12 >> 4) & 0xFu);
        float2 ex0 = __half22float2(__ldg(&K_ex_val[goff * 2 + 0]));
        float2 ex1 = __half22float2(__ldg(&K_ex_val[goff * 2 + 1]));
        const uint8_t *kq = K_q4 + head_off * (HEAD_DIM / 2);
        const uint8_t *vq = V_q4 + head_off * (HEAD_DIM / 2);

        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int idx = lane * H2_PER_LANE + u;
            int p_in_g = idx & 15;
            uint8_t pk = __ldg(&kq[idx]);
            float kx = fmaf((float)(pk & 0xFu), ks, kz);
            float ky = fmaf((float)((pk >> 4) & 0xFu), ks, kz);
            if (p_in_g == p1)      { kx = ex0.x; ky = ex0.y; }
            else if (p_in_g == p2) { kx = ex1.x; ky = ex1.y; }
            dot = fmaf(rq[u].x, kx, dot);
            dot = fmaf(rq[u].y, ky, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            uint8_t pv = __ldg(&vq[lane * H2_PER_LANE + u]);
            float vx = fmaf((float)(pv & 0xFu), vs, vz);
            float vy = fmaf((float)((pv >> 4) & 0xFu), vs, vz);
            acc[u].x = fmaf(p, vx, acc[u].x * alpha);
            acc[u].y = fmaf(p, vy, acc[u].y * alpha);
        }
    }

    __shared__ float  s_m[NUM_WARPS];
    __shared__ float  s_l[NUM_WARPS];
    __shared__ float2 s_acc[NUM_WARPS][HEAD_DIM / 2];
    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) s_acc[wid][lane * H2_PER_LANE + u] = acc[u];
    __syncthreads();

    if (wid == 0) {
        float mg = -1e30f;
        for (int w = 0; w < NUM_WARPS; w++) if (s_l[w] > 0.0f && s_m[w] > mg) mg = s_m[w];
        float lg = 0.0f;
        float w_fac[NUM_WARPS];
        for (int w = 0; w < NUM_WARPS; w++) {
            w_fac[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            lg += s_l[w] * w_fac[w];
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        __half2 *out2 = reinterpret_cast<__half2*>(
            Out_ptr + ((size_t)b * seq_cap + s) * (Q_H * HEAD_DIM) + q_h * HEAD_DIM);
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int idx = lane * H2_PER_LANE + u;
            float2 tot = make_float2(0.0f, 0.0f);
            for (int w = 0; w < NUM_WARPS; w++) {
                float2 sa = s_acc[w][idx];
                tot.x = fmaf(sa.x, w_fac[w], tot.x);
                tot.y = fmaf(sa.y, w_fac[w], tot.y);
            }
            out2[idx] = __floats2half2_rn(tot.x * inv_l, tot.y * inv_l);
        }
    }
}

/* CUDA-Graph-Safe Split-KV Flash-Decoding Kernels (v9.0.0) */
#define TKM_SPLITKV_MAX_SPLITS 16
#define TKM_SPLITKV_MIN_CHUNK  128

__device__ __forceinline__ int splitkv_active_count(int kv_len, int num_splits) {
    if (num_splits <= 1 || kv_len <= TKM_SPLITKV_MIN_CHUNK) return 1;
    int s = (kv_len + (TKM_SPLITKV_MIN_CHUNK - 1)) / TKM_SPLITKV_MIN_CHUNK;
    return (s < num_splits) ? s : num_splits;
}

template<int HEAD_DIM, int NUM_WARPS>
__device__ __forceinline__ void splitkv_finalize_cta(
    float m_w, float l_w, const float2 acc[HEAD_DIM / 64],
    __half * __restrict__ Out_ptr, float2 * __restrict__ d_splitkv_ml, float * __restrict__ d_splitkv_acc,
    int b, int s, int q_h, int seq_cap, int Q_H, int num_splits, int act_splits, int split_id) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    __shared__ float  s_m[NUM_WARPS];
    __shared__ float  s_l[NUM_WARPS];
    __shared__ float2 s_acc[NUM_WARPS][HEAD_DIM / 2];

    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) s_acc[wid][lane * H2_PER_LANE + u] = acc[u];
    __syncthreads();

    if (wid == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            if (s_l[w] > 0.0f && s_m[w] > mg) mg = s_m[w];
        }
        float lg = 0.0f;
        float w_fac[NUM_WARPS];
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            w_fac[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            lg += s_l[w] * w_fac[w];
        }
        size_t ml_base = (((size_t)s * (size_t)gridDim.x + (size_t)blockIdx.x) * (size_t)num_splits);
        if (act_splits == 1) {
            float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            __half2 *out2 = reinterpret_cast<__half2*>(
                Out_ptr + ((size_t)b * seq_cap + s) * (Q_H * HEAD_DIM) + q_h * HEAD_DIM);
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                int idx = lane * H2_PER_LANE + u;
                float2 tot = make_float2(0.0f, 0.0f);
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; w++) {
                    float2 sa = s_acc[w][idx];
                    tot.x = fmaf(sa.x, w_fac[w], tot.x);
                    tot.y = fmaf(sa.y, w_fac[w], tot.y);
                }
                out2[idx] = __floats2half2_rn(tot.x * inv_l, tot.y * inv_l);
            }
            if (lane == 0) d_splitkv_ml[ml_base] = make_float2(0.0f, -1.0f);
        } else {
            if (lane == 0) d_splitkv_ml[ml_base + split_id] = make_float2(mg, lg);
            float2 *acc_dst = reinterpret_cast<float2*>(
                d_splitkv_acc + (ml_base + (size_t)split_id) * (size_t)HEAD_DIM);
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                int idx = lane * H2_PER_LANE + u;
                float2 tot = make_float2(0.0f, 0.0f);
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; w++) {
                    float2 sa = s_acc[w][idx];
                    tot.x = fmaf(sa.x, w_fac[w], tot.x);
                    tot.y = fmaf(sa.y, w_fac[w], tot.y);
                }
                acc_dst[idx] = tot;
            }
        }
    }
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_splitkv_part_h(const __half * __restrict__ Q_ptr,
                          const __half * __restrict__ K_cache,
                          const __half * __restrict__ V_cache,
                          __half * __restrict__ Out_ptr,
                          float2 * __restrict__ d_splitkv_ml,
                          float * __restrict__ d_splitkv_acc,
                          const int32_t * __restrict__ d_base_pos,
                          const int32_t * __restrict__ d_dyn_clen,
                          int B, int chunk_len, int seq_cap, int max_seq_len,
                          int Q_H, int KV_H, int q_row_stride,
                          float scale, int causal, float softcap, int window, int num_splits) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h = blockIdx.x % Q_H;
    int b   = blockIdx.x / Q_H;
    int s   = blockIdx.y;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (b >= B || s >= act_clen) return;

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + act_clen - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    int kv_len = (max_k >= min_k) ? (max_k - min_k + 1) : 0;
    int act_splits = splitkv_active_count(kv_len, num_splits);
    int split_id = blockIdx.z;
    if (split_id >= act_splits) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);
    int t0 = min_k, t1 = max_k;
    if (act_splits > 1) {
        int csz = (kv_len + act_splits - 1) / act_splits;
        t0 = min_k + split_id * csz;
        t1 = t0 + csz - 1;
        if (t1 > max_k) t1 = max_k;
    }

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * seq_cap + s) * q_row_stride + q_h * HEAD_DIM);
    float2 rq[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        float2 qv = __half22float2(__ldg(&q2[lane * H2_PER_LANE + u]));
        rq[u] = make_float2(qv.x * scale, qv.y * scale);
    }

    float m_w = -1e30f, l_w = 0.0f;
    float2 acc[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) acc[u] = make_float2(0.0f, 0.0f);

    for (int t = t0 + wid; t <= t1; t += NUM_WARPS) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        const __half2 *k2 = reinterpret_cast<const __half2*>(
            K_cache + (((size_t)b * max_seq_len + t) * KV_H + kv_h) * HEAD_DIM);
        const __half2 *v2 = reinterpret_cast<const __half2*>(
            V_cache + (((size_t)b * max_seq_len + t) * KV_H + kv_h) * HEAD_DIM);
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            float2 kv = __half22float2(__ldg(&k2[lane * H2_PER_LANE + u]));
            dot = fmaf(rq[u].x, kv.x, dot);
            dot = fmaf(rq[u].y, kv.y, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;
        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            float2 vv = __half22float2(__ldg(&v2[lane * H2_PER_LANE + u]));
            acc[u].x = fmaf(p, vv.x, acc[u].x * alpha);
            acc[u].y = fmaf(p, vv.y, acc[u].y * alpha);
        }
    }
    splitkv_finalize_cta<HEAD_DIM, NUM_WARPS>(
        m_w, l_w, acc, Out_ptr, d_splitkv_ml, d_splitkv_acc,
        b, s, q_h, seq_cap, Q_H, num_splits, act_splits, split_id);
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_splitkv_part_q8(const __half * __restrict__ Q_ptr,
                           const int8_t * __restrict__ K_q8,
                           const int8_t * __restrict__ V_q8,
                           const __half * __restrict__ K_sc,
                           const __half * __restrict__ V_sc,
                           __half * __restrict__ Out_ptr,
                           float2 * __restrict__ d_splitkv_ml,
                           float * __restrict__ d_splitkv_acc,
                           const int32_t * __restrict__ d_base_pos,
                           const int32_t * __restrict__ d_dyn_clen,
                           int B, int chunk_len, int seq_cap, int max_seq_len,
                           int Q_H, int KV_H, int q_row_stride,
                           float scale, int causal, float softcap, int window, int num_splits) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h = blockIdx.x % Q_H;
    int b   = blockIdx.x / Q_H;
    int s   = blockIdx.y;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (b >= B || s >= act_clen) return;

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + act_clen - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    int kv_len = (max_k >= min_k) ? (max_k - min_k + 1) : 0;
    int act_splits = splitkv_active_count(kv_len, num_splits);
    int split_id = blockIdx.z;
    if (split_id >= act_splits) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);
    int t0 = min_k, t1 = max_k;
    if (act_splits > 1) {
        int csz = (kv_len + act_splits - 1) / act_splits;
        t0 = min_k + split_id * csz;
        t1 = t0 + csz - 1;
        if (t1 > max_k) t1 = max_k;
    }

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * seq_cap + s) * q_row_stride + q_h * HEAD_DIM);
    float2 rq[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        float2 qv = __half22float2(__ldg(&q2[lane * H2_PER_LANE + u]));
        rq[u] = make_float2(qv.x * scale, qv.y * scale);
    }

    float m_w = -1e30f, l_w = 0.0f;
    float2 acc[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) acc[u] = make_float2(0.0f, 0.0f);

    for (int t = t0 + wid; t <= t1; t += NUM_WARPS) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        size_t head_off = ((size_t)b * max_seq_len + t) * KV_H + kv_h;
        float ks = __half2float(__ldg(&K_sc[head_off]));
        float vs = __half2float(__ldg(&V_sc[head_off]));
        const int8_t *kq = K_q8 + head_off * HEAD_DIM;
        const int8_t *vq = V_q8 + head_off * HEAD_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int c0 = (lane * H2_PER_LANE + u) * 2;
            dot = fmaf(rq[u].x, (float)__ldg(&kq[c0 + 0]) * ks, dot);
            dot = fmaf(rq[u].y, (float)__ldg(&kq[c0 + 1]) * ks, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;
        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int c0 = (lane * H2_PER_LANE + u) * 2;
            float vx = (float)__ldg(&vq[c0 + 0]) * vs;
            float vy = (float)__ldg(&vq[c0 + 1]) * vs;
            acc[u].x = fmaf(p, vx, acc[u].x * alpha);
            acc[u].y = fmaf(p, vy, acc[u].y * alpha);
        }
    }
    splitkv_finalize_cta<HEAD_DIM, NUM_WARPS>(
        m_w, l_w, acc, Out_ptr, d_splitkv_ml, d_splitkv_acc,
        b, s, q_h, seq_cap, Q_H, num_splits, act_splits, split_id);
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_splitkv_part_q4(const __half * __restrict__ Q_ptr,
                           const uint8_t * __restrict__ K_q4,
                           const uint8_t * __restrict__ V_q4,
                           const __half * __restrict__ K_sc,
                           const __half * __restrict__ V_sc,
                           const __half * __restrict__ K_zp,
                           const __half * __restrict__ V_zp,
                           const __half2 * __restrict__ K_ex_val,
                           const uint8_t * __restrict__ K_ex_idx,
                           __half * __restrict__ Out_ptr,
                           float2 * __restrict__ d_splitkv_ml,
                           float * __restrict__ d_splitkv_acc,
                           const int32_t * __restrict__ d_base_pos,
                           const int32_t * __restrict__ d_dyn_clen,
                           int B, int chunk_len, int seq_cap, int max_seq_len,
                           int Q_H, int KV_H, int q_row_stride,
                           float scale, int causal, float softcap, int window, int num_splits) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    constexpr int NG = HEAD_DIM / 32;
    int q_h = blockIdx.x % Q_H;
    int b   = blockIdx.x / Q_H;
    int s   = blockIdx.y;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (b >= B || s >= act_clen) return;

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + act_clen - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    int kv_len = (max_k >= min_k) ? (max_k - min_k + 1) : 0;
    int act_splits = splitkv_active_count(kv_len, num_splits);
    int split_id = blockIdx.z;
    if (split_id >= act_splits) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);
    int g_lane = (lane * H2_PER_LANE * 2) >> 5;
    int t0 = min_k, t1 = max_k;
    if (act_splits > 1) {
        int csz = (kv_len + act_splits - 1) / act_splits;
        t0 = min_k + split_id * csz;
        t1 = t0 + csz - 1;
        if (t1 > max_k) t1 = max_k;
    }

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * seq_cap + s) * q_row_stride + q_h * HEAD_DIM);
    float2 rq[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        float2 qv = __half22float2(__ldg(&q2[lane * H2_PER_LANE + u]));
        rq[u] = make_float2(qv.x * scale, qv.y * scale);
    }

    float m_w = -1e30f, l_w = 0.0f;
    float2 acc[H2_PER_LANE];
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) acc[u] = make_float2(0.0f, 0.0f);

    for (int t = t0 + wid; t <= t1; t += NUM_WARPS) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        size_t head_off = ((size_t)b * max_seq_len + t) * KV_H + kv_h;
        size_t goff = head_off * NG + g_lane;
        float ks = __half2float(__ldg(&K_sc[goff]));
        float kz = __half2float(__ldg(&K_zp[goff]));
        float vs = __half2float(__ldg(&V_sc[goff]));
        float vz = __half2float(__ldg(&V_zp[goff]));
        uint8_t p12 = __ldg(&K_ex_idx[goff]);
        int p1 = (int)(p12 & 0xFu);
        int p2 = (int)((p12 >> 4) & 0xFu);
        float2 ex0 = __half22float2(__ldg(&K_ex_val[goff * 2 + 0]));
        float2 ex1 = __half22float2(__ldg(&K_ex_val[goff * 2 + 1]));
        const uint8_t *kq = K_q4 + head_off * (HEAD_DIM / 2);
        const uint8_t *vq = V_q4 + head_off * (HEAD_DIM / 2);

        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int idx = lane * H2_PER_LANE + u;
            int p_in_g = idx & 15;
            uint8_t pk = __ldg(&kq[idx]);
            float kx = fmaf((float)(pk & 0xFu), ks, kz);
            float ky = fmaf((float)((pk >> 4) & 0xFu), ks, kz);
            if (p_in_g == p1)      { kx = ex0.x; ky = ex0.y; }
            else if (p_in_g == p2) { kx = ex1.x; ky = ex1.y; }
            dot = fmaf(rq[u].x, kx, dot);
            dot = fmaf(rq[u].y, ky, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;
        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            uint8_t pv = __ldg(&vq[lane * H2_PER_LANE + u]);
            float vx = fmaf((float)(pv & 0xFu), vs, vz);
            float vy = fmaf((float)((pv >> 4) & 0xFu), vs, vz);
            acc[u].x = fmaf(p, vx, acc[u].x * alpha);
            acc[u].y = fmaf(p, vy, acc[u].y * alpha);
        }
    }
    splitkv_finalize_cta<HEAD_DIM, NUM_WARPS>(
        m_w, l_w, acc, Out_ptr, d_splitkv_ml, d_splitkv_acc,
        b, s, q_h, seq_cap, Q_H, num_splits, act_splits, split_id);
}

template<int HEAD_DIM>
__global__ __launch_bounds__(32, 4)
void k_gqa_splitkv_reduce_h(const float2 * __restrict__ d_splitkv_ml,
                            const float * __restrict__ d_splitkv_acc,
                            __half * __restrict__ Out_ptr,
                            const int32_t * __restrict__ d_base_pos,
                            const int32_t * __restrict__ d_dyn_clen,
                            int B, int chunk_len, int seq_cap, int max_seq_len,
                            int Q_H, int causal, int window, int num_splits) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h = blockIdx.x % Q_H;
    int b   = blockIdx.x / Q_H;
    int s   = blockIdx.y;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (b >= B || s >= act_clen) return;

    size_t ml_base = (((size_t)s * (size_t)gridDim.x + (size_t)blockIdx.x) * (size_t)num_splits);
    float2 ml0 = __ldg(&d_splitkv_ml[ml_base]);
    if (ml0.y < 0.0f) return;

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + act_clen - 1);
    if (max_k >= max_seq_len) max_k = max_seq_len - 1;
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    int kv_len = (max_k >= min_k) ? (max_k - min_k + 1) : 0;
    int act_splits = splitkv_active_count(kv_len, num_splits);
    if (act_splits <= 1) return;

    float2 ml[TKM_SPLITKV_MAX_SPLITS];
    float mg = -1e30f;
    for (int sp = 0; sp < act_splits; sp++) {
        ml[sp] = __ldg(&d_splitkv_ml[ml_base + sp]);
        if (ml[sp].y > 0.0f && ml[sp].x > mg) mg = ml[sp].x;
    }
    float lg = 0.0f;
    float wf[TKM_SPLITKV_MAX_SPLITS];
    for (int sp = 0; sp < act_splits; sp++) {
        wf[sp] = (ml[sp].y > 0.0f) ? expf(ml[sp].x - mg) : 0.0f;
        lg += ml[sp].y * wf[sp];
    }
    float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    int lane = threadIdx.x & 31;
    __half2 *out2 = reinterpret_cast<__half2*>(
        Out_ptr + ((size_t)b * seq_cap + s) * (Q_H * HEAD_DIM) + q_h * HEAD_DIM);
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) {
        int idx = lane * H2_PER_LANE + u;
        float2 tot = make_float2(0.0f, 0.0f);
        for (int sp = 0; sp < act_splits; sp++) {
            const float2 *src = reinterpret_cast<const float2*>(
                d_splitkv_acc + (ml_base + (size_t)sp) * (size_t)HEAD_DIM);
            float2 sa = __ldg(&src[idx]);
            tot.x = fmaf(sa.x, wf[sp], tot.x);
            tot.y = fmaf(sa.y, wf[sp], tot.y);
        }
        out2[idx] = __floats2half2_rn(tot.x * inv_l, tot.y * inv_l);
    }
}

__device__ __forceinline__ uint32_t sample_flt_to_ord(float x) {
    if (x == 0.0f) x = 0.0f;
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? (~b) : (b | 0x80000000u);
}

__device__ __forceinline__ float sample_ord_to_flt(uint32_t o) {
    uint32_t b = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : (~o);
    return __uint_as_float(b);
}

__device__ __forceinline__ float sample_cta_fsum_256(float v, float *s_red) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int m = 4; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, m);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    float res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int sample_cta_isum_256(int v, int32_t *s_red) {
    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    int tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0;
    if (wid == 0) {
        for (int m = 4; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, m);
        if (lane == 0) s_red[0] = tot;
    }
    __syncthreads();
    int res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int sample_find_nth_eq_256(const float *ws_b, int V, uint32_t target_ord,
                                                      uint32_t filter_ord, int filter_max_v, int need_eq,
                                                      int32_t *s_idx, int32_t *s_red) {
    if (need_eq <= 0) return -1;
    int running = 0;
    int result = V - 1;
    int tid = threadIdx.x;
    for (int base = 0; base < V; base += 256) {
        int v = base + tid;
        int match = 0;
        if (v < V && ws_b[v] > -3.0e38f) {
            uint32_t o = sample_flt_to_ord(ws_b[v]);
            int in_f = (o > filter_ord) || (o == filter_ord && v <= filter_max_v);
            if (in_f && o == target_ord) match = 1;
        }
        int csum = sample_cta_isum_256(match, s_red);
        if (running + csum >= need_eq) {
            s_idx[tid] = match;
            __syncthreads();
            if (tid == 0) {
                int acc = running;
                int picked = V - 1;
                for (int k = 0; k < 256; k++) {
                    acc += s_idx[k];
                    if (acc >= need_eq) { picked = base + k; break; }
                }
                s_red[0] = picked;
            }
            __syncthreads();
            result = s_red[0];
            __syncthreads();
            break;
        }
        running += csum;
    }
    return result;
}

__device__ __forceinline__ void sample_prepare_logits_256(float *ws_b, const TkmSampleCfg &cfg,
                                                          const int32_t *hist_ptr, int hist_len,
                                                          int V, int max_seq_len,
                                                          const uint32_t *d_bitmask, int mask_active,
                                                          float *s_val, int32_t *s_idx, int32_t *s_recent,
                                                          int32_t *s_i8,
                                                          float *out_gmin, float *out_gmax,
                                                          int32_t *out_gargmax, int32_t *out_unmasked) {
    int tid = threadIdx.x;
    if (hist_ptr && hist_len > 0 && cfg.repeat_last_n > 0 &&
        cfg.repetition_penalty > 0.0f && fabsf(cfg.repetition_penalty - 1.0f) > 1e-6f) {
        int win = cfg.repeat_last_n;
        if (win > 256) win = 256;
        if (win > hist_len) win = hist_len;
        const int32_t *hist_b = hist_ptr + (hist_len - win);
        if (tid < win) s_recent[tid] = hist_b[tid];
        __syncthreads();
        if (tid < win) {
            int32_t tok = s_recent[tid];
            if (tok >= 0 && tok < V) {
                int dup = 0;
                for (int j = 0; j < tid; j++) {
                    if (s_recent[j] == tok) { dup = 1; break; }
                }
                if (!dup) {
                    float sc = ws_b[tok];
                    float pen = cfg.repetition_penalty;
                    ws_b[tok] = (sc < 0.0f) ? (sc * pen) : (sc / pen);
                }
            }
        }
        __syncthreads();
    }

    if (mask_active && d_bitmask) {
        for (int v = tid; v < V; v += 256) {
            uint32_t word = __ldg(&d_bitmask[v >> 5]);
            if (((word >> (v & 31)) & 1u) == 0u) ws_b[v] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    float lmax = -3.402823466e+38f;
    float lmin =  3.402823466e+38f;
    int32_t lidx = 0;
    int lcnt = 0;
    for (int v = tid; v < V; v += 256) {
        float x = ws_b[v];
        if (x > lmax || (x == lmax && v < lidx)) { lmax = x; lidx = v; }
        if (x > -3.0e38f) {
            if (x < lmin) lmin = x;
            lcnt++;
        }
    }
    int unmasked_cnt = sample_cta_isum_256(lcnt, s_i8);
    s_val[tid] = lmax;
    s_idx[tid] = lidx;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride) {
            float rv = s_val[tid + stride];
            int32_t ri = s_idx[tid + stride];
            if (rv > s_val[tid] || (rv == s_val[tid] && ri < s_idx[tid])) {
                s_val[tid] = rv;
                s_idx[tid] = ri;
            }
        }
        __syncthreads();
    }
    *out_gmax = s_val[0];
    *out_gargmax = s_idx[0];
    __syncthreads();

    s_val[tid] = lmin;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] < s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
        }
        __syncthreads();
    }
    *out_gmin = s_val[0];
    *out_unmasked = unmasked_cnt;
    __syncthreads();
}

__device__ __forceinline__ float sample_compute_topk_topp_256(
    const float *ws_b, const TkmSampleCfg &cfg, int V, int unmasked_cnt,
    float gmin, float gmax, float inv_temp,
    int32_t *s_idx, float *s_f8, int32_t *s_i8,
    uint32_t *out_tau_k, int *out_tie_k, uint32_t *out_tau_p, int *out_tie_p) {
    int tid = threadIdx.x;
    uint32_t ord_min = sample_flt_to_ord(gmin);
    uint32_t ord_max = sample_flt_to_ord(gmax);

    uint32_t tau_k_ord = ord_min;
    int max_tie_k_v = V - 1;
    int K = (cfg.top_k > 0 && cfg.top_k < unmasked_cnt) ? cfg.top_k : unmasked_cnt;
    if (K < unmasked_cnt) {
        uint32_t lo = ord_min, hi = ord_max;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            int lc = 0;
            for (int v = tid; v < V; v += 256) {
                float x = ws_b[v];
                if (x > -3.0e38f && sample_flt_to_ord(x) >= mid) lc++;
            }
            int tc = sample_cta_isum_256(lc, s_i8);
            if (tc >= K) lo = mid;
            else hi = mid - 1u;
        }
        tau_k_ord = lo;
        int l_strict = 0;
        for (int v = tid; v < V; v += 256) {
            float x = ws_b[v];
            if (x > -3.0e38f && sample_flt_to_ord(x) > tau_k_ord) l_strict++;
        }
        int strict_cnt = sample_cta_isum_256(l_strict, s_i8);
        int need_eq = K - strict_cnt;
        max_tie_k_v = sample_find_nth_eq_256(ws_b, V, tau_k_ord, ord_min, V - 1, need_eq, s_idx, s_i8);
    }

    uint32_t tau_p_ord = tau_k_ord;
    int max_tie_p_v = max_tie_k_v;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        float l_ksum = 0.0f;
        for (int v = tid; v < V; v += 256) {
            float x = ws_b[v];
            if (x > -3.0e38f) {
                uint32_t o = sample_flt_to_ord(x);
                if ((o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v)) {
                    l_ksum += expf((x - gmax) * inv_temp);
                }
            }
        }
        float topk_sum = sample_cta_fsum_256(l_ksum, s_f8);
        float target_p = cfg.top_p * topk_sum;

        uint32_t lo = tau_k_ord, hi = ord_max;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo + 1u) >> 1);
            float lm = 0.0f;
            for (int v = tid; v < V; v += 256) {
                float x = ws_b[v];
                if (x > -3.0e38f) {
                    uint32_t o = sample_flt_to_ord(x);
                    int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                    if (in_k && o >= mid) lm += expf((x - gmax) * inv_temp);
                }
            }
            float mass = sample_cta_fsum_256(lm, s_f8);
            if (mass >= target_p) lo = mid;
            else hi = mid - 1u;
        }
        tau_p_ord = lo;

        float l_strict_m = 0.0f;
        for (int v = tid; v < V; v += 256) {
            float x = ws_b[v];
            if (x > -3.0e38f) {
                uint32_t o = sample_flt_to_ord(x);
                int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                if (in_k && o > tau_p_ord) l_strict_m += expf((x - gmax) * inv_temp);
            }
        }
        float strict_mass = sample_cta_fsum_256(l_strict_m, s_f8);
        float p_tie = expf((sample_ord_to_flt(tau_p_ord) - gmax) * inv_temp);
        int need_p_eq = 1;
        if (target_p > strict_mass && p_tie > 0.0f) {
            need_p_eq = (int)ceilf((target_p - strict_mass) / p_tie - 1e-6f);
            if (need_p_eq < 1) need_p_eq = 1;
        } else if (strict_mass >= target_p) {
            need_p_eq = 0;
        }
        max_tie_p_v = sample_find_nth_eq_256(ws_b, V, tau_p_ord, tau_k_ord, max_tie_k_v, need_p_eq, s_idx, s_i8);
    }

    float l_fsum = 0.0f;
    for (int v = tid; v < V; v += 256) {
        float x = ws_b[v];
        if (x > -3.0e38f) {
            uint32_t o = sample_flt_to_ord(x);
            int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
            int in_p = (o > tau_p_ord) || (o == tau_p_ord && v <= max_tie_p_v);
            if (in_k && in_p) l_fsum += expf((x - gmax) * inv_temp);
        }
    }
    float final_sum = sample_cta_fsum_256(l_fsum, s_f8);
    *out_tau_k = tau_k_ord;
    *out_tie_k = max_tie_k_v;
    *out_tau_p = tau_p_ord;
    *out_tie_p = max_tie_p_v;
    return final_sum;
}

__device__ __forceinline__ int32_t sample_from_filtered_cdf_256(
    const float *ws_b, int V, float gmax, float inv_temp, float cdf_sum, float u,
    uint32_t tau_k_ord, int max_tie_k_v, uint32_t tau_p_ord, int max_tie_p_v,
    int exclude_tok, int32_t fallback_tok,
    float *s_val, int32_t *s_idx, float *s_f8, int32_t *s_i8) {
    int tid = threadIdx.x;
    if (cdf_sum <= 0.0f) return fallback_tok;
    float thresh = u * cdf_sum;
    float running_cdf = 0.0f;
    int32_t chosen = fallback_tok;
    int32_t last_active = fallback_tok;

    for (int base = 0; base < V; base += 256) {
        int v = base + tid;
        float p = 0.0f;
        int act = 0;
        if (v < V && v != exclude_tok) {
            float x = ws_b[v];
            if (x > -3.0e38f) {
                uint32_t o = sample_flt_to_ord(x);
                int in_k = (o > tau_k_ord) || (o == tau_k_ord && v <= max_tie_k_v);
                int in_p = (o > tau_p_ord) || (o == tau_p_ord && v <= max_tie_p_v);
                if (in_k && in_p) {
                    p = expf((x - gmax) * inv_temp);
                    act = (p > 0.0f) ? 1 : 0;
                }
            }
        }
        float csum = sample_cta_fsum_256(p, s_f8);
        if (csum > 0.0f && running_cdf + csum > thresh) {
            s_val[tid] = p;
            s_idx[tid] = act;
            __syncthreads();
            if (tid == 0) {
                float acc = running_cdf;
                int32_t picked = last_active;
                for (int k = 0; k < 256; k++) {
                    if (s_idx[k]) {
                        picked = base + k;
                        acc += s_val[k];
                        if (acc > thresh) break;
                    }
                }
                s_i8[0] = picked;
            }
            __syncthreads();
            chosen = s_i8[0];
            __syncthreads();
            break;
        }
        if (csum > 0.0f) {
            s_idx[tid] = act ? v : -1;
            __syncthreads();
            if (tid == 0) {
                for (int k = 255; k >= 0; k--) {
                    if (s_idx[k] >= 0) { s_i8[0] = s_idx[k]; break; }
                }
            }
            __syncthreads();
            last_active = s_i8[0];
            __syncthreads();
            chosen = last_active;
        }
        running_cdf += csum;
    }
    return chosen;
}

__global__ __launch_bounds__(256, 2)
void k_sample_logits_f32(const float * __restrict__ d_logits,
                         float * __restrict__ d_ws,
                         const TkmSampleCfg * __restrict__ d_cfg,
                         uint64_t * __restrict__ d_rng_state,
                         const int32_t * __restrict__ d_history,
                         const int32_t * __restrict__ d_hist_len,
                         const uint32_t * __restrict__ d_bitmask,
                         const int32_t * __restrict__ d_mask_active,
                         int32_t * __restrict__ d_sampled_tok,
                         int B, int V, int max_seq_len) {
    int b = blockIdx.x;
    if (b >= B || V <= 0) return;
    int tid = threadIdx.x;

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_recent[256];
    __shared__ float   s_f8[8];
    __shared__ int32_t s_i8[8];
    __shared__ float   s_u;

    s_val[tid] = 0.0f; s_idx[tid] = 0; s_recent[tid] = -1;
    if (tid < 8) { s_f8[tid] = 0.0f; s_i8[tid] = 0; }
    if (tid == 0) s_u = 0.0f;
    __syncthreads();

    const float *logits_b = d_logits + (size_t)b * V;
    float *ws_b = d_ws + (size_t)b * V;
    TkmSampleCfg cfg = *d_cfg;
    int hist_len = d_hist_len ? *d_hist_len : 0;
    if (hist_len > max_seq_len) hist_len = max_seq_len;
    if (hist_len < 0) hist_len = 0;
    int mask_active = (d_mask_active && *d_mask_active != 0 && d_bitmask) ? 1 : 0;

    for (int v = tid; v < V; v += 256) {
        float x = logits_b[v];
        if (!isfinite(x)) x = (x > 0.0f) ? 1e30f : -1e30f;
        ws_b[v] = x;
    }
    __syncthreads();

    float gmin = 0.0f, gmax = 0.0f;
    int32_t gargmax = 0, unmasked_cnt = V;
    const int32_t *hist_ptr = (d_history && hist_len > 0) ? (d_history + (size_t)b * max_seq_len) : NULL;
    sample_prepare_logits_256(ws_b, cfg, hist_ptr, hist_len, V, max_seq_len,
                              d_bitmask, mask_active, s_val, s_idx, s_recent, s_i8,
                              &gmin, &gmax, &gargmax, &unmasked_cnt);

    if (cfg.temperature <= 0.0f || cfg.top_k == 1 || cfg.top_p <= 0.0f ||
        unmasked_cnt <= 1 || gmax <= -3.0e38f) {
        if (tid == 0) d_sampled_tok[b] = gargmax;
        return;
    }

    if (tid == 0) {
        uint64_t z = (d_rng_state[b] += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        s_u = (float)((uint32_t)(z >> 40)) * (1.0f / 16777216.0f);
    }
    __syncthreads();

    float inv_temp = 1.0f / fmaxf(cfg.temperature, 1e-5f);
    uint32_t tau_k_ord = 0, tau_p_ord = 0;
    int max_tie_k_v = V - 1, max_tie_p_v = V - 1;
    float final_sum = sample_compute_topk_topp_256(
        ws_b, cfg, V, unmasked_cnt, gmin, gmax, inv_temp,
        s_idx, s_f8, s_i8, &tau_k_ord, &max_tie_k_v, &tau_p_ord, &max_tie_p_v);

    int32_t chosen = sample_from_filtered_cdf_256(
        ws_b, V, gmax, inv_temp, final_sum, s_u,
        tau_k_ord, max_tie_k_v, tau_p_ord, max_tie_p_v,
        -1, gargmax, s_val, s_idx, s_f8, s_i8);
    if (tid == 0) d_sampled_tok[b] = chosen;
}

__global__ __launch_bounds__(32, 1)
void k_spec_stage_history(const int32_t * __restrict__ d_kv_pos,
                          const int32_t * __restrict__ d_spec_m,
                          const int32_t * __restrict__ d_spec_toks,
                          int32_t * __restrict__ d_history,
                          int max_seq_len) {
    if (blockIdx.x != 0) return;
    int start_pos = *d_kv_pos;
    int m = *d_spec_m;
    if (!d_history || start_pos < 0 || m <= 0) return;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        if (start_pos + i < max_seq_len) {
            d_history[start_pos + i] = d_spec_toks[i];
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_speculative_verify_f16(const __half * __restrict__ logits_h,
                              float * __restrict__ ws_b,
                              const int32_t * __restrict__ d_verify_toks,
                              const TkmSampleCfg * __restrict__ d_cfg,
                              uint64_t * __restrict__ d_rng_state,
                              int32_t * __restrict__ d_history,
                              int32_t * __restrict__ d_kv_pos,
                              int32_t * __restrict__ d_sampled_tok,
                              const uint32_t * __restrict__ d_bitmask,
                              const int32_t * __restrict__ d_mask_active,
                              int32_t * __restrict__ d_out_accepted,
                              const int32_t * __restrict__ d_num_draft_ptr,
                              int start_pos, int num_draft, int V, int max_seq_len) {
    if (blockIdx.x != 0 || V <= 0) return;
    int tid = threadIdx.x;
    int cur_start  = d_num_draft_ptr ? (*d_kv_pos)        : start_pos;
    int cur_ndraft = d_num_draft_ptr ? (*d_num_draft_ptr) : num_draft;
    if (cur_ndraft < 1) cur_ndraft = 1;

    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ int32_t s_recent[256];
    __shared__ float   s_f8[8];
    __shared__ int32_t s_i8[8];
    __shared__ float   s_u;
    __shared__ int32_t s_stop;
    __shared__ int32_t s_emitted;
    __shared__ int32_t s_last_tok;

    s_val[tid] = 0.0f; s_idx[tid] = 0; s_recent[tid] = -1;
    if (tid < 8) { s_f8[tid] = 0.0f; s_i8[tid] = 0; }
    if (tid == 0) { s_u = 0.0f; s_stop = 0; s_emitted = 0; s_last_tok = 0; }
    __syncthreads();

    TkmSampleCfg cfg = *d_cfg;
    int mask_active = (d_mask_active && *d_mask_active != 0 && d_bitmask) ? 1 : 0;
    float inv_temp = 1.0f / fmaxf(cfg.temperature, 1e-5f);

    for (int j = 0; j <= cur_ndraft; j++) {
        const __half *row_h = logits_h + (size_t)j * (size_t)V;
        for (int v = tid; v < V; v += 256) {
            float x = __half2float(__ldg(&row_h[v]));
            if (!isfinite(x)) x = (x > 0.0f) ? 1e30f : -1e30f;
            ws_b[v] = x;
        }
        __syncthreads();

        int hist_len = cur_start + j + 1;
        if (hist_len > max_seq_len) hist_len = max_seq_len;
        float gmin = 0.0f, gmax = 0.0f;
        int32_t gargmax = 0, unmasked_cnt = V;
        sample_prepare_logits_256(ws_b, cfg, d_history, hist_len, V, max_seq_len,
                                  d_bitmask, mask_active, s_val, s_idx, s_recent, s_i8,
                                  &gmin, &gmax, &gargmax, &unmasked_cnt);

        int32_t draft_tok = (j < cur_ndraft) ? d_verify_toks[j + 1] : -1;
        int greedy = (cfg.temperature <= 0.0f || cfg.top_k == 1 || cfg.top_p <= 0.0f ||
                      unmasked_cnt <= 1 || gmax <= -3.0e38f);
        if (greedy) {
            if (tid == 0) {
                d_out_accepted[1 + j] = gargmax;
                s_last_tok = gargmax;
                s_emitted = j + 1;
                if (j >= cur_ndraft || gargmax != draft_tok) s_stop = 1;
            }
            __syncthreads();
            if (s_stop) break;
            continue;
        }

        if (tid == 0) {
            uint64_t z = (d_rng_state[0] += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            s_u = (float)((uint32_t)(z >> 40)) * (1.0f / 16777216.0f);
        }
        __syncthreads();

        uint32_t tau_k_ord = 0, tau_p_ord = 0;
        int max_tie_k_v = V - 1, max_tie_p_v = V - 1;
        float final_sum = sample_compute_topk_topp_256(
            ws_b, cfg, V, unmasked_cnt, gmin, gmax, inv_temp,
            s_idx, s_f8, s_i8, &tau_k_ord, &max_tie_k_v, &tau_p_ord, &max_tie_p_v);

        if (final_sum <= 0.0f) {
            if (tid == 0) {
                d_out_accepted[1 + j] = gargmax;
                s_last_tok = gargmax;
                s_emitted = j + 1;
                if (j >= cur_ndraft || gargmax != draft_tok) s_stop = 1;
            }
            __syncthreads();
            if (s_stop) break;
            continue;
        }

        if (j < cur_ndraft) {
            float p_d_unnorm = 0.0f;
            if (draft_tok >= 0 && draft_tok < V && ws_b[draft_tok] > -3.0e38f) {
                uint32_t od = sample_flt_to_ord(ws_b[draft_tok]);
                int in_k = (od > tau_k_ord) || (od == tau_k_ord && draft_tok <= max_tie_k_v);
                int in_p = (od > tau_p_ord) || (od == tau_p_ord && draft_tok <= max_tie_p_v);
                if (in_k && in_p) p_d_unnorm = expf((ws_b[draft_tok] - gmax) * inv_temp);
            }
            float p_d = p_d_unnorm / final_sum;
            if (s_u < p_d) {
                if (tid == 0) {
                    d_out_accepted[1 + j] = draft_tok;
                    s_last_tok = draft_tok;
                    s_emitted = j + 1;
                }
                __syncthreads();
                continue;
            }
            float res_sum = final_sum - p_d_unnorm;
            float u_res = (p_d < 1.0f) ? fminf((s_u - p_d) / fmaxf(1.0f - p_d, 1e-7f), 0.9999999f) : 0.0f;
            int32_t fallback = (gargmax != draft_tok) ? gargmax : draft_tok;
            int32_t picked = sample_from_filtered_cdf_256(
                ws_b, V, gmax, inv_temp, res_sum, u_res,
                tau_k_ord, max_tie_k_v, tau_p_ord, max_tie_p_v,
                draft_tok, fallback, s_val, s_idx, s_f8, s_i8);
            if (tid == 0) {
                d_out_accepted[1 + j] = picked;
                s_last_tok = picked;
                s_emitted = j + 1;
                s_stop = 1;
            }
            __syncthreads();
            break;
        } else {
            int32_t picked = sample_from_filtered_cdf_256(
                ws_b, V, gmax, inv_temp, final_sum, s_u,
                tau_k_ord, max_tie_k_v, tau_p_ord, max_tie_p_v,
                -1, gargmax, s_val, s_idx, s_f8, s_i8);
            if (tid == 0) {
                d_out_accepted[1 + j] = picked;
                s_last_tok = picked;
                s_emitted = j + 1;
                s_stop = 1;
            }
            __syncthreads();
            break;
        }
    }

    if (tid == 0) {
        int new_pos = cur_start + s_emitted;
        if (new_pos > max_seq_len) new_pos = max_seq_len;
        d_out_accepted[0] = s_emitted;
        *d_kv_pos = new_pos;
        if (d_sampled_tok) d_sampled_tok[0] = s_last_tok;
    }
}

__global__ void k_accum_hidden_rows_f32(const __half * __restrict__ src_h,
                                        float * __restrict__ acc_f32,
                                        int B, int seq_cap, int row_start,
                                        int row_count, int H) {
    int total = B * H;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / H;
    int h = idx % H;
    float sum = 0.0f;
    const __half *row_p = src_h + ((size_t)b * (size_t)seq_cap + (size_t)row_start) * (size_t)H + (size_t)h;
    for (int r = 0; r < row_count; r++) {
        sum += __half2float(__ldg(&row_p[(size_t)r * (size_t)H]));
    }
    acc_f32[idx] += sum;
}

__global__ void k_extract_last_token_f32(const __half * __restrict__ src_h,
                                         float * __restrict__ dst_f32,
                                         int B, int seq_cap, int last_s, int C) {
    int total = B * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / C, c = idx % C;
    dst_f32[idx] = __half2float(src_h[((size_t)b * seq_cap + last_s) * C + c]);
}

__global__ void k_softmax_fwd_h(const __half * __restrict__ logits, __half * __restrict__ probs,
                                int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float mx = -1e30f;
    for (int c = 0; c < cols; c++) mx = fmaxf(mx, __half2float(logits[r * cols + c]));
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) sum += expf(__half2float(logits[r * cols + c]) - mx);
    for (int c = 0; c < cols; c++) {
        float p = expf(__half2float(logits[r * cols + c]) - mx) / sum;
        probs[r * cols + c] = __float2half(p);
    }
}

__global__ void k_softmax_bwd_h(const __half * __restrict__ probs, const __half * __restrict__ dprobs,
                                __half * __restrict__ dlogits, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float dot = 0.0f;
    for (int c = 0; c < cols; c++) {
        int idx = r * cols + c;
        dot += __half2float(probs[idx]) * __half2float(dprobs[idx]);
    }
    for (int c = 0; c < cols; c++) {
        int idx = r * cols + c;
        float p = __half2float(probs[idx]);
        float dx = p * (__half2float(dprobs[idx]) - dot);
        float prev = __half2float(dlogits[idx]);
        dlogits[idx] = __float2half(prev + dx);
    }
}

__global__ void k_u8_to_i32(const uint8_t * __restrict__ src, int32_t * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t)src[i];
}

__global__ void k_f32_to_i32_clamp(const float * __restrict__ src, int32_t * __restrict__ dst, int n, int vocab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int v = __float2int_rn(src[i]);
        if (v < 0) v = 0;
        if (vocab > 0 && v >= vocab) v = vocab - 1;
        dst[i] = v;
    }
}

__global__ void k_embedding_fwd_h2(const int32_t * __restrict__ token_ids,
                                   const __half2 * __restrict__ table_h2,
                                   __half2 * __restrict__ out_h2,
                                   int rows, int C2, int vocab_size) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * C2;
    if (idx2 >= total) return;
    int r = idx2 / C2, c2 = idx2 - r * C2;
    int tok = token_ids ? token_ids[r] : 0;
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    out_h2[idx2] = table_h2[(size_t)tok * C2 + c2];
}

__global__ void k_embedding_bwd_h2(const int32_t * __restrict__ token_ids,
                                   const int32_t * __restrict__ mm_ctrl,
                                   const int32_t * __restrict__ mm_slots,
                                   const __half2 * __restrict__ dout_h2,
                                   float * __restrict__ dtable_f32,
                                   int rows, int C2, int vocab_size) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * C2;
    if (idx2 >= total) return;
    int r = idx2 / C2, c2 = idx2 - r * C2;
    if (mm_ctrl && mm_ctrl[0] != 0 && mm_slots && mm_slots[r] >= 0) return;
    int tok = token_ids ? token_ids[r] : 0;
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    float2 dy = __half22float2(dout_h2[idx2]);
    size_t base = (size_t)tok * (size_t)(C2 * 2) + (size_t)(c2 * 2);
    atomicAdd(&dtable_f32[base + 0], dy.x);
    atomicAdd(&dtable_f32[base + 1], dy.y);
}

/* =========================================================================
   Sparse Mixture-of-Experts (OP_MOE_FFN) Kernels (FP16 / W8A16 / W4A16)
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_moe_router_topk_fwd(const __half * __restrict__ X,
                           const __half * __restrict__ W_router,
                           int32_t * __restrict__ out_topk_idx,
                           float * __restrict__ out_topk_w,
                           float * __restrict__ out_probs,
                           const int32_t * __restrict__ d_active_rows,
                           int max_rows, int C, int E, int K_top, int norm_topk) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows) return;

    const __half *xr = X + (size_t)r * (size_t)C;
    float g[8];
    int e_idx[8];
    int cnt = 0;
    float mx = -1e30f;
    for (int e = lane; e < E && cnt < 8; e += 32) {
        float acc = 0.0f;
        for (int k = 0; k < C; k++) {
            acc = fmaf(__half2float(__ldg(&xr[k])), __half2float(__ldg(&W_router[(size_t)k * (size_t)E + (size_t)e])), acc);
        }
        g[cnt] = acc;
        e_idx[cnt] = e;
        if (acc > mx) mx = acc;
        cnt++;
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, mx, m);
        if (om > mx) mx = om;
    }

    float lsum = 0.0f;
    for (int j = 0; j < cnt; j++) {
        g[j] = expf(g[j] - mx);
        lsum += g[j];
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, m);
    }
    float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    for (int j = 0; j < cnt; j++) {
        g[j] *= inv_sum;
        if (out_probs) out_probs[(size_t)r * (size_t)E + (size_t)e_idx[j]] = g[j];
    }

    float sum_w = 0.0f;
    for (int k = 0; k < K_top; k++) {
        float bm = -1.0f;
        int be = E;
        for (int j = 0; j < cnt; j++) {
            if (g[j] > bm || (g[j] == bm && e_idx[j] < be)) {
                bm = g[j];
                be = e_idx[j];
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, m);
            int oe = __shfl_xor_sync(0xffffffffu, be, m);
            if (om > bm || (om == bm && oe < be)) {
                bm = om;
                be = oe;
            }
        }
        for (int j = 0; j < cnt; j++) {
            if (e_idx[j] == be) g[j] = -2.0f;
        }
        if (lane == 0) {
            out_topk_idx[(size_t)r * (size_t)K_top + (size_t)k] = be;
            out_topk_w[(size_t)r * (size_t)K_top + (size_t)k] = bm;
        }
        sum_w += bm;
    }
    if (norm_topk && lane == 0 && sum_w > 0.0f) {
        float inv_w = 1.0f / sum_w;
        for (int k = 0; k < K_top; k++) {
            out_topk_w[(size_t)r * (size_t)K_top + (size_t)k] *= inv_w;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_gu_silu_fwd_f16(const __half * __restrict__ X,
                           const __half * __restrict__ W_gu,
                           const int32_t * __restrict__ topk_idx,
                           __half * __restrict__ out_h,
                           float * __restrict__ out_uv,
                           const int32_t * __restrict__ d_active_rows,
                           int max_rows, int C, int D, int K_top) {
    int d = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r = rk / K_top;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows || d >= D) return;

    int e = topk_idx[rk];
    const __half *xr = X + (size_t)r * (size_t)C;
    const __half *we = W_gu + (size_t)e * (size_t)(2 * C * D);
    float acc_u = 0.0f, acc_v = 0.0f;
    for (int k = lane; k < C; k += 32) {
        float xv = __half2float(__ldg(&xr[k]));
        const __half *wk = we + (size_t)k * (size_t)(2 * D);
        acc_u = fmaf(xv, __half2float(__ldg(&wk[d])), acc_u);
        acc_v = fmaf(xv, __half2float(__ldg(&wk[D + d])), acc_v);
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, m);
        acc_v += __shfl_xor_sync(0xffffffffu, acc_v, m);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_u));
        float h = (acc_u * sig) * acc_v;
        out_h[(size_t)rk * (size_t)D + (size_t)d] = __float2half(h);
        if (out_uv) {
            out_uv[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = acc_u;
            out_uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = acc_v;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_gu_silu_fwd_w8(const __half * __restrict__ X,
                          const int8_t * __restrict__ W_q8,
                          const __half * __restrict__ W_sc,
                          const int32_t * __restrict__ topk_idx,
                          __half * __restrict__ out_h,
                          float * __restrict__ out_uv,
                          const int32_t * __restrict__ d_active_rows,
                          int max_rows, int C, int D, int K_top, int group_size) {
    int d = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r = rk / K_top;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows || d >= D) return;

    int e = topk_idx[rk];
    int row_g = e * (2 * D) + d;
    int row_u = row_g + D;
    int ng = C / group_size;
    const __half *xr = X + (size_t)r * (size_t)C;
    const int8_t *qg = W_q8 + (size_t)row_g * (size_t)C;
    const int8_t *qu = W_q8 + (size_t)row_u * (size_t)C;
    const __half *sg = W_sc + (size_t)row_g * (size_t)ng;
    const __half *su = W_sc + (size_t)row_u * (size_t)ng;

    float acc_u = 0.0f, acc_v = 0.0f;
    for (int k = lane; k < C; k += 32) {
        int g = k / group_size;
        float xv = __half2float(__ldg(&xr[k]));
        float fg = (float)__ldg(&qg[k]) * __half2float(__ldg(&sg[g]));
        float fu = (float)__ldg(&qu[k]) * __half2float(__ldg(&su[g]));
        acc_u = fmaf(xv, fg, acc_u);
        acc_v = fmaf(xv, fu, acc_v);
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, m);
        acc_v += __shfl_xor_sync(0xffffffffu, acc_v, m);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_u));
        out_h[(size_t)rk * (size_t)D + (size_t)d] = __float2half((acc_u * sig) * acc_v);
        if (out_uv) {
            out_uv[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = acc_u;
            out_uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = acc_v;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_gu_silu_fwd_w4(const __half * __restrict__ X,
                          const uint32_t * __restrict__ W_q4,
                          const __half * __restrict__ W_sc,
                          const uint8_t * __restrict__ W_zp,
                          const int32_t * __restrict__ topk_idx,
                          __half * __restrict__ out_h,
                          float * __restrict__ out_uv,
                          const int32_t * __restrict__ d_active_rows,
                          int max_rows, int C, int D, int K_top, int group_size) {
    int d = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r = rk / K_top;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows || d >= D) return;

    int e = topk_idx[rk];
    int row_g = e * (2 * D) + d;
    int row_u = row_g + D;
    int K8 = C >> 3;
    int ng = C / group_size;
    const __half2 *x2 = reinterpret_cast<const __half2*>(X + (size_t)r * (size_t)C);
    const uint32_t *qg = W_q4 + (size_t)row_g * (size_t)K8;
    const uint32_t *qu = W_q4 + (size_t)row_u * (size_t)K8;
    const __half *sg = W_sc + (size_t)row_g * (size_t)ng;
    const __half *su = W_sc + (size_t)row_u * (size_t)ng;
    const uint8_t *zg = W_zp + (size_t)row_g * (size_t)ng;
    const uint8_t *zu = W_zp + (size_t)row_u * (size_t)ng;

    float acc_u = 0.0f, acc_v = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        int g = (k8 << 3) / group_size;
        float gs = __half2float(__ldg(&sg[g])), gz = (float)__ldg(&zg[g]);
        float us = __half2float(__ldg(&su[g])), uz = (float)__ldg(&zu[g]);
        uint32_t pg = __ldg(&qg[k8]), pu = __ldg(&qu[k8]);
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            float2 xv = __half22float2(__ldg(&x2[k8 * 4 + b]));
            uint32_t sg_b = (pg >> (8 * b)) & 0xFFu;
            uint32_t su_b = (pu >> (8 * b)) & 0xFFu;
            acc_u = fmaf(xv.x, ((float)(sg_b & 0xFu) - gz) * gs, acc_u);
            acc_u = fmaf(xv.y, ((float)((sg_b >> 4) & 0xFu) - gz) * gs, acc_u);
            acc_v = fmaf(xv.x, ((float)(su_b & 0xFu) - uz) * us, acc_v);
            acc_v = fmaf(xv.y, ((float)((su_b >> 4) & 0xFu) - uz) * us, acc_v);
        }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, m);
        acc_v += __shfl_xor_sync(0xffffffffu, acc_v, m);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_u));
        out_h[(size_t)rk * (size_t)D + (size_t)d] = __float2half((acc_u * sig) * acc_v);
        if (out_uv) {
            out_uv[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = acc_u;
            out_uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = acc_v;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_down_combine_fwd_f16(const __half * __restrict__ H_in,
                                const __half * __restrict__ W_down,
                                const int32_t * __restrict__ topk_idx,
                                const float * __restrict__ topk_w,
                                __half * __restrict__ Out,
                                float * __restrict__ out_ye,
                                const int32_t * __restrict__ d_active_rows,
                                int max_rows, int C, int D, int K_top) {
    int c = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r = blockIdx.y;
    int lane = threadIdx.x & 31;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows || c >= C) return;

    float total = 0.0f;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int e = topk_idx[rk];
        float wm = topk_w[rk];
        const __half *hr = H_in + rk * (size_t)D;
        const __half *wd = W_down + (size_t)e * (size_t)(D * C);
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            acc = fmaf(__half2float(__ldg(&hr[d])), __half2float(__ldg(&wd[(size_t)d * (size_t)C + (size_t)c])), acc);
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) {
            if (out_ye) out_ye[rk * (size_t)C + (size_t)c] = acc;
            total = fmaf(wm, acc, total);
        }
    }
    if (lane == 0) Out[(size_t)r * (size_t)C + (size_t)c] = __float2half(total);
}

__global__ __launch_bounds__(256, 4)
void k_moe_down_combine_fwd_w8(const __half * __restrict__ H_in,
                               const int8_t * __restrict__ W_q8,
                               const __half * __restrict__ W_sc,
                               const int32_t * __restrict__ topk_idx,
                               const float * __restrict__ topk_w,
                               __half * __restrict__ Out,
                               const int32_t * __restrict__ d_active_rows,
                               int max_rows, int C, int D, int K_top, int group_size) {
    int c = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r = blockIdx.y;
    int lane = threadIdx.x & 31;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows || c >= C) return;

    int ng = D / group_size;
    float total = 0.0f;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int e = topk_idx[rk];
        float wm = topk_w[rk];
        int row_d = e * C + c;
        const __half *hr = H_in + rk * (size_t)D;
        const int8_t *qd = W_q8 + (size_t)row_d * (size_t)D;
        const __half *sd = W_sc + (size_t)row_d * (size_t)ng;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            int g = d / group_size;
            acc = fmaf(__half2float(__ldg(&hr[d])), (float)__ldg(&qd[d]) * __half2float(__ldg(&sd[g])), acc);
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) total = fmaf(wm, acc, total);
    }
    if (lane == 0) Out[(size_t)r * (size_t)C + (size_t)c] = __float2half(total);
}

__global__ __launch_bounds__(256, 4)
void k_moe_down_combine_fwd_w4(const __half * __restrict__ H_in,
                               const uint32_t * __restrict__ W_q4,
                               const __half * __restrict__ W_sc,
                               const uint8_t * __restrict__ W_zp,
                               const int32_t * __restrict__ topk_idx,
                               const float * __restrict__ topk_w,
                               __half * __restrict__ Out,
                               const int32_t * __restrict__ d_active_rows,
                               int max_rows, int C, int D, int K_top, int group_size) {
    int c = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r = blockIdx.y;
    int lane = threadIdx.x & 31;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows || c >= C) return;

    int K8 = D >> 3;
    int ng = D / group_size;
    float total = 0.0f;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int e = topk_idx[rk];
        float wm = topk_w[rk];
        int row_d = e * C + c;
        const __half2 *h2 = reinterpret_cast<const __half2*>(H_in + rk * (size_t)D);
        const uint32_t *qd = W_q4 + (size_t)row_d * (size_t)K8;
        const __half *sd = W_sc + (size_t)row_d * (size_t)ng;
        const uint8_t *zd = W_zp + (size_t)row_d * (size_t)ng;
        float acc = 0.0f;
        for (int d8 = lane; d8 < K8; d8 += 32) {
            int g = (d8 << 3) / group_size;
            float ds = __half2float(__ldg(&sd[g])), dz = (float)__ldg(&zd[g]);
            uint32_t pd = __ldg(&qd[d8]);
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                float2 hv = __half22float2(__ldg(&h2[d8 * 4 + b]));
                uint32_t sb = (pd >> (8 * b)) & 0xFFu;
                acc = fmaf(hv.x, ((float)(sb & 0xFu) - dz) * ds, acc);
                acc = fmaf(hv.y, ((float)((sb >> 4) & 0xFu) - dz) * ds, acc);
            }
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) total = fmaf(wm, acc, total);
    }
    if (lane == 0) Out[(size_t)r * (size_t)C + (size_t)c] = __float2half(total);
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_w_and_dg(const __half * __restrict__ dOut,
                        const float * __restrict__ ye,
                        const float * __restrict__ probs,
                        const int32_t * __restrict__ topk_idx,
                        const float * __restrict__ topk_w,
                        float * __restrict__ out_dw_tok,
                        float * __restrict__ out_dg,
                        int rows, int C, int E, int K_top, int norm_topk) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;

    const __half *dyr = dOut + (size_t)r * (size_t)C;
    float dw_loc[16];
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        if (ye) {
            const float *yer = ye + rk * (size_t)C;
            float acc = 0.0f;
            for (int c = lane; c < C; c += 32) {
                acc = fmaf(__half2float(__ldg(&dyr[c])), yer[c], acc);
            }
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
            dw_loc[m] = acc;
            if (lane == 0) out_dw_tok[rk] = acc;
        } else {
            dw_loc[m] = out_dw_tok[rk];
        }
    }

    float dp_loc[16];
    float dot_p = 0.0f;
    if (norm_topk) {
        float sw = 0.0f, d_w = 0.0f;
        for (int m = 0; m < K_top; m++) {
            int e = topk_idx[(size_t)r * (size_t)K_top + (size_t)m];
            float pe = probs[(size_t)r * (size_t)E + (size_t)e];
            float wm = topk_w[(size_t)r * (size_t)K_top + (size_t)m];
            sw += pe;
            d_w += wm * dw_loc[m];
        }
        float inv_sw = (sw > 0.0f) ? (1.0f / sw) : 0.0f;
        for (int m = 0; m < K_top; m++) {
            int e = topk_idx[(size_t)r * (size_t)K_top + (size_t)m];
            float pe = probs[(size_t)r * (size_t)E + (size_t)e];
            dp_loc[m] = (dw_loc[m] - d_w) * inv_sw;
            dot_p += pe * dp_loc[m];
        }
    } else {
        for (int m = 0; m < K_top; m++) {
            int e = topk_idx[(size_t)r * (size_t)K_top + (size_t)m];
            float pe = probs[(size_t)r * (size_t)E + (size_t)e];
            dp_loc[m] = dw_loc[m];
            dot_p += pe * dp_loc[m];
        }
    }

    for (int e = lane; e < E; e += 32) {
        float dp = 0.0f;
        for (int m = 0; m < K_top; m++) {
            if (topk_idx[(size_t)r * (size_t)K_top + (size_t)m] == e) {
                dp = dp_loc[m];
                break;
            }
        }
        float pe = probs[(size_t)r * (size_t)E + (size_t)e];
        out_dg[(size_t)r * (size_t)E + (size_t)e] = pe * (dp - dot_p);
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_duv_f16(const __half * __restrict__ dOut,
                       const __half * __restrict__ W_down,
                       const int32_t * __restrict__ topk_idx,
                       const float * __restrict__ topk_w,
                       const float * __restrict__ uv,
                       float * __restrict__ out_duv,
                       int rows, int C, int D, int K_top) {
    int d = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r = rk / K_top;
    if (r >= rows || d >= D) return;

    int e = topk_idx[rk];
    float wm = topk_w[rk];
    const __half *dyr = dOut + (size_t)r * (size_t)C;
    const __half *wdr = W_down + ((size_t)e * (size_t)D + (size_t)d) * (size_t)C;
    float acc = 0.0f;
    for (int c = lane; c < C; c += 32) {
        acc = fmaf(__half2float(__ldg(&dyr[c])), __half2float(__ldg(&wdr[c])), acc);
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
    if (lane == 0) {
        float dh = wm * acc;
        float u = uv[(size_t)rk * (size_t)(2 * D) + (size_t)d];
        float v = uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)];
        float sig = 1.0f / (1.0f + expf(-u));
        float silu_u = u * sig;
        float dsilu_u = sig * (1.0f + u * (1.0f - sig));
        out_duv[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = dh * v * dsilu_u;
        out_duv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = dh * silu_u;
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dx_f16(const __half * __restrict__ W_router,
                      const __half * __restrict__ W_gu,
                      const int32_t * __restrict__ topk_idx,
                      const float * __restrict__ dg,
                      const float * __restrict__ duv,
                      __half * __restrict__ dIn,
                      int rows, int C, int D, int E, int K_top) {
    int c = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (r >= rows || c >= C) return;

    float acc = 0.0f;
    const __half *wr = W_router + (size_t)c * (size_t)E;
    const float *dgr = dg + (size_t)r * (size_t)E;
    for (int e = lane; e < E; e += 32) {
        acc = fmaf(dgr[e], __half2float(__ldg(&wr[e])), acc);
    }
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int e = topk_idx[rk];
        const __half *wg = W_gu + ((size_t)e * (size_t)C + (size_t)c) * (size_t)(2 * D);
        const float *duvr = duv + rk * (size_t)(2 * D);
        for (int d = lane; d < 2 * D; d += 32) {
            acc = fmaf(duvr[d], __half2float(__ldg(&wg[d])), acc);
        }
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
    if (lane == 0) {
        float prev = __half2float(dIn[(size_t)r * (size_t)C + (size_t)c]);
        dIn[(size_t)r * (size_t)C + (size_t)c] = __float2half(prev + acc);
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dw_router(const __half * __restrict__ X,
                         const float * __restrict__ dg,
                         float * __restrict__ dW_router,
                         int rows, int C, int E) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * E) return;
    int c = idx / E, e = idx % E;
    float acc = 0.0f;
    for (int r = 0; r < rows; r++) {
        acc = fmaf(__half2float(__ldg(&X[(size_t)r * (size_t)C + (size_t)c])),
                   dg[(size_t)r * (size_t)E + (size_t)e], acc);
    }
    dW_router[idx] += acc;
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dw_gu(const __half * __restrict__ X,
                     const int32_t * __restrict__ topk_idx,
                     const float * __restrict__ duv,
                     float * __restrict__ dW_gu,
                     int rows, int C, int D, int E, int K_top) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)E * (size_t)C * (size_t)(2 * D);
    if (idx >= total) return;
    int col = (int)(idx % (size_t)(2 * D));
    size_t rem = idx / (size_t)(2 * D);
    int c = (int)(rem % (size_t)C);
    int e = (int)(rem / (size_t)C);

    float acc = 0.0f;
    for (int r = 0; r < rows; r++) {
        float xv = __half2float(__ldg(&X[(size_t)r * (size_t)C + (size_t)c]));
        for (int m = 0; m < K_top; m++) {
            size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
            if (topk_idx[rk] == e) {
                acc = fmaf(xv, duv[rk * (size_t)(2 * D) + (size_t)col], acc);
            }
        }
    }
    dW_gu[idx] += acc;
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dw_down(const __half * __restrict__ H_in,
                       const __half * __restrict__ dOut,
                       const int32_t * __restrict__ topk_idx,
                       const float * __restrict__ topk_w,
                       float * __restrict__ dW_down,
                       int rows, int C, int D, int E, int K_top) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)E * (size_t)D * (size_t)C;
    if (idx >= total) return;
    int c = (int)(idx % (size_t)C);
    size_t rem = idx / (size_t)C;
    int d = (int)(rem % (size_t)D);
    int e = (int)(rem / (size_t)D);

    float acc = 0.0f;
    for (int r = 0; r < rows; r++) {
        float dy = __half2float(__ldg(&dOut[(size_t)r * (size_t)C + (size_t)c]));
        for (int m = 0; m < K_top; m++) {
            size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
            if (topk_idx[rk] == e) {
                float hv = __half2float(__ldg(&H_in[rk * (size_t)D + (size_t)d]));
                acc = fmaf(topk_w[rk] * hv, dy, acc);
            }
        }
    }
    dW_down[idx] += acc;
}

__global__ void k_embedding_w8_fwd_h2(const int32_t * __restrict__ token_ids,
                                      const int8_t * __restrict__ w_q8,
                                      const __half * __restrict__ scales,
                                      __half2 * __restrict__ out_h2,
                                      int rows, int C2, int vocab_size, int group_size) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * C2;
    if (idx2 >= total) return;
    int r = idx2 / C2, c2 = idx2 - r * C2;
    int tok = token_ids ? token_ids[r] : 0;
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    int K = C2 * 2;
    int ng = K / group_size;
    int g = (c2 * 2) / group_size;
    float s = __half2float(scales[(size_t)tok * (size_t)ng + (size_t)g]);
    size_t off = (size_t)tok * (size_t)K + (size_t)(c2 * 2);
    float w0 = (float)w_q8[off + 0] * s;
    float w1 = (float)w_q8[off + 1] * s;
    out_h2[idx2] = __floats2half2_rn(w0, w1);
}

__global__ void k_embedding_w4_fwd_h2(const int32_t * __restrict__ token_ids,
                                      const uint32_t * __restrict__ w_q4,
                                      const __half * __restrict__ scales,
                                      const uint8_t * __restrict__ zeros,
                                      __half2 * __restrict__ out_h2,
                                      int rows, int C2, int vocab_size, int group_size) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * C2;
    if (idx2 >= total) return;
    int r = idx2 / C2, c2 = idx2 - r * C2;
    int tok = token_ids ? token_ids[r] : 0;
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    int K = C2 * 2;
    int K8 = K >> 3;
    int ng = K / group_size;
    int g = (c2 * 2) / group_size;
    float s = __half2float(scales[(size_t)tok * (size_t)ng + (size_t)g]);
    float z = (float)zeros[(size_t)tok * (size_t)ng + (size_t)g];
    uint32_t pq = w_q4[(size_t)tok * (size_t)K8 + (size_t)(c2 >> 2)];
    int sh = (c2 & 3) * 8;
    float w0 = ((float)((pq >>  sh     ) & 0xFu) - z) * s;
    float w1 = ((float)((pq >> (sh + 4)) & 0xFu) - z) * s;
    out_h2[idx2] = __floats2half2_rn(w0, w1);
}

__global__ void k_count_valid_labels_i32(const int32_t * __restrict__ labels, int rows, int cols, int * __restrict__ out_valid) {
    __shared__ int s_cnt[8];
    int tid = threadIdx.x;
    int c = 0;
    for (int r = tid; r < rows; r += blockDim.x) {
        int l = labels ? labels[r] : 0;
        if (l >= 0 && l < cols) c++;
    }
    for (int m = 16; m >= 1; m >>= 1) c += __shfl_xor_sync(0xffffffff, c, m);
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_cnt[wid] = c;
    __syncthreads();
    if (wid == 0) {
        int v = (lane < 8) ? s_cnt[lane] : 0;
        for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
        if (lane == 0) *out_valid = (v > 0) ? v : 1;
    }
}

/* Warp-cooperative Softmax Loss (1 warp = 1 row; 8 rows/CTA): handles arbitrary vocab cols (2 .. 200k+),
   both uint8_t & int32_t labels, ignore_index < 0 masking, and in-graph dynamic loss_scale! */
__global__ __launch_bounds__(256, 4)
void k_softmax_loss_fwd_bwd_h(const __half * __restrict__ logits,
                              const uint8_t * __restrict__ labels_u8,
                              const int32_t * __restrict__ labels_i32,
                              const int * __restrict__ d_valid_cnt,
                              const float * __restrict__ d_loss_scale,
                              __half * __restrict__ dlogits,
                              float * __restrict__ loss_acc,
                              int * __restrict__ corr_acc,
                              int rows, int cols, int is_eval,
                              int valid_rows, int loss_kind, float gamma,
                              int denom_rows_arg) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane        = threadIdx.x & 31;
    int r           = blockIdx.x * 8 + warp_in_blk;
    if (r >= rows) return;

    int lbl = labels_i32 ? labels_i32[r] : (labels_u8 ? (int)labels_u8[r] : 0);
    const __half *z_row = logits + (size_t)r * cols;
    __half *dz_row = dlogits ? (dlogits + (size_t)r * cols) : NULL;

    if (!is_eval && (lbl < 0 || lbl >= cols)) {
        if (dz_row) {
            for (int c = lane; c < cols; c += 32) dz_row[c] = __float2half(0.0f);
        }
        return;
    }

    float mx = -1e30f;
    int pred = cols;
    for (int c = lane; c < cols; c += 32) {
        float v = __half2float(z_row[c]);
        if (v > mx || (v == mx && c < pred)) { mx = v; pred = c; }
    }
    for (int m = 16; m >= 1; m >>= 1) {
        float omx = __shfl_xor_sync(0xffffffff, mx, m);
        int   opd = __shfl_xor_sync(0xffffffff, pred, m);
        if (omx > mx || (omx == mx && opd < pred)) { mx = omx; pred = opd; }
    }
    if (pred >= cols) pred = 0;

    if (lane == 0 && corr_acc && (!is_eval || r < valid_rows) && lbl >= 0 && lbl < cols && pred == lbl) {
        atomicAdd(corr_acc, 1);
    }
    if (is_eval) return;

    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) sum += expf(__half2float(z_row[c]) - mx);
    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, m);

    int denom_rows = (d_valid_cnt != NULL) ? (*d_valid_cnt) : denom_rows_arg;
    float inv_rows = 1.0f / (float)(denom_rows > 0 ? denom_rows : 1);
    float lscale   = (d_loss_scale != NULL) ? (*d_loss_scale) : 1.0f;

    float raw_target_prob = expf(__half2float(z_row[lbl]) - mx) / sum;
    float target_prob = fmaxf(raw_target_prob, 1e-7f);
    float one_minus_p = fmaxf(1.0f - raw_target_prob, 0.0f);
    float focal_weight = powf(one_minus_p, gamma);
    float focal_grad_scale = 1.0f;
    if (loss_kind == 1) {
        focal_grad_scale = (one_minus_p <= 1e-7f)
            ? 0.0f
            : (focal_weight - gamma * target_prob * powf(one_minus_p, gamma - 1.0f) * logf(target_prob));
    }
    float brier_dot = 0.0f;
    if (loss_kind == 2) {
        for (int c = lane; c < cols; c += 32) {
            float prob = expf(__half2float(z_row[c]) - mx) / sum;
            brier_dot += prob * (prob - (c == lbl ? 1.0f : 0.0f));
        }
        for (int m = 16; m >= 1; m >>= 1) brier_dot += __shfl_xor_sync(0xffffffff, brier_dot, m);
    }

    if (lane == 0 && loss_acc) {
        if (loss_kind == 0) {
            float log_py = (__half2float(z_row[lbl]) - mx) - logf(sum);
            atomicAdd(loss_acc, -log_py * inv_rows);
        } else if (loss_kind == 1) {
            atomicAdd(loss_acc, -focal_weight * logf(target_prob) * inv_rows);
        }
    }

    float mse_row_sum = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float prob = expf(__half2float(z_row[c]) - mx) / sum;
        float target = (c == lbl) ? 1.0f : 0.0f;
        float grad;
        if (loss_kind == 0) {
            grad = prob - target;
        } else if (loss_kind == 1) {
            grad = focal_grad_scale * (prob - target);
        } else {
            float diff = prob - target;
            mse_row_sum += diff * diff;
            grad = (2.0f / (float)cols) * prob * (diff - brier_dot);
        }
        dz_row[c] = __float2half(grad * inv_rows * lscale);
    }
    if (loss_kind == 2 && loss_acc) {
        for (int m = 16; m >= 1; m >>= 1) mse_row_sum += __shfl_xor_sync(0xffffffff, mse_row_sum, m);
        if (lane == 0) atomicAdd(loss_acc, (mse_row_sum / (float)cols) * inv_rows);
    }
}

__global__ __launch_bounds__(256, 4)
void k_token_logprob_and_weighted_grad_h(const __half * __restrict__ logits,
                                         const int32_t * __restrict__ labels_i32,
                                         const float * __restrict__ row_weights,
                                         const float * __restrict__ d_loss_scale,
                                         float * __restrict__ out_logprobs,
                                         __half * __restrict__ dlogits,
                                         float * __restrict__ loss_acc,
                                         int rows, int cols) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane        = threadIdx.x & 31;
    int r           = blockIdx.x * 8 + warp_in_blk;
    if (r >= rows) return;

    int lbl = labels_i32 ? labels_i32[r] : -1;
    const __half *z_row = logits + (size_t)r * (size_t)cols;
    __half *dz_row = dlogits ? (dlogits + (size_t)r * (size_t)cols) : NULL;

    if (lbl < 0 || lbl >= cols) {
        if (out_logprobs && lane == 0) out_logprobs[r] = 0.0f;
        if (dz_row) {
            for (int c = lane; c < cols; c += 32) dz_row[c] = __float2half(0.0f);
        }
        return;
    }

    float mx = -1e30f;
    for (int c = lane; c < cols; c += 32) {
        float v = __half2float(z_row[c]);
        if (v > mx) mx = v;
    }
    for (int m = 16; m >= 1; m >>= 1) {
        float omx = __shfl_xor_sync(0xffffffffu, mx, m);
        if (omx > mx) mx = omx;
    }

    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) sum += expf(__half2float(z_row[c]) - mx);
    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);

    float log_p = (__half2float(z_row[lbl]) - mx) - logf(fmaxf(sum, 1e-30f));
    if (out_logprobs && lane == 0) out_logprobs[r] = log_p;

    if (dz_row && row_weights) {
        float w = row_weights[r];
        float ls = d_loss_scale ? (*d_loss_scale) : 1.0f;
        if (loss_acc && lane == 0) atomicAdd(loss_acc, -w * log_p);
        for (int c = lane; c < cols; c += 32) {
            float prob = expf(__half2float(z_row[c]) - mx) / fmaxf(sum, 1e-30f);
            float target = (c == lbl) ? 1.0f : 0.0f;
            dz_row[c] = __float2half((prob - target) * w * ls);
        }
    }
}

struct SgdTensorList {
    int    count;
    float  *master[TKM_MAX_TENSORS];
    __half *fp16_w[TKM_MAX_TENSORS];
    float  *vel[TKM_MAX_TENSORS];
    float  *var[TKM_MAX_TENSORS];
    const float *grad[TKM_MAX_TENSORS];
    uint8_t apply_wd[TKM_MAX_TENSORS];
    uint8_t zero_grad_each_step[TKM_MAX_TENSORS];
    int    offset[TKM_MAX_TENSORS + 1];
    int    size[TKM_MAX_TENSORS];
};

struct TkmOptState {
    double   grad_sq_sum;
    int      found_inf;
    int      inject_inf_once;
    uint32_t step;
    uint32_t good_steps;
    float    loss_scale;
    float    eff_grad_scale;
};

__device__ __forceinline__ int find_tensor_slot(const SgdTensorList *sgd, int idx) {
    int lo = 0, hi = sgd->count - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (idx >= sgd->offset[mid]) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__global__ void k_opt_begin_step(TkmOptState * __restrict__ st) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        st->grad_sq_sum = 0.0;
        st->found_inf   = st->inject_inf_once ? 1 : 0;
        if (st->inject_inf_once) st->inject_inf_once = 0;
        st->eff_grad_scale = 1.0f;
    }
}

__global__ __launch_bounds__(256, 4)
void k_opt_reduce_grad_norm(const SgdTensorList * __restrict__ sgd, TkmOptState * __restrict__ st) {
    __shared__ double s_sq[8];
    __shared__ int    s_inf[8];
    int total = sgd->offset[sgd->count];
    double local_sq = 0.0;
    int    local_inf = 0;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        int t = find_tensor_slot(sgd, idx);
        int local = idx - sgd->offset[t];
        float g = sgd->grad[t][local];
        if (!isfinite(g)) local_inf = 1;
        else local_sq += (double)g * (double)g;
    }
    for (int m = 16; m >= 1; m >>= 1) {
        local_sq  += __shfl_xor_sync(0xffffffff, local_sq, m);
        local_inf |= __shfl_xor_sync(0xffffffff, local_inf, m);
    }
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_sq[wid] = local_sq; s_inf[wid] = local_inf; }
    __syncthreads();
    if (wid == 0) {
        double bsq = (lane < 8) ? s_sq[lane] : 0.0;
        int    binf= (lane < 8) ? s_inf[lane] : 0;
        for (int m = 4; m >= 1; m >>= 1) {
            bsq  += __shfl_xor_sync(0xffffffff, bsq, m);
            binf |= __shfl_xor_sync(0xffffffff, binf, m);
        }
        if (lane == 0) {
            if (binf) atomicExch(&st->found_inf, 1);
            if (bsq > 0.0) atomicAdd(&st->grad_sq_sum, bsq);
        }
    }
}

__global__ void k_opt_finalize_scale(TkmOptState * __restrict__ st, float grad_clip, int dynamic_scale) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float S = (st->loss_scale > 0.0f) ? st->loss_scale : 1.0f;
    double norm_scaled = sqrt(st->grad_sq_sum);
    double true_norm   = norm_scaled / (double)S;
    if (st->found_inf || !isfinite(true_norm)) {
        st->found_inf      = 1;
        st->eff_grad_scale = 0.0f;
        if (dynamic_scale) {
            st->loss_scale = fmaxf(S * 0.5f, 1.0f);
            st->good_steps = 0u;
        }
        return;
    }
    double clip_coef = 1.0;
    if (grad_clip > 0.0f && true_norm > (double)grad_clip) {
        clip_coef = (double)grad_clip / (true_norm + 1e-12);
    }
    st->eff_grad_scale = (float)(clip_coef / (double)S);
    st->step += 1u;
    if (dynamic_scale) {
        st->good_steps += 1u;
        if (st->good_steps >= 2000u) {
            st->loss_scale = fminf(S * 2.0f, 65536.0f);
            st->good_steps = 0u;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_tkm_multi_tensor_sgd(const SgdTensorList * __restrict__ sgd,
                            const TkmOptState * __restrict__ st,
                            const float * __restrict__ d_lr, float momentum, float wd, uint32_t * __restrict__ d_seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nt = sgd->count;
    if (idx == 0 && d_seed) *d_seed += 0x9E3779B9u;
    if (st && st->found_inf) return;
    float lr = *d_lr;
    float gscale = st ? st->eff_grad_scale : 1.0f;
    if (idx < sgd->offset[nt]) {
        int t = find_tensor_slot(sgd, idx);
        int local = idx - sgd->offset[t];
        if (local < sgd->size[t]) {
            float p = sgd->master[t][local];
            float g = sgd->grad[t][local] * gscale;
            if (sgd->apply_wd[t]) g = fmaf(wd, p, g);
            float v = fmaf(momentum, sgd->vel[t][local], g);
            p = fmaf(-lr, fmaf(momentum, v, g), p);
            sgd->vel[t][local]    = v;
            sgd->master[t][local] = p;
            if (sgd->fp16_w[t] != NULL) {
                sgd->fp16_w[t][local] = __float2half(p);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_tkm_multi_tensor_adamw(const SgdTensorList * __restrict__ sgd,
                              const TkmOptState * __restrict__ st,
                              const float * __restrict__ d_lr,
                              float beta1, float beta2, float eps, float wd,
                              uint32_t * __restrict__ d_seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nt = sgd->count;
    if (idx == 0 && d_seed) *d_seed += 0x9E3779B9u;
    if (!st || st->found_inf) return;
    float lr = *d_lr;
    float gscale = st->eff_grad_scale;
    float step_f = (float)(st->step > 0u ? st->step : 1u);
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, step_f));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, step_f));
    if (idx < sgd->offset[nt]) {
        int t = find_tensor_slot(sgd, idx);
        int local = idx - sgd->offset[t];
        if (local < sgd->size[t]) {
            float p = sgd->master[t][local];
            float g = sgd->grad[t][local] * gscale;
            if (sgd->apply_wd[t]) p -= lr * wd * p;
            float m = beta1 * sgd->vel[t][local] + (1.0f - beta1) * g;
            float v = beta2 * sgd->var[t][local] + (1.0f - beta2) * (g * g);
            float m_hat = m * inv_bc1;
            float v_hat = v * inv_bc2;
            p -= lr * m_hat / (sqrtf(v_hat) + eps);
            sgd->vel[t][local]    = m;
            sgd->var[t][local]    = v;
            sgd->master[t][local] = p;
            if (sgd->fp16_w[t] != NULL) {
                sgd->fp16_w[t][local] = __float2half(p);
            }
        }
    }
}

static const char *NVRTC_STANDALONE_PRELUDE =
"typedef unsigned char  uint8_t;\n"
"typedef unsigned short uint16_t;\n"
"typedef unsigned int   uint32_t;\n"
"struct __align__(2) __half  { uint16_t x; };\n"
"struct __align__(4) __half2 { uint16_t x, y; };\n"
"__device__ __forceinline__ __half  __ldg(const __half  *p) { return *p; }\n"
"__device__ __forceinline__ __half2 __ldg(const __half2 *p) { return *p; }\n"
"__device__ __forceinline__ float __half2float(__half h) {\n"
"    float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h.x)); return f;\n"
"}\n"
"__device__ __forceinline__ __half __float2half(float f) {\n"
"    __half h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h.x) : \"f\"(f)); return h;\n"
"}\n"
"__device__ __forceinline__ float2 __half22float2(__half2 h) {\n"
"    __half h0 = {h.x}, h1 = {h.y};\n"
"    return make_float2(__half2float(h0), __half2float(h1));\n"
"}\n"
"__device__ __forceinline__ __half2 __float22half2_rn(float2 f) {\n"
"    __half h0 = __float2half(f.x), h1 = __float2half(f.y);\n"
"    __half2 r = {h0.x, h1.x}; return r;\n"
"}\n"
"__device__ __forceinline__ __half2 __floats2half2_rn(float fx, float fy) {\n"
"    return __float22half2_rn(make_float2(fx, fy));\n"
"}\n"
"__device__ __forceinline__ float subwarp_reduce_sum(float v, int span) {\n"
"    for (int m = span; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);\n"
"    return v;\n"
"}\n"
"__device__ __forceinline__ float block_reduce_sum_256(float v, float *s_red) {\n"
"    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);\n"
"    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n"
"    if (lane == 0) s_red[wid] = v;\n"
"    __syncthreads();\n"
"    float tot = (threadIdx.x < 8) ? s_red[threadIdx.x] : 0.0f;\n"
"    if (wid == 0) {\n"
"        for (int m = 4; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, m);\n"
"        if (lane == 0) s_red[0] = tot;\n"
"    }\n"
"    __syncthreads();\n"
"    float res = s_red[0];\n"
"    __syncthreads();\n"
"    return res;\n"
"}\n"
"struct RngXorshift32 { uint32_t s; };\n"
"__device__ __forceinline__ void rng_init(RngXorshift32 *r, uint32_t seed, uint32_t idx) {\n"
"    uint32_t x = seed ^ (idx * 0x9E3779B9u + 0x7F4A7C15u); r->s = x ? x : 1u;\n"
"}\n"
"__device__ __forceinline__ uint32_t rng_u32(RngXorshift32 *r) {\n"
"    uint32_t x = r->s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (r->s = x);\n"
"}\n"
"struct RngWangXorshift32 { uint32_t s; };\n"
"__device__ __forceinline__ void rng_init(RngWangXorshift32 *r, uint32_t seed, uint32_t idx) {\n"
"    uint32_t k = seed ^ idx; k = (~k) + (k << 18); k ^= (k >> 31);\n"
"    k = (k + (k << 2)) + (k << 4); k ^= (k >> 11); k += (k << 6); k ^= (k >> 22);\n"
"    r->s = k ? k : 1u;\n"
"}\n"
"__device__ __forceinline__ uint32_t rng_u32(RngWangXorshift32 *r) {\n"
"    uint32_t x = r->s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (r->s = x);\n"
"}\n"
"struct RngPcg32 { unsigned long long state; unsigned long long inc; };\n"
"__device__ __forceinline__ uint32_t rng_u32(RngPcg32 *r) {\n"
"    unsigned long long old = r->state;\n"
"    r->state = old * 6364136223846793005ULL + r->inc;\n"
"    uint32_t xsh = (uint32_t)(((old >> 18u) ^ old) >> 27u);\n"
"    uint32_t rot = (uint32_t)(old >> 59u);\n"
"    return (xsh >> rot) | (xsh << ((32u - rot) & 31u));\n"
"}\n"
"__device__ __forceinline__ void rng_init(RngPcg32 *r, uint32_t seed, uint32_t idx) {\n"
"    r->state = 0ULL; r->inc = ((unsigned long long)idx << 1u) | 1ULL;\n"
"    rng_u32(r); r->state += (unsigned long long)seed ^ 0x853C49E6748FEA9BULL; rng_u32(r);\n"
"}\n"
"struct RngPhilox { uint32_t ctr, key, sub; };\n"
"__device__ __forceinline__ void rng_init(RngPhilox *r, uint32_t seed, uint32_t idx) {\n"
"    r->ctr = idx; r->key = seed; r->sub = 0u;\n"
"}\n"
"__device__ __forceinline__ uint32_t rng_u32(RngPhilox *r) {\n"
"    uint32_t c0 = r->ctr, c1 = r->sub++, k0 = r->key;\n"
"    #pragma unroll\n"
"    for (int i = 0; i < 7; i++) {\n"
"        uint32_t hi = __umulhi(0xD2511F53u, c0), lo = 0xD2511F53u * c0;\n"
"        c0 = hi ^ c1 ^ k0; c1 = lo; k0 += 0x9E3779B9u;\n"
"    }\n"
"    return c0;\n"
"}\n"
"template <typename RngT> __device__ __forceinline__ float rng_uniform(RngT *r) {\n"
"    return (float)(rng_u32(r) >> 8) * (1.0f / 16777216.0f);\n"
"}\n"
"template <typename RngT> __device__ __forceinline__ float2 rng_normal2(RngT *r) {\n"
"    float u1 = rng_uniform(r) + 1e-7f, u2 = rng_uniform(r), s, c;\n"
"    __sincosf(6.2831853f * u2, &s, &c);\n"
"    float mag = sqrtf(-2.0f * __logf(u1));\n"
"    return make_float2(mag * c, mag * s);\n"
"}\n"
"__device__ __forceinline__ float bilinear_sample_nhwc_h(const __half *src, float fx, float fy, int ch, int H, int W, int C) {\n"
"    int x0 = (int)floorf(fx), y0 = (int)floorf(fy), x1 = x0 + 1, y1 = y0 + 1;\n"
"    float ax = fx - x0, ay = fy - y0, v = 0.0f, w = 0.0f;\n"
"    if (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H) { float wt = (1.f-ax)*(1.f-ay); v += wt * __half2float(src[(y0*W+x0)*C+ch]); w += wt; }\n"
"    if (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H) { float wt = ax*(1.f-ay);       v += wt * __half2float(src[(y0*W+x1)*C+ch]); w += wt; }\n"
"    if (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H) { float wt = (1.f-ax)*ay;       v += wt * __half2float(src[(y1*W+x0)*C+ch]); w += wt; }\n"
"    if (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H) { float wt = ax*ay;             v += wt * __half2float(src[(y1*W+x1)*C+ch]); w += wt; }\n"
"    return w > 0.0f ? (v / w) : 0.0f;\n"
"}\n"
"__device__ __forceinline__ int tkm_reflect_idx(int i, int n) {\n"
"    if (i < 0) i = -i;\n"
"    if (i >= n) i = 2 * n - 2 - i;\n"
"    return i < 0 ? 0 : (i >= n ? n - 1 : i);\n"
"}\n"
"__device__ __forceinline__ float bilinear_sample_nhwc_reflect_h(const __half *src, float fx, float fy, int ch, int H, int W, int C) {\n"
"    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);\n"
"    float ax = fx - (float)x0, ay = fy - (float)y0;\n"
"    int rx0 = tkm_reflect_idx(x0, W), rx1 = tkm_reflect_idx(x0 + 1, W);\n"
"    int ry0 = tkm_reflect_idx(y0, H), ry1 = tkm_reflect_idx(y0 + 1, H);\n"
"    float v00 = __half2float(src[(ry0 * W + rx0) * C + ch]);\n"
"    float v10 = __half2float(src[(ry0 * W + rx1) * C + ch]);\n"
"    float v01 = __half2float(src[(ry1 * W + rx0) * C + ch]);\n"
"    float v11 = __half2float(src[(ry1 * W + rx1) * C + ch]);\n"
"    float top = fmaf(ax, v10 - v00, v00);\n"
"    float bot = fmaf(ax, v11 - v01, v01);\n"
"    return fmaf(ay, bot - top, top);\n"
"}\n\n";

#include "tkm_v11_kernels.cuh"
#include "tkm_v12_kernels.cuh"

struct NodeGpuState {
    int       in_dim, out_dim;
    int       bias_elems;
    int       aliased_weights;
    float    *d_W_master, *d_vW, *d_v2W, *d_dW;
    __half   *d_W_h;

    int       quant_type;
    int       quant_group_size;
    uint32_t *d_W_q4;
    int8_t   *d_W_q8;
    __half   *d_W_qscales;
    uint8_t  *d_W_qzeros;

    uint32_t *d_moe_down_q4;
    int8_t   *d_moe_down_q8;
    __half   *d_moe_down_qscales;
    uint8_t  *d_moe_down_qzeros;
    int       moe_max_rows;
    int32_t  *d_moe_topk_idx;
    float    *d_moe_topk_w;
    __half   *d_moe_h;
    float    *d_moe_probs;
    float    *d_moe_uv;
    float    *d_moe_ye;
    float    *d_moe_dw_tok;
    float    *d_moe_dg;
    float    *d_moe_duv;

    /* v11.0.0 MoE Shared Expert, Grouped GEMM & Host Offload State */
    uint32_t *d_moe_sh_gu_q4, *d_moe_sh_dn_q4;
    int8_t   *d_moe_sh_gu_q8, *d_moe_sh_dn_q8;
    __half   *d_moe_sh_gu_sc, *d_moe_sh_dn_sc;
    uint8_t  *d_moe_sh_gu_zp, *d_moe_sh_dn_zp;
    __half   *d_moe_sh_gu, *d_moe_sh_h, *d_moe_sh_y;
    __half   *d_moe_sh_dgu, *d_moe_sh_dh, *d_moe_sh_dy;
    float    *d_moe_sh_uv, *d_moe_sh_ys, *d_moe_sh_gprob;
    int32_t  *d_moe_grp_cnt, *d_moe_grp_off, *d_moe_grp_rk, *d_moe_rk_to_pos;
    int32_t  *h_pin_grp_off;
    __half   *d_moe_grp_x, *d_moe_grp_gu, *d_moe_grp_h, *d_moe_grp_y;
    int       moe_offloaded;
    void     *h_pin_moe_gu, *h_pin_moe_gu_sc, *h_pin_moe_gu_zp;
    void     *h_pin_moe_dn, *h_pin_moe_dn_sc, *h_pin_moe_dn_zp;
    void     *d_moe_stage_gu[2], *d_moe_stage_gu_sc[2], *d_moe_stage_gu_zp[2];
    void     *d_moe_stage_dn[2], *d_moe_stage_dn_sc[2], *d_moe_stage_dn_zp[2];
    int32_t  *h_pin_moe_topk_idx;

    int       lora_r;
    float     lora_alpha;
    float    *d_lora_scale;
    int       lora_slices;
    int       lora_slice_n[3];
    int       lora_slice_k[3];
    float    *d_lora_A_master[3], *d_lora_vA[3], *d_lora_v2A[3], *d_lora_dA[3];
    __half   *d_lora_A_h[3];
    float    *d_lora_B_master[3], *d_lora_vB[3], *d_lora_v2B[3], *d_lora_dB[3];
    __half   *d_lora_B_h[3];

    /* v11.0.0 Causal Conv1D, CrossGQA & GatedDeltaNet State */
    __half   *d_conv1d_state;
    __half   *d_conv1d_spec_in;
    int       cross_max_q_rows;
    int       cross_kv_cap;
    __half   *d_cross_q, *d_cross_k, *d_cross_v, *d_cross_o;
    __half   *d_cross_dq, *d_cross_dk, *d_cross_dv, *d_cross_do;
    float    *d_cross_lse;
    int       gdn_max_rows;
    int       gdn_state_slots;
    __half   *d_gdn_qkv, *d_gdn_ba, *d_gdn_o;
    __half   *d_gdn_dqkv, *d_gdn_dba, *d_gdn_do;
    float    *d_gdn_state;
    float    *d_gdn_spec_states;
    float    *d_gdn_chk_states;
    float    *d_gdn_chunk_ws;

    float    *d_bias,  *d_vbias,  *d_v2bias,  *d_dbias;
    float    *d_w_vec, *d_vw_vec, *d_v2w_vec, *d_dw_vec;
    float    *d_beta,  *d_vbeta,  *d_v2beta,  *d_dbeta;
    float    *d_save_istd;
    __half   *d_save_xhat;
    uint16_t *d_save_mask;
};

struct TkmDataset {
    TkmRuntime *rt;
    const float *h_images;
    const uint8_t *h_labels;
    size_t num_samples;
    size_t sample_elems;
    int resident;

    __half *d_images_h;
    uint8_t *d_labels_u8;
    uint32_t *d_order;
    uint32_t *d_batch_idx;
    uint32_t *d_global_step;
    TkmSchedule *d_sched;
    uint32_t *h_pin_order;

    float *h_pin_in[2];
    uint8_t *h_pin_lbl[2];
    float *h_pin_lr[2];
    cudaEvent_t slot_done[2];
    cudaGraph_t stream_graph[2];
    cudaGraphExec_t stream_exec[2];
    cudaGraph_t resident_graph;
    cudaGraphExec_t resident_exec;
    int graphs_captured;
};

#define TKM_MAX_KV_LAYERS 64

struct TkmKvCache {
    int             enabled;
    int             max_seq_len;
    int             cur_pos;
    int             logits_nid;
    int             num_kv_layers;
    int             node_to_kv_slot[TKM_MAX_NODES];
    TkmKvQuantType  kv_quant;
    __half         *d_k_cache[TKM_MAX_KV_LAYERS];
    __half         *d_v_cache[TKM_MAX_KV_LAYERS];
    int8_t         *d_k_q8[TKM_MAX_KV_LAYERS];
    int8_t         *d_v_q8[TKM_MAX_KV_LAYERS];
    uint8_t        *d_k_q4[TKM_MAX_KV_LAYERS];
    uint8_t        *d_v_q4[TKM_MAX_KV_LAYERS];
    __half         *d_k_sc[TKM_MAX_KV_LAYERS];
    __half         *d_v_sc[TKM_MAX_KV_LAYERS];
    __half         *d_k_zp[TKM_MAX_KV_LAYERS];
    __half         *d_v_zp[TKM_MAX_KV_LAYERS];
    __half2        *d_k_ex_val[TKM_MAX_KV_LAYERS];
    uint8_t        *d_k_ex_idx[TKM_MAX_KV_LAYERS];
    int32_t        *d_kv_pos;

    int             prefill_active;
    int             prefill_chunk_len;

    TkmGraph        decode_graph;
    CUmodule        decode_mod;
    CUfunction      decode_fwd_funcs[TKM_MAX_GROUPS];
    uint8_t        *d_decode_arena;
    float          *d_decode_in_f32;
    int32_t        *d_decode_tok_i32;
    float          *d_decode_logits_f32;
    float          *d_sample_ws_f32;
    TkmSampleCfg    h_sample_cfg;
    TkmSampleCfg   *d_sample_cfg;
    uint64_t       *d_sample_rng;
    int32_t        *d_sampled_tok_i32;
    int32_t        *d_token_history;
    uint32_t       *d_vocab_bitmask;
    int32_t        *d_vocab_mask_active;
    int             vocab_mask_words;
    int             spec_verify_active;
    int32_t        *d_spec_out_i32;
    int             mm_active;
    int             mm_num_vis;
    __half         *d_mm_embeds_h;
    size_t          mm_embeds_cap;
    int32_t        *d_mm_slot_map;
    size_t          mm_slot_cap;
    cudaGraph_t     decode_cgraph;
    cudaGraphExec_t decode_exec;
    int             decode_captured;

    /* v9.0.0 Static Speculative Verify Graph + Multi-Row Dispatch + Split-KV */
    int             spec_seq_cap;
    TkmGraph        spec_graph;
    CUmodule        spec_mod;
    CUfunction      spec_fwd_funcs[TKM_MAX_GROUPS];
    uint8_t        *d_spec_arena;
    int32_t        *d_spec_ctrl;      /* [0]=num_draft, [1]=M, [2..9]=padded tokens */
    int32_t        *d_spec_num_draft;
    int32_t        *d_spec_m;
    int32_t        *d_spec_tok_i32;
    cudaGraph_t     spec_cgraph;
    cudaGraphExec_t spec_exec;
    int             spec_captured;

    int             splitkv_num_splits;
    int             splitkv_max_q_heads;
    int             splitkv_max_hd;
    int             splitkv_max_clen;
    float2         *d_splitkv_ml;
    float          *d_splitkv_acc;
};

#define TKM_MAX_PAGED_SEQS 64

struct TkmPagedKv {
    int             enabled;
    int             num_blocks;
    int             block_size;
    int             max_sequences;
    int             max_seq_len;
    int             max_blocks_per_seq;
    int             enable_prefix_caching;
    int             has_recurrent_nodes;
    TkmKvQuantType  kv_quant;

    int             logits_nid;
    int             num_kv_layers;
    int             node_to_kv_slot[TKM_MAX_NODES];
    int             kv_layer_heads[TKM_MAX_KV_LAYERS];
    int             kv_layer_hd[TKM_MAX_KV_LAYERS];

    __half         *d_k_pool_h[TKM_MAX_KV_LAYERS];
    __half         *d_v_pool_h[TKM_MAX_KV_LAYERS];
    int8_t         *d_k_pool_q8[TKM_MAX_KV_LAYERS];
    int8_t         *d_v_pool_q8[TKM_MAX_KV_LAYERS];
    __half         *d_k_pool_sc[TKM_MAX_KV_LAYERS];
    __half         *d_v_pool_sc[TKM_MAX_KV_LAYERS];

    int32_t        *h_block_ref_cnt;
    uint8_t        *h_block_cached;
    int32_t        *h_block_parent;
    uint64_t       *h_block_hash;
    uint64_t       *h_block_lru;
    int32_t        *h_block_tokens;
    uint64_t        lru_clock;

    uint8_t         seq_active[TKM_MAX_PAGED_SEQS];
    int32_t         seq_len[TKM_MAX_PAGED_SEQS];
    uint64_t        seq_last_seed[TKM_MAX_PAGED_SEQS];
    int32_t        *h_block_table;
    int32_t        *d_block_table;
    size_t          prefix_cache_hits;
    size_t          cow_copies;

    int             prefill_chunk_cap;
    TkmGraph        prefill_graph;
    CUmodule        prefill_mod;
    CUfunction      prefill_fwd_funcs[TKM_MAX_GROUPS];
    uint8_t        *d_prefill_arena;

    TkmGraph        batch_graph;
    CUmodule        batch_mod;
    CUfunction      batch_fwd_funcs[TKM_MAX_GROUPS];
    uint8_t        *d_batch_arena;

    int             paged_pos_active;
    int32_t        *d_rope_pos;
    int32_t        *d_seq_ids;
    int32_t        *d_base_pos;
    int32_t        *d_hist_lens;
    int32_t        *d_tok_in_i32;
    float          *d_logits_f32;
    float          *d_sample_ws_f32;
    TkmSampleCfg   *d_sample_cfgs;
    uint64_t       *d_rng_states;
    int32_t        *d_history;
    int32_t        *d_sampled_tok;
    int             mask_words;
    uint32_t       *d_bitmasks;
    int32_t        *d_mask_active;
};

struct TkmRuntime {
    TkmGraph        graph;
    int             training_enabled;
    int             strict_ieee;
    cudaStream_t    stream;
    cublasHandle_t  cublas;
    CUmodule        nvrtc_mod;
    CUfunction      fwd_funcs[TKM_MAX_GROUPS];
    CUfunction      bwd_funcs[TKM_MAX_GROUPS];

    uint8_t        *d_arena;
    uint8_t        *d_grad_arena;
    float          *d_input_f32;
    int32_t        *d_tokens_i32;
    uint8_t        *d_labels;
    int32_t        *d_labels_i32;
    int            *d_valid_lbl_cnt;
    int             use_i32_labels;
    __half         *d_col_ws;
    __half         *d_w4_dequant_ws;
    size_t          w4_dequant_ws_elems;
    __half         *d_lora_tmp_ws;
    __half         *d_lora_dtmp_ws;
    size_t          lora_tmp_ws_elems;
    void           *d_cublas_ws;
    float          *d_one, *d_zero;
    int32_t        *d_zero_i32;
    int32_t        *d_mrope_pos;
    size_t          mrope_pos_cap;
    int32_t        *d_mm_train_ctrl;
    int32_t        *d_mm_train_slots;
    __half         *d_mm_train_embeds_h;
    float          *d_mm_train_grads_f32;
    int             mm_train_emb_dim;
    int             mm_train_last_num_vis;
    float          *d_tok_weights_f32;
    float          *d_tok_logprobs_f32;
    size_t          tok_align_cap;
    float          *d_emb_pool_f32;
    size_t          emb_pool_cap;
    uint64_t        grpo_step_ctr;
    float          *d_lr;
    float          *d_loss_buf;
    int            *d_corr_buf;
    uint32_t       *d_seed;
    TkmOptState    *d_opt_state;
    float          *h_pin_loss;
    float          *h_pin_lr;
    int             total_sgd_elems;
    SgdTensorList   h_sgd;
    SgdTensorList  *d_sgd;

    cudaGraph_t     step_graph;
    cudaGraphExec_t step_exec;
    int             graph_captured;
    float           last_lr;

    TkmKvCache      kv;
    TkmPagedKv      paged;
    int             has_moe_offload;
    cudaStream_t    moe_xfer_stream;
    cudaEvent_t     moe_xfer_done[2];
    cudaEvent_t     moe_comp_done[2];
    int             cross_ctx_active;
    int             cross_ctx_len;
    int             cross_ctx_dim;
    int             cross_ctx_cap_len;
    int32_t        *d_cross_ctx_len;
    __half         *d_cross_ctx_h;
    __half         *d_cross_ctx_grad_h;
    float          *d_cross_ctx_grad_f32;

    /* v12.0.0 Generative Diffusion, Conditioning & Continuous Regression State */
    float          *d_diff_timesteps_f32;
    int             diff_cond_dim;
    int32_t        *d_diff_cond_active;
    __half         *d_diff_cond_h;
    float          *d_diff_cond_grad_f32;
    float          *d_target_f32;
    size_t          target_elems_cap;
    float          *d_diff_alphas_bar;
    int             diff_alphas_cap;
    uint32_t        diff_step_ctr;
    cudaGraph_t     diff_fwd_graph;
    cudaGraphExec_t diff_fwd_exec;
    int             diff_fwd_captured;
    int             diff_fwd_pred_nid;
    NodeGpuState    nstate[TKM_MAX_NODES];
};

static void alloc_and_register_param(SgdTensorList *sgd, int is_adamw, uint8_t apply_wd, uint8_t zero_each_step,
                                     float **d_m, __half **d_h, float **d_v, float **d_v2, float **d_g,
                                     int n, float init_scale, float const_val) {
    CUDA_CHECK(cudaMalloc(d_m, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(d_v, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(d_g, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMemset(*d_v, 0, (size_t)n * sizeof(float)));
    CUDA_CHECK(cudaMemset(*d_g, 0, (size_t)n * sizeof(float)));
    if (is_adamw && d_v2) {
        CUDA_CHECK(cudaMalloc(d_v2, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemset(*d_v2, 0, (size_t)n * sizeof(float)));
    }

    float *h = (float*)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) {
        if (init_scale > 0.0f) {
            float u1 = (rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
            float u2 = (rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
            h[i] = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2) * init_scale;
        } else {
            h[i] = const_val;
        }
    }
    CUDA_CHECK(cudaMemcpy(*d_m, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    free(h);

    if (d_h) {
        CUDA_CHECK(cudaMalloc(d_h, (size_t)n * sizeof(__half)));
        k_f32_to_f16<<<(n + 255) / 256, 256>>>(*d_m, *d_h, n);
        CUDA_CHECK(cudaStreamSynchronize(0));
    }

    int idx = sgd->count++;
    sgd->master[idx]              = *d_m;
    sgd->fp16_w[idx]              = d_h ? *d_h : NULL;
    sgd->vel[idx]                 = *d_v;
    sgd->var[idx]                 = (is_adamw && d_v2) ? *d_v2 : NULL;
    sgd->grad[idx]                = *d_g;
    sgd->apply_wd[idx]            = apply_wd;
    sgd->zero_grad_each_step[idx] = zero_each_step;
    sgd->size[idx]                = n;
    sgd->offset[idx + 1]          = sgd->offset[idx] + n;
}

static void alloc_inference_param(SgdTensorList *sgd, float **d_f, __half **d_h, int n,
                                  float init_scale, float const_val) {
    float *h = (float*)malloc((size_t)n * sizeof(float));
    if (!h) {
        fprintf(stderr, "[TKM Error] Host allocation failed for %d inference parameters.\n", n);
        exit(1);
    }
    for (int i = 0; i < n; i++) {
        if (init_scale > 0.0f) {
            float u1 = (rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
            float u2 = (rand() + 1.0f) / ((float)RAND_MAX + 1.0f);
            h[i] = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2) * init_scale;
        } else {
            h[i] = const_val;
        }
    }
    if (d_f) {
        CUDA_CHECK(cudaMalloc(d_f, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(*d_f, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (d_h) {
        __half *h16 = (__half*)malloc((size_t)n * sizeof(__half));
        if (!h16) {
            free(h);
            fprintf(stderr, "[TKM Error] Host allocation failed for %d half parameters.\n", n);
            exit(1);
        }
        for (int i = 0; i < n; i++) h16[i] = __float2half(h[i]);
        CUDA_CHECK(cudaMalloc(d_h, (size_t)n * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(*d_h, h16, (size_t)n * sizeof(__half), cudaMemcpyHostToDevice));
        free(h16);
    }
    free(h);
    if (sgd) {
        int idx = sgd->count++;
        sgd->master[idx] = d_f ? *d_f : NULL;
        sgd->fp16_w[idx] = d_h ? *d_h : NULL;
        sgd->size[idx]   = n;
        sgd->offset[idx + 1] = sgd->offset[idx] + n;
    }
}

static inline cudaError_t tkm_graph_instantiate(cudaGraphExec_t *pExec, cudaGraph_t graph) {
#if CUDART_VERSION >= 12000
    return cudaGraphInstantiate(pExec, graph, 0);
#else
    return cudaGraphInstantiate(pExec, graph, NULL, NULL, 0);
#endif
}

static int is_node_resource_active(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    if (!n->dead) return 1;
    for (int i = 1; i < g->num_nodes; i++) {
        const TkmNode *m = &g->nodes[i];
        if (m->dead || m->op != OP_MUL || (m->left_len == 0 && m->right_len == 0)) continue;
        for (int k = 0; k < m->left_len; k++)  if (m->left_nodes[k] == nid) return 1;
        for (int k = 0; k < m->right_len; k++) if (m->right_nodes[k] == nid) return 1;
    }
    return 0;
}

static void init_node_resources(TkmRuntime *rt, SgdTensorList *sgd, int nid) {
    if (!is_node_resource_active(&rt->graph, nid)) return;
    const TkmNode *n = &rt->graph.nodes[nid];
    NodeGpuState *st = &rt->nstate[nid];
    int rows = rt->graph.batch_size * n->H * n->W;
    int C = n->C;
    if (C <= 0) return;

    int is_adamw   = (rt->graph.opt.type == OPT_ADAMW);
    int train_base = (rt->training_enabled && !rt->graph.freeze_base);
    SgdTensorList *base_sgd = rt->training_enabled ? (train_base ? sgd : NULL) : sgd;
    if (n->op == OP_EMBEDDING) {
        st->in_dim = n->vocab_size; st->out_dim = C;
        if (n->quant_type == TKM_QUANT_W4A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type       = TKM_QUANT_W4A16;
            st->quant_group_size = gs;
            size_t n_words = (size_t)n->vocab_size * (size_t)(C / 8);
            size_t n_grp   = (size_t)n->vocab_size * (size_t)(C / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q4, n_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, n_grp * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qzeros, n_grp * sizeof(uint8_t)));
            int init_blks = (int)((n_words + 255) / 256);
            if (init_blks > 65535) init_blks = 65535;
            if (init_blks < 1) init_blks = 1;
            k_w4a16_init_default<<<init_blks, 256>>>(
                st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                C, n->vocab_size, gs, 0.02f);
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else if (n->quant_type == TKM_QUANT_W8A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type       = TKM_QUANT_W8A16;
            st->quant_group_size = gs;
            size_t n_elems = (size_t)n->vocab_size * (size_t)C;
            size_t n_grp   = (size_t)n->vocab_size * (size_t)(C / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q8, n_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, n_grp * sizeof(__half)));
            int init_blks = (int)((n_elems + 255) / 256);
            if (init_blks > 65535) init_blks = 65535;
            if (init_blks < 1) init_blks = 1;
            k_w8a16_init_default<<<init_blks, 256>>>(
                st->d_W_q8, st->d_W_qscales,
                C, n->vocab_size, gs, 0.02f);
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 1, 1, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     n->vocab_size * C, 0.02f, 0.0f);
        } else {
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, n->vocab_size * C, 0.02f, 0.0f);
        }
    } else if (n->op == OP_FC || n->op == OP_FC_TWIN_FUSED || n->op == OP_FC_QKV_FUSED) {
        int in_c = rt->graph.nodes[n->in0].C;
        st->in_dim = in_c; st->out_dim = C;
        if (n->op == OP_FC && n->tie_nid >= 0) {
            const NodeGpuState *tst = &rt->nstate[n->tie_nid];
            st->aliased_weights  = 1;
            st->quant_type       = tst->quant_type;
            st->quant_group_size = tst->quant_group_size;
            st->d_W_master  = tst->d_W_master;
            st->d_W_h       = tst->d_W_h;
            st->d_dW        = tst->d_dW;
            st->d_W_q4      = tst->d_W_q4;
            st->d_W_q8      = tst->d_W_q8;
            st->d_W_qscales = tst->d_W_qscales;
            st->d_W_qzeros  = tst->d_W_qzeros;
        } else if (n->quant_type == TKM_QUANT_W4A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type       = TKM_QUANT_W4A16;
            st->quant_group_size = gs;
            size_t n_words = (size_t)C * (size_t)(in_c / 8);
            size_t n_grp   = (size_t)C * (size_t)(in_c / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q4, n_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, n_grp * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qzeros, n_grp * sizeof(uint8_t)));
            int init_blks = (int)((n_words + 255) / 256);
            if (init_blks > 65535) init_blks = 65535;
            if (init_blks < 1) init_blks = 1;
            k_w4a16_init_default<<<init_blks, 256>>>(
                st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                in_c, C, gs, sqrtf(2.0f / (float)in_c) * 0.5f);
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else if (n->quant_type == TKM_QUANT_W8A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type       = TKM_QUANT_W8A16;
            st->quant_group_size = gs;
            size_t n_elems = (size_t)C * (size_t)in_c;
            size_t n_grp   = (size_t)C * (size_t)(in_c / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q8, n_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, n_grp * sizeof(__half)));
            int init_blks = (int)((n_elems + 255) / 256);
            if (init_blks > 65535) init_blks = 65535;
            if (init_blks < 1) init_blks = 1;
            k_w8a16_init_default<<<init_blks, 256>>>(
                st->d_W_q8, st->d_W_qscales,
                in_c, C, gs, sqrtf(2.0f / (float)in_c));
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     in_c * C, sqrtf(2.0f / (float)in_c), 0.0f);
        } else {
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, in_c * C,
                                  sqrtf(2.0f / (float)in_c), 0.0f);
        }

        if (n->lora_r > 0) {
            st->lora_r     = n->lora_r;
            st->lora_alpha = (n->lora_alpha > 0.0f) ? n->lora_alpha : 32.0f;
            float lora_scale = st->lora_alpha / (float)st->lora_r;
            CUDA_CHECK(cudaMalloc(&st->d_lora_scale, sizeof(float)));
            CUDA_CHECK(cudaMemcpy(st->d_lora_scale, &lora_scale, sizeof(float), cudaMemcpyHostToDevice));
            if (n->op == OP_FC_TWIN_FUSED) {
                st->lora_slices = 2;
                st->lora_slice_n[0] = C / 2;
                st->lora_slice_n[1] = C - (C / 2);
            } else if (n->op == OP_FC_QKV_FUSED) {
                st->lora_slices = 3;
                st->lora_slice_n[0] = n->q_c;
                st->lora_slice_n[1] = n->k_c;
                st->lora_slice_n[2] = n->v_c;
            } else {
                st->lora_slices = 1;
                st->lora_slice_n[0] = C;
            }
            for (int s = 0; s < st->lora_slices; s++) {
                int Ns = st->lora_slice_n[s];
                if (rt->training_enabled) {
                    alloc_and_register_param(sgd, is_adamw, 0, 0,
                        &st->d_lora_A_master[s], &st->d_lora_A_h[s],
                        &st->d_lora_vA[s], &st->d_lora_v2A[s], &st->d_lora_dA[s],
                        in_c * st->lora_r, 1.0f / sqrtf((float)in_c), 0.0f);
                    alloc_and_register_param(sgd, is_adamw, 0, 0,
                        &st->d_lora_B_master[s], &st->d_lora_B_h[s],
                        &st->d_lora_vB[s], &st->d_lora_v2B[s], &st->d_lora_dB[s],
                        st->lora_r * Ns, 0.0f, 0.0f);
                } else {
                    alloc_inference_param(sgd, NULL, &st->d_lora_A_h[s],
                                          in_c * st->lora_r, 1.0f / sqrtf((float)in_c), 0.0f);
                    alloc_inference_param(sgd, NULL, &st->d_lora_B_h[s],
                                          st->lora_r * Ns, 0.0f, 0.0f);
                }
            }
        }
    } else if (n->op == OP_MOE_FFN) {
        int in_c = rt->graph.nodes[n->in0].C;
        int E = n->moe_experts;
        int K_top = n->moe_top_k;
        int D = n->moe_interm;
        int S = n->moe_shared_interm;
        int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;
        st->in_dim = in_c;
        st->out_dim = E * (1 + 3 * D) + ((S > 0) ? (3 * S + has_sg) : 0);
        size_t router_elems = (size_t)in_c * (size_t)E;
        size_t gu_elems = (size_t)E * (size_t)in_c * (size_t)(2 * D);
        size_t down_elems = (size_t)E * (size_t)D * (size_t)in_c;
        size_t sh_gu_elems = (S > 0) ? ((size_t)in_c * (size_t)(2 * S)) : 0;
        size_t sh_dn_elems = (S > 0) ? ((size_t)S * (size_t)in_c) : 0;
        size_t sh_gt_elems = has_sg ? (size_t)in_c : 0;
        if (n->quant_type == TKM_QUANT_W4A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type = TKM_QUANT_W4A16;
            st->quant_group_size = gs;
            st->out_dim = E + has_sg;
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, (int)(router_elems + sh_gt_elems), sqrtf(2.0f / (float)in_c), 0.0f);
            int N_gu = E * 2 * D;
            size_t gu_words = (size_t)N_gu * (size_t)(in_c / 8);
            size_t gu_grp = (size_t)N_gu * (size_t)(in_c / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q4, gu_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, gu_grp * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qzeros, gu_grp * sizeof(uint8_t)));
            int blks_gu = (int)((gu_words + 255) / 256);
            if (blks_gu > 65535) blks_gu = 65535;
            if (blks_gu < 1) blks_gu = 1;
            k_w4a16_init_default<<<blks_gu, 256>>>(st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                                                   in_c, N_gu, gs, sqrtf(2.0f / (float)in_c) * 0.5f);
            int N_dn = E * in_c;
            size_t dn_words = (size_t)N_dn * (size_t)(D / 8);
            size_t dn_grp = (size_t)N_dn * (size_t)(D / gs);
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_q4, dn_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, dn_grp * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_qzeros, dn_grp * sizeof(uint8_t)));
            int blks_dn = (int)((dn_words + 255) / 256);
            if (blks_dn > 65535) blks_dn = 65535;
            if (blks_dn < 1) blks_dn = 1;
            k_w4a16_init_default<<<blks_dn, 256>>>(st->d_moe_down_q4, st->d_moe_down_qscales, st->d_moe_down_qzeros,
                                                   D, N_dn, gs, sqrtf(2.0f / (float)D) * 0.5f);
            if (S > 0) {
                size_t sgu_w = (size_t)(2 * S) * (size_t)(in_c / 8);
                size_t sgu_g = (size_t)(2 * S) * (size_t)(in_c / gs);
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gu_q4, sgu_w * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gu_sc, sgu_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gu_zp, sgu_g * sizeof(uint8_t)));
                k_w4a16_init_default<<<(int)((sgu_w + 255) / 256), 256>>>(
                    st->d_moe_sh_gu_q4, st->d_moe_sh_gu_sc, st->d_moe_sh_gu_zp, in_c, 2 * S, gs, sqrtf(2.0f / (float)in_c) * 0.5f);
                size_t sdn_w = (size_t)in_c * (size_t)(S / 8);
                size_t sdn_g = (size_t)in_c * (size_t)(S / gs);
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dn_q4, sdn_w * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dn_sc, sdn_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dn_zp, sdn_g * sizeof(uint8_t)));
                k_w4a16_init_default<<<(int)((sdn_w + 255) / 256), 256>>>(
                    st->d_moe_sh_dn_q4, st->d_moe_sh_dn_sc, st->d_moe_sh_dn_zp, S, in_c, gs, sqrtf(2.0f / (float)S) * 0.5f);
            }
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else if (n->quant_type == TKM_QUANT_W8A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type = TKM_QUANT_W8A16;
            st->quant_group_size = gs;
            st->out_dim = E + has_sg;
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, (int)(router_elems + sh_gt_elems), sqrtf(2.0f / (float)in_c), 0.0f);
            int N_gu = E * 2 * D;
            size_t gu_elems_q = (size_t)N_gu * (size_t)in_c;
            size_t gu_grp = (size_t)N_gu * (size_t)(in_c / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q8, gu_elems_q * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, gu_grp * sizeof(__half)));
            int blks_gu = (int)((gu_elems_q + 255) / 256);
            if (blks_gu > 65535) blks_gu = 65535;
            if (blks_gu < 1) blks_gu = 1;
            k_w8a16_init_default<<<blks_gu, 256>>>(st->d_W_q8, st->d_W_qscales, in_c, N_gu, gs, sqrtf(2.0f / (float)in_c));
            int N_dn = E * in_c;
            size_t dn_elems_q = (size_t)N_dn * (size_t)D;
            size_t dn_grp = (size_t)N_dn * (size_t)(D / gs);
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_q8, dn_elems_q * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, dn_grp * sizeof(__half)));
            int blks_dn = (int)((dn_elems_q + 255) / 256);
            if (blks_dn > 65535) blks_dn = 65535;
            if (blks_dn < 1) blks_dn = 1;
            k_w8a16_init_default<<<blks_dn, 256>>>(st->d_moe_down_q8, st->d_moe_down_qscales, D, N_dn, gs, sqrtf(2.0f / (float)D));
            if (S > 0) {
                size_t sgu_q = (size_t)(2 * S) * (size_t)in_c;
                size_t sgu_g = (size_t)(2 * S) * (size_t)(in_c / gs);
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gu_q8, sgu_q * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gu_sc, sgu_g * sizeof(__half)));
                k_w8a16_init_default<<<(int)((sgu_q + 255) / 256), 256>>>(st->d_moe_sh_gu_q8, st->d_moe_sh_gu_sc, in_c, 2 * S, gs, sqrtf(2.0f / (float)in_c));
                size_t sdn_q = (size_t)in_c * (size_t)S;
                size_t sdn_g = (size_t)in_c * (size_t)(S / gs);
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dn_q8, sdn_q * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dn_sc, sdn_g * sizeof(__half)));
                k_w8a16_init_default<<<(int)((sdn_q + 255) / 256), 256>>>(st->d_moe_sh_dn_q8, st->d_moe_sh_dn_sc, S, in_c, gs, sqrtf(2.0f / (float)S));
            }
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else {
            size_t total_fp16 = router_elems + gu_elems + down_elems + sh_gu_elems + sh_dn_elems + sh_gt_elems;
            if (train_base) {
                alloc_and_register_param(sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                         (int)total_fp16, sqrtf(2.0f / (float)in_c), 0.0f);
            } else {
                alloc_inference_param(base_sgd, NULL, &st->d_W_h, (int)total_fp16, sqrtf(2.0f / (float)in_c), 0.0f);
            }
        }
        if (n->lora_r > 0) {
            st->lora_r = n->lora_r;
            st->lora_alpha = n->lora_alpha > 0.0f ? n->lora_alpha : (float)n->lora_r;
            float sc = st->lora_alpha / (float)st->lora_r;
            CUDA_CHECK(cudaMalloc(&st->d_lora_scale, sizeof(float)));
            CUDA_CHECK(cudaMemcpy(st->d_lora_scale, &sc, sizeof(float), cudaMemcpyHostToDevice));
            st->lora_slices     = 2;
            st->lora_slice_k[0] = in_c;   st->lora_slice_n[0] = E * 2 * D;
            st->lora_slice_k[1] = E * D;  st->lora_slice_n[1] = in_c;
            for (int s = 0; s < 2; s++) {
                int Ks = st->lora_slice_k[s], Ns = st->lora_slice_n[s];
                float init_a = (s == 0) ? (1.0f / sqrtf((float)in_c)) : (1.0f / sqrtf((float)D));
                if (rt->training_enabled) {
                    alloc_and_register_param(sgd, is_adamw, 0, 0,
                                             &st->d_lora_A_master[s], &st->d_lora_A_h[s],
                                             &st->d_lora_vA[s], &st->d_lora_v2A[s], &st->d_lora_dA[s],
                                             Ks * st->lora_r, init_a, 0.0f);
                    alloc_and_register_param(sgd, is_adamw, 0, 0,
                                             &st->d_lora_B_master[s], &st->d_lora_B_h[s],
                                             &st->d_lora_vB[s], &st->d_lora_v2B[s], &st->d_lora_dB[s],
                                             st->lora_r * Ns, 0.0f, 0.0f);
                } else {
                    alloc_inference_param(sgd, NULL, &st->d_lora_A_h[s], Ks * st->lora_r, init_a, 0.0f);
                    alloc_inference_param(sgd, NULL, &st->d_lora_B_h[s], st->lora_r * Ns, 0.0f, 0.0f);
                }
            }
        }
        int max_moe_rows = rows;
        if (rt->graph.batch_size * 8 > max_moe_rows) max_moe_rows = rt->graph.batch_size * 8;
        if (64 > max_moe_rows) max_moe_rows = 64;
        st->moe_max_rows = max_moe_rows;
        size_t max_rk = (size_t)max_moe_rows * (size_t)K_top;
        CUDA_CHECK(cudaMalloc(&st->d_moe_topk_idx, max_rk * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_topk_w,   max_rk * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_h,        max_rk * (size_t)D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_cnt,  (size_t)E * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_off,  (size_t)(E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_rk,   max_rk * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_rk_to_pos,max_rk * sizeof(int32_t)));
        CUDA_CHECK(cudaHostAlloc(&st->h_pin_grp_off, (size_t)(E + 1) * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_x,    max_rk * (size_t)in_c * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_gu,   max_rk * (size_t)(2 * D) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_h,    max_rk * (size_t)D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_moe_grp_y,    max_rk * (size_t)in_c * sizeof(__half)));
        if (S > 0) {
            CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gu, (size_t)max_moe_rows * (size_t)(2 * S) * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_sh_h,  (size_t)max_moe_rows * (size_t)S * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_sh_y,  (size_t)max_moe_rows * (size_t)in_c * sizeof(__half)));
            if (has_sg) {
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_gprob, (size_t)max_moe_rows * sizeof(float)));
            }
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_uv,  (size_t)max_moe_rows * (size_t)(2 * S) * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dgu, (size_t)max_moe_rows * (size_t)(2 * S) * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dh,  (size_t)max_moe_rows * (size_t)S * sizeof(__half)));
                if (has_sg) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_sh_ys, (size_t)max_moe_rows * (size_t)in_c * sizeof(float)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_sh_dy, (size_t)max_moe_rows * (size_t)in_c * sizeof(__half)));
                }
            }
        }
        if (rt->training_enabled || st->lora_r > 0) {
            CUDA_CHECK(cudaMalloc(&st->d_moe_uv, max_rk * (size_t)(2 * D) * sizeof(float)));
        }
        if (rt->training_enabled) {
            CUDA_CHECK(cudaMalloc(&st->d_moe_probs,  (size_t)max_moe_rows * (size_t)E * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_ye,     max_rk * (size_t)in_c * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_dw_tok, max_rk * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_dg,     (size_t)max_moe_rows * (size_t)E * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_duv,    max_rk * (size_t)(2 * D) * sizeof(float)));
        }
    } else if (n->op == OP_POS_EMBED_2D) {
        int G = n->k > 0 ? n->k : 1;
        st->in_dim = (n->pos2d_mode == 2) ? G : (G * G); st->out_dim = C;
        if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 1, 1, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     st->in_dim * C, 0.02f, 0.0f);
        } else {
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, st->in_dim * C, 0.02f, 0.0f);
        }
    } else if (n->op == OP_CONV) {
        int in_c = rt->graph.nodes[n->in0].C;
        int kh = n->k > 0 ? n->k : 3;
        st->in_dim = kh * kh * in_c; st->out_dim = C;
        if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     st->in_dim * C, sqrtf(2.0f / (float)st->in_dim), 0.0f);
        } else {
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, st->in_dim * C,
                                  sqrtf(2.0f / (float)st->in_dim), 0.0f);
        }
    } else if (n->op == OP_CONV1D) {
        int in_c = rt->graph.nodes[n->in0].C;
        int kw = n->k > 0 ? n->k : 3;
        int groups = n->conv_groups > 0 ? n->conv_groups : 1;
        st->in_dim = kw * (in_c / groups);
        st->out_dim = C;
        if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     st->in_dim * C, sqrtf(2.0f / (float)st->in_dim), 0.0f);
        } else {
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, st->in_dim * C,
                                  sqrtf(2.0f / (float)st->in_dim), 0.0f);
        }
        if (n->causal && kw > 1) {
            int max_seqs = (rt->graph.batch_size > 64) ? rt->graph.batch_size : 64;
            size_t sbytes = (size_t)max_seqs * (size_t)(kw - 1) * (size_t)in_c * sizeof(__half);
            CUDA_CHECK(cudaMalloc(&st->d_conv1d_state, sbytes));
            CUDA_CHECK(cudaMemset(st->d_conv1d_state, 0, sbytes));
            size_t spec_bytes = (size_t)(TKM_MAX_SPEC_DRAFT + 1) * (size_t)rt->graph.batch_size * (size_t)in_c * sizeof(__half);
            CUDA_CHECK(cudaMalloc(&st->d_conv1d_spec_in, spec_bytes));
            CUDA_CHECK(cudaMemset(st->d_conv1d_spec_in, 0, spec_bytes));
        }
    } else if (n->op == OP_CROSS_ATTN) {
        int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : C;
        int hd = n->head_dim > 0 ? n->head_dim : 64;
        int qh = n->q_heads;
        int kvh = n->kv_heads > 0 ? n->kv_heads : qh;
        int Q_dim = qh * hd, KV_dim = kvh * hd;
        st->in_dim  = 2;
        st->out_dim = C * Q_dim + C_ctx * KV_dim;
        int wn = st->in_dim * st->out_dim;
        if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     wn, sqrtf(2.0f / (float)C), 0.0f);
        } else {
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, wn, sqrtf(2.0f / (float)C), 0.0f);
        }
        if (!n->no_bias) {
            int bn = Q_dim + 2 * KV_dim + C;
            st->bias_elems = bn;
            if (train_base) {
                alloc_and_register_param(sgd, is_adamw, 0, 1, &st->d_bias, NULL, &st->d_vbias, &st->d_v2bias, &st->d_dbias,
                                         bn, 0.0f, 0.0f);
            } else {
                alloc_inference_param(base_sgd, &st->d_bias, NULL, bn, 0.0f, 0.0f);
                if (rt->training_enabled) {
                    CUDA_CHECK(cudaMalloc(&st->d_dbias, (size_t)bn * sizeof(float)));
                    CUDA_CHECK(cudaMemset(st->d_dbias, 0, (size_t)bn * sizeof(float)));
                }
            }
        }
        int max_q = rows;
        if (rt->graph.batch_size * 8 > max_q) max_q = rt->graph.batch_size * 8;
        if (64 > max_q) max_q = 64;
        int kv_cap = 2048;
        if (n->W > kv_cap) kv_cap = n->W;
        st->cross_max_q_rows = max_q;
        st->cross_kv_cap     = kv_cap;
        CUDA_CHECK(cudaMalloc(&st->d_cross_q, (size_t)max_q * (size_t)Q_dim * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_cross_o, (size_t)max_q * (size_t)Q_dim * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_cross_k, (size_t)rt->graph.batch_size * (size_t)kv_cap * (size_t)KV_dim * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_cross_v, (size_t)rt->graph.batch_size * (size_t)kv_cap * (size_t)KV_dim * sizeof(__half)));
        if (rt->training_enabled) {
            CUDA_CHECK(cudaMalloc(&st->d_cross_lse, (size_t)max_q * (size_t)qh * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_cross_dq,  (size_t)max_q * (size_t)Q_dim * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_cross_do,  (size_t)max_q * (size_t)Q_dim * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_cross_dk,  (size_t)rt->graph.batch_size * (size_t)kv_cap * (size_t)KV_dim * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_cross_dv,  (size_t)rt->graph.batch_size * (size_t)kv_cap * (size_t)KV_dim * sizeof(__half)));
        }
    } else if (n->op == OP_GATED_DELTANET) {
        int H = n->q_heads, D = n->head_dim, inner = H * D;
        int bn = 2 * H;
        st->bias_elems = bn;
        if (n->quant_type == TKM_QUANT_W4A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type = TKM_QUANT_W4A16;
            st->quant_group_size = gs;
            st->in_dim  = C;
            st->out_dim = 2 * H;
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, C * (2 * H), sqrtf(1.0f / (float)C), 0.0f);
            int N_qkv = 3 * inner;
            size_t qkv_words = (size_t)N_qkv * (size_t)(C / 8);
            size_t qkv_grp   = (size_t)N_qkv * (size_t)(C / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q4,      qkv_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, qkv_grp   * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qzeros,  qkv_grp   * sizeof(uint8_t)));
            k_w4a16_init_default<<<(int)((qkv_words + 255) / 256), 256>>>(
                st->d_W_q4, st->d_W_qscales, st->d_W_qzeros, C, N_qkv, gs, sqrtf(2.0f / (float)C) * 0.5f);
            size_t out_words = (size_t)C * (size_t)(inner / 8);
            size_t out_grp   = (size_t)C * (size_t)(inner / gs);
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_q4,      out_words * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, out_grp   * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_qzeros,  out_grp   * sizeof(uint8_t)));
            k_w4a16_init_default<<<(int)((out_words + 255) / 256), 256>>>(
                st->d_moe_down_q4, st->d_moe_down_qscales, st->d_moe_down_qzeros, inner, C, gs, sqrtf(2.0f / (float)inner) * 0.5f);
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else if (n->quant_type == TKM_QUANT_W8A16) {
            int gs = (n->quant_group_size > 0) ? n->quant_group_size :
                     (rt->graph.default_quant_group > 0 ? rt->graph.default_quant_group : 128);
            st->quant_type = TKM_QUANT_W8A16;
            st->quant_group_size = gs;
            st->in_dim  = C;
            st->out_dim = 2 * H;
            alloc_inference_param(base_sgd, NULL, &st->d_W_h, C * (2 * H), sqrtf(1.0f / (float)C), 0.0f);
            int N_qkv = 3 * inner;
            size_t qkv_elems = (size_t)N_qkv * (size_t)C;
            size_t qkv_grp   = (size_t)N_qkv * (size_t)(C / gs);
            CUDA_CHECK(cudaMalloc(&st->d_W_q8,      qkv_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_qscales, qkv_grp   * sizeof(__half)));
            k_w8a16_init_default<<<(int)((qkv_elems + 255) / 256), 256>>>(
                st->d_W_q8, st->d_W_qscales, C, N_qkv, gs, sqrtf(2.0f / (float)C));
            size_t out_elems = (size_t)C * (size_t)inner;
            size_t out_grp   = (size_t)C * (size_t)(inner / gs);
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_q8,      out_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, out_grp   * sizeof(__half)));
            k_w8a16_init_default<<<(int)((out_elems + 255) / 256), 256>>>(
                st->d_moe_down_q8, st->d_moe_down_qscales, inner, C, gs, sqrtf(2.0f / (float)inner));
            CUDA_CHECK(cudaStreamSynchronize(0));
        } else {
            st->in_dim  = C;
            st->out_dim = 2 * H + 4 * inner;
            int wn = st->in_dim * st->out_dim;
            if (train_base) {
                alloc_and_register_param(sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                         wn, sqrtf(2.0f / (float)C), 0.0f);
            } else {
                alloc_inference_param(base_sgd, NULL, &st->d_W_h, wn, sqrtf(2.0f / (float)C), 0.0f);
            }
        }
        if (train_base) {
            alloc_and_register_param(sgd, is_adamw, 0, 1, &st->d_bias, NULL, &st->d_vbias, &st->d_v2bias, &st->d_dbias,
                                     bn, 0.0f, 0.0f);
        } else {
            alloc_inference_param(base_sgd, &st->d_bias, NULL, bn, 0.0f, 0.0f);
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_dbias, (size_t)bn * sizeof(float)));
                CUDA_CHECK(cudaMemset(st->d_dbias, 0, (size_t)bn * sizeof(float)));
            }
        }
        {
            float *hb = (float*)malloc((size_t)bn * sizeof(float));
            if (hb) {
                for (int h = 0; h < H; h++) { hb[h] = -1.0f; hb[H + h] = 2.0f; }
                CUDA_CHECK(cudaMemcpy(st->d_bias, hb, (size_t)bn * sizeof(float), cudaMemcpyHostToDevice));
                free(hb);
            }
        }
        if (n->lora_r > 0) {
            st->lora_r = n->lora_r;
            st->lora_alpha = n->lora_alpha > 0.0f ? n->lora_alpha : (float)n->lora_r;
            float sc = st->lora_alpha / (float)st->lora_r;
            CUDA_CHECK(cudaMalloc(&st->d_lora_scale, sizeof(float)));
            CUDA_CHECK(cudaMemcpy(st->d_lora_scale, &sc, sizeof(float), cudaMemcpyHostToDevice));
            st->lora_slices     = 2;
            st->lora_slice_k[0] = C;     st->lora_slice_n[0] = 3 * inner;
            st->lora_slice_k[1] = inner; st->lora_slice_n[1] = C;
            for (int s = 0; s < 2; s++) {
                int Ks = st->lora_slice_k[s], Ns = st->lora_slice_n[s];
                if (rt->training_enabled) {
                    alloc_and_register_param(sgd, is_adamw, 0, 0,
                                             &st->d_lora_A_master[s], &st->d_lora_A_h[s],
                                             &st->d_lora_vA[s], &st->d_lora_v2A[s], &st->d_lora_dA[s],
                                             Ks * st->lora_r, 1.0f / sqrtf((float)Ks), 0.0f);
                    alloc_and_register_param(sgd, is_adamw, 0, 0,
                                             &st->d_lora_B_master[s], &st->d_lora_B_h[s],
                                             &st->d_lora_vB[s], &st->d_lora_v2B[s], &st->d_lora_dB[s],
                                             st->lora_r * Ns, 0.0f, 0.0f);
                } else {
                    alloc_inference_param(sgd, NULL, &st->d_lora_A_h[s], Ks * st->lora_r, 1.0f / sqrtf((float)Ks), 0.0f);
                    alloc_inference_param(sgd, NULL, &st->d_lora_B_h[s], st->lora_r * Ns, 0.0f, 0.0f);
                }
            }
        }
        int max_r = rows;
        if (rt->graph.batch_size * 8 > max_r) max_r = rt->graph.batch_size * 8;
        if (64 > max_r) max_r = 64;
        st->gdn_max_rows    = max_r;
        st->gdn_state_slots = (rt->graph.batch_size > 64) ? rt->graph.batch_size : 64;
        CUDA_CHECK(cudaMalloc(&st->d_gdn_qkv, (size_t)max_r * (size_t)(3 * inner) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_gdn_ba,  (size_t)max_r * (size_t)(2 * H)     * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&st->d_gdn_o,   (size_t)max_r * (size_t)inner       * sizeof(__half)));
        size_t state_elems = (size_t)st->gdn_state_slots * (size_t)H * (size_t)D * (size_t)D;
        CUDA_CHECK(cudaMalloc(&st->d_gdn_state, state_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(st->d_gdn_state, 0, state_elems * sizeof(float)));
        size_t spec_elems = (size_t)(TKM_MAX_SPEC_DRAFT + 1) * (size_t)rt->graph.batch_size * (size_t)H * (size_t)D * (size_t)D;
        CUDA_CHECK(cudaMalloc(&st->d_gdn_spec_states, spec_elems * sizeof(float)));
        if (rt->training_enabled) {
            int num_chk = (n->W + TKM_GDN_CHK - 1) / TKM_GDN_CHK;
            if (num_chk < 1) num_chk = 1;
            CUDA_CHECK(cudaMalloc(&st->d_gdn_chk_states,
                                  (size_t)rt->graph.batch_size * (size_t)num_chk * (size_t)H * (size_t)D * (size_t)D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_gdn_chunk_ws,
                                  (size_t)rt->graph.batch_size * (size_t)H * (size_t)TKM_GDN_CHK * (size_t)D * (size_t)D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_gdn_dqkv, (size_t)max_r * (size_t)(3 * inner) * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_gdn_dba,  (size_t)max_r * (size_t)(2 * H)     * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_gdn_do,   (size_t)max_r * (size_t)inner       * sizeof(__half)));
        }
    } else if (n->op == OP_MIXPOOL) {
        size_t msz = (size_t)rows * (C / 2) * sizeof(uint16_t);
        CUDA_CHECK(cudaMalloc(&st->d_save_mask, msz));
        CUDA_CHECK(cudaMemset(st->d_save_mask, 0, msz));
    } else if (n->op == OP_GQA_ATTN) {
        size_t lsz = (size_t)rows * n->q_heads * sizeof(float);
        CUDA_CHECK(cudaMalloc(&st->d_save_istd, lsz));
        CUDA_CHECK(cudaMemset(st->d_save_istd, 0, lsz));
    } else if (n->op == OP_GROUPNORM) {
        int G = (n->norm_groups > 0) ? n->norm_groups : 32;
        size_t ssz = 2u * (size_t)rt->graph.batch_size * (size_t)G * sizeof(float);
        CUDA_CHECK(cudaMalloc(&st->d_save_istd, ssz));
        CUDA_CHECK(cudaMemset(st->d_save_istd, 0, ssz));
    } else if (n->op == OP_ADALN) {
        size_t ssz = 2u * (size_t)rows * sizeof(float);
        CUDA_CHECK(cudaMalloc(&st->d_save_istd, ssz));
        CUDA_CHECK(cudaMemset(st->d_save_istd, 0, ssz));
    }

    const TkmOpSpec *spec = tkm_find_spec_by_node(n);
    if (!spec) return;
    uint32_t f = spec->res_flags;
    if ((f & RES_PARAM_BIAS) && !n->no_bias && (n->op != OP_QKNORM || n->q_c > 0)) {
        if (train_base)
            alloc_and_register_param(sgd, is_adamw, 0, 1, &st->d_bias, NULL, &st->d_vbias, &st->d_v2bias, &st->d_dbias, C, 0.0f, 0.0f);
        else {
            alloc_inference_param(base_sgd, &st->d_bias, NULL, C, 0.0f, 0.0f);
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_dbias, (size_t)C * sizeof(float)));
                CUDA_CHECK(cudaMemset(st->d_dbias, 0, (size_t)C * sizeof(float)));
            }
        }
    }
    if ((f & RES_PARAM_WEIGHT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
        float init_w = (n->op == OP_LAYERSCALE || n->op == OP_XATLU ||
                        (n->op == OP_USER_FLUID && n->fval != 0.0f)) ? n->fval : 1.0f;
        if (train_base)
            alloc_and_register_param(sgd, is_adamw, 0, 1, &st->d_w_vec, NULL, &st->d_vw_vec, &st->d_v2w_vec, &st->d_dw_vec, C, 0.0f, init_w);
        else {
            alloc_inference_param(base_sgd, &st->d_w_vec, NULL, C, 0.0f, init_w);
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_dw_vec, (size_t)C * sizeof(float)));
                CUDA_CHECK(cudaMemset(st->d_dw_vec, 0, (size_t)C * sizeof(float)));
            }
        }
    }
    if (f & RES_PARAM_BETA) {
        if (train_base)
            alloc_and_register_param(sgd, is_adamw, 0, 1, &st->d_beta, NULL, &st->d_vbeta, &st->d_v2beta, &st->d_dbeta, C, 0.0f, 0.0f);
        else {
            alloc_inference_param(base_sgd, &st->d_beta, NULL, C, 0.0f, 0.0f);
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_dbeta, (size_t)C * sizeof(float)));
                CUDA_CHECK(cudaMemset(st->d_dbeta, 0, (size_t)C * sizeof(float)));
            }
        }
    }
    if ((f & RES_SAVE_ISTD) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
        size_t istd_elems = (size_t)rows;
        if (n->op == OP_QKNORM) {
            int hd = n->head_dim > 0 ? n->head_dim : 64;
            int nh = (n->q_c > 0 ? (n->q_c + n->k_c) : C) / hd;
            if (nh < 1) nh = 1;
            istd_elems *= (size_t)nh;
        }
        CUDA_CHECK(cudaMalloc(&st->d_save_istd, istd_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(st->d_save_istd, 0, istd_elems * sizeof(float)));
    }
    if ((f & RES_SAVE_XHAT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
        size_t xsz = (size_t)rows * C * sizeof(__half);
        CUDA_CHECK(cudaMalloc(&st->d_save_xhat, xsz));
        CUDA_CHECK(cudaMemset(st->d_save_xhat, 0, xsz));
    }
    if (f & RES_SAVE_MASK) {
        size_t msz = (size_t)rows * (C / 2) * sizeof(uint16_t);
        CUDA_CHECK(cudaMalloc(&st->d_save_mask, msz));
        CUDA_CHECK(cudaMemset(st->d_save_mask, 0, msz));
    }
}

static TkmRuntime *tkm_runtime_ignite_mode(const TkmGraph *g_in, const char *cuda_src, int training_enabled, int strict_ieee) {
    cudaFree(0);
    TkmRuntime *rt = (TkmRuntime*)calloc(1, sizeof(TkmRuntime));
    rt->graph = *g_in;
    tkm_plan_memory_ex(&rt->graph, training_enabled);
    const TkmGraph *g = &rt->graph;
    rt->training_enabled = training_enabled;
    rt->strict_ieee = strict_ieee;
    rt->last_lr = -1.0f;

    CUDA_CHECK(cudaStreamCreateWithFlags(&rt->stream, cudaStreamNonBlocking));
    CUBLAS_CHECK(cublasCreate(&rt->cublas));
    CUBLAS_CHECK(cublasSetStream(rt->cublas, rt->stream));
    CUBLAS_CHECK(cublasSetPointerMode(rt->cublas, CUBLAS_POINTER_MODE_DEVICE));
    CUDA_CHECK(cudaMalloc(&rt->d_cublas_ws, 8 * 1024 * 1024));
    CUDA_CHECK(cudaMemset(rt->d_cublas_ws, 0, 8 * 1024 * 1024));
    CUBLAS_CHECK(cublasSetWorkspace(rt->cublas, rt->d_cublas_ws, 8 * 1024 * 1024));

    size_t full_len = strlen(NVRTC_STANDALONE_PRELUDE) + strlen(cuda_src) + 64;
    char *full_src = (char*)malloc(full_len);
    snprintf(full_src, full_len, "%s\n%s", NVRTC_STANDALONE_PRELUDE, cuda_src);

    nvrtcProgram prog;
    NVRTC_CHECK(nvrtcCreateProgram(&prog, full_src, "tkm_jit_kernels.cu", 0, NULL, NULL));

    int major = 8, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    char arch_opt[32];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", major, minor);
    const char *opts_fast[]   = { arch_opt, "--use_fast_math", "-std=c++14" };
    const char *opts_strict[] = { arch_opt, "-std=c++14" };
    const char **opts = strict_ieee ? opts_strict : opts_fast;
    int num_opts = strict_ieee ? 2 : 3;

    if (nvrtcCompileProgram(prog, num_opts, opts) != NVRTC_SUCCESS) {
        size_t lsz; nvrtcGetProgramLogSize(prog, &lsz);
        char *log = (char*)malloc(lsz); nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "=== NVRTC Compile Log ===\n%s\n", log);
        exit(1);
    }
    size_t ptx_sz; NVRTC_CHECK(nvrtcGetPTXSize(prog, &ptx_sz));
    char *ptx = (char*)malloc(ptx_sz); NVRTC_CHECK(nvrtcGetPTX(prog, ptx));
    NVRTC_CHECK(nvrtcDestroyProgram(&prog));
    free(full_src);

    CU_CHECK(cuModuleLoadDataEx(&rt->nvrtc_mod, ptx, 0, 0, 0));
    free(ptx);

    for (int i = 0; i < g->num_groups; i++) {
        CU_CHECK(cuModuleGetFunction(&rt->fwd_funcs[i], rt->nvrtc_mod, g->groups[i].fwd_sig.func_name));
        CU_CHECK(cuModuleGetFunction(&rt->bwd_funcs[i], rt->nvrtc_mod, g->groups[i].bwd_sig.func_name));
    }

    CUDA_CHECK(cudaMalloc(&rt->d_arena, g->total_arena_bytes > 0 ? g->total_arena_bytes : 256));
    if (training_enabled)
        CUDA_CHECK(cudaMalloc(&rt->d_grad_arena, g->grad_arena_bytes > 0 ? g->grad_arena_bytes : 256));
    CUDA_CHECK(cudaMemset(rt->d_arena,      0, g->total_arena_bytes > 0 ? g->total_arena_bytes : 256));
    if (training_enabled)
        CUDA_CHECK(cudaMemset(rt->d_grad_arena, 0, g->grad_arena_bytes > 0 ? g->grad_arena_bytes : 256));

    size_t in_elems = (size_t)g->batch_size * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    size_t lbl_cap = (size_t)g->batch_size * g->nodes[0].H * g->nodes[0].W;
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead &&
            (g->nodes[i].op == OP_SOFTMAX_CE || g->nodes[i].op == OP_SOFTMAX_FOCAL || g->nodes[i].op == OP_SOFTMAX_MSE)) {
            const TkmNode *lin = &g->nodes[g->nodes[i].in0];
            size_t lr_cnt = (size_t)g->batch_size * lin->H * lin->W;
            if (lr_cnt > lbl_cap) lbl_cap = lr_cnt;
        }
    }
    size_t tok_cap = (size_t)g->batch_size * g->nodes[0].H * g->nodes[0].W;
    CUDA_CHECK(cudaMalloc(&rt->d_input_f32,  in_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(rt->d_input_f32, 0, in_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&rt->d_tokens_i32, tok_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(rt->d_tokens_i32, 0, tok_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&rt->d_labels,     lbl_cap * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(rt->d_labels, 0,   lbl_cap * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&rt->d_labels_i32, lbl_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(rt->d_labels_i32, 0, lbl_cap * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&rt->d_valid_lbl_cnt, sizeof(int)));
    int init_valid = (int)lbl_cap;
    CUDA_CHECK(cudaMemcpy(rt->d_valid_lbl_cnt, &init_valid, sizeof(int), cudaMemcpyHostToDevice));

    size_t max_col = 0;
    size_t max_w4_ws = 0;
    size_t max_lora_ws = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].dead) continue;
        const TkmNode *cn = &g->nodes[i];
        const TkmNode *in0 = (cn->in0 >= 0) ? &g->nodes[cn->in0] : NULL;
        if (cn->op == OP_CONV && in0) {
            int kh = cn->k > 0 ? cn->k : 3;
            size_t csz = (size_t)g->batch_size * cn->H * cn->W * kh * kh * in0->C;
            if (csz > max_col) max_col = csz;
        }
        if (cn->op == OP_CONV1D && (cn->conv_groups <= 1) && in0) {
            int kw = cn->k > 0 ? cn->k : 3;
            size_t csz = (size_t)g->batch_size * cn->W * kw * in0->C;
            if (csz > max_col) max_col = csz;
        }
        if (cn->op == OP_GATED_DELTANET && in0) {
            int inner = cn->q_heads * cn->head_dim;
            if (cn->quant_type == TKM_QUANT_W4A16 || cn->quant_type == TKM_QUANT_W8A16) {
                size_t n1 = 3u * (size_t)inner;
                if (n1 > TKM_DEQUANT_N_TILE) n1 = TKM_DEQUANT_N_TILE;
                size_t w1 = (size_t)in0->C * n1;
                size_t w2 = (size_t)inner * ((size_t)cn->C > TKM_DEQUANT_N_TILE ? TKM_DEQUANT_N_TILE : (size_t)cn->C);
                if (w1 > max_w4_ws) max_w4_ws = w1;
                if (w2 > max_w4_ws) max_w4_ws = w2;
            }
            if (cn->lora_r > 0) {
                int mr = g->batch_size * cn->H * cn->W;
                if (64 > mr) mr = 64;
                size_t lsz = (size_t)mr * (size_t)cn->lora_r;
                if (lsz > max_lora_ws) max_lora_ws = lsz;
            }
        }
        if (cn->op == OP_MOE_FFN && in0) {
            int D = cn->moe_interm, S = cn->moe_shared_interm;
            if (cn->quant_type == TKM_QUANT_W4A16 || cn->quant_type == TKM_QUANT_W8A16) {
                size_t mx_d = (size_t)(2 * (D > S ? D : S));
                if (mx_d > TKM_DEQUANT_N_TILE) mx_d = TKM_DEQUANT_N_TILE;
                size_t w1 = (size_t)in0->C * mx_d;
                size_t w2 = (size_t)(D > S ? D : S) * (size_t)in0->C;
                if (w1 > max_w4_ws) max_w4_ws = w1;
                if (w2 > max_w4_ws) max_w4_ws = w2;
            }
            if (cn->lora_r > 0) {
                int mr = g->batch_size * cn->H * cn->W;
                if (64 > mr) mr = 64;
                size_t lsz = (size_t)mr * (size_t)cn->lora_r;
                if (lsz > max_lora_ws) max_lora_ws = lsz;
            }
        }
        if ((cn->op == OP_FC || cn->op == OP_FC_TWIN_FUSED || cn->op == OP_FC_QKV_FUSED) && in0) {
            if (cn->quant_type == TKM_QUANT_W4A16 || cn->quant_type == TKM_QUANT_W8A16) {
                int need_ws = 1;
                if (cn->quant_type == TKM_QUANT_W4A16 && !training_enabled) {
                    int max_rows = g->batch_size * cn->H * cn->W;
                    if (max_rows <= 256) need_ws = 0;
                } else if (cn->quant_type == TKM_QUANT_W8A16 && !training_enabled) {
                    int max_rows = g->batch_size * cn->H * cn->W;
                    if (max_rows <= 8) need_ws = 0;
                }
                if (need_ws) {
                    size_t tile_n = ((size_t)cn->C > TKM_DEQUANT_N_TILE) ? TKM_DEQUANT_N_TILE : (size_t)cn->C;
                    size_t wsz = (size_t)in0->C * tile_n;
                    if (wsz > max_w4_ws) max_w4_ws = wsz;
                }
            }
            if (cn->lora_r > 0) {
                size_t lsz = (size_t)g->batch_size * cn->H * cn->W * (size_t)cn->lora_r;
                if (lsz > max_lora_ws) max_lora_ws = lsz;
            }
        }
    }
    if (max_col > 0) CUDA_CHECK(cudaMalloc(&rt->d_col_ws, max_col * sizeof(__half)));
    if (max_w4_ws > 0) {
        rt->w4_dequant_ws_elems = max_w4_ws;
        CUDA_CHECK(cudaMalloc(&rt->d_w4_dequant_ws, max_w4_ws * sizeof(__half)));
        CUDA_CHECK(cudaMemset(rt->d_w4_dequant_ws, 0, max_w4_ws * sizeof(__half)));
    }
    if (max_lora_ws > 0) {
        rt->lora_tmp_ws_elems = max_lora_ws;
        CUDA_CHECK(cudaMalloc(&rt->d_lora_tmp_ws, max_lora_ws * sizeof(__half)));
        CUDA_CHECK(cudaMemset(rt->d_lora_tmp_ws, 0, max_lora_ws * sizeof(__half)));
        if (training_enabled) {
            CUDA_CHECK(cudaMalloc(&rt->d_lora_dtmp_ws, max_lora_ws * sizeof(__half)));
            CUDA_CHECK(cudaMemset(rt->d_lora_dtmp_ws, 0, max_lora_ws * sizeof(__half)));
        }
    }

    float one = 1.0f, zero = 0.0f, init_lr = 1e-3f;
    uint32_t init_seed = 0x13579BDFu;
    CUDA_CHECK(cudaMalloc(&rt->d_one,  sizeof(float))); CUDA_CHECK(cudaMemcpy(rt->d_one,  &one,     sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&rt->d_zero, sizeof(float))); CUDA_CHECK(cudaMemcpy(rt->d_zero, &zero,    sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&rt->d_zero_i32, sizeof(int32_t))); CUDA_CHECK(cudaMemset(rt->d_zero_i32, 0, sizeof(int32_t)));
    {
        int seq_init = (g->nodes[0].H * g->nodes[0].W > 0) ? (g->nodes[0].H * g->nodes[0].W) : 1;
        rt->mrope_pos_cap = 4 + 3 * (size_t)g->batch_size * (size_t)seq_init;
        if (rt->mrope_pos_cap < 16) rt->mrope_pos_cap = 16;
        CUDA_CHECK(cudaMalloc(&rt->d_mrope_pos, rt->mrope_pos_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(rt->d_mrope_pos, 0, rt->mrope_pos_cap * sizeof(int32_t)));
    }
    {
        int emb_dim = 0;
        for (int i = 1; i < g->num_nodes; i++) {
            if (!g->nodes[i].dead && g->nodes[i].op == OP_EMBEDDING && g->nodes[i].vocab_size > 0) {
                emb_dim = g->nodes[i].C;
                break;
            }
        }
        if (emb_dim > 0) {
            size_t mm_rows = (size_t)g->batch_size * (size_t)(g->nodes[0].H * g->nodes[0].W);
            if (mm_rows < 1) mm_rows = 1;
            rt->mm_train_emb_dim = emb_dim;
            CUDA_CHECK(cudaMalloc(&rt->d_mm_train_ctrl, 2 * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(rt->d_mm_train_ctrl, 0, 2 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&rt->d_mm_train_slots, mm_rows * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(rt->d_mm_train_slots, 0xFF, mm_rows * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&rt->d_mm_train_embeds_h, mm_rows * (size_t)emb_dim * sizeof(__half)));
            CUDA_CHECK(cudaMemset(rt->d_mm_train_embeds_h, 0, mm_rows * (size_t)emb_dim * sizeof(__half)));
            if (training_enabled) {
                CUDA_CHECK(cudaMalloc(&rt->d_mm_train_grads_f32, mm_rows * (size_t)emb_dim * sizeof(float)));
                CUDA_CHECK(cudaMemset(rt->d_mm_train_grads_f32, 0, mm_rows * (size_t)emb_dim * sizeof(float)));
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&rt->d_lr,   sizeof(float))); CUDA_CHECK(cudaMemcpy(rt->d_lr,   &init_lr, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&rt->d_loss_buf, sizeof(float))); CUDA_CHECK(cudaMemset(rt->d_loss_buf, 0, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&rt->d_corr_buf, sizeof(int)));   CUDA_CHECK(cudaMemset(rt->d_corr_buf, 0, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&rt->d_seed,     sizeof(uint32_t)));
    TkmOptState init_opt = { 0.0, 0, 0, 0u, 0u,
                             (g->opt.init_loss_scale > 0.0f) ? g->opt.init_loss_scale : 1.0f,
                             1.0f };
    CUDA_CHECK(cudaMalloc(&rt->d_opt_state, sizeof(TkmOptState)));
    CUDA_CHECK(cudaMemcpy(rt->d_opt_state, &init_opt, sizeof(TkmOptState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMallocHost(&rt->h_pin_loss, sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&rt->h_pin_lr, sizeof(float)));
    *rt->h_pin_loss = 0.0f;
    *rt->h_pin_lr = init_lr;
    CUDA_CHECK(cudaMemcpy(rt->d_seed, &init_seed, sizeof(uint32_t), cudaMemcpyHostToDevice));
    {
        int has_time_emb = 0, max_cond_d = 0;
        size_t mse_elems = 0;
        for (int i = 1; i < g->num_nodes; i++) {
            const TkmNode *nd = &g->nodes[i];
            if (nd->dead) continue;
            if (nd->op == OP_TIME_EMBED) {
                has_time_emb = 1;
                if (nd->is_ext_cond && nd->C > max_cond_d) max_cond_d = nd->C;
            } else if (nd->op == OP_MSE_LOSS) {
                const TkmNode *in0 = &g->nodes[nd->in0];
                size_t el = (size_t)g->batch_size * (size_t)in0->H * (size_t)in0->W * (size_t)in0->C;
                if (el > mse_elems) mse_elems = el;
            }
        }
        if (has_time_emb && g->batch_size > 0) {
            CUDA_CHECK(cudaMalloc(&rt->d_diff_timesteps_f32, (size_t)g->batch_size * sizeof(float)));
            float *hts = (float*)malloc((size_t)g->batch_size * sizeof(float));
            if (hts) {
                for (int b = 0; b < g->batch_size; b++) hts[b] = (float)((b + 1) * 100);
                CUDA_CHECK(cudaMemcpy(rt->d_diff_timesteps_f32, hts, (size_t)g->batch_size * sizeof(float), cudaMemcpyHostToDevice));
                free(hts);
            }
        }
        if (max_cond_d > 0 && g->batch_size > 0) {
            rt->diff_cond_dim = max_cond_d;
            CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_active, sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(rt->d_diff_cond_active, 0, sizeof(int32_t)));
            size_t ce = (size_t)g->batch_size * (size_t)max_cond_d;
            CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_h, ce * sizeof(__half)));
            CUDA_CHECK(cudaMemset(rt->d_diff_cond_h, 0, ce * sizeof(__half)));
            if (training_enabled) {
                CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_grad_f32, ce * sizeof(float)));
                CUDA_CHECK(cudaMemset(rt->d_diff_cond_grad_f32, 0, ce * sizeof(float)));
            }
        }
        if (mse_elems > 0) {
            rt->target_elems_cap = mse_elems;
            CUDA_CHECK(cudaMalloc(&rt->d_target_f32, mse_elems * sizeof(float)));
            CUDA_CHECK(cudaMemset(rt->d_target_f32, 0, mse_elems * sizeof(float)));
        }
    }

    memset(&rt->h_sgd, 0, sizeof(SgdTensorList));
    for (int i = 0; i < g->num_nodes; i++) {
        if (rt->graph.nodes[i].C == 0 && rt->graph.nodes[i].in0 >= 0) {
            int p_id = rt->graph.nodes[i].in0;
            rt->graph.nodes[i].H = rt->graph.nodes[p_id].H;
            rt->graph.nodes[i].W = rt->graph.nodes[p_id].W;
            rt->graph.nodes[i].C = (rt->graph.nodes[p_id].c_out > 0) ? rt->graph.nodes[p_id].c_out : rt->graph.nodes[p_id].C;
        }
        init_node_resources(rt, &rt->h_sgd, i);
    }
    rt->total_sgd_elems = rt->h_sgd.offset[rt->h_sgd.count];
    CUDA_CHECK(cudaMalloc(&rt->d_sgd, sizeof(SgdTensorList)));
    CUDA_CHECK(cudaMemcpy(rt->d_sgd, &rt->h_sgd, sizeof(SgdTensorList), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    if (!training_enabled) {
        int want_offload = 0;
        for (int i = 1; i < rt->graph.num_nodes; i++) {
            if (!rt->graph.nodes[i].dead && rt->graph.nodes[i].op == OP_MOE_FFN && rt->graph.nodes[i].moe_host_offload) {
                want_offload = 1;
                break;
            }
        }
        if (want_offload) tkm_runtime_enable_moe_host_offload(rt, 1);
    }

    printf("  [TKM GPU Engine] Ignited %d NVRTC Kernels | %d Learnable Tensors (%d params) | %.2f MB Arena\n",
           g->num_groups * 2, rt->h_sgd.count, rt->total_sgd_elems, g->total_arena_bytes / (1024.0 * 1024.0));
    return rt;
}

extern "C" TkmRuntime *tkm_runtime_ignite_ex(const TkmGraph *g, const char *cuda_src, int training_enabled, int strict_ieee) {
    return tkm_runtime_ignite_mode(g, cuda_src, training_enabled, strict_ieee);
}

TkmRuntime *tkm_runtime_ignite(const TkmGraph *g, const char *cuda_src) {
    return tkm_runtime_ignite_mode(g, cuda_src, 1, 0);
}

TkmRuntime *tkm_runtime_ignite_inference(const TkmGraph *g, const char *cuda_src) {
    return tkm_runtime_ignite_mode(g, cuda_src, 0, 0);
}

static void *resolve_arg_ptr(TkmRuntime *rt, const TkmKernelArg *a) {
    int nid = a->node_id;
    const TkmNode *n = (nid >= 0) ? &rt->graph.nodes[nid] : NULL;
    switch (a->kind) {
        case KARG_IN_MAIN:
        case KARG_OUT_MAIN:
        case KARG_BRANCH_IN:   return rt->d_arena      + (n ? n->out_offset : 0);
        case KARG_DOUT_MAIN:
        case KARG_DIN_MAIN:
        case KARG_DBRANCH_OUT: return rt->d_grad_arena + (n ? n->grad_offset : 0);
        case KARG_BIAS:        return rt->nstate[nid].d_bias;
        case KARG_DBIAS:       return rt->nstate[nid].d_dbias;
        case KARG_WEIGHT_VEC:  return rt->nstate[nid].d_w_vec;
        case KARG_DWEIGHT_VEC: return rt->nstate[nid].d_dw_vec;
        case KARG_BETA:        return rt->nstate[nid].d_beta;
        case KARG_DBETA:       return rt->nstate[nid].d_dbeta;
        case KARG_SAVE_ISTD:   return rt->nstate[nid].d_save_istd;
        case KARG_SAVE_XHAT:   return rt->nstate[nid].d_save_xhat;
        case KARG_SAVE_MASK:   return rt->nstate[nid].d_save_mask;
        case KARG_STEP_SEED:   return rt->d_seed;
        case KARG_POS_OFFSET:  return (rt->kv.enabled && rt->kv.prefill_active) ? rt->kv.d_kv_pos : rt->d_zero_i32;
        case KARG_MROPE_POS:   return rt->d_mrope_pos ? (void*)rt->d_mrope_pos : (void*)rt->d_zero_i32;
        default:               return NULL;
    }
}

static void launch_plasma_sig(TkmRuntime *rt, CUfunction fn, const TkmKernelSig *sig) {
    void *ptrs[TKM_MAX_KARGS];
    void *kargs[TKM_MAX_KARGS];
    for (int i = 0; i < sig->num_args; i++) {
        ptrs[i]  = resolve_arg_ptr(rt, &sig->args[i]);
        kargs[i] = (void*)&ptrs[i];
    }
    CU_CHECK(cuLaunchKernel(fn, sig->grid_x, 1, 1, sig->block_x, 1, 1, 0, (CUstream)rt->stream, kargs, NULL));
}

static void exec_fc_or_quant_lora_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
                                         int rows, const int32_t *d_active_rows,
                                         const void *in_ptr, void *out_ptr) {
    const NodeGpuState *st = &rt->nstate[nid];
    int K = st->in_dim, N_out = st->out_dim;
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (rows == 1 && !d_active_rows) {
            dim3 g4((N_out + 7) / 8, 1);
            k_w4a16_gemv_fwd_h<<<g4, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                (__half*)out_ptr, 1, K, N_out, st->quant_group_size);
        } else if (rows <= 8) {
            k_w4a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                (__half*)out_ptr, d_active_rows, rows, K, N_out, st->quant_group_size);
        } else if (rows <= 256) {
            dim3 gwm((N_out + 63) / 64, (rows + 31) / 32);
            k_w4a16_wmma_gemm_fwd_h<<<gwm, 128, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                (__half*)out_ptr, rows, K, N_out, st->quant_group_size);
        } else {
            int gs = st->quant_group_size;
            int K8 = K >> 3;
            int ng = K / gs;
            for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
                int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
                dim3 gd((cur_n + 255) / 256, K8);
                k_w4a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                    st->d_W_q4 + (size_t)n0 * (size_t)K8,
                    st->d_W_qscales + (size_t)n0 * (size_t)ng,
                    st->d_W_qzeros + (size_t)n0 * (size_t)ng,
                    rt->d_w4_dequant_ws, K, cur_n, gs);
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cur_n, rows, K, rt->d_one,
                    rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                    in_ptr, CUDA_R_16F, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, CUDA_R_16F, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (st->quant_type == TKM_QUANT_W8A16) {
        if (rows == 1 && !d_active_rows) {
            dim3 g8((N_out + 7) / 8, 1);
            k_w8a16_gemv_fwd_h<<<g8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q8, st->d_W_qscales,
                (__half*)out_ptr, 1, K, N_out, st->quant_group_size);
        } else if (rows <= 8) {
            k_w8a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q8, st->d_W_qscales,
                (__half*)out_ptr, d_active_rows, rows, K, N_out, st->quant_group_size);
        } else {
            int gs = st->quant_group_size;
            int ng = K / gs;
            for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
                int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
                dim3 gd((cur_n + 255) / 256, K >> 3);
                k_w8a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                    st->d_W_q8 + (size_t)n0 * (size_t)K,
                    st->d_W_qscales + (size_t)n0 * (size_t)ng,
                    rt->d_w4_dequant_ws, K, cur_n, gs);
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cur_n, rows, K, rt->d_one,
                    rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                    in_ptr, CUDA_R_16F, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, CUDA_R_16F, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (n->op == OP_FC && n->tie_nid >= 0) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_out, rows, K, rt->d_one,
            st->d_W_h, CUDA_R_16F, K,
            in_ptr, CUDA_R_16F, K,
            rt->d_zero, out_ptr, CUDA_R_16F, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            N_out, rows, K, rt->d_one,
            st->d_W_h, CUDA_R_16F, N_out,
            in_ptr, CUDA_R_16F, K,
            rt->d_zero, out_ptr, CUDA_R_16F, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (st->lora_r > 0 && st->lora_slices > 0 && rt->d_lora_tmp_ws) {
        int r = st->lora_r;
        int col_off = 0;
        for (int s = 0; s < st->lora_slices; s++) {
            int Ns = st->lora_slice_n[s];
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, rows, K, rt->d_one,
                st->d_lora_A_h[s], CUDA_R_16F, r,
                in_ptr, CUDA_R_16F, K,
                rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                Ns, rows, r, st->d_lora_scale,
                st->d_lora_B_h[s], CUDA_R_16F, Ns,
                rt->d_lora_tmp_ws, CUDA_R_16F, r,
                rt->d_one, ((__half*)out_ptr) + col_off, CUDA_R_16F, N_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            col_off += Ns;
        }
    }
}

static void exec_fc_or_quant_lora_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                      int rows, const void *in_ptr, void *out_ptr) {
    exec_fc_or_quant_lora_fwd_ex(rt, nid, n, rows, NULL, in_ptr, out_ptr);
}

static void exec_raw_quant_proj_fwd(TkmRuntime *rt, int quant_type, int gs,
                                    const uint32_t *d_q4, const int8_t *d_q8,
                                    const __half *d_sc, const uint8_t *d_zp,
                                    int rows, const int32_t *d_active_rows,
                                    int K, int N_out, const void *in_ptr, void *out_ptr) {
    if (quant_type == TKM_QUANT_W4A16) {
        if (rows == 1 && !d_active_rows) {
            dim3 g4((N_out + 7) / 8, 1);
            k_w4a16_gemv_fwd_h<<<g4, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr, 1, K, N_out, gs);
        } else if (rows <= 8) {
            k_w4a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr, d_active_rows, rows, K, N_out, gs);
        } else if (rows <= 256) {
            dim3 gwm((N_out + 63) / 64, (rows + 31) / 32);
            k_w4a16_wmma_gemm_fwd_h<<<gwm, 128, 0, rt->stream>>>(
                (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr, rows, K, N_out, gs);
        } else {
            int K8 = K >> 3, ng = K / gs;
            for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
                int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
                dim3 gd((cur_n + 255) / 256, K8);
                k_w4a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                    d_q4 + (size_t)n0 * (size_t)K8, d_sc + (size_t)n0 * (size_t)ng,
                    d_zp + (size_t)n0 * (size_t)ng, rt->d_w4_dequant_ws, K, cur_n, gs);
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cur_n, rows, K, rt->d_one,
                    rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                    in_ptr, CUDA_R_16F, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, CUDA_R_16F, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (quant_type == TKM_QUANT_W8A16) {
        if (rows == 1 && !d_active_rows) {
            dim3 g8((N_out + 7) / 8, 1);
            k_w8a16_gemv_fwd_h<<<g8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, d_q8, d_sc, (__half*)out_ptr, 1, K, N_out, gs);
        } else if (rows <= 8) {
            k_w8a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, d_q8, d_sc, (__half*)out_ptr, d_active_rows, rows, K, N_out, gs);
        } else {
            int ng = K / gs;
            for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
                int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
                dim3 gd((cur_n + 255) / 256, K >> 3);
                k_w8a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                    d_q8 + (size_t)n0 * (size_t)K, d_sc + (size_t)n0 * (size_t)ng,
                    rt->d_w4_dequant_ws, K, cur_n, gs);
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cur_n, rows, K, rt->d_one,
                    rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                    in_ptr, CUDA_R_16F, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, CUDA_R_16F, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }
}

static void exec_raw_quant_proj_bwd_dx(TkmRuntime *rt, int quant_type, int gs,
                                       const uint32_t *d_q4, const int8_t *d_q8,
                                       const __half *d_sc, const uint8_t *d_zp,
                                       int rows, int K, int N_out,
                                       const void *dout, void *din, const float *din_beta) {
    if (quant_type == TKM_QUANT_W4A16) {
        int K8 = K >> 3, ng = K / gs;
        for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
            int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
            dim3 gd((cur_n + 255) / 256, K8);
            k_w4a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                d_q4 + (size_t)n0 * (size_t)K8, d_sc + (size_t)n0 * (size_t)ng,
                d_zp + (size_t)n0 * (size_t)ng, rt->d_w4_dequant_ws, K, cur_n, gs);
            const float *bt = (n0 == 0) ? din_beta : rt->d_one;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, cur_n, rt->d_one,
                rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                ((const __half*)dout) + n0, CUDA_R_16F, N_out,
                bt, din, CUDA_R_16F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else if (quant_type == TKM_QUANT_W8A16) {
        int ng = K / gs;
        for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
            int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
            dim3 gd((cur_n + 255) / 256, K >> 3);
            k_w8a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                d_q8 + (size_t)n0 * (size_t)K, d_sc + (size_t)n0 * (size_t)ng,
                rt->d_w4_dequant_ws, K, cur_n, gs);
            const float *bt = (n0 == 0) ? din_beta : rt->d_one;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, cur_n, rt->d_one,
                rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                ((const __half*)dout) + n0, CUDA_R_16F, N_out,
                bt, din, CUDA_R_16F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

static void exec_conv1d_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                            int B_run, int T_run, int T_cap,
                            const int32_t *d_active_len, const int32_t *d_seq_slots,
                            int stateful, int spec_mode,
                            const void *in_ptr, void *out_ptr) {
    const NodeGpuState *st = &rt->nstate[nid];
    int in_c   = rt->graph.nodes[n->in0].C;
    int kw     = n->k > 0 ? n->k : 3;
    int stride = n->s > 0 ? n->s : 1;
    int groups = n->conv_groups > 0 ? n->conv_groups : 1;
    if (stateful && n->causal) {
        if (spec_mode && kw > 1 && st->d_conv1d_spec_in) {
            CUDA_CHECK(cudaMemcpyAsync(st->d_conv1d_spec_in, in_ptr,
                                       (size_t)B_run * (size_t)T_cap * (size_t)in_c * sizeof(__half),
                                       cudaMemcpyDeviceToDevice, rt->stream));
        }
        int tot = B_run * T_run * n->C;
        k_conv1d_causal_state_fwd_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, st->d_W_h, st->d_conv1d_state,
            d_seq_slots, d_active_len, (__half*)out_ptr,
            B_run, T_run, T_cap, in_c, n->C, kw, groups, !spec_mode);
        if (!spec_mode && kw > 1 && st->d_conv1d_state) {
            int ctot = B_run * in_c;
            k_conv1d_causal_state_commit_h<<<(ctot + 255) / 256, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_conv1d_state, d_seq_slots, NULL,
                B_run, T_run, T_cap, in_c, kw - 1);
        }
        return;
    }
    int W_in  = rt->graph.nodes[n->in0].W;
    int W_out = n->W;
    int pad_l = n->causal ? (kw - 1) : n->p;
    if (groups == 1) {
        int col_elems = B_run * W_out * in_c;
        k_im2col_1d_h<<<(col_elems + 255) / 256, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, rt->d_col_ws, B_run, W_in, in_c, W_out, kw, stride, pad_l);
        int K = st->in_dim, N_out = st->out_dim;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            N_out, B_run * W_out, K, rt->d_one,
            st->d_W_h, CUDA_R_16F, N_out,
            rt->d_col_ws, CUDA_R_16F, K,
            rt->d_zero, out_ptr, CUDA_R_16F, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        int tot = B_run * W_out * n->C;
        k_conv1d_grouped_fwd_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, st->d_W_h, (__half*)out_ptr,
            B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups);
    }
}

static void exec_conv1d_bwd(TkmRuntime *rt, int nid, const TkmNode *n, int B_run,
                            const void *in_act, const void *dout, void *din, int accum_param) {
    NodeGpuState *st = &rt->nstate[nid];
    const TkmNode *in0 = &rt->graph.nodes[n->in0];
    int in_c   = in0->C;
    int kw     = n->k > 0 ? n->k : 3;
    int stride = n->s > 0 ? n->s : 1;
    int groups = n->conv_groups > 0 ? n->conv_groups : 1;
    int W_in   = in0->W;
    int W_out  = n->W;
    int pad_l  = n->causal ? (kw - 1) : n->p;
    int rows   = B_run * W_out;
    const float *beta_p = accum_param ? rt->d_one : rt->d_zero;
    if (groups == 1) {
        int K = st->in_dim, N_out = st->out_dim;
        if (st->d_dW) {
            int col_elems = B_run * W_out * in_c;
            k_im2col_1d_h<<<(col_elems + 255) / 256, 256, 0, rt->stream>>>(
                (const __half*)in_act, rt->d_col_ws, B_run, W_in, in_c, W_out, kw, stride, pad_l);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                N_out, K, rows, rt->d_one,
                dout, CUDA_R_16F, N_out, rt->d_col_ws, CUDA_R_16F, K,
                beta_p, st->d_dW, CUDA_R_32F, N_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (din && in0->cat != CAT_COORD) {
            int in_elems = B_run * W_in * in_c;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, N_out, rt->d_one,
                st->d_W_h, CUDA_R_16F, N_out, dout, CUDA_R_16F, N_out,
                rt->d_zero, rt->d_col_ws, CUDA_R_16F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_col2im_1d_h<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_col_ws, (__half*)din, B_run, W_in, in_c, W_out, kw, stride, pad_l);
        }
    } else {
        if (st->d_dW) {
            int dw_tot = st->in_dim * st->out_dim;
            k_conv1d_grouped_bwd_dw_h<<<(dw_tot + 255) / 256, 256, 0, rt->stream>>>(
                (const __half*)in_act, (const __half*)dout, st->d_dW,
                B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups, accum_param);
        }
        if (din && in0->cat != CAT_COORD) {
            int dx_tot = B_run * W_in * in_c;
            k_conv1d_grouped_bwd_dx_h<<<(dx_tot + 255) / 256, 256, 0, rt->stream>>>(
                (const __half*)dout, st->d_W_h, (__half*)din,
                B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups);
        }
    }
}

static void project_cross_kv_node(TkmRuntime *rt, int nid, const TkmNode *n,
                                  const __half *ctx_ptr, int B_run, int kv_len) {
    NodeGpuState *st = &rt->nstate[nid];
    int C     = n->C;
    int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : C;
    int hd    = n->head_dim > 0 ? n->head_dim : 64;
    int qh    = n->q_heads;
    int kvh   = n->kv_heads > 0 ? n->kv_heads : qh;
    int Q_dim = qh * hd, KV_dim = kvh * hd;
    const __half *W_k = st->d_W_h + (size_t)C * (size_t)Q_dim;
    const __half *W_v = W_k + (size_t)C_ctx * (size_t)KV_dim;
    int kv_rows = B_run * kv_len;
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        KV_dim, kv_rows, C_ctx, rt->d_one,
        W_k, CUDA_R_16F, KV_dim, ctx_ptr, CUDA_R_16F, C_ctx,
        rt->d_zero, st->d_cross_k, CUDA_R_16F, KV_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        KV_dim, kv_rows, C_ctx, rt->d_one,
        W_v, CUDA_R_16F, KV_dim, ctx_ptr, CUDA_R_16F, C_ctx,
        rt->d_zero, st->d_cross_v, CUDA_R_16F, KV_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (st->d_bias) {
        const float *b_k = st->d_bias + Q_dim;
        const float *b_v = b_k + KV_dim;
        int tot = kv_rows * KV_dim;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_k, b_k, NULL, kv_rows, KV_dim);
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_v, b_v, NULL, kv_rows, KV_dim);
    }
}

static void exec_cross_attn_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                int B_run, int q_len_cap, const int32_t *d_active_q_rows,
                                int save_for_bwd, const void *in_ptr, void *out_ptr) {
    NodeGpuState *st = &rt->nstate[nid];
    int C     = n->C;
    int C_ctx = n->ctx_dim > 0 ? n->ctx_dim : C;
    int hd    = n->head_dim > 0 ? n->head_dim : 64;
    int qh    = n->q_heads;
    int kvh   = n->kv_heads > 0 ? n->kv_heads : qh;
    int Q_dim = qh * hd, KV_dim = kvh * hd;
    int q_rows = B_run * q_len_cap;

    const __half *W_q = st->d_W_h;
    const __half *W_o = W_q + (size_t)C * (size_t)Q_dim + 2u * (size_t)C_ctx * (size_t)KV_dim;

    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        Q_dim, q_rows, C, rt->d_one,
        W_q, CUDA_R_16F, Q_dim, in_ptr, CUDA_R_16F, C,
        rt->d_zero, st->d_cross_q, CUDA_R_16F, Q_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (st->d_bias) {
        int tot = q_rows * Q_dim;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_bias, d_active_q_rows, q_rows, Q_dim);
    }

    int kv_len_fb = rt->cross_ctx_active ? rt->cross_ctx_len : q_len_cap;
    const int32_t *d_kv_len = rt->cross_ctx_active ? rt->d_cross_ctx_len : NULL;
    if (save_for_bwd || !rt->cross_ctx_active) {
        const __half *ctx_src = rt->cross_ctx_active ? rt->d_cross_ctx_h : (const __half*)in_ptr;
        project_cross_kv_node(rt, nid, n, ctx_src, B_run, kv_len_fb);
    }

    int total_warps = q_rows * qh;
    float sc = 1.0f / sqrtf((float)hd);
    if (hd <= 128) {
        k_cross_attn_fwd_h<<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, sc);
    } else if (hd <= 192) {
        k_v12_spatial_attn_fwd_h<6><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc);
    } else {
        k_v12_spatial_attn_fwd_h<16><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc);
    }

    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        C, q_rows, Q_dim, rt->d_one,
        W_o, CUDA_R_16F, C, st->d_cross_o, CUDA_R_16F, Q_dim,
        rt->d_zero, out_ptr, CUDA_R_16F, C,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (st->d_bias) {
        const float *b_o = st->d_bias + Q_dim + 2 * KV_dim;
        int tot = q_rows * C;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            (__half*)out_ptr, b_o, d_active_q_rows, q_rows, C);
    }
}

static void exec_cross_attn_bwd(TkmRuntime *rt, int nid, const TkmNode *n, int B_run,
                                const void *in_act, const void *dout, void *din, int accum_param) {
    NodeGpuState *st = &rt->nstate[nid];
    int C      = n->C;
    int C_ctx  = n->ctx_dim > 0 ? n->ctx_dim : C;
    int hd     = n->head_dim > 0 ? n->head_dim : 64;
    int qh     = n->q_heads;
    int kvh    = n->kv_heads > 0 ? n->kv_heads : qh;
    int Q_dim  = qh * hd, KV_dim = kvh * hd;
    int q_len  = n->H * n->W;
    int q_rows = B_run * q_len;
    int kv_len = rt->cross_ctx_active ? rt->cross_ctx_len : q_len;
    int kv_rows = B_run * kv_len;
    const float *beta_p = accum_param ? rt->d_one : rt->d_zero;

    const __half *W_q = st->d_W_h;
    const __half *W_k = W_q + (size_t)C * (size_t)Q_dim;
    const __half *W_v = W_k + (size_t)C_ctx * (size_t)KV_dim;
    const __half *W_o = W_v + (size_t)C_ctx * (size_t)KV_dim;
    const __half *ctx_act = rt->cross_ctx_active ? rt->d_cross_ctx_h : (const __half*)in_act;

    if (st->d_dbias) {
        float *db_o = st->d_dbias + Q_dim + 2 * KV_dim;
        k_reduce_bias_bwd_h<<<(C + 255) / 256, 256, 0, rt->stream>>>(
            (const __half*)dout, db_o, q_rows, C, accum_param);
    }
    if (st->d_dW) {
        float *dW_o = st->d_dW + (size_t)C * (size_t)Q_dim + 2u * (size_t)C_ctx * (size_t)KV_dim;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            C, Q_dim, q_rows, rt->d_one,
            dout, CUDA_R_16F, C, st->d_cross_o, CUDA_R_16F, Q_dim,
            beta_p, dW_o, CUDA_R_32F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        Q_dim, q_rows, C, rt->d_one,
        W_o, CUDA_R_16F, C, dout, CUDA_R_16F, C,
        rt->d_zero, st->d_cross_do, CUDA_R_16F, Q_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    float sc = 1.0f / sqrtf((float)hd);
    int q_warps  = q_rows * qh;
    int kv_warps = kv_rows * kvh;
    if (hd <= 128) {
        k_cross_attn_bwd_dq_h<<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, B_run, q_len, kv_len, qh, kvh, hd, sc);
        k_cross_attn_bwd_dkv_h<<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, B_run, q_len, kv_len, qh, kvh, hd, sc);
    } else if (hd <= 192) {
        k_v12_spatial_attn_bwd_dq_h<6><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0);
        k_v12_spatial_attn_bwd_dkv_h<6><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0);
    } else {
        k_v12_spatial_attn_bwd_dq_h<16><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0);
        k_v12_spatial_attn_bwd_dkv_h<16><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0);
    }

    if (st->d_dbias) {
        k_reduce_bias_bwd_h<<<(Q_dim  + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_dq, st->d_dbias,                     q_rows,  Q_dim,  accum_param);
        k_reduce_bias_bwd_h<<<(KV_dim + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_dk, st->d_dbias + Q_dim,             kv_rows, KV_dim, accum_param);
        k_reduce_bias_bwd_h<<<(KV_dim + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_dv, st->d_dbias + Q_dim + KV_dim,    kv_rows, KV_dim, accum_param);
    }
    if (st->d_dW) {
        float *dW_q = st->d_dW;
        float *dW_k = dW_q + (size_t)C * (size_t)Q_dim;
        float *dW_v = dW_k + (size_t)C_ctx * (size_t)KV_dim;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            Q_dim, C, q_rows, rt->d_one,
            st->d_cross_dq, CUDA_R_16F, Q_dim, in_act, CUDA_R_16F, C,
            beta_p, dW_q, CUDA_R_32F, Q_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            KV_dim, C_ctx, kv_rows, rt->d_one,
            st->d_cross_dk, CUDA_R_16F, KV_dim, ctx_act, CUDA_R_16F, C_ctx,
            beta_p, dW_k, CUDA_R_32F, KV_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            KV_dim, C_ctx, kv_rows, rt->d_one,
            st->d_cross_dv, CUDA_R_16F, KV_dim, ctx_act, CUDA_R_16F, C_ctx,
            beta_p, dW_v, CUDA_R_32F, KV_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (din && rt->graph.nodes[n->in0].cat != CAT_COORD) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C, q_rows, Q_dim, rt->d_one,
            W_q, CUDA_R_16F, Q_dim, st->d_cross_dq, CUDA_R_16F, Q_dim,
            rt->d_one, din, CUDA_R_16F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    __half *dctx_dst = rt->cross_ctx_active ? rt->d_cross_ctx_grad_h : (__half*)din;
    if (dctx_dst && (rt->cross_ctx_active || rt->graph.nodes[n->in0].cat != CAT_COORD)) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C_ctx, kv_rows, KV_dim, rt->d_one,
            W_k, CUDA_R_16F, KV_dim, st->d_cross_dk, CUDA_R_16F, KV_dim,
            rt->d_one, dctx_dst, CUDA_R_16F, C_ctx,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C_ctx, kv_rows, KV_dim, rt->d_one,
            W_v, CUDA_R_16F, KV_dim, st->d_cross_dv, CUDA_R_16F, KV_dim,
            rt->d_one, dctx_dst, CUDA_R_16F, C_ctx,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

static void exec_gdn_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                         int B_run, int T_run, int T_cap,
                         const int32_t *d_active_rows, const int32_t *d_seq_slots,
                         int stateful, int spec_mode, int save_for_bwd,
                         const void *in_ptr, void *out_ptr) {
    NodeGpuState *st = &rt->nstate[nid];
    int C     = n->C;
    int H     = n->q_heads;
    int D     = n->head_dim;
    int inner = H * D;
    int rows  = B_run * T_cap;

    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        2 * H, rows, C, rt->d_one,
        st->d_W_h, CUDA_R_16F, 2 * H, in_ptr, CUDA_R_16F, C,
        rt->d_zero, st->d_gdn_ba, CUDA_R_16F, 2 * H,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
        exec_raw_quant_proj_fwd(rt, st->quant_type, st->quant_group_size,
                                st->d_W_q4, st->d_W_q8, st->d_W_qscales, st->d_W_qzeros,
                                rows, (B_run == 1 ? d_active_rows : NULL), C, 3 * inner, in_ptr, st->d_gdn_qkv);
    } else {
        const __half *W_qkv = st->d_W_h + (size_t)C * (size_t)(2 * H);
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            3 * inner, rows, C, rt->d_one,
            W_qkv, CUDA_R_16F, 3 * inner, in_ptr, CUDA_R_16F, C,
            rt->d_zero, st->d_gdn_qkv, CUDA_R_16F, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, C, rt->d_one,
            st->d_lora_A_h[0], CUDA_R_16F, r, in_ptr, CUDA_R_16F, C,
            rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            3 * inner, rows, r, st->d_lora_scale,
            st->d_lora_B_h[0], CUDA_R_16F, 3 * inner, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            rt->d_one, st->d_gdn_qkv, CUDA_R_16F, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    launch_gdn_recur_fwd(
        st->d_gdn_qkv, st->d_gdn_ba, st->d_bias, st->d_gdn_o,
        stateful ? st->d_gdn_state : NULL,
        spec_mode ? st->d_gdn_spec_states : NULL,
        save_for_bwd ? st->d_gdn_chk_states : NULL,
        d_active_rows, d_seq_slots,
        B_run, T_run, T_cap, H, D, stateful ? 1 : 0, rt->stream);

    if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
        exec_raw_quant_proj_fwd(rt, st->quant_type, st->quant_group_size,
                                st->d_moe_down_q4, st->d_moe_down_q8,
                                st->d_moe_down_qscales, st->d_moe_down_qzeros,
                                rows, (B_run == 1 ? d_active_rows : NULL), inner, C, st->d_gdn_o, out_ptr);
    } else {
        const __half *W_out = st->d_W_h + (size_t)C * (size_t)(2 * H + 3 * inner);
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            C, rows, inner, rt->d_one,
            W_out, CUDA_R_16F, C, st->d_gdn_o, CUDA_R_16F, inner,
            rt->d_zero, out_ptr, CUDA_R_16F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, inner, rt->d_one,
            st->d_lora_A_h[1], CUDA_R_16F, r, st->d_gdn_o, CUDA_R_16F, inner,
            rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            C, rows, r, st->d_lora_scale,
            st->d_lora_B_h[1], CUDA_R_16F, C, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            rt->d_one, out_ptr, CUDA_R_16F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

static void exec_gdn_bwd(TkmRuntime *rt, int nid, const TkmNode *n, int B_run,
                         const void *in_act, const void *dout, void *din, int accum_param) {
    NodeGpuState *st = &rt->nstate[nid];
    int C     = n->C;
    int H     = n->q_heads;
    int D     = n->head_dim;
    int inner = H * D;
    int T     = n->W;
    int rows  = B_run * T;
    const float *beta_p = accum_param ? rt->d_one : rt->d_zero;

    if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
        exec_raw_quant_proj_bwd_dx(rt, st->quant_type, st->quant_group_size,
                                   st->d_moe_down_q4, st->d_moe_down_q8,
                                   st->d_moe_down_qscales, st->d_moe_down_qzeros,
                                   rows, inner, C, dout, st->d_gdn_do, rt->d_zero);
    } else {
        const __half *W_out = st->d_W_h + (size_t)C * (size_t)(2 * H + 3 * inner);
        if (st->d_dW) {
            float *dW_out = st->d_dW + (size_t)C * (size_t)(2 * H + 3 * inner);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                C, inner, rows, rt->d_one,
                dout, CUDA_R_16F, C, st->d_gdn_o, CUDA_R_16F, inner,
                beta_p, dW_out, CUDA_R_32F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            inner, rows, C, rt->d_one,
            W_out, CUDA_R_16F, C, dout, CUDA_R_16F, C,
            rt->d_zero, st->d_gdn_do, CUDA_R_16F, inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, inner, rt->d_one,
            st->d_lora_A_h[1], CUDA_R_16F, r, st->d_gdn_o, CUDA_R_16F, inner,
            rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            C, r, rows, st->d_lora_scale,
            dout, CUDA_R_16F, C, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            beta_p, st->d_lora_dB[1], CUDA_R_32F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            r, rows, C, st->d_lora_scale,
            st->d_lora_B_h[1], CUDA_R_16F, C, dout, CUDA_R_16F, C,
            rt->d_zero, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            r, inner, rows, rt->d_one,
            rt->d_lora_dtmp_ws, CUDA_R_16F, r, st->d_gdn_o, CUDA_R_16F, inner,
            beta_p, st->d_lora_dA[1], CUDA_R_32F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            inner, rows, r, rt->d_one,
            st->d_lora_A_h[1], CUDA_R_16F, r, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
            rt->d_one, st->d_gdn_do, CUDA_R_16F, inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (st->d_dbias && !accum_param) {
        CUDA_CHECK(cudaMemsetAsync(st->d_dbias, 0, (size_t)(2 * H) * sizeof(float), rt->stream));
    }
    launch_gdn_recur_bwd(
        st->d_gdn_qkv, st->d_gdn_ba, st->d_bias, st->d_gdn_do,
        st->d_gdn_chk_states, st->d_gdn_chunk_ws,
        st->d_gdn_dqkv, st->d_gdn_dba, st->d_dbias, B_run, T, H, D, rt->stream);

    if (st->d_dW && st->quant_type == TKM_QUANT_NONE) {
        float *dW_ba  = st->d_dW;
        float *dW_qkv = st->d_dW + (size_t)C * (size_t)(2 * H);
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            2 * H, C, rows, rt->d_one,
            st->d_gdn_dba, CUDA_R_16F, 2 * H, in_act, CUDA_R_16F, C,
            beta_p, dW_ba, CUDA_R_32F, 2 * H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            3 * inner, C, rows, rt->d_one,
            st->d_gdn_dqkv, CUDA_R_16F, 3 * inner, in_act, CUDA_R_16F, C,
            beta_p, dW_qkv, CUDA_R_32F, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (din && rt->graph.nodes[n->in0].cat != CAT_COORD) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C, rows, 2 * H, rt->d_one,
            st->d_W_h, CUDA_R_16F, 2 * H, st->d_gdn_dba, CUDA_R_16F, 2 * H,
            rt->d_one, din, CUDA_R_16F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
            exec_raw_quant_proj_bwd_dx(rt, st->quant_type, st->quant_group_size,
                                       st->d_W_q4, st->d_W_q8, st->d_W_qscales, st->d_W_qzeros,
                                       rows, C, 3 * inner, st->d_gdn_dqkv, din, rt->d_one);
        } else {
            const __half *W_qkv = st->d_W_h + (size_t)C * (size_t)(2 * H);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C, rows, 3 * inner, rt->d_one,
                W_qkv, CUDA_R_16F, 3 * inner, st->d_gdn_dqkv, CUDA_R_16F, 3 * inner,
                rt->d_one, din, CUDA_R_16F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, C, rt->d_one,
            st->d_lora_A_h[0], CUDA_R_16F, r, in_act, CUDA_R_16F, C,
            rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            3 * inner, r, rows, st->d_lora_scale,
            st->d_gdn_dqkv, CUDA_R_16F, 3 * inner, rt->d_lora_tmp_ws, CUDA_R_16F, r,
            beta_p, st->d_lora_dB[0], CUDA_R_32F, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            r, rows, 3 * inner, st->d_lora_scale,
            st->d_lora_B_h[0], CUDA_R_16F, 3 * inner, st->d_gdn_dqkv, CUDA_R_16F, 3 * inner,
            rt->d_zero, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            r, C, rows, rt->d_one,
            rt->d_lora_dtmp_ws, CUDA_R_16F, r, in_act, CUDA_R_16F, C,
            beta_p, st->d_lora_dA[0], CUDA_R_32F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (din && rt->graph.nodes[n->in0].cat != CAT_COORD) {
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C, rows, r, rt->d_one,
                st->d_lora_A_h[0], CUDA_R_16F, r, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
                rt->d_one, din, CUDA_R_16F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

static void stage_moe_expert_h2d(TkmRuntime *rt, const NodeGpuState *st,
                                 int C, int D, int expert_idx, int slot) {
    cudaStream_t xs = rt->moe_xfer_stream;
    if (st->quant_type == TKM_QUANT_W4A16) {
        int gs = st->quant_group_size;
        size_t gu_w = (size_t)(2 * D) * (size_t)(C / 8);
        size_t gu_g = (size_t)(2 * D) * (size_t)(C / gs);
        size_t dn_w = (size_t)C * (size_t)(D / 8);
        size_t dn_g = (size_t)C * (size_t)(D / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_gu[slot],    (const uint32_t*)st->h_pin_moe_gu    + (size_t)expert_idx * gu_w, gu_w * sizeof(uint32_t), cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_gu_sc[slot], (const __half*)st->h_pin_moe_gu_sc   + (size_t)expert_idx * gu_g, gu_g * sizeof(__half),   cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_gu_zp[slot], (const uint8_t*)st->h_pin_moe_gu_zp  + (size_t)expert_idx * gu_g, gu_g * sizeof(uint8_t),  cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_dn[slot],    (const uint32_t*)st->h_pin_moe_dn    + (size_t)expert_idx * dn_w, dn_w * sizeof(uint32_t), cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_dn_sc[slot], (const __half*)st->h_pin_moe_dn_sc   + (size_t)expert_idx * dn_g, dn_g * sizeof(__half),   cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_dn_zp[slot], (const uint8_t*)st->h_pin_moe_dn_zp  + (size_t)expert_idx * dn_g, dn_g * sizeof(uint8_t),  cudaMemcpyHostToDevice, xs));
    } else if (st->quant_type == TKM_QUANT_W8A16) {
        int gs = st->quant_group_size;
        size_t gu_e = (size_t)(2 * D) * (size_t)C;
        size_t gu_g = (size_t)(2 * D) * (size_t)(C / gs);
        size_t dn_e = (size_t)C * (size_t)D;
        size_t dn_g = (size_t)C * (size_t)(D / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_gu[slot],    (const int8_t*)st->h_pin_moe_gu    + (size_t)expert_idx * gu_e, gu_e * sizeof(int8_t), cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_gu_sc[slot], (const __half*)st->h_pin_moe_gu_sc + (size_t)expert_idx * gu_g, gu_g * sizeof(__half), cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_dn[slot],    (const int8_t*)st->h_pin_moe_dn    + (size_t)expert_idx * dn_e, dn_e * sizeof(int8_t), cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_dn_sc[slot], (const __half*)st->h_pin_moe_dn_sc + (size_t)expert_idx * dn_g, dn_g * sizeof(__half), cudaMemcpyHostToDevice, xs));
    } else {
        size_t gu_e = (size_t)C * (size_t)(2 * D);
        size_t dn_e = (size_t)D * (size_t)C;
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_gu[slot], (const __half*)st->h_pin_moe_gu + (size_t)expert_idx * gu_e, gu_e * sizeof(__half), cudaMemcpyHostToDevice, xs));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_stage_dn[slot], (const __half*)st->h_pin_moe_dn + (size_t)expert_idx * dn_e, dn_e * sizeof(__half), cudaMemcpyHostToDevice, xs));
    }
}

static void exec_moe_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
                            int rows, const int32_t *d_active_rows,
                            int save_for_bwd, const void *in_ptr, void *out_ptr) {
    NodeGpuState *st = &rt->nstate[nid];
    int C     = n->C;
    int E     = n->moe_experts;
    int K_top = n->moe_top_k;
    int D     = n->moe_interm;
    int S     = n->moe_shared_interm;
    int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(rt->stream, &cap_st);
    int is_capturing = (cap_st != cudaStreamCaptureStatusNone);

    int blk_r = (rows + 7) / 8;
    if (blk_r < 1) blk_r = 1;
    k_moe_router_topk_fwd<<<blk_r, 256, 0, rt->stream>>>(
        (const __half*)in_ptr, st->d_W_h,
        st->d_moe_topk_idx, st->d_moe_topk_w, save_for_bwd ? st->d_moe_probs : NULL,
        d_active_rows, rows, C, E, K_top, n->moe_norm_topk);

    if (st->moe_offloaded && !is_capturing) {
        int total_rk = rows * K_top;
        CUDA_CHECK(cudaMemcpyAsync(st->h_pin_moe_topk_idx, st->d_moe_topk_idx,
                                   (size_t)total_rk * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
        CUDA_CHECK(cudaMemsetAsync(out_ptr, 0, (size_t)rows * (size_t)C * sizeof(__half), rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));

        uint8_t seen_stack[256];
        int active_stack[256];
        uint8_t *seen = seen_stack;
        int *active_e = active_stack;
        if (E <= 256) {
            memset(seen_stack, 0, (size_t)E);
        } else {
            seen = (uint8_t*)calloc((size_t)E, sizeof(uint8_t));
            active_e = (int*)malloc((size_t)E * sizeof(int));
        }
        int n_act = 0;
        if (seen && active_e) {
            for (int i = 0; i < total_rk; i++) {
                int e = st->h_pin_moe_topk_idx[i];
                if (e >= 0 && e < E && !seen[e]) {
                    seen[e] = 1;
                    active_e[n_act++] = e;
                }
            }
        }
        if (n_act > 0) {
            stage_moe_expert_h2d(rt, st, C, D, active_e[0], 0);
            CUDA_CHECK(cudaEventRecord(rt->moe_xfer_done[0], rt->moe_xfer_stream));
            dim3 grid_gu((D + 7) / 8, total_rk);
            dim3 grid_dn((C + 7) / 8, rows);
            for (int u = 0; u < n_act; u++) {
                int s_cur = u & 1;
                int s_nxt = s_cur ^ 1;
                if (u + 1 < n_act) {
                    if (u >= 1) CUDA_CHECK(cudaStreamWaitEvent(rt->moe_xfer_stream, rt->moe_comp_done[s_nxt], 0));
                    stage_moe_expert_h2d(rt, st, C, D, active_e[u + 1], s_nxt);
                    CUDA_CHECK(cudaEventRecord(rt->moe_xfer_done[s_nxt], rt->moe_xfer_stream));
                }
                CUDA_CHECK(cudaStreamWaitEvent(rt->stream, rt->moe_xfer_done[s_cur], 0));
                int te = active_e[u];
                if (st->quant_type == TKM_QUANT_NONE) {
                    k_moe_staged_gu_silu_f16<<<grid_gu, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, (const __half*)st->d_moe_stage_gu[s_cur],
                        st->d_moe_topk_idx, st->d_moe_h, rows, C, D, K_top, te);
                    k_moe_staged_down_accum_f16<<<grid_dn, 256, 0, rt->stream>>>(
                        st->d_moe_h, (const __half*)st->d_moe_stage_dn[s_cur],
                        st->d_moe_topk_idx, st->d_moe_topk_w, (__half*)out_ptr, rows, C, D, K_top, te);
                } else {
                    k_moe_staged_gu_silu_quant<<<grid_gu, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr,
                        st->quant_type == TKM_QUANT_W4A16 ? (const uint32_t*)st->d_moe_stage_gu[s_cur] : NULL,
                        st->quant_type == TKM_QUANT_W8A16 ? (const int8_t*)st->d_moe_stage_gu[s_cur] : NULL,
                        (const __half*)st->d_moe_stage_gu_sc[s_cur],
                        (const uint8_t*)st->d_moe_stage_gu_zp[s_cur],
                        st->d_moe_topk_idx, st->d_moe_h, rows, C, D, K_top, st->quant_type, st->quant_group_size, te);
                    k_moe_staged_down_accum_quant<<<grid_dn, 256, 0, rt->stream>>>(
                        st->d_moe_h,
                        st->quant_type == TKM_QUANT_W4A16 ? (const uint32_t*)st->d_moe_stage_dn[s_cur] : NULL,
                        st->quant_type == TKM_QUANT_W8A16 ? (const int8_t*)st->d_moe_stage_dn[s_cur] : NULL,
                        (const __half*)st->d_moe_stage_dn_sc[s_cur],
                        (const uint8_t*)st->d_moe_stage_dn_zp[s_cur],
                        st->d_moe_topk_idx, st->d_moe_topk_w, (__half*)out_ptr, rows, C, D, K_top, st->quant_type, st->quant_group_size, te);
                }
                CUDA_CHECK(cudaEventRecord(rt->moe_comp_done[s_cur], rt->stream));
            }
        }
        if (seen != seen_stack) free(seen);
        if (active_e != active_stack) free(active_e);
    } else if (rows >= 8 && !d_active_rows && !is_capturing && st->lora_r == 0 && rows <= st->moe_max_rows) {
        int total_rk = rows * K_top;
        CUDA_CHECK(cudaMemsetAsync(st->d_moe_grp_cnt, 0, (size_t)E * sizeof(int32_t), rt->stream));
        k_moe_group_hist<<<(total_rk + 255) / 256, 256, 0, rt->stream>>>(st->d_moe_topk_idx, st->d_moe_grp_cnt, total_rk, E);
        k_moe_group_scan<<<1, 256, 0, rt->stream>>>(st->d_moe_grp_cnt, st->d_moe_grp_off, E);
        k_moe_group_gather_x<<<total_rk, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, st->d_moe_topk_idx, st->d_moe_grp_off, st->d_moe_grp_cnt,
            st->d_moe_grp_rk, st->d_moe_rk_to_pos, st->d_moe_grp_x, rows, C, K_top, E);
        CUDA_CHECK(cudaMemcpyAsync(st->h_pin_grp_off, st->d_moe_grp_off,
                                   (size_t)(E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));

        for (int e = 0; e < E; e++) {
            int r0 = st->h_pin_grp_off[e], m_e = st->h_pin_grp_off[e + 1] - r0;
            if (m_e <= 0) continue;
            const __half *xe  = st->d_moe_grp_x  + (size_t)r0 * (size_t)C;
            __half       *gue = st->d_moe_grp_gu + (size_t)r0 * (size_t)(2 * D);
            if (st->quant_type == TKM_QUANT_W4A16) {
                size_t ro = (size_t)e * (size_t)(2 * D);
                exec_raw_quant_proj_fwd(rt, TKM_QUANT_W4A16, st->quant_group_size,
                                        st->d_W_q4 + ro * (size_t)(C / 8), NULL,
                                        st->d_W_qscales + ro * (size_t)(C / st->quant_group_size),
                                        st->d_W_qzeros  + ro * (size_t)(C / st->quant_group_size),
                                        m_e, NULL, C, 2 * D, xe, gue);
            } else if (st->quant_type == TKM_QUANT_W8A16) {
                size_t ro = (size_t)e * (size_t)(2 * D);
                exec_raw_quant_proj_fwd(rt, TKM_QUANT_W8A16, st->quant_group_size,
                                        NULL, st->d_W_q8 + ro * (size_t)C,
                                        st->d_W_qscales + ro * (size_t)(C / st->quant_group_size), NULL,
                                        m_e, NULL, C, 2 * D, xe, gue);
            } else {
                const __half *W_gu_e = st->d_W_h + (size_t)C * (size_t)E + (size_t)e * (size_t)C * (size_t)(2 * D);
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    2 * D, m_e, C, rt->d_one,
                    W_gu_e, CUDA_R_16F, 2 * D, xe, CUDA_R_16F, C,
                    rt->d_zero, gue, CUDA_R_16F, 2 * D,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
        k_moe_grouped_swiglu_h<<<(total_rk * D + 255) / 256, 256, 0, rt->stream>>>(
            st->d_moe_grp_gu, st->d_moe_grp_rk, st->d_moe_grp_h,
            save_for_bwd ? st->d_moe_h : NULL, save_for_bwd ? st->d_moe_uv : NULL, total_rk, D);

        for (int e = 0; e < E; e++) {
            int r0 = st->h_pin_grp_off[e], m_e = st->h_pin_grp_off[e + 1] - r0;
            if (m_e <= 0) continue;
            const __half *he = st->d_moe_grp_h + (size_t)r0 * (size_t)D;
            __half       *ye = st->d_moe_grp_y + (size_t)r0 * (size_t)C;
            if (st->quant_type == TKM_QUANT_W4A16) {
                size_t ro = (size_t)e * (size_t)C;
                exec_raw_quant_proj_fwd(rt, TKM_QUANT_W4A16, st->quant_group_size,
                                        st->d_moe_down_q4 + ro * (size_t)(D / 8), NULL,
                                        st->d_moe_down_qscales + ro * (size_t)(D / st->quant_group_size),
                                        st->d_moe_down_qzeros  + ro * (size_t)(D / st->quant_group_size),
                                        m_e, NULL, D, C, he, ye);
            } else if (st->quant_type == TKM_QUANT_W8A16) {
                size_t ro = (size_t)e * (size_t)C;
                exec_raw_quant_proj_fwd(rt, TKM_QUANT_W8A16, st->quant_group_size,
                                        NULL, st->d_moe_down_q8 + ro * (size_t)D,
                                        st->d_moe_down_qscales + ro * (size_t)(D / st->quant_group_size), NULL,
                                        m_e, NULL, D, C, he, ye);
            } else {
                const __half *W_dn_e = st->d_W_h + (size_t)C * (size_t)E + (size_t)E * (size_t)C * (size_t)(2 * D) +
                                       (size_t)e * (size_t)D * (size_t)C;
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    C, m_e, D, rt->d_one,
                    W_dn_e, CUDA_R_16F, C, he, CUDA_R_16F, D,
                    rt->d_zero, ye, CUDA_R_16F, C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
        k_moe_grouped_combine_h<<<(rows * C + 255) / 256, 256, 0, rt->stream>>>(
            st->d_moe_grp_y, st->d_moe_rk_to_pos, st->d_moe_topk_w,
            (__half*)out_ptr, save_for_bwd ? st->d_moe_ye : NULL, rows, C, K_top);
    } else {
        dim3 grid_gu((D + 7) / 8, rows * K_top);
        dim3 grid_dn((C + 7) / 8, rows);
        float *uv_buf = (save_for_bwd || st->lora_r > 0) ? st->d_moe_uv : NULL;
        if (st->quant_type == TKM_QUANT_W4A16) {
            k_moe_gu_silu_fwd_w4<<<grid_gu, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                st->d_moe_topk_idx, st->d_moe_h, uv_buf, d_active_rows, rows, C, D, K_top, st->quant_group_size);
        } else if (st->quant_type == TKM_QUANT_W8A16) {
            k_moe_gu_silu_fwd_w8<<<grid_gu, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q8, st->d_W_qscales,
                st->d_moe_topk_idx, st->d_moe_h, uv_buf, d_active_rows, rows, C, D, K_top, st->quant_group_size);
        } else {
            const __half *W_gu = st->d_W_h + (size_t)C * (size_t)E;
            k_moe_gu_silu_fwd_f16<<<grid_gu, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, W_gu, st->d_moe_topk_idx, st->d_moe_h,
                uv_buf, d_active_rows, rows, C, D, K_top);
        }
        if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws) {
            int r = st->lora_r;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, rows, C, rt->d_one,
                st->d_lora_A_h[0], CUDA_R_16F, r, in_ptr, CUDA_R_16F, C,
                rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            int tot_rkd = rows * K_top * D;
            k_moe_lora_add_uv_recompute_h<<<(tot_rkd + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_lora_tmp_ws, st->d_lora_B_h[0], st->d_lora_scale,
                st->d_moe_topk_idx, st->d_moe_uv, st->d_moe_h,
                d_active_rows, rows, E, D, K_top, r);
        }
        if (st->quant_type == TKM_QUANT_W4A16) {
            k_moe_down_combine_fwd_w4<<<grid_dn, 256, 0, rt->stream>>>(
                st->d_moe_h, st->d_moe_down_q4, st->d_moe_down_qscales, st->d_moe_down_qzeros,
                st->d_moe_topk_idx, st->d_moe_topk_w, (__half*)out_ptr,
                d_active_rows, rows, C, D, K_top, st->quant_group_size);
        } else if (st->quant_type == TKM_QUANT_W8A16) {
            k_moe_down_combine_fwd_w8<<<grid_dn, 256, 0, rt->stream>>>(
                st->d_moe_h, st->d_moe_down_q8, st->d_moe_down_qscales,
                st->d_moe_topk_idx, st->d_moe_topk_w, (__half*)out_ptr,
                d_active_rows, rows, C, D, K_top, st->quant_group_size);
        } else {
            const __half *W_dn = st->d_W_h + (size_t)C * (size_t)E + (size_t)E * (size_t)C * (size_t)(2 * D);
            k_moe_down_combine_fwd_f16<<<grid_dn, 256, 0, rt->stream>>>(
                st->d_moe_h, W_dn, st->d_moe_topk_idx, st->d_moe_topk_w, (__half*)out_ptr,
                save_for_bwd ? st->d_moe_ye : NULL, d_active_rows, rows, C, D, K_top);
        }
        if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws) {
            int r = st->lora_r;
            int tot_rj = rows * r;
            k_moe_lora_down_proj_a_h<<<(tot_rj + 7) / 8, 256, 0, rt->stream>>>(
                st->d_moe_h, st->d_lora_A_h[1], st->d_moe_topk_idx, st->d_moe_topk_w,
                rt->d_lora_tmp_ws, d_active_rows, rows, E, D, K_top, r);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                C, rows, r, st->d_lora_scale,
                st->d_lora_B_h[1], CUDA_R_16F, C, rt->d_lora_tmp_ws, CUDA_R_16F, r,
                rt->d_one, out_ptr, CUDA_R_16F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    if (S > 0) {
        size_t router_elems = (size_t)C * (size_t)E;
        size_t routed_fp16  = router_elems + (st->moe_offloaded ? 0 : ((size_t)E * (size_t)C * (size_t)(3 * D)));
        if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
            exec_raw_quant_proj_fwd(rt, st->quant_type, st->quant_group_size,
                                    st->d_moe_sh_gu_q4, st->d_moe_sh_gu_q8,
                                    st->d_moe_sh_gu_sc, st->d_moe_sh_gu_zp,
                                    rows, d_active_rows, C, 2 * S, in_ptr, st->d_moe_sh_gu);
        } else {
            const __half *W_sh_gu = st->d_W_h + routed_fp16;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                2 * S, rows, C, rt->d_one,
                W_sh_gu, CUDA_R_16F, 2 * S, in_ptr, CUDA_R_16F, C,
                rt->d_zero, st->d_moe_sh_gu, CUDA_R_16F, 2 * S,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        k_moe_shared_swiglu_fwd_h<<<(rows * S + 255) / 256, 256, 0, rt->stream>>>(
            st->d_moe_sh_gu, st->d_moe_sh_h, save_for_bwd ? st->d_moe_sh_uv : NULL,
            d_active_rows, rows, S);
        if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
            exec_raw_quant_proj_fwd(rt, st->quant_type, st->quant_group_size,
                                    st->d_moe_sh_dn_q4, st->d_moe_sh_dn_q8,
                                    st->d_moe_sh_dn_sc, st->d_moe_sh_dn_zp,
                                    rows, d_active_rows, S, C, st->d_moe_sh_h, st->d_moe_sh_y);
        } else {
            const __half *W_sh_dn = st->d_W_h + routed_fp16 + (size_t)C * (size_t)(2 * S);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                C, rows, S, rt->d_one,
                W_sh_dn, CUDA_R_16F, C, st->d_moe_sh_h, CUDA_R_16F, S,
                rt->d_zero, st->d_moe_sh_y, CUDA_R_16F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (has_sg) {
            const __half *w_sg = (st->quant_type == TKM_QUANT_NONE)
                ? (st->d_W_h + routed_fp16 + (size_t)C * (size_t)(3 * S))
                : (st->d_W_h + router_elems);
            k_moe_shared_gate_fwd_h<<<blk_r, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, w_sg, st->d_moe_sh_gprob, d_active_rows, rows, C);
        }
        k_moe_shared_accum_fwd_h<<<(rows * C + 255) / 256, 256, 0, rt->stream>>>(
            st->d_moe_sh_y, st->d_moe_sh_gprob, (__half*)out_ptr,
            (save_for_bwd && has_sg) ? st->d_moe_sh_ys : NULL,
            d_active_rows, rows, C, has_sg);
    }
}

static void exec_moe_bwd(TkmRuntime *rt, int nid, const TkmNode *n, int rows,
                         const void *in_act, const void *dout, void *din, int accum_param) {
    NodeGpuState *st = &rt->nstate[nid];
    int C     = n->C;
    int E     = n->moe_experts;
    int K_top = n->moe_top_k;
    int D     = n->moe_interm;
    int S     = n->moe_shared_interm;
    int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;
    const float *beta_p = accum_param ? rt->d_one : rt->d_zero;
    int has_din = (din && rt->graph.nodes[n->in0].cat != CAT_COORD) ? 1 : 0;

    size_t router_elems = (size_t)C * (size_t)E;
    size_t gu_elems     = (size_t)E * (size_t)C * (size_t)(2 * D);
    size_t down_elems   = (size_t)E * (size_t)D * (size_t)C;
    size_t sh_gu_elems  = (S > 0) ? ((size_t)C * (size_t)(2 * S)) : 0;
    size_t sh_dn_elems  = (S > 0) ? ((size_t)S * (size_t)C) : 0;
    size_t sh_gt_elems  = has_sg ? (size_t)C : 0;

    if (st->d_dW && !accum_param) {
        size_t tot_w = router_elems + gu_elems + down_elems + sh_gu_elems + sh_dn_elems + sh_gt_elems;
        CUDA_CHECK(cudaMemsetAsync(st->d_dW, 0, tot_w * sizeof(float), rt->stream));
    }

    int blk_r = (rows + 7) / 8;
    if (blk_r < 1) blk_r = 1;

    if (st->quant_type == TKM_QUANT_NONE && st->lora_r == 0) {
        const __half *W_router = st->d_W_h;
        const __half *W_gu     = st->d_W_h + router_elems;
        const __half *W_dn     = W_gu + gu_elems;
        k_moe_bwd_w_and_dg<<<blk_r, 256, 0, rt->stream>>>(
            (const __half*)dout, st->d_moe_ye, st->d_moe_probs,
            st->d_moe_topk_idx, st->d_moe_topk_w, st->d_moe_dw_tok, st->d_moe_dg,
            rows, C, E, K_top, n->moe_norm_topk);
        dim3 grid_duv((D + 7) / 8, rows * K_top);
        k_moe_bwd_duv_f16<<<grid_duv, 256, 0, rt->stream>>>(
            (const __half*)dout, W_dn, st->d_moe_topk_idx, st->d_moe_topk_w,
            st->d_moe_uv, st->d_moe_duv, rows, C, D, K_top);
        if (has_din) {
            dim3 grid_dx((C + 7) / 8, rows);
            k_moe_bwd_dx_f16<<<grid_dx, 256, 0, rt->stream>>>(
                W_router, W_gu, st->d_moe_topk_idx, st->d_moe_dg, st->d_moe_duv,
                (__half*)din, rows, C, D, E, K_top);
        }
        if (st->d_dW) {
            float *dW_router = st->d_dW;
            float *dW_gu     = st->d_dW + router_elems;
            float *dW_dn     = dW_gu + gu_elems;
            k_moe_bwd_dw_router<<<(int)((router_elems + 255) / 256), 256, 0, rt->stream>>>(
                (const __half*)in_act, st->d_moe_dg, dW_router, rows, C, E);
            k_moe_bwd_dw_gu<<<(int)((gu_elems + 255) / 256), 256, 0, rt->stream>>>(
                (const __half*)in_act, st->d_moe_topk_idx, st->d_moe_duv, dW_gu, rows, C, D, E, K_top);
            k_moe_bwd_dw_down<<<(int)((down_elems + 255) / 256), 256, 0, rt->stream>>>(
                st->d_moe_h, (const __half*)dout, st->d_moe_topk_idx, st->d_moe_topk_w,
                dW_dn, rows, C, D, E, K_top);
        }
    } else if (st->lora_r > 0 || st->quant_type != TKM_QUANT_NONE) {
        int r = st->lora_r;
        int has_lora = (r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) ? 1 : 0;
        if (has_lora) {
            /* Down LoRA: HA = proj_a(H, A1); dB1 = scale * dout^T * HA; dHA = scale * dout * B1^T */
            k_moe_lora_down_proj_a_h<<<(rows * r + 7) / 8, 256, 0, rt->stream>>>(
                st->d_moe_h, st->d_lora_A_h[1], st->d_moe_topk_idx, st->d_moe_topk_w,
                rt->d_lora_tmp_ws, NULL, rows, E, D, K_top, r);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                C, r, rows, st->d_lora_scale,
                dout, CUDA_R_16F, C, rt->d_lora_tmp_ws, CUDA_R_16F, r,
                beta_p, st->d_lora_dB[1], CUDA_R_32F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                r, rows, C, st->d_lora_scale,
                st->d_lora_B_h[1], CUDA_R_16F, C, dout, CUDA_R_16F, C,
                rt->d_zero, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_moe_lora_down_da1<<<(E * D * r + 255) / 256, 256, 0, rt->stream>>>(
                st->d_moe_h, rt->d_lora_dtmp_ws, st->d_moe_topk_idx, st->d_moe_topk_w,
                st->d_lora_dA[1], rows, E, D, K_top, r, accum_param);
        }

        if (has_din && st->d_moe_dw_tok) {
            CUDA_CHECK(cudaMemsetAsync(st->d_moe_dw_tok, 0, (size_t)rows * (size_t)K_top * sizeof(float), rt->stream));
        }
        const __half *W_dn_f16 = (st->quant_type == TKM_QUANT_NONE)
            ? (st->d_W_h + router_elems + gu_elems) : NULL;
        dim3 grid_duv((D + 7) / 8, rows * K_top);
        k_moe_bwd_duv_quant<<<grid_duv, 256, 0, rt->stream>>>(
            (const __half*)dout, st->d_moe_h, W_dn_f16, st->d_moe_down_q4, st->d_moe_down_q8,
            st->d_moe_down_qscales, st->d_moe_down_qzeros,
            has_lora ? rt->d_lora_dtmp_ws : NULL, has_lora ? st->d_lora_A_h[1] : NULL,
            st->d_moe_topk_idx, st->d_moe_topk_w, st->d_moe_uv, st->d_moe_duv,
            has_din ? st->d_moe_dw_tok : NULL,
            rows, C, D, K_top, st->quant_type, st->quant_group_size, has_lora ? r : 0);

        if (has_din && st->d_moe_dw_tok && st->d_moe_dg && st->d_moe_probs) {
            k_moe_bwd_w_and_dg<<<blk_r, 256, 0, rt->stream>>>(
                (const __half*)dout, NULL, st->d_moe_probs,
                st->d_moe_topk_idx, st->d_moe_topk_w, st->d_moe_dw_tok, st->d_moe_dg,
                rows, C, E, K_top, n->moe_norm_topk);
        }

        if (has_lora) {
            /* Gate+Up LoRA: XA = X * A0; dB0 & dXA from duv */
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, rows, C, rt->d_one,
                st->d_lora_A_h[0], CUDA_R_16F, r, in_act, CUDA_R_16F, C,
                rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (!accum_param) {
                CUDA_CHECK(cudaMemsetAsync(st->d_lora_dB[0], 0, (size_t)r * (size_t)(E * 2 * D) * sizeof(float), rt->stream));
            }
            k_moe_lora_gu_db0_dxa<<<(rows * r + 7) / 8, 256, 0, rt->stream>>>(
                rt->d_lora_tmp_ws, st->d_lora_B_h[0], st->d_lora_scale,
                st->d_moe_topk_idx, st->d_moe_duv, st->d_lora_dB[0], rt->d_lora_dtmp_ws,
                rows, E, D, K_top, r);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                r, C, rows, rt->d_one,
                rt->d_lora_dtmp_ws, CUDA_R_16F, r, in_act, CUDA_R_16F, C,
                beta_p, st->d_lora_dA[0], CUDA_R_32F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (has_din) {
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    C, rows, r, rt->d_one,
                    st->d_lora_A_h[0], CUDA_R_16F, r, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
                    rt->d_one, din, CUDA_R_16F, C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
        if (has_din) {
            if (st->quant_type == TKM_QUANT_NONE) {
                dim3 grid_dx((C + 7) / 8, rows);
                k_moe_bwd_dx_f16<<<grid_dx, 256, 0, rt->stream>>>(
                    st->d_W_h, st->d_W_h + router_elems, st->d_moe_topk_idx,
                    st->d_moe_dg, st->d_moe_duv, (__half*)din, rows, C, D, E, K_top);
            } else {
                dim3 grid_dx((C + 7) / 8, rows);
                k_moe_bwd_dx_quant<<<grid_dx, 256, 0, rt->stream>>>(
                    st->d_W_h, st->d_W_q4, st->d_W_q8, st->d_W_qscales, st->d_W_qzeros,
                    st->d_moe_topk_idx, st->d_moe_dg, st->d_moe_duv, (__half*)din,
                    rows, C, D, E, K_top, st->quant_type, st->quant_group_size);
            }
        }
    }

    /* Shared Expert Backward */
    if (S > 0) {
        size_t routed_fp16 = router_elems + gu_elems + down_elems;
        const __half *d_sh_dout = (const __half*)dout;
        if (has_sg) {
            const __half *w_sg = (st->quant_type == TKM_QUANT_NONE)
                ? (st->d_W_h + routed_fp16 + sh_gu_elems + sh_dn_elems)
                : (st->d_W_h + router_elems);
            float *dw_sg = (st->d_dW && st->quant_type == TKM_QUANT_NONE)
                ? (st->d_dW + routed_fp16 + sh_gu_elems + sh_dn_elems) : NULL;
            k_moe_shared_gate_bwd_h<<<blk_r, 256, 0, rt->stream>>>(
                (const __half*)in_act, (const __half*)dout, st->d_moe_sh_ys, st->d_moe_sh_gprob,
                w_sg, st->d_moe_sh_dy, has_din ? (__half*)din : NULL, dw_sg, rows, C);
            d_sh_dout = st->d_moe_sh_dy;
        }
        if (st->quant_type == TKM_QUANT_NONE) {
            const __half *W_sh_gu = st->d_W_h + routed_fp16;
            const __half *W_sh_dn = W_sh_gu + sh_gu_elems;
            if (st->d_dW) {
                float *dW_sh_dn = st->d_dW + routed_fp16 + sh_gu_elems;
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    C, S, rows, rt->d_one,
                    d_sh_dout, CUDA_R_16F, C, st->d_moe_sh_h, CUDA_R_16F, S,
                    beta_p, dW_sh_dn, CUDA_R_32F, C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                S, rows, C, rt->d_one,
                W_sh_dn, CUDA_R_16F, C, d_sh_dout, CUDA_R_16F, C,
                rt->d_zero, st->d_moe_sh_dh, CUDA_R_16F, S,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_moe_shared_swiglu_bwd_h<<<(rows * S + 255) / 256, 256, 0, rt->stream>>>(
                st->d_moe_sh_dh, st->d_moe_sh_uv, st->d_moe_sh_dgu, rows, S);
            if (st->d_dW) {
                float *dW_sh_gu = st->d_dW + routed_fp16;
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    2 * S, C, rows, rt->d_one,
                    st->d_moe_sh_dgu, CUDA_R_16F, 2 * S, in_act, CUDA_R_16F, C,
                    beta_p, dW_sh_gu, CUDA_R_32F, 2 * S,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            if (has_din) {
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    C, rows, 2 * S, rt->d_one,
                    W_sh_gu, CUDA_R_16F, 2 * S, st->d_moe_sh_dgu, CUDA_R_16F, 2 * S,
                    rt->d_one, din, CUDA_R_16F, C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        } else if (has_din) {
            exec_raw_quant_proj_bwd_dx(rt, st->quant_type, st->quant_group_size,
                                       st->d_moe_sh_dn_q4, st->d_moe_sh_dn_q8,
                                       st->d_moe_sh_dn_sc, st->d_moe_sh_dn_zp,
                                       rows, S, C, d_sh_dout, st->d_moe_sh_dh, rt->d_zero);
            k_moe_shared_swiglu_bwd_h<<<(rows * S + 255) / 256, 256, 0, rt->stream>>>(
                st->d_moe_sh_dh, st->d_moe_sh_uv, st->d_moe_sh_dgu, rows, S);
            exec_raw_quant_proj_bwd_dx(rt, st->quant_type, st->quant_group_size,
                                       st->d_moe_sh_gu_q4, st->d_moe_sh_gu_q8,
                                       st->d_moe_sh_gu_sc, st->d_moe_sh_gu_zp,
                                       rows, C, 2 * S, st->d_moe_sh_dgu, din, rt->d_one);
        }
    }
}

static void launch_gqa_kvcache_step(TkmRuntime *rt, const TkmNode *n, int slot,
                                    int B, int clen, int seq_cap,
                                    const int32_t *d_dyn_clen,
                                    const __half *Q_p, const __half *K_p, const __half *V_p,
                                    __half *out_ptr) {
    int hd = n->head_dim;
    int fused = (n->in1 < 0);
    int q_stride  = fused ? ((n->q_heads + 2 * n->kv_heads) * hd) : (n->q_heads * hd);
    int kv_stride = fused ? q_stride : (n->kv_heads * hd);
    float sc = 1.0f / sqrtf((float)hd);
    int n_splits = rt->kv.splitkv_num_splits;
    int use_split = (n_splits > 1 && clen <= rt->kv.splitkv_max_clen &&
                     rt->kv.d_splitkv_ml && rt->kv.d_splitkv_acc) ? 1 : 0;

    if (rt->kv.kv_quant == TKM_KV_INT8) {
        int wr_blks = (B * clen * n->kv_heads + 7) / 8;
        if (hd == 64) {
            k_kvcache_write_q8<64><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
        } else {
            k_kvcache_write_q8<128><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
        }
        if (use_split) {
            dim3 g_part(B * n->q_heads, clen, n_splits);
            dim3 g_red(B * n->q_heads, clen);
            if (hd == 64) {
                k_gqa_splitkv_part_q8<64, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                k_gqa_splitkv_reduce_h<64><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
            } else {
                k_gqa_splitkv_part_q8<128, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                k_gqa_splitkv_reduce_h<128><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
            }
        } else {
            dim3 grid_kv(B * n->q_heads, clen);
            if (hd == 64) {
                k_gqa_kvcache_attn_fwd_q8<64, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_kv_pos, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
            } else {
                k_gqa_kvcache_attn_fwd_q8<128, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_kv_pos, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
            }
        }
    } else if (rt->kv.kv_quant == TKM_KV_INT4) {
        int wr_blks = (B * clen * n->kv_heads + 7) / 8;
        if (hd == 64) {
            k_kvcache_write_q4<64><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
        } else {
            k_kvcache_write_q4<128><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
        }
        if (use_split) {
            dim3 g_part(B * n->q_heads, clen, n_splits);
            dim3 g_red(B * n->q_heads, clen);
            if (hd == 64) {
                k_gqa_splitkv_part_q4<64, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                    rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                k_gqa_splitkv_reduce_h<64><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
            } else {
                k_gqa_splitkv_part_q4<128, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                    rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                k_gqa_splitkv_reduce_h<128><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
            }
        } else {
            dim3 grid_kv(B * n->q_heads, clen);
            if (hd == 64) {
                k_gqa_kvcache_attn_fwd_q4<64, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                    rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                    out_ptr, rt->kv.d_kv_pos, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
            } else {
                k_gqa_kvcache_attn_fwd_q4<128, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                    rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                    out_ptr, rt->kv.d_kv_pos, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
            }
        }
    } else {
        int wr_h2 = B * clen * n->kv_heads * (hd / 2);
        k_kvcache_write_h<<<(wr_h2 + 255) / 256, 256, 0, rt->stream>>>(
            K_p, V_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
            rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
            n->kv_heads, hd, kv_stride);
        if (use_split) {
            dim3 g_part(B * n->q_heads, clen, n_splits);
            dim3 g_red(B * n->q_heads, clen);
            if (hd == 64) {
                k_gqa_splitkv_part_h<64, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                k_gqa_splitkv_reduce_h<64><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
            } else {
                k_gqa_splitkv_part_h<128, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                k_gqa_splitkv_reduce_h<128><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
            }
        } else {
            dim3 grid_kv(B * n->q_heads, clen);
            if (hd == 64) {
                k_gqa_kvcache_attn_fwd_h<64, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_kv_pos, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
            } else {
                k_gqa_kvcache_attn_fwd_h<128, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_kv_pos, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
            }
        }
    }
}

static void exec_fc_or_quant_lora_bwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                      int rows, const void *in_act, const void *dout,
                                      void *din, int accum_param) {
    NodeGpuState *st = &rt->nstate[nid];
    int K = st->in_dim, N_out = st->out_dim;
    const float *beta_p = accum_param ? rt->d_one : rt->d_zero;
    if (st->quant_type == TKM_QUANT_W4A16) {
        int gs = st->quant_group_size;
        int K8 = K >> 3;
        int ng = K / gs;
        for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
            int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
            dim3 gd((cur_n + 255) / 256, K8);
            k_w4a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                st->d_W_q4 + (size_t)n0 * (size_t)K8,
                st->d_W_qscales + (size_t)n0 * (size_t)ng,
                st->d_W_qzeros + (size_t)n0 * (size_t)ng,
                rt->d_w4_dequant_ws, K, cur_n, gs);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, cur_n, rt->d_one,
                rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                ((const __half*)dout) + n0, CUDA_R_16F, N_out,
                rt->d_one, din, CUDA_R_16F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else if (st->quant_type == TKM_QUANT_W8A16) {
        int gs = st->quant_group_size;
        int ng = K / gs;
        for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
            int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
            dim3 gd((cur_n + 255) / 256, K >> 3);
            k_w8a16_dequant_to_f16<<<gd, 256, 0, rt->stream>>>(
                st->d_W_q8 + (size_t)n0 * (size_t)K,
                st->d_W_qscales + (size_t)n0 * (size_t)ng,
                rt->d_w4_dequant_ws, K, cur_n, gs);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, cur_n, rt->d_one,
                rt->d_w4_dequant_ws, CUDA_R_16F, cur_n,
                ((const __half*)dout) + n0, CUDA_R_16F, N_out,
                rt->d_one, din, CUDA_R_16F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else if (n->op == OP_FC && n->tie_nid >= 0) {
        if (st->d_dW) {
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                K, N_out, rows, rt->d_one,
                in_act, CUDA_R_16F, K, dout, CUDA_R_16F, N_out,
                rt->d_one, st->d_dW, CUDA_R_32F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            K, rows, N_out, rt->d_one,
            st->d_W_h, CUDA_R_16F, K, dout, CUDA_R_16F, N_out,
            rt->d_one, din, CUDA_R_16F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        if (st->d_dW) {
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                N_out, K, rows, rt->d_one,
                dout, CUDA_R_16F, N_out, in_act, CUDA_R_16F, K,
                beta_p, st->d_dW, CUDA_R_32F, N_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            K, rows, N_out, rt->d_one,
            st->d_W_h, CUDA_R_16F, N_out, dout, CUDA_R_16F, N_out,
            rt->d_one, din, CUDA_R_16F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (st->lora_r > 0 && st->lora_slices > 0 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) {
        int r = st->lora_r;
        int col_off = 0;
        for (int s = 0; s < st->lora_slices; s++) {
            int Ns = st->lora_slice_n[s];
            const __half *dY_s = ((const __half*)dout) + col_off;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, rows, K, rt->d_one,
                st->d_lora_A_h[s], CUDA_R_16F, r,
                in_act, CUDA_R_16F, K,
                rt->d_zero, rt->d_lora_tmp_ws, CUDA_R_16F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                Ns, r, rows, st->d_lora_scale,
                dY_s, CUDA_R_16F, N_out,
                rt->d_lora_tmp_ws, CUDA_R_16F, r,
                beta_p, st->d_lora_dB[s], CUDA_R_32F, Ns,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                r, rows, Ns, st->d_lora_scale,
                st->d_lora_B_h[s], CUDA_R_16F, Ns,
                dY_s, CUDA_R_16F, N_out,
                rt->d_zero, rt->d_lora_dtmp_ws, CUDA_R_16F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                r, K, rows, rt->d_one,
                rt->d_lora_dtmp_ws, CUDA_R_16F, r,
                in_act, CUDA_R_16F, K,
                beta_p, st->d_lora_dA[s], CUDA_R_32F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, r, rt->d_one,
                st->d_lora_A_h[s], CUDA_R_16F, r,
                rt->d_lora_dtmp_ws, CUDA_R_16F, r,
                rt->d_one, din, CUDA_R_16F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            col_off += Ns;
        }
    }
}

static void execute_forward_pass_upto(TkmRuntime *rt, int is_eval, int valid_examples, int stop_nid) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int executed_grp[TKM_MAX_GROUPS] = {0};

    int limit = (stop_nid > 0 && stop_nid < g->num_nodes) ? stop_nid : (g->num_nodes - 1);
    for (int i = 1; i <= limit; i++) {
        if (rt->kv.enabled && rt->kv.prefill_active && i > rt->kv.logits_nid) break;
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (g->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                if (is_eval && g->groups[gid].is_coord_group) {
                    const TkmNode *in0 = &g->nodes[g->groups[gid].anchor_id];
                    const TkmNode *out = &g->nodes[g->groups[gid].out_node_id];
                    CUDA_CHECK(cudaMemcpyAsync(rt->d_arena + out->out_offset,
                                               rt->d_arena + in0->out_offset,
                                               out->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                } else {
                    launch_plasma_sig(rt, rt->fwd_funcs[gid], &g->groups[gid].fwd_sig);
                }
            }
            continue;
        }

        void *in_ptr  = rt->d_arena + g->nodes[n->in0].out_offset;
        void *out_ptr = rt->d_arena + n->out_offset;
        int rows = B * n->H * n->W;

        switch (n->op) {
            case OP_EMBEDDING: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2;
                int total = rows * C2;
                if (st->quant_type == TKM_QUANT_W4A16) {
                    k_embedding_w4_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_tokens_i32, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else if (st->quant_type == TKM_QUANT_W8A16) {
                    k_embedding_w8_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_tokens_i32, st->d_W_q8, st->d_W_qscales,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else {
                    k_embedding_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_tokens_i32, (const __half2*)st->d_W_h,
                        (__half2*)out_ptr, rows, C2, n->vocab_size);
                }
                if (rt->kv.enabled && rt->kv.prefill_active && rt->kv.mm_active &&
                    rt->kv.d_mm_embeds_h && rt->kv.d_mm_slot_map && rt->kv.mm_num_vis > 0) {
                    k_scatter_multimodal_embeds_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_mm_slot_map, (const __half2*)rt->kv.d_mm_embeds_h,
                        (__half2*)out_ptr, rows, C2, rt->kv.mm_num_vis);
                } else if (rt->d_mm_train_ctrl && rt->d_mm_train_slots && rt->d_mm_train_embeds_h) {
                    k_scatter_multimodal_embeds_ctrl_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_mm_train_ctrl, rt->d_mm_train_slots,
                        (const __half2*)rt->d_mm_train_embeds_h,
                        (__half2*)out_ptr, rows, C2);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2;
                int total = rows * C2;
                int G = (n->k > 0) ? n->k : 1;
                if (n->pos2d_mode == 2) {
                    const int32_t *poff = (rt->kv.enabled && rt->kv.prefill_active) ? rt->kv.d_kv_pos : NULL;
                    k_pos_embed_1d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr,
                        poff, B, n->H * n->W, G, C2);
                } else {
                    k_pos_embed_2d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr,
                        B, n->H, n->W, G, C2, n->pos2d_mode);
                }
                break;
            }
            case OP_TIME_EMBED: {
                if (n->is_ext_cond) {
                    int total = B * n->C;
                    int act_flag = (rt->d_diff_cond_h != NULL && rt->diff_cond_dim > 0) ? 1 : 0;
                    k_v12_cond_input_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_diff_cond_h, (__half*)out_ptr, B, n->C, rt->diff_cond_dim, act_flag);
                } else {
                    int total = B * (n->C / 2);
                    float max_p = (n->fval > 0.0f) ? n->fval : 10000.0f;
                    k_v12_time_embed_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_diff_timesteps_f32, (__half*)out_ptr, B, n->C, max_p, n->time_flip_sin_to_cos);
                }
                break;
            }
            case OP_GROUPNORM: {
                const NodeGpuState *st = &rt->nstate[i];
                int G = (n->norm_groups > 0) ? n->norm_groups : 32;
                int S = n->H * n->W;
                float eps = (n->fval > 0.0f) ? n->fval : 1e-5f;
                k_v12_groupnorm_fwd_h<<<B * G, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, st->d_w_vec, st->d_beta,
                    (__half*)out_ptr, st->d_save_istd, B, S, n->C, G, eps);
                break;
            }
            case OP_ADALN: {
                const NodeGpuState *st = &rt->nstate[i];
                const __half *mod_ptr = (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                int S = n->H * n->W;
                float eps = (n->fval > 0.0f) ? n->fval : 1e-6f;
                k_v12_adaln_fwd_h<<<rows, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, mod_ptr, (__half*)out_ptr,
                    st->d_save_istd, B, S, n->C, eps, n->adaln_rms);
                break;
            }
            case OP_PIXEL_UNSHUFFLE: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int r = (n->k > 0) ? n->k : 2;
                int total = rows * n->C;
                k_v12_pixel_unshuffle_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, B, in0->H, in0->W, n->C, r);
                break;
            }
            case OP_UPSAMPLE2D: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int r = (n->k > 0) ? n->k : 2;
                int total = rows * n->C;
                if (n->upsample_mode == 1) {
                    k_v12_upsample2d_bilinear_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, (__half*)out_ptr, B, in0->H, in0->W, n->C, r);
                } else {
                    k_v12_upsample2d_nearest_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, (__half*)out_ptr, B, in0->H, in0->W, n->C, r);
                }
                break;
            }
            case OP_CONCAT: {
                const TkmNode *in0 = &g->nodes[n->in0];
                const TkmNode *in1 = &g->nodes[n->in1];
                const __half *b_ptr = (const __half*)(rt->d_arena + in1->out_offset);
                int total = rows * n->C;
                k_v12_concat_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, b_ptr, (__half*)out_ptr, rows, in0->C, in1->C);
                break;
            }
            case OP_ADD: {
                const __half *b_ptr = (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                int S = n->H * n->W;
                int total = rows * n->C;
                k_v12_bcast_add_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, b_ptr, (__half*)out_ptr, B, S, n->C);
                break;
            }
            case OP_MUL: {
                const __half *b_ptr = (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                int S = n->H * n->W;
                int total = rows * n->C;
                k_v12_bcast_mul_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, b_ptr, (__half*)out_ptr, B, S, n->C);
                break;
            }
            case OP_BIAS: {
                int total = rows * n->C;
                k_v12_odd_bias_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, rt->nstate[i].d_bias, (__half*)out_ptr, rows, n->C);
                break;
            }
            case OP_PIXEL_SHUFFLE: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int r = (n->k > 0) ? n->k : 2;
                int C_in2 = in0->C / 2;
                int total = rows * (n->C / 2);
                k_pixel_shuffle_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, (__half2*)out_ptr, B, n->H, n->W, C_in2, r);
                break;
            }
            case OP_MOE_FFN: {
                int act_rows = (rt->kv.enabled && rt->kv.prefill_active) ? (B * rt->kv.prefill_chunk_len) : rows;
                exec_moe_fwd_ex(rt, i, n, act_rows, NULL, (!is_eval && rt->training_enabled), in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                if (n->chunk_rows > 0) {
                    if (rt->kv.enabled && rt->kv.prefill_active && i == rt->kv.logits_nid) {
                        int clen = rt->kv.prefill_chunk_len;
                        int Seq = n->H * n->W;
                        int K_in = rt->nstate[i].in_dim;
                        int N_out = rt->nstate[i].out_dim;
                        if (rt->kv.spec_verify_active) {
                            exec_fc_or_quant_lora_fwd(rt, i, n, B * clen, in_ptr, out_ptr);
                        } else {
                            for (int b = 0; b < B; b++) {
                                const __half *row_in = ((const __half*)in_ptr) + ((size_t)b * Seq + (size_t)(clen - 1)) * K_in;
                                exec_fc_or_quant_lora_fwd(rt, i, n, 1, row_in, ((__half*)out_ptr) + (size_t)b * N_out);
                            }
                        }
                    }
                    break;
                }
                exec_fc_or_quant_lora_fwd(rt, i, n, rows, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                int stateful = (rt->kv.enabled && rt->kv.prefill_active && n->causal) ? 1 : 0;
                int t_run    = stateful ? rt->kv.prefill_chunk_len : n->W;
                exec_conv1d_fwd(rt, i, n, B, t_run, n->W, NULL, NULL, stateful, 0, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                int q_cap = n->H * n->W;
                exec_cross_attn_fwd(rt, i, n, B, q_cap, NULL, (!is_eval && rt->training_enabled), in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                int stateful = (rt->kv.enabled && rt->kv.prefill_active) ? 1 : 0;
                int t_run    = stateful ? rt->kv.prefill_chunk_len : n->W;
                exec_gdn_fwd(rt, i, n, B, t_run, n->W, NULL, NULL, stateful, 0,
                             (!is_eval && !stateful && rt->training_enabled), in_ptr, out_ptr);
                break;
            }
            case OP_CONV: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int kh = n->k > 0 ? n->k : 3, st = n->s > 0 ? n->s : 1, pad = n->p;
                if (in0->C == 1 && n->C == 32 && in0->H == 28 && in0->W == 28 &&
                    kh == 3 && st == 1 && pad == 1) {
                    k_conv1_direct_c1_to_c32_fwd_h<<<B, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, rt->nstate[i].d_W_h, (__half*)out_ptr, B, in0->H, in0->W);
                } else {
                    int elems = B * n->H * n->W * in0->C;
                    k_im2col_general_h<<<(elems + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, rt->d_col_ws, B, in0->H, in0->W, in0->C,
                        n->H, n->W, kh, st, pad);
                    int K = rt->nstate[i].in_dim, N_out = rt->nstate[i].out_dim;
                    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        N_out, rows, K, rt->d_one,
                        rt->nstate[i].d_W_h, CUDA_R_16F, N_out,
                        rt->d_col_ws, CUDA_R_16F, K,
                        rt->d_zero, out_ptr, CUDA_R_16F, N_out,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
                break;
            }
            case OP_MIXPOOL: {
                int total = B * n->H * n->W * (n->C / 2);
                k_mixpool2x2_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, (__half2*)out_ptr, rt->nstate[i].d_save_mask,
                    B, n->H, n->W, n->C / 2, n->fval);
                break;
            }
            case OP_AVGPOOL: {
                int total = B * n->H * n->W * (n->C / 2);
                k_mixpool2x2_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, (__half2*)out_ptr, NULL,
                    B, n->H, n->W, n->C / 2, 0.0f);
                break;
            }
            case OP_GQA_ATTN: {
                int Seq = n->H * n->W;
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                int q_stride  = fused ? ((n->q_heads + 2 * n->kv_heads) * hd) : (n->q_heads * hd);
                int kv_stride = fused ? q_stride : (n->kv_heads * hd);
                const __half *Q_p = (const __half*)in_ptr;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(rt->d_arena + g->nodes[n->in2].out_offset);
                if (rt->kv.enabled && rt->kv.prefill_active) {
                    int slot = rt->kv.node_to_kv_slot[i];
                    int clen = rt->kv.prefill_chunk_len;
                    launch_gqa_kvcache_step(rt, n, slot, B, clen, Seq, NULL, Q_p, K_p, V_p, (__half*)out_ptr);
                    break;
                }
                dim3 grid(B * n->q_heads, (Seq + 31) / 32);
                float sc = 1.0f / sqrtf((float)hd);
                if (hd == 64) {
                    k_gqa_flash_attn_tc_fwd<64><<<grid, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (__half*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 80) {
                    k_gqa_flash_attn_tc_fwd<80><<<grid, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (__half*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 96) {
                    k_gqa_flash_attn_tc_fwd<96><<<grid, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (__half*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 128) {
                    k_gqa_flash_attn_tc_fwd<128><<<grid, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (__half*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else {
                    int total_warps = B * Seq * n->q_heads;
                    int out_stride = n->q_heads * hd;
                    float *lse_p = (!is_eval && rt->training_enabled) ? rt->nstate[i].d_save_istd : NULL;
                    if (hd <= 128) {
                        k_v12_spatial_attn_fwd_h<4><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc);
                    } else if (hd <= 192) {
                        k_v12_spatial_attn_fwd_h<6><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc);
                    } else {
                        k_v12_spatial_attn_fwd_h<16><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc);
                    }
                }
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, n->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C);
                break;
            }
            case OP_SOFTMAX_CE:
            case OP_SOFTMAX_FOCAL:
            case OP_SOFTMAX_MSE: {
                void *dout_ptr = rt->d_grad_arena ? (rt->d_grad_arena + g->nodes[n->in0].grad_offset) : NULL;
                int loss_kind = n->op == OP_SOFTMAX_FOCAL ? 1 : (n->op == OP_SOFTMAX_MSE ? 2 : 0);
                int in_cols = g->nodes[n->in0].C;
                if (!is_eval && rt->use_i32_labels) {
                    k_count_valid_labels_i32<<<1, 256, 0, rt->stream>>>(
                        rt->d_labels_i32, rows, in_cols, rt->d_valid_lbl_cnt);
                }
                if (n->in0 >= 0 && g->nodes[n->in0].op == OP_FC && g->nodes[n->in0].chunk_rows > 0) {
                    int head_id = n->in0;
                    const TkmNode *hn = &g->nodes[head_id];
                    int chunk = hn->chunk_rows;
                    int K_in = g->nodes[hn->in0].C;
                    const __half *head_in = (const __half*)(rt->d_arena + g->nodes[hn->in0].out_offset);
                    __half *head_din = rt->d_grad_arena ? (__half*)(rt->d_grad_arena + g->nodes[hn->in0].grad_offset) : NULL;
                    __half *logits_buf = (__half*)(rt->d_arena + hn->out_offset);
                    __half *dlogits_buf = (__half*)dout_ptr;
                    int valid_limit = is_eval ? ((valid_examples * rows + B - 1) / B) : rows;
                    for (int r0 = 0; r0 < rows; r0 += chunk) {
                        int cur = (rows - r0 < chunk) ? (rows - r0) : chunk;
                        int cur_valid = (valid_limit > r0) ? ((valid_limit - r0 < cur) ? (valid_limit - r0) : cur) : 0;
                        exec_fc_or_quant_lora_fwd(rt, head_id, hn, cur, head_in + (size_t)r0 * K_in, logits_buf);
                        k_softmax_loss_fwd_bwd_h<<<(cur + 7) / 8, 256, 0, rt->stream>>>(
                            logits_buf,
                            rt->use_i32_labels ? NULL : (rt->d_labels + r0),
                            rt->use_i32_labels ? (rt->d_labels_i32 + r0) : NULL,
                            (!is_eval && rt->use_i32_labels) ? rt->d_valid_lbl_cnt : NULL,
                            (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                            dlogits_buf,
                            rt->d_loss_buf, rt->d_corr_buf, cur, in_cols, is_eval,
                            cur_valid, loss_kind, n->fval, rows);
                        if (!is_eval && rt->training_enabled && dlogits_buf && head_din) {
                            exec_fc_or_quant_lora_bwd(rt, head_id, hn, cur,
                                head_in + (size_t)r0 * K_in, dlogits_buf,
                                head_din + (size_t)r0 * K_in, (r0 > 0));
                        }
                    }
                    break;
                }
                k_softmax_loss_fwd_bwd_h<<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr,
                    rt->use_i32_labels ? NULL : rt->d_labels,
                    rt->use_i32_labels ? rt->d_labels_i32 : NULL,
                    (!is_eval && rt->use_i32_labels) ? rt->d_valid_lbl_cnt : NULL,
                    (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                    (__half*)dout_ptr,
                    rt->d_loss_buf, rt->d_corr_buf, rows, in_cols, is_eval,
                    is_eval ? (valid_examples * rows + B - 1) / B : rows, loss_kind, n->fval, rows);
                break;
            }
            case OP_MSE_LOSS: {
                void *dout_ptr = rt->d_grad_arena ? (rt->d_grad_arena + g->nodes[n->in0].grad_offset) : NULL;
                int in_cols = g->nodes[n->in0].C;
                int total_el = rows * in_cols;
                int valid_el = is_eval ? ((valid_examples * rows + B - 1) / B) * in_cols : total_el;
                int blks = (total_el + 255) / 256;
                if (blks > 512) blks = 512;
                if (blks < 1) blks = 1;
                k_v12_mse_loss_fwd_bwd_h<<<blks, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr,
                    rt->d_target_f32,
                    (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                    (__half*)dout_ptr,
                    rt->d_loss_buf,
                    total_el, valid_el, is_eval);
                break;
            }
            default: break;
        }
    }
}

static void execute_forward_pass(TkmRuntime *rt, int is_eval, int valid_examples) {
    execute_forward_pass_upto(rt, is_eval, valid_examples, rt->graph.num_nodes - 1);
}

static void execute_backward_pass_ex(TkmRuntime *rt, int start_nid, int accum_param) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int executed_grp[TKM_MAX_GROUPS] = {0};
    int hi = (start_nid > 0 && start_nid < g->num_nodes) ? start_nid : (g->num_nodes - 1);
    for (int i = hi; i >= 1; i--) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead || n->op == OP_SOFTMAX_CE || n->op == OP_SOFTMAX_FOCAL ||
            n->op == OP_SOFTMAX_MSE || n->op == OP_MSE_LOSS) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (!executed_grp[gid]) {
                executed_grp[gid] = 1;
                const PlasmaGroup *pg = &g->groups[gid];
                if (!(pg->is_coord_group && pg->anchor_id == 0))
                    launch_plasma_sig(rt, rt->bwd_funcs[gid], &pg->bwd_sig);
            }
            continue;
        }

        void *in_act  = rt->d_arena      + g->nodes[n->in0].out_offset;
        void *out_act = rt->d_arena      + n->out_offset;
        void *dout    = rt->d_grad_arena + n->grad_offset;
        void *din     = rt->d_grad_arena + g->nodes[n->in0].grad_offset;
        int rows = B * n->H * n->W;

        switch (n->op) {
            case OP_EMBEDDING: {
                int C2 = n->C / 2;
                int total = rows * C2;
                if (rt->nstate[i].d_dW) {
                    k_embedding_bwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_tokens_i32, rt->d_mm_train_ctrl, rt->d_mm_train_slots,
                        (const __half2*)dout, rt->nstate[i].d_dW,
                        rows, C2, n->vocab_size);
                }
                if (rt->d_mm_train_ctrl && rt->d_mm_train_slots && rt->d_mm_train_grads_f32) {
                    if (!accum_param && rt->mm_train_emb_dim > 0) {
                        size_t mm_rows = (size_t)B * (size_t)(g->nodes[0].H * g->nodes[0].W);
                        CUDA_CHECK(cudaMemsetAsync(rt->d_mm_train_grads_f32, 0,
                                                   mm_rows * (size_t)rt->mm_train_emb_dim * sizeof(float), rt->stream));
                    }
                    k_gather_multimodal_grads_ctrl_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->d_mm_train_ctrl, rt->d_mm_train_slots,
                        (const __half2*)dout, rt->d_mm_train_grads_f32, rows, C2,
                        rt->d_opt_state ? &rt->d_opt_state->loss_scale : NULL);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                int C2 = n->C / 2;
                int total = rows * C2;
                int G = (n->k > 0) ? n->k : 1;
                int n_pos = (n->pos2d_mode == 2) ? G : (G * G);
                if (rt->nstate[i].d_dW && !accum_param) {
                    CUDA_CHECK(cudaMemsetAsync(rt->nstate[i].d_dW, 0,
                                               (size_t)n_pos * (size_t)n->C * sizeof(float), rt->stream));
                }
                if (n->pos2d_mode == 2) {
                    k_pos_embed_1d_bwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half2*)dout, (__half2*)din, rt->nstate[i].d_dW,
                        B, n->H * n->W, G, C2);
                } else {
                    k_pos_embed_2d_bwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half2*)dout, (__half2*)din, rt->nstate[i].d_dW,
                        B, n->H, n->W, G, C2, n->pos2d_mode);
                }
                break;
            }
            case OP_PIXEL_SHUFFLE: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int r = (n->k > 0) ? n->k : 2;
                int C_in2 = in0->C / 2;
                int total = rows * (n->C / 2);
                k_pixel_shuffle_bwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)dout, (__half2*)din, B, n->H, n->W, C_in2, r);
                break;
            }
            case OP_TIME_EMBED: {
                if (n->is_ext_cond && rt->d_diff_cond_grad_f32) {
                    int total = B * n->C;
                    k_v12_cond_input_bwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, rt->d_diff_cond_grad_f32,
                        rt->d_opt_state ? &rt->d_opt_state->loss_scale : NULL,
                        B, n->C, rt->diff_cond_dim);
                }
                break;
            }
            case OP_GROUPNORM: {
                NodeGpuState *st = &rt->nstate[i];
                int G = (n->norm_groups > 0) ? n->norm_groups : 32;
                int S = n->H * n->W;
                if (st->d_dw_vec || st->d_dbeta) {
                    if (!accum_param) {
                        if (st->d_dw_vec)
                            CUDA_CHECK(cudaMemsetAsync(st->d_dw_vec, 0, (size_t)n->C * sizeof(float), rt->stream));
                        if (st->d_dbeta)
                            CUDA_CHECK(cudaMemsetAsync(st->d_dbeta, 0, (size_t)n->C * sizeof(float), rt->stream));
                    }
                    k_v12_groupnorm_bwd_params_h<<<n->C, 256, 0, rt->stream>>>(
                        (const __half*)in_act, (const __half*)dout, st->d_save_istd,
                        st->d_dw_vec, st->d_dbeta, B, S, n->C, G);
                }
                if (g->nodes[n->in0].cat != CAT_COORD) {
                    k_v12_groupnorm_bwd_dx_h<<<B * G, 256, 0, rt->stream>>>(
                        (const __half*)in_act, (const __half*)dout, st->d_w_vec,
                        st->d_save_istd, (__half*)din, B, S, n->C, G);
                }
                break;
            }
            case OP_ADALN: {
                NodeGpuState *st = &rt->nstate[i];
                const __half *mod_act = (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                __half *dmod = (__half*)(rt->d_grad_arena + g->nodes[n->in1].grad_offset);
                int S = n->H * n->W;
                if (g->nodes[n->in0].cat != CAT_COORD) {
                    k_v12_adaln_bwd_dx_h<<<rows, 256, 0, rt->stream>>>(
                        (const __half*)in_act, mod_act, (const __half*)dout,
                        st->d_save_istd, (__half*)din, B, S, n->C, n->adaln_rms);
                }
                k_v12_adaln_bwd_dmod_h<<<B * n->C, 256, 0, rt->stream>>>(
                    (const __half*)in_act, (const __half*)dout,
                    st->d_save_istd, dmod, B, S, n->C);
                break;
            }
            case OP_PIXEL_UNSHUFFLE: {
                const TkmNode *in0 = &g->nodes[n->in0];
                if (in0->cat != CAT_COORD) {
                    int r = (n->k > 0) ? n->k : 2;
                    int total = B * in0->H * in0->W * in0->C;
                    k_v12_pixel_unshuffle_bwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, (__half*)din, B, in0->H, in0->W, n->C, r);
                }
                break;
            }
            case OP_UPSAMPLE2D: {
                const TkmNode *in0 = &g->nodes[n->in0];
                if (in0->cat != CAT_COORD) {
                    int r = (n->k > 0) ? n->k : 2;
                    int total = B * in0->H * in0->W * n->C;
                    if (n->upsample_mode == 1) {
                        k_v12_upsample2d_bilinear_bwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                            (const __half*)dout, (__half*)din, B, in0->H, in0->W, n->C, r);
                    } else {
                        k_v12_upsample2d_nearest_bwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                            (const __half*)dout, (__half*)din, B, in0->H, in0->W, n->C, r);
                    }
                }
                break;
            }
            case OP_CONCAT: {
                const TkmNode *in0 = &g->nodes[n->in0];
                const TkmNode *in1 = &g->nodes[n->in1];
                __half *db = (__half*)(rt->d_grad_arena + in1->grad_offset);
                int total = rows * n->C;
                k_v12_concat_bwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)dout, (__half*)din, db, rows, in0->C, in1->C);
                break;
            }
            case OP_ADD: {
                __half *db = (__half*)(rt->d_grad_arena + g->nodes[n->in1].grad_offset);
                int S = n->H * n->W;
                int total = rows * n->C;
                if (g->nodes[n->in0].cat != CAT_COORD) {
                    k_v12_bcast_add_bwd_da_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, (__half*)din, total);
                }
                k_v12_bcast_add_bwd_db_h<<<B * n->C, 256, 0, rt->stream>>>(
                    (const __half*)dout, db, B, S, n->C);
                break;
            }
            case OP_MUL: {
                const __half *b_act = (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                __half *db = (__half*)(rt->d_grad_arena + g->nodes[n->in1].grad_offset);
                int S = n->H * n->W;
                int total = rows * n->C;
                if (g->nodes[n->in0].cat != CAT_COORD) {
                    k_v12_bcast_mul_bwd_da_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, b_act, (__half*)din, B, S, n->C);
                }
                k_v12_bcast_mul_bwd_db_h<<<B * n->C, 256, 0, rt->stream>>>(
                    (const __half*)dout, (const __half*)in_act, db, B, S, n->C);
                break;
            }
            case OP_BIAS: {
                int total = rows * n->C;
                if (g->nodes[n->in0].cat != CAT_COORD) {
                    k_v12_bcast_add_bwd_da_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, (__half*)din, total);
                }
                if (rt->nstate[i].d_dbias) {
                    k_reduce_bias_bwd_h<<<(n->C + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, rt->nstate[i].d_dbias, rows, n->C, accum_param);
                }
                break;
            }
            case OP_MOE_FFN: {
                exec_moe_bwd(rt, i, n, rows, in_act, dout, din, accum_param);
                break;
            }
            case OP_CONV1D: {
                exec_conv1d_bwd(rt, i, n, B, in_act, dout, din, accum_param);
                break;
            }
            case OP_CROSS_ATTN: {
                exec_cross_attn_bwd(rt, i, n, B, in_act, dout, din, accum_param);
                break;
            }
            case OP_GATED_DELTANET: {
                exec_gdn_bwd(rt, i, n, B, in_act, dout, din, accum_param);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                if (n->chunk_rows > 0) break;
                exec_fc_or_quant_lora_bwd(rt, i, n, rows, in_act, dout, din, accum_param);
                break;
            }
            case OP_CONV: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int kh = n->k > 0 ? n->k : 3, st = n->s > 0 ? n->s : 1, pad = n->p;
                const float *conv_beta = accum_param ? rt->d_one : rt->d_zero;
                if (in0->C == 1 && n->C == 32 && in0->H == 28 && in0->W == 28 &&
                    kh == 3 && st == 1 && pad == 1) {
                    if (rt->nstate[i].d_dW) {
                        if (!accum_param)
                            CUDA_CHECK(cudaMemsetAsync(rt->nstate[i].d_dW, 0, 9 * 32 * sizeof(float), rt->stream));
                        k_conv1_direct_c1_to_c32_dW_h<<<B, 256, 0, rt->stream>>>(
                            (const __half*)in_act, (const __half*)dout, rt->nstate[i].d_dW, B, in0->H, in0->W);
                    }
                    if (in0->cat != CAT_COORD) {
                        int in_elems = B * in0->H * in0->W;
                        k_conv1_direct_c1_to_c32_din_h<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                            (const __half*)dout, rt->nstate[i].d_W_h, (__half*)din, B, in0->H, in0->W);
                    }
                } else {
                    int K = rt->nstate[i].in_dim, N_out = rt->nstate[i].out_dim;
                    if (rt->nstate[i].d_dW) {
                        int out_col_elems = B * n->H * n->W * in0->C;
                        k_im2col_general_h<<<(out_col_elems + 255) / 256, 256, 0, rt->stream>>>(
                            (const __half*)in_act, rt->d_col_ws, B, in0->H, in0->W, in0->C,
                            n->H, n->W, kh, st, pad);
                        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            N_out, K, rows, rt->d_one,
                            dout, CUDA_R_16F, N_out, rt->d_col_ws, CUDA_R_16F, K,
                            conv_beta, rt->nstate[i].d_dW, CUDA_R_32F, N_out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                    if (in0->cat != CAT_COORD) {
                        int in_elems = B * in0->H * in0->W * in0->C;
                        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            K, rows, N_out, rt->d_one,
                            rt->nstate[i].d_W_h, CUDA_R_16F, N_out, dout, CUDA_R_16F, N_out,
                            rt->d_zero, rt->d_col_ws, CUDA_R_16F, K,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        k_col2im_general_h<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                            rt->d_col_ws, (__half*)din, B, in0->H, in0->W, in0->C,
                            n->H, n->W, kh, st, pad);
                    }
                }
                break;
            }
            case OP_MIXPOOL: {
                int total = B * n->H * n->W * (n->C / 2);
                k_mixpool2x2_bwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)dout, rt->nstate[i].d_save_mask, (__half2*)din,
                    B, n->H, n->W, n->C / 2, n->fval);
                break;
            }
            case OP_AVGPOOL: {
                int total = B * n->H * n->W * (n->C / 2);
                k_mixpool2x2_bwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)dout, NULL, (__half2*)din,
                    B, n->H, n->W, n->C / 2, 0.0f);
                break;
            }
            case OP_GQA_ATTN: {
                int Seq = n->H * n->W;
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                int q_stride  = fused ? ((n->q_heads + 2 * n->kv_heads) * hd) : (n->q_heads * hd);
                int kv_stride = fused ? q_stride : (n->kv_heads * hd);
                const __half *Q_p = (const __half*)in_act;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(rt->d_arena + g->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(rt->d_arena + g->nodes[n->in2].out_offset);
                __half *dQ_p = (__half*)din;
                __half *dK_p = fused ? (dQ_p + n->q_heads * hd) : (__half*)(rt->d_grad_arena + g->nodes[n->in1].grad_offset);
                __half *dV_p = fused ? (dQ_p + (n->q_heads + n->kv_heads) * hd) : (__half*)(rt->d_grad_arena + g->nodes[n->in2].grad_offset);
                dim3 grid_q(B * n->q_heads, (Seq + 31) / 32);
                dim3 grid_kv(B * n->kv_heads, (Seq + 31) / 32);
                float sc = 1.0f / sqrtf((float)hd);
                if (hd == 64) {
                    k_gqa_flash_attn_tc_bwd_dq<64><<<grid_q, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<64><<<grid_kv, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dK_p, dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 80) {
                    k_gqa_flash_attn_tc_bwd_dq<80><<<grid_q, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<80><<<grid_kv, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dK_p, dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 96) {
                    k_gqa_flash_attn_tc_bwd_dq<96><<<grid_q, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<96><<<grid_kv, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dK_p, dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 128) {
                    k_gqa_flash_attn_tc_bwd_dq<128><<<grid_q, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<128><<<grid_kv, 64, 0, rt->stream>>>(
                        Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                        rt->nstate[i].d_save_istd, dK_p, dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else {
                    int q_warps  = B * Seq * n->q_heads;
                    int kv_warps = B * Seq * n->kv_heads;
                    int out_stride = n->q_heads * hd;
                    if (hd <= 128) {
                        k_v12_spatial_attn_bwd_dq_h<4><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1);
                        k_v12_spatial_attn_bwd_dkv_h<4><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1);
                    } else if (hd <= 192) {
                        k_v12_spatial_attn_bwd_dq_h<6><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1);
                        k_v12_spatial_attn_bwd_dkv_h<6><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1);
                    } else {
                        k_v12_spatial_attn_bwd_dq_h<16><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1);
                        k_v12_spatial_attn_bwd_dkv_h<16><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1);
                    }
                }
                break;
            }
            case OP_FLATTEN:
                if (din != dout)
                    CUDA_CHECK(cudaMemcpyAsync(din, dout, g->nodes[n->in0].out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX:
                k_softmax_bwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)out_act, (const __half*)dout, (__half*)din, rows, n->C);
                break;
            default: break;
        }
    }
}

static void execute_backward_pass(TkmRuntime *rt) {
    execute_backward_pass_ex(rt, rt->graph.num_nodes - 1, 0);
}

static void record_full_step_stream(TkmRuntime *rt, int clear_loss) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;

    if (clear_loss)
        CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    if (rt->d_diff_cond_grad_f32 && rt->diff_cond_dim > 0) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_diff_cond_grad_f32, 0,
                                   (size_t)B * (size_t)rt->diff_cond_dim * sizeof(float), rt->stream));
    }
    for (int i = 0; i < rt->h_sgd.count; i++) {
        if (rt->h_sgd.zero_grad_each_step[i]) {
            CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
        }
    }
    k_opt_begin_step<<<1, 1, 0, rt->stream>>>(rt->d_opt_state);

    execute_forward_pass(rt, 0, B);
    execute_backward_pass(rt);

    if (rt->total_sgd_elems > 0) {
        int red_blks = (rt->total_sgd_elems + 255) / 256;
        if (red_blks > 512) red_blks = 512;
        k_opt_reduce_grad_norm<<<red_blks, 256, 0, rt->stream>>>(rt->d_sgd, rt->d_opt_state);
        k_opt_finalize_scale<<<1, 1, 0, rt->stream>>>(rt->d_opt_state, g->opt.grad_clip, g->opt.dynamic_loss_scale);
        if (g->opt.type == OPT_ADAMW) {
            k_tkm_multi_tensor_adamw<<<(rt->total_sgd_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_sgd, rt->d_opt_state, rt->d_lr,
                g->opt.beta1, g->opt.beta2, g->opt.eps, g->opt.weight_decay, rt->d_seed);
        } else {
            k_tkm_multi_tensor_sgd<<<(rt->total_sgd_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_sgd, rt->d_opt_state, rt->d_lr,
                g->opt.momentum, g->opt.weight_decay, rt->d_seed);
        }
    }
}

static size_t runtime_label_elements(const TkmGraph *g) {
    size_t lbl_elems = (size_t)g->batch_size;
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead &&
            (g->nodes[i].op == OP_SOFTMAX_CE || g->nodes[i].op == OP_SOFTMAX_FOCAL || g->nodes[i].op == OP_SOFTMAX_MSE)) {
            const TkmNode *lin = &g->nodes[g->nodes[i].in0];
            size_t cnt = (size_t)g->batch_size * lin->H * lin->W;
            if (cnt > lbl_elems) lbl_elems = cnt;
        }
    }
    return lbl_elems;
}

TkmRuntime *tkm_load_string(const char *dsl_text, int batch_size) {
    if (!dsl_text || batch_size <= 0) return NULL;
    return tkm_load_buffer(dsl_text, strlen(dsl_text), batch_size);
}

TkmRuntime *tkm_load_buffer(const char *dsl_data, size_t dsl_size, int batch_size) {
    if (!dsl_data || dsl_size == 0 || batch_size <= 0 || dsl_size > SIZE_MAX - 1) return NULL;
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return NULL;
    char *dsl_text = (char*)malloc(dsl_size + 1);
    if (!dsl_text) {
        free(g);
        return NULL;
    }
    memcpy(dsl_text, dsl_data, dsl_size);
    dsl_text[dsl_size] = '\0';
    tkm_parse_dsl(g, dsl_text, batch_size);
    tkm_optimize_and_bind(g);
    tkm_plan_memory(g);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite(g, cuda_src);
    free(cuda_src);
    free(dsl_text);
    free(g);
    return rt;
}

TkmRuntime *tkm_load_file(const char *tkm_path, int batch_size) {
    if (!tkm_path || batch_size <= 0) return NULL;
    FILE *f = fopen(tkm_path, "rb");
    if (!f) { perror(tkm_path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *dsl = (char*)malloc((size_t)sz);
    if (!dsl) {
        fclose(f);
        return NULL;
    }
    if (fread(dsl, 1, (size_t)sz, f) != (size_t)sz) {
        free(dsl);
        fclose(f);
        return NULL;
    }
    fclose(f);

    TkmRuntime *rt = tkm_load_buffer(dsl, (size_t)sz, batch_size);
    free(dsl);
    return rt;
}

static int graph_first_embedding_vocab(const TkmGraph *g) {
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].op == OP_EMBEDDING)
            return g->nodes[i].vocab_size;
    }
    return 0;
}

static void ensure_step_label_mode(TkmRuntime *rt, int want_i32) {
    if (rt->use_i32_labels != want_i32) {
        rt->use_i32_labels = want_i32;
        if (rt->graph_captured) {
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            if (rt->step_exec)  { cudaGraphExecDestroy(rt->step_exec); rt->step_exec = NULL; }
            if (rt->step_graph) { cudaGraphDestroy(rt->step_graph);   rt->step_graph = NULL; }
            rt->graph_captured = 0;
        }
    }
}

float tkm_runtime_step(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, float lr) {
    if (!rt || !rt->training_enabled) return 0.0f;
    ensure_step_label_mode(rt, 0);
    int B = rt->graph.batch_size;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;

    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems);
        int emb_v = graph_first_embedding_vocab(&rt->graph);
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_elems, emb_v);
        }
    }
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels, runtime_label_elements(&rt->graph) * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }

    if (!rt->graph_captured) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        record_full_step_stream(rt, 1);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
        rt->graph_captured = 1;
        printf("  [CUDA Graph] Full Fwd+Bwd+%s step captured into single cudaGraphExec_t!\n",
               rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
    }

    CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));

    float h_loss = 0.0f;
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        h_loss = *rt->h_pin_loss;
    }
    return h_loss;
}

float tkm_runtime_step_i32(TkmRuntime *rt, const float *h_input, const int32_t *h_labels, float lr) {
    if (!rt || !rt->training_enabled) return 0.0f;
    ensure_step_label_mode(rt, 1);
    int B = rt->graph.batch_size;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;

    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems);
        int emb_v = graph_first_embedding_vocab(&rt->graph);
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_elems, emb_v);
        }
    }
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, runtime_label_elements(&rt->graph) * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }

    if (!rt->graph_captured) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        record_full_step_stream(rt, 1);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
        rt->graph_captured = 1;
        printf("  [CUDA Graph] Full Fwd+Bwd+%s (i32) step captured into single cudaGraphExec_t!\n",
               rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
    }

    CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));

    float h_loss = 0.0f;
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        h_loss = *rt->h_pin_loss;
    }
    return h_loss;
}

float tkm_runtime_step_tokens(TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels, float lr) {
    if (!rt || !rt->training_enabled || !h_tokens) return 0.0f;
    ensure_step_label_mode(rt, 1);
    size_t tok_elems = (size_t)rt->graph.batch_size * rt->graph.nodes[0].H * rt->graph.nodes[0].W;

    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, runtime_label_elements(&rt->graph) * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }

    if (!rt->graph_captured) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        record_full_step_stream(rt, 1);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
        rt->graph_captured = 1;
        printf("  [CUDA Graph] Full Token-LM Fwd+Bwd+%s step captured into single cudaGraphExec_t!\n",
               rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
    }

    CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    h_loss = *rt->h_pin_loss;
    return h_loss;
}

size_t tkm_runtime_forward(TkmRuntime *rt, const float *h_input, float *h_output, size_t output_capacity) {
    if (!rt || !h_input || !h_output) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_forward requires a runtime and non-null input/output buffers.\n");
        return 0;
    }

    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    int output_id = -1;
    for (int i = g->num_nodes - 1; i >= 0; i--) {
        if (!g->nodes[i].dead) {
            output_id = i;
            break;
        }
    }
    if (output_id < 0 || g->nodes[output_id].op == OP_SOFTMAX_CE ||
        g->nodes[output_id].op == OP_SOFTMAX_FOCAL ||
        g->nodes[output_id].op == OP_SOFTMAX_MSE ||
        g->nodes[output_id].op == OP_MSE_LOSS) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_forward requires a graph ending in a tensor output, not a loss sink.\n");
        return 0;
    }

    const TkmNode *output = &g->nodes[output_id];
    size_t output_elems = (size_t)B * output->H * output->W * output->C;
    if (output_elems > 2147483647u) {
        fprintf(stderr, "[TKM API Error] Inference output exceeds the supported element count.\n");
        return 0;
    }
    if (output_capacity < output_elems) {
        fprintf(stderr, "[TKM API Error] Inference output buffer needs %zu floats; capacity is %zu.\n",
                output_elems, output_capacity);
        return 0;
    }
    __half *host_output = (__half*)malloc(output_elems * sizeof(__half));
    if (!host_output) {
        fprintf(stderr, "[TKM Error] Unable to allocate temporary inference output.\n");
        return 0;
    }

    CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems);
    execute_forward_pass(rt, 1, B);
    CUDA_CHECK(cudaMemcpyAsync(host_output, rt->d_arena + output->out_offset,
                               output_elems * sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    for (size_t i = 0; i < output_elems; i++) h_output[i] = __half2float(host_output[i]);
    free(host_output);
    return output_elems;
}

/* Evaluate single scalar loss of current state on GPU */
float tkm_eval_current_loss(TkmRuntime *rt) {
    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    execute_forward_pass(rt, 0, rt->graph.batch_size);
    float l = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&l, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return l;
}

/* Perturb element idx of node_id by delta in GPU arena */
void tkm_perturb_tensor(TkmRuntime *rt, int node_id, int elem_idx, float delta) {
    if (!rt || node_id < 0 || node_id >= rt->graph.num_nodes) return;
    const TkmNode *n = &rt->graph.nodes[node_id];
    if (n->out_buf_id < 0) {
        fprintf(stderr, "[TKM API Error] Cannot perturb Register-Only fused node #%d (%s).\n", node_id, n->tag);
        return;
    }
    __half *ptr = (__half*)(rt->d_arena + n->out_offset);
    k_perturb_f16<<<1, 1, 0, rt->stream>>>(ptr, elem_idx, delta);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
}

/* Sample analytical gradient of element idx from grad_arena */
float tkm_get_grad_sample(TkmRuntime *rt, int node_id, int elem_idx) {
    if (!rt || node_id < 0 || node_id >= rt->graph.num_nodes) return NAN;
    const TkmNode *n = &rt->graph.nodes[node_id];
    if (n->out_buf_id < 0) {
        fprintf(stderr, "[TKM API Error] Cannot sample grad of Register-Only fused node #%d (%s).\n", node_id, n->tag);
        return NAN;
    }
    __half val_h;
    CUDA_CHECK(cudaMemcpy(&val_h, (__half*)(rt->d_grad_arena + n->grad_offset) + elem_idx, sizeof(__half), cudaMemcpyDeviceToHost));
    return __half2float(val_h);
}

int tkm_runtime_eval(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, int count) {
    if (!rt || !h_input || !h_labels || count <= 0) return 0;

    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;
    int elems_per_example = in_elems / B;
    int total_correct = 0;

    CUDA_CHECK(cudaMemsetAsync(rt->d_corr_buf, 0, sizeof(int), rt->stream));
    for (int offset = 0; offset < count; offset += B) {
        int valid_examples = (count - offset < B) ? count - offset : B;
        size_t valid_elems = (size_t)valid_examples * elems_per_example;
        size_t batch_bytes = (size_t)in_elems * sizeof(float);
        size_t valid_bytes = valid_elems * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input + (size_t)offset * elems_per_example,
                                   valid_bytes, cudaMemcpyHostToDevice, rt->stream));
        if (valid_bytes < batch_bytes) {
            CUDA_CHECK(cudaMemsetAsync((char*)rt->d_input_f32 + valid_bytes, 0,
                                       batch_bytes - valid_bytes, rt->stream));
        }
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems);
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels + offset, (size_t)valid_examples * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
        if (valid_examples < B) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_labels + valid_examples, 0,
                                       (size_t)(B - valid_examples) * sizeof(uint8_t), rt->stream));
        }
        execute_forward_pass(rt, 1, valid_examples);
    }
    CUDA_CHECK(cudaMemcpyAsync(&total_correct, rt->d_corr_buf, sizeof(int), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return total_correct;
}

#define TKM_WEIGHT_MAGIC 0x544B4D31u

size_t tkm_runtime_input_elements(const TkmRuntime *rt) {
    if (!rt || rt->graph.batch_size <= 0 || rt->graph.num_nodes <= 0) return 0;
    const TkmNode *input = &rt->graph.nodes[0];
    return (size_t)rt->graph.batch_size * input->H * input->W * input->C;
}

size_t tkm_runtime_output_elements(const TkmRuntime *rt) {
    if (!rt || rt->graph.batch_size <= 0) return 0;
    for (int i = rt->graph.num_nodes - 1; i >= 0; i--) {
        const TkmNode *node = &rt->graph.nodes[i];
        if (!node->dead) {
            if (node->op == OP_SOFTMAX_CE || node->op == OP_SOFTMAX_FOCAL ||
                node->op == OP_SOFTMAX_MSE || node->op == OP_MSE_LOSS) return 0;
            return (size_t)rt->graph.batch_size * node->H * node->W * node->C;
        }
    }
    return 0;
}

size_t tkm_runtime_weight_bytes(const TkmRuntime *rt) {
    if (!rt || rt->h_sgd.count < 0 || rt->h_sgd.count > UINT32_MAX) return 0;
    size_t bytes = 2 * sizeof(uint32_t);
    for (int i = 0; i < rt->h_sgd.count; i++) {
        if (rt->h_sgd.size[i] < 0 ||
            bytes > SIZE_MAX - sizeof(uint32_t) ||
            (size_t)rt->h_sgd.size[i] > (SIZE_MAX - bytes - sizeof(uint32_t)) / sizeof(float)) {
            return 0;
        }
        bytes += sizeof(uint32_t) + (size_t)rt->h_sgd.size[i] * sizeof(float);
    }
    return bytes;
}

size_t tkm_runtime_trainable_bytes(const TkmRuntime *rt) {
    if (!rt) return 0;
    if (rt->training_enabled) {
        return (size_t)rt->total_sgd_elems * sizeof(float);
    }
    size_t total = 0;
    for (int i = 0; i < rt->graph.num_nodes; i++) {
        const NodeGpuState *st = &rt->nstate[i];
        if (st->lora_r > 0 && st->lora_slices > 0) {
            for (int s = 0; s < st->lora_slices; s++) {
                total += ((size_t)st->in_dim * (size_t)st->lora_r +
                          (size_t)st->lora_r * (size_t)st->lora_slice_n[s]) * sizeof(float);
            }
        }
    }
    return total;
}

int tkm_save_weights_buffer(TkmRuntime *rt, void *buffer, size_t capacity, size_t *out_size) {
    if (out_size) *out_size = 0;
    if (!rt) return 0;
    size_t required = tkm_runtime_weight_bytes(rt);
    if (required == 0) return 0;
    if (out_size) *out_size = required;
    if (!buffer || capacity < required) return 0;

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    uint8_t *dst = (uint8_t*)buffer;
    uint32_t magic = TKM_WEIGHT_MAGIC, nt = (uint32_t)rt->h_sgd.count;
    memcpy(dst, &magic, sizeof(magic)); dst += sizeof(magic);
    memcpy(dst, &nt, sizeof(nt)); dst += sizeof(nt);
    for (int i = 0; i < rt->h_sgd.count; i++) {
        uint32_t n = (uint32_t)rt->h_sgd.size[i];
        memcpy(dst, &n, sizeof(n)); dst += sizeof(n);
        float *h = (float*)malloc((size_t)n * sizeof(float));
        if (n > 0 && !h) return 0;
        if (rt->h_sgd.master[i]) {
            CUDA_CHECK(cudaMemcpy(h, rt->h_sgd.master[i], (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        } else if (rt->h_sgd.fp16_w[i]) {
            float *d_tmp = NULL;
            CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
            k_f16_to_f32<<<(n + 255) / 256, 256, 0, rt->stream>>>(rt->h_sgd.fp16_w[i], d_tmp, (int)n);
            CUDA_CHECK(cudaMemcpyAsync(h, d_tmp, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaFree(d_tmp));
        } else {
            if (n > 0) memset(h, 0, (size_t)n * sizeof(float));
        }
        memcpy(dst, h, (size_t)n * sizeof(float));
        dst += (size_t)n * sizeof(float);
        free(h);
    }
    return 1;
}

int tkm_load_weights_buffer(TkmRuntime *rt, const void *buffer, size_t size) {
    if (!rt || !buffer || size < 2 * sizeof(uint32_t)) return 0;
    const uint8_t *src = (const uint8_t*)buffer;
    uint32_t magic = 0, nt = 0;
    memcpy(&magic, src, sizeof(magic)); src += sizeof(magic);
    memcpy(&nt, src, sizeof(nt)); src += sizeof(nt);
    if (magic != TKM_WEIGHT_MAGIC || nt != (uint32_t)rt->h_sgd.count) return 0;
    size -= 2 * sizeof(uint32_t);
    for (int i = 0; i < rt->h_sgd.count; i++) {
        uint32_t n = 0;
        if (size < sizeof(uint32_t)) return 0;
        memcpy(&n, src, sizeof(n)); src += sizeof(n); size -= sizeof(n);
        if (n != (uint32_t)rt->h_sgd.size[i] ||
            (size_t)n > size / sizeof(float)) return 0;
        float *h = (float*)malloc((size_t)n * sizeof(float));
        if (n > 0 && !h) return 0;
        memcpy(h, src, (size_t)n * sizeof(float));
        src += (size_t)n * sizeof(float);
        size -= (size_t)n * sizeof(float);
        if (rt->h_sgd.master[i]) {
            CUDA_CHECK(cudaMemcpy(rt->h_sgd.master[i], h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
            if (rt->h_sgd.fp16_w[i]) {
                k_f32_to_f16<<<(n + 255) / 256, 256>>>(rt->h_sgd.master[i], rt->h_sgd.fp16_w[i], n);
            }
        } else if (rt->h_sgd.fp16_w[i]) {
            float *d_tmp = NULL;
            CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_tmp, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
            k_f32_to_f16<<<(n + 255) / 256, 256>>>(d_tmp, rt->h_sgd.fp16_w[i], n);
            CUDA_CHECK(cudaStreamSynchronize(0));
            CUDA_CHECK(cudaFree(d_tmp));
        }
        free(h);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return 1;
}

int tkm_save_weights(TkmRuntime *rt, const char *bin_path) {
    if (!rt || !bin_path) return 0;
    size_t size = tkm_runtime_weight_bytes(rt);
    if (size == 0) return 0;
    uint8_t *buffer = (uint8_t*)malloc(size);
    if (!buffer || !tkm_save_weights_buffer(rt, buffer, size, NULL)) {
        free(buffer);
        return 0;
    }
    FILE *f = fopen(bin_path, "wb");
    if (!f) { perror(bin_path); free(buffer); return 0; }
    int ok = fwrite(buffer, 1, size, f) == size;
    fclose(f);
    free(buffer);
    if (!ok) return 0;
    printf("  [TKM I/O] Saved %d learnable tensors (%d params) to '%s'\n",
           rt->h_sgd.count, rt->total_sgd_elems, bin_path);
    return 1;
}

int tkm_load_weights(TkmRuntime *rt, const char *bin_path) {
    if (!rt || !bin_path) return 0;
    FILE *f = fopen(bin_path, "rb");
    if (!f) { perror(bin_path); return 0; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long file_size = ftell(f);
    if (file_size <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 0; }
    size_t size = (size_t)file_size;
    uint8_t *buffer = (uint8_t*)malloc(size);
    if (!buffer || fread(buffer, 1, size, f) != size) {
        free(buffer);
        fclose(f);
        return 0;
    }
    fclose(f);
    int ok = tkm_load_weights_buffer(rt, buffer, size);
    free(buffer);
    if (ok) {
        printf("  [TKM I/O] Loaded %d learnable tensors (%d params) from '%s'\n",
               rt->h_sgd.count, rt->total_sgd_elems, bin_path);
    }
    return ok;
}

int tkm_runtime_train_dataset(TkmRuntime *rt, TkmDatasetNext next_batch,
                              void *user, size_t max_batches, float lr,
                              float *out_average_loss) {
    if (out_average_loss) *out_average_loss = 0.0f;
    if (!rt || !next_batch || rt->graph.batch_size <= 0) return 0;
    size_t input_elems = tkm_runtime_input_elements(rt);
    float *input = (float*)malloc(input_elems * sizeof(float));
    uint8_t *labels = (uint8_t*)malloc((size_t)rt->graph.batch_size * sizeof(uint8_t));
    if (!input || !labels) { free(input); free(labels); return 0; }
    size_t batches = 0;
    double loss_sum = 0.0;
    int result = 1;
    while (max_batches == 0 || batches < max_batches) {
        size_t count = 0;
        int status = next_batch(user, input, labels, (size_t)rt->graph.batch_size, &count);
        if (status == 0) break;
        if (status < 0 || count != (size_t)rt->graph.batch_size) { result = 0; break; }
        loss_sum += tkm_runtime_step(rt, input, labels, lr);
        batches++;
    }
    if (result && batches > 0 && out_average_loss) *out_average_loss = (float)(loss_sum / batches);
    free(input);
    free(labels);
    return result && batches > 0;
}

static float tkm_epoch_lr(float peak_lr, float min_lr_ratio, size_t step,
                          size_t total_steps, size_t warmup_steps) {
    float warmup = (warmup_steps > 0 && step < warmup_steps)
        ? (float)(step + 1) / (float)warmup_steps : 1.0f;
    float progress = total_steps > 1
        ? fminf((float)step / (float)(total_steps - 1), 1.0f) : 1.0f;
    float cosine = 0.5f * (1.0f + cosf(3.14159265358979323846f * progress));
    return peak_lr * warmup * (min_lr_ratio + (1.0f - min_lr_ratio) * cosine);
}

TkmDataset *tkm_dataset_create(TkmRuntime *rt, const float *h_images,
                               const uint8_t *h_labels, size_t num_samples) {
    if (!rt || !rt->training_enabled || !h_images || !h_labels || num_samples == 0) return NULL;
    TkmDataset *ds = (TkmDataset*)calloc(1, sizeof(*ds));
    if (!ds) return NULL;
    ds->rt = rt;
    ds->h_images = h_images;
    ds->h_labels = h_labels;
    ds->num_samples = num_samples;
    ds->sample_elems = (size_t)rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;

    if (num_samples > SIZE_MAX / ds->sample_elems ||
        num_samples * ds->sample_elems > (size_t)INT_MAX) {
        free(ds);
        return NULL;
    }
    CUDA_CHECK(cudaMallocHost(&ds->h_pin_order, num_samples * sizeof(uint32_t)));
    size_t fp16_bytes = num_samples * ds->sample_elems * sizeof(__half);
    if (fp16_bytes <= SIZE_MAX - num_samples) fp16_bytes += num_samples;
    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    ds->resident = fp16_bytes <= free_vram / 2;

    if (ds->resident) {
        __half *h_images_h = (__half*)malloc(num_samples * ds->sample_elems * sizeof(__half));
        if (!h_images_h) { tkm_dataset_free(ds); return NULL; }
        for (size_t i = 0; i < num_samples * ds->sample_elems; i++)
            h_images_h[i] = __float2half(h_images[i]);
        CUDA_CHECK(cudaMalloc(&ds->d_images_h, num_samples * ds->sample_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&ds->d_labels_u8, num_samples * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&ds->d_order, num_samples * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&ds->d_batch_idx, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&ds->d_global_step, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&ds->d_sched, sizeof(TkmSchedule)));
        CUDA_CHECK(cudaMemcpy(ds->d_images_h, h_images_h,
                              num_samples * ds->sample_elems * sizeof(__half),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds->d_labels_u8, h_labels, num_samples * sizeof(uint8_t),
                              cudaMemcpyHostToDevice));
        free(h_images_h);

        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        k_resident_gather<<<rt->graph.batch_size, 256, 0, rt->stream>>>(
            ds->d_images_h, ds->d_labels_u8, ds->d_order,
            (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), rt->d_labels,
            ds->d_batch_idx, (int)ds->sample_elems, rt->graph.batch_size);
        k_resident_advance_lr<<<1, 1, 0, rt->stream>>>(
            rt->d_lr, ds->d_batch_idx, ds->d_global_step, ds->d_sched);
        record_full_step_stream(rt, 0);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &ds->resident_graph));
        CUDA_CHECK(tkm_graph_instantiate(&ds->resident_exec, ds->resident_graph));
    } else {
        size_t in_bytes = (size_t)rt->graph.batch_size * ds->sample_elems * sizeof(float);
        for (int slot = 0; slot < 2; slot++) {
            CUDA_CHECK(cudaMallocHost(&ds->h_pin_in[slot], in_bytes));
            CUDA_CHECK(cudaMallocHost(&ds->h_pin_lbl[slot], (size_t)rt->graph.batch_size * sizeof(uint8_t)));
            CUDA_CHECK(cudaMallocHost(&ds->h_pin_lr[slot], sizeof(float)));
            CUDA_CHECK(cudaEventCreateWithFlags(&ds->slot_done[slot], cudaEventDisableTiming));
            *ds->h_pin_lr[slot] = 0.0f;
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, ds->h_pin_in[slot], in_bytes,
                                       cudaMemcpyHostToDevice, rt->stream));
            CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, ds->h_pin_lbl[slot],
                                       (size_t)rt->graph.batch_size * sizeof(uint8_t),
                                       cudaMemcpyHostToDevice, rt->stream));
            CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, ds->h_pin_lr[slot], sizeof(float),
                                       cudaMemcpyHostToDevice, rt->stream));
            k_f32_to_f16<<<((int)rt->graph.batch_size * (int)ds->sample_elems + 255) / 256,
                           256, 0, rt->stream>>>(
                rt->d_input_f32,
                (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset),
                (int)((size_t)rt->graph.batch_size * ds->sample_elems));
            record_full_step_stream(rt, 0);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &ds->stream_graph[slot]));
            CUDA_CHECK(tkm_graph_instantiate(&ds->stream_exec[slot], ds->stream_graph[slot]));
        }
    }
    ds->graphs_captured = 1;
    return ds;
}

void tkm_dataset_free(TkmDataset *ds) {
    if (!ds) return;
    if (ds->resident_exec) cudaGraphExecDestroy(ds->resident_exec);
    if (ds->resident_graph) cudaGraphDestroy(ds->resident_graph);
    for (int slot = 0; slot < 2; slot++) {
        if (ds->stream_exec[slot]) cudaGraphExecDestroy(ds->stream_exec[slot]);
        if (ds->stream_graph[slot]) cudaGraphDestroy(ds->stream_graph[slot]);
        if (ds->slot_done[slot]) cudaEventDestroy(ds->slot_done[slot]);
        if (ds->h_pin_in[slot]) cudaFreeHost(ds->h_pin_in[slot]);
        if (ds->h_pin_lbl[slot]) cudaFreeHost(ds->h_pin_lbl[slot]);
        if (ds->h_pin_lr[slot]) cudaFreeHost(ds->h_pin_lr[slot]);
    }
    if (ds->d_images_h) cudaFree(ds->d_images_h);
    if (ds->d_labels_u8) cudaFree(ds->d_labels_u8);
    if (ds->d_order) cudaFree(ds->d_order);
    if (ds->d_batch_idx) cudaFree(ds->d_batch_idx);
    if (ds->d_global_step) cudaFree(ds->d_global_step);
    if (ds->d_sched) cudaFree(ds->d_sched);
    if (ds->h_pin_order) cudaFreeHost(ds->h_pin_order);
    free(ds);
}

int tkm_dataset_is_resident(const TkmDataset *ds) {
    return ds ? ds->resident : 0;
}

int tkm_runtime_train_epoch(TkmRuntime *rt, TkmDataset *ds,
                            const uint32_t *h_order, float peak_lr,
                            float min_lr_ratio, size_t global_step_start,
                            size_t total_steps, size_t warmup_steps,
                            float *out_average_loss) {
    if (out_average_loss) *out_average_loss = 0.0f;
    if (!rt || !ds || ds->rt != rt || !ds->graphs_captured ||
        total_steps == 0 || peak_lr <= 0.0f || min_lr_ratio < 0.0f ||
        min_lr_ratio > 1.0f) return 0;
    size_t batch_size = (size_t)rt->graph.batch_size;
    size_t full_batches = ds->num_samples / batch_size;
    if (full_batches == 0 || global_step_start > UINT32_MAX ||
        total_steps > UINT32_MAX || warmup_steps > UINT32_MAX) return 0;

    if (h_order) memcpy(ds->h_pin_order, h_order, ds->num_samples * sizeof(uint32_t));
    else for (size_t i = 0; i < ds->num_samples; i++) ds->h_pin_order[i] = (uint32_t)i;

    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    if (ds->resident) {
        TkmSchedule sched = { peak_lr, min_lr_ratio, (uint32_t)total_steps, (uint32_t)warmup_steps };
        CUDA_CHECK(cudaMemcpyAsync(ds->d_order, ds->h_pin_order,
                                   ds->num_samples * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, rt->stream));
        uint32_t zero = 0, start = (uint32_t)global_step_start;
        CUDA_CHECK(cudaMemcpyAsync(ds->d_batch_idx, &zero, sizeof(zero),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(ds->d_global_step, &start, sizeof(start),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(ds->d_sched, &sched, sizeof(sched),
                                   cudaMemcpyHostToDevice, rt->stream));
        for (size_t b = 0; b < full_batches; b++)
            CUDA_CHECK(cudaGraphLaunch(ds->resident_exec, rt->stream));
    } else {
        size_t sample_bytes = ds->sample_elems * sizeof(float);
        for (size_t b = 0; b < full_batches; b++) {
            int slot = (int)(b & 1u);
            if (b >= 2) CUDA_CHECK(cudaEventSynchronize(ds->slot_done[slot]));
            for (size_t row = 0; row < batch_size; row++) {
                uint32_t source = ds->h_pin_order[b * batch_size + row];
                memcpy(ds->h_pin_in[slot] + row * ds->sample_elems,
                       ds->h_images + (size_t)source * ds->sample_elems, sample_bytes);
                ds->h_pin_lbl[slot][row] = ds->h_labels[source];
            }
            *ds->h_pin_lr[slot] = tkm_epoch_lr(peak_lr, min_lr_ratio,
                                               global_step_start + b,
                                               total_steps, warmup_steps);
            CUDA_CHECK(cudaGraphLaunch(ds->stream_exec[slot], rt->stream));
            CUDA_CHECK(cudaEventRecord(ds->slot_done[slot], rt->stream));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float),
                               cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (out_average_loss) *out_average_loss = *rt->h_pin_loss / (float)full_batches;
    return 1;
}

int tkm_runtime_eval_dataset(TkmRuntime *rt, TkmDatasetNext next_batch,
                             void *user, size_t max_batches,
                             int *out_correct, size_t *out_samples) {
    if (out_correct) *out_correct = 0;
    if (out_samples) *out_samples = 0;
    if (!rt || !next_batch || rt->graph.batch_size <= 0 ||
        tkm_runtime_input_elements(rt) > (size_t)INT_MAX) return 0;
    size_t input_elems = tkm_runtime_input_elements(rt);
    float *input = (float*)malloc(input_elems * sizeof(float));
    uint8_t *labels = (uint8_t*)malloc((size_t)rt->graph.batch_size * sizeof(uint8_t));
    if (!input || !labels) { free(input); free(labels); return 0; }
    size_t batches = 0, samples = 0;
    int correct = 0, result = 1;
    while (max_batches == 0 || batches < max_batches) {
        size_t count = 0;
        int status = next_batch(user, input, labels, (size_t)rt->graph.batch_size, &count);
        if (status == 0) break;
        if (status < 0 || count == 0 || count > (size_t)rt->graph.batch_size ||
            samples > SIZE_MAX - count || count > (size_t)INT_MAX) { result = 0; break; }
        correct += tkm_runtime_eval(rt, input, labels, (int)count);
        samples += count;
        batches++;
    }
    if (out_correct) *out_correct = correct;
    if (out_samples) *out_samples = samples;
    free(input);
    free(labels);
    return result && batches > 0;
}

static void free_kv_cache(TkmRuntime *rt) {
    if (!rt) return;
    TkmKvCache *kv = &rt->kv;
    if (kv->decode_exec)         cudaGraphExecDestroy(kv->decode_exec);
    if (kv->decode_cgraph)       cudaGraphDestroy(kv->decode_cgraph);
    if (kv->decode_mod)          cuModuleUnload(kv->decode_mod);
    if (kv->d_decode_arena)      cudaFree(kv->d_decode_arena);
    if (kv->d_decode_in_f32)     cudaFree(kv->d_decode_in_f32);
    if (kv->d_decode_tok_i32)    cudaFree(kv->d_decode_tok_i32);
    if (kv->d_decode_logits_f32) cudaFree(kv->d_decode_logits_f32);
    if (kv->spec_exec)           cudaGraphExecDestroy(kv->spec_exec);
    if (kv->spec_cgraph)         cudaGraphDestroy(kv->spec_cgraph);
    if (kv->spec_mod)            cuModuleUnload(kv->spec_mod);
    if (kv->d_spec_arena)        cudaFree(kv->d_spec_arena);
    if (kv->d_spec_ctrl)         cudaFree(kv->d_spec_ctrl);
    if (kv->d_splitkv_ml)        cudaFree(kv->d_splitkv_ml);
    if (kv->d_splitkv_acc)       cudaFree(kv->d_splitkv_acc);
    if (kv->d_sample_ws_f32)     cudaFree(kv->d_sample_ws_f32);
    if (kv->d_sample_cfg)        cudaFree(kv->d_sample_cfg);
    if (kv->d_sample_rng)        cudaFree(kv->d_sample_rng);
    if (kv->d_sampled_tok_i32)   cudaFree(kv->d_sampled_tok_i32);
    if (kv->d_token_history)     cudaFree(kv->d_token_history);
    if (kv->d_vocab_bitmask)     cudaFree(kv->d_vocab_bitmask);
    if (kv->d_vocab_mask_active) cudaFree(kv->d_vocab_mask_active);
    if (kv->d_spec_out_i32)      cudaFree(kv->d_spec_out_i32);
    if (kv->d_mm_embeds_h)       cudaFree(kv->d_mm_embeds_h);
    if (kv->d_mm_slot_map)       cudaFree(kv->d_mm_slot_map);
    if (kv->d_kv_pos)            cudaFree(kv->d_kv_pos);
    for (int l = 0; l < kv->num_kv_layers; l++) {
        if (kv->d_k_cache[l]) cudaFree(kv->d_k_cache[l]);
        if (kv->d_v_cache[l]) cudaFree(kv->d_v_cache[l]);
        if (kv->d_k_q8[l])    cudaFree(kv->d_k_q8[l]);
        if (kv->d_v_q8[l])    cudaFree(kv->d_v_q8[l]);
        if (kv->d_k_q4[l])    cudaFree(kv->d_k_q4[l]);
        if (kv->d_v_q4[l])    cudaFree(kv->d_v_q4[l]);
        if (kv->d_k_sc[l])    cudaFree(kv->d_k_sc[l]);
        if (kv->d_v_sc[l])    cudaFree(kv->d_v_sc[l]);
        if (kv->d_k_zp[l])     cudaFree(kv->d_k_zp[l]);
        if (kv->d_v_zp[l])     cudaFree(kv->d_v_zp[l]);
        if (kv->d_k_ex_val[l]) cudaFree(kv->d_k_ex_val[l]);
        if (kv->d_k_ex_idx[l]) cudaFree(kv->d_k_ex_idx[l]);
    }
    memset(kv, 0, sizeof(*kv));
}

static void free_paged_kv(TkmRuntime *rt) {
    if (!rt) return;
    TkmPagedKv *pk = &rt->paged;
    if (pk->prefill_mod)     cuModuleUnload(pk->prefill_mod);
    if (pk->batch_mod)       cuModuleUnload(pk->batch_mod);
    if (pk->d_prefill_arena) cudaFree(pk->d_prefill_arena);
    if (pk->d_batch_arena)   cudaFree(pk->d_batch_arena);
    if (pk->d_block_table)   cudaFree(pk->d_block_table);
    if (pk->d_rope_pos)      cudaFree(pk->d_rope_pos);
    if (pk->d_seq_ids)       cudaFree(pk->d_seq_ids);
    if (pk->d_base_pos)      cudaFree(pk->d_base_pos);
    if (pk->d_hist_lens)     cudaFree(pk->d_hist_lens);
    if (pk->d_tok_in_i32)    cudaFree(pk->d_tok_in_i32);
    if (pk->d_logits_f32)    cudaFree(pk->d_logits_f32);
    if (pk->d_sample_ws_f32) cudaFree(pk->d_sample_ws_f32);
    if (pk->d_sample_cfgs)   cudaFree(pk->d_sample_cfgs);
    if (pk->d_rng_states)    cudaFree(pk->d_rng_states);
    if (pk->d_history)       cudaFree(pk->d_history);
    if (pk->d_sampled_tok)   cudaFree(pk->d_sampled_tok);
    if (pk->d_bitmasks)      cudaFree(pk->d_bitmasks);
    if (pk->d_mask_active)   cudaFree(pk->d_mask_active);
    for (int l = 0; l < pk->num_kv_layers; l++) {
        if (pk->d_k_pool_h[l])  cudaFree(pk->d_k_pool_h[l]);
        if (pk->d_v_pool_h[l])  cudaFree(pk->d_v_pool_h[l]);
        if (pk->d_k_pool_q8[l]) cudaFree(pk->d_k_pool_q8[l]);
        if (pk->d_v_pool_q8[l]) cudaFree(pk->d_v_pool_q8[l]);
        if (pk->d_k_pool_sc[l]) cudaFree(pk->d_k_pool_sc[l]);
        if (pk->d_v_pool_sc[l]) cudaFree(pk->d_v_pool_sc[l]);
    }
    free(pk->h_block_ref_cnt);
    free(pk->h_block_cached);
    free(pk->h_block_parent);
    free(pk->h_block_hash);
    free(pk->h_block_lru);
    free(pk->h_block_tokens);
    free(pk->h_block_table);
    memset(pk, 0, sizeof(*pk));
}

void tkm_runtime_free(TkmRuntime *rt) {
    if (!rt) return;
    cudaStreamSynchronize(rt->stream);
    free_kv_cache(rt);
    free_paged_kv(rt);
    if (rt->nvrtc_mod)    cuModuleUnload(rt->nvrtc_mod);
    if (rt->step_exec)       cudaGraphExecDestroy(rt->step_exec);
    if (rt->step_graph)      cudaGraphDestroy(rt->step_graph);
    if (rt->diff_fwd_exec)   cudaGraphExecDestroy(rt->diff_fwd_exec);
    if (rt->diff_fwd_graph)  cudaGraphDestroy(rt->diff_fwd_graph);
    if (rt->d_arena)         cudaFree(rt->d_arena);
    if (rt->d_grad_arena)    cudaFree(rt->d_grad_arena);
    if (rt->d_input_f32)     cudaFree(rt->d_input_f32);
    if (rt->d_tokens_i32)    cudaFree(rt->d_tokens_i32);
    if (rt->d_labels)        cudaFree(rt->d_labels);
    if (rt->d_labels_i32)    cudaFree(rt->d_labels_i32);
    if (rt->d_valid_lbl_cnt) cudaFree(rt->d_valid_lbl_cnt);
    if (rt->d_col_ws)        cudaFree(rt->d_col_ws);
    if (rt->d_w4_dequant_ws) cudaFree(rt->d_w4_dequant_ws);
    if (rt->d_lora_tmp_ws)   cudaFree(rt->d_lora_tmp_ws);
    if (rt->d_lora_dtmp_ws)  cudaFree(rt->d_lora_dtmp_ws);
    if (rt->d_cublas_ws)     cudaFree(rt->d_cublas_ws);
    if (rt->d_sgd)           cudaFree(rt->d_sgd);
    if (rt->d_opt_state)     cudaFree(rt->d_opt_state);
    if (rt->d_one)              cudaFree(rt->d_one);
    if (rt->d_zero)             cudaFree(rt->d_zero);
    if (rt->d_zero_i32)         cudaFree(rt->d_zero_i32);
    if (rt->d_mrope_pos)          cudaFree(rt->d_mrope_pos);
    if (rt->d_mm_train_ctrl)      cudaFree(rt->d_mm_train_ctrl);
    if (rt->d_mm_train_slots)     cudaFree(rt->d_mm_train_slots);
    if (rt->d_mm_train_embeds_h)  cudaFree(rt->d_mm_train_embeds_h);
    if (rt->d_mm_train_grads_f32) cudaFree(rt->d_mm_train_grads_f32);
    if (rt->d_tok_weights_f32)  cudaFree(rt->d_tok_weights_f32);
    if (rt->d_tok_logprobs_f32) cudaFree(rt->d_tok_logprobs_f32);
    if (rt->d_emb_pool_f32)     cudaFree(rt->d_emb_pool_f32);
    if (rt->d_lr)               cudaFree(rt->d_lr);
    if (rt->d_loss_buf)      cudaFree(rt->d_loss_buf);
    if (rt->d_corr_buf)      cudaFree(rt->d_corr_buf);
    if (rt->d_seed)          cudaFree(rt->d_seed);
    if (rt->h_pin_loss)      cudaFreeHost(rt->h_pin_loss);
    if (rt->h_pin_lr)        cudaFreeHost(rt->h_pin_lr);
    if (rt->d_cross_ctx_len)      cudaFree(rt->d_cross_ctx_len);
    if (rt->d_cross_ctx_h)        cudaFree(rt->d_cross_ctx_h);
    if (rt->d_cross_ctx_grad_h)   cudaFree(rt->d_cross_ctx_grad_h);
    if (rt->d_cross_ctx_grad_f32) cudaFree(rt->d_cross_ctx_grad_f32);
    if (rt->d_diff_timesteps_f32) cudaFree(rt->d_diff_timesteps_f32);
    if (rt->d_diff_cond_active)   cudaFree(rt->d_diff_cond_active);
    if (rt->d_diff_cond_h)        cudaFree(rt->d_diff_cond_h);
    if (rt->d_diff_cond_grad_f32) cudaFree(rt->d_diff_cond_grad_f32);
    if (rt->d_target_f32)         cudaFree(rt->d_target_f32);
    if (rt->d_diff_alphas_bar)    cudaFree(rt->d_diff_alphas_bar);
    if (rt->moe_xfer_stream) {
        cudaStreamSynchronize(rt->moe_xfer_stream);
        cudaStreamDestroy(rt->moe_xfer_stream);
    }
    for (int s = 0; s < 2; s++) {
        if (rt->moe_xfer_done[s]) cudaEventDestroy(rt->moe_xfer_done[s]);
        if (rt->moe_comp_done[s]) cudaEventDestroy(rt->moe_comp_done[s]);
    }
    for (int i = 0; i < TKM_MAX_NODES; i++) {
        NodeGpuState *st = &rt->nstate[i];
        if (st->d_conv1d_state)    cudaFree(st->d_conv1d_state);
        if (st->d_conv1d_spec_in)  cudaFree(st->d_conv1d_spec_in);
        if (st->d_cross_q)         cudaFree(st->d_cross_q);
        if (st->d_cross_k)         cudaFree(st->d_cross_k);
        if (st->d_cross_v)         cudaFree(st->d_cross_v);
        if (st->d_cross_o)         cudaFree(st->d_cross_o);
        if (st->d_cross_dq)        cudaFree(st->d_cross_dq);
        if (st->d_cross_dk)        cudaFree(st->d_cross_dk);
        if (st->d_cross_dv)        cudaFree(st->d_cross_dv);
        if (st->d_cross_do)        cudaFree(st->d_cross_do);
        if (st->d_cross_lse)       cudaFree(st->d_cross_lse);
        if (st->d_gdn_qkv)         cudaFree(st->d_gdn_qkv);
        if (st->d_gdn_ba)          cudaFree(st->d_gdn_ba);
        if (st->d_gdn_o)           cudaFree(st->d_gdn_o);
        if (st->d_gdn_dqkv)        cudaFree(st->d_gdn_dqkv);
        if (st->d_gdn_dba)         cudaFree(st->d_gdn_dba);
        if (st->d_gdn_do)          cudaFree(st->d_gdn_do);
        if (st->d_gdn_state)       cudaFree(st->d_gdn_state);
        if (st->d_gdn_spec_states) cudaFree(st->d_gdn_spec_states);
        if (st->d_gdn_chk_states)  cudaFree(st->d_gdn_chk_states);
        if (st->d_gdn_chunk_ws)    cudaFree(st->d_gdn_chunk_ws);
        if (!st->aliased_weights) {
            if (st->d_W_master) cudaFree(st->d_W_master);
            if (st->d_W_h)      cudaFree(st->d_W_h);
            if (st->d_vW)       cudaFree(st->d_vW);
            if (st->d_v2W)      cudaFree(st->d_v2W);
            if (st->d_dW)       cudaFree(st->d_dW);
            if (st->d_W_q4)     cudaFree(st->d_W_q4);
            if (st->d_W_q8)     cudaFree(st->d_W_q8);
            if (st->d_W_qscales)cudaFree(st->d_W_qscales);
            if (st->d_W_qzeros) cudaFree(st->d_W_qzeros);
            if (st->d_moe_down_q4)      cudaFree(st->d_moe_down_q4);
            if (st->d_moe_down_q8)      cudaFree(st->d_moe_down_q8);
            if (st->d_moe_down_qscales) cudaFree(st->d_moe_down_qscales);
            if (st->d_moe_down_qzeros)  cudaFree(st->d_moe_down_qzeros);
            if (st->d_moe_sh_gu_q4)     cudaFree(st->d_moe_sh_gu_q4);
            if (st->d_moe_sh_dn_q4)     cudaFree(st->d_moe_sh_dn_q4);
            if (st->d_moe_sh_gu_q8)     cudaFree(st->d_moe_sh_gu_q8);
            if (st->d_moe_sh_dn_q8)     cudaFree(st->d_moe_sh_dn_q8);
            if (st->d_moe_sh_gu_sc)     cudaFree(st->d_moe_sh_gu_sc);
            if (st->d_moe_sh_dn_sc)     cudaFree(st->d_moe_sh_dn_sc);
            if (st->d_moe_sh_gu_zp)     cudaFree(st->d_moe_sh_gu_zp);
            if (st->d_moe_sh_dn_zp)     cudaFree(st->d_moe_sh_dn_zp);
        }
        if (st->d_moe_topk_idx)  cudaFree(st->d_moe_topk_idx);
        if (st->d_moe_topk_w)    cudaFree(st->d_moe_topk_w);
        if (st->d_moe_h)         cudaFree(st->d_moe_h);
        if (st->d_moe_probs)     cudaFree(st->d_moe_probs);
        if (st->d_moe_uv)        cudaFree(st->d_moe_uv);
        if (st->d_moe_ye)        cudaFree(st->d_moe_ye);
        if (st->d_moe_dw_tok)    cudaFree(st->d_moe_dw_tok);
        if (st->d_moe_dg)        cudaFree(st->d_moe_dg);
        if (st->d_moe_duv)       cudaFree(st->d_moe_duv);
        if (st->d_moe_sh_gu)     cudaFree(st->d_moe_sh_gu);
        if (st->d_moe_sh_h)      cudaFree(st->d_moe_sh_h);
        if (st->d_moe_sh_y)      cudaFree(st->d_moe_sh_y);
        if (st->d_moe_sh_dgu)    cudaFree(st->d_moe_sh_dgu);
        if (st->d_moe_sh_dh)     cudaFree(st->d_moe_sh_dh);
        if (st->d_moe_sh_dy)     cudaFree(st->d_moe_sh_dy);
        if (st->d_moe_sh_uv)     cudaFree(st->d_moe_sh_uv);
        if (st->d_moe_sh_ys)     cudaFree(st->d_moe_sh_ys);
        if (st->d_moe_sh_gprob)  cudaFree(st->d_moe_sh_gprob);
        if (st->d_moe_grp_cnt)   cudaFree(st->d_moe_grp_cnt);
        if (st->d_moe_grp_off)   cudaFree(st->d_moe_grp_off);
        if (st->d_moe_grp_rk)    cudaFree(st->d_moe_grp_rk);
        if (st->d_moe_rk_to_pos) cudaFree(st->d_moe_rk_to_pos);
        if (st->h_pin_grp_off)   cudaFreeHost(st->h_pin_grp_off);
        if (st->d_moe_grp_x)     cudaFree(st->d_moe_grp_x);
        if (st->d_moe_grp_gu)    cudaFree(st->d_moe_grp_gu);
        if (st->d_moe_grp_h)     cudaFree(st->d_moe_grp_h);
        if (st->d_moe_grp_y)     cudaFree(st->d_moe_grp_y);
        if (st->h_pin_moe_gu)       cudaFreeHost(st->h_pin_moe_gu);
        if (st->h_pin_moe_gu_sc)    cudaFreeHost(st->h_pin_moe_gu_sc);
        if (st->h_pin_moe_gu_zp)    cudaFreeHost(st->h_pin_moe_gu_zp);
        if (st->h_pin_moe_dn)       cudaFreeHost(st->h_pin_moe_dn);
        if (st->h_pin_moe_dn_sc)    cudaFreeHost(st->h_pin_moe_dn_sc);
        if (st->h_pin_moe_dn_zp)    cudaFreeHost(st->h_pin_moe_dn_zp);
        if (st->h_pin_moe_topk_idx) cudaFreeHost(st->h_pin_moe_topk_idx);
        for (int s = 0; s < 2; s++) {
            if (st->d_moe_stage_gu[s])    cudaFree(st->d_moe_stage_gu[s]);
            if (st->d_moe_stage_gu_sc[s]) cudaFree(st->d_moe_stage_gu_sc[s]);
            if (st->d_moe_stage_gu_zp[s]) cudaFree(st->d_moe_stage_gu_zp[s]);
            if (st->d_moe_stage_dn[s])    cudaFree(st->d_moe_stage_dn[s]);
            if (st->d_moe_stage_dn_sc[s]) cudaFree(st->d_moe_stage_dn_sc[s]);
            if (st->d_moe_stage_dn_zp[s]) cudaFree(st->d_moe_stage_dn_zp[s]);
        }
        if (st->d_lora_scale)   cudaFree(st->d_lora_scale);
        for (int s = 0; s < 3; s++) {
            if (st->d_lora_A_master[s]) cudaFree(st->d_lora_A_master[s]);
            if (st->d_lora_A_h[s])      cudaFree(st->d_lora_A_h[s]);
            if (st->d_lora_vA[s])       cudaFree(st->d_lora_vA[s]);
            if (st->d_lora_v2A[s])      cudaFree(st->d_lora_v2A[s]);
            if (st->d_lora_dA[s])       cudaFree(st->d_lora_dA[s]);
            if (st->d_lora_B_master[s]) cudaFree(st->d_lora_B_master[s]);
            if (st->d_lora_B_h[s])      cudaFree(st->d_lora_B_h[s]);
            if (st->d_lora_vB[s])       cudaFree(st->d_lora_vB[s]);
            if (st->d_lora_v2B[s])      cudaFree(st->d_lora_v2B[s]);
            if (st->d_lora_dB[s])       cudaFree(st->d_lora_dB[s]);
        }
        if (st->d_bias)     cudaFree(st->d_bias);
        if (st->d_vbias)    cudaFree(st->d_vbias);
        if (st->d_v2bias)   cudaFree(st->d_v2bias);
        if (st->d_dbias)    cudaFree(st->d_dbias);
        if (st->d_w_vec)    cudaFree(st->d_w_vec);
        if (st->d_vw_vec)   cudaFree(st->d_vw_vec);
        if (st->d_v2w_vec)  cudaFree(st->d_v2w_vec);
        if (st->d_dw_vec)   cudaFree(st->d_dw_vec);
        if (st->d_beta)     cudaFree(st->d_beta);
        if (st->d_vbeta)    cudaFree(st->d_vbeta);
        if (st->d_v2beta)   cudaFree(st->d_v2beta);
        if (st->d_dbeta)    cudaFree(st->d_dbeta);
        if (st->d_save_istd) cudaFree(st->d_save_istd);
        if (st->d_save_xhat) cudaFree(st->d_save_xhat);
        if (st->d_save_mask) cudaFree(st->d_save_mask);
    }
    cublasDestroy(rt->cublas);
    cudaStreamDestroy(rt->stream);
    free(rt);
}

/* =========================================================================
   Audit & Introspection C Hooks (Used by tests/tkm_audit_*)
   ========================================================================= */
extern "C" {

const TkmGraph *tkm_runtime_get_graph(const TkmRuntime *rt) {
    return rt ? &rt->graph : NULL;
}

int tkm_audit_check_runtime_pointers(const TkmRuntime *rt) {
    if (!rt) return 1;
    int errs = 0;
    const TkmGraph *g = &rt->graph;
    for (int i = 1; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if ((n->op == OP_CONV || n->op == OP_CONV1D || n->op == OP_POS_EMBED_2D || n->op == OP_CROSS_ATTN) &&
            rt->nstate[i].d_W_h == NULL) errs++;
        if (n->op == OP_GATED_DELTANET) {
            const NodeGpuState *st = &rt->nstate[i];
            if (!st->d_W_h || !st->d_bias || !st->d_gdn_state) errs++;
            if (n->quant_type == TKM_QUANT_W4A16 && (!st->d_W_q4 || !st->d_moe_down_q4)) errs++;
            if (n->quant_type == TKM_QUANT_W8A16 && (!st->d_W_q8 || !st->d_moe_down_q8)) errs++;
        }
        if (n->op == OP_EMBEDDING) {
            const NodeGpuState *st = &rt->nstate[i];
            if (n->quant_type == TKM_QUANT_W4A16) {
                if (!st->d_W_q4 || !st->d_W_qscales || !st->d_W_qzeros) errs++;
            } else if (n->quant_type == TKM_QUANT_W8A16) {
                if (!st->d_W_q8 || !st->d_W_qscales) errs++;
            } else if (!st->d_W_h) {
                errs++;
            }
        }
        if (n->op == OP_FC || n->op == OP_FC_TWIN_FUSED || n->op == OP_FC_QKV_FUSED) {
            const NodeGpuState *st = &rt->nstate[i];
            if (n->quant_type == TKM_QUANT_W4A16) {
                if (!st->d_W_q4 || !st->d_W_qscales || !st->d_W_qzeros) errs++;
            } else if (n->quant_type == TKM_QUANT_W8A16) {
                if (!st->d_W_q8 || !st->d_W_qscales) errs++;
            } else if (!st->d_W_h) {
                errs++;
            }
            if (n->lora_r > 0) {
                if (!st->d_lora_scale || st->lora_slices <= 0) errs++;
                for (int s = 0; s < st->lora_slices; s++) {
                    if (!st->d_lora_A_h[s] || !st->d_lora_B_h[s]) errs++;
                    if (rt->training_enabled && (!st->d_lora_dA[s] || !st->d_lora_dB[s])) errs++;
                }
            }
        }
    }
    return errs;
}

TkmRuntime *tkm_audit_compile_dsl(const char *dsl_text, int batch_size,
                                  int enable_peephole, int enable_vertical_fusion,
                                  int training_enabled, int strict_ieee) {
    if (!dsl_text || batch_size <= 0) return NULL;
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return NULL;
    tkm_parse_dsl(g, dsl_text, batch_size);
    tkm_optimize_and_bind_ex(g, enable_peephole, enable_vertical_fusion);
    tkm_plan_memory_ex(g, training_enabled);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite_ex(g, cuda_src, training_enabled, strict_ieee);
    free(cuda_src);
    free(g);
    return rt;
}

int tkm_audit_get_node_dims(const TkmRuntime *rt, int nid, int *in_dim, int *out_dim) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    if (in_dim)  *in_dim  = rt->nstate[nid].in_dim;
    if (out_dim) *out_dim = rt->nstate[nid].out_dim;
    return 1;
}

int tkm_audit_read_node_weights(TkmRuntime *rt, int nid, float *h_W, float *h_bias,
                                float *h_w_vec, float *h_beta, int from_fp16_w) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = rt->graph.nodes[nid].C;
    int bn = st->bias_elems > 0 ? st->bias_elems : C;
    int wn = st->in_dim * st->out_dim;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_W && wn > 0) {
        if ((from_fp16_w || !st->d_W_master) && st->d_W_h) {
            float *d_tmp = NULL;
            CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)wn * sizeof(float)));
            k_f16_to_f32<<<(wn + 255) / 256, 256, 0, rt->stream>>>(st->d_W_h, d_tmp, wn);
            CUDA_CHECK(cudaMemcpyAsync(h_W, d_tmp, (size_t)wn * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaFree(d_tmp));
        } else if (st->d_W_master) {
            CUDA_CHECK(cudaMemcpy(h_W, st->d_W_master, (size_t)wn * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    if (h_bias  && st->d_bias  && bn > 0) CUDA_CHECK(cudaMemcpy(h_bias,  st->d_bias,  (size_t)bn * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_w_vec && st->d_w_vec && C > 0)  CUDA_CHECK(cudaMemcpy(h_w_vec, st->d_w_vec, (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_beta  && st->d_beta  && C > 0)  CUDA_CHECK(cudaMemcpy(h_beta,  st->d_beta,  (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_audit_write_node_weights(TkmRuntime *rt, int nid, const float *h_W, const float *h_bias,
                                 const float *h_w_vec, const float *h_beta) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = rt->graph.nodes[nid].C;
    int bn = st->bias_elems > 0 ? st->bias_elems : C;
    int wn = st->in_dim * st->out_dim;
    if (h_W && wn > 0) {
        if (st->d_W_master)
            CUDA_CHECK(cudaMemcpyAsync(st->d_W_master, h_W, (size_t)wn * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        if (st->d_W_h) {
            float *d_src = st->d_W_master;
            float *d_tmp = NULL;
            if (!d_src) {
                CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)wn * sizeof(float)));
                CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_W, (size_t)wn * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
                d_src = d_tmp;
            }
            k_f32_to_f16<<<(wn + 255) / 256, 256, 0, rt->stream>>>(d_src, st->d_W_h, wn);
            if (d_tmp) {
                CUDA_CHECK(cudaStreamSynchronize(rt->stream));
                CUDA_CHECK(cudaFree(d_tmp));
            }
        }
    }
    if (h_bias  && st->d_bias  && bn > 0) CUDA_CHECK(cudaMemcpyAsync(st->d_bias,  h_bias,  (size_t)bn * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    if (h_w_vec && st->d_w_vec && C > 0)  CUDA_CHECK(cudaMemcpyAsync(st->d_w_vec, h_w_vec, (size_t)C  * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    if (h_beta  && st->d_beta  && C > 0)  CUDA_CHECK(cudaMemcpyAsync(st->d_beta,  h_beta,  (size_t)C  * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_read_node_grads(TkmRuntime *rt, int nid, float *h_dW, float *h_dbias,
                              float *h_dw_vec, float *h_dbeta) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = rt->graph.nodes[nid].C;
    int bn = st->bias_elems > 0 ? st->bias_elems : C;
    int wn = st->in_dim * st->out_dim;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_dW     && st->d_dW     && wn > 0) CUDA_CHECK(cudaMemcpy(h_dW,     st->d_dW,     (size_t)wn * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_dbias  && st->d_dbias  && bn > 0) CUDA_CHECK(cudaMemcpy(h_dbias,  st->d_dbias,  (size_t)bn * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_dw_vec && st->d_dw_vec && C > 0)  CUDA_CHECK(cudaMemcpy(h_dw_vec, st->d_dw_vec, (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_dbeta  && st->d_dbeta  && C > 0)  CUDA_CHECK(cudaMemcpy(h_dbeta,  st->d_dbeta,  (size_t)C  * sizeof(float), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_audit_read_node_mask(TkmRuntime *rt, int nid, uint16_t *h_mask, size_t count) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes || !h_mask) return 0;
    if (!rt->nstate[nid].d_save_mask) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(h_mask, rt->nstate[nid].d_save_mask, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_audit_pull_save_istd(TkmRuntime *rt, int nid, float *dst, size_t max_elems, size_t *out_elems) {
    if (out_elems) *out_elems = 0;
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes || !rt->nstate[nid].d_save_istd) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    size_t rows = (size_t)rt->graph.batch_size * n->H * n->W;
    size_t safe_elems = rows;
    if (n->op == OP_GQA_ATTN) safe_elems = rows * (size_t)n->q_heads;
    if (safe_elems > max_elems) safe_elems = max_elems;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(dst, rt->nstate[nid].d_save_istd, safe_elems * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_elems) *out_elems = safe_elems;
    return 1;
}

int tkm_audit_read_arena_f32(TkmRuntime *rt, int nid, int is_grad, float *dst, size_t elems) {
    if (!rt || !dst || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->out_buf_id < 0) return 0;
    uint8_t *base = is_grad ? rt->d_grad_arena : rt->d_arena;
    if (!base) return 0;
    const __half *src_h = (const __half*)(base + (is_grad ? n->grad_offset : n->out_offset));
    float *d_tmp = NULL;
    CUDA_CHECK(cudaMalloc(&d_tmp, elems * sizeof(float)));
    k_f16_to_f32<<<((int)elems + 255) / 256, 256, 0, rt->stream>>>(src_h, d_tmp, (int)elems);
    CUDA_CHECK(cudaMemcpyAsync(dst, d_tmp, elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_tmp));
    return 1;
}

int tkm_audit_fill_grad_arena(TkmRuntime *rt, float fill_val) {
    if (!rt || !rt->d_grad_arena) return 0;
    int n_halves = (int)(rt->graph.grad_arena_bytes / sizeof(__half));
    k_fill_f16<<<(n_halves + 255) / 256, 256, 0, rt->stream>>>((__half*)rt->d_grad_arena, n_halves, fill_val);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_exec_fwd_bwd_only(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels,
                                const float *h_ext_dout, int freeze_seed, uint32_t seed_val,
                                float *out_loss) {
    if (!rt || !rt->training_enabled) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;

    if (freeze_seed) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_seed, &seed_val, sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems);
        int emb_v = graph_first_embedding_vocab(g);
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_elems, emb_v);
        }
    }
    if (h_labels) {
        size_t lbl_elems = (size_t)B * g->nodes[0].H * g->nodes[0].W;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels, lbl_elems * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }

    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    for (int i = 0; i < rt->h_sgd.count; i++) {
        CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
    }

    execute_forward_pass(rt, 0, B);

    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int is_loss = (g->nodes[last_id].op == OP_SOFTMAX_CE ||
                   g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
                   g->nodes[last_id].op == OP_SOFTMAX_MSE);
    if (!is_loss && h_ext_dout) {
        int out_elems = B * g->nodes[last_id].H * g->nodes[last_id].W * g->nodes[last_id].C;
        float *d_dout_f32 = NULL;
        CUDA_CHECK(cudaMalloc(&d_dout_f32, (size_t)out_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_dout_f32, h_ext_dout, (size_t)out_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(out_elems + 255) / 256, 256, 0, rt->stream>>>(
            d_dout_f32, (__half*)(rt->d_grad_arena + g->nodes[last_id].grad_offset), out_elems);
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaFree(d_dout_f32));
    }

    execute_backward_pass(rt);

    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (out_loss) *out_loss = loss;
    return 1;
}

int tkm_audit_exec_fwd_bwd_i32(TkmRuntime *rt, const float *h_input, const int32_t *h_tokens,
                               const int32_t *h_labels_i32, float *out_loss) {
    if (!rt || !rt->training_enabled) return 0;
    ensure_step_label_mode(rt, 1);
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    size_t lbl_elems = runtime_label_elements(g);

    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems);
    }
    if (h_tokens) {
        size_t tok_elems = (size_t)B * g->nodes[0].H * g->nodes[0].W;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_labels_i32) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels_i32, lbl_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }

    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    for (int i = 0; i < rt->h_sgd.count; i++) {
        CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
    }

    execute_forward_pass(rt, 0, B);
    execute_backward_pass(rt);

    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (out_loss) *out_loss = loss;
    return 1;
}

float tkm_audit_step_eager(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, float lr) {
    int B = rt->graph.batch_size;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;
    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems);
    }
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels, runtime_label_elements(&rt->graph) * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    record_full_step_stream(rt, 1);
    float h_loss = 0.0f;
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        h_loss = *rt->h_pin_loss;
    } else {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    return h_loss;
}

static int ptr_in_range(const void *p, const void *base, size_t bytes) {
    if (!p || !base || bytes == 0) return 0;
    uintptr_t up = (uintptr_t)p, ub = (uintptr_t)base;
    return (up >= ub) && (up < ub + bytes);
}

int tkm_audit_inspect_step_graph(TkmRuntime *rt, int verbose) {
    if (!rt || !rt->graph_captured || !rt->step_graph) return 1;
    size_t num_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(rt->step_graph, NULL, &num_nodes));
    if (num_nodes == 0) return 1;

    cudaGraphNode_t *gnodes = (cudaGraphNode_t*)calloc(num_nodes, sizeof(cudaGraphNode_t));
    CUDA_CHECK(cudaGraphGetNodes(rt->step_graph, gnodes, &num_nodes));

    int errors = 0, n_kernels = 0, n_memsets = 0, matched_nvrtc = 0;
    for (size_t k = 0; k < num_nodes; k++) {
        cudaGraphNodeType ntype;
        CUDA_CHECK(cudaGraphNodeGetType(gnodes[k], &ntype));
        if (ntype == cudaGraphNodeTypeMemset) {
            n_memsets++;
        } else if (ntype == cudaGraphNodeTypeKernel) {
            n_kernels++;
            CUDA_KERNEL_NODE_PARAMS ckp;
            memset(&ckp, 0, sizeof(ckp));
            if (cuGraphKernelNodeGetParams((CUgraphNode)gnodes[k], &ckp) != CUDA_SUCCESS) {
                continue;
            }
            for (int gid = 0; gid < rt->graph.num_groups; gid++) {
                int is_fwd = (ckp.func == rt->fwd_funcs[gid]);
                int is_bwd = (ckp.func == rt->bwd_funcs[gid]);
                if (!is_fwd && !is_bwd) continue;
                matched_nvrtc++;
                const TkmKernelSig *sig = is_fwd ? &rt->graph.groups[gid].fwd_sig : &rt->graph.groups[gid].bwd_sig;
                if ((int)ckp.gridDimX != sig->grid_x || (int)ckp.blockDimX != sig->block_x) {
                    fprintf(stderr, "  [Graph-Audit FAIL] %s grid/block mismatch: got (%u,%u), expected (%d,%d)\n",
                            sig->func_name, ckp.gridDimX, ckp.blockDimX, sig->grid_x, sig->block_x);
                    errors++;
                }
                if (!ckp.kernelParams) {
                    fprintf(stderr, "  [Graph-Audit FAIL] %s has NULL kernelParams in captured graph!\n", sig->func_name);
                    errors++;
                    continue;
                }
                for (int a = 0; a < sig->num_args; a++) {
                    void *captured_ptr = *(void * const *)ckp.kernelParams[a];
                    void *expected_ptr = resolve_arg_ptr(rt, &sig->args[a]);
                    if (!captured_ptr || captured_ptr != expected_ptr) {
                        fprintf(stderr, "  [Graph-Audit FAIL] %s arg[%d] (%s) pointer mismatch: captured=%p expected=%p\n",
                                sig->func_name, a, sig->args[a].c_name, captured_ptr, expected_ptr);
                        errors++;
                    }
                    int nid = sig->args[a].node_id;
                    if (sig->args[a].kind == KARG_IN_MAIN || sig->args[a].kind == KARG_OUT_MAIN || sig->args[a].kind == KARG_BRANCH_IN) {
                        if (nid < 0 || rt->graph.nodes[nid].out_buf_id < 0 ||
                            !ptr_in_range(captured_ptr, rt->d_arena, rt->graph.total_arena_bytes)) {
                            fprintf(stderr, "  [Graph-Audit FAIL] %s arg[%d] (%s) bound invalid/register-only arena node #%d!\n",
                                    sig->func_name, a, sig->args[a].c_name, nid);
                            errors++;
                        }
                    } else if (sig->args[a].kind == KARG_DOUT_MAIN || sig->args[a].kind == KARG_DIN_MAIN || sig->args[a].kind == KARG_DBRANCH_OUT) {
                        if (nid < 0 || rt->graph.nodes[nid].out_buf_id < 0 ||
                            !ptr_in_range(captured_ptr, rt->d_grad_arena, rt->graph.grad_arena_bytes)) {
                            fprintf(stderr, "  [Graph-Audit FAIL] %s arg[%d] (%s) bound invalid/register-only grad_arena node #%d!\n",
                                    sig->func_name, a, sig->args[a].c_name, nid);
                            errors++;
                        }
                    }
                }
            }
        }
    }

    if (n_memsets < 2) {
        fprintf(stderr, "  [Graph-Audit FAIL] Captured step graph missing mandatory arena/loss memset nodes (found %d)!\n", n_memsets);
        errors++;
    }
    if (verbose) {
        printf("  [Graph-Audit] Inspected %zu Graph nodes (%d kernels, %d memsets, %d NVRTC PlasmaGroup bindings verified) -> %s\n",
               num_nodes, n_kernels, n_memsets, matched_nvrtc, errors == 0 ? "PASS" : "FAIL!");
    }
    free(gnodes);
    return errors;
}

int tkm_audit_snapshot_weights(TkmRuntime *rt, float **out_master, uint16_t **out_fp16,
                               float **out_vel, size_t *out_total, uint32_t *out_seed) {
    if (!rt) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    size_t tot = (size_t)rt->total_sgd_elems;
    if (out_total) *out_total = tot;
    if (out_seed && rt->d_seed) {
        CUDA_CHECK(cudaMemcpy(out_seed, rt->d_seed, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    if (tot == 0) return 1;
    if (out_master) *out_master = (float*)calloc(tot, sizeof(float));
    if (out_fp16)   *out_fp16   = (uint16_t*)calloc(tot, sizeof(uint16_t));
    if (out_vel)    *out_vel    = (float*)calloc(tot, sizeof(float));
    for (int i = 0; i < rt->h_sgd.count; i++) {
        int off = rt->h_sgd.offset[i], sz = rt->h_sgd.size[i];
        if (out_master && *out_master && rt->h_sgd.master[i])
            CUDA_CHECK(cudaMemcpy(*out_master + off, rt->h_sgd.master[i], (size_t)sz * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_vel && *out_vel && rt->h_sgd.vel[i])
            CUDA_CHECK(cudaMemcpy(*out_vel + off, rt->h_sgd.vel[i], (size_t)sz * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_fp16 && *out_fp16 && rt->h_sgd.fp16_w[i])
            CUDA_CHECK(cudaMemcpy(*out_fp16 + off, rt->h_sgd.fp16_w[i], (size_t)sz * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    return 1;
}

int tkm_audit_has_gpu(void) {
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return cnt > 0 ? 1 : 0;
}

int tkm_audit_nvrtc_verify_ptx(const char *cuda_src, int strict_ieee) {
    if (!cuda_src) return 0;
    size_t full_len = strlen(NVRTC_STANDALONE_PRELUDE) + strlen(cuda_src) + 64;
    char *full_src = (char*)malloc(full_len);
    if (!full_src) return 0;
    snprintf(full_src, full_len, "%s\n%s", NVRTC_STANDALONE_PRELUDE, cuda_src);

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, full_src, "tkm_headless_audit.cu", 0, NULL, NULL) != NVRTC_SUCCESS) {
        free(full_src);
        return 0;
    }
    const char *opts_fast[]   = { "--gpu-architecture=compute_80", "--use_fast_math", "-std=c++14" };
    const char *opts_strict[] = { "--gpu-architecture=compute_80", "-std=c++14" };
    const char **opts = strict_ieee ? opts_strict : opts_fast;
    int num_opts = strict_ieee ? 2 : 3;

    nvrtcResult res = nvrtcCompileProgram(prog, num_opts, opts);
    if (res != NVRTC_SUCCESS) {
        size_t lsz = 0;
        nvrtcGetProgramLogSize(prog, &lsz);
        char *log = (char*)malloc(lsz + 1);
        if (log) {
            nvrtcGetProgramLog(prog, log);
            log[lsz] = '\0';
            fprintf(stderr, "=== NVRTC Headless Audit Compile Log ===\n%s\n", log);
            free(log);
        }
        nvrtcDestroyProgram(&prog);
        free(full_src);
        return 0;
    }
    size_t ptx_sz = 0;
    int ok = (nvrtcGetPTXSize(prog, &ptx_sz) == NVRTC_SUCCESS && ptx_sz > 64);
    nvrtcDestroyProgram(&prog);
    free(full_src);
    return ok;
}

int tkm_runtime_eval_tokens(TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels, int count) {
    if (!rt || !h_tokens || !h_labels || count <= 0) return 0;
    ensure_step_label_mode(rt, 1);
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    int seq_elems = rt->graph.nodes[0].H * rt->graph.nodes[0].W;
    size_t lbl_per_ex = runtime_label_elements(&rt->graph) / (size_t)B;
    int total_correct = 0;

    CUDA_CHECK(cudaMemsetAsync(rt->d_corr_buf, 0, sizeof(int), rt->stream));
    for (int offset = 0; offset < count; offset += B) {
        int valid_examples = (count - offset < B) ? count - offset : B;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens + (size_t)offset * seq_elems,
                                   (size_t)valid_examples * seq_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (valid_examples < B) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32 + (size_t)valid_examples * seq_elems, 0,
                                       (size_t)(B - valid_examples) * seq_elems * sizeof(int32_t), rt->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels + (size_t)offset * lbl_per_ex,
                                   (size_t)valid_examples * lbl_per_ex * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (valid_examples < B) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_labels_i32 + (size_t)valid_examples * lbl_per_ex, 0xFF,
                                       (size_t)(B - valid_examples) * lbl_per_ex * sizeof(int32_t), rt->stream));
        }
        execute_forward_pass(rt, 1, valid_examples);
    }
    CUDA_CHECK(cudaMemcpyAsync(&total_correct, rt->d_corr_buf, sizeof(int), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return total_correct;
}

size_t tkm_runtime_forward_tokens(TkmRuntime *rt, const int32_t *h_tokens, float *h_output, size_t output_capacity) {
    if (!rt || !h_tokens || !h_output) return 0;
    size_t out_elems = tkm_runtime_output_elements(rt);
    if (out_elems == 0 || output_capacity < out_elems) return 0;
    size_t tok_elems = (size_t)rt->graph.batch_size * rt->graph.nodes[0].H * rt->graph.nodes[0].W;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));

    int last_id = rt->graph.num_nodes - 1;
    while (last_id > 0 && rt->graph.nodes[last_id].dead) last_id--;
    execute_forward_pass(rt, 1, rt->graph.batch_size);

    float *d_out_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_out_f32, out_elems * sizeof(float)));
    k_f16_to_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + rt->graph.nodes[last_id].out_offset), d_out_f32, (int)out_elems);
    CUDA_CHECK(cudaMemcpyAsync(h_output, d_out_f32, out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_out_f32));
    return out_elems;
}

float tkm_runtime_get_loss_scale(const TkmRuntime *rt) {
    if (!rt || !rt->d_opt_state) return 1.0f;
    TkmOptState st;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(&st, rt->d_opt_state, sizeof(TkmOptState), cudaMemcpyDeviceToHost));
    return st.loss_scale;
}

int tkm_audit_inject_inf_on_next_step(TkmRuntime *rt, int enable) {
    if (!rt || !rt->d_opt_state) return 0;
    CUDA_CHECK(cudaMemcpyAsync(&rt->d_opt_state->inject_inf_once, &enable, sizeof(int), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

/* =========================================================================
   Stateful KV-Cache Autoregressive Inference Engine (Milestone 3 / v6.0.0)
   ========================================================================= */
static void *resolve_sub_arg_ptr(TkmRuntime *rt, const TkmGraph *sub_g, uint8_t *sub_arena, const TkmKernelArg *a) {
    int nid = a->node_id;
    const TkmNode *n = (nid >= 0) ? &sub_g->nodes[nid] : NULL;
    switch (a->kind) {
        case KARG_IN_MAIN:
        case KARG_OUT_MAIN:
        case KARG_BRANCH_IN:   return sub_arena + (n ? n->out_offset : 0);
        case KARG_BIAS:        return rt->nstate[nid].d_bias;
        case KARG_WEIGHT_VEC:  return rt->nstate[nid].d_w_vec;
        case KARG_BETA:        return rt->nstate[nid].d_beta;
        case KARG_SAVE_ISTD:   return rt->nstate[nid].d_save_istd;
        case KARG_SAVE_XHAT:   return rt->nstate[nid].d_save_xhat;
        case KARG_SAVE_MASK:   return rt->nstate[nid].d_save_mask;
        case KARG_STEP_SEED:   return rt->d_seed;
        case KARG_POS_OFFSET:  return rt->paged.paged_pos_active ? rt->paged.d_rope_pos : rt->kv.d_kv_pos;
        case KARG_MROPE_POS:   return rt->d_mrope_pos ? (void*)rt->d_mrope_pos : (void*)rt->d_zero_i32;
        default:               return NULL;
    }
}

static void launch_sub_plasma_sig(TkmRuntime *rt, const TkmGraph *sub_g, uint8_t *sub_arena,
                                  CUfunction fn, const TkmKernelSig *sig) {
    void *ptrs[TKM_MAX_KARGS];
    void *kargs[TKM_MAX_KARGS];
    for (int i = 0; i < sig->num_args; i++) {
        ptrs[i]  = resolve_sub_arg_ptr(rt, sub_g, sub_arena, &sig->args[i]);
        kargs[i] = (void*)&ptrs[i];
    }
    CU_CHECK(cuLaunchKernel(fn, sig->grid_x, 1, 1, sig->block_x, 1, 1, 0, (CUstream)rt->stream, kargs, NULL));
}

static void compile_nvrtc_module_src(const TkmRuntime *rt, const char *cuda_src, const char *unit_name, CUmodule *out_mod) {
    size_t full_len = strlen(NVRTC_STANDALONE_PRELUDE) + strlen(cuda_src) + 64;
    char *full_src = (char*)malloc(full_len);
    snprintf(full_src, full_len, "%s\n%s", NVRTC_STANDALONE_PRELUDE, cuda_src);

    nvrtcProgram prog;
    NVRTC_CHECK(nvrtcCreateProgram(&prog, full_src, unit_name, 0, NULL, NULL));
    int major = 8, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    char arch_opt[32];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", major, minor);
    const char *opts_fast[]   = { arch_opt, "--use_fast_math", "-std=c++14" };
    const char *opts_strict[] = { arch_opt, "-std=c++14" };
    const char **opts = rt->strict_ieee ? opts_strict : opts_fast;
    int num_opts = rt->strict_ieee ? 2 : 3;
    if (nvrtcCompileProgram(prog, num_opts, opts) != NVRTC_SUCCESS) {
        size_t lsz; nvrtcGetProgramLogSize(prog, &lsz);
        char *log = (char*)malloc(lsz); nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "=== NVRTC Compile Log (%s) ===\n%s\n", unit_name, log);
        exit(1);
    }
    size_t ptx_sz; NVRTC_CHECK(nvrtcGetPTXSize(prog, &ptx_sz));
    char *ptx = (char*)malloc(ptx_sz); NVRTC_CHECK(nvrtcGetPTX(prog, ptx));
    NVRTC_CHECK(nvrtcDestroyProgram(&prog));
    free(full_src);

    CU_CHECK(cuModuleLoadDataEx(out_mod, ptx, 0, 0, 0));
    free(ptx);
}

static void init_sub_graph_for_seq(const TkmGraph *src_g, TkmGraph *dst_g, int logits_nid, int seq_len) {
    *dst_g = *src_g;
    for (int i = logits_nid + 1; i < dst_g->num_nodes; i++) {
        dst_g->nodes[i].dead = 1;
    }
    for (int i = 0; i < dst_g->num_nodes; i++) {
        dst_g->nodes[i].H = 1;
        dst_g->nodes[i].W = seq_len;
    }
    int B = dst_g->batch_size;
    for (int gid = 0; gid < dst_g->num_groups; gid++) {
        PlasmaGroup *pg = &dst_g->groups[gid];
        pg->H = 1; pg->W = seq_len;
        int rows = B * seq_len;
        int C2 = pg->C / 2;
        int subwarp_mode = (!pg->is_qkv_prep && C2 > 0 && C2 <= 32 && (256 % C2 == 0));
        int cta_norm_mode = (!pg->is_qkv_prep && !subwarp_mode && pg->has_norm);
        if (cta_norm_mode) {
            pg->fwd_sig.grid_x = rows;
            pg->bwd_sig.grid_x = (rows > 512) ? 512 : rows;
        } else {
            int rows_per_blk = subwarp_mode ? (256 / C2) : 16;
            pg->fwd_sig.grid_x = (rows + rows_per_blk - 1) / rows_per_blk;
            pg->bwd_sig.grid_x = pg->fwd_sig.grid_x;
            if (subwarp_mode && pg->bwd_sig.grid_x > 256)
                pg->bwd_sig.grid_x = 256;
        }
    }
    tkm_plan_memory_ex(dst_g, 0);
}

static void record_decode_step_stream(TkmRuntime *rt) {
    const TkmGraph *dg = &rt->kv.decode_graph;
    int B = dg->batch_size;
    int has_emb = (graph_first_embedding_vocab(dg) > 0);

    if (!has_emb) {
        int in_elems = B * dg->nodes[0].C;
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->kv.d_decode_in_f32, (__half*)(rt->kv.d_decode_arena + dg->nodes[0].out_offset), in_elems);
    }

    int executed_grp[TKM_MAX_GROUPS] = {0};
    for (int i = 1; i <= rt->kv.logits_nid; i++) {
        const TkmNode *n = &dg->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (dg->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                launch_sub_plasma_sig(rt, dg, rt->kv.d_decode_arena, rt->kv.decode_fwd_funcs[gid], &dg->groups[gid].fwd_sig);
            }
            continue;
        }

        void *in_ptr  = rt->kv.d_decode_arena + dg->nodes[n->in0].out_offset;
        void *out_ptr = rt->kv.d_decode_arena + n->out_offset;
        int rows = B;

        switch (n->op) {
            case OP_EMBEDDING: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2;
                int total = rows * C2;
                if (st->quant_type == TKM_QUANT_W4A16) {
                    k_embedding_w4_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_decode_tok_i32, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else if (st->quant_type == TKM_QUANT_W8A16) {
                    k_embedding_w8_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_decode_tok_i32, st->d_W_q8, st->d_W_qscales,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else {
                    k_embedding_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        rt->kv.d_decode_tok_i32, (const __half2*)st->d_W_h,
                        (__half2*)out_ptr, rows, C2, n->vocab_size);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2, total = rows * C2, G = (n->k > 0) ? n->k : 1;
                k_pos_embed_1d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr, rt->kv.d_kv_pos, B, 1, G, C2);
                break;
            }
            case OP_MOE_FFN: {
                exec_moe_fwd_ex(rt, i, n, rows, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                exec_fc_or_quant_lora_fwd(rt, i, n, rows, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                exec_conv1d_fwd(rt, i, n, B, 1, 1, NULL, NULL, 1, 0, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                exec_cross_attn_fwd(rt, i, n, B, 1, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                exec_gdn_fwd(rt, i, n, B, 1, 1, NULL, NULL, 1, 0, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GQA_ATTN: {
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                const __half *Q_p = (const __half*)in_ptr;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(rt->kv.d_decode_arena + dg->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(rt->kv.d_decode_arena + dg->nodes[n->in2].out_offset);
                int slot = rt->kv.node_to_kv_slot[i];
                launch_gqa_kvcache_step(rt, n, slot, B, 1, 1, NULL, Q_p, K_p, V_p, (__half*)out_ptr);
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, n->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C);
                break;
            }
            default: break;
        }
    }

    int out_c = dg->nodes[rt->kv.logits_nid].C;
    int out_elems = B * out_c;
    k_f16_to_f32<<<(out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->kv.d_decode_arena + dg->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, out_elems);
    k_kvcache_record_and_advance<<<1, 256, 0, rt->stream>>>(
        rt->kv.d_kv_pos, rt->kv.max_seq_len, B,
        has_emb ? rt->kv.d_decode_tok_i32 : NULL, rt->kv.d_token_history);
    k_sample_logits_f32<<<B, 256, 0, rt->stream>>>(
        rt->kv.d_decode_logits_f32, rt->kv.d_sample_ws_f32,
        rt->kv.d_sample_cfg, rt->kv.d_sample_rng,
        rt->kv.d_token_history, rt->kv.d_kv_pos,
        rt->kv.d_vocab_bitmask, rt->kv.d_vocab_mask_active,
        rt->kv.d_sampled_tok_i32, B, out_c, rt->kv.max_seq_len);
}

int tkm_runtime_enable_kv_cache_ex(TkmRuntime *rt, int max_seq_len, TkmKvQuantType kv_quant) {
    if (!rt || max_seq_len <= 0) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    if (B <= 0) return 0;

    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int logits_nid = last_id;
    if (g->nodes[last_id].op == OP_SOFTMAX_CE ||
        g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
        g->nodes[last_id].op == OP_SOFTMAX_MSE) {
        logits_nid = g->nodes[last_id].in0;
    }
    if (logits_nid <= 0 || g->nodes[logits_nid].out_buf_id < 0) return 0;

    int num_kv = 0;
    int num_stateful = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->cat == CAT_COORD || n->op == OP_MIXPOOL || n->op == OP_AVGPOOL ||
            n->op == OP_CONV || (n->op == OP_CONV1D && !n->causal) ||
            n->op == OP_BN || (n->op == OP_POS_EMBED_2D && n->pos2d_mode != 2) || n->op == OP_PIXEL_SHUFFLE) {
            fprintf(stderr, "[TKM KV-Cache Error] Node #%d (%s) is not compatible with sequence KV-Cache decoding.\n", i, n->tag);
            return 0;
        }
        if (n->op == OP_GQA_ATTN) {
            if (n->head_dim != 64 && n->head_dim != 128) {
                fprintf(stderr, "[TKM KV-Cache Error] KV-Cache requires head_dim 64 or 128 (got %d).\n", n->head_dim);
                return 0;
            }
            if (num_kv >= TKM_MAX_KV_LAYERS) return 0;
            num_kv++;
            num_stateful++;
        } else if (n->op == OP_GATED_DELTANET || n->op == OP_CROSS_ATTN || (n->op == OP_CONV1D && n->causal)) {
            num_stateful++;
        }
    }
    if (num_stateful == 0) {
        fprintf(stderr, "[TKM KV-Cache Error] Graph has no GQA, GatedDeltaNet, CrossGQA, or causal Conv1D layers to cache.\n");
        return 0;
    }

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free_kv_cache(rt);

    TkmKvCache *kv = &rt->kv;
    for (int i = 0; i < TKM_MAX_NODES; i++) kv->node_to_kv_slot[i] = -1;
    kv->max_seq_len = max_seq_len;
    kv->logits_nid  = logits_nid;
    kv->kv_quant    = kv_quant;

    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (!n->dead && n->op == OP_GQA_ATTN) {
            int slot = kv->num_kv_layers++;
            kv->node_to_kv_slot[i] = slot;
            size_t elems = (size_t)B * max_seq_len * n->kv_heads * n->head_dim;
            size_t heads_total = (size_t)B * max_seq_len * n->kv_heads;
            if (kv_quant == TKM_KV_INT8) {
                CUDA_CHECK(cudaMalloc(&kv->d_k_q8[slot], elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_q8[slot], elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_sc[slot], heads_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_sc[slot], heads_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_q8[slot], 0, elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMemset(kv->d_v_q8[slot], 0, elems * sizeof(int8_t)));
                CUDA_CHECK(cudaMemset(kv->d_k_sc[slot], 0, heads_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_sc[slot], 0, heads_total * sizeof(__half)));
            } else if (kv_quant == TKM_KV_INT4) {
                size_t grps_total = heads_total * (size_t)(n->head_dim / 32);
                CUDA_CHECK(cudaMalloc(&kv->d_k_q4[slot], (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_q4[slot], (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_sc[slot], grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_sc[slot], grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_zp[slot],     grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_zp[slot],     grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_ex_val[slot], grps_total * 2 * sizeof(__half2)));
                CUDA_CHECK(cudaMalloc(&kv->d_k_ex_idx[slot], grps_total * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemset(kv->d_k_q4[slot],     0, (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemset(kv->d_v_q4[slot],     0, (elems / 2) * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemset(kv->d_k_sc[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_sc[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_zp[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_zp[slot],     0, grps_total * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_ex_val[slot], 0, grps_total * 2 * sizeof(__half2)));
                CUDA_CHECK(cudaMemset(kv->d_k_ex_idx[slot], 0, grps_total * sizeof(uint8_t)));
            } else {
                CUDA_CHECK(cudaMalloc(&kv->d_k_cache[slot], elems * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&kv->d_v_cache[slot], elems * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_k_cache[slot], 0, elems * sizeof(__half)));
                CUDA_CHECK(cudaMemset(kv->d_v_cache[slot], 0, elems * sizeof(__half)));
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&kv->d_kv_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_kv_pos, 0, sizeof(int32_t)));

    int max_q_heads = 0, max_hd = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (!n->dead && n->op == OP_GQA_ATTN) {
            if (n->q_heads > max_q_heads) max_q_heads = n->q_heads;
            if (n->head_dim > max_hd)     max_hd      = n->head_dim;
        }
    }
    int want_splits = (max_seq_len <= TKM_SPLITKV_MIN_CHUNK) ? 1 : ((max_seq_len + TKM_SPLITKV_MIN_CHUNK - 1) / TKM_SPLITKV_MIN_CHUNK);
    if (want_splits > TKM_SPLITKV_MAX_SPLITS) want_splits = TKM_SPLITKV_MAX_SPLITS;
    kv->splitkv_num_splits  = want_splits;
    kv->splitkv_max_q_heads = max_q_heads;
    kv->splitkv_max_hd      = max_hd;
    kv->splitkv_max_clen    = 8;
    if (want_splits > 1 && max_q_heads > 0 && max_hd > 0) {
        size_t ml_cnt = (size_t)B * (size_t)kv->splitkv_max_clen * (size_t)max_q_heads * (size_t)want_splits;
        CUDA_CHECK(cudaMalloc(&kv->d_splitkv_ml,  ml_cnt * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&kv->d_splitkv_acc, ml_cnt * (size_t)max_hd * sizeof(float)));
        CUDA_CHECK(cudaMemset(kv->d_splitkv_ml,  0, ml_cnt * sizeof(float2)));
        CUDA_CHECK(cudaMemset(kv->d_splitkv_acc, 0, ml_cnt * (size_t)max_hd * sizeof(float)));
    }
    {
        int s_cap = g->nodes[0].H * g->nodes[0].W;
        int max_m = (s_cap < 8) ? s_cap : 8;
        const TkmNode *ln_spec = &g->nodes[logits_nid];
        if (ln_spec->chunk_rows > 0 && ln_spec->chunk_rows < max_m) max_m = ln_spec->chunk_rows;
        kv->spec_seq_cap = max_m;
    }

    init_sub_graph_for_seq(g, &kv->decode_graph, logits_nid, 1);

    char *decode_src = tkm_codegen_cuda_string(&kv->decode_graph);
    compile_nvrtc_module_src(rt, decode_src, "tkm_decode_seq1.cu", &kv->decode_mod);
    free(decode_src);
    for (int gid = 0; gid < kv->decode_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&kv->decode_fwd_funcs[gid], kv->decode_mod,
                                     kv->decode_graph.groups[gid].fwd_sig.func_name));
    }

    size_t d_arena_sz = kv->decode_graph.total_arena_bytes > 0 ? kv->decode_graph.total_arena_bytes : 256;
    int in_c = kv->decode_graph.nodes[0].C;
    int out_c = kv->decode_graph.nodes[logits_nid].C;
    CUDA_CHECK(cudaMalloc(&kv->d_decode_arena,      d_arena_sz));
    CUDA_CHECK(cudaMemset(kv->d_decode_arena, 0,    d_arena_sz));
    CUDA_CHECK(cudaMalloc(&kv->d_decode_in_f32,     (size_t)B * in_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(kv->d_decode_in_f32, 0,   (size_t)B * in_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&kv->d_decode_tok_i32,    (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_decode_tok_i32, 0,  (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_decode_logits_f32, (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(kv->d_decode_logits_f32, 0, (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&kv->d_sample_ws_f32,     (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(kv->d_sample_ws_f32, 0,   (size_t)B * out_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&kv->d_sample_cfg,        sizeof(TkmSampleCfg)));
    CUDA_CHECK(cudaMalloc(&kv->d_sample_rng,        (size_t)B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_sampled_tok_i32,   (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_sampled_tok_i32, 0, (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_token_history,     (size_t)B * max_seq_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_token_history, 0,   (size_t)B * max_seq_len * sizeof(int32_t)));
    kv->vocab_mask_words = (out_c + 31) / 32;
    CUDA_CHECK(cudaMalloc(&kv->d_vocab_bitmask,     (size_t)kv->vocab_mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(kv->d_vocab_bitmask, 0xFF,(size_t)kv->vocab_mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_vocab_mask_active, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_vocab_mask_active, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&kv->d_spec_out_i32,      (TKM_MAX_SPEC_DRAFT + 2) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(kv->d_spec_out_i32, 0,    (TKM_MAX_SPEC_DRAFT + 2) * sizeof(int32_t)));
    {
        size_t need_mrope = 4 + 3 * (size_t)B * (size_t)max_seq_len;
        if (need_mrope > rt->mrope_pos_cap) {
            if (rt->d_mrope_pos) cudaFree(rt->d_mrope_pos);
            rt->mrope_pos_cap = need_mrope;
            CUDA_CHECK(cudaMalloc(&rt->d_mrope_pos, rt->mrope_pos_cap * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(rt->d_mrope_pos, 0, rt->mrope_pos_cap * sizeof(int32_t)));
        }
    }

    kv->h_sample_cfg = tkm_sample_cfg_default();
    kv->h_sample_cfg.temperature = 0.0f; /* Greedy fast-path default until set_sample_cfg is called */
    CUDA_CHECK(cudaMemcpy(kv->d_sample_cfg, &kv->h_sample_cfg, sizeof(TkmSampleCfg), cudaMemcpyHostToDevice));
    {
        uint64_t *h_rng = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
        for (int b = 0; b < B; b++) {
            uint64_t s = kv->h_sample_cfg.seed + (uint64_t)b * 0x9E3779B97F4A7C15ULL;
            h_rng[b] = s ? s : 0x5DEECE66DULL;
        }
        CUDA_CHECK(cudaMemcpy(kv->d_sample_rng, h_rng, (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice));
        free(h_rng);
    }

    kv->enabled = 1;
    kv->cur_pos = 0;

    /* Warm up cuBLAS FP16 Tensor Core module before stream capture */
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        8, 8, 8, rt->d_one, kv->d_decode_arena, CUDA_R_16F, 8,
        kv->d_decode_arena, CUDA_R_16F, 8, rt->d_zero,
        kv->d_decode_arena + 128, CUDA_R_16F, 8,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaMemsetAsync(kv->d_decode_arena, 0, d_arena_sz, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    if (rt->has_moe_offload) {
        kv->decode_cgraph = NULL;
        kv->decode_exec   = NULL;
        kv->decode_captured = 1;
    } else {
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        record_decode_step_stream(rt);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &kv->decode_cgraph));
        CUDA_CHECK(tkm_graph_instantiate(&kv->decode_exec, kv->decode_cgraph));
        kv->decode_captured = 1;
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    return 1;
}

int tkm_runtime_enable_kv_cache(TkmRuntime *rt, int max_seq_len) {
    return tkm_runtime_enable_kv_cache_ex(rt, max_seq_len, rt ? rt->graph.default_kv_quant : TKM_KV_FP16);
}

void tkm_runtime_reset_kv_cache(TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled) return;
    rt->kv.cur_pos = 0;
    CUDA_CHECK(cudaMemsetAsync(rt->kv.d_kv_pos, 0, sizeof(int32_t), rt->stream));
    for (int i = 1; i < rt->graph.num_nodes; i++) {
        const TkmNode *n = &rt->graph.nodes[i];
        if (n->dead) continue;
        NodeGpuState *st = &rt->nstate[i];
        if (n->op == OP_GATED_DELTANET && st->d_gdn_state) {
            size_t se = (size_t)st->gdn_state_slots * (size_t)n->q_heads * (size_t)n->head_dim * (size_t)n->head_dim;
            CUDA_CHECK(cudaMemsetAsync(st->d_gdn_state, 0, se * sizeof(float), rt->stream));
        } else if (n->op == OP_CONV1D && n->causal && st->d_conv1d_state && n->k > 1) {
            int max_seqs = (rt->graph.batch_size > 64) ? rt->graph.batch_size : 64;
            int in_c = rt->graph.nodes[n->in0].C;
            CUDA_CHECK(cudaMemsetAsync(st->d_conv1d_state, 0,
                                       (size_t)max_seqs * (size_t)(n->k - 1) * (size_t)in_c * sizeof(__half), rt->stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
}

int tkm_runtime_get_kv_cache_pos(const TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled) return 0;
    return rt->kv.cur_pos;
}

size_t tkm_runtime_prefill(TkmRuntime *rt, const float *h_input, int prompt_len,
                           float *h_last_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !h_input || !h_last_logits || prompt_len <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] Prefill (%d + %d) exceeds max_seq_len (%d).\n",
                rt->kv.cur_pos, prompt_len, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_in  = g->nodes[0].C;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * C_out;
    if (output_capacity < out_elems) return 0;

    int emb_v = graph_first_embedding_vocab(g);
    int in_cap_elems = B * S_cap * C_in;
    int last_clen = 1;

    rt->kv.prefill_active = 1;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_input_f32, 0, (size_t)in_cap_elems * sizeof(float), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_input_f32 + (size_t)b * S_cap * C_in,
                h_input + ((size_t)b * prompt_len + off) * C_in,
                (size_t)clen * C_in * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        }
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_cap_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_cap_elems, emb_v);
        } else {
            k_f32_to_f16<<<(in_cap_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_cap_elems);
        }
        rt->kv.prefill_chunk_len = clen;
        execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.prefill_active = 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out);
    CUDA_CHECK(cudaMemcpyAsync(h_last_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return out_elems;
}

size_t tkm_runtime_prefill_tokens(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                  float *h_last_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !h_tokens || !h_last_logits || prompt_len <= 0) return 0;
    if (graph_first_embedding_vocab(&rt->graph) <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] Token prefill (%d + %d) exceeds max_seq_len (%d).\n",
                rt->kv.cur_pos, prompt_len, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * C_out;
    if (output_capacity < out_elems) return 0;

    int last_clen = 1;
    rt->kv.prefill_active = 1;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * S_cap * sizeof(int32_t), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * S_cap,
                h_tokens + (size_t)b * prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            if (rt->kv.d_token_history) {
                CUDA_CHECK(cudaMemcpyAsync(
                    rt->kv.d_token_history + (size_t)b * rt->kv.max_seq_len + base_pos,
                    h_tokens + (size_t)b * prompt_len + off,
                    (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            }
        }
        rt->kv.prefill_chunk_len = clen;
        execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.prefill_active = 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out);
    CUDA_CHECK(cudaMemcpyAsync(h_last_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return out_elems;
}

size_t tkm_runtime_decode_step(TkmRuntime *rt, const float *h_step_input,
                               float *h_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !h_step_input || !h_logits) return 0;
    if (rt->kv.cur_pos >= rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] KV-Cache full (%d / %d).\n", rt->kv.cur_pos, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *dg = &rt->kv.decode_graph;
    int B = dg->batch_size;
    int in_elems = B * dg->nodes[0].C;
    size_t out_elems = (size_t)B * dg->nodes[rt->kv.logits_nid].C;
    if (output_capacity < out_elems) return 0;

    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_in_f32, h_step_input,
                               (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    int emb_v = graph_first_embedding_vocab(dg);
    if (emb_v > 0) {
        k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->kv.d_decode_in_f32, rt->kv.d_decode_tok_i32, in_elems, emb_v);
    }
    if (rt->kv.decode_exec) {
        CUDA_CHECK(cudaGraphLaunch(rt->kv.decode_exec, rt->stream));
    } else {
        record_decode_step_stream(rt);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->kv.cur_pos++;
    return out_elems;
}

size_t tkm_runtime_decode_step_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                     float *h_logits, size_t output_capacity) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !h_step_tokens || !h_logits) return 0;
    if (graph_first_embedding_vocab(&rt->kv.decode_graph) <= 0) return 0;
    if (rt->kv.cur_pos >= rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] KV-Cache full (%d / %d).\n", rt->kv.cur_pos, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *dg = &rt->kv.decode_graph;
    int B = dg->batch_size;
    size_t out_elems = (size_t)B * dg->nodes[rt->kv.logits_nid].C;
    if (output_capacity < out_elems) return 0;

    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_tok_i32, h_step_tokens,
                               (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (rt->kv.decode_exec) {
        CUDA_CHECK(cudaGraphLaunch(rt->kv.decode_exec, rt->stream));
    } else {
        record_decode_step_stream(rt);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->kv.cur_pos++;
    return out_elems;
}

TkmSampleCfg tkm_sample_cfg_default(void) {
    TkmSampleCfg cfg;
    cfg.temperature        = 0.7f;
    cfg.top_k              = 40;
    cfg.top_p              = 0.9f;
    cfg.repetition_penalty = 1.0f;
    cfg.repeat_last_n      = 64;
    cfg.seed               = 42ULL;
    return cfg;
}

int tkm_runtime_set_sample_cfg(TkmRuntime *rt, const TkmSampleCfg *cfg) {
    if (!rt || !rt->kv.enabled || !rt->kv.d_sample_cfg || !cfg) return 0;
    TkmSampleCfg clean = *cfg;
    if (clean.repeat_last_n < 0)   clean.repeat_last_n = 0;
    if (clean.repeat_last_n > 256) clean.repeat_last_n = 256;
    rt->kv.h_sample_cfg = clean;
    int B = rt->kv.decode_graph.batch_size;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_sample_cfg, &rt->kv.h_sample_cfg,
                               sizeof(TkmSampleCfg), cudaMemcpyHostToDevice, rt->stream));
    uint64_t *h_rng = (uint64_t*)malloc((size_t)B * sizeof(uint64_t));
    if (!h_rng) return 0;
    for (int b = 0; b < B; b++) {
        uint64_t s = clean.seed + (uint64_t)b * 0x9E3779B97F4A7C15ULL;
        h_rng[b] = s ? s : 0x5DEECE66DULL;
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_sample_rng, h_rng,
                               (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free(h_rng);
    return 1;
}

int tkm_runtime_prefill_sample_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                                      int prompt_len, int32_t *h_next_tokens) {
    if (!rt || !rt->kv.enabled || !h_tokens || !h_next_tokens || prompt_len <= 0) return 0;
    if (graph_first_embedding_vocab(&rt->graph) <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] Token prefill (%d + %d) exceeds max_seq_len (%d).\n",
                rt->kv.cur_pos, prompt_len, rt->kv.max_seq_len);
        return 0;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * C_out;

    int last_clen = 1;
    rt->kv.prefill_active = 1;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * S_cap * sizeof(int32_t), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * S_cap,
                h_tokens + (size_t)b * prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                rt->kv.d_token_history + (size_t)b * rt->kv.max_seq_len + base_pos,
                h_tokens + (size_t)b * prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        }
        rt->kv.prefill_chunk_len = clen;
        execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.prefill_active = 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out);
    k_sample_logits_f32<<<B, 256, 0, rt->stream>>>(
        rt->kv.d_decode_logits_f32, rt->kv.d_sample_ws_f32,
        rt->kv.d_sample_cfg, rt->kv.d_sample_rng,
        rt->kv.d_token_history, rt->kv.d_kv_pos,
        rt->kv.d_vocab_bitmask, rt->kv.d_vocab_mask_active,
        rt->kv.d_sampled_tok_i32, B, C_out, rt->kv.max_seq_len);
    CUDA_CHECK(cudaMemcpyAsync(h_next_tokens, rt->kv.d_sampled_tok_i32,
                               (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_decode_sample_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                    int32_t *h_next_tokens) {
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !h_next_tokens) return 0;
    if (graph_first_embedding_vocab(&rt->kv.decode_graph) <= 0) return 0;
    if (rt->kv.cur_pos >= rt->kv.max_seq_len) {
        fprintf(stderr, "[TKM KV-Cache Error] KV-Cache full (%d / %d).\n", rt->kv.cur_pos, rt->kv.max_seq_len);
        return 0;
    }
    int B = rt->kv.decode_graph.batch_size;
    if (h_step_tokens) {
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_tok_i32, h_step_tokens,
                                   (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_decode_tok_i32, rt->kv.d_sampled_tok_i32,
                                   (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, rt->stream));
    }
    if (rt->kv.decode_exec) {
        CUDA_CHECK(cudaGraphLaunch(rt->kv.decode_exec, rt->stream));
    } else {
        record_decode_step_stream(rt);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_next_tokens, rt->kv.d_sampled_tok_i32,
                               (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    rt->kv.cur_pos++;
    return 1;
}

int tkm_runtime_set_kv_cache_pos(TkmRuntime *rt, int new_pos) {
    if (!rt || !rt->kv.enabled || new_pos < 0 || new_pos > rt->kv.max_seq_len) return 0;
    rt->kv.cur_pos = new_pos;
    int32_t p = (int32_t)new_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &p, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_set_vocab_bitmask(TkmRuntime *rt, const uint32_t *h_bitmask, int vocab_size) {
    if (!rt || !rt->kv.enabled || !rt->kv.d_vocab_mask_active || !rt->kv.d_vocab_bitmask) return 0;
    if (!h_bitmask) {
        int32_t zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_vocab_mask_active, &zero, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        return 1;
    }
    int out_c = rt->kv.decode_graph.nodes[rt->kv.logits_nid].C;
    if (vocab_size != out_c) return 0;
    int32_t one = 1;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_vocab_bitmask, h_bitmask,
                               (size_t)rt->kv.vocab_mask_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_vocab_mask_active, &one, sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_set_lora_scale(TkmRuntime *rt, float scale_multiplier) {
    if (!rt || !isfinite(scale_multiplier)) return 0;
    int any = 0;
    for (int nid = 1; nid < rt->graph.num_nodes; nid++) {
        NodeGpuState *st = &rt->nstate[nid];
        if (st->lora_r > 0 && st->d_lora_scale) {
            float eff = (st->lora_alpha / (float)st->lora_r) * scale_multiplier;
            CUDA_CHECK(cudaMemcpyAsync(st->d_lora_scale, &eff, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
            any = 1;
        }
    }
    if (any) CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

static void record_spec_verify_stream(TkmRuntime *rt) {
    TkmKvCache *kv = &rt->kv;
    const TkmGraph *sg = &kv->spec_graph;
    int B = sg->batch_size;
    int seq_cap = kv->spec_seq_cap;

    k_spec_stage_history<<<1, 32, 0, rt->stream>>>(
        kv->d_kv_pos, kv->d_spec_m, kv->d_spec_tok_i32, kv->d_token_history, kv->max_seq_len);

    int executed_grp[TKM_MAX_GROUPS] = {0};
    for (int i = 1; i <= kv->logits_nid; i++) {
        const TkmNode *n = &sg->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (sg->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                launch_sub_plasma_sig(rt, sg, kv->d_spec_arena, kv->spec_fwd_funcs[gid], &sg->groups[gid].fwd_sig);
            }
            continue;
        }

        void *in_ptr  = kv->d_spec_arena + sg->nodes[n->in0].out_offset;
        void *out_ptr = kv->d_spec_arena + n->out_offset;
        int rows = B * seq_cap;

        switch (n->op) {
            case OP_EMBEDDING: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2;
                int total = rows * C2;
                if (st->quant_type == TKM_QUANT_W4A16) {
                    k_embedding_w4_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        kv->d_spec_tok_i32, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else if (st->quant_type == TKM_QUANT_W8A16) {
                    k_embedding_w8_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        kv->d_spec_tok_i32, st->d_W_q8, st->d_W_qscales,
                        (__half2*)out_ptr, rows, C2, n->vocab_size, st->quant_group_size);
                } else {
                    k_embedding_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        kv->d_spec_tok_i32, (const __half2*)st->d_W_h,
                        (__half2*)out_ptr, rows, C2, n->vocab_size);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                const NodeGpuState *st = &rt->nstate[i];
                int C2 = n->C / 2, total = rows * C2, G = (n->k > 0) ? n->k : 1;
                k_pos_embed_1d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr, kv->d_kv_pos, B, seq_cap, G, C2);
                break;
            }
            case OP_MOE_FFN: {
                exec_moe_fwd_ex(rt, i, n, rows, kv->d_spec_m, 0, in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                exec_fc_or_quant_lora_fwd_ex(rt, i, n, rows, kv->d_spec_m, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                exec_conv1d_fwd(rt, i, n, B, seq_cap, seq_cap, kv->d_spec_m, NULL, 1, 1, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                exec_cross_attn_fwd(rt, i, n, B, seq_cap, kv->d_spec_m, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                exec_gdn_fwd(rt, i, n, B, seq_cap, seq_cap, kv->d_spec_m, NULL, 1, 1, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GQA_ATTN: {
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                const __half *Q_p = (const __half*)in_ptr;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(kv->d_spec_arena + sg->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(kv->d_spec_arena + sg->nodes[n->in2].out_offset);
                int slot = kv->node_to_kv_slot[i];
                launch_gqa_kvcache_step(rt, n, slot, B, seq_cap, seq_cap, kv->d_spec_m, Q_p, K_p, V_p, (__half*)out_ptr);
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, n->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C);
                break;
            }
            default: break;
        }
    }

    const TkmNode *ln = &sg->nodes[kv->logits_nid];
    int C_out = ln->C;
    const __half *logits_h = (const __half*)(kv->d_spec_arena + ln->out_offset);
    k_speculative_verify_f16<<<1, 256, 0, rt->stream>>>(
        logits_h, kv->d_sample_ws_f32, kv->d_spec_tok_i32,
        kv->d_sample_cfg, kv->d_sample_rng, kv->d_token_history,
        kv->d_kv_pos, kv->d_sampled_tok_i32,
        kv->d_vocab_bitmask, kv->d_vocab_mask_active,
        kv->d_spec_out_i32, kv->d_spec_num_draft,
        0, 1, C_out, kv->max_seq_len);
    for (int i = 1; i <= kv->logits_nid; i++) {
        const TkmNode *n = &sg->nodes[i];
        if (n->dead) continue;
        NodeGpuState *st = &rt->nstate[i];
        if (n->op == OP_GATED_DELTANET && st->d_gdn_state && st->d_gdn_spec_states) {
            size_t tot = (size_t)B * (size_t)n->q_heads * (size_t)n->head_dim * (size_t)n->head_dim;
            k_gdn_commit_spec_state<<<(int)((tot + 255) / 256), 256, 0, rt->stream>>>(
                st->d_gdn_state, st->d_gdn_spec_states, kv->d_spec_out_i32,
                B, n->q_heads, n->head_dim, seq_cap);
        } else if (n->op == OP_CONV1D && n->causal && n->k > 1 && st->d_conv1d_state && st->d_conv1d_spec_in) {
            int in_c = sg->nodes[n->in0].C;
            k_conv1d_causal_state_commit_h<<<(B * in_c + 255) / 256, 256, 0, rt->stream>>>(
                st->d_conv1d_spec_in, st->d_conv1d_state, NULL, kv->d_spec_out_i32,
                B, seq_cap, seq_cap, in_c, n->k - 1);
        }
    }
}

static int ensure_spec_verify_graph(TkmRuntime *rt) {
    if (!rt || !rt->kv.enabled || rt->kv.spec_seq_cap < 2 || rt->has_moe_offload) return 0;
    TkmKvCache *kv = &rt->kv;
    if (kv->spec_captured) return 1;

    init_sub_graph_for_seq(&rt->graph, &kv->spec_graph, kv->logits_nid, kv->spec_seq_cap);
    char *spec_src = tkm_codegen_cuda_string(&kv->spec_graph);
    compile_nvrtc_module_src(rt, spec_src, "tkm_spec_verify.cu", &kv->spec_mod);
    free(spec_src);
    for (int gid = 0; gid < kv->spec_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&kv->spec_fwd_funcs[gid], kv->spec_mod,
                                     kv->spec_graph.groups[gid].fwd_sig.func_name));
    }

    size_t s_arena_sz = kv->spec_graph.total_arena_bytes > 0 ? kv->spec_graph.total_arena_bytes : 256;
    CUDA_CHECK(cudaMalloc(&kv->d_spec_arena, s_arena_sz));
    CUDA_CHECK(cudaMemset(kv->d_spec_arena, 0, s_arena_sz));
    CUDA_CHECK(cudaMalloc(&kv->d_spec_ctrl, 10 * sizeof(int32_t)));
    kv->d_spec_num_draft = &kv->d_spec_ctrl[0];
    kv->d_spec_m         = &kv->d_spec_ctrl[1];
    kv->d_spec_tok_i32   = &kv->d_spec_ctrl[2];
    int32_t init_ctrl[10] = { 1, 2, 0, 0, 0, 0, 0, 0, 0, 0 };
    CUDA_CHECK(cudaMemcpy(kv->d_spec_ctrl, init_ctrl, sizeof(init_ctrl), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
    record_spec_verify_stream(rt);
    CUDA_CHECK(cudaStreamEndCapture(rt->stream, &kv->spec_cgraph));
    CUDA_CHECK(tkm_graph_instantiate(&kv->spec_exec, kv->spec_cgraph));
    kv->spec_captured = 1;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_verify_speculative_tokens(
    TkmRuntime    *target_rt,
    const int32_t *h_verify_tokens,
    int            num_draft,
    int32_t       *h_accepted_tokens,
    int           *out_num_emitted) {
    if (!target_rt || !target_rt->kv.enabled || !h_verify_tokens || !h_accepted_tokens || !out_num_emitted) return 0;
    *out_num_emitted = 0;
    if (num_draft < 1 || num_draft > TKM_MAX_SPEC_DRAFT) return 0;
    const TkmGraph *g = &target_rt->graph;
    if (g->batch_size != 1 || graph_first_embedding_vocab(g) <= 0) return 0;

    int M = num_draft + 1;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int start_pos = target_rt->kv.cur_pos;
    if (M > S_cap || start_pos + M > target_rt->kv.max_seq_len) return 0;
    const TkmNode *ln = &g->nodes[target_rt->kv.logits_nid];
    if (ln->chunk_rows > 0 && M > ln->chunk_rows) return 0;

    if (M <= target_rt->kv.spec_seq_cap && ensure_spec_verify_graph(target_rt)) {
        int32_t bp = (int32_t)start_pos;
        int32_t h_ctrl[10];
        memset(h_ctrl, 0, sizeof(h_ctrl));
        h_ctrl[0] = (int32_t)num_draft;
        h_ctrl[1] = (int32_t)M;
        for (int j = 0; j < M; j++) h_ctrl[2 + j] = h_verify_tokens[j];
        CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_kv_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_spec_ctrl, h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice, target_rt->stream));
        CUDA_CHECK(cudaGraphLaunch(target_rt->kv.spec_exec, target_rt->stream));
        int32_t h_spec[TKM_MAX_SPEC_DRAFT + 2];
        CUDA_CHECK(cudaMemcpyAsync(h_spec, target_rt->kv.d_spec_out_i32,
                                   (size_t)(M + 1) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, target_rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(target_rt->stream));

        int emitted = h_spec[0];
        if (emitted < 1) emitted = 1;
        if (emitted > M) emitted = M;
        for (int i = 0; i < emitted; i++) h_accepted_tokens[i] = h_spec[1 + i];
        *out_num_emitted = emitted;
        int new_pos = start_pos + emitted;
        if (new_pos > target_rt->kv.max_seq_len) new_pos = target_rt->kv.max_seq_len;
        target_rt->kv.cur_pos = new_pos;
        return 1;
    }

    int C_out = ln->C;
    int32_t bp = (int32_t)start_pos;
    CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_kv_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
    if (M < S_cap) {
        CUDA_CHECK(cudaMemsetAsync(target_rt->d_tokens_i32, 0, (size_t)S_cap * sizeof(int32_t), target_rt->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(target_rt->d_tokens_i32, h_verify_tokens,
                               (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
    if (target_rt->kv.d_token_history) {
        CUDA_CHECK(cudaMemcpyAsync(target_rt->kv.d_token_history + start_pos, h_verify_tokens,
                                   (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, target_rt->stream));
    }

    target_rt->kv.prefill_active = 1;
    target_rt->kv.spec_verify_active = 1;
    target_rt->kv.prefill_chunk_len = M;
    execute_forward_pass(target_rt, 1, 1);
    target_rt->kv.spec_verify_active = 0;
    target_rt->kv.prefill_active = 0;

    const __half *logits_h = (const __half*)(target_rt->d_arena + ln->out_offset);
    k_speculative_verify_f16<<<1, 256, 0, target_rt->stream>>>(
        logits_h, target_rt->kv.d_sample_ws_f32,
        target_rt->d_tokens_i32,
        target_rt->kv.d_sample_cfg, target_rt->kv.d_sample_rng,
        target_rt->kv.d_token_history,
        target_rt->kv.d_kv_pos, target_rt->kv.d_sampled_tok_i32,
        target_rt->kv.d_vocab_bitmask, target_rt->kv.d_vocab_mask_active,
        target_rt->kv.d_spec_out_i32, NULL,
        start_pos, num_draft, C_out, target_rt->kv.max_seq_len);

    int32_t h_spec[TKM_MAX_SPEC_DRAFT + 2];
    CUDA_CHECK(cudaMemcpyAsync(h_spec, target_rt->kv.d_spec_out_i32,
                               (size_t)(M + 1) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, target_rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(target_rt->stream));

    int emitted = h_spec[0];
    if (emitted < 1) emitted = 1;
    if (emitted > M) emitted = M;
    for (int i = 0; i < emitted; i++) h_accepted_tokens[i] = h_spec[1 + i];
    *out_num_emitted = emitted;
    int new_pos = start_pos + emitted;
    if (new_pos > target_rt->kv.max_seq_len) new_pos = target_rt->kv.max_seq_len;
    target_rt->kv.cur_pos = new_pos;
    return 1;
}

int tkm_speculative_ngram_propose(const int32_t *history, int hist_len,
                                  int ngram_min, int ngram_max, int max_draft,
                                  int32_t *out_draft) {
    if (!history || !out_draft || hist_len < 2 || max_draft <= 0) return 0;
    if (ngram_min < 1) ngram_min = 1;
    if (ngram_max < ngram_min) ngram_max = ngram_min;
    if (max_draft > TKM_MAX_SPEC_DRAFT) max_draft = TKM_MAX_SPEC_DRAFT;
    for (int n = ngram_max; n >= ngram_min; n--) {
        if (hist_len <= n) continue;
        const int32_t *tail = history + (hist_len - n);
        for (int pos = hist_len - n - 1; pos >= 0; pos--) {
            if (memcmp(history + pos, tail, (size_t)n * sizeof(int32_t)) == 0) {
                int avail = hist_len - (pos + n);
                int cnt = (avail < max_draft) ? avail : max_draft;
                if (cnt > 0) {
                    memcpy(out_draft, history + pos + n, (size_t)cnt * sizeof(int32_t));
                    return cnt;
                }
            }
        }
    }
    return 0;
}

int tkm_runtime_set_mrope_positions(TkmRuntime *rt, const int32_t *h_pos_thw, int seq_len) {
    if (!rt) return 0;
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    if (!h_pos_thw || seq_len <= 0) {
        if (rt->d_mrope_pos) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_mrope_pos, 0, 4 * sizeof(int32_t), rt->stream));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        }
        return 1;
    }
    size_t need = 4 + 3 * (size_t)B * (size_t)seq_len;
    if (need > rt->mrope_pos_cap) {
        if (rt->kv.decode_captured) {
            fprintf(stderr, "[TKM M-RoPE Error] Cannot grow d_mrope_pos (%zu > %zu) after KV-Cache graph capture.\n",
                    need, rt->mrope_pos_cap);
            return 0;
        }
        if (rt->d_mrope_pos) cudaFree(rt->d_mrope_pos);
        rt->mrope_pos_cap = need;
        CUDA_CHECK(cudaMalloc(&rt->d_mrope_pos, rt->mrope_pos_cap * sizeof(int32_t)));
    }
    int32_t hdr[4] = { 1, seq_len, seq_len, 0 };
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mrope_pos, hdr, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mrope_pos + 4, h_pos_thw,
                               3 * (size_t)B * (size_t)seq_len * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

static int prefill_multimodal_core(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                   int32_t image_token_id, const float *h_vision_embeds,
                                   int num_vision_tokens) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int emb_nid = -1;
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].op == OP_EMBEDDING) { emb_nid = i; break; }
    }
    if (emb_nid < 0) return 0;
    int emb_dim = g->nodes[emb_nid].C;
    size_t vis_elems = (size_t)num_vision_tokens * (size_t)emb_dim;
    if (vis_elems > rt->kv.mm_embeds_cap) {
        if (rt->kv.d_mm_embeds_h) cudaFree(rt->kv.d_mm_embeds_h);
        rt->kv.mm_embeds_cap = vis_elems;
        CUDA_CHECK(cudaMalloc(&rt->kv.d_mm_embeds_h, vis_elems * sizeof(__half)));
    }
    size_t chunk_slots = (size_t)B * (size_t)S_cap;
    if (chunk_slots > rt->kv.mm_slot_cap) {
        if (rt->kv.d_mm_slot_map) cudaFree(rt->kv.d_mm_slot_map);
        rt->kv.mm_slot_cap = chunk_slots;
        CUDA_CHECK(cudaMalloc(&rt->kv.d_mm_slot_map, chunk_slots * sizeof(int32_t)));
    }

    float *d_vis_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_vis_f32, vis_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_f32, h_vision_embeds, vis_elems * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<((int)vis_elems + 255) / 256, 256, 0, rt->stream>>>(
        d_vis_f32, rt->kv.d_mm_embeds_h, (int)vis_elems);
    CUDA_CHECK(cudaFree(d_vis_f32));

    int32_t *h_slots = (int32_t*)malloc((size_t)B * (size_t)prompt_len * sizeof(int32_t));
    int32_t *chunk_buf = (int32_t*)malloc(chunk_slots * sizeof(int32_t));
    if (!h_slots || !chunk_buf) {
        free(h_slots); free(chunk_buf);
        return 0;
    }
    for (int b = 0; b < B; b++) {
        int cur_vis = 0;
        for (int p = 0; p < prompt_len; p++) {
            size_t idx = (size_t)b * (size_t)prompt_len + (size_t)p;
            if (h_tokens[idx] == image_token_id && cur_vis < num_vision_tokens) {
                h_slots[idx] = cur_vis++;
            } else {
                h_slots[idx] = -1;
            }
        }
    }

    int last_clen = 1;
    rt->kv.prefill_active = 1;
    rt->kv.mm_active = 1;
    rt->kv.mm_num_vis = num_vision_tokens;
    for (int off = 0; off < prompt_len; off += S_cap) {
        int clen = (prompt_len - off < S_cap) ? (prompt_len - off) : S_cap;
        last_clen = clen;
        int32_t base_pos = (int32_t)rt->kv.cur_pos;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * (size_t)S_cap * sizeof(int32_t), rt->stream));
        }
        for (size_t k = 0; k < chunk_slots; k++) chunk_buf[k] = -1;
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * (size_t)S_cap,
                h_tokens + (size_t)b * (size_t)prompt_len + off,
                (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            memcpy(chunk_buf + (size_t)b * (size_t)S_cap,
                   h_slots + (size_t)b * (size_t)prompt_len + off,
                   (size_t)clen * sizeof(int32_t));
            if (rt->kv.d_token_history) {
                CUDA_CHECK(cudaMemcpyAsync(
                    rt->kv.d_token_history + (size_t)b * (size_t)rt->kv.max_seq_len + base_pos,
                    h_tokens + (size_t)b * (size_t)prompt_len + off,
                    (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_mm_slot_map, chunk_buf,
                                   chunk_slots * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        rt->kv.prefill_chunk_len = clen;
        execute_forward_pass(rt, 1, B);
        rt->kv.cur_pos += clen;
    }
    rt->kv.mm_active = 0;
    rt->kv.prefill_active = 0;
    free(h_slots);
    free(chunk_buf);
    return last_clen;
}

size_t tkm_runtime_prefill_multimodal(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                      int32_t image_token_id, const float *h_vision_embeds,
                                      int num_vision_tokens, float *h_last_logits, size_t output_capacity) {
    if (!h_vision_embeds || num_vision_tokens <= 0) {
        return tkm_runtime_prefill_tokens(rt, h_tokens, prompt_len, h_last_logits, output_capacity);
    }
    if (!rt || !rt->kv.enabled || !h_tokens || !h_last_logits || prompt_len <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * (size_t)C_out;
    if (output_capacity < out_elems) return 0;

    int last_clen = prefill_multimodal_core(rt, h_tokens, prompt_len, image_token_id,
                                            h_vision_embeds, num_vision_tokens);
    if (last_clen <= 0) return 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out);
    CUDA_CHECK(cudaMemcpyAsync(h_last_logits, rt->kv.d_decode_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return out_elems;
}

int tkm_runtime_prefill_multimodal_sample(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                          int32_t image_token_id, const float *h_vision_embeds,
                                          int num_vision_tokens, int32_t *h_next_tokens) {
    if (!h_vision_embeds || num_vision_tokens <= 0) {
        return tkm_runtime_prefill_sample_tokens(rt, h_tokens, prompt_len, h_next_tokens);
    }
    if (!rt || !rt->kv.enabled || !h_tokens || !h_next_tokens || prompt_len <= 0) return 0;
    if (rt->kv.cur_pos + prompt_len > rt->kv.max_seq_len) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int C_out = g->nodes[rt->kv.logits_nid].C;
    size_t out_elems = (size_t)B * (size_t)C_out;

    int last_clen = prefill_multimodal_core(rt, h_tokens, prompt_len, image_token_id,
                                            h_vision_embeds, num_vision_tokens);
    if (last_clen <= 0) return 0;

    int32_t final_pos = (int32_t)rt->kv.cur_pos;
    CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &final_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    int ext_seq = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 1 : S_cap;
    int ext_tok = (g->nodes[rt->kv.logits_nid].chunk_rows > 0) ? 0 : (last_clen - 1);
    k_extract_last_token_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(rt->d_arena + g->nodes[rt->kv.logits_nid].out_offset),
        rt->kv.d_decode_logits_f32, B, ext_seq, ext_tok, C_out);
    k_sample_logits_f32<<<B, 256, 0, rt->stream>>>(
        rt->kv.d_decode_logits_f32, rt->kv.d_sample_ws_f32,
        rt->kv.d_sample_cfg, rt->kv.d_sample_rng,
        rt->kv.d_token_history, rt->kv.d_kv_pos,
        rt->kv.d_vocab_bitmask, rt->kv.d_vocab_mask_active,
        rt->kv.d_sampled_tok_i32, B, C_out, rt->kv.max_seq_len);
    CUDA_CHECK(cudaMemcpyAsync(h_next_tokens, rt->kv.d_sampled_tok_i32,
                               (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

TkmDpoCfg tkm_dpo_cfg_default(void) {
    TkmDpoCfg c;
    c.beta            = 0.1f;
    c.simpo_gamma     = 0.0f;
    c.reference_free  = 0;
    c.label_smoothing = 0.0f;
    return c;
}

TkmGrpoCfg tkm_grpo_cfg_default(void) {
    TkmGrpoCfg c;
    c.group_size      = 4;
    c.max_new_tokens  = 64;
    c.clip_eps        = 0.2f;
    c.kl_beta         = 0.04f;
    c.ppo_epochs      = 1;
    c.eos_token_id    = -1;
    c.rollout_sample  = tkm_sample_cfg_default();
    c.rollout_sample.temperature = 0.8f;
    return c;
}

static int find_lm_head_and_loss(const TkmGraph *g, int *out_logits_nid, int *out_loss_nid) {
    if (!g) return 0;
    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    if (last_id <= 0) return 0;
    const TkmNode *ln = &g->nodes[last_id];
    if (ln->op == OP_SOFTMAX_CE || ln->op == OP_SOFTMAX_FOCAL || ln->op == OP_SOFTMAX_MSE) {
        if (out_loss_nid) *out_loss_nid = last_id;
        if (out_logits_nid) *out_logits_nid = ln->in0;
        return (ln->in0 > 0) ? 1 : 0;
    }
    if (out_loss_nid) *out_loss_nid = -1;
    if (out_logits_nid) *out_logits_nid = last_id;
    return 1;
}

static int ensure_tok_align_scratch(TkmRuntime *rt, size_t rows) {
    if (!rt || rows == 0) return 0;
    if (rows > rt->tok_align_cap) {
        if (rt->d_tok_weights_f32)  cudaFree(rt->d_tok_weights_f32);
        if (rt->d_tok_logprobs_f32) cudaFree(rt->d_tok_logprobs_f32);
        rt->tok_align_cap = rows;
        CUDA_CHECK(cudaMalloc(&rt->d_tok_weights_f32,  rows * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&rt->d_tok_logprobs_f32, rows * sizeof(float)));
    }
    return 1;
}

int tkm_runtime_eval_logprobs_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    float         *out_seq_logprobs,
    int           *out_valid_counts,
    float         *out_token_logprobs) {
    if (!rt || !h_tokens || !h_labels) return 0;
    const TkmGraph *g = &rt->graph;
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid)) return 0;
    const TkmNode *hn = &g->nodes[logits_nid];
    int B = g->batch_size;
    int Seq = g->nodes[0].H * g->nodes[0].W;
    int rows = B * Seq;
    int vocab = hn->C;
    if (B <= 0 || Seq <= 0 || vocab <= 0 || !ensure_tok_align_scratch(rt, (size_t)rows)) return 0;

    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    execute_forward_pass_upto(rt, 1, B, logits_nid);

    if (hn->chunk_rows > 0) {
        int chunk = hn->chunk_rows;
        int K_in = g->nodes[hn->in0].C;
        const __half *head_in = (const __half*)(rt->d_arena + g->nodes[hn->in0].out_offset);
        __half *logits_buf = (__half*)(rt->d_arena + hn->out_offset);
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            int cur = (rows - r0 < chunk) ? (rows - r0) : chunk;
            exec_fc_or_quant_lora_fwd(rt, logits_nid, hn, cur, head_in + (size_t)r0 * (size_t)K_in, logits_buf);
            k_token_logprob_and_weighted_grad_h<<<(cur + 7) / 8, 256, 0, rt->stream>>>(
                logits_buf, rt->d_labels_i32 + r0, NULL, NULL,
                rt->d_tok_logprobs_f32 + r0, NULL, NULL, cur, vocab);
        }
    } else {
        const __half *logits_buf = (const __half*)(rt->d_arena + hn->out_offset);
        k_token_logprob_and_weighted_grad_h<<<(rows + 7) / 8, 256, 0, rt->stream>>>(
            logits_buf, rt->d_labels_i32, NULL, NULL,
            rt->d_tok_logprobs_f32, NULL, NULL, rows, vocab);
    }

    float *h_lp = (float*)malloc((size_t)rows * sizeof(float));
    if (!h_lp) return 0;
    CUDA_CHECK(cudaMemcpyAsync(h_lp, rt->d_tok_logprobs_f32, (size_t)rows * sizeof(float),
                               cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    if (out_token_logprobs) memcpy(out_token_logprobs, h_lp, (size_t)rows * sizeof(float));
    for (int b = 0; b < B; b++) {
        double sum_lp = 0.0;
        int cnt = 0;
        for (int s = 0; s < Seq; s++) {
            int idx = b * Seq + s;
            int lbl = h_labels[idx];
            if (lbl >= 0 && lbl < vocab) {
                sum_lp += (double)h_lp[idx];
                cnt++;
            }
        }
        if (out_seq_logprobs) out_seq_logprobs[b] = (float)sum_lp;
        if (out_valid_counts) out_valid_counts[b] = cnt;
    }
    free(h_lp);
    return 1;
}

int tkm_runtime_backward_weighted_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    const float   *h_token_weights,
    int            zero_grads_first,
    int            apply_optimizer,
    float          lr) {
    if (!rt || !rt->training_enabled || !h_tokens || !h_labels || !h_token_weights) return 0;
    const TkmGraph *g = &rt->graph;
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid)) return 0;
    const TkmNode *hn = &g->nodes[logits_nid];
    int B = g->batch_size;
    int Seq = g->nodes[0].H * g->nodes[0].W;
    int rows = B * Seq;
    int vocab = hn->C;
    if (B <= 0 || Seq <= 0 || vocab <= 0 || !ensure_tok_align_scratch(rt, (size_t)rows)) return 0;

    if (zero_grads_first) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
        for (int t = 0; t < rt->h_sgd.count; t++) {
            if (rt->h_sgd.grad[t]) {
                CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[t], 0,
                                           (size_t)rt->h_sgd.size[t] * sizeof(float), rt->stream));
            }
        }
    }
    if (rt->d_grad_arena && g->grad_arena_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    }

    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_tok_weights_f32, h_token_weights, (size_t)rows * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));

    execute_forward_pass_upto(rt, 0, B, logits_nid);

    const float *d_ls = rt->d_opt_state ? &rt->d_opt_state->loss_scale : NULL;
    __half *dlogits_buf = rt->d_grad_arena ? (__half*)(rt->d_grad_arena + hn->grad_offset) : NULL;
    if (!dlogits_buf) return 0;

    if (hn->chunk_rows > 0) {
        int chunk = hn->chunk_rows;
        int K_in = g->nodes[hn->in0].C;
        const __half *head_in = (const __half*)(rt->d_arena + g->nodes[hn->in0].out_offset);
        __half *head_din = (__half*)(rt->d_grad_arena + g->nodes[hn->in0].grad_offset);
        __half *logits_buf = (__half*)(rt->d_arena + hn->out_offset);
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            int cur = (rows - r0 < chunk) ? (rows - r0) : chunk;
            exec_fc_or_quant_lora_fwd(rt, logits_nid, hn, cur, head_in + (size_t)r0 * (size_t)K_in, logits_buf);
            k_token_logprob_and_weighted_grad_h<<<(cur + 7) / 8, 256, 0, rt->stream>>>(
                logits_buf, rt->d_labels_i32 + r0, rt->d_tok_weights_f32 + r0, d_ls,
                rt->d_tok_logprobs_f32 + r0, dlogits_buf, rt->d_loss_buf, cur, vocab);
            exec_fc_or_quant_lora_bwd(rt, logits_nid, hn, cur,
                head_in + (size_t)r0 * (size_t)K_in, dlogits_buf,
                head_din + (size_t)r0 * (size_t)K_in, (!zero_grads_first || r0 > 0) ? 1 : 0);
        }
    } else {
        const __half *logits_buf = (const __half*)(rt->d_arena + hn->out_offset);
        k_token_logprob_and_weighted_grad_h<<<(rows + 7) / 8, 256, 0, rt->stream>>>(
            logits_buf, rt->d_labels_i32, rt->d_tok_weights_f32, d_ls,
            rt->d_tok_logprobs_f32, dlogits_buf, rt->d_loss_buf, rows, vocab);
    }

    execute_backward_pass_ex(rt, logits_nid, zero_grads_first ? 0 : 1);

    if (apply_optimizer) {
        if (lr != rt->last_lr) {
            rt->last_lr = lr;
            *rt->h_pin_lr = lr;
            CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        }
        k_opt_begin_step<<<1, 1, 0, rt->stream>>>(rt->d_opt_state);
        if (rt->total_sgd_elems > 0) {
            int red_blks = (rt->total_sgd_elems + 255) / 256;
            if (red_blks > 512) red_blks = 512;
            k_opt_reduce_grad_norm<<<red_blks, 256, 0, rt->stream>>>(rt->d_sgd, rt->d_opt_state);
            k_opt_finalize_scale<<<1, 1, 0, rt->stream>>>(rt->d_opt_state, g->opt.grad_clip, g->opt.dynamic_loss_scale);
            if (g->opt.type == OPT_ADAMW) {
                k_tkm_multi_tensor_adamw<<<(rt->total_sgd_elems + 255) / 256, 256, 0, rt->stream>>>(
                    rt->d_sgd, rt->d_opt_state, rt->d_lr,
                    g->opt.beta1, g->opt.beta2, g->opt.eps, g->opt.weight_decay, rt->d_seed);
            } else {
                k_tkm_multi_tensor_sgd<<<(rt->total_sgd_elems + 255) / 256, 256, 0, rt->stream>>>(
                    rt->d_sgd, rt->d_opt_state, rt->d_lr,
                    g->opt.momentum, g->opt.weight_decay, rt->d_seed);
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

float tkm_runtime_step_dpo_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_chosen_tokens,
    const int32_t   *h_chosen_labels,
    const int32_t   *h_rejected_tokens,
    const int32_t   *h_rejected_labels,
    const TkmDpoCfg *cfg_in,
    float            lr,
    float           *out_reward_margin) {
    if (out_reward_margin) *out_reward_margin = 0.0f;
    if (!rt || !rt->training_enabled || !h_chosen_tokens || !h_chosen_labels ||
        !h_rejected_tokens || !h_rejected_labels) return 0.0f;
    TkmDpoCfg cfg = cfg_in ? *cfg_in : tkm_dpo_cfg_default();
    const TkmGraph *g = &rt->graph;
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid)) return 0.0f;
    int vocab = g->nodes[logits_nid].C;
    int B = g->batch_size;
    int Seq = g->nodes[0].H * g->nodes[0].W;
    int rows = B * Seq;

    float *pi_c  = (float*)calloc((size_t)B, sizeof(float));
    float *pi_r  = (float*)calloc((size_t)B, sizeof(float));
    float *ref_c = (float*)calloc((size_t)B, sizeof(float));
    float *ref_r = (float*)calloc((size_t)B, sizeof(float));
    int   *cnt_c = (int*)calloc((size_t)B, sizeof(int));
    int   *cnt_r = (int*)calloc((size_t)B, sizeof(int));
    float *w_c   = (float*)calloc((size_t)rows, sizeof(float));
    float *w_r   = (float*)calloc((size_t)rows, sizeof(float));
    if (!pi_c || !pi_r || !ref_c || !ref_r || !cnt_c || !cnt_r || !w_c || !w_r) {
        free(pi_c); free(pi_r); free(ref_c); free(ref_r); free(cnt_c); free(cnt_r); free(w_c); free(w_r);
        return 0.0f;
    }

    if (!cfg.reference_free) {
        tkm_runtime_set_lora_scale(rt, 0.0f);
        tkm_runtime_eval_logprobs_tokens(rt, h_chosen_tokens,   h_chosen_labels,   ref_c, NULL, NULL);
        tkm_runtime_eval_logprobs_tokens(rt, h_rejected_tokens, h_rejected_labels, ref_r, NULL, NULL);
        tkm_runtime_set_lora_scale(rt, 1.0f);
    }

    tkm_runtime_eval_logprobs_tokens(rt, h_chosen_tokens,   h_chosen_labels,   pi_c, cnt_c, NULL);
    tkm_runtime_eval_logprobs_tokens(rt, h_rejected_tokens, h_rejected_labels, pi_r, cnt_r, NULL);

    double total_loss = 0.0, total_margin = 0.0;
    float lsmooth = cfg.label_smoothing;
    if (lsmooth < 0.0f) lsmooth = 0.0f;
    if (lsmooth > 0.499f) lsmooth = 0.499f;

    for (int b = 0; b < B; b++) {
        float wc = 0.0f, wr = 0.0f;
        if (cfg.reference_free) {
            float nc = (float)(cnt_c[b] > 0 ? cnt_c[b] : 1);
            float nr = (float)(cnt_r[b] > 0 ? cnt_r[b] : 1);
            float r_c = cfg.beta * (pi_c[b] / nc);
            float r_r = cfg.beta * (pi_r[b] / nr);
            float u = (r_c - r_r) - cfg.simpo_gamma;
            float pos_l = (u >= 0.0f) ? log1pf(expf(-u)) : (-u + log1pf(expf(u)));
            float sig_neg = 1.0f / (1.0f + expf(u));
            total_loss   += (double)pos_l / (double)B;
            total_margin += (double)(r_c - r_r) / (double)B;
            wc = (cfg.beta * sig_neg) / ((float)B * nc);
            wr = -(cfg.beta * sig_neg) / ((float)B * nr);
        } else {
            float dc = pi_c[b] - ref_c[b];
            float dr = pi_r[b] - ref_r[b];
            float u = cfg.beta * (dc - dr);
            float pos_l = (u >= 0.0f) ? log1pf(expf(-u)) : (-u + log1pf(expf(u)));
            float neg_l = (u >= 0.0f) ? (u + log1pf(expf(-u))) : log1pf(expf(u));
            float sig_neg = 1.0f / (1.0f + expf(u));
            float sig_pos = 1.0f / (1.0f + expf(-u));
            float loss_b = (1.0f - lsmooth) * pos_l + lsmooth * neg_l;
            float g_u = -((1.0f - lsmooth) * sig_neg) + (lsmooth * sig_pos);
            total_loss   += (double)loss_b / (double)B;
            total_margin += (double)u / (double)B;
            wc = (-g_u * cfg.beta) / (float)B;
            wr = ( g_u * cfg.beta) / (float)B;
        }
        for (int s = 0; s < Seq; s++) {
            int idx = b * Seq + s;
            if (h_chosen_labels[idx]   >= 0 && h_chosen_labels[idx]   < vocab) w_c[idx] = wc;
            if (h_rejected_labels[idx] >= 0 && h_rejected_labels[idx] < vocab) w_r[idx] = wr;
        }
    }

    tkm_runtime_backward_weighted_tokens(rt, h_chosen_tokens,   h_chosen_labels,   w_c, 1, 0, lr);
    tkm_runtime_backward_weighted_tokens(rt, h_rejected_tokens, h_rejected_labels, w_r, 0, 1, lr);

    if (out_reward_margin) *out_reward_margin = (float)total_margin;
    free(pi_c); free(pi_r); free(ref_c); free(ref_r); free(cnt_c); free(cnt_r); free(w_c); free(w_r);
    return (float)total_loss;
}

float tkm_runtime_step_grpo_tokens(
    TkmRuntime       *rt,
    const int32_t    *h_prompt_tokens,
    int               prompt_len,
    const TkmGrpoCfg *cfg_in,
    TkmRewardFn       reward_fn,
    void             *reward_ctx,
    float             lr,
    float            *out_mean_reward) {
    if (out_mean_reward) *out_mean_reward = 0.0f;
    if (!rt || !rt->training_enabled || !h_prompt_tokens || prompt_len <= 0 || !reward_fn) return 0.0f;
    const TkmGraph *g = &rt->graph;
    if (g->batch_size != 1) {
        fprintf(stderr, "[TKM GRPO Error] tkm_runtime_step_grpo_tokens requires batch_size == 1 (got %d).\n", g->batch_size);
        return 0.0f;
    }
    int Seq = g->nodes[0].H * g->nodes[0].W;
    if (prompt_len >= Seq) return 0.0f;

    TkmGrpoCfg cfg = cfg_in ? *cfg_in : tkm_grpo_cfg_default();
    int G = cfg.group_size;
    if (G < 1) G = 1;
    if (G > 16) G = 16;
    int max_new = cfg.max_new_tokens;
    int max_cap = Seq - prompt_len + 1;
    if (max_new <= 0 || max_new > max_cap) max_new = max_cap;
    int epochs = (cfg.ppo_epochs > 0) ? cfg.ppo_epochs : 1;

    if (!rt->kv.enabled) {
        if (!tkm_runtime_enable_kv_cache_ex(rt, Seq + 4, g->default_kv_quant)) return 0.0f;
    } else if (rt->kv.max_seq_len < Seq + 1) {
        fprintf(stderr, "[TKM GRPO Error] KV-Cache max_seq_len (%d) < Seq+1 (%d).\n", rt->kv.max_seq_len, Seq + 1);
        return 0.0f;
    }

    TkmSampleCfg saved_scfg = rt->kv.h_sample_cfg;
    uint64_t step_id = ++rt->grpo_step_ctr;

    int32_t *roll_tok  = (int32_t*)calloc((size_t)G * (size_t)Seq, sizeof(int32_t));
    int32_t *roll_lbl  = (int32_t*)malloc((size_t)G * (size_t)Seq * sizeof(int32_t));
    float   *old_lp    = (float*)calloc((size_t)G * (size_t)Seq, sizeof(float));
    float   *ref_lp    = (float*)calloc((size_t)G * (size_t)Seq, sizeof(float));
    float   *cur_lp    = (float*)calloc((size_t)G * (size_t)Seq, sizeof(float));
    float   *w_buf     = (float*)calloc((size_t)Seq, sizeof(float));
    int     *comp_lens = (int*)calloc((size_t)G, sizeof(int));
    float    rewards[16];
    float    adv[16];
    if (!roll_tok || !roll_lbl || !old_lp || !ref_lp || !cur_lp || !w_buf || !comp_lens) {
        free(roll_tok); free(roll_lbl); free(old_lp); free(ref_lp); free(cur_lp); free(w_buf); free(comp_lens);
        return 0.0f;
    }
    for (size_t i = 0; i < (size_t)G * (size_t)Seq; i++) roll_lbl[i] = -1;

    int32_t *comp_tmp = (int32_t*)malloc((size_t)max_new * sizeof(int32_t));
    for (int r = 0; r < G; r++) {
        TkmSampleCfg rcfg = cfg.rollout_sample;
        rcfg.seed = cfg.rollout_sample.seed + step_id * 131ULL + (uint64_t)r * 0x9E3779B97F4A7C15ULL;
        tkm_runtime_set_sample_cfg(rt, &rcfg);
        tkm_runtime_reset_kv_cache(rt);

        int clen = 0;
        int32_t nxt = 0;
        if (tkm_runtime_prefill_sample_tokens(rt, h_prompt_tokens, prompt_len, &nxt)) {
            comp_tmp[clen++] = nxt;
            while (clen < max_new && !(cfg.eos_token_id >= 0 && nxt == cfg.eos_token_id)) {
                int32_t prev = nxt;
                if (!tkm_runtime_decode_sample_token(rt, &prev, &nxt)) break;
                comp_tmp[clen++] = nxt;
            }
        }
        if (clen == 0) comp_tmp[clen++] = 0;
        comp_lens[r] = clen;

        int32_t *rtok = roll_tok + (size_t)r * (size_t)Seq;
        int32_t *rlbl = roll_lbl + (size_t)r * (size_t)Seq;
        memcpy(rtok, h_prompt_tokens, (size_t)prompt_len * sizeof(int32_t));
        for (int k = 0; k < clen; k++) {
            if (k + 1 < clen && prompt_len + k < Seq) {
                rtok[prompt_len + k] = comp_tmp[k];
            }
            if (prompt_len - 1 + k < Seq) {
                rlbl[prompt_len - 1 + k] = comp_tmp[k];
            }
        }
        rewards[r] = reward_fn(reward_ctx, h_prompt_tokens, prompt_len, comp_tmp, clen, r);
    }
    free(comp_tmp);

    double mean_r = 0.0;
    for (int r = 0; r < G; r++) mean_r += (double)rewards[r];
    mean_r /= (double)G;
    double var_r = 0.0;
    for (int r = 0; r < G; r++) {
        double d = (double)rewards[r] - mean_r;
        var_r += d * d;
    }
    double std_r = sqrt(var_r / (double)G);
    for (int r = 0; r < G; r++) {
        adv[r] = (std_r > 1e-6) ? (float)(((double)rewards[r] - mean_r) / (std_r + 1e-5)) : 0.0f;
    }
    if (out_mean_reward) *out_mean_reward = (float)mean_r;

    for (int r = 0; r < G; r++) {
        tkm_runtime_eval_logprobs_tokens(rt, roll_tok + (size_t)r * (size_t)Seq,
                                         roll_lbl + (size_t)r * (size_t)Seq,
                                         NULL, NULL, old_lp + (size_t)r * (size_t)Seq);
    }
    if (cfg.kl_beta > 0.0f) {
        tkm_runtime_set_lora_scale(rt, 0.0f);
        for (int r = 0; r < G; r++) {
            tkm_runtime_eval_logprobs_tokens(rt, roll_tok + (size_t)r * (size_t)Seq,
                                             roll_lbl + (size_t)r * (size_t)Seq,
                                             NULL, NULL, ref_lp + (size_t)r * (size_t)Seq);
        }
        tkm_runtime_set_lora_scale(rt, 1.0f);
    }

    double last_obj = 0.0;
    for (int ep = 0; ep < epochs; ep++) {
        double ep_obj = 0.0;
        for (int r = 0; r < G; r++) {
            const int32_t *rtok = roll_tok + (size_t)r * (size_t)Seq;
            const int32_t *rlbl = roll_lbl + (size_t)r * (size_t)Seq;
            const float   *olp  = old_lp   + (size_t)r * (size_t)Seq;
            const float   *rlp  = ref_lp   + (size_t)r * (size_t)Seq;
            float         *clp  = (ep == 0) ? (old_lp + (size_t)r * (size_t)Seq)
                                            : (cur_lp + (size_t)r * (size_t)Seq);
            if (ep > 0) {
                tkm_runtime_eval_logprobs_tokens(rt, rtok, rlbl, NULL, NULL, clp);
            }
            float clen_f = (float)(comp_lens[r] > 0 ? comp_lens[r] : 1);
            memset(w_buf, 0, (size_t)Seq * sizeof(float));
            for (int t = 0; t < Seq; t++) {
                if (rlbl[t] < 0) continue;
                float d_lp = clp[t] - olp[t];
                if (d_lp > 10.0f) d_lp = 10.0f;
                if (d_lp < -10.0f) d_lp = -10.0f;
                float rho = expf(d_lp);
                float rho_c = rho;
                if (rho_c > 1.0f + cfg.clip_eps) rho_c = 1.0f + cfg.clip_eps;
                if (rho_c < 1.0f - cfg.clip_eps) rho_c = 1.0f - cfg.clip_eps;
                float s1 = rho * adv[r], s2 = rho_c * adv[r];
                float surr = (s1 < s2) ? s1 : s2;
                int unclipped = (adv[r] >= 0.0f) ? (rho <= 1.0f + cfg.clip_eps) : (rho >= 1.0f - cfg.clip_eps);
                float pg_term = unclipped ? (rho * adv[r]) : 0.0f;
                float kl_val = 0.0f, kl_grad = 0.0f;
                if (cfg.kl_beta > 0.0f) {
                    float diff = rlp[t] - clp[t];
                    if (diff > 10.0f) diff = 10.0f;
                    if (diff < -10.0f) diff = -10.0f;
                    float r_kl = expf(diff);
                    kl_val  = cfg.kl_beta * (r_kl - diff - 1.0f);
                    kl_grad = cfg.kl_beta * (1.0f - r_kl);
                }
                ep_obj += (double)((-surr + kl_val) / (clen_f * (float)G));
                w_buf[t] = (pg_term - kl_grad) / (clen_f * (float)G);
            }
            tkm_runtime_backward_weighted_tokens(rt, rtok, rlbl, w_buf, (r == 0) ? 1 : 0, (r == G - 1) ? 1 : 0, lr);
        }
        last_obj = ep_obj;
    }

    tkm_runtime_set_sample_cfg(rt, &saved_scfg);
    tkm_runtime_reset_kv_cache(rt);
    free(roll_tok); free(roll_lbl); free(old_lp); free(ref_lp); free(cur_lp); free(w_buf); free(comp_lens);
    return (float)last_obj;
}

int tkm_audit_inspect_kv_decode_graph(TkmRuntime *rt, int *out_num_nodes) {
    if (out_num_nodes) *out_num_nodes = 0;
    if (!rt || !rt->kv.enabled || !rt->kv.decode_captured || !rt->kv.decode_cgraph) return 1;
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(rt->kv.decode_cgraph, NULL, &n));
    if (out_num_nodes) *out_num_nodes = (int)n;
    return (n > 0) ? 0 : 1;
}

int tkm_audit_inspect_kv_spec_graph(TkmRuntime *rt, int *out_num_nodes) {
    if (out_num_nodes) *out_num_nodes = 0;
    if (!rt || !rt->kv.enabled || !rt->kv.spec_captured || !rt->kv.spec_cgraph) return 1;
    size_t n = 0;
    CUDA_CHECK(cudaGraphGetNodes(rt->kv.spec_cgraph, NULL, &n));
    if (out_num_nodes) *out_num_nodes = (int)n;
    return (n > 0) ? 0 : 1;
}

/* =========================================================================
   v9.0.0 Opaque Prefix KV-Cache Snapshots & Pooled Hidden-State Embeddings
   ========================================================================= */
struct TkmKvSnapshot {
    int             batch_size;
    int             max_tokens;
    int             saved_tokens;
    int             num_kv_layers;
    TkmKvQuantType  kv_quant;
    int             layer_kv_heads[TKM_MAX_KV_LAYERS];
    int             layer_head_dim[TKM_MAX_KV_LAYERS];
    __half         *h_k_cache[TKM_MAX_KV_LAYERS];
    __half         *h_v_cache[TKM_MAX_KV_LAYERS];
    int8_t         *h_k_q8[TKM_MAX_KV_LAYERS];
    int8_t         *h_v_q8[TKM_MAX_KV_LAYERS];
    uint8_t        *h_k_q4[TKM_MAX_KV_LAYERS];
    uint8_t        *h_v_q4[TKM_MAX_KV_LAYERS];
    __half         *h_k_sc[TKM_MAX_KV_LAYERS];
    __half         *h_v_sc[TKM_MAX_KV_LAYERS];
    __half         *h_k_zp[TKM_MAX_KV_LAYERS];
    __half         *h_v_zp[TKM_MAX_KV_LAYERS];
    __half2        *h_k_ex_val[TKM_MAX_KV_LAYERS];
    uint8_t        *h_k_ex_idx[TKM_MAX_KV_LAYERS];
    int32_t        *h_token_history;
};

TkmKvSnapshot *tkm_kv_snapshot_create(const TkmRuntime *rt, int max_tokens) {
    if (!rt || !rt->kv.enabled || max_tokens <= 0 || max_tokens > rt->kv.max_seq_len) return NULL;
    const TkmGraph *g = &rt->graph;
    const TkmKvCache *kv = &rt->kv;
    int B = g->batch_size;
    if (B <= 0 || kv->num_kv_layers <= 0) return NULL;

    TkmKvSnapshot *snap = (TkmKvSnapshot*)calloc(1, sizeof(TkmKvSnapshot));
    if (!snap) return NULL;
    snap->batch_size    = B;
    snap->max_tokens    = max_tokens;
    snap->saved_tokens  = 0;
    snap->num_kv_layers = kv->num_kv_layers;
    snap->kv_quant      = kv->kv_quant;

    for (int nid = 1; nid <= kv->logits_nid; nid++) {
        int slot = kv->node_to_kv_slot[nid];
        if (slot < 0 || slot >= kv->num_kv_layers) continue;
        snap->layer_kv_heads[slot] = g->nodes[nid].kv_heads;
        snap->layer_head_dim[slot] = g->nodes[nid].head_dim;
    }

    int alloc_fail = 0;
    snap->h_token_history = (int32_t*)calloc((size_t)B * (size_t)max_tokens, sizeof(int32_t));
    if (!snap->h_token_history) alloc_fail = 1;

    for (int l = 0; l < kv->num_kv_layers && !alloc_fail; l++) {
        int kvh = snap->layer_kv_heads[l];
        int hd  = snap->layer_head_dim[l];
        if (kvh <= 0 || hd <= 0) { alloc_fail = 1; break; }
        size_t elems = (size_t)B * (size_t)max_tokens * (size_t)kvh * (size_t)hd;
        size_t heads = (size_t)B * (size_t)max_tokens * (size_t)kvh;
        if (kv->kv_quant == TKM_KV_INT8) {
            snap->h_k_q8[l] = (int8_t*)malloc(elems * sizeof(int8_t));
            snap->h_v_q8[l] = (int8_t*)malloc(elems * sizeof(int8_t));
            snap->h_k_sc[l] = (__half*)malloc(heads * sizeof(__half));
            snap->h_v_sc[l] = (__half*)malloc(heads * sizeof(__half));
            if (!snap->h_k_q8[l] || !snap->h_v_q8[l] || !snap->h_k_sc[l] || !snap->h_v_sc[l]) alloc_fail = 1;
        } else if (kv->kv_quant == TKM_KV_INT4) {
            size_t grps = heads * (size_t)(hd / 32);
            snap->h_k_q4[l]     = (uint8_t*)malloc((elems / 2) * sizeof(uint8_t));
            snap->h_v_q4[l]     = (uint8_t*)malloc((elems / 2) * sizeof(uint8_t));
            snap->h_k_sc[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_v_sc[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_k_zp[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_v_zp[l]     = (__half*)malloc(grps * sizeof(__half));
            snap->h_k_ex_val[l] = (__half2*)malloc(grps * 2 * sizeof(__half2));
            snap->h_k_ex_idx[l] = (uint8_t*)malloc(grps * sizeof(uint8_t));
            if (!snap->h_k_q4[l] || !snap->h_v_q4[l] || !snap->h_k_sc[l] || !snap->h_v_sc[l] ||
                !snap->h_k_zp[l] || !snap->h_v_zp[l] || !snap->h_k_ex_val[l] || !snap->h_k_ex_idx[l]) alloc_fail = 1;
        } else {
            snap->h_k_cache[l] = (__half*)malloc(elems * sizeof(__half));
            snap->h_v_cache[l] = (__half*)malloc(elems * sizeof(__half));
            if (!snap->h_k_cache[l] || !snap->h_v_cache[l]) alloc_fail = 1;
        }
    }
    if (alloc_fail) {
        tkm_kv_snapshot_free(snap);
        return NULL;
    }
    return snap;
}

void tkm_kv_snapshot_free(TkmKvSnapshot *snap) {
    if (!snap) return;
    free(snap->h_token_history);
    for (int l = 0; l < snap->num_kv_layers; l++) {
        free(snap->h_k_cache[l]);
        free(snap->h_v_cache[l]);
        free(snap->h_k_q8[l]);
        free(snap->h_v_q8[l]);
        free(snap->h_k_q4[l]);
        free(snap->h_v_q4[l]);
        free(snap->h_k_sc[l]);
        free(snap->h_v_sc[l]);
        free(snap->h_k_zp[l]);
        free(snap->h_v_zp[l]);
        free(snap->h_k_ex_val[l]);
        free(snap->h_k_ex_idx[l]);
    }
    free(snap);
}

int tkm_kv_snapshot_num_tokens(const TkmKvSnapshot *snap) {
    return snap ? snap->saved_tokens : 0;
}

static int kv_snapshot_transfer(TkmRuntime *rt, TkmKvSnapshot *snap, int num_tokens, int to_host) {
    if (!rt || !rt->kv.enabled || !snap) return 0;
    const TkmKvCache *kv = &rt->kv;
    int B = rt->graph.batch_size;
    if (snap->batch_size != B || snap->num_kv_layers != kv->num_kv_layers ||
        snap->kv_quant != kv->kv_quant) return 0;
    if (num_tokens < 0 || num_tokens > snap->max_tokens || num_tokens > kv->max_seq_len) return 0;
    if (!to_host && num_tokens > snap->saved_tokens) return 0;

    enum cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
    if (num_tokens > 0) {
        for (int b = 0; b < B; b++) {
            int32_t *hp = snap->h_token_history + (size_t)b * (size_t)snap->max_tokens;
            int32_t *dp = kv->d_token_history + (size_t)b * (size_t)kv->max_seq_len;
            if (kv->d_token_history && hp) {
                CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)hp : (void*)dp,
                                           to_host ? (const void*)dp : (const void*)hp,
                                           (size_t)num_tokens * sizeof(int32_t), kind, rt->stream));
            }
            for (int l = 0; l < kv->num_kv_layers; l++) {
                size_t kvh = (size_t)snap->layer_kv_heads[l];
                size_t hd  = (size_t)snap->layer_head_dim[l];
                size_t ds  = (size_t)b * (size_t)kv->max_seq_len;
                size_t hs  = (size_t)b * (size_t)snap->max_tokens;
                if (kv->kv_quant == TKM_KV_INT8) {
                    size_t ne = (size_t)num_tokens * kvh * hd;
                    size_t nh = (size_t)num_tokens * kvh;
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_q8[l] + hs * kvh * hd) : (void*)(kv->d_k_q8[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_k_q8[l] + ds * kvh * hd) : (const void*)(snap->h_k_q8[l] + hs * kvh * hd),
                                               ne * sizeof(int8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_q8[l] + hs * kvh * hd) : (void*)(kv->d_v_q8[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_v_q8[l] + ds * kvh * hd) : (const void*)(snap->h_v_q8[l] + hs * kvh * hd),
                                               ne * sizeof(int8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_sc[l] + hs * kvh) : (void*)(kv->d_k_sc[l] + ds * kvh),
                                               to_host ? (const void*)(kv->d_k_sc[l] + ds * kvh) : (const void*)(snap->h_k_sc[l] + hs * kvh),
                                               nh * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_sc[l] + hs * kvh) : (void*)(kv->d_v_sc[l] + ds * kvh),
                                               to_host ? (const void*)(kv->d_v_sc[l] + ds * kvh) : (const void*)(snap->h_v_sc[l] + hs * kvh),
                                               nh * sizeof(__half), kind, rt->stream));
                } else if (kv->kv_quant == TKM_KV_INT4) {
                    size_t ng = hd / 32;
                    size_t nq = (size_t)num_tokens * kvh * (hd / 2);
                    size_t nr = (size_t)num_tokens * kvh * ng;
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_q4[l] + hs * kvh * (hd / 2)) : (void*)(kv->d_k_q4[l] + ds * kvh * (hd / 2)),
                                               to_host ? (const void*)(kv->d_k_q4[l] + ds * kvh * (hd / 2)) : (const void*)(snap->h_k_q4[l] + hs * kvh * (hd / 2)),
                                               nq * sizeof(uint8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_q4[l] + hs * kvh * (hd / 2)) : (void*)(kv->d_v_q4[l] + ds * kvh * (hd / 2)),
                                               to_host ? (const void*)(kv->d_v_q4[l] + ds * kvh * (hd / 2)) : (const void*)(snap->h_v_q4[l] + hs * kvh * (hd / 2)),
                                               nq * sizeof(uint8_t), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_sc[l] + hs * kvh * ng) : (void*)(kv->d_k_sc[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_k_sc[l] + ds * kvh * ng) : (const void*)(snap->h_k_sc[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_sc[l] + hs * kvh * ng) : (void*)(kv->d_v_sc[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_v_sc[l] + ds * kvh * ng) : (const void*)(snap->h_v_sc[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_zp[l] + hs * kvh * ng) : (void*)(kv->d_k_zp[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_k_zp[l] + ds * kvh * ng) : (const void*)(snap->h_k_zp[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_zp[l] + hs * kvh * ng) : (void*)(kv->d_v_zp[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_v_zp[l] + ds * kvh * ng) : (const void*)(snap->h_v_zp[l] + hs * kvh * ng),
                                               nr * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_ex_val[l] + hs * kvh * ng * 2) : (void*)(kv->d_k_ex_val[l] + ds * kvh * ng * 2),
                                               to_host ? (const void*)(kv->d_k_ex_val[l] + ds * kvh * ng * 2) : (const void*)(snap->h_k_ex_val[l] + hs * kvh * ng * 2),
                                               nr * 2 * sizeof(__half2), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_ex_idx[l] + hs * kvh * ng) : (void*)(kv->d_k_ex_idx[l] + ds * kvh * ng),
                                               to_host ? (const void*)(kv->d_k_ex_idx[l] + ds * kvh * ng) : (const void*)(snap->h_k_ex_idx[l] + hs * kvh * ng),
                                               nr * sizeof(uint8_t), kind, rt->stream));
                } else {
                    size_t ne = (size_t)num_tokens * kvh * hd;
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_k_cache[l] + hs * kvh * hd) : (void*)(kv->d_k_cache[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_k_cache[l] + ds * kvh * hd) : (const void*)(snap->h_k_cache[l] + hs * kvh * hd),
                                               ne * sizeof(__half), kind, rt->stream));
                    CUDA_CHECK(cudaMemcpyAsync(to_host ? (void*)(snap->h_v_cache[l] + hs * kvh * hd) : (void*)(kv->d_v_cache[l] + ds * kvh * hd),
                                               to_host ? (const void*)(kv->d_v_cache[l] + ds * kvh * hd) : (const void*)(snap->h_v_cache[l] + hs * kvh * hd),
                                               ne * sizeof(__half), kind, rt->stream));
                }
            }
        }
    }

    if (to_host) {
        snap->saved_tokens = num_tokens;
    } else {
        rt->kv.cur_pos = num_tokens;
        int32_t p = (int32_t)num_tokens;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &p, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_save_kv_snapshot(TkmRuntime *rt, TkmKvSnapshot *snap, int num_tokens) {
    if (!rt || !rt->kv.enabled || !snap) return 0;
    if (num_tokens < 0 || num_tokens > rt->kv.cur_pos) return 0;
    return kv_snapshot_transfer(rt, snap, num_tokens, 1);
}

int tkm_runtime_restore_kv_snapshot(TkmRuntime *rt, const TkmKvSnapshot *snap, int num_tokens) {
    if (!rt || !rt->kv.enabled || !snap) return 0;
    return kv_snapshot_transfer(rt, (TkmKvSnapshot*)snap, num_tokens, 0);
}

static int find_embedding_hidden_nid(const TkmGraph *g) {
    int logits_nid = -1, loss_nid = -1;
    if (!find_lm_head_and_loss(g, &logits_nid, &loss_nid) || logits_nid <= 0) return -1;
    int cur = logits_nid;
    if (graph_first_embedding_vocab(g) > 0) {
        if (g->nodes[cur].op == OP_SOFTCAP && g->nodes[cur].in0 > 0) cur = g->nodes[cur].in0;
        if (g->nodes[cur].op == OP_FC && g->nodes[cur].in0 > 0) cur = g->nodes[cur].in0;
    }
    if (cur <= 0 || g->nodes[cur].out_buf_id < 0) cur = logits_nid;
    return (cur > 0 && g->nodes[cur].out_buf_id >= 0) ? cur : -1;
}

int tkm_runtime_hidden_dim(const TkmRuntime *rt) {
    if (!rt) return 0;
    int hnid = find_embedding_hidden_nid(&rt->graph);
    return (hnid > 0) ? rt->graph.nodes[hnid].C : 0;
}

int tkm_runtime_embed_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_tokens,
    int              num_tokens,
    TkmEmbedPoolMode pool_mode,
    int              l2_normalize,
    float           *h_out_embedding,
    size_t           out_capacity) {
    if (!rt || !h_tokens || !h_out_embedding || num_tokens <= 0) return 0;
    const TkmGraph *g = &rt->graph;
    if (graph_first_embedding_vocab(g) <= 0) return 0;
    int hnid = find_embedding_hidden_nid(g);
    if (hnid <= 0) return 0;

    int B = g->batch_size;
    int S_cap = g->nodes[0].H * g->nodes[0].W;
    int H = g->nodes[hnid].C;
    if (B <= 0 || S_cap <= 0 || H <= 0) return 0;
    size_t out_elems = (size_t)B * (size_t)H;
    if (out_capacity < out_elems) return 0;

    if (out_elems > rt->emb_pool_cap) {
        if (rt->d_emb_pool_f32) cudaFree(rt->d_emb_pool_f32);
        rt->emb_pool_cap = out_elems;
        CUDA_CHECK(cudaMalloc(&rt->d_emb_pool_f32, out_elems * sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(rt->d_emb_pool_f32, 0, out_elems * sizeof(float), rt->stream));

    const __half *hidden_ptr = (const __half*)(rt->d_arena + g->nodes[hnid].out_offset);
    if (rt->kv.enabled) {
        if (num_tokens > rt->kv.max_seq_len) return 0;
        rt->kv.cur_pos = 0;
        rt->kv.prefill_active = 1;
        for (int off = 0; off < num_tokens; off += S_cap) {
            int clen = (num_tokens - off < S_cap) ? (num_tokens - off) : S_cap;
            int32_t base_pos = (int32_t)rt->kv.cur_pos;
            CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            if (clen < S_cap) {
                CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * (size_t)S_cap * sizeof(int32_t), rt->stream));
            }
            for (int b = 0; b < B; b++) {
                CUDA_CHECK(cudaMemcpyAsync(
                    rt->d_tokens_i32 + (size_t)b * (size_t)S_cap,
                    h_tokens + (size_t)b * (size_t)num_tokens + off,
                    (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
            }
            rt->kv.prefill_chunk_len = clen;
            execute_forward_pass_upto(rt, 1, B, hnid);
            if (pool_mode == TKM_EMBED_POOL_MEAN) {
                k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                    hidden_ptr, rt->d_emb_pool_f32, B, S_cap, 0, clen, H);
            } else if (off + clen == num_tokens) {
                k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                    hidden_ptr, rt->d_emb_pool_f32, B, S_cap, clen - 1, 1, H);
            }
            rt->kv.cur_pos += clen;
        }
        rt->kv.prefill_active = 0;
        rt->kv.cur_pos = 0;
        int32_t zpos = 0;
        CUDA_CHECK(cudaMemcpyAsync(rt->kv.d_kv_pos, &zpos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    } else {
        if (num_tokens > S_cap) return 0;
        if (num_tokens < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_tokens_i32, 0, (size_t)B * (size_t)S_cap * sizeof(int32_t), rt->stream));
        }
        for (int b = 0; b < B; b++) {
            CUDA_CHECK(cudaMemcpyAsync(
                rt->d_tokens_i32 + (size_t)b * (size_t)S_cap,
                h_tokens + (size_t)b * (size_t)num_tokens,
                (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        }
        execute_forward_pass_upto(rt, 1, B, hnid);
        if (pool_mode == TKM_EMBED_POOL_MEAN) {
            k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                hidden_ptr, rt->d_emb_pool_f32, B, S_cap, 0, num_tokens, H);
        } else {
            k_accum_hidden_rows_f32<<<((int)out_elems + 255) / 256, 256, 0, rt->stream>>>(
                hidden_ptr, rt->d_emb_pool_f32, B, S_cap, num_tokens - 1, 1, H);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(h_out_embedding, rt->d_emb_pool_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    for (int b = 0; b < B; b++) {
        float *vec = h_out_embedding + (size_t)b * (size_t)H;
        if (pool_mode == TKM_EMBED_POOL_MEAN && num_tokens > 1) {
            double inv_n = 1.0 / (double)num_tokens;
            for (int c = 0; c < H; c++) vec[c] = (float)((double)vec[c] * inv_n);
        }
        if (l2_normalize) {
            double sq = 0.0;
            for (int c = 0; c < H; c++) sq += (double)vec[c] * (double)vec[c];
            double norm = sqrt(sq);
            if (norm > 1e-12) {
                double inv_norm = 1.0 / norm;
                for (int c = 0; c < H; c++) vec[c] = (float)((double)vec[c] * inv_norm);
            }
        }
    }
    return 1;
}

int tkm_st_node_has_params(const TkmRuntime *rt, int nid,
                           int *has_W, int *has_bias, int *has_w_vec, int *has_beta, int *is_aliased_W) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (has_W)        *has_W        = (st->d_W_master != NULL || st->d_W_h != NULL || st->d_W_q4 != NULL || st->d_W_q8 != NULL) ? 1 : 0;
    if (has_bias)     *has_bias     = (st->d_bias  != NULL) ? 1 : 0;
    if (has_w_vec)    *has_w_vec    = (st->d_w_vec != NULL) ? 1 : 0;
    if (has_beta)     *has_beta     = (st->d_beta  != NULL) ? 1 : 0;
    if (is_aliased_W) *is_aliased_W = st->aliased_weights ? 1 : 0;
    return 1;
}

int tkm_st_node_quant_info(const TkmRuntime *rt, int nid,
                           int *quant_type, int *group_size, int *in_dim, int *out_dim) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (quant_type) *quant_type = st->quant_type;
    if (group_size) *group_size = st->quant_group_size;
    if (in_dim)     *in_dim     = st->in_dim;
    if (out_dim)    *out_dim    = st->out_dim;
    return 1;
}

static inline float st_half_bits_to_f32(uint16_t bits) {
    uint32_t s = ((uint32_t)(bits & 0x8000u)) << 16;
    uint32_t e = (bits >> 10) & 0x1Fu;
    uint32_t m = bits & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int shift = 14;
            while ((m & 0x0400u) == 0) { m <<= 1; shift++; }
            m &= 0x03FFu;
            f = s | ((uint32_t)(127 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

int tkm_st_read_w4a16_node(TkmRuntime *rt, int nid,
                           uint32_t *h_q4, uint16_t *h_scales, uint8_t *h_zeros) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    size_t n_words = (size_t)N_out * (size_t)(K / 8);
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q4)     CUDA_CHECK(cudaMemcpy(h_q4,     st->d_W_q4,     n_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_scales) CUDA_CHECK(cudaMemcpy(h_scales, st->d_W_qscales,n_grp   * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    if (h_zeros)  CUDA_CHECK(cudaMemcpy(h_zeros,  st->d_W_qzeros, n_grp   * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_st_write_w4a16_node(TkmRuntime *rt, int nid,
                            const uint32_t *h_q4, const uint16_t *h_scales, const uint8_t *h_zeros) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    size_t n_words = (size_t)N_out * (size_t)(K / 8);
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q4)     CUDA_CHECK(cudaMemcpyAsync(st->d_W_q4,     h_q4,     n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
    if (h_scales) CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales,h_scales, n_grp   * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    if (h_zeros)  CUDA_CHECK(cudaMemcpyAsync(st->d_W_qzeros, h_zeros,  n_grp   * sizeof(uint8_t),  cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_w4a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const uint32_t *h_q4_slice, const uint16_t *h_scales_slice, const uint8_t *h_zeros_slice) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    if (col_offset < 0 || col_count <= 0 || col_offset + col_count > N_out) return 0;
    size_t k8 = (size_t)(K / 8);
    size_t ng = (size_t)(K / st->quant_group_size);
    if (h_q4_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q4 + (size_t)col_offset * k8, h_q4_slice,
                                   (size_t)col_count * k8 * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_scales_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + (size_t)col_offset * ng, h_scales_slice,
                                   (size_t)col_count * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_zeros_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qzeros + (size_t)col_offset * ng, h_zeros_slice,
                                   (size_t)col_count * ng * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_read_w8a16_node(TkmRuntime *rt, int nid, int8_t *h_q8, uint16_t *h_scales) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    size_t n_elems = (size_t)N_out * (size_t)K;
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q8)     CUDA_CHECK(cudaMemcpy(h_q8,     st->d_W_q8,     n_elems * sizeof(int8_t),   cudaMemcpyDeviceToHost));
    if (h_scales) CUDA_CHECK(cudaMemcpy(h_scales, st->d_W_qscales,n_grp   * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return 1;
}

int tkm_st_write_w8a16_node(TkmRuntime *rt, int nid, const int8_t *h_q8, const uint16_t *h_scales) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    size_t n_elems = (size_t)N_out * (size_t)K;
    size_t n_grp   = (size_t)N_out * (size_t)(K / st->quant_group_size);
    if (h_q8)     CUDA_CHECK(cudaMemcpyAsync(st->d_W_q8,     h_q8,     n_elems * sizeof(int8_t),   cudaMemcpyHostToDevice, rt->stream));
    if (h_scales) CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales,h_scales, n_grp   * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_w8a16_slice(TkmRuntime *rt, int nid, int col_offset, int col_count,
                             const int8_t *h_q8_slice, const uint16_t *h_scales_slice) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    if (col_offset < 0 || col_count <= 0 || col_offset + col_count > N_out) return 0;
    size_t ng = (size_t)(K / st->quant_group_size);
    if (h_q8_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q8 + (size_t)col_offset * (size_t)K, h_q8_slice,
                                   (size_t)col_count * (size_t)K * sizeof(int8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_scales_slice) {
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + (size_t)col_offset * ng, h_scales_slice,
                                   (size_t)col_count * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_dequant_w4a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn) {
    if (!rt || !h_W_kn || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16 || !st->d_W_q4) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    int gs = st->quant_group_size;
    size_t K8 = (size_t)(K / 8);
    size_t ng = (size_t)(K / gs);
    uint32_t *hq = (uint32_t*)malloc((size_t)N_out * K8 * sizeof(uint32_t));
    uint16_t *hs = (uint16_t*)malloc((size_t)N_out * ng * sizeof(uint16_t));
    uint8_t  *hz = (uint8_t*)malloc((size_t)N_out * ng * sizeof(uint8_t));
    if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
    if (!tkm_st_read_w4a16_node(rt, nid, hq, hs, hz)) { free(hq); free(hs); free(hz); return 0; }
    for (int n = 0; n < N_out; n++) {
        const uint32_t *qrow = hq + (size_t)n * K8;
        const uint16_t *srow = hs + (size_t)n * ng;
        const uint8_t  *zrow = hz + (size_t)n * ng;
        for (int k8 = 0; k8 < (int)K8; k8++) {
            uint32_t pq = qrow[k8];
            int g = (k8 << 3) / gs;
            float s = st_half_bits_to_f32(srow[g]);
            float z = (float)zrow[g];
            int k_base = k8 << 3;
            for (int q = 0; q < 8; q++) {
                float w = ((float)((pq >> (4 * q)) & 0xFu) - z) * s;
                size_t idx = is_emb ? ((size_t)n * (size_t)K + (size_t)(k_base + q))
                                    : ((size_t)(k_base + q) * (size_t)N_out + (size_t)n);
                h_W_kn[idx] = w;
            }
        }
    }
    free(hq); free(hs); free(hz);
    return 1;
}

int tkm_audit_dequant_w8a16_to_f32(TkmRuntime *rt, int nid, float *h_W_kn) {
    if (!rt || !h_W_kn || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16 || !st->d_W_q8) return 0;
    int is_emb = (rt->graph.nodes[nid].op == OP_EMBEDDING);
    int K = is_emb ? st->out_dim : st->in_dim;
    int N_out = is_emb ? st->in_dim : st->out_dim;
    int gs = st->quant_group_size;
    size_t ng = (size_t)(K / gs);
    int8_t   *hq = (int8_t*)malloc((size_t)N_out * (size_t)K * sizeof(int8_t));
    uint16_t *hs = (uint16_t*)malloc((size_t)N_out * ng * sizeof(uint16_t));
    if (!hq || !hs) { free(hq); free(hs); return 0; }
    if (!tkm_st_read_w8a16_node(rt, nid, hq, hs)) { free(hq); free(hs); return 0; }
    for (int n = 0; n < N_out; n++) {
        const int8_t   *qrow = hq + (size_t)n * (size_t)K;
        const uint16_t *srow = hs + (size_t)n * ng;
        for (int k = 0; k < K; k++) {
            int g = k / gs;
            float s = st_half_bits_to_f32(srow[g]);
            float w = (float)qrow[k] * s;
            size_t idx = is_emb ? ((size_t)n * (size_t)K + (size_t)k)
                                : ((size_t)k * (size_t)N_out + (size_t)n);
            h_W_kn[idx] = w;
        }
    }
    free(hq); free(hs);
    return 1;
}

int tkm_st_node_lora_info(const TkmRuntime *rt, int nid,
                          int *lora_r, float *lora_alpha, int *num_slices, int *slice_n, int *in_dim) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (lora_r)     *lora_r     = st->lora_r;
    if (lora_alpha) *lora_alpha = st->lora_alpha;
    if (num_slices) *num_slices = st->lora_slices;
    if (in_dim)     *in_dim     = st->in_dim;
    if (slice_n) {
        for (int s = 0; s < 3; s++) slice_n[s] = st->lora_slice_n[s];
    }
    return 1;
}

static void read_param_f32_or_f16(cudaStream_t stream, const float *d_m, const __half *d_h, int n, float *h_out) {
    if (!h_out || n <= 0) return;
    if (d_m) {
        CUDA_CHECK(cudaMemcpy(h_out, d_m, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    } else if (d_h) {
        float *d_tmp = NULL;
        CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
        k_f16_to_f32<<<(n + 255) / 256, 256, 0, stream>>>(d_h, d_tmp, n);
        CUDA_CHECK(cudaMemcpyAsync(h_out, d_tmp, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    }
}

static void write_param_f32_or_f16(cudaStream_t stream, float *d_m, __half *d_h, int n, const float *h_in) {
    if (!h_in || n <= 0) return;
    if (d_m) {
        CUDA_CHECK(cudaMemcpyAsync(d_m, h_in, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (d_h) k_f32_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(d_m, d_h, n);
    } else if (d_h) {
        float *d_tmp = NULL;
        CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_in, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, stream));
        k_f32_to_f16<<<(n + 255) / 256, 256, 0, stream>>>(d_tmp, d_h, n);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_tmp));
    }
}

int tkm_st_read_lora_slice(TkmRuntime *rt, int nid, int slice_idx, float *h_A, float *h_B) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0 || slice_idx < 0 || slice_idx >= st->lora_slices) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    int k_in = (st->lora_slice_k[slice_idx] > 0) ? st->lora_slice_k[slice_idx] : st->in_dim;
    int nA = k_in * st->lora_r;
    int nB = st->lora_r * st->lora_slice_n[slice_idx];
    read_param_f32_or_f16(rt->stream, st->d_lora_A_master[slice_idx], st->d_lora_A_h[slice_idx], nA, h_A);
    read_param_f32_or_f16(rt->stream, st->d_lora_B_master[slice_idx], st->d_lora_B_h[slice_idx], nB, h_B);
    return 1;
}

int tkm_st_write_lora_slice(TkmRuntime *rt, int nid, int slice_idx, const float *h_A, const float *h_B) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0 || slice_idx < 0 || slice_idx >= st->lora_slices) return 0;
    int k_in = (st->lora_slice_k[slice_idx] > 0) ? st->lora_slice_k[slice_idx] : st->in_dim;
    int nA = k_in * st->lora_r;
    int nB = st->lora_r * st->lora_slice_n[slice_idx];
    write_param_f32_or_f16(rt->stream, st->d_lora_A_master[slice_idx], st->d_lora_A_h[slice_idx], nA, h_A);
    write_param_f32_or_f16(rt->stream, st->d_lora_B_master[slice_idx], st->d_lora_B_h[slice_idx], nB, h_B);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_read_lora_grads(TkmRuntime *rt, int nid, int slice_idx, float *h_dA, float *h_dB) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->lora_r <= 0 || slice_idx < 0 || slice_idx >= st->lora_slices) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    int k_in = (st->lora_slice_k[slice_idx] > 0) ? st->lora_slice_k[slice_idx] : st->in_dim;
    int nA = k_in * st->lora_r;
    int nB = st->lora_r * st->lora_slice_n[slice_idx];
    if (h_dA && st->d_lora_dA[slice_idx]) {
        CUDA_CHECK(cudaMemcpy(h_dA, st->d_lora_dA[slice_idx], (size_t)nA * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (h_dB && st->d_lora_dB[slice_idx]) {
        CUDA_CHECK(cudaMemcpy(h_dB, st->d_lora_dB[slice_idx], (size_t)nB * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return 1;
}

/* =========================================================================
   v10.0.0 Multimodal VLM Fine-Tuning & End-to-End Encoder Backprop APIs
   ========================================================================= */
int tkm_runtime_set_multimodal_features(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens) {
    if (!rt || !h_tokens || !rt->d_mm_train_ctrl || !rt->d_mm_train_slots || !rt->d_mm_train_embeds_h) {
        return 0;
    }
    if (!h_vision_embeds || num_vision_tokens <= 0) {
        tkm_runtime_clear_multimodal_features(rt);
        return 1;
    }
    int B = rt->graph.batch_size;
    int Seq = rt->graph.nodes[0].H * rt->graph.nodes[0].W;
    int rows = B * Seq;
    int C = rt->mm_train_emb_dim;
    if (rows <= 0 || C <= 0) return 0;

    int32_t *slots = (int32_t*)malloc((size_t)rows * sizeof(int32_t));
    if (!slots) return 0;
    int vis_idx = 0;
    for (int r = 0; r < rows; r++) {
        if (h_tokens[r] == image_token_id && vis_idx < num_vision_tokens && vis_idx < rows) {
            slots[r] = vis_idx++;
        } else {
            slots[r] = -1;
        }
    }
    int32_t ctrl[2] = { (vis_idx > 0) ? 1 : 0, vis_idx };
    rt->mm_train_last_num_vis = vis_idx;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mm_train_slots, slots, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mm_train_ctrl, ctrl, sizeof(ctrl),
                               cudaMemcpyHostToDevice, rt->stream));
    if (vis_idx > 0) {
        size_t n_elems = (size_t)vis_idx * (size_t)C;
        float *d_tmp = NULL;
        CUDA_CHECK(cudaMalloc(&d_tmp, n_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_vision_embeds, n_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(int)((n_elems + 255) / 256), 256, 0, rt->stream>>>(
            d_tmp, rt->d_mm_train_embeds_h, (int)n_elems);
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaFree(d_tmp));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
    free(slots);
    return 1;
}

void tkm_runtime_clear_multimodal_features(TkmRuntime *rt) {
    if (!rt || !rt->d_mm_train_ctrl) return;
    int32_t ctrl[2] = { 0, 0 };
    CUDA_CHECK(cudaMemcpyAsync(rt->d_mm_train_ctrl, ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, rt->stream));
    rt->mm_train_last_num_vis = 0;
}

int tkm_runtime_get_multimodal_grads(
    TkmRuntime *rt,
    float      *h_out_vision_grads,
    size_t      grad_capacity) {
    if (!rt || !h_out_vision_grads || !rt->d_mm_train_grads_f32 || rt->mm_train_last_num_vis <= 0) {
        return 0;
    }
    size_t n_elems = (size_t)rt->mm_train_last_num_vis * (size_t)rt->mm_train_emb_dim;
    if (grad_capacity < n_elems) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(h_out_vision_grads, rt->d_mm_train_grads_f32,
                          n_elems * sizeof(float), cudaMemcpyDeviceToHost));
    return rt->mm_train_last_num_vis;
}

float tkm_runtime_step_multimodal_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens,
    float          lr) {
    if (!tkm_runtime_set_multimodal_features(rt, h_tokens, image_token_id, h_vision_embeds, num_vision_tokens)) {
        return 0.0f;
    }
    return tkm_runtime_step_tokens(rt, h_tokens, h_labels, lr);
}

float tkm_runtime_step_dpo_multimodal_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_chosen_tokens,
    const int32_t   *h_chosen_labels,
    const int32_t   *h_rejected_tokens,
    const int32_t   *h_rejected_labels,
    int32_t          image_token_id,
    const float     *h_vision_embeds,
    int              num_vision_tokens,
    const TkmDpoCfg *cfg,
    float            lr,
    float           *out_reward_margin) {
    if (!tkm_runtime_set_multimodal_features(rt, h_chosen_tokens, image_token_id, h_vision_embeds, num_vision_tokens)) {
        if (out_reward_margin) *out_reward_margin = 0.0f;
        return 0.0f;
    }
    return tkm_runtime_step_dpo_tokens(rt, h_chosen_tokens, h_chosen_labels,
                                       h_rejected_tokens, h_rejected_labels,
                                       cfg, lr, out_reward_margin);
}

int tkm_runtime_step_with_dout(
    TkmRuntime  *rt,
    const float *h_input,
    const float *h_ext_dout,
    float        lr) {
    if (!rt || !rt->training_enabled || !h_input || !h_ext_dout) return 0;
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    if (last_nid > 0 &&
        (g->nodes[last_nid].op == OP_SOFTMAX_CE ||
         g->nodes[last_nid].op == OP_SOFTMAX_FOCAL ||
         g->nodes[last_nid].op == OP_SOFTMAX_MSE ||
         g->nodes[last_nid].op == OP_MSE_LOSS)) {
        last_nid = g->nodes[last_nid].in0;
    }
    if (last_nid <= 0) return 0;

    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }

    size_t in_elems = (size_t)B * (size_t)g->nodes[0].H * (size_t)g->nodes[0].W * (size_t)g->nodes[0].C;
    size_t out_elems = (size_t)B * (size_t)g->nodes[last_nid].H * (size_t)g->nodes[last_nid].W * (size_t)g->nodes[last_nid].C;

    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    for (int i = 0; i < rt->h_sgd.count; i++) {
        if (rt->h_sgd.zero_grad_each_step[i]) {
            CUDA_CHECK(cudaMemsetAsync((void*)rt->h_sgd.grad[i], 0, (size_t)rt->h_sgd.size[i] * sizeof(float), rt->stream));
        }
    }
    if (rt->d_diff_cond_grad_f32 && rt->diff_cond_dim > 0) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_diff_cond_grad_f32, 0,
                                   (size_t)B * (size_t)rt->diff_cond_dim * sizeof(float), rt->stream));
    }
    k_opt_begin_step<<<1, 1, 0, rt->stream>>>(rt->d_opt_state);

    CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(int)((in_elems + 255) / 256), 256, 0, rt->stream>>>(
        rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), (int)in_elems);

    execute_forward_pass_upto(rt, 0, B, last_nid);

    float *d_dout_f32 = NULL;
    CUDA_CHECK(cudaMalloc(&d_dout_f32, out_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_dout_f32, h_ext_dout, out_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(int)((out_elems + 255) / 256), 256, 0, rt->stream>>>(
        d_dout_f32, (__half*)(rt->d_grad_arena + g->nodes[last_nid].grad_offset), (int)out_elems);

    execute_backward_pass_ex(rt, last_nid, 0);

    if (rt->total_sgd_elems > 0) {
        int red_blks = (rt->total_sgd_elems + 255) / 256;
        if (red_blks > 512) red_blks = 512;
        k_opt_reduce_grad_norm<<<red_blks, 256, 0, rt->stream>>>(rt->d_sgd, rt->d_opt_state);
        k_opt_finalize_scale<<<1, 1, 0, rt->stream>>>(rt->d_opt_state, g->opt.grad_clip, g->opt.dynamic_loss_scale);
        if (g->opt.type == OPT_ADAMW) {
            k_tkm_multi_tensor_adamw<<<(rt->total_sgd_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_sgd, rt->d_opt_state, rt->d_lr,
                g->opt.beta1, g->opt.beta2, g->opt.eps, g->opt.weight_decay, rt->d_seed);
        } else {
            k_tkm_multi_tensor_sgd<<<(rt->total_sgd_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_sgd, rt->d_opt_state, rt->d_lr,
                g->opt.momentum, g->opt.weight_decay, rt->d_seed);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_dout_f32));
    return 1;
}

/* =========================================================================
   v10.0.0 Sparse MoE (OP_MOE_FFN) Internal Serialization & Audit Bridges
   ========================================================================= */
int tkm_st_node_moe_info(const TkmRuntime *rt, int nid,
                         int *experts, int *top_k, int *interm, int *norm_topk,
                         int *in_dim, int *quant_type, int *group_size) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (experts)    *experts    = n->moe_experts;
    if (top_k)      *top_k      = n->moe_top_k;
    if (interm)     *interm     = n->moe_interm;
    if (norm_topk)  *norm_topk  = n->moe_norm_topk;
    if (in_dim)     *in_dim     = st->in_dim;
    if (quant_type) *quant_type = st->quant_type;
    if (group_size) *group_size = st->quant_group_size;
    return 1;
}

int tkm_runtime_enable_moe_host_offload(TkmRuntime *rt, int enable) {
    if (!rt) return 0;
    if (enable && rt->training_enabled) return 0;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    int any_moe = 0;
    for (int nid = 1; nid < rt->graph.num_nodes; nid++) {
        const TkmNode *n = &rt->graph.nodes[nid];
        if (n->dead || n->op != OP_MOE_FFN) continue;
        any_moe = 1;
        NodeGpuState *st = &rt->nstate[nid];
        int C = st->in_dim, E = n->moe_experts, K_top = n->moe_top_k;
        int D = n->moe_interm, S = n->moe_shared_interm;
        int has_sg = (S > 0 && n->moe_shared_gate) ? 1 : 0;

        if (enable && !st->moe_offloaded) {
            if (!rt->moe_xfer_stream) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&rt->moe_xfer_stream, cudaStreamNonBlocking));
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&rt->moe_xfer_done[s], cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&rt->moe_comp_done[s], cudaEventDisableTiming));
                }
            }
            if (!st->h_pin_moe_topk_idx) {
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_topk_idx,
                                         (size_t)st->moe_max_rows * (size_t)K_top * sizeof(int32_t),
                                         cudaHostAllocDefault));
            }
            if (st->quant_type == TKM_QUANT_W4A16) {
                int gs = st->quant_group_size;
                size_t gu_w = (size_t)(2 * D) * (size_t)(C / 8);
                size_t gu_g = (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_w = (size_t)C * (size_t)(D / 8);
                size_t dn_g = (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu,    (size_t)E * gu_w * sizeof(uint32_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu_sc, (size_t)E * gu_g * sizeof(__half),   cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu_zp, (size_t)E * gu_g * sizeof(uint8_t),  cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn,    (size_t)E * dn_w * sizeof(uint32_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn_sc, (size_t)E * dn_g * sizeof(__half),   cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn_zp, (size_t)E * dn_g * sizeof(uint8_t),  cudaHostAllocDefault));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu,    st->d_W_q4,          (size_t)E * gu_w * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu_sc, st->d_W_qscales,     (size_t)E * gu_g * sizeof(__half),   cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu_zp, st->d_W_qzeros,      (size_t)E * gu_g * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn,    st->d_moe_down_q4,   (size_t)E * dn_w * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn_sc, st->d_moe_down_qscales,(size_t)E * dn_g * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn_zp, st->d_moe_down_qzeros, (size_t)E * dn_g * sizeof(uint8_t),cudaMemcpyDeviceToHost));
                cudaFree(st->d_W_q4);          st->d_W_q4 = NULL;
                cudaFree(st->d_W_qscales);     st->d_W_qscales = NULL;
                cudaFree(st->d_W_qzeros);      st->d_W_qzeros = NULL;
                cudaFree(st->d_moe_down_q4);   st->d_moe_down_q4 = NULL;
                cudaFree(st->d_moe_down_qscales); st->d_moe_down_qscales = NULL;
                cudaFree(st->d_moe_down_qzeros);  st->d_moe_down_qzeros = NULL;
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu[s],    gu_w * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu_sc[s], gu_g * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu_zp[s], gu_g * sizeof(uint8_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn[s],    dn_w * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn_sc[s], dn_g * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn_zp[s], dn_g * sizeof(uint8_t)));
                }
            } else if (st->quant_type == TKM_QUANT_W8A16) {
                int gs = st->quant_group_size;
                size_t gu_e = (size_t)(2 * D) * (size_t)C;
                size_t gu_g = (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_e = (size_t)C * (size_t)D;
                size_t dn_g = (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu,    (size_t)E * gu_e * sizeof(int8_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu_sc, (size_t)E * gu_g * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn,    (size_t)E * dn_e * sizeof(int8_t), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn_sc, (size_t)E * dn_g * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu,    st->d_W_q8,            (size_t)E * gu_e * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu_sc, st->d_W_qscales,       (size_t)E * gu_g * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn,    st->d_moe_down_q8,     (size_t)E * dn_e * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn_sc, st->d_moe_down_qscales,(size_t)E * dn_g * sizeof(__half), cudaMemcpyDeviceToHost));
                cudaFree(st->d_W_q8);             st->d_W_q8 = NULL;
                cudaFree(st->d_W_qscales);        st->d_W_qscales = NULL;
                cudaFree(st->d_moe_down_q8);      st->d_moe_down_q8 = NULL;
                cudaFree(st->d_moe_down_qscales); st->d_moe_down_qscales = NULL;
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu[s],    gu_e * sizeof(int8_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu_sc[s], gu_g * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn[s],    dn_e * sizeof(int8_t)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn_sc[s], dn_g * sizeof(__half)));
                }
            } else {
                size_t r_elems  = (size_t)C * (size_t)E;
                size_t gu_e     = (size_t)C * (size_t)(2 * D);
                size_t dn_e     = (size_t)D * (size_t)C;
                size_t gu_elems = (size_t)E * gu_e;
                size_t dn_elems = (size_t)E * dn_e;
                size_t sh_elems = (S > 0) ? ((size_t)C * (size_t)(3 * S + has_sg)) : 0;
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_gu, gu_elems * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(&st->h_pin_moe_dn, dn_elems * sizeof(__half), cudaHostAllocDefault));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_gu, st->d_W_h + r_elems,            gu_elems * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(st->h_pin_moe_dn, st->d_W_h + r_elems + gu_elems, dn_elems * sizeof(__half), cudaMemcpyDeviceToHost));
                __half *new_W_h = NULL;
                CUDA_CHECK(cudaMalloc(&new_W_h, (r_elems + sh_elems) * sizeof(__half)));
                CUDA_CHECK(cudaMemcpy(new_W_h, st->d_W_h, r_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                if (sh_elems > 0) {
                    CUDA_CHECK(cudaMemcpy(new_W_h + r_elems, st->d_W_h + r_elems + gu_elems + dn_elems,
                                          sh_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                }
                cudaFree(st->d_W_h);
                st->d_W_h = new_W_h;
                for (int s = 0; s < 2; s++) {
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_gu[s], gu_e * sizeof(__half)));
                    CUDA_CHECK(cudaMalloc(&st->d_moe_stage_dn[s], dn_e * sizeof(__half)));
                }
            }
            st->moe_offloaded = 1;
        } else if (!enable && st->moe_offloaded) {
            if (st->quant_type == TKM_QUANT_W4A16) {
                int gs = st->quant_group_size;
                size_t gu_w = (size_t)E * (size_t)(2 * D) * (size_t)(C / 8);
                size_t gu_g = (size_t)E * (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_w = (size_t)E * (size_t)C * (size_t)(D / 8);
                size_t dn_g = (size_t)E * (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaMalloc(&st->d_W_q4,             gu_w * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&st->d_W_qscales,        gu_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_W_qzeros,         gu_g * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_q4,      dn_w * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, dn_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_qzeros,  dn_g * sizeof(uint8_t)));
                CUDA_CHECK(cudaMemcpy(st->d_W_q4,             st->h_pin_moe_gu,    gu_w * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_W_qscales,        st->h_pin_moe_gu_sc, gu_g * sizeof(__half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_W_qzeros,         st->h_pin_moe_gu_zp, gu_g * sizeof(uint8_t),  cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_q4,      st->h_pin_moe_dn,    dn_w * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_qscales, st->h_pin_moe_dn_sc, dn_g * sizeof(__half),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_qzeros,  st->h_pin_moe_dn_zp, dn_g * sizeof(uint8_t),  cudaMemcpyHostToDevice));
            } else if (st->quant_type == TKM_QUANT_W8A16) {
                int gs = st->quant_group_size;
                size_t gu_e = (size_t)E * (size_t)(2 * D) * (size_t)C;
                size_t gu_g = (size_t)E * (size_t)(2 * D) * (size_t)(C / gs);
                size_t dn_e = (size_t)E * (size_t)C * (size_t)D;
                size_t dn_g = (size_t)E * (size_t)C * (size_t)(D / gs);
                CUDA_CHECK(cudaMalloc(&st->d_W_q8,             gu_e * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_W_qscales,        gu_g * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_q8,      dn_e * sizeof(int8_t)));
                CUDA_CHECK(cudaMalloc(&st->d_moe_down_qscales, dn_g * sizeof(__half)));
                CUDA_CHECK(cudaMemcpy(st->d_W_q8,             st->h_pin_moe_gu,    gu_e * sizeof(int8_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_W_qscales,        st->h_pin_moe_gu_sc, gu_g * sizeof(__half), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_q8,      st->h_pin_moe_dn,    dn_e * sizeof(int8_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(st->d_moe_down_qscales, st->h_pin_moe_dn_sc, dn_g * sizeof(__half), cudaMemcpyHostToDevice));
            } else {
                size_t r_elems  = (size_t)C * (size_t)E;
                size_t gu_elems = (size_t)E * (size_t)C * (size_t)(2 * D);
                size_t dn_elems = (size_t)E * (size_t)D * (size_t)C;
                size_t sh_elems = (S > 0) ? ((size_t)C * (size_t)(3 * S + has_sg)) : 0;
                __half *full_W_h = NULL;
                CUDA_CHECK(cudaMalloc(&full_W_h, (r_elems + gu_elems + dn_elems + sh_elems) * sizeof(__half)));
                CUDA_CHECK(cudaMemcpy(full_W_h, st->d_W_h, r_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(full_W_h + r_elems, st->h_pin_moe_gu, gu_elems * sizeof(__half), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(full_W_h + r_elems + gu_elems, st->h_pin_moe_dn, dn_elems * sizeof(__half), cudaMemcpyHostToDevice));
                if (sh_elems > 0) {
                    CUDA_CHECK(cudaMemcpy(full_W_h + r_elems + gu_elems + dn_elems, st->d_W_h + r_elems,
                                          sh_elems * sizeof(__half), cudaMemcpyDeviceToDevice));
                }
                cudaFree(st->d_W_h);
                st->d_W_h = full_W_h;
            }
            if (st->h_pin_moe_gu)    { cudaFreeHost(st->h_pin_moe_gu);    st->h_pin_moe_gu = NULL; }
            if (st->h_pin_moe_gu_sc) { cudaFreeHost(st->h_pin_moe_gu_sc); st->h_pin_moe_gu_sc = NULL; }
            if (st->h_pin_moe_gu_zp) { cudaFreeHost(st->h_pin_moe_gu_zp); st->h_pin_moe_gu_zp = NULL; }
            if (st->h_pin_moe_dn)    { cudaFreeHost(st->h_pin_moe_dn);    st->h_pin_moe_dn = NULL; }
            if (st->h_pin_moe_dn_sc) { cudaFreeHost(st->h_pin_moe_dn_sc); st->h_pin_moe_dn_sc = NULL; }
            if (st->h_pin_moe_dn_zp) { cudaFreeHost(st->h_pin_moe_dn_zp); st->h_pin_moe_dn_zp = NULL; }
            for (int s = 0; s < 2; s++) {
                if (st->d_moe_stage_gu[s])    { cudaFree(st->d_moe_stage_gu[s]);    st->d_moe_stage_gu[s] = NULL; }
                if (st->d_moe_stage_gu_sc[s]) { cudaFree(st->d_moe_stage_gu_sc[s]); st->d_moe_stage_gu_sc[s] = NULL; }
                if (st->d_moe_stage_gu_zp[s]) { cudaFree(st->d_moe_stage_gu_zp[s]); st->d_moe_stage_gu_zp[s] = NULL; }
                if (st->d_moe_stage_dn[s])    { cudaFree(st->d_moe_stage_dn[s]);    st->d_moe_stage_dn[s] = NULL; }
                if (st->d_moe_stage_dn_sc[s]) { cudaFree(st->d_moe_stage_dn_sc[s]); st->d_moe_stage_dn_sc[s] = NULL; }
                if (st->d_moe_stage_dn_zp[s]) { cudaFree(st->d_moe_stage_dn_zp[s]); st->d_moe_stage_dn_zp[s] = NULL; }
            }
            st->moe_offloaded = 0;
        }
    }
    if (!any_moe) return 0;

    rt->has_moe_offload = enable ? 1 : 0;
    if (rt->kv.enabled) {
        if (enable) {
            if (rt->kv.decode_exec)   { cudaGraphExecDestroy(rt->kv.decode_exec); rt->kv.decode_exec = NULL; }
            if (rt->kv.decode_cgraph) { cudaGraphDestroy(rt->kv.decode_cgraph);   rt->kv.decode_cgraph = NULL; }
            if (rt->kv.spec_exec)     { cudaGraphExecDestroy(rt->kv.spec_exec);   rt->kv.spec_exec = NULL; }
            if (rt->kv.spec_cgraph)   { cudaGraphDestroy(rt->kv.spec_cgraph);     rt->kv.spec_cgraph = NULL; }
            rt->kv.spec_captured = 0;
        } else if (!rt->kv.decode_exec && rt->kv.decode_captured) {
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            record_decode_step_stream(rt);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->kv.decode_cgraph));
            CUDA_CHECK(tkm_graph_instantiate(&rt->kv.decode_exec, rt->kv.decode_cgraph));
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        }
    }
    return 1;
}

int tkm_runtime_is_moe_host_offloaded(const TkmRuntime *rt) {
    return (rt && rt->has_moe_offload) ? 1 : 0;
}

int tkm_st_node_moe_shared_info(const TkmRuntime *rt, int nid,
                                int *shared_interm, int *shared_gate) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (shared_interm) *shared_interm = n->moe_shared_interm;
    if (shared_gate)   *shared_gate   = (n->moe_shared_interm > 0 && n->moe_shared_gate) ? 1 : 0;
    return 1;
}

int tkm_st_read_moe_fp32(TkmRuntime *rt, int nid,
                         float *h_router_ce, float *h_gu_ecd2, float *h_down_edc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_NONE) return 0;
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm;
    size_t r_elems = (size_t)C * (size_t)E;
    size_t g_elems = (size_t)E * (size_t)C * (size_t)(2 * D);
    size_t d_elems = (size_t)E * (size_t)D * (size_t)C;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_router_ce) {
        read_param_f32_or_f16(rt->stream,
                              st->d_W_master ? st->d_W_master : NULL,
                              st->d_W_h, (int)r_elems, h_router_ce);
    }
    if (st->moe_offloaded) {
        if (h_gu_ecd2 && st->h_pin_moe_gu) {
            const uint16_t *src = (const uint16_t*)st->h_pin_moe_gu;
            for (size_t i = 0; i < g_elems; i++) h_gu_ecd2[i] = st_half_bits_to_f32(src[i]);
        }
        if (h_down_edc && st->h_pin_moe_dn) {
            const uint16_t *src = (const uint16_t*)st->h_pin_moe_dn;
            for (size_t i = 0; i < d_elems; i++) h_down_edc[i] = st_half_bits_to_f32(src[i]);
        }
        return 1;
    }
    if (h_gu_ecd2) {
        read_param_f32_or_f16(rt->stream,
                              st->d_W_master ? (st->d_W_master + r_elems) : NULL,
                              st->d_W_h ? (st->d_W_h + r_elems) : NULL,
                              (int)g_elems, h_gu_ecd2);
    }
    if (h_down_edc) {
        read_param_f32_or_f16(rt->stream,
                              st->d_W_master ? (st->d_W_master + r_elems + g_elems) : NULL,
                              st->d_W_h ? (st->d_W_h + r_elems + g_elems) : NULL,
                              (int)d_elems, h_down_edc);
    }
    return 1;
}

int tkm_st_write_moe_router(TkmRuntime *rt, int nid, const float *h_router_ce) {
    if (!rt || !h_router_ce || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = st->in_dim, E = n->moe_experts;
    write_param_f32_or_f16(rt->stream, st->d_W_master, st->d_W_h, C * E, h_router_ce);
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_expert_fp32(TkmRuntime *rt, int nid, int expert_idx,
                                 const float *h_gu_cd2, const float *h_down_dc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (expert_idx < 0 || expert_idx >= n->moe_experts) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_NONE) return 0;
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm;
    size_t r_elems = (size_t)C * (size_t)E;
    size_t gu_e_elems = (size_t)C * (size_t)(2 * D);
    size_t dn_e_elems = (size_t)D * (size_t)C;
    size_t g_elems = (size_t)E * gu_e_elems;
    if (st->moe_offloaded) {
        if (h_gu_cd2 && st->h_pin_moe_gu && st->d_moe_stage_gu[0]) {
            write_param_f32_or_f16(rt->stream, NULL, (__half*)st->d_moe_stage_gu[0], (int)gu_e_elems, h_gu_cd2);
            CUDA_CHECK(cudaMemcpyAsync((__half*)st->h_pin_moe_gu + (size_t)expert_idx * gu_e_elems,
                                       st->d_moe_stage_gu[0], gu_e_elems * sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
        }
        if (h_down_dc && st->h_pin_moe_dn && st->d_moe_stage_dn[0]) {
            write_param_f32_or_f16(rt->stream, NULL, (__half*)st->d_moe_stage_dn[0], (int)dn_e_elems, h_down_dc);
            CUDA_CHECK(cudaMemcpyAsync((__half*)st->h_pin_moe_dn + (size_t)expert_idx * dn_e_elems,
                                       st->d_moe_stage_dn[0], dn_e_elems * sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        return 1;
    }
    if (h_gu_cd2) {
        size_t off = r_elems + (size_t)expert_idx * gu_e_elems;
        write_param_f32_or_f16(rt->stream,
                               st->d_W_master ? (st->d_W_master + off) : NULL,
                               st->d_W_h ? (st->d_W_h + off) : NULL,
                               (int)gu_e_elems, h_gu_cd2);
    }
    if (h_down_dc) {
        size_t off = r_elems + g_elems + (size_t)expert_idx * dn_e_elems;
        write_param_f32_or_f16(rt->stream,
                               st->d_W_master ? (st->d_W_master + off) : NULL,
                               st->d_W_h ? (st->d_W_h + off) : NULL,
                               (int)dn_e_elems, h_down_dc);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_expert_w4a16(TkmRuntime *rt, int nid, int expert_idx,
                                  const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                  const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (expert_idx < 0 || expert_idx >= n->moe_experts) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16) return 0;
    int C = st->in_dim, D = n->moe_interm, gs = st->quant_group_size;
    if (st->moe_offloaded) {
        if (h_gu_q4 && h_gu_sc && h_gu_zp && st->h_pin_moe_gu) {
            size_t rows_e = (size_t)(2 * D), row_off = (size_t)expert_idx * rows_e;
            size_t k8 = (size_t)(C / 8), ng = (size_t)(C / gs);
            memcpy((uint32_t*)st->h_pin_moe_gu + row_off * k8, h_gu_q4, rows_e * k8 * sizeof(uint32_t));
            memcpy((uint16_t*)st->h_pin_moe_gu_sc + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t));
            memcpy((uint8_t*)st->h_pin_moe_gu_zp + row_off * ng, h_gu_zp, rows_e * ng * sizeof(uint8_t));
        }
        if (h_dn_q4 && h_dn_sc && h_dn_zp && st->h_pin_moe_dn) {
            size_t rows_e = (size_t)C, row_off = (size_t)expert_idx * rows_e;
            size_t k8 = (size_t)(D / 8), ng = (size_t)(D / gs);
            memcpy((uint32_t*)st->h_pin_moe_dn + row_off * k8, h_dn_q4, rows_e * k8 * sizeof(uint32_t));
            memcpy((uint16_t*)st->h_pin_moe_dn_sc + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t));
            memcpy((uint8_t*)st->h_pin_moe_dn_zp + row_off * ng, h_dn_zp, rows_e * ng * sizeof(uint8_t));
        }
        return 1;
    }
    if (h_gu_q4 && h_gu_sc && h_gu_zp) {
        size_t rows_e = (size_t)(2 * D);
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t k8 = (size_t)(C / 8), ng = (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q4 + row_off * k8, h_gu_q4, rows_e * k8 * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qzeros + row_off * ng, h_gu_zp, rows_e * ng * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q4 && h_dn_sc && h_dn_zp) {
        size_t rows_e = (size_t)C;
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t k8 = (size_t)(D / 8), ng = (size_t)(D / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_q4 + row_off * k8, h_dn_q4, rows_e * k8 * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_qscales + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_qzeros + row_off * ng, h_dn_zp, rows_e * ng * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_expert_w8a16(TkmRuntime *rt, int nid, int expert_idx,
                                  const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                  const int8_t *h_dn_q8, const uint16_t *h_dn_sc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    if (expert_idx < 0 || expert_idx >= n->moe_experts) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16) return 0;
    int C = st->in_dim, D = n->moe_interm, gs = st->quant_group_size;
    if (st->moe_offloaded) {
        if (h_gu_q8 && h_gu_sc && st->h_pin_moe_gu) {
            size_t rows_e = (size_t)(2 * D), row_off = (size_t)expert_idx * rows_e, ng = (size_t)(C / gs);
            memcpy((int8_t*)st->h_pin_moe_gu + row_off * (size_t)C, h_gu_q8, rows_e * (size_t)C * sizeof(int8_t));
            memcpy((uint16_t*)st->h_pin_moe_gu_sc + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t));
        }
        if (h_dn_q8 && h_dn_sc && st->h_pin_moe_dn) {
            size_t rows_e = (size_t)C, row_off = (size_t)expert_idx * rows_e, ng = (size_t)(D / gs);
            memcpy((int8_t*)st->h_pin_moe_dn + row_off * (size_t)D, h_dn_q8, rows_e * (size_t)D * sizeof(int8_t));
            memcpy((uint16_t*)st->h_pin_moe_dn_sc + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t));
        }
        return 1;
    }
    if (h_gu_q8 && h_gu_sc) {
        size_t rows_e = (size_t)(2 * D);
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t ng = (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_q8 + row_off * (size_t)C, h_gu_q8, rows_e * (size_t)C * sizeof(int8_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_W_qscales + row_off * ng, h_gu_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q8 && h_dn_sc) {
        size_t rows_e = (size_t)C;
        size_t row_off = (size_t)expert_idx * rows_e;
        size_t ng = (size_t)(D / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_q8 + row_off * (size_t)D, h_dn_q8, rows_e * (size_t)D * sizeof(int8_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_down_qscales + row_off * ng, h_dn_sc, rows_e * ng * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_read_moe_shared_fp32(TkmRuntime *rt, int nid,
                                float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_NONE) return 0;
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm, S = n->moe_shared_interm;
    int has_sg = n->moe_shared_gate ? 1 : 0;
    size_t routed = (size_t)C * (size_t)E + (st->moe_offloaded ? 0 : ((size_t)E * (size_t)C * (size_t)(3 * D)));
    size_t gu_s = (size_t)C * (size_t)(2 * S);
    size_t dn_s = (size_t)S * (size_t)C;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_sh_gu_cs2) {
        read_param_f32_or_f16(rt->stream,
                              st->d_W_master ? (st->d_W_master + routed) : NULL,
                              st->d_W_h + routed, (int)gu_s, h_sh_gu_cs2);
    }
    if (h_sh_dn_sc) {
        read_param_f32_or_f16(rt->stream,
                              st->d_W_master ? (st->d_W_master + routed + gu_s) : NULL,
                              st->d_W_h + routed + gu_s, (int)dn_s, h_sh_dn_sc);
    }
    if (h_sh_gate_c && has_sg) {
        read_param_f32_or_f16(rt->stream,
                              st->d_W_master ? (st->d_W_master + routed + gu_s + dn_s) : NULL,
                              st->d_W_h + routed + gu_s + dn_s, C, h_sh_gate_c);
    }
    return 1;
}

int tkm_st_write_moe_shared_fp32(TkmRuntime *rt, int nid,
                                 const float *h_sh_gu_cs2, const float *h_sh_dn_sc, const float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm, S = n->moe_shared_interm;
    int has_sg = n->moe_shared_gate ? 1 : 0;
    if (st->quant_type != TKM_QUANT_NONE) {
        if (h_sh_gate_c && has_sg && st->d_W_h) {
            write_param_f32_or_f16(rt->stream, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            return 1;
        }
        return 0;
    }
    size_t routed = (size_t)C * (size_t)E + (st->moe_offloaded ? 0 : ((size_t)E * (size_t)C * (size_t)(3 * D)));
    size_t gu_s = (size_t)C * (size_t)(2 * S);
    size_t dn_s = (size_t)S * (size_t)C;
    if (h_sh_gu_cs2) {
        write_param_f32_or_f16(rt->stream,
                               st->d_W_master ? (st->d_W_master + routed) : NULL,
                               st->d_W_h + routed, (int)gu_s, h_sh_gu_cs2);
    }
    if (h_sh_dn_sc) {
        write_param_f32_or_f16(rt->stream,
                               st->d_W_master ? (st->d_W_master + routed + gu_s) : NULL,
                               st->d_W_h + routed + gu_s, (int)dn_s, h_sh_dn_sc);
    }
    if (h_sh_gate_c && has_sg) {
        write_param_f32_or_f16(rt->stream,
                               st->d_W_master ? (st->d_W_master + routed + gu_s + dn_s) : NULL,
                               st->d_W_h + routed + gu_s + dn_s, C, h_sh_gate_c);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_shared_w4a16(TkmRuntime *rt, int nid,
                                  const uint32_t *h_gu_q4, const uint16_t *h_gu_sc, const uint8_t *h_gu_zp,
                                  const uint32_t *h_dn_q4, const uint16_t *h_dn_sc, const uint8_t *h_dn_zp,
                                  const float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W4A16) return 0;
    int C = st->in_dim, E = n->moe_experts, S = n->moe_shared_interm, gs = st->quant_group_size;
    if (h_gu_q4 && h_gu_sc && h_gu_zp && st->d_moe_sh_gu_q4) {
        size_t sgu_w = (size_t)(2 * S) * (size_t)(C / 8), sgu_g = (size_t)(2 * S) * (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_q4, h_gu_q4, sgu_w * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_sc, h_gu_sc, sgu_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_zp, h_gu_zp, sgu_g * sizeof(uint8_t),  cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q4 && h_dn_sc && h_dn_zp && st->d_moe_sh_dn_q4) {
        size_t sdn_w = (size_t)C * (size_t)(S / 8), sdn_g = (size_t)C * (size_t)(S / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_q4, h_dn_q4, sdn_w * sizeof(uint32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_sc, h_dn_sc, sdn_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_zp, h_dn_zp, sdn_g * sizeof(uint8_t),  cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_sh_gate_c && n->moe_shared_gate && st->d_W_h) {
        write_param_f32_or_f16(rt->stream, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_st_write_moe_shared_w8a16(TkmRuntime *rt, int nid,
                                  const int8_t *h_gu_q8, const uint16_t *h_gu_sc,
                                  const int8_t *h_dn_q8, const uint16_t *h_dn_sc,
                                  const float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type != TKM_QUANT_W8A16) return 0;
    int C = st->in_dim, E = n->moe_experts, S = n->moe_shared_interm, gs = st->quant_group_size;
    if (h_gu_q8 && h_gu_sc && st->d_moe_sh_gu_q8) {
        size_t sgu_q = (size_t)(2 * S) * (size_t)C, sgu_g = (size_t)(2 * S) * (size_t)(C / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_q8, h_gu_q8, sgu_q * sizeof(int8_t),   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_gu_sc, h_gu_sc, sgu_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_dn_q8 && h_dn_sc && st->d_moe_sh_dn_q8) {
        size_t sdn_q = (size_t)C * (size_t)S, sdn_g = (size_t)C * (size_t)(S / gs);
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_q8, h_dn_q8, sdn_q * sizeof(int8_t),   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(st->d_moe_sh_dn_sc, h_dn_sc, sdn_g * sizeof(uint16_t), cudaMemcpyHostToDevice, rt->stream));
    }
    if (h_sh_gate_c && n->moe_shared_gate && st->d_W_h) {
        write_param_f32_or_f16(rt->stream, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_audit_dequant_moe_to_f32(TkmRuntime *rt, int nid,
                                 float *h_router_ce, float *h_gu_ecd2, float *h_down_edc) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    int C = st->in_dim, E = n->moe_experts, D = n->moe_interm, gs = st->quant_group_size;
    if (st->quant_type == TKM_QUANT_NONE) {
        return tkm_st_read_moe_fp32(rt, nid, h_router_ce, h_gu_ecd2, h_down_edc);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_router_ce && st->d_W_h) {
        read_param_f32_or_f16(rt->stream, NULL, st->d_W_h, C * E, h_router_ce);
    }
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (h_gu_ecd2 && (st->d_W_q4 || st->moe_offloaded)) {
            int N = E * 2 * D, K = C;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_gu,    (size_t)N * k8 * sizeof(uint32_t));
                memcpy(hs, st->h_pin_moe_gu_sc, (size_t)N * ng * sizeof(uint16_t));
                memcpy(hz, st->h_pin_moe_gu_zp, (size_t)N * ng * sizeof(uint8_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_W_q4,       (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales,  (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hz, st->d_W_qzeros,   (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < 2 * D; row++) {
                    int n_idx = e * (2 * D) + row;
                    for (int k_w = 0; k_w < (int)k8; k_w++) {
                        uint32_t pq = hq[(size_t)n_idx * k8 + (size_t)k_w];
                        int g = (k_w << 3) / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float zp = (float)hz[(size_t)n_idx * ng + (size_t)g];
                        for (int q = 0; q < 8; q++) {
                            int k = (k_w << 3) + q;
                            float w = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                            h_gu_ecd2[((size_t)e * (size_t)C + (size_t)k) * (size_t)(2 * D) + (size_t)row] = w;
                        }
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        if (h_down_edc && (st->d_moe_down_q4 || st->moe_offloaded)) {
            int N = E * C, K = D;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_dn,    (size_t)N * k8 * sizeof(uint32_t));
                memcpy(hs, st->h_pin_moe_dn_sc, (size_t)N * ng * sizeof(uint16_t));
                memcpy(hz, st->h_pin_moe_dn_zp, (size_t)N * ng * sizeof(uint8_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q4,      (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hz, st->d_moe_down_qzeros,  (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < C; row++) {
                    int n_idx = e * C + row;
                    for (int k_w = 0; k_w < (int)k8; k_w++) {
                        uint32_t pq = hq[(size_t)n_idx * k8 + (size_t)k_w];
                        int g = (k_w << 3) / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float zp = (float)hz[(size_t)n_idx * ng + (size_t)g];
                        for (int q = 0; q < 8; q++) {
                            int k = (k_w << 3) + q;
                            float w = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                            h_down_edc[((size_t)e * (size_t)D + (size_t)k) * (size_t)C + (size_t)row] = w;
                        }
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        return 1;
    }
    if (st->quant_type == TKM_QUANT_W8A16) {
        if (h_gu_ecd2 && (st->d_W_q8 || st->moe_offloaded)) {
            int N = E * 2 * D, K = C;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_gu,    (size_t)N * (size_t)K * sizeof(int8_t));
                memcpy(hs, st->h_pin_moe_gu_sc, (size_t)N * ng * sizeof(uint16_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_W_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < 2 * D; row++) {
                    int n_idx = e * (2 * D) + row;
                    for (int k = 0; k < K; k++) {
                        int g = k / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float w = (float)hq[(size_t)n_idx * (size_t)K + (size_t)k] * sc;
                        h_gu_ecd2[((size_t)e * (size_t)C + (size_t)k) * (size_t)(2 * D) + (size_t)row] = w;
                    }
                }
            }
            free(hq); free(hs);
        }
        if (h_down_edc && (st->d_moe_down_q8 || st->moe_offloaded)) {
            int N = E * C, K = D;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            if (st->moe_offloaded) {
                memcpy(hq, st->h_pin_moe_dn,    (size_t)N * (size_t)K * sizeof(int8_t));
                memcpy(hs, st->h_pin_moe_dn_sc, (size_t)N * ng * sizeof(uint16_t));
            } else {
                CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            }
            for (int e = 0; e < E; e++) {
                for (int row = 0; row < C; row++) {
                    int n_idx = e * C + row;
                    for (int k = 0; k < K; k++) {
                        int g = k / gs;
                        float sc = st_half_bits_to_f32(hs[(size_t)n_idx * ng + (size_t)g]);
                        float w = (float)hq[(size_t)n_idx * (size_t)K + (size_t)k] * sc;
                        h_down_edc[((size_t)e * (size_t)D + (size_t)k) * (size_t)C + (size_t)row] = w;
                    }
                }
            }
            free(hq); free(hs);
        }
        return 1;
    }
    return 0;
}

int tkm_audit_dequant_moe_shared_to_f32(TkmRuntime *rt, int nid,
                                        float *h_sh_gu_cs2, float *h_sh_dn_sc, float *h_sh_gate_c) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_MOE_FFN || n->moe_shared_interm <= 0) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (st->quant_type == TKM_QUANT_NONE) {
        return tkm_st_read_moe_shared_fp32(rt, nid, h_sh_gu_cs2, h_sh_dn_sc, h_sh_gate_c);
    }
    int C = st->in_dim, E = n->moe_experts, S = n->moe_shared_interm, gs = st->quant_group_size;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (h_sh_gate_c && n->moe_shared_gate && st->d_W_h) {
        read_param_f32_or_f16(rt->stream, NULL, st->d_W_h + (size_t)C * (size_t)E, C, h_sh_gate_c);
    }
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (h_sh_gu_cs2 && st->d_moe_sh_gu_q4) {
            int N = 2 * S, K = C;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_gu_q4, (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_gu_sc, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_moe_sh_gu_zp, (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_sh_gu_cs2[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        if (h_sh_dn_sc && st->d_moe_sh_dn_q4) {
            int N = C, K = S;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_dn_q4, (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_dn_sc, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_moe_sh_dn_zp, (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_sh_dn_sc[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        return 1;
    }
    if (st->quant_type == TKM_QUANT_W8A16) {
        if (h_sh_gu_cs2 && st->d_moe_sh_gu_q8) {
            int N = 2 * S, K = C;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_gu_q8, (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_gu_sc, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_sh_gu_cs2[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        if (h_sh_dn_sc && st->d_moe_sh_dn_q8) {
            int N = C, K = S;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_sh_dn_q8, (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_sh_dn_sc, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_sh_dn_sc[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        return 1;
    }
    return 0;
}

int tkm_audit_get_node_bias_elems(const TkmRuntime *rt, int nid) {
    if (!rt || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    if (!st->d_bias) return 0;
    return st->bias_elems > 0 ? st->bias_elems : rt->graph.nodes[nid].C;
}

int tkm_audit_dequant_gdn_to_f32(TkmRuntime *rt, int nid, float *h_W_full) {
    if (!rt || !h_W_full || nid < 0 || nid >= rt->graph.num_nodes) return 0;
    const TkmNode *n = &rt->graph.nodes[nid];
    if (n->dead || n->op != OP_GATED_DELTANET) return 0;
    const NodeGpuState *st = &rt->nstate[nid];
    int C = n->C, H = n->q_heads, D = n->head_dim, inner = H * D;
    int gs = st->quant_group_size;
    if (st->quant_type == TKM_QUANT_NONE) {
        return tkm_audit_read_node_weights(rt, nid, h_W_full, NULL, NULL, NULL, 1);
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    float *h_ba  = h_W_full;
    float *h_qkv = h_ba  + (size_t)C * (size_t)(2 * H);
    float *h_out = h_qkv + (size_t)C * (size_t)(3 * inner);
    if (st->d_W_h) {
        read_param_f32_or_f16(rt->stream, NULL, st->d_W_h, C * (2 * H), h_ba);
    }
    if (st->quant_type == TKM_QUANT_W4A16) {
        if (st->d_W_q4) {
            int N = 3 * inner, K = C;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_W_q4,      (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_W_qzeros,  (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_qkv[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        if (st->d_moe_down_q4) {
            int N = C, K = inner;
            size_t k8 = (size_t)(K / 8), ng = (size_t)(K / gs);
            uint32_t *hq = (uint32_t*)malloc((size_t)N * k8 * sizeof(uint32_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            uint8_t  *hz = (uint8_t*)malloc((size_t)N * ng * sizeof(uint8_t));
            if (!hq || !hs || !hz) { free(hq); free(hs); free(hz); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q4,      (size_t)N * k8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, st->d_moe_down_qzeros,  (size_t)N * ng * sizeof(uint8_t),  cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k_w = 0; k_w < (int)k8; k_w++) {
                    uint32_t pq = hq[(size_t)row * k8 + (size_t)k_w];
                    int g = (k_w << 3) / gs;
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)g]);
                    float zp = (float)hz[(size_t)row * ng + (size_t)g];
                    for (int q = 0; q < 8; q++) {
                        int k = (k_w << 3) + q;
                        h_out[(size_t)k * (size_t)N + (size_t)row] = ((float)((pq >> (4 * q)) & 0xFu) - zp) * sc;
                    }
                }
            }
            free(hq); free(hs); free(hz);
        }
        return 1;
    }
    if (st->quant_type == TKM_QUANT_W8A16) {
        if (st->d_W_q8) {
            int N = 3 * inner, K = C;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_W_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_W_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_qkv[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        if (st->d_moe_down_q8) {
            int N = C, K = inner;
            size_t ng = (size_t)(K / gs);
            int8_t   *hq = (int8_t*)malloc((size_t)N * (size_t)K * sizeof(int8_t));
            uint16_t *hs = (uint16_t*)malloc((size_t)N * ng * sizeof(uint16_t));
            if (!hq || !hs) { free(hq); free(hs); return 0; }
            CUDA_CHECK(cudaMemcpy(hq, st->d_moe_down_q8,      (size_t)N * (size_t)K * sizeof(int8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs, st->d_moe_down_qscales, (size_t)N * ng * sizeof(uint16_t),     cudaMemcpyDeviceToHost));
            for (int row = 0; row < N; row++) {
                for (int k = 0; k < K; k++) {
                    float sc = st_half_bits_to_f32(hs[(size_t)row * ng + (size_t)(k / gs)]);
                    h_out[(size_t)k * (size_t)N + (size_t)row] = (float)hq[(size_t)row * (size_t)K + (size_t)k] * sc;
                }
            }
            free(hq); free(hs);
        }
        return 1;
    }
    return 0;
}

int tkm_runtime_set_cross_context(TkmRuntime *rt, const float *h_encoder_hidden, int enc_seq_len, int enc_dim) {
    if (!rt || !h_encoder_hidden || enc_seq_len <= 0 || enc_dim <= 0) return 0;
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;

    if (!rt->d_cross_ctx_len) {
        CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_len, sizeof(int32_t)));
    }
    int prev_active = rt->cross_ctx_active;
    int prev_len    = rt->cross_ctx_len;
    int reallocated = 0;
    if (enc_seq_len > rt->cross_ctx_cap_len || enc_dim != rt->cross_ctx_dim || !rt->d_cross_ctx_h) {
        reallocated = 1;
        int new_cap = (enc_seq_len > 2048) ? enc_seq_len : 2048;
        if (rt->d_cross_ctx_h)        { cudaFree(rt->d_cross_ctx_h);        rt->d_cross_ctx_h = NULL; }
        if (rt->d_cross_ctx_grad_h)   { cudaFree(rt->d_cross_ctx_grad_h);   rt->d_cross_ctx_grad_h = NULL; }
        if (rt->d_cross_ctx_grad_f32) { cudaFree(rt->d_cross_ctx_grad_f32); rt->d_cross_ctx_grad_f32 = NULL; }
        size_t tot = (size_t)B * (size_t)new_cap * (size_t)enc_dim;
        CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_h, tot * sizeof(__half)));
        if (rt->training_enabled) {
            CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_grad_h,   tot * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&rt->d_cross_ctx_grad_f32, tot * sizeof(float)));
        }
        rt->cross_ctx_cap_len = new_cap;
    }

    size_t elems = (size_t)B * (size_t)enc_seq_len * (size_t)enc_dim;
    float *d_tmp = NULL;
    CUDA_CHECK(cudaMalloc(&d_tmp, elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_tmp, h_encoder_hidden, elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(int)((elems + 255) / 256), 256, 0, rt->stream>>>(d_tmp, rt->d_cross_ctx_h, (int)elems);
    int32_t el = (int32_t)enc_seq_len;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_cross_ctx_len, &el, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (rt->training_enabled && rt->d_cross_ctx_grad_h) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_cross_ctx_grad_h, 0, elems * sizeof(__half), rt->stream));
    }

    rt->cross_ctx_active = 1;
    rt->cross_ctx_len    = enc_seq_len;
    rt->cross_ctx_dim    = enc_dim;
    if (reallocated || !prev_active || prev_len != enc_seq_len) {
        if (rt->graph_captured) {
            cudaGraphExecDestroy(rt->step_exec); rt->step_exec = NULL;
            cudaGraphDestroy(rt->step_graph);    rt->step_graph = NULL;
            rt->graph_captured = 0;
        }
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }

    for (int i = 1; i < rt->graph.num_nodes; i++) {
        const TkmNode *n = &rt->graph.nodes[i];
        if (n->dead || n->op != OP_CROSS_ATTN) continue;
        NodeGpuState *st = &rt->nstate[i];
        int hd  = n->head_dim > 0 ? n->head_dim : 64;
        int kvh = n->kv_heads > 0 ? n->kv_heads : n->q_heads;
        int KV_dim = kvh * hd;
        if (enc_seq_len > st->cross_kv_cap && !rt->kv.decode_captured && !rt->kv.spec_captured) {
            if (st->d_cross_k)  cudaFree(st->d_cross_k);
            if (st->d_cross_v)  cudaFree(st->d_cross_v);
            if (st->d_cross_dk) { cudaFree(st->d_cross_dk); st->d_cross_dk = NULL; }
            if (st->d_cross_dv) { cudaFree(st->d_cross_dv); st->d_cross_dv = NULL; }
            st->cross_kv_cap = enc_seq_len;
            CUDA_CHECK(cudaMalloc(&st->d_cross_k, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&st->d_cross_v, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_cross_dk, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
                CUDA_CHECK(cudaMalloc(&st->d_cross_dv, (size_t)B * (size_t)enc_seq_len * (size_t)KV_dim * sizeof(__half)));
            }
        }
        project_cross_kv_node(rt, i, n, rt->d_cross_ctx_h, B, enc_seq_len);
    }

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaFree(d_tmp));
    return 1;
}

void tkm_runtime_clear_cross_context(TkmRuntime *rt) {
    if (!rt) return;
    int was_active = rt->cross_ctx_active;
    rt->cross_ctx_active = 0;
    rt->cross_ctx_len    = 0;
    if (was_active) {
        if (rt->graph_captured) {
            cudaGraphExecDestroy(rt->step_exec); rt->step_exec = NULL;
            cudaGraphDestroy(rt->step_graph);    rt->step_graph = NULL;
            rt->graph_captured = 0;
        }
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }
    if (rt->d_cross_ctx_len) {
        CUDA_CHECK(cudaMemsetAsync(rt->d_cross_ctx_len, 0, sizeof(int32_t), rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    }
}

int tkm_runtime_get_cross_context_grads(TkmRuntime *rt, float *h_out_enc_grads, size_t grad_capacity) {
    if (!rt || !h_out_enc_grads || !rt->cross_ctx_active || !rt->d_cross_ctx_grad_h || !rt->d_cross_ctx_grad_f32) return 0;
    size_t elems = (size_t)rt->graph.batch_size * (size_t)rt->cross_ctx_len * (size_t)rt->cross_ctx_dim;
    if (grad_capacity < elems) return 0;
    k_f16_to_f32<<<(int)((elems + 255) / 256), 256, 0, rt->stream>>>(
        rt->d_cross_ctx_grad_h, rt->d_cross_ctx_grad_f32, (int)elems);
    CUDA_CHECK(cudaMemcpyAsync(h_out_enc_grads, rt->d_cross_ctx_grad_f32,
                               elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

/* =========================================================================
   v11.0.0 Block-Table Paged KV-Cache (CoW Prefix Sharing) & Batch Decode
   ========================================================================= */
TkmPagedKvCfg tkm_paged_kv_cfg_default(void) {
    TkmPagedKvCfg cfg;
    cfg.num_blocks            = 256;
    cfg.block_size            = TKM_PAGED_BLOCK_SIZE;
    cfg.max_sequences         = 16;
    cfg.max_seq_len           = 4096;
    cfg.kv_quant              = TKM_KV_FP16;
    cfg.enable_prefix_caching = 1;
    return cfg;
}

static uint64_t paged_hash_block16(uint64_t parent_hash, const int32_t *toks16) {
    uint64_t h = parent_hash ? parent_hash : 14695981039346656037ULL;
    const uint8_t *bytes = (const uint8_t*)toks16;
    for (size_t i = 0; i < 16u * sizeof(int32_t); i++) {
        h ^= (uint64_t)bytes[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void paged_invalidate_dependents(TkmPagedKv *pk, int evicted_blk) {
    pk->h_block_cached[evicted_blk] = 0;
    pk->h_block_parent[evicted_blk] = -2;
    pk->h_block_hash[evicted_blk]   = 0;
    for (int p = 0; p < pk->num_blocks; p++) {
        if (pk->h_block_cached[p] && pk->h_block_parent[p] == evicted_blk) {
            if (pk->h_block_ref_cnt[p] == 0) {
                paged_invalidate_dependents(pk, p);
            } else {
                pk->h_block_cached[p] = 0;
                pk->h_block_parent[p] = -2;
            }
        }
    }
}

static int paged_alloc_phys_block(TkmPagedKv *pk) {
    for (int p = 0; p < pk->num_blocks; p++) {
        if (pk->h_block_ref_cnt[p] == 0 && !pk->h_block_cached[p]) {
            pk->h_block_ref_cnt[p] = 1;
            pk->h_block_parent[p]  = -2;
            pk->h_block_hash[p]    = 0;
            pk->h_block_lru[p]     = ++pk->lru_clock;
            return p;
        }
    }
    int best_leaf = -1;
    uint64_t best_leaf_lru = UINT64_MAX;
    int best_any = -1;
    uint64_t best_any_lru = UINT64_MAX;
    for (int p = 0; p < pk->num_blocks; p++) {
        if (pk->h_block_ref_cnt[p] == 0 && pk->h_block_cached[p]) {
            int has_child = 0;
            for (int c = 0; c < pk->num_blocks; c++) {
                if (c != p && (pk->h_block_cached[c] || pk->h_block_ref_cnt[c] > 0) && pk->h_block_parent[c] == p) {
                    has_child = 1;
                    break;
                }
            }
            if (!has_child && pk->h_block_lru[p] < best_leaf_lru) {
                best_leaf_lru = pk->h_block_lru[p];
                best_leaf = p;
            }
            if (pk->h_block_lru[p] < best_any_lru) {
                best_any_lru = pk->h_block_lru[p];
                best_any = p;
            }
        }
    }
    int victim = (best_leaf >= 0) ? best_leaf : best_any;
    if (victim < 0) return -1;
    paged_invalidate_dependents(pk, victim);
    pk->h_block_ref_cnt[victim] = 1;
    pk->h_block_lru[victim]     = ++pk->lru_clock;
    return victim;
}

static void paged_copy_block_layers(TkmRuntime *rt, int src_blk, int dst_blk, int num_toks) {
    TkmPagedKv *pk = &rt->paged;
    if (num_toks <= 0) return;
    for (int l = 0; l < pk->num_kv_layers; l++) {
        int KV_H = pk->kv_layer_heads[l];
        int hd   = pk->kv_layer_hd[l];
        if (pk->kv_quant == TKM_KV_INT8) {
            int tot = num_toks * KV_H * hd;
            k_paged_kv_copy_block_q8<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
                pk->d_k_pool_q8[l], pk->d_v_pool_q8[l], pk->d_k_pool_sc[l], pk->d_v_pool_sc[l],
                pk->d_k_pool_q8[l], pk->d_v_pool_q8[l], pk->d_k_pool_sc[l], pk->d_v_pool_sc[l],
                src_blk, dst_blk, num_toks, KV_H, hd);
        } else {
            int tot_h2 = num_toks * KV_H * (hd / 2);
            k_paged_kv_copy_block_h<<<(tot_h2 + 255) / 256, 256, 0, rt->stream>>>(
                pk->d_k_pool_h[l], pk->d_v_pool_h[l], pk->d_k_pool_h[l], pk->d_v_pool_h[l],
                src_blk, dst_blk, num_toks, KV_H, hd);
        }
    }
}

static int paged_prepare_write_range(TkmRuntime *rt, int seq_id, int start_pos, int count) {
    TkmPagedKv *pk = &rt->paged;
    if (start_pos + count > pk->max_seq_len) return 0;
    int32_t *bt = pk->h_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq;
    int cow_slot = -1, cow_old_blk = -1, cow_new_blk = -1;
    int first_new_slot = -1, num_new_slots = 0;
    for (int s = 0; s < count; s++) {
        int pos = start_pos + s;
        int blk_slot = pos >> 4;
        int blk_off  = pos & 15;
        if (blk_off == 0) {
            int nb = paged_alloc_phys_block(pk);
            if (nb < 0) goto fail_rollback;
            bt[blk_slot] = nb;
            if (first_new_slot < 0) first_new_slot = blk_slot;
            num_new_slots++;
        } else {
            int cur_blk = bt[blk_slot];
            if (cur_blk < 0) goto fail_rollback;
            if (pk->h_block_ref_cnt[cur_blk] > 1 || pk->h_block_cached[cur_blk]) {
                int nb = paged_alloc_phys_block(pk);
                if (nb < 0) goto fail_rollback;
                paged_copy_block_layers(rt, cur_blk, nb, blk_off);
                bt[blk_slot] = nb;
                /* Defer decrementing cur_blk ref_cnt until full range succeeds so LRU cannot evict it before rollback */
                cow_slot = blk_slot;
                cow_old_blk = cur_blk;
                cow_new_blk = nb;
            }
        }
    }
    if (cow_slot >= 0) {
        if (cow_old_blk >= 0 && pk->h_block_ref_cnt[cow_old_blk] > 0) pk->h_block_ref_cnt[cow_old_blk]--;
        pk->cow_copies++;
    }
    return 1;

fail_rollback:
    for (int k = 0; k < num_new_slots; k++) {
        int slot = first_new_slot + k;
        int blk = bt[slot];
        if (blk >= 0 && pk->h_block_ref_cnt[blk] > 0) pk->h_block_ref_cnt[blk]--;
        bt[slot] = -1;
    }
    if (cow_slot >= 0) {
        if (cow_new_blk >= 0 && pk->h_block_ref_cnt[cow_new_blk] > 0) pk->h_block_ref_cnt[cow_new_blk]--;
        bt[cow_slot] = cow_old_blk;
    }
    return 0;
}

static void init_sub_graph_for_batch_seq(const TkmGraph *src_g, TkmGraph *dst_g,
                                         int logits_nid, int batch_sz, int seq_len) {
    *dst_g = *src_g;
    dst_g->batch_size = batch_sz;
    for (int i = logits_nid + 1; i < dst_g->num_nodes; i++) {
        dst_g->nodes[i].dead = 1;
    }
    for (int i = 0; i < dst_g->num_nodes; i++) {
        dst_g->nodes[i].H = 1;
        dst_g->nodes[i].W = seq_len;
    }
    for (int gid = 0; gid < dst_g->num_groups; gid++) {
        PlasmaGroup *pg = &dst_g->groups[gid];
        pg->H = 1; pg->W = seq_len;
        int rows = batch_sz * seq_len;
        int C2 = pg->C / 2;
        int subwarp_mode = (!pg->is_qkv_prep && C2 > 0 && C2 <= 32 && (256 % C2 == 0));
        int cta_norm_mode = (!pg->is_qkv_prep && !subwarp_mode && pg->has_norm);
        if (cta_norm_mode) {
            pg->fwd_sig.grid_x = rows;
            pg->bwd_sig.grid_x = (rows > 512) ? 512 : rows;
        } else {
            int rows_per_blk = subwarp_mode ? (256 / C2) : 16;
            pg->fwd_sig.grid_x = (rows + rows_per_blk - 1) / rows_per_blk;
            pg->bwd_sig.grid_x = pg->fwd_sig.grid_x;
            if (subwarp_mode && pg->bwd_sig.grid_x > 256) pg->bwd_sig.grid_x = 256;
        }
    }
    tkm_plan_memory_ex(dst_g, 0);
}

static void launch_gqa_paged_step(TkmRuntime *rt, const TkmNode *n, int slot,
                                  int B_run, int act_clen, int seq_cap,
                                  const __half *Q_p, const __half *K_p, const __half *V_p,
                                  __half *out_ptr) {
    TkmPagedKv *pk = &rt->paged;
    int hd = n->head_dim;
    int fused = (n->in1 < 0);
    int q_stride  = fused ? ((n->q_heads + 2 * n->kv_heads) * hd) : (n->q_heads * hd);
    int kv_stride = fused ? q_stride : (n->kv_heads * hd);
    float sc = 1.0f / sqrtf((float)hd);
    dim3 grid_attn(B_run * n->q_heads, act_clen);

    if (pk->kv_quant == TKM_KV_INT8 && (hd == 64 || hd == 128) && pk->d_k_pool_q8[slot]) {
        int wr_blks = (B_run * act_clen * n->kv_heads + 7) / 8;
        if (hd == 64) {
            k_paged_kv_write_q8<64><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot],
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq, n->kv_heads, kv_stride);
            k_gqa_paged_attn_fwd_q8<64, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
        } else {
            k_paged_kv_write_q8<128><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot],
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq, n->kv_heads, kv_stride);
            k_gqa_paged_attn_fwd_q8<128, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
        }
    } else {
        int tot_h2 = B_run * act_clen * n->kv_heads * (hd / 2);
        k_paged_kv_write_h<<<(tot_h2 + 255) / 256, 256, 0, rt->stream>>>(
            K_p, V_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot],
            pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
            B_run, act_clen, seq_cap, pk->max_blocks_per_seq, n->kv_heads, hd, kv_stride);
        if (hd == 64) {
            k_gqa_paged_attn_fwd_h<64, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
        } else if (hd == 128) {
            k_gqa_paged_attn_fwd_h<128, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
        } else {
            k_gqa_paged_attn_generic_h<<<grid_attn, 32, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, hd, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
        }
    }
}

static void exec_paged_sub_graph(TkmRuntime *rt, const TkmGraph *sg, uint8_t *arena,
                                 const CUfunction *fwd_funcs,
                                 int B_run, int act_clen, int seq_cap,
                                 int is_prefill, int need_logits) {
    TkmPagedKv *pk = &rt->paged;
    pk->paged_pos_active = 1;

    int executed_grp[TKM_MAX_GROUPS] = {0};
    for (int i = 1; i <= pk->logits_nid; i++) {
        const TkmNode *n = &sg->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (sg->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                launch_sub_plasma_sig(rt, sg, arena, fwd_funcs[gid], &sg->groups[gid].fwd_sig);
            }
            continue;
        }

        void *in_ptr  = arena + sg->nodes[n->in0].out_offset;
        void *out_ptr = arena + n->out_offset;
        int rows = is_prefill ? act_clen : B_run;

        switch (n->op) {
            case OP_EMBEDDING: {
                const NodeGpuState *st = &rt->nstate[i];
                int emb_rows = is_prefill ? seq_cap : B_run;
                int C2 = n->C / 2;
                int total = emb_rows * C2;
                if (st->quant_type == TKM_QUANT_W4A16) {
                    k_embedding_w4_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        pk->d_tok_in_i32, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                        (__half2*)out_ptr, emb_rows, C2, n->vocab_size, st->quant_group_size);
                } else if (st->quant_type == TKM_QUANT_W8A16) {
                    k_embedding_w8_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        pk->d_tok_in_i32, st->d_W_q8, st->d_W_qscales,
                        (__half2*)out_ptr, emb_rows, C2, n->vocab_size, st->quant_group_size);
                } else {
                    k_embedding_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        pk->d_tok_in_i32, (const __half2*)st->d_W_h,
                        (__half2*)out_ptr, emb_rows, C2, n->vocab_size);
                }
                break;
            }
            case OP_POS_EMBED_2D: {
                const NodeGpuState *st = &rt->nstate[i];
                int p_rows = is_prefill ? seq_cap : B_run;
                int C2 = n->C / 2, total = p_rows * C2, G = (n->k > 0) ? n->k : 1;
                k_pos_embed_1d_fwd_h2<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half2*)in_ptr, st->d_W_h, (__half2*)out_ptr,
                    pk->d_rope_pos, is_prefill ? 1 : B_run, seq_cap, G, C2);
                break;
            }
            case OP_MOE_FFN: {
                exec_moe_fwd_ex(rt, i, n, rows, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                if (is_prefill && i == pk->logits_nid && n->op == OP_FC) {
                    if (need_logits) {
                        int K_in = rt->nstate[i].in_dim;
                        const __half *row_in = ((const __half*)in_ptr) + (size_t)(act_clen - 1) * (size_t)K_in;
                        exec_fc_or_quant_lora_fwd(rt, i, n, 1, row_in, out_ptr);
                    }
                    break;
                }
                exec_fc_or_quant_lora_fwd(rt, i, n, rows, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                exec_conv1d_fwd(rt, i, n, B_run, act_clen, seq_cap, NULL, pk->d_seq_ids,
                                n->causal ? 1 : 0, 0, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                exec_cross_attn_fwd(rt, i, n, B_run, seq_cap, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                exec_gdn_fwd(rt, i, n, B_run, act_clen, seq_cap, NULL, pk->d_seq_ids,
                             1, 0, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GQA_ATTN: {
                int hd = n->head_dim;
                int fused = (n->in1 < 0);
                const __half *Q_p = (const __half*)in_ptr;
                const __half *K_p = fused ? (Q_p + n->q_heads * hd) : (const __half*)(arena + sg->nodes[n->in1].out_offset);
                const __half *V_p = fused ? (Q_p + (n->q_heads + n->kv_heads) * hd) : (const __half*)(arena + sg->nodes[n->in2].out_offset);
                int slot = pk->node_to_kv_slot[i];
                launch_gqa_paged_step(rt, n, slot, B_run, act_clen, seq_cap, Q_p, K_p, V_p, (__half*)out_ptr);
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, (size_t)rows * (size_t)n->C * sizeof(__half), cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C);
                break;
            }
            default: break;
        }
    }

    pk->paged_pos_active = 0;
}

int tkm_runtime_enable_paged_kv(TkmRuntime *rt, const TkmPagedKvCfg *cfg) {
    if (!rt) return 0;
    TkmPagedKvCfg c = cfg ? *cfg : tkm_paged_kv_cfg_default();
    if (c.block_size <= 0) c.block_size = TKM_PAGED_BLOCK_SIZE;
    if (c.block_size != TKM_PAGED_BLOCK_SIZE) return 0;
    if (c.num_blocks < 4 || c.max_sequences < 1 || c.max_sequences > TKM_MAX_PAGED_SEQS || c.max_seq_len < 16) return 0;
    if (c.kv_quant != TKM_KV_FP16 && c.kv_quant != TKM_KV_INT8) return 0;

    const TkmGraph *g = &rt->graph;
    if (graph_first_embedding_vocab(g) <= 0) return 0;

    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int logits_nid = last_id;
    if (g->nodes[last_id].op == OP_SOFTMAX_CE ||
        g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
        g->nodes[last_id].op == OP_SOFTMAX_MSE) {
        logits_nid = g->nodes[last_id].in0;
    }
    if (logits_nid <= 0 || g->nodes[logits_nid].out_buf_id < 0) return 0;

    free_paged_kv(rt);
    TkmPagedKv *pk = &rt->paged;
    for (int i = 0; i < TKM_MAX_NODES; i++) pk->node_to_kv_slot[i] = -1;

    int num_kv = 0, has_rec = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->op == OP_GQA_ATTN) {
            if (num_kv >= TKM_MAX_KV_LAYERS) return 0;
            pk->node_to_kv_slot[i]      = num_kv;
            pk->kv_layer_heads[num_kv]  = n->kv_heads;
            pk->kv_layer_hd[num_kv]     = n->head_dim;
            num_kv++;
        } else if (n->op == OP_GATED_DELTANET || (n->op == OP_CONV1D && n->causal)) {
            has_rec = 1;
        }
    }
    if (num_kv == 0 && !has_rec) return 0;

    if (c.kv_quant == TKM_KV_INT8) {
        for (int l = 0; l < num_kv; l++) {
            int hd = pk->kv_layer_hd[l];
            if (hd != 64 && hd != 128) {
                fprintf(stderr, "[tkm] Paged-KV INT8 supports head_dim 64/128 only (layer %d has head_dim=%d); falling back to FP16 KV pool.\n", l, hd);
                c.kv_quant = TKM_KV_FP16;
                break;
            }
        }
    }

    pk->num_blocks            = c.num_blocks;
    pk->block_size            = TKM_PAGED_BLOCK_SIZE;
    pk->max_sequences         = c.max_sequences;
    pk->max_seq_len           = c.max_seq_len;
    pk->max_blocks_per_seq    = (c.max_seq_len + TKM_PAGED_BLOCK_SIZE - 1) / TKM_PAGED_BLOCK_SIZE;
    pk->enable_prefix_caching = c.enable_prefix_caching ? 1 : 0;
    pk->has_recurrent_nodes   = has_rec;
    pk->kv_quant              = c.kv_quant;
    pk->logits_nid            = logits_nid;
    pk->num_kv_layers         = num_kv;

    int g_seq = g->nodes[0].H * g->nodes[0].W;
    pk->prefill_chunk_cap = (g_seq > 16) ? (g_seq < 64 ? g_seq : 64) : 32;

    /* Ensure shared W4/W8 dequant & LoRA scratch cover max(max_sequences, prefill_chunk_cap) */
    int max_p_rows = (pk->max_sequences > pk->prefill_chunk_cap) ? pk->max_sequences : pk->prefill_chunk_cap;
    size_t req_w4_ws = 0, req_lora_ws = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *cn = &g->nodes[i];
        if (cn->dead || cn->in0 < 0) continue;
        int in_c = g->nodes[cn->in0].C;
        if ((cn->op == OP_FC || cn->op == OP_FC_TWIN_FUSED || cn->op == OP_FC_QKV_FUSED) &&
            (rt->nstate[i].quant_type == TKM_QUANT_W8A16 || (rt->nstate[i].quant_type == TKM_QUANT_W4A16 && max_p_rows > 256))) {
            size_t tn = ((size_t)rt->nstate[i].out_dim > TKM_DEQUANT_N_TILE) ? TKM_DEQUANT_N_TILE : (size_t)rt->nstate[i].out_dim;
            if ((size_t)in_c * tn > req_w4_ws) req_w4_ws = (size_t)in_c * tn;
        }
        if (rt->nstate[i].lora_r > 0) {
            size_t lsz = (size_t)max_p_rows * (size_t)rt->nstate[i].lora_r;
            if (lsz > req_lora_ws) req_lora_ws = lsz;
        }
    }
    if (req_w4_ws > rt->w4_dequant_ws_elems) {
        if (rt->d_w4_dequant_ws) cudaFree(rt->d_w4_dequant_ws);
        rt->w4_dequant_ws_elems = req_w4_ws;
        CUDA_CHECK(cudaMalloc(&rt->d_w4_dequant_ws, req_w4_ws * sizeof(__half)));
        CUDA_CHECK(cudaMemset(rt->d_w4_dequant_ws, 0, req_w4_ws * sizeof(__half)));
    }
    if (req_lora_ws > rt->lora_tmp_ws_elems) {
        if (rt->d_lora_tmp_ws) cudaFree(rt->d_lora_tmp_ws);
        rt->lora_tmp_ws_elems = req_lora_ws;
        CUDA_CHECK(cudaMalloc(&rt->d_lora_tmp_ws, req_lora_ws * sizeof(__half)));
        CUDA_CHECK(cudaMemset(rt->d_lora_tmp_ws, 0, req_lora_ws * sizeof(__half)));
    }

    for (int l = 0; l < num_kv; l++) {
        size_t tot_heads = (size_t)pk->num_blocks * (size_t)TKM_PAGED_BLOCK_SIZE * (size_t)pk->kv_layer_heads[l];
        size_t tot_elems = tot_heads * (size_t)pk->kv_layer_hd[l];
        if (pk->kv_quant == TKM_KV_INT8) {
            CUDA_CHECK(cudaMalloc(&pk->d_k_pool_q8[l], tot_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&pk->d_v_pool_q8[l], tot_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&pk->d_k_pool_sc[l], tot_heads * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&pk->d_v_pool_sc[l], tot_heads * sizeof(__half)));
            CUDA_CHECK(cudaMemset(pk->d_k_pool_q8[l], 0, tot_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMemset(pk->d_v_pool_q8[l], 0, tot_elems * sizeof(int8_t)));
            CUDA_CHECK(cudaMemset(pk->d_k_pool_sc[l], 0, tot_heads * sizeof(__half)));
            CUDA_CHECK(cudaMemset(pk->d_v_pool_sc[l], 0, tot_heads * sizeof(__half)));
        } else {
            CUDA_CHECK(cudaMalloc(&pk->d_k_pool_h[l], tot_elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&pk->d_v_pool_h[l], tot_elems * sizeof(__half)));
            CUDA_CHECK(cudaMemset(pk->d_k_pool_h[l], 0, tot_elems * sizeof(__half)));
            CUDA_CHECK(cudaMemset(pk->d_v_pool_h[l], 0, tot_elems * sizeof(__half)));
        }
    }

    size_t nb = (size_t)pk->num_blocks;
    size_t bt_elems = (size_t)pk->max_sequences * (size_t)pk->max_blocks_per_seq;
    pk->h_block_ref_cnt = (int32_t*)calloc(nb, sizeof(int32_t));
    pk->h_block_cached  = (uint8_t*)calloc(nb, sizeof(uint8_t));
    pk->h_block_parent  = (int32_t*)malloc(nb * sizeof(int32_t));
    pk->h_block_hash    = (uint64_t*)calloc(nb, sizeof(uint64_t));
    pk->h_block_lru     = (uint64_t*)calloc(nb, sizeof(uint64_t));
    pk->h_block_tokens  = (int32_t*)calloc(nb * TKM_PAGED_BLOCK_SIZE, sizeof(int32_t));
    pk->h_block_table   = (int32_t*)malloc(bt_elems * sizeof(int32_t));
    if (!pk->h_block_ref_cnt || !pk->h_block_cached || !pk->h_block_parent ||
        !pk->h_block_hash || !pk->h_block_lru || !pk->h_block_tokens || !pk->h_block_table) {
        free_paged_kv(rt);
        return 0;
    }
    for (size_t p = 0; p < nb; p++) pk->h_block_parent[p] = -2;
    for (size_t i = 0; i < bt_elems; i++) pk->h_block_table[i] = -1;
    for (int s = 0; s < TKM_MAX_PAGED_SEQS; s++) pk->seq_last_seed[s] = UINT64_MAX;

    CUDA_CHECK(cudaMalloc(&pk->d_block_table, bt_elems * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(pk->d_block_table, pk->h_block_table, bt_elems * sizeof(int32_t), cudaMemcpyHostToDevice));

    init_sub_graph_for_batch_seq(g, &pk->prefill_graph, logits_nid, 1, pk->prefill_chunk_cap);
    char *pf_src = tkm_codegen_cuda_string(&pk->prefill_graph);
    compile_nvrtc_module_src(rt, pf_src, "tkm_paged_prefill.cu", &pk->prefill_mod);
    free(pf_src);
    for (int gid = 0; gid < pk->prefill_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&pk->prefill_fwd_funcs[gid], pk->prefill_mod,
                                     pk->prefill_graph.groups[gid].fwd_sig.func_name));
    }
    size_t pf_sz = pk->prefill_graph.total_arena_bytes > 0 ? pk->prefill_graph.total_arena_bytes : 256;
    CUDA_CHECK(cudaMalloc(&pk->d_prefill_arena, pf_sz));
    CUDA_CHECK(cudaMemset(pk->d_prefill_arena, 0, pf_sz));

    init_sub_graph_for_batch_seq(g, &pk->batch_graph, logits_nid, pk->max_sequences, 1);
    char *bt_src = tkm_codegen_cuda_string(&pk->batch_graph);
    compile_nvrtc_module_src(rt, bt_src, "tkm_paged_batch.cu", &pk->batch_mod);
    free(bt_src);
    for (int gid = 0; gid < pk->batch_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&pk->batch_fwd_funcs[gid], pk->batch_mod,
                                     pk->batch_graph.groups[gid].fwd_sig.func_name));
    }
    size_t ba_sz = pk->batch_graph.total_arena_bytes > 0 ? pk->batch_graph.total_arena_bytes : 256;
    CUDA_CHECK(cudaMalloc(&pk->d_batch_arena, ba_sz));
    CUDA_CHECK(cudaMemset(pk->d_batch_arena, 0, ba_sz));

    int out_c = g->nodes[logits_nid].C;
    pk->mask_words = (out_c + 31) / 32;
    CUDA_CHECK(cudaMalloc(&pk->d_rope_pos,      (size_t)(1 + pk->max_sequences) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_seq_ids,       (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_base_pos,      (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_hist_lens,     (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_tok_in_i32,    (size_t)max_p_rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_logits_f32,    (size_t)pk->max_sequences * (size_t)out_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&pk->d_sample_ws_f32, (size_t)pk->max_sequences * (size_t)out_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&pk->d_sample_cfgs,   (size_t)pk->max_sequences * sizeof(TkmSampleCfg)));
    CUDA_CHECK(cudaMalloc(&pk->d_rng_states,    (size_t)pk->max_sequences * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_history,       (size_t)pk->max_sequences * (size_t)pk->max_seq_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_sampled_tok,   (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_bitmasks,      (size_t)pk->max_sequences * (size_t)pk->mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&pk->d_mask_active,   (size_t)pk->max_sequences * sizeof(int32_t)));

    CUDA_CHECK(cudaMemset(pk->d_rope_pos,      0, (size_t)(1 + pk->max_sequences) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_seq_ids,       0, (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_base_pos,      0, (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_hist_lens,     0, (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_tok_in_i32,    0, (size_t)max_p_rows * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_logits_f32,    0, (size_t)pk->max_sequences * (size_t)out_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(pk->d_sample_ws_f32, 0, (size_t)pk->max_sequences * (size_t)out_c * sizeof(float)));
    CUDA_CHECK(cudaMemset(pk->d_sample_cfgs,   0, (size_t)pk->max_sequences * sizeof(TkmSampleCfg)));
    CUDA_CHECK(cudaMemset(pk->d_history,       0, (size_t)pk->max_sequences * (size_t)pk->max_seq_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_sampled_tok,   0, (size_t)pk->max_sequences * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(pk->d_bitmasks,      0, (size_t)pk->max_sequences * (size_t)pk->mask_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(pk->d_mask_active,   0, (size_t)pk->max_sequences * sizeof(int32_t)));
    {
        uint64_t h_rng[TKM_MAX_PAGED_SEQS];
        for (int s = 0; s < pk->max_sequences; s++) {
            h_rng[s] = 42ULL + (uint64_t)s * 0x9E3779B97F4A7C15ULL;
        }
        CUDA_CHECK(cudaMemcpy(pk->d_rng_states, h_rng, (size_t)pk->max_sequences * sizeof(uint64_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    pk->enabled = 1;
    return 1;
}

static void paged_clear_seq_recurrent_state(TkmRuntime *rt, int seq_id) {
    for (int i = 1; i <= rt->paged.logits_nid; i++) {
        const TkmNode *n = &rt->graph.nodes[i];
        if (n->dead) continue;
        NodeGpuState *st = &rt->nstate[i];
        if (n->op == OP_GATED_DELTANET && st->d_gdn_state && seq_id < st->gdn_state_slots) {
            size_t se = (size_t)n->q_heads * (size_t)n->head_dim * (size_t)n->head_dim;
            CUDA_CHECK(cudaMemsetAsync(st->d_gdn_state + (size_t)seq_id * se, 0, se * sizeof(float), rt->stream));
        } else if (n->op == OP_CONV1D && n->causal && st->d_conv1d_state && n->k > 1) {
            int in_c = rt->graph.nodes[n->in0].C;
            size_t ce = (size_t)(n->k - 1) * (size_t)in_c;
            CUDA_CHECK(cudaMemsetAsync(st->d_conv1d_state + (size_t)seq_id * ce, 0, ce * sizeof(__half), rt->stream));
        }
    }
}

int tkm_runtime_paged_alloc_seq(TkmRuntime *rt) {
    if (!rt || !rt->paged.enabled) return -1;
    TkmPagedKv *pk = &rt->paged;
    for (int s = 0; s < pk->max_sequences; s++) {
        if (!pk->seq_active[s]) {
            pk->seq_active[s]    = 1;
            pk->seq_len[s]       = 0;
            pk->seq_last_seed[s] = UINT64_MAX;
            int32_t *bt = pk->h_block_table + (size_t)s * (size_t)pk->max_blocks_per_seq;
            for (int b = 0; b < pk->max_blocks_per_seq; b++) bt[b] = -1;
            CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table + (size_t)s * (size_t)pk->max_blocks_per_seq,
                                       bt, (size_t)pk->max_blocks_per_seq * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, rt->stream));
            if (pk->has_recurrent_nodes) paged_clear_seq_recurrent_state(rt, s);
            return s;
        }
    }
    return -1;
}

int tkm_runtime_paged_fork_seq(TkmRuntime *rt, int src_seq_id) {
    if (!rt || !rt->paged.enabled) return -1;
    TkmPagedKv *pk = &rt->paged;
    if (src_seq_id < 0 || src_seq_id >= pk->max_sequences || !pk->seq_active[src_seq_id]) return -1;
    int dst = -1;
    for (int s = 0; s < pk->max_sequences; s++) {
        if (!pk->seq_active[s]) { dst = s; break; }
    }
    if (dst < 0) return -1;

    pk->seq_active[dst]    = 1;
    pk->seq_len[dst]       = pk->seq_len[src_seq_id];
    pk->seq_last_seed[dst] = UINT64_MAX;
    const int32_t *src_bt  = pk->h_block_table + (size_t)src_seq_id * (size_t)pk->max_blocks_per_seq;
    int32_t *dst_bt        = pk->h_block_table + (size_t)dst        * (size_t)pk->max_blocks_per_seq;
    int n_blks = (pk->seq_len[src_seq_id] + TKM_PAGED_BLOCK_SIZE - 1) / TKM_PAGED_BLOCK_SIZE;
    for (int b = 0; b < pk->max_blocks_per_seq; b++) {
        if (b < n_blks && src_bt[b] >= 0) {
            dst_bt[b] = src_bt[b];
            pk->h_block_ref_cnt[src_bt[b]]++;
        } else {
            dst_bt[b] = -1;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table + (size_t)dst * (size_t)pk->max_blocks_per_seq,
                               dst_bt, (size_t)pk->max_blocks_per_seq * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    if (pk->seq_len[src_seq_id] > 0) {
        CUDA_CHECK(cudaMemcpyAsync(pk->d_history + (size_t)dst * (size_t)pk->max_seq_len,
                                   pk->d_history + (size_t)src_seq_id * (size_t)pk->max_seq_len,
                                   (size_t)pk->seq_len[src_seq_id] * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, rt->stream));
    }
    if (pk->has_recurrent_nodes) {
        for (int i = 1; i <= pk->logits_nid; i++) {
            const TkmNode *n = &rt->graph.nodes[i];
            if (n->dead) continue;
            NodeGpuState *st = &rt->nstate[i];
            if (n->op == OP_GATED_DELTANET && st->d_gdn_state && dst < st->gdn_state_slots) {
                size_t se = (size_t)n->q_heads * (size_t)n->head_dim * (size_t)n->head_dim;
                CUDA_CHECK(cudaMemcpyAsync(st->d_gdn_state + (size_t)dst * se,
                                           st->d_gdn_state + (size_t)src_seq_id * se,
                                           se * sizeof(float), cudaMemcpyDeviceToDevice, rt->stream));
            } else if (n->op == OP_CONV1D && n->causal && st->d_conv1d_state && n->k > 1) {
                int in_c = rt->graph.nodes[n->in0].C;
                size_t ce = (size_t)(n->k - 1) * (size_t)in_c;
                CUDA_CHECK(cudaMemcpyAsync(st->d_conv1d_state + (size_t)dst * ce,
                                           st->d_conv1d_state + (size_t)src_seq_id * ce,
                                           ce * sizeof(__half), cudaMemcpyDeviceToDevice, rt->stream));
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return dst;
}

void tkm_runtime_paged_free_seq(TkmRuntime *rt, int seq_id) {
    if (!rt || !rt->paged.enabled) return;
    TkmPagedKv *pk = &rt->paged;
    if (seq_id < 0 || seq_id >= pk->max_sequences || !pk->seq_active[seq_id]) return;
    int32_t *bt = pk->h_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq;
    int n_blks = (pk->seq_len[seq_id] + TKM_PAGED_BLOCK_SIZE - 1) / TKM_PAGED_BLOCK_SIZE;
    for (int b = 0; b < n_blks; b++) {
        int pb = bt[b];
        if (pb >= 0 && pb < pk->num_blocks && pk->h_block_ref_cnt[pb] > 0) {
            pk->h_block_ref_cnt[pb]--;
        }
        bt[b] = -1;
    }
    pk->seq_active[seq_id] = 0;
    pk->seq_len[seq_id]    = 0;
}

void tkm_runtime_paged_reset_all(TkmRuntime *rt) {
    if (!rt || !rt->paged.enabled) return;
    TkmPagedKv *pk = &rt->paged;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    for (int s = 0; s < pk->max_sequences; s++) {
        pk->seq_active[s]    = 0;
        pk->seq_len[s]       = 0;
        pk->seq_last_seed[s] = UINT64_MAX;
    }
    for (int p = 0; p < pk->num_blocks; p++) {
        pk->h_block_ref_cnt[p] = 0;
        pk->h_block_cached[p]  = 0;
        pk->h_block_parent[p]  = -2;
        pk->h_block_hash[p]    = 0;
        pk->h_block_lru[p]     = 0;
    }
    size_t bt_elems = (size_t)pk->max_sequences * (size_t)pk->max_blocks_per_seq;
    for (size_t i = 0; i < bt_elems; i++) pk->h_block_table[i] = -1;
    CUDA_CHECK(cudaMemcpy(pk->d_block_table, pk->h_block_table, bt_elems * sizeof(int32_t), cudaMemcpyHostToDevice));
    pk->prefix_cache_hits = 0;
    pk->cow_copies        = 0;
    pk->lru_clock         = 0;
}

int tkm_runtime_paged_seq_len(const TkmRuntime *rt, int seq_id) {
    if (!rt || !rt->paged.enabled) return 0;
    if (seq_id < 0 || seq_id >= rt->paged.max_sequences || !rt->paged.seq_active[seq_id]) return 0;
    return rt->paged.seq_len[seq_id];
}

int tkm_runtime_paged_get_stats(const TkmRuntime *rt, TkmPagedKvStats *out_stats) {
    if (!rt || !rt->paged.enabled || !out_stats) return 0;
    const TkmPagedKv *pk = &rt->paged;
    int used = 0, act = 0;
    for (int p = 0; p < pk->num_blocks; p++) {
        if (pk->h_block_ref_cnt[p] > 0) used++;
    }
    for (int s = 0; s < pk->max_sequences; s++) {
        if (pk->seq_active[s]) act++;
    }
    out_stats->num_blocks_total  = pk->num_blocks;
    out_stats->num_blocks_used   = used;
    out_stats->num_blocks_free   = pk->num_blocks - used;
    out_stats->active_sequences  = act;
    out_stats->prefix_cache_hits = pk->prefix_cache_hits;
    out_stats->cow_copies        = pk->cow_copies;
    return 1;
}

static void paged_try_register_cached_block(TkmPagedKv *pk, int blk, int parent_blk, const int32_t *toks16) {
    if (!pk->enable_prefix_caching || pk->has_recurrent_nodes || blk < 0) return;
    uint64_t ph = (parent_blk >= 0) ? pk->h_block_hash[parent_blk] : 0ULL;
    uint64_t h  = paged_hash_block16(ph, toks16);
    for (int p = 0; p < pk->num_blocks; p++) {
        if (pk->h_block_cached[p] && pk->h_block_parent[p] == parent_blk && pk->h_block_hash[p] == h &&
            memcmp(pk->h_block_tokens + (size_t)p * TKM_PAGED_BLOCK_SIZE, toks16, TKM_PAGED_BLOCK_SIZE * sizeof(int32_t)) == 0) {
            return; /* Identical cached page already exists */
        }
    }
    pk->h_block_cached[blk] = 1;
    pk->h_block_parent[blk] = parent_blk;
    pk->h_block_hash[blk]   = h;
    pk->h_block_lru[blk]    = ++pk->lru_clock;
    memcpy(pk->h_block_tokens + (size_t)blk * TKM_PAGED_BLOCK_SIZE, toks16, TKM_PAGED_BLOCK_SIZE * sizeof(int32_t));
}

int tkm_runtime_paged_prefill_seq(
    TkmRuntime    *rt,
    int            seq_id,
    const int32_t *h_tokens,
    int            prompt_len,
    int           *out_cached_tokens,
    float         *h_last_logits,
    size_t         logits_capacity) {
    if (out_cached_tokens) *out_cached_tokens = 0;
    if (!rt || !rt->paged.enabled || !h_tokens || prompt_len <= 0) return 0;
    TkmPagedKv *pk = &rt->paged;
    if (seq_id < 0 || seq_id >= pk->max_sequences || !pk->seq_active[seq_id]) return 0;
    int start_len = pk->seq_len[seq_id];
    if (start_len + prompt_len > pk->max_seq_len) return 0;

    int out_c = rt->graph.nodes[pk->logits_nid].C;
    if (h_last_logits && logits_capacity < (size_t)out_c) return 0;

    int32_t *bt = pk->h_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq;
    int matched = 0;

    /* Zero-Copy CoW Prefix Cache Lookup on fresh sequences */
    if (start_len == 0 && pk->enable_prefix_caching && !pk->has_recurrent_nodes && !rt->cross_ctx_active) {
        int parent_blk = -1;
        uint64_t prev_hash = 0ULL;
        int max_match_toks = h_last_logits ? (prompt_len - 1) : prompt_len;
        for (int b_idx = 0; (b_idx + 1) * TKM_PAGED_BLOCK_SIZE <= max_match_toks; b_idx++) {
            const int32_t *t16 = h_tokens + (size_t)b_idx * TKM_PAGED_BLOCK_SIZE;
            uint64_t h = paged_hash_block16(prev_hash, t16);
            int hit_p = -1;
            for (int p = 0; p < pk->num_blocks; p++) {
                if (pk->h_block_cached[p] && pk->h_block_parent[p] == parent_blk && pk->h_block_hash[p] == h &&
                    memcmp(pk->h_block_tokens + (size_t)p * TKM_PAGED_BLOCK_SIZE, t16, TKM_PAGED_BLOCK_SIZE * sizeof(int32_t)) == 0) {
                    hit_p = p;
                    break;
                }
            }
            if (hit_p < 0) break;
            bt[b_idx] = hit_p;
            pk->h_block_ref_cnt[hit_p]++;
            pk->h_block_lru[hit_p] = ++pk->lru_clock;
            parent_blk = hit_p;
            prev_hash  = h;
            matched   += TKM_PAGED_BLOCK_SIZE;
        }
        if (matched > 0) {
            CUDA_CHECK(cudaMemcpyAsync(pk->d_history + (size_t)seq_id * (size_t)pk->max_seq_len,
                                       h_tokens, (size_t)matched * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, rt->stream));
            pk->seq_len[seq_id]    = matched;
            pk->prefix_cache_hits += (size_t)matched;
            if (out_cached_tokens) *out_cached_tokens = matched;
        }
    }

    int rem_len = prompt_len - matched;
    if (rem_len <= 0) {
        CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq,
                                   bt, (size_t)pk->max_blocks_per_seq * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        return 1;
    }
    if (!paged_prepare_write_range(rt, seq_id, pk->seq_len[seq_id], rem_len)) return 0;

    CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq,
                               bt, (size_t)pk->max_blocks_per_seq * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_history + (size_t)seq_id * (size_t)pk->max_seq_len + (size_t)pk->seq_len[seq_id],
                               h_tokens + matched, (size_t)rem_len * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));

    int32_t sid32 = (int32_t)seq_id;
    CUDA_CHECK(cudaMemcpyAsync(pk->d_seq_ids, &sid32, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));

    int S_cap = pk->prefill_chunk_cap;
    int last_clen = 1;
    for (int off = 0; off < rem_len; off += S_cap) {
        int clen = (rem_len - off < S_cap) ? (rem_len - off) : S_cap;
        last_clen = clen;
        int is_last = (off + clen >= rem_len) ? 1 : 0;
        int32_t bpos = (int32_t)pk->seq_len[seq_id];
        CUDA_CHECK(cudaMemcpyAsync(pk->d_rope_pos, &bpos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(pk->d_base_pos, &bpos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(pk->d_tok_in_i32, 0, (size_t)S_cap * sizeof(int32_t), rt->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(pk->d_tok_in_i32, h_tokens + matched + off,
                                   (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        exec_paged_sub_graph(rt, &pk->prefill_graph, pk->d_prefill_arena, pk->prefill_fwd_funcs,
                             1, clen, S_cap, 1, (is_last && h_last_logits != NULL) ? 1 : 0);
        pk->seq_len[seq_id] += clen;
    }

    /* Register newly completed 16-token blocks in CoW prefix cache when start_len == 0 */
    if (start_len == 0 && pk->enable_prefix_caching && !pk->has_recurrent_nodes && !rt->cross_ctx_active) {
        int full_blks = pk->seq_len[seq_id] / TKM_PAGED_BLOCK_SIZE;
        for (int b_idx = matched / TKM_PAGED_BLOCK_SIZE; b_idx < full_blks; b_idx++) {
            int parent_blk = (b_idx > 0) ? bt[b_idx - 1] : -1;
            paged_try_register_cached_block(pk, bt[b_idx], parent_blk, h_tokens + (size_t)b_idx * TKM_PAGED_BLOCK_SIZE);
        }
    }

    if (h_last_logits) {
        const TkmNode *ln = &pk->prefill_graph.nodes[pk->logits_nid];
        const __half *out_h = (const __half*)(pk->d_prefill_arena + ln->out_offset);
        if (ln->op == OP_FC) {
            k_f16_to_f32<<<(out_c + 255) / 256, 256, 0, rt->stream>>>(out_h, pk->d_logits_f32, out_c);
        } else {
            k_extract_last_token_f32<<<(out_c + 255) / 256, 256, 0, rt->stream>>>(
                out_h, pk->d_logits_f32, 1, S_cap, last_clen - 1, out_c);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_last_logits, pk->d_logits_f32,
                                   (size_t)out_c * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

static int paged_exec_decode_batch_internal(
    TkmRuntime    *rt,
    const int     *h_seq_ids,
    const int32_t *h_step_tokens,
    int            batch_count) {
    if (!rt || !rt->paged.enabled || !h_seq_ids || !h_step_tokens || batch_count <= 0) return 0;
    TkmPagedKv *pk = &rt->paged;
    if (batch_count > pk->max_sequences) return 0;

    uint8_t seen_seq[TKM_MAX_PAGED_SEQS] = {0};
    int32_t h_sids[TKM_MAX_PAGED_SEQS] = {0};
    int32_t h_bpos[TKM_MAX_PAGED_SEQS] = {0};
    int32_t h_hlen[TKM_MAX_PAGED_SEQS] = {0};
    int32_t h_rope[1 + TKM_MAX_PAGED_SEQS] = {0};
    h_rope[0] = -1;

    int32_t prep_slot[TKM_MAX_PAGED_SEQS];
    int32_t prep_prev_blk[TKM_MAX_PAGED_SEQS];
    for (int b = 0; b < batch_count; b++) {
        int sid = h_seq_ids[b];
        if (sid < 0 || sid >= pk->max_sequences || !pk->seq_active[sid] || seen_seq[sid]) return 0;
        if (pk->seq_len[sid] >= pk->max_seq_len) return 0;
        seen_seq[sid] = 1;
        h_sids[b]     = (int32_t)sid;
        h_bpos[b]     = pk->seq_len[sid];
        h_hlen[b]     = pk->seq_len[sid] + 1;
        h_rope[1 + b] = pk->seq_len[sid];
        prep_slot[b]  = pk->seq_len[sid] >> 4;
        prep_prev_blk[b] = pk->h_block_table[(size_t)sid * (size_t)pk->max_blocks_per_seq + (size_t)prep_slot[b]];
    }
    uint8_t prep_cow_pinned[TKM_MAX_PAGED_SEQS] = {0};
    for (int b = 0; b < batch_count; b++) {
        int sid = h_seq_ids[b];
        if (!paged_prepare_write_range(rt, sid, pk->seq_len[sid], 1)) {
            for (int j = b - 1; j >= 0; j--) {
                int jsid = h_seq_ids[j];
                int32_t *jbt = pk->h_block_table + (size_t)jsid * (size_t)pk->max_blocks_per_seq;
                int slot = prep_slot[j];
                int32_t prev = prep_prev_blk[j];
                int32_t cur  = jbt[slot];
                if (cur != prev) {
                    if (cur >= 0 && pk->h_block_ref_cnt[cur] > 0) pk->h_block_ref_cnt[cur]--;
                    jbt[slot] = prev;
                    if (prev >= 0) {
                        if (!prep_cow_pinned[j]) pk->h_block_ref_cnt[prev]++;
                        if (pk->cow_copies > 0) pk->cow_copies--;
                    }
                }
            }
            return 0;
        }
        int32_t cur_after = pk->h_block_table[(size_t)sid * (size_t)pk->max_blocks_per_seq + (size_t)prep_slot[b]];
        if (prep_prev_blk[b] >= 0 && cur_after != prep_prev_blk[b]) {
            /* Keep CoW old block pinned until all sequences in batch succeed so LRU cannot evict it */
            pk->h_block_ref_cnt[prep_prev_blk[b]]++;
            prep_cow_pinned[b] = 1;
        }
    }
    for (int b = 0; b < batch_count; b++) {
        if (prep_cow_pinned[b] && pk->h_block_ref_cnt[prep_prev_blk[b]] > 0) {
            pk->h_block_ref_cnt[prep_prev_blk[b]]--;
        }
    }

    size_t bt_elems = (size_t)pk->max_sequences * (size_t)pk->max_blocks_per_seq;
    CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table, pk->h_block_table, bt_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_seq_ids,     h_sids, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_base_pos,    h_bpos, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_hist_lens,   h_hlen, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_rope_pos,    h_rope, (size_t)(1 + pk->max_sequences) * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (batch_count < pk->max_sequences) {
        CUDA_CHECK(cudaMemsetAsync(pk->d_tok_in_i32, 0, (size_t)pk->max_sequences * sizeof(int32_t), rt->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(pk->d_tok_in_i32,  h_step_tokens, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));

    k_paged_record_history<<<(batch_count + 255) / 256, 256, 0, rt->stream>>>(
        pk->d_seq_ids, pk->d_base_pos, pk->d_tok_in_i32, pk->d_history, batch_count, 1, 1, pk->max_seq_len);

    exec_paged_sub_graph(rt, &pk->batch_graph, pk->d_batch_arena, pk->batch_fwd_funcs,
                         batch_count, 1, 1, 0, 1);

    int out_c = pk->batch_graph.nodes[pk->logits_nid].C;
    int out_elems = batch_count * out_c;
    k_f16_to_f32<<<(out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(pk->d_batch_arena + pk->batch_graph.nodes[pk->logits_nid].out_offset),
        pk->d_logits_f32, out_elems);

    for (int b = 0; b < batch_count; b++) {
        pk->seq_len[h_seq_ids[b]]++;
    }
    return 1;
}

int tkm_runtime_paged_decode_batch(
    TkmRuntime    *rt,
    const int     *h_seq_ids,
    const int32_t *h_step_tokens,
    int            batch_count,
    float         *h_out_logits,
    size_t         logits_capacity) {
    if (!rt || !rt->paged.enabled || !h_out_logits || batch_count <= 0) return 0;
    int out_c = rt->paged.batch_graph.nodes[rt->paged.logits_nid].C;
    size_t out_elems = (size_t)batch_count * (size_t)out_c;
    if (logits_capacity < out_elems) return 0;
    if (!paged_exec_decode_batch_internal(rt, h_seq_ids, h_step_tokens, batch_count)) return 0;
    CUDA_CHECK(cudaMemcpyAsync(h_out_logits, rt->paged.d_logits_f32,
                               out_elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_paged_sample_batch(
    TkmRuntime            *rt,
    const int             *h_seq_ids,
    const int32_t         *h_step_tokens,
    const TkmSampleCfg    *h_sample_cfgs,
    const uint32_t *const *h_vocab_bitmasks,
    int                    batch_count,
    int32_t               *h_out_next_tokens) {
    if (!rt || !rt->paged.enabled || !h_seq_ids || !h_step_tokens || !h_out_next_tokens || batch_count <= 0) return 0;
    TkmPagedKv *pk = &rt->paged;
    if (!paged_exec_decode_batch_internal(rt, h_seq_ids, h_step_tokens, batch_count)) return 0;

    TkmSampleCfg h_cfgs[TKM_MAX_PAGED_SEQS];
    int32_t      h_mact[TKM_MAX_PAGED_SEQS] = {0};
    for (int b = 0; b < batch_count; b++) {
        int sid = h_seq_ids[b];
        TkmSampleCfg sc = h_sample_cfgs ? h_sample_cfgs[b] : tkm_sample_cfg_default();
        if (sc.repeat_last_n < 0)   sc.repeat_last_n = 0;
        if (sc.repeat_last_n > 256) sc.repeat_last_n = 256;
        h_cfgs[b] = sc;
        if (pk->seq_last_seed[sid] != sc.seed) {
            pk->seq_last_seed[sid] = sc.seed;
            uint64_t init_s = sc.seed ? sc.seed : 0x5DEECE66DULL;
            CUDA_CHECK(cudaMemcpyAsync(pk->d_rng_states + sid, &init_s, sizeof(uint64_t), cudaMemcpyHostToDevice, rt->stream));
        }
        if (h_vocab_bitmasks && h_vocab_bitmasks[b]) {
            h_mact[b] = 1;
            CUDA_CHECK(cudaMemcpyAsync(pk->d_bitmasks + (size_t)b * (size_t)pk->mask_words,
                                       h_vocab_bitmasks[b],
                                       (size_t)pk->mask_words * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, rt->stream));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(pk->d_sample_cfgs, h_cfgs, (size_t)batch_count * sizeof(TkmSampleCfg), cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_mask_active, h_mact, (size_t)batch_count * sizeof(int32_t),      cudaMemcpyHostToDevice, rt->stream));

    int out_c = pk->batch_graph.nodes[pk->logits_nid].C;
    k_paged_sample_batch_f32<<<batch_count, 256, 0, rt->stream>>>(
        pk->d_logits_f32, pk->d_sample_ws_f32, pk->d_sample_cfgs, pk->d_rng_states,
        pk->d_seq_ids, pk->d_history, pk->d_hist_lens,
        pk->d_bitmasks, pk->d_mask_active, pk->d_sampled_tok,
        batch_count, out_c, pk->max_seq_len, pk->mask_words);

    CUDA_CHECK(cudaMemcpyAsync(h_out_next_tokens, pk->d_sampled_tok,
                               (size_t)batch_count * sizeof(int32_t), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

/* =========================================================================
   v12.0.0 Generative Diffusion, Conditioning, Regression & Multi-Solver APIs
   ========================================================================= */
TkmDiffusionCfg tkm_diffusion_cfg_default(void) {
    TkmDiffusionCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.sched_type          = TKM_SCHED_RECTIFIED_FLOW;
    cfg.pred_type           = TKM_PRED_FLOW_MATCH;
    cfg.num_train_timesteps = 1000;
    cfg.num_infer_steps     = 25;
    cfg.beta_start          = 0.00085f;
    cfg.beta_end            = 0.0120f;
    cfg.scaled_linear_betas = 1;
    cfg.guidance_scale      = 1.0f;
    cfg.eta                 = 0.0f;
    cfg.flow_shift          = 1.0f;
    cfg.seed                = 42ULL;
    return cfg;
}

static void build_alphas_cumprod_host(const TkmDiffusionCfg *cfg, int T, float *out_ab) {
    double b_start = (cfg->beta_start > 0.0f) ? (double)cfg->beta_start : 0.00085;
    double b_end   = (cfg->beta_end   > 0.0f) ? (double)cfg->beta_end   : 0.0120;
    double prod    = 1.0;
    for (int t = 0; t < T; t++) {
        double frac = (T > 1) ? ((double)t / (double)(T - 1)) : 0.0;
        double beta;
        if (cfg->scaled_linear_betas) {
            double s0 = sqrt(b_start), s1 = sqrt(b_end);
            double st = s0 + (s1 - s0) * frac;
            beta = st * st;
        } else {
            beta = b_start + (b_end - b_start) * frac;
        }
        if (beta < 1e-8) beta = 1e-8;
        if (beta > 0.999) beta = 0.999;
        prod *= (1.0 - beta);
        out_ab[t] = (float)prod;
    }
}

int tkm_runtime_set_timesteps(TkmRuntime *rt, const float *h_timesteps, int count) {
    if (!rt || !h_timesteps || count <= 0) return 0;
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    if (!rt->d_diff_timesteps_f32) {
        CUDA_CHECK(cudaMalloc(&rt->d_diff_timesteps_f32, (size_t)B * sizeof(float)));
        if (rt->graph_captured) {
            cudaGraphExecDestroy(rt->step_exec); rt->step_exec = NULL;
            cudaGraphDestroy(rt->step_graph);    rt->step_graph = NULL;
            rt->graph_captured = 0;
        }
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }
    float *tmp = (float*)malloc((size_t)B * sizeof(float));
    if (!tmp) return 0;
    for (int b = 0; b < B; b++) {
        tmp[b] = h_timesteps[(b < count) ? b : (count - 1)];
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->d_diff_timesteps_f32, tmp, (size_t)B * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free(tmp);
    return 1;
}

int tkm_runtime_set_cond_vector(TkmRuntime *rt, const float *h_cond, int cond_dim) {
    if (!rt || !h_cond || cond_dim <= 0) return 0;
    int B = rt->graph.batch_size;
    if (B <= 0) return 0;
    if (!rt->d_diff_cond_h || cond_dim > rt->diff_cond_dim) {
        if (rt->d_diff_cond_h)        { cudaFree(rt->d_diff_cond_h);        rt->d_diff_cond_h = NULL; }
        if (rt->d_diff_cond_grad_f32) { cudaFree(rt->d_diff_cond_grad_f32); rt->d_diff_cond_grad_f32 = NULL; }
        rt->diff_cond_dim = cond_dim;
        size_t ce = (size_t)B * (size_t)cond_dim;
        CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_h, ce * sizeof(__half)));
        if (rt->training_enabled) {
            CUDA_CHECK(cudaMalloc(&rt->d_diff_cond_grad_f32, ce * sizeof(float)));
            CUDA_CHECK(cudaMemset(rt->d_diff_cond_grad_f32, 0, ce * sizeof(float)));
        }
        if (rt->graph_captured) {
            cudaGraphExecDestroy(rt->step_exec); rt->step_exec = NULL;
            cudaGraphDestroy(rt->step_graph);    rt->step_graph = NULL;
            rt->graph_captured = 0;
        }
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec);  rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);     rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
    }
    size_t elems = (size_t)B * (size_t)rt->diff_cond_dim;
    __half *h_tmp = (__half*)calloc(elems, sizeof(__half));
    if (!h_tmp) return 0;
    for (int b = 0; b < B; b++) {
        for (int c = 0; c < cond_dim; c++) {
            h_tmp[(size_t)b * (size_t)rt->diff_cond_dim + (size_t)c] =
                __float2half(h_cond[(size_t)b * (size_t)cond_dim + (size_t)c]);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(rt->d_diff_cond_h, h_tmp, elems * sizeof(__half),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    free(h_tmp);
    return 1;
}

int tkm_runtime_get_cond_grads(TkmRuntime *rt, float *h_out_grads, size_t grad_capacity) {
    if (!rt || !h_out_grads || !rt->d_diff_cond_grad_f32 || rt->diff_cond_dim <= 0) return 0;
    size_t elems = (size_t)rt->graph.batch_size * (size_t)rt->diff_cond_dim;
    if (grad_capacity < elems) return 0;
    CUDA_CHECK(cudaMemcpyAsync(h_out_grads, rt->d_diff_cond_grad_f32,
                               elems * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

float tkm_runtime_step_regression(TkmRuntime *rt, const float *h_input, const float *h_target, float lr) {
    if (!rt || !rt->training_enabled) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_regression requires a training-enabled runtime.\n");
        return 0.0f;
    }
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    if (last_nid <= 0 || g->nodes[last_nid].op != OP_MSE_LOSS) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_regression requires a graph terminating in MSELoss.\n");
        return 0.0f;
    }

    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }

    int in_elems = B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    const TkmNode *pred_n = &g->nodes[g->nodes[last_nid].in0];
    size_t tgt_elems = (size_t)B * (size_t)pred_n->H * (size_t)pred_n->W * (size_t)pred_n->C;

    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems);
    }
    if (h_target && rt->d_target_f32 && tgt_elems <= rt->target_elems_cap) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_target_f32, h_target, tgt_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
    }

    if (!rt->graph_captured) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        record_full_step_stream(rt, 1);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
        rt->graph_captured = 1;
        printf("  [CUDA Graph] Full Fwd+MSELoss+Bwd+%s step captured into single cudaGraphExec_t!\n",
               rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
    }

    CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    h_loss = *rt->h_pin_loss;
    return h_loss;
}

float tkm_runtime_step_diffusion(TkmRuntime *rt, const float *h_clean_latents,
                                 const TkmDiffusionCfg *cfg, float lr) {
    if (!rt || !rt->training_enabled || !h_clean_latents) return 0.0f;
    TkmDiffusionCfg scfg = cfg ? *cfg : tkm_diffusion_cfg_default();
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    if (last_nid <= 0 || g->nodes[last_nid].op != OP_MSE_LOSS) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_diffusion requires a graph terminating in MSELoss.\n");
        return 0.0f;
    }
    const TkmNode *pred_n = &g->nodes[g->nodes[last_nid].in0];
    int L_in  = g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    int L_out = pred_n->H * pred_n->W * pred_n->C;
    if (L_in <= 0 || L_in != L_out) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_step_diffusion requires matching input/output latent shapes (got %d vs %d).\n",
                L_in, L_out);
        return 0.0f;
    }

    int T = (scfg.num_train_timesteps > 1) ? scfg.num_train_timesteps : 1000;
    if (scfg.pred_type != TKM_PRED_FLOW_MATCH && (!rt->d_diff_alphas_bar || rt->diff_alphas_cap != T)) {
        if (rt->d_diff_alphas_bar) cudaFree(rt->d_diff_alphas_bar);
        CUDA_CHECK(cudaMalloc(&rt->d_diff_alphas_bar, (size_t)T * sizeof(float)));
        rt->diff_alphas_cap = T;
        float *h_ab = (float*)malloc((size_t)T * sizeof(float));
        if (h_ab) {
            build_alphas_cumprod_host(&scfg, T, h_ab);
            CUDA_CHECK(cudaMemcpy(rt->d_diff_alphas_bar, h_ab, (size_t)T * sizeof(float), cudaMemcpyHostToDevice));
            free(h_ab);
        }
    }

    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
    }

    int total = B * L_in;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_clean_latents, (size_t)total * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    int blks = (total + 255) / 256;
    if (blks > 512) blks = 512;
    uint64_t seed = scfg.seed ? scfg.seed : 0x9E3779B97F4A7C15ULL;
    k_v12_diff_q_sample<<<blks, 256, 0, rt->stream>>>(
        rt->d_input_f32, rt->d_diff_alphas_bar, rt->d_diff_timesteps_f32,
        (__half*)(rt->d_arena + g->nodes[0].out_offset), rt->d_target_f32,
        B, L_in, T, (int)scfg.pred_type, scfg.flow_shift, seed, rt->diff_step_ctr++);

    if (!rt->graph_captured) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        record_full_step_stream(rt, 1);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
        rt->graph_captured = 1;
        printf("  [CUDA Graph] Full Diffusion Fwd+MSELoss+Bwd+%s step captured into single cudaGraphExec_t!\n",
               rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
    }

    CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(rt->h_pin_loss, rt->d_loss_buf, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return *rt->h_pin_loss;
}

int tkm_runtime_sample_diffusion(TkmRuntime *rt, const TkmDiffusionCfg *cfg,
                                 const float *h_init_latents,
                                 float *h_out_latents, size_t latent_capacity) {
    if (!rt || !h_out_latents) return 0;
    TkmDiffusionCfg scfg = cfg ? *cfg : tkm_diffusion_cfg_default();
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    if (B <= 0) return 0;

    int last_nid = g->num_nodes - 1;
    while (last_nid > 0 && g->nodes[last_nid].dead) last_nid--;
    int pred_nid = last_nid;
    if (pred_nid > 0 &&
        (g->nodes[pred_nid].op == OP_SOFTMAX_CE ||
         g->nodes[pred_nid].op == OP_SOFTMAX_FOCAL ||
         g->nodes[pred_nid].op == OP_SOFTMAX_MSE ||
         g->nodes[pred_nid].op == OP_MSE_LOSS)) {
        pred_nid = g->nodes[pred_nid].in0;
    }
    if (pred_nid <= 0) return 0;

    int L = g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    int L_out = g->nodes[pred_nid].H * g->nodes[pred_nid].W * g->nodes[pred_nid].C;
    if (L <= 0 || L != L_out) {
        fprintf(stderr, "[TKM API Error] tkm_runtime_sample_diffusion requires matching input/output latent size (%d vs %d).\n",
                L, L_out);
        return 0;
    }

    int cfg_active = (scfg.guidance_scale > 1.0001f && B >= 2 && (B % 2) == 0) ? 1 : 0;
    int B_lat = cfg_active ? (B / 2) : B;
    size_t lat_elems = (size_t)B_lat * (size_t)L;
    if (latent_capacity < lat_elems) return 0;

    int N_steps = (scfg.num_infer_steps > 0) ? scfg.num_infer_steps : 25;
    int T_train = (scfg.num_train_timesteps > 1) ? scfg.num_train_timesteps : 1000;

    if (!rt->d_diff_timesteps_f32) {
        CUDA_CHECK(cudaMalloc(&rt->d_diff_timesteps_f32, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMemset(rt->d_diff_timesteps_f32, 0, (size_t)B * sizeof(float)));
    }

    float *h_ab = NULL;
    if (scfg.sched_type != TKM_SCHED_RECTIFIED_FLOW) {
        h_ab = (float*)malloc((size_t)T_train * sizeof(float));
        if (!h_ab) return 0;
        build_alphas_cumprod_host(&scfg, T_train, h_ab);
    }

    float *d_lat_f32 = NULL, *d_prev_x0 = NULL, *h_pin_ts = NULL;
    CUDA_CHECK(cudaMalloc(&d_lat_f32, lat_elems * sizeof(float)));
    if (scfg.sched_type == TKM_SCHED_DPMSOLVER_2M) {
        CUDA_CHECK(cudaMalloc(&d_prev_x0, lat_elems * sizeof(float)));
        CUDA_CHECK(cudaMemsetAsync(d_prev_x0, 0, lat_elems * sizeof(float), rt->stream));
    }
    CUDA_CHECK(cudaMallocHost(&h_pin_ts, (size_t)N_steps * (size_t)B * sizeof(float)));

    uint64_t seed = scfg.seed ? scfg.seed : 42ULL;
    if (h_init_latents) {
        CUDA_CHECK(cudaMemcpyAsync(d_lat_f32, h_init_latents, lat_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));
    } else {
        int n2 = ((int)lat_elems + 1) / 2;
        k_v12_randn_f32<<<(n2 + 255) / 256, 256, 0, rt->stream>>>(d_lat_f32, (int)lat_elems, seed, 0u);
    }

    int *t_indices = (int*)malloc((size_t)N_steps * sizeof(int));
    if (!t_indices) {
        free(h_ab); cudaFreeHost(h_pin_ts); cudaFree(d_lat_f32);
        if (d_prev_x0) cudaFree(d_prev_x0);
        return 0;
    }
    for (int s = 0; s < N_steps; s++) {
        if (scfg.sched_type == TKM_SCHED_RECTIFIED_FLOW) {
            float u = 1.0f - (float)s / (float)N_steps;
            float sh = (scfg.flow_shift > 0.0f) ? scfg.flow_shift : 1.0f;
            float tc = (sh * u) / (1.0f + (sh - 1.0f) * u);
            float t_mod = tc * (float)T_train;
            for (int b = 0; b < B; b++) h_pin_ts[(size_t)s * (size_t)B + (size_t)b] = t_mod;
            t_indices[s] = s;
        } else {
            int ratio = T_train / N_steps;
            int ti = (ratio > 0)
                ? ((N_steps - 1 - s) * ratio + 1)
                : (int)floor((double)(T_train - 1) * (1.0 - (double)s / (double)N_steps) + 0.5);
            if (ti >= T_train) ti = T_train - 1;
            if (ti < 0) ti = 0;
            t_indices[s] = ti;
            for (int b = 0; b < B; b++) h_pin_ts[(size_t)s * (size_t)B + (size_t)b] = (float)ti;
        }
    }

    if (scfg.sched_type == TKM_SCHED_EULER_DISCRETE && h_ab) {
        float ab0 = h_ab[t_indices[0]];
        float sig0 = sqrtf(fmaxf((1.0f - ab0) / fmaxf(ab0, 1e-8f), 1e-8f));
        k_v12_scale_f32_inplace<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(d_lat_f32, sig0, (int)lat_elems);
    }

    if (!rt->diff_fwd_captured || rt->diff_fwd_pred_nid != pred_nid) {
        if (rt->diff_fwd_captured) {
            cudaGraphExecDestroy(rt->diff_fwd_exec); rt->diff_fwd_exec = NULL;
            cudaGraphDestroy(rt->diff_fwd_graph);    rt->diff_fwd_graph = NULL;
            rt->diff_fwd_captured = 0;
        }
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
        execute_forward_pass_upto(rt, 1, B, pred_nid);
        CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->diff_fwd_graph));
        CUDA_CHECK(tkm_graph_instantiate(&rt->diff_fwd_exec, rt->diff_fwd_graph));
        rt->diff_fwd_captured = 1;
        rt->diff_fwd_pred_nid = pred_nid;
    }

    __half *d_arena_in  = (__half*)(rt->d_arena + g->nodes[0].out_offset);
    const __half *d_out = (const __half*)(rt->d_arena + g->nodes[pred_nid].out_offset);
    int stage_tot = B * L;
    float prev_h = 0.0f;

    for (int s = 0; s < N_steps; s++) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_diff_timesteps_f32,
                                   h_pin_ts + (size_t)s * (size_t)B,
                                   (size_t)B * sizeof(float),
                                   cudaMemcpyHostToDevice, rt->stream));

        float t_cur = 0.0f, t_next = 0.0f;
        float ab_t = 1.0f, ab_prev = 1.0f;
        float sig_cur = 1.0f, sig_next = 0.0f;
        float in_scale = 1.0f;

        if (scfg.sched_type == TKM_SCHED_RECTIFIED_FLOW) {
            float sh = (scfg.flow_shift > 0.0f) ? scfg.flow_shift : 1.0f;
            float u0 = 1.0f - (float)s / (float)N_steps;
            float u1 = 1.0f - (float)(s + 1) / (float)N_steps;
            t_cur  = (sh * u0) / (1.0f + (sh - 1.0f) * u0);
            t_next = (sh * u1) / (1.0f + (sh - 1.0f) * u1);
        } else if (h_ab) {
            int ti = t_indices[s];
            int tprev = (s + 1 < N_steps) ? t_indices[s + 1] : -1;
            ab_t    = h_ab[ti];
            ab_prev = (tprev >= 0) ? h_ab[tprev] : 1.0f;
            sig_cur  = sqrtf(fmaxf((1.0f - ab_t) / fmaxf(ab_t, 1e-8f), 1e-8f));
            sig_next = (tprev >= 0) ? sqrtf(fmaxf((1.0f - ab_prev) / fmaxf(ab_prev, 1e-8f), 0.0f)) : 0.0f;
            t_cur  = (float)ti / (float)T_train;
            t_next = (tprev >= 0) ? ((float)tprev / (float)T_train) : 0.0f;
            if (scfg.sched_type == TKM_SCHED_EULER_DISCRETE) {
                in_scale = 1.0f / sqrtf(sig_cur * sig_cur + 1.0f);
            }
        }

        k_v12_diff_stage_model_in<<<(stage_tot + 255) / 256, 256, 0, rt->stream>>>(
            d_lat_f32, d_arena_in, B, L, cfg_active, in_scale);

        CUDA_CHECK(cudaGraphLaunch(rt->diff_fwd_exec, rt->stream));

        k_v12_diff_solver_step<<<((int)lat_elems + 255) / 256, 256, 0, rt->stream>>>(
            d_lat_f32, d_prev_x0, d_out,
            B_lat, L, cfg_active, scfg.guidance_scale,
            (int)scfg.sched_type, (int)scfg.pred_type, s,
            t_cur, t_next, ab_t, ab_prev, sig_cur, sig_next,
            prev_h, scfg.eta, seed);

        if (scfg.sched_type == TKM_SCHED_DPMSOLVER_2M && ab_prev < 0.99999f) {
            float lam_t    = 0.5f * logf(fmaxf(ab_t, 1e-8f) / fmaxf(1.0f - ab_t, 1e-8f));
            float lam_next = 0.5f * logf(fmaxf(ab_prev, 1e-8f) / fmaxf(1.0f - ab_prev, 1e-8f));
            prev_h = lam_next - lam_t;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(h_out_latents, d_lat_f32, lat_elems * sizeof(float),
                               cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));

    free(t_indices);
    free(h_ab);
    cudaFreeHost(h_pin_ts);
    cudaFree(d_lat_f32);
    if (d_prev_x0) cudaFree(d_prev_x0);
    return 1;
}

} /* extern "C" */