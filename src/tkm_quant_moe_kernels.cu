// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_quant_moe_kernels.cu -- W4A16/W8A16, Sparse MoE, Softmax/Focal/Brier Loss & FP8 cuBLASLt Kernels */
#include "tkm_gpu_internal.cuh"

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

/* =========================================================================
   v14.2.0: Fast branchless 4-bit -> FP16x2 LOP3 unpack & vectorized GEMV
   ========================================================================= */
static __device__ __forceinline__ __half2 tkm_w4_lop3_h2(uint32_t shifted_pq, __half2 bias_h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t res;
    /* (shifted_pq & 0x000F000F) | 0x64006400 => LUT = (0xF0 & 0xCC) | 0xAA = 0xEA */
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;"
        : "=r"(res)
        : "r"(shifted_pq), "r"(0x000F000Fu), "r"(0x64006400u));
    return __hsub2(*reinterpret_cast<const __half2*>(&res), bias_h2);
#else
    float lo = (float)(shifted_pq & 0xFu) - (__low2float(bias_h2) - 1024.0f);
    float hi = (float)((shifted_pq >> 16) & 0xFu) - (__high2float(bias_h2) - 1024.0f);
    return __floats2half2_rn(lo, hi);
#endif
}

/* Dot product of 8 packed 4-bit weights (pq) with 8 FP16 activations (xv = float4)
 * using single-cycle __byte_perm + LOP3 + FP16x2 FMA, accumulated in FP32. */
static __device__ __forceinline__ float tkm_w4_dot8_f4(uint32_t pq, float4 xv, __half2 bias_h2) {
    uint32_t x01 = __float_as_uint(xv.x);
    uint32_t x23 = __float_as_uint(xv.y);
    uint32_t x45 = __float_as_uint(xv.z);
    uint32_t x67 = __float_as_uint(xv.w);
    uint32_t r04 = __byte_perm(x01, x45, 0x5410u);
    uint32_t r15 = __byte_perm(x01, x45, 0x7632u);
    uint32_t r26 = __byte_perm(x23, x67, 0x5410u);
    uint32_t r37 = __byte_perm(x23, x67, 0x7632u);
    /* Scale integer weights in [-15, 15] by 2^-5 (= 1/32) before FP16x2 FMA so
       |x0*w0 + x1*w1| <= (30/32)*65504 < 65504 for any finite FP16 activation x. */
    const __half2 inv32 = __float2half2_rn(0.03125f);
    __half2 w04 = __hmul2(tkm_w4_lop3_h2(pq,       bias_h2), inv32);
    __half2 w15 = __hmul2(tkm_w4_lop3_h2(pq >> 4,  bias_h2), inv32);
    __half2 w26 = __hmul2(tkm_w4_lop3_h2(pq >> 8,  bias_h2), inv32);
    __half2 w37 = __hmul2(tkm_w4_lop3_h2(pq >> 12, bias_h2), inv32);
    __half2 p0  = __hfma2(*reinterpret_cast<const __half2*>(&r15), w15,
                          __hmul2(*reinterpret_cast<const __half2*>(&r04), w04));
    __half2 p1  = __hfma2(*reinterpret_cast<const __half2*>(&r37), w37,
                          __hmul2(*reinterpret_cast<const __half2*>(&r26), w26));
    float2 f0 = __half22float2(p0);
    float2 f1 = __half22float2(p1);
    return 32.0f * ((f0.x + f0.y) + (f1.x + f1.y));
}

static __device__ __forceinline__ float tkm_w8_dot8_f4(int2 pw, float4 xv) {
    uint32_t x01 = __float_as_uint(xv.x);
    uint32_t x23 = __float_as_uint(xv.y);
    uint32_t x45 = __float_as_uint(xv.z);
    uint32_t x67 = __float_as_uint(xv.w);
    __half2 h01 = *reinterpret_cast<const __half2*>(&x01);
    __half2 h23 = *reinterpret_cast<const __half2*>(&x23);
    __half2 h45 = *reinterpret_cast<const __half2*>(&x45);
    __half2 h67 = *reinterpret_cast<const __half2*>(&x67);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    float2 f45 = __half22float2(h45);
    float2 f67 = __half22float2(h67);
    float d = 0.0f;
    d = fmaf(f01.x, (float)(int8_t)((pw.x >>  0) & 0xFF), d);
    d = fmaf(f01.y, (float)(int8_t)((pw.x >>  8) & 0xFF), d);
    d = fmaf(f23.x, (float)(int8_t)((pw.x >> 16) & 0xFF), d);
    d = fmaf(f23.y, (float)(int8_t)((pw.x >> 24) & 0xFF), d);
    d = fmaf(f45.x, (float)(int8_t)((pw.y >>  0) & 0xFF), d);
    d = fmaf(f45.y, (float)(int8_t)((pw.y >>  8) & 0xFF), d);
    d = fmaf(f67.x, (float)(int8_t)((pw.y >> 16) & 0xFF), d);
    d = fmaf(f67.y, (float)(int8_t)((pw.y >> 24) & 0xFF), d);
    return d;
}

__global__ __launch_bounds__(256, 4)
void k_w4a16_gemv_hw_fwd_h(const __half * __restrict__ X,
                           const uint32_t * __restrict__ W_q4,
                           const __half * __restrict__ scales,
                           const uint8_t * __restrict__ zeros,
                           __half * __restrict__ Y,
                           const int32_t * __restrict__ d_active_rows,
                           int K, int N_out, int group_size) {
    if (d_active_rows && *d_active_rows <= 0) return;
    int hw_id = threadIdx.x >> 4;   /* 0..15 (16 half-warps per CTA) */
    int lane  = threadIdx.x & 15;   /* 0..15 */
    int n     = blockIdx.x * 16 + hw_id;
    if (n >= N_out) return;

    int K32 = K >> 5;
    int g_shift = __ffs(group_size) - 1;
    int ng = K >> g_shift;
    const uint4   *w_u4  = reinterpret_cast<const uint4*>(W_q4 + (size_t)n * (size_t)(K >> 3));
    const float4  *x_f4  = reinterpret_cast<const float4*>(X);
    const __half  *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t *z_row = zeros  + (size_t)n * (size_t)ng;

    float acc = 0.0f;
    for (int k32 = lane; k32 < K32; k32 += 16) {
        uint4 pq4 = __ldg(&w_u4[k32]);
        int g = (k32 << 5) >> g_shift;
        float s = __half2float(__ldg(&s_row[g]));
        float z = (float)__ldg(&z_row[g]);
        __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
        int x_idx = k32 << 2;
        float d = tkm_w4_dot8_f4(pq4.x, __ldg(&x_f4[x_idx + 0]), bias_h2);
        d      += tkm_w4_dot8_f4(pq4.y, __ldg(&x_f4[x_idx + 1]), bias_h2);
        d      += tkm_w4_dot8_f4(pq4.z, __ldg(&x_f4[x_idx + 2]), bias_h2);
        d      += tkm_w4_dot8_f4(pq4.w, __ldg(&x_f4[x_idx + 3]), bias_h2);
        acc = fmaf(d, s, acc);
    }
    unsigned int shfl_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) acc += __shfl_xor_sync(shfl_mask, acc, m);
    if (lane == 0) Y[n] = __float2half(acc);
}

/* v14.3.0: 100% Coalesced Quarter-Warp (8 threads/row = 128B/tx) W4A16 GEMV.
 * Exact 8-lane shuffle mask guarantees zero divergence on odd/tail N_out. */
__global__ __launch_bounds__(256, 4)
void k_w4a16_gemv_qw_fwd_h(const __half * __restrict__ X,
                           const uint32_t * __restrict__ W_q4,
                           const __half * __restrict__ scales,
                           const uint8_t * __restrict__ zeros,
                           __half * __restrict__ Y,
                           const int32_t * __restrict__ d_active_rows,
                           int K, int N_out, int group_size) {
    if (d_active_rows && *d_active_rows <= 0) return;
    int qw_id = (int)threadIdx.x >> 3; /* 0..31 (32 output rows per CTA) */
    int lane  = (int)threadIdx.x & 7;  /* 0..7 (8 * 16B = 128B coalesced line) */
    int n     = (int)blockIdx.x * 32 + qw_id;
    if (n >= N_out) return;

    int K32 = K >> 5;
    int g_shift = __ffs(group_size) - 1;
    int ng = K >> g_shift;
    const uint4   *w_u4  = reinterpret_cast<const uint4*>(W_q4 + (size_t)n * (size_t)(K >> 3));
    const float4  *x_f4  = reinterpret_cast<const float4*>(X);
    const __half  *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t *z_row = zeros  + (size_t)n * (size_t)ng;

    float acc = 0.0f;
    for (int k32 = lane; k32 < K32; k32 += 8) {
        uint4 pq4 = __ldg(&w_u4[k32]);
        int g = (k32 << 5) >> g_shift;
        float s = __half2float(__ldg(&s_row[g]));
        float z = (float)__ldg(&z_row[g]);
        __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
        int x_idx = k32 << 2;
        float d = tkm_w4_dot8_f4(pq4.x, __ldg(&x_f4[x_idx + 0]), bias_h2)
                + tkm_w4_dot8_f4(pq4.y, __ldg(&x_f4[x_idx + 1]), bias_h2)
                + tkm_w4_dot8_f4(pq4.z, __ldg(&x_f4[x_idx + 2]), bias_h2)
                + tkm_w4_dot8_f4(pq4.w, __ldg(&x_f4[x_idx + 3]), bias_h2);
        acc = fmaf(d, s, acc);
    }
    unsigned int shfl_mask = 0xffu << (threadIdx.x & 24);
    acc += __shfl_xor_sync(shfl_mask, acc, 4);
    acc += __shfl_xor_sync(shfl_mask, acc, 2);
    acc += __shfl_xor_sync(shfl_mask, acc, 1);
    if (lane == 0) Y[n] = __float2half(acc);
}

/* v14.3.0: 100% Coalesced 128-thread (4 warps/CTA) W4A16 GEMV for large-K / moderate-N layers. */
__global__ __launch_bounds__(128, 8)
void k_w4a16_gemv_w128_fwd_h(const __half * __restrict__ X,
                                const uint32_t * __restrict__ W_q4,
                                const __half * __restrict__ scales,
                                const uint8_t * __restrict__ zeros,
                                __half * __restrict__ Y,
                                const int32_t * __restrict__ d_active_rows,
                                int K, int N_out, int group_size) {
    if (d_active_rows && *d_active_rows <= 0) return;
    int warp_id = (int)threadIdx.x >> 5; /* 0..3 (4 warps = 4 output rows per CTA) */
    int lane    = (int)threadIdx.x & 31; /* 0..31 (32 * 16B = 512B coalesced) */
    int n       = (int)blockIdx.x * 4 + warp_id;
    if (n >= N_out) return;

    int K32 = K >> 5;
    int g_shift = __ffs(group_size) - 1;
    int ng = K >> g_shift;
    const uint4   *w_u4  = reinterpret_cast<const uint4*>(W_q4 + (size_t)n * (size_t)(K >> 3));
    const float4  *x_f4  = reinterpret_cast<const float4*>(X);
    const __half  *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t *z_row = zeros  + (size_t)n * (size_t)ng;

    float acc = 0.0f;
    for (int k32 = lane; k32 < K32; k32 += 32) {
        uint4 pq4 = __ldg(&w_u4[k32]);
        int g = (k32 << 5) >> g_shift;
        float s = __half2float(__ldg(&s_row[g]));
        float z = (float)__ldg(&z_row[g]);
        __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
        int x_idx = k32 << 2;
        float d = tkm_w4_dot8_f4(pq4.x, __ldg(&x_f4[x_idx + 0]), bias_h2)
                + tkm_w4_dot8_f4(pq4.y, __ldg(&x_f4[x_idx + 1]), bias_h2)
                + tkm_w4_dot8_f4(pq4.z, __ldg(&x_f4[x_idx + 2]), bias_h2)
                + tkm_w4_dot8_f4(pq4.w, __ldg(&x_f4[x_idx + 3]), bias_h2);
        acc = fmaf(d, s, acc);
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) Y[n] = __float2half(acc);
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
    int is_pow2 = ((group_size & (group_size - 1)) == 0);
    int g_shift = is_pow2 ? (__ffs(group_size) - 1) : 0;
    int ng = is_pow2 ? (K >> g_shift) : (K / group_size);
    const __half   *x_row = X + (size_t)r * (size_t)K;
    const uint32_t *w_row = W_q4 + (size_t)n * (size_t)K8;
    const __half   *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t  *z_row = zeros  + (size_t)n * (size_t)ng;
    const float4   *x_f4  = reinterpret_cast<const float4*>(x_row);

    float acc = 0.0f;
    if ((K & 31) == 0 && is_pow2 && group_size >= 32) {
        int K32 = K >> 5;
        const uint4 *w_u4 = reinterpret_cast<const uint4*>(w_row);
        for (int k32 = lane; k32 < K32; k32 += 32) {
            uint4 pq4 = __ldg(&w_u4[k32]);
            int g = (k32 << 5) >> g_shift;
            float s = __half2float(__ldg(&s_row[g]));
            float z = (float)__ldg(&z_row[g]);
            __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
            int x_idx = k32 << 2;
            float d = tkm_w4_dot8_f4(pq4.x, __ldg(&x_f4[x_idx + 0]), bias_h2);
            d      += tkm_w4_dot8_f4(pq4.y, __ldg(&x_f4[x_idx + 1]), bias_h2);
            d      += tkm_w4_dot8_f4(pq4.z, __ldg(&x_f4[x_idx + 2]), bias_h2);
            d      += tkm_w4_dot8_f4(pq4.w, __ldg(&x_f4[x_idx + 3]), bias_h2);
            acc = fmaf(d, s, acc);
        }
    } else {
        for (int k8 = lane; k8 < K8; k8 += 32) {
            uint32_t pq = __ldg(&w_row[k8]);
            int g = is_pow2 ? ((k8 << 3) >> g_shift) : ((k8 << 3) / group_size);
            float s = __half2float(__ldg(&s_row[g]));
            float z = (float)__ldg(&z_row[g]);
            __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
            float d = tkm_w4_dot8_f4(pq, __ldg(&x_f4[k8]), bias_h2);
            acc = fmaf(d, s, acc);
        }
    }
    #pragma unroll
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
    int is_pow2 = ((group_size & (group_size - 1)) == 0);
    int g_shift = is_pow2 ? (__ffs(group_size) - 1) : 0;
    int ng = is_pow2 ? (K >> g_shift) : (K / group_size);
    const uint32_t *w_row = W_q4   + (size_t)n * (size_t)K8;
    const __half   *s_row = scales + (size_t)n * (size_t)ng;
    const uint8_t  *z_row = zeros  + (size_t)n * (size_t)ng;

    /* Dedicated single-row fast path (CUDA Graph decode with d_active_rows == 1) */
    if (act_rows == 1) {
        const float4 *x_f4 = reinterpret_cast<const float4*>(X);
        float acc = 0.0f;
        if ((K & 31) == 0 && is_pow2 && group_size >= 32) {
            int K32 = K >> 5;
            const uint4 *w_u4 = reinterpret_cast<const uint4*>(w_row);
            for (int k32 = lane; k32 < K32; k32 += 32) {
                uint4 pq4 = __ldg(&w_u4[k32]);
                int g = (k32 << 5) >> g_shift;
                float s = __half2float(__ldg(&s_row[g]));
                float z = (float)__ldg(&z_row[g]);
                __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
                int x_idx = k32 << 2;
                float d = tkm_w4_dot8_f4(pq4.x, __ldg(&x_f4[x_idx + 0]), bias_h2);
                d      += tkm_w4_dot8_f4(pq4.y, __ldg(&x_f4[x_idx + 1]), bias_h2);
                d      += tkm_w4_dot8_f4(pq4.z, __ldg(&x_f4[x_idx + 2]), bias_h2);
                d      += tkm_w4_dot8_f4(pq4.w, __ldg(&x_f4[x_idx + 3]), bias_h2);
                acc = fmaf(d, s, acc);
            }
        } else {
            for (int k8 = lane; k8 < K8; k8 += 32) {
                uint32_t pq = __ldg(&w_row[k8]);
                int g = is_pow2 ? ((k8 << 3) >> g_shift) : ((k8 << 3) / group_size);
                float s = __half2float(__ldg(&s_row[g]));
                float z = (float)__ldg(&z_row[g]);
                __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
                acc = fmaf(tkm_w4_dot8_f4(pq, __ldg(&x_f4[k8]), bias_h2), s, acc);
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) Y[n] = __float2half(acc);
        return;
    }

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    if ((K & 31) == 0 && is_pow2 && group_size >= 32) {
        int K32 = K >> 5;
        const uint4 *w_u4 = reinterpret_cast<const uint4*>(w_row);
        for (int k32 = lane; k32 < K32; k32 += 32) {
            uint4 pq4 = __ldg(&w_u4[k32]);
            int g = (k32 << 5) >> g_shift;
            float s = __half2float(__ldg(&s_row[g]));
            float z = (float)__ldg(&z_row[g]);
            __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
            int x_idx = k32 << 2;
            for (int r = 0; r < act_rows; r++) {
                const float4 *x_f4 = reinterpret_cast<const float4*>(X + (size_t)r * (size_t)K);
                float d = tkm_w4_dot8_f4(pq4.x, __ldg(&x_f4[x_idx + 0]), bias_h2);
                d      += tkm_w4_dot8_f4(pq4.y, __ldg(&x_f4[x_idx + 1]), bias_h2);
                d      += tkm_w4_dot8_f4(pq4.z, __ldg(&x_f4[x_idx + 2]), bias_h2);
                d      += tkm_w4_dot8_f4(pq4.w, __ldg(&x_f4[x_idx + 3]), bias_h2);
                acc[r] = fmaf(d, s, acc[r]);
            }
        }
    } else {
        for (int k8 = lane; k8 < K8; k8 += 32) {
            uint32_t pq = __ldg(&w_row[k8]);
            int g = is_pow2 ? ((k8 << 3) >> g_shift) : ((k8 << 3) / group_size);
            float s = __half2float(__ldg(&s_row[g]));
            float z = (float)__ldg(&z_row[g]);
            __half2 bias_h2 = __half2half2(__float2half(1024.0f + z));
            for (int r = 0; r < act_rows; r++) {
                const float4 *x_f4 = reinterpret_cast<const float4*>(X + (size_t)r * (size_t)K);
                acc[r] = fmaf(tkm_w4_dot8_f4(pq, __ldg(&x_f4[k8]), bias_h2), s, acc[r]);
            }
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

    /* K_TILE=32: x[32][40] + w[64][40] = 7,680 B (16B-aligned rows, zero bank conflicts) */
    __shared__ alignas(16) union {
        struct {
            __half x[32][40];
            __half w[64][40];
        } ab;
        float c[4][16][20];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    int K8 = K >> 3;
    int ng = K / group_size;
    int gs_pow2 = (group_size > 0 && (group_size & (group_size - 1)) == 0);
    int gs_shift = gs_pow2 ? (__ffs(group_size) - 1) : 0;
    int same_grp_32 = (group_size >= 32) && ((group_size & 31) == 0);
    int vec_x = (((uintptr_t)X & 15u) == 0u) && ((K & 7) == 0);

    /* 32x32 half X tile = 128 x uint4 -> exact 1 load per thread, no inner loop */
    int row_x  = tid >> 2;        /* 0..31 */
    int col_x  = (tid & 3) * 8;   /* 0, 8, 16, 24 */
    int n_loc  = tid >> 1;        /* 0..63 */
    int k_pair = tid & 1;         /* 0: k_sub 0..15 (2 words), 1: k_sub 16..31 (2 words) */
    int n      = block_n + n_loc;
    int has_m1 = (block_m + 16 < M);
    const uint32_t *w_row = (n < N_out) ? (W_q4   + (size_t)n * (size_t)K8) : NULL;
    const __half   *s_row = (n < N_out) ? (scales + (size_t)n * (size_t)ng) : NULL;
    const uint8_t  *z_row = (n < N_out) ? (zeros  + (size_t)n * (size_t)ng) : NULL;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (block_m + row_x < M) {
            if (vec_x && (k0 + col_x + 8 <= K)) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(
                    X + (size_t)(block_m + row_x) * (size_t)K + (size_t)(k0 + col_x));
                *reinterpret_cast<uint4 *>(&smem.ab.x[row_x][col_x]) = __ldg(xp);
            } else {
                const __half *xr = X + (size_t)(block_m + row_x) * (size_t)K + (size_t)(k0 + col_x);
                #pragma unroll
                for (int q = 0; q < 8; q++) {
                    smem.ab.x[row_x][col_x + q] = (k0 + col_x + q < K) ? __ldg(&xr[q]) : __float2half(0.0f);
                }
            }
        } else {
            *reinterpret_cast<uint4 *>(&smem.ab.x[row_x][col_x]) = make_uint4(0u, 0u, 0u, 0u);
        }

        int k8_base = (k0 >> 3) + k_pair * 2;
        if (n < N_out) {
            __half2 s2_shared, b2_shared;
            if (same_grp_32) {
                int g = gs_pow2 ? (k0 >> gs_shift) : (k0 / group_size);
                __half sh = __ldg(&s_row[g]);
                s2_shared = __half2half2(sh);
                float z   = (float)__ldg(&z_row[g]);
                b2_shared = __half2half2(__float2half(1024.0f + z));
            }
            #pragma unroll
            for (int w = 0; w < 2; w++) {
                int k8 = k8_base + w;
                int c0 = (k_pair * 2 + w) * 8;
                if (k8 < K8) {
                    uint32_t pq = __ldg(&w_row[k8]);
                    __half2 s2, b2;
                    if (same_grp_32) {
                        s2 = s2_shared;
                        b2 = b2_shared;
                    } else {
                        int g = gs_pow2 ? ((k8 << 3) >> gs_shift) : ((k8 << 3) / group_size);
                        s2 = __half2half2(__ldg(&s_row[g]));
                        b2 = __half2half2(__float2half(1024.0f + (float)__ldg(&z_row[g])));
                    }
                    __half2 w04 = __hmul2(tkm_w4_lop3_h2(pq,       b2), s2);
                    __half2 w15 = __hmul2(tkm_w4_lop3_h2(pq >> 4,  b2), s2);
                    __half2 w26 = __hmul2(tkm_w4_lop3_h2(pq >> 8,  b2), s2);
                    __half2 w37 = __hmul2(tkm_w4_lop3_h2(pq >> 12, b2), s2);
                    smem.ab.w[n_loc][c0 + 0] = __low2half(w04);
                    smem.ab.w[n_loc][c0 + 1] = __low2half(w15);
                    smem.ab.w[n_loc][c0 + 2] = __low2half(w26);
                    smem.ab.w[n_loc][c0 + 3] = __low2half(w37);
                    smem.ab.w[n_loc][c0 + 4] = __high2half(w04);
                    smem.ab.w[n_loc][c0 + 5] = __high2half(w15);
                    smem.ab.w[n_loc][c0 + 6] = __high2half(w26);
                    smem.ab.w[n_loc][c0 + 7] = __high2half(w37);
                } else {
                    *reinterpret_cast<uint4 *>(&smem.ab.w[n_loc][c0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            int c0 = k_pair * 16;
            *reinterpret_cast<uint4 *>(&smem.ab.w[n_loc][c0 + 0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&smem.ab.w[n_loc][c0 + 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
            wmma::load_matrix_sync(frag_b, &smem.ab.w[warp_id * 16][ks], 40);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a0;
            wmma::load_matrix_sync(frag_a0, &smem.ab.x[0][ks], 40);
            wmma::mma_sync(acc0, frag_a0, frag_b, acc0);
            if (has_m1) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a1;
                wmma::load_matrix_sync(frag_a1, &smem.ab.x[16][ks], 40);
                wmma::mma_sync(acc1, frag_a1, frag_b, acc1);
            }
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
void k_w8a16_gemv_hw_fwd_h(const __half * __restrict__ X,
                           const int8_t * __restrict__ W_q8,
                           const __half * __restrict__ scales,
                           __half * __restrict__ Y,
                           const int32_t * __restrict__ d_active_rows,
                           int K, int N_out, int group_size) {
    if (d_active_rows && *d_active_rows <= 0) return;
    int hw_id = threadIdx.x >> 4;
    int lane  = threadIdx.x & 15;
    int n     = blockIdx.x * 16 + hw_id;
    if (n >= N_out) return;

    int K16 = K >> 4;
    int g_shift = __ffs(group_size) - 1;
    int ng = K >> g_shift;
    const int4   *w_i4  = reinterpret_cast<const int4*>(W_q8 + (size_t)n * (size_t)K);
    const float4 *x_f4  = reinterpret_cast<const float4*>(X);
    const __half *s_row = scales + (size_t)n * (size_t)ng;

    float acc = 0.0f;
    for (int k16 = lane; k16 < K16; k16 += 16) {
        int4 pw4 = __ldg(&w_i4[k16]);
        int g = (k16 << 4) >> g_shift;
        float s = __half2float(__ldg(&s_row[g]));
        int x_idx = k16 << 1;
        float d = tkm_w8_dot8_f4(make_int2(pw4.x, pw4.y), __ldg(&x_f4[x_idx + 0]));
        d      += tkm_w8_dot8_f4(make_int2(pw4.z, pw4.w), __ldg(&x_f4[x_idx + 1]));
        acc = fmaf(d, s, acc);
    }
    unsigned int shfl_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int m = 8; m >= 1; m >>= 1) acc += __shfl_xor_sync(shfl_mask, acc, m);
    if (lane == 0) Y[n] = __float2half(acc);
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
    int is_pow2 = ((group_size & (group_size - 1)) == 0);
    int g_shift = is_pow2 ? (__ffs(group_size) - 1) : 0;
    int ng = is_pow2 ? (K >> g_shift) : (K / group_size);
    const __half *x_row = X + (size_t)r * (size_t)K;
    const int2   *w_row = reinterpret_cast<const int2*>(W_q8 + (size_t)n * (size_t)K);
    const __half *s_row = scales + (size_t)n * (size_t)ng;
    const float4 *x_f4  = reinterpret_cast<const float4*>(x_row);

    float acc = 0.0f;
    if ((K & 15) == 0 && is_pow2 && group_size >= 16) {
        int K16 = K >> 4;
        const int4 *w_i4 = reinterpret_cast<const int4*>(w_row);
        for (int k16 = lane; k16 < K16; k16 += 32) {
            int4 pw4 = __ldg(&w_i4[k16]);
            int g = (k16 << 4) >> g_shift;
            float s = __half2float(__ldg(&s_row[g]));
            int x_idx = k16 << 1;
            float d = tkm_w8_dot8_f4(make_int2(pw4.x, pw4.y), __ldg(&x_f4[x_idx + 0]));
            d      += tkm_w8_dot8_f4(make_int2(pw4.z, pw4.w), __ldg(&x_f4[x_idx + 1]));
            acc = fmaf(d, s, acc);
        }
    } else {
        for (int k8 = lane; k8 < K8; k8 += 32) {
            int2 pw = __ldg(&w_row[k8]);
            int g = is_pow2 ? ((k8 << 3) >> g_shift) : ((k8 << 3) / group_size);
            float s = __half2float(__ldg(&s_row[g]));
            acc = fmaf(tkm_w8_dot8_f4(pw, __ldg(&x_f4[k8])), s, acc);
        }
    }
    #pragma unroll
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
    int is_pow2 = ((group_size & (group_size - 1)) == 0);
    int g_shift = is_pow2 ? (__ffs(group_size) - 1) : 0;
    int ng = is_pow2 ? (K >> g_shift) : (K / group_size);
    const int2   *w_row = reinterpret_cast<const int2*>(W_q8 + (size_t)n * (size_t)K);
    const __half *s_row = scales + (size_t)n * (size_t)ng;

    if (act_rows == 1) {
        const float4 *x_f4 = reinterpret_cast<const float4*>(X);
        float acc = 0.0f;
        if ((K & 15) == 0 && is_pow2 && group_size >= 16) {
            int K16 = K >> 4;
            const int4 *w_i4 = reinterpret_cast<const int4*>(w_row);
            for (int k16 = lane; k16 < K16; k16 += 32) {
                int4 pw4 = __ldg(&w_i4[k16]);
                int g = (k16 << 4) >> g_shift;
                float s = __half2float(__ldg(&s_row[g]));
                int x_idx = k16 << 1;
                float d = tkm_w8_dot8_f4(make_int2(pw4.x, pw4.y), __ldg(&x_f4[x_idx + 0]));
                d      += tkm_w8_dot8_f4(make_int2(pw4.z, pw4.w), __ldg(&x_f4[x_idx + 1]));
                acc = fmaf(d, s, acc);
            }
        } else {
            for (int k8 = lane; k8 < K8; k8 += 32) {
                int2 pw = __ldg(&w_row[k8]);
                int g = is_pow2 ? ((k8 << 3) >> g_shift) : ((k8 << 3) / group_size);
                float s = __half2float(__ldg(&s_row[g]));
                acc = fmaf(tkm_w8_dot8_f4(pw, __ldg(&x_f4[k8])), s, acc);
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
        if (lane == 0) Y[n] = __float2half(acc);
        return;
    }

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    if ((K & 15) == 0 && is_pow2 && group_size >= 16) {
        int K16 = K >> 4;
        const int4 *w_i4 = reinterpret_cast<const int4*>(w_row);
        for (int k16 = lane; k16 < K16; k16 += 32) {
            int4 pw4 = __ldg(&w_i4[k16]);
            int g = (k16 << 4) >> g_shift;
            float s = __half2float(__ldg(&s_row[g]));
            int x_idx = k16 << 1;
            for (int r = 0; r < act_rows; r++) {
                const float4 *x_f4 = reinterpret_cast<const float4*>(X + (size_t)r * (size_t)K);
                float d = tkm_w8_dot8_f4(make_int2(pw4.x, pw4.y), __ldg(&x_f4[x_idx + 0]));
                d      += tkm_w8_dot8_f4(make_int2(pw4.z, pw4.w), __ldg(&x_f4[x_idx + 1]));
                acc[r] = fmaf(d, s, acc[r]);
            }
        }
    } else {
        for (int k8 = lane; k8 < K8; k8 += 32) {
            int2 pw = __ldg(&w_row[k8]);
            int g = is_pow2 ? ((k8 << 3) >> g_shift) : ((k8 << 3) / group_size);
            float s = __half2float(__ldg(&s_row[g]));
            for (int r = 0; r < act_rows; r++) {
                const float4 *x_f4 = reinterpret_cast<const float4*>(X + (size_t)r * (size_t)K);
                acc[r] = fmaf(tkm_w8_dot8_f4(pw, __ldg(&x_f4[k8])), s, acc[r]);
            }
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
            int safe_e = (be >= 0 && be < E) ? be : 0;
            float safe_w = (be >= 0 && be < E && bm > 0.0f) ? bm : 0.0f;
            out_topk_idx[(size_t)r * (size_t)K_top + (size_t)k] = safe_e;
            out_topk_w[(size_t)r * (size_t)K_top + (size_t)k] = safe_w;
            sum_w += safe_w;
        }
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

__global__ __launch_bounds__(256, 3)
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
    if (K_top > 16) K_top = 16;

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

/* =========================================================================
   Device-Side CUDA-Graph-Safe Grouped WMMA Tensor Core MoE Kernels (sm_75+)
   ========================================================================= */
template <int TRANS_B>
static __device__ __forceinline__ void moe_grouped_wmma_ab_impl(
    const __half * __restrict__ A_grp,
    const __half * __restrict__ B_all,
    const int32_t * __restrict__ grp_off,
    __half * __restrict__ C_grp,
    int E, int N, int K) {
    __shared__ int s_meta[4];
    if (threadIdx.x == 0) {
        int tile_y = (int)blockIdx.y;
        int acc = 0, found_e = -1, found_r0 = 0, found_me = 0, found_ml = 0;
        for (int e = 0; e < E; e++) {
            int r0 = grp_off[e];
            int me = grp_off[e + 1] - r0;
            int nt = (me + 31) >> 5;
            if (tile_y < acc + nt) {
                found_e  = e;
                found_r0 = r0;
                found_me = me;
                found_ml = (tile_y - acc) << 5;
                break;
            }
            acc += nt;
        }
        s_meta[0] = found_e;
        s_meta[1] = found_r0;
        s_meta[2] = found_me;
        s_meta[3] = found_ml;
    }
    __syncthreads();
    int e = s_meta[0];
    if (e < 0) return;
    int r0 = s_meta[1], m_e = s_meta[2], m0 = s_meta[3];
    int n0 = (int)blockIdx.x * 32;
    if (n0 >= N) return;

    const __half *A_e = A_grp + (size_t)r0 * (size_t)K;
    const __half *B_e = B_all + (size_t)e * (size_t)K * (size_t)N;
    __half       *C_e = C_grp + (size_t)r0 * (size_t)N;

    alignas(16) __shared__ union {
        struct {
            __half a[32][40];
            __half b[32][40];
        } ab;
        float c[32][36];
    } smem;

    const int tid = (int)threadIdx.x;
    const int r   = tid >> 2;
    const int c8  = (tid & 3) << 3;
    const int wid = tid >> 5;
    const int wm  = (wid >> 1) * 16;
    const int wn  = (wid & 1) * 16;
    const __half zero_h = __float2half(0.0f);

    const bool a_vec = ((((uintptr_t)A_e) & 15u) == 0u) && ((K & 7) == 0);
    const bool b_vec = (TRANS_B == 0)
        ? (((((uintptr_t)B_e) & 15u) == 0u) && ((N & 7) == 0))
        : (((((uintptr_t)B_e) & 15u) == 0u) && ((K & 7) == 0));

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_f;
    wmma::fill_fragment(acc_f, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            const int gm = m0 + r;
            const int gk = k0 + c8;
            if (a_vec && gm < m_e && (gk + 8) <= K) {
                *reinterpret_cast<uint4 *>(&smem.ab.a[r][c8]) =
                    __ldg(reinterpret_cast<const uint4 *>(&A_e[(size_t)gm * (size_t)K + (size_t)gk]));
            } else if (gm >= m_e || gk >= K) {
                *reinterpret_cast<uint4 *>(&smem.ab.a[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int gkj = gk + j;
                    smem.ab.a[r][c8 + j] = (gkj < K)
                        ? __ldg(&A_e[(size_t)gm * (size_t)K + (size_t)gkj]) : zero_h;
                }
            }
        }
        if (TRANS_B == 0) {
            const int gk = k0 + r;
            const int gn = n0 + c8;
            if (b_vec && gk < K && (gn + 8) <= N) {
                *reinterpret_cast<uint4 *>(&smem.ab.b[r][c8]) =
                    __ldg(reinterpret_cast<const uint4 *>(&B_e[(size_t)gk * (size_t)N + (size_t)gn]));
            } else if (gk >= K || gn >= N) {
                *reinterpret_cast<uint4 *>(&smem.ab.b[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int gnj = gn + j;
                    smem.ab.b[r][c8 + j] = (gnj < N)
                        ? __ldg(&B_e[(size_t)gk * (size_t)N + (size_t)gnj]) : zero_h;
                }
            }
        } else {
            const int gn = n0 + r;
            const int gk = k0 + c8;
            if (b_vec && gn < N && (gk + 8) <= K) {
                *reinterpret_cast<uint4 *>(&smem.ab.b[r][c8]) =
                    __ldg(reinterpret_cast<const uint4 *>(&B_e[(size_t)gn * (size_t)K + (size_t)gk]));
            } else if (gn >= N || gk >= K) {
                *reinterpret_cast<uint4 *>(&smem.ab.b[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int gkj = gk + j;
                    smem.ab.b[r][c8 + j] = (gkj < K)
                        ? __ldg(&B_e[(size_t)gn * (size_t)K + (size_t)gkj]) : zero_h;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &smem.ab.a[wm][ks], 40);
            if (TRANS_B == 0) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, &smem.ab.b[ks][wn], 40);
                wmma::mma_sync(acc_f, fa, fb, acc_f);
            } else {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &smem.ab.b[wn][ks], 40);
                wmma::mma_sync(acc_f, fa, fb, acc_f);
            }
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.c[wm][wn], acc_f, 36, wmma::mem_row_major);
    __syncthreads();
    const bool c_vec = ((((uintptr_t)C_e) & 15u) == 0u) && ((N & 7) == 0);
    {
        const int gm = m0 + r;
        const int gn = n0 + c8;
        if (gm < m_e) {
            if (c_vec && (gn + 8) <= N) {
                union { __half2 h[4]; uint4 u; } pack;
                pack.h[0] = __floats2half2_rn(smem.c[r][c8 + 0], smem.c[r][c8 + 1]);
                pack.h[1] = __floats2half2_rn(smem.c[r][c8 + 2], smem.c[r][c8 + 3]);
                pack.h[2] = __floats2half2_rn(smem.c[r][c8 + 4], smem.c[r][c8 + 5]);
                pack.h[3] = __floats2half2_rn(smem.c[r][c8 + 6], smem.c[r][c8 + 7]);
                *reinterpret_cast<uint4 *>(&C_e[(size_t)gm * (size_t)N + (size_t)gn]) = pack.u;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    if (gn + j < N) {
                        C_e[(size_t)gm * (size_t)N + (size_t)(gn + j)] = __float2half(smem.c[r][c8 + j]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_moe_grouped_wmma_ab_nn_f16(const __half * __restrict__ A_grp,
                                  const __half * __restrict__ B_all,
                                  const int32_t * __restrict__ grp_off,
                                  __half * __restrict__ C_grp,
                                  int E, int N, int K) {
    moe_grouped_wmma_ab_impl<0>(A_grp, B_all, grp_off, C_grp, E, N, K);
}

__global__ __launch_bounds__(128, 4)
void k_moe_grouped_wmma_ab_nt_f16(const __half * __restrict__ A_grp,
                                  const __half * __restrict__ B_all,
                                  const int32_t * __restrict__ grp_off,
                                  __half * __restrict__ C_grp,
                                  int E, int N, int K) {
    moe_grouped_wmma_ab_impl<1>(A_grp, B_all, grp_off, C_grp, E, N, K);
}

/* dW[e][M, N] += A_grp[e][m_e, M]^T @ B_grp[e][m_e, N], grid=((N+31)/32, (M+31)/32, E), blk=128. */
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_wmma_atb_f32(const __half * __restrict__ A_grp,
                                const __half * __restrict__ B_grp,
                                const int32_t * __restrict__ grp_off,
                                float * __restrict__ dW_all,
                                int M, int N) {
    int e  = (int)blockIdx.z;
    int m0 = (int)blockIdx.y * 32;
    int n0 = (int)blockIdx.x * 32;
    if (m0 >= M || n0 >= N) return;

    int r0  = grp_off[e];
    int m_e = grp_off[e + 1] - r0;
    if (m_e <= 0) return;

    const __half *A_e = A_grp + (size_t)r0 * (size_t)M;
    const __half *B_e = B_grp + (size_t)r0 * (size_t)N;
    float *dW_e = dW_all + (size_t)e * (size_t)M * (size_t)N;

    alignas(16) __shared__ union {
        struct {
            __half a[32][40];
            __half b[32][40];
        } ab;
        float c[32][36];
    } smem;

    const int tid = (int)threadIdx.x;
    const int r   = tid >> 2;
    const int c8  = (tid & 3) << 3;
    const int wid = tid >> 5;
    const int wm  = (wid >> 1) * 16;
    const int wn  = (wid & 1) * 16;
    const __half zero_h = __float2half(0.0f);

    const bool a_vec = ((((uintptr_t)A_e) & 15u) == 0u) && ((M & 7) == 0);
    const bool b_vec = ((((uintptr_t)B_e) & 15u) == 0u) && ((N & 7) == 0);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_f;
    wmma::fill_fragment(acc_f, 0.0f);

    for (int k0 = 0; k0 < m_e; k0 += 32) {
        const int gk = k0 + r;
        {
            const int gm = m0 + c8;
            if (a_vec && gk < m_e && (gm + 8) <= M) {
                *reinterpret_cast<uint4 *>(&smem.ab.a[r][c8]) =
                    __ldg(reinterpret_cast<const uint4 *>(&A_e[(size_t)gk * (size_t)M + (size_t)gm]));
            } else if (gk >= m_e || gm >= M) {
                *reinterpret_cast<uint4 *>(&smem.ab.a[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int gmj = gm + j;
                    smem.ab.a[r][c8 + j] = (gmj < M)
                        ? __ldg(&A_e[(size_t)gk * (size_t)M + (size_t)gmj]) : zero_h;
                }
            }
        }
        {
            const int gn = n0 + c8;
            if (b_vec && gk < m_e && (gn + 8) <= N) {
                *reinterpret_cast<uint4 *>(&smem.ab.b[r][c8]) =
                    __ldg(reinterpret_cast<const uint4 *>(&B_e[(size_t)gk * (size_t)N + (size_t)gn]));
            } else if (gk >= m_e || gn >= N) {
                *reinterpret_cast<uint4 *>(&smem.ab.b[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int gnj = gn + j;
                    smem.ab.b[r][c8 + j] = (gnj < N)
                        ? __ldg(&B_e[(size_t)gk * (size_t)N + (size_t)gnj]) : zero_h;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
            wmma::load_matrix_sync(fa, &smem.ab.a[ks][wm], 40);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fb, &smem.ab.b[ks][wn], 40);
            wmma::mma_sync(acc_f, fa, fb, acc_f);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.c[wm][wn], acc_f, 36, wmma::mem_row_major);
    __syncthreads();
    #pragma unroll
    for (int idx = threadIdx.x; idx < 1024; idx += 128) {
        int rr = idx >> 5, cc = idx & 31;
        int gm = m0 + rr, gn = n0 + cc;
        if (gm < M && gn < N) {
            dW_e[(size_t)gm * (size_t)N + (size_t)gn] += smem.c[rr][cc];
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_group_gather_dout_w_h(const __half * __restrict__ dOut,
                                 const int32_t * __restrict__ grp_rk,
                                 const float * __restrict__ topk_w,
                                 __half * __restrict__ grp_dout_w,
                                 int total_rk, int C, int K_top) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_rk * C) return;
    int pos = idx / C;
    int c   = idx % C;
    int rk  = grp_rk[pos];
    int r   = rk / K_top;
    float w = __ldg(&topk_w[rk]);
    float dy = __half2float(__ldg(&dOut[(size_t)r * (size_t)C + (size_t)c]));
    grp_dout_w[idx] = __float2half(w * dy);
}

__global__ __launch_bounds__(256, 4)
void k_moe_grouped_swiglu_bwd_h(const __half * __restrict__ grp_dh,
                                const int32_t * __restrict__ grp_rk,
                                const float * __restrict__ ungrp_uv,
                                __half * __restrict__ grp_duv,
                                int total_rk, int D) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_rk * D) return;
    int pos = idx / D;
    int d   = idx % D;
    int rk  = grp_rk[pos];
    float dh = __half2float(__ldg(&grp_dh[idx]));
    float u  = __ldg(&ungrp_uv[(size_t)rk * (size_t)(2 * D) + (size_t)d]);
    float v  = __ldg(&ungrp_uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)]);
    float sig = 1.0f / (1.0f + __expf(-u));
    float silu_u  = u * sig;
    float dsilu_u = sig * (1.0f + u * (1.0f - sig));
    grp_duv[(size_t)pos * (size_t)(2 * D) + (size_t)d]       = __float2half(dh * v * dsilu_u);
    grp_duv[(size_t)pos * (size_t)(2 * D) + (size_t)(D + d)] = __float2half(dh * silu_u);
}

__global__ __launch_bounds__(256, 4)
void k_moe_grouped_scatter_dx_h(const __half * __restrict__ grp_dx,
                                const int32_t * __restrict__ rk_to_pos,
                                const __half * __restrict__ W_router,
                                const float * __restrict__ dg,
                                __half * __restrict__ dIn,
                                int rows, int C, int E, int K_top) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * C) return;
    int r = idx / C;
    int c = idx % C;
    float acc = 0.0f;
    const __half *wr = W_router + (size_t)c * (size_t)E;
    const float *dgr = dg + (size_t)r * (size_t)E;
    for (int e = 0; e < E; e++) {
        acc = fmaf(dgr[e], __half2float(__ldg(&wr[e])), acc);
    }
    for (int m = 0; m < K_top; m++) {
        int pos = rk_to_pos[(size_t)r * (size_t)K_top + (size_t)m];
        acc += __half2float(__ldg(&grp_dx[(size_t)pos * (size_t)C + (size_t)c]));
    }
    dIn[idx] = __float2half(__half2float(dIn[idx]) + acc);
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
                              int denom_rows_arg, int is_bf16) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane        = threadIdx.x & 31;
    int r           = blockIdx.x * 8 + warp_in_blk;
    if (r >= rows) return;

    int lbl = labels_i32 ? labels_i32[r] : (labels_u8 ? (int)labels_u8[r] : 0);
    const __half *z_row = logits + (size_t)r * cols;
    __half *dz_row = dlogits ? (dlogits + (size_t)r * cols) : NULL;

    if (!is_eval && (lbl < 0 || lbl >= cols)) {
        if (dz_row) {
            for (int c = lane; c < cols; c += 32) tkm_st_act(&dz_row[c], 0.0f, is_bf16);
        }
        return;
    }

    float mx = -1e30f;
    int pred = cols;
    for (int c = lane; c < cols; c += 32) {
        float v = tkm_ld_act(&z_row[c], is_bf16);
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
    for (int c = lane; c < cols; c += 32) sum += expf(tkm_ld_act(&z_row[c], is_bf16) - mx);
    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, m);

    int denom_rows = (d_valid_cnt != NULL) ? (*d_valid_cnt) : denom_rows_arg;
    float inv_rows = 1.0f / (float)(denom_rows > 0 ? denom_rows : 1);
    float lscale   = (d_loss_scale != NULL) ? (*d_loss_scale) : 1.0f;

    float inv_sum = 1.0f / sum;
    float raw_target_prob = expf(tkm_ld_act(&z_row[lbl], is_bf16) - mx) * inv_sum;
    float target_prob = (raw_target_prob < 1e-7f) ? 1e-7f : raw_target_prob;
    float one_minus_p = (raw_target_prob > 1.0f) ? 0.0f : (1.0f - raw_target_prob);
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
            float prob = expf(tkm_ld_act(&z_row[c], is_bf16) - mx) * inv_sum;
            brier_dot += prob * (prob - (c == lbl ? 1.0f : 0.0f));
        }
        for (int m = 16; m >= 1; m >>= 1) brier_dot += __shfl_xor_sync(0xffffffff, brier_dot, m);
    }

    if (lane == 0 && loss_acc) {
        if (loss_kind == 0) {
            float log_py = (tkm_ld_act(&z_row[lbl], is_bf16) - mx) - logf(sum);
            atomicAdd(loss_acc, -log_py * inv_rows);
        } else if (loss_kind == 1) {
            atomicAdd(loss_acc, -focal_weight * logf(target_prob) * inv_rows);
        }
    }

    float out_scale = inv_rows * lscale;
    float mse_row_sum = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float prob = expf(tkm_ld_act(&z_row[c], is_bf16) - mx) * inv_sum;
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
        if (dz_row) {
            tkm_st_act(&dz_row[c], grad * out_scale, is_bf16);
        }
    }
    if (loss_kind == 2 && loss_acc) {
        for (int m = 16; m >= 1; m >>= 1) mse_row_sum += __shfl_xor_sync(0xffffffff, mse_row_sum, m);
        if (lane == 0) atomicAdd(loss_acc, (mse_row_sum / (float)cols) * inv_rows);
    }
}

/* =========================================================================
   v14.3.1: 1-CTA-per-row Vectorized 2-Pass Online Softmax Loss (cols >= 256)
   - Saturates SMs on chunked LLM vocab heads (e.g. cur=128 rows -> 128 CTAs).
   - 128-bit uint4 (8x half/bf16) loads/stores + 2-pass online softmax (eliminates
     full DRAM pass 2) + zero inner-loop divisions + empty-lane NaN guard.
   ========================================================================= */
template <typename ActT>
static __device__ __forceinline__ float tkm_sm_ld1(const ActT *p);
template <>
__device__ __forceinline__ float tkm_sm_ld1<__half>(const __half *p) {
    return __half2float(__ldg(p));
}
template <>
__device__ __forceinline__ float tkm_sm_ld1<__nv_bfloat16>(const __nv_bfloat16 *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(__ldg(p));
#else
    uint32_t bits = (uint32_t)__ldg(reinterpret_cast<const uint16_t *>(p)) << 16;
    return __uint_as_float(bits);
#endif
}

template <typename ActT>
static __device__ __forceinline__ void tkm_sm_st1(ActT *p, float v);
template <>
__device__ __forceinline__ void tkm_sm_st1<__half>(__half *p, float v) {
    *p = __float2half_rn(v);
}
template <>
__device__ __forceinline__ void tkm_sm_st1<__nv_bfloat16>(__nv_bfloat16 *p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *p = __float2bfloat16_rn(v);
#else
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    *reinterpret_cast<uint16_t *>(p) = (uint16_t)(u >> 16);
#endif
}

template <typename ActT>
static __device__ __forceinline__ void tkm_sm_u4_to_f8(uint4 u, float v[8]);
template <>
__device__ __forceinline__ void tkm_sm_u4_to_f8<__half>(uint4 u, float v[8]) {
    union { uint4 u; __half2 h[4]; } pk;
    pk.u = u;
    float2 f0 = __half22float2(pk.h[0]);
    float2 f1 = __half22float2(pk.h[1]);
    float2 f2 = __half22float2(pk.h[2]);
    float2 f3 = __half22float2(pk.h[3]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}
template <>
__device__ __forceinline__ void tkm_sm_u4_to_f8<__nv_bfloat16>(uint4 u, float v[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union { uint4 u; __nv_bfloat162 h[4]; } pk;
    pk.u = u;
    float2 f0 = __bfloat1622float2(pk.h[0]);
    float2 f1 = __bfloat1622float2(pk.h[1]);
    float2 f2 = __bfloat1622float2(pk.h[2]);
    float2 f3 = __bfloat1622float2(pk.h[3]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
#else
    union { uint4 u; uint16_t b[8]; } pk;
    pk.u = u;
    #pragma unroll
    for (int j = 0; j < 8; j++) v[j] = __uint_as_float((uint32_t)pk.b[j] << 16);
#endif
}

template <typename ActT>
static __device__ __forceinline__ uint4 tkm_sm_f8_to_u4(const float v[8]);
template <>
__device__ __forceinline__ uint4 tkm_sm_f8_to_u4<__half>(const float v[8]) {
    union { uint4 u; __half2 h[4]; } pk;
    pk.h[0] = __floats2half2_rn(v[0], v[1]);
    pk.h[1] = __floats2half2_rn(v[2], v[3]);
    pk.h[2] = __floats2half2_rn(v[4], v[5]);
    pk.h[3] = __floats2half2_rn(v[6], v[7]);
    return pk.u;
}
template <>
__device__ __forceinline__ uint4 tkm_sm_f8_to_u4<__nv_bfloat16>(const float v[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union { uint4 u; __nv_bfloat162 h[4]; } pk;
    pk.h[0] = __floats2bfloat162_rn(v[0], v[1]);
    pk.h[1] = __floats2bfloat162_rn(v[2], v[3]);
    pk.h[2] = __floats2bfloat162_rn(v[4], v[5]);
    pk.h[3] = __floats2bfloat162_rn(v[6], v[7]);
    return pk.u;
#else
    union { uint4 u; uint16_t b[8]; } pk;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        uint32_t u32 = __float_as_uint(v[j]);
        uint32_t lsb = (u32 >> 16) & 1u;
        u32 += 0x7fffu + lsb;
        pk.b[j] = (uint16_t)(u32 >> 16);
    }
    return pk.u;
#endif
}

static __device__ __forceinline__ void tkm_online_sm_step(float &mx, int &pred, float &sum, float v, int c) {
    if (sum == 0.0f) {
        mx = v; pred = c; sum = 1.0f;
    } else if (v > mx) {
        sum = sum * expf(mx - v) + 1.0f;
        mx = v; pred = c;
    } else {
        if (v == mx && c < pred) pred = c;
        sum += expf(v - mx);
    }
}

static __device__ __forceinline__ void tkm_online_sm_merge(float &mx, int &pred, float &sum,
                                                           float omx, int opd, float osum) {
    if (!(osum == 0.0f)) {
        if (sum == 0.0f) {
            mx = omx; pred = opd; sum = osum;
        } else {
            float nmx = (omx > mx) ? omx : mx;
            int npd = (omx > mx || (omx == mx && opd < pred)) ? opd : pred;
            sum = sum * expf(mx - nmx) + osum * expf(omx - nmx);
            mx = nmx;
            pred = npd;
        }
    }
}

template <typename ActT>
__global__ __launch_bounds__(256, 4)
static void k_softmax_loss_cta_fwd_bwd_t(const ActT * __restrict__ logits,
                                         const uint8_t * __restrict__ labels_u8,
                                         const int32_t * __restrict__ labels_i32,
                                         const int * __restrict__ d_valid_cnt,
                                         const float * __restrict__ d_loss_scale,
                                         ActT * __restrict__ dlogits,
                                         float * __restrict__ loss_acc,
                                         int * __restrict__ corr_acc,
                                         int rows, int cols, int is_eval,
                                         int valid_rows, int loss_kind, float gamma,
                                         int denom_rows_arg) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    int lbl = labels_i32 ? labels_i32[r] : (labels_u8 ? (int)labels_u8[r] : 0);
    const ActT *z_row = logits + (size_t)r * (size_t)cols;
    ActT *dz_row = dlogits ? (dlogits + (size_t)r * (size_t)cols) : NULL;

    int vec_in  = (((uintptr_t)z_row & 15u) == 0u) && ((cols & 7) == 0);
    int vec_out = dz_row && (((uintptr_t)dz_row & 15u) == 0u) && ((cols & 7) == 0);

    if (!is_eval && (lbl < 0 || lbl >= cols)) {
        if (dz_row) {
            if (vec_out) {
                uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 *dz_u4 = reinterpret_cast<uint4 *>(dz_row);
                int cols8 = cols >> 3;
                for (int c8 = tid; c8 < cols8; c8 += 256) dz_u4[c8] = zero4;
            } else {
                for (int c = tid; c < cols; c += 256) tkm_sm_st1<ActT>(&dz_row[c], 0.0f);
            }
        }
        return;
    }

    __shared__ float s_mx[8];
    __shared__ int   s_pred[8];
    __shared__ float s_sum[8];

    /* Pass 1: Online Softmax (max + argmax + exp-sum in a single DRAM read pass) */
    float mx = -1e30f;
    int pred = cols;
    float sum = 0.0f;

    if (vec_in) {
        const uint4 *z_u4 = reinterpret_cast<const uint4 *>(z_row);
        int cols8 = cols >> 3;
        for (int c8 = tid; c8 < cols8; c8 += 256) {
            float v[8];
            tkm_sm_u4_to_f8<ActT>(__ldg(&z_u4[c8]), v);
            int c0 = c8 << 3;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                tkm_online_sm_step(mx, pred, sum, v[j], c0 + j);
            }
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            tkm_online_sm_step(mx, pred, sum, tkm_sm_ld1<ActT>(&z_row[c]), c);
        }
    }

    /* Warp-level online softmax reduction */
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        float omx  = __shfl_xor_sync(0xffffffffu, mx, m);
        int   opd  = __shfl_xor_sync(0xffffffffu, pred, m);
        float osum = __shfl_xor_sync(0xffffffffu, sum, m);
        tkm_online_sm_merge(mx, pred, sum, omx, opd, osum);
    }
    if (lane == 0) {
        s_mx[wid]   = mx;
        s_pred[wid] = pred;
        s_sum[wid]  = sum;
    }
    __syncthreads();

    if (wid == 0) {
        float wmx  = (lane < 8) ? s_mx[lane]   : -1e30f;
        int   wpd  = (lane < 8) ? s_pred[lane] : cols;
        float wsum = (lane < 8) ? s_sum[lane]  : 0.0f;
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) {
            float omx  = __shfl_xor_sync(0xffffffffu, wmx, m);
            int   opd  = __shfl_xor_sync(0xffffffffu, wpd, m);
            float osum = __shfl_xor_sync(0xffffffffu, wsum, m);
            tkm_online_sm_merge(wmx, wpd, wsum, omx, opd, osum);
        }
        if (lane == 0) {
            s_mx[0]   = wmx;
            s_pred[0] = (wpd >= cols) ? 0 : wpd;
            s_sum[0]  = wsum;
        }
    }
    __syncthreads();

    mx   = s_mx[0];
    pred = s_pred[0];
    sum  = s_sum[0];

    if (tid == 0 && corr_acc && (!is_eval || r < valid_rows) && lbl >= 0 && lbl < cols && pred == lbl) {
        atomicAdd(corr_acc, 1);
    }
    if (is_eval) return;

    int denom_rows = (d_valid_cnt != NULL) ? (*d_valid_cnt) : denom_rows_arg;
    float inv_rows = 1.0f / (float)(denom_rows > 0 ? denom_rows : 1);
    float lscale   = (d_loss_scale != NULL) ? (*d_loss_scale) : 1.0f;
    float inv_sum  = 1.0f / sum;
    float out_scale = inv_rows * lscale;

    /* Fast path: Standard Cross-Entropy (loss_kind == 0) */
    if (loss_kind == 0) {
        if (tid == 0 && loss_acc) {
            float log_py = (tkm_sm_ld1<ActT>(&z_row[lbl]) - mx) - logf(sum);
            atomicAdd(loss_acc, -log_py * inv_rows);
        }
        if (!dz_row) return;
        float prob_scale = inv_sum * out_scale;
        if (vec_in && vec_out) {
            const uint4 *z_u4 = reinterpret_cast<const uint4 *>(z_row);
            uint4 *dz_u4 = reinterpret_cast<uint4 *>(dz_row);
            int cols8 = cols >> 3;
            for (int c8 = tid; c8 < cols8; c8 += 256) {
                float v[8], g[8];
                tkm_sm_u4_to_f8<ActT>(__ldg(&z_u4[c8]), v);
                #pragma unroll
                for (int j = 0; j < 8; j++) g[j] = expf(v[j] - mx) * prob_scale;
                int c0 = c8 << 3;
                if ((unsigned int)(lbl - c0) < 8u) {
                    g[lbl - c0] -= out_scale;
                }
                dz_u4[c8] = tkm_sm_f8_to_u4<ActT>(g);
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                float grad = expf(tkm_sm_ld1<ActT>(&z_row[c]) - mx) * prob_scale;
                if (c == lbl) grad -= out_scale;
                tkm_sm_st1<ActT>(&dz_row[c], grad);
            }
        }
        return;
    }

    /* Focal (loss_kind == 1) & MSE/Brier (loss_kind == 2) */
    float raw_target_prob = expf(tkm_sm_ld1<ActT>(&z_row[lbl]) - mx) * inv_sum;
    float target_prob = (raw_target_prob < 1e-7f) ? 1e-7f : raw_target_prob;
    float one_minus_p = (raw_target_prob > 1.0f) ? 0.0f : (1.0f - raw_target_prob);
    float focal_weight = powf(one_minus_p, gamma);
    float focal_grad_scale = 1.0f;
    if (loss_kind == 1) {
        focal_grad_scale = (one_minus_p <= 1e-7f)
            ? 0.0f
            : (focal_weight - gamma * target_prob * powf(one_minus_p, gamma - 1.0f) * logf(target_prob));
        if (tid == 0 && loss_acc) {
            atomicAdd(loss_acc, -focal_weight * logf(target_prob) * inv_rows);
        }
        if (!dz_row) return;
        float fscale = focal_grad_scale * out_scale;
        float prob_scale = inv_sum * fscale;
        if (vec_in && vec_out) {
            const uint4 *z_u4 = reinterpret_cast<const uint4 *>(z_row);
            uint4 *dz_u4 = reinterpret_cast<uint4 *>(dz_row);
            int cols8 = cols >> 3;
            for (int c8 = tid; c8 < cols8; c8 += 256) {
                float v[8], g[8];
                tkm_sm_u4_to_f8<ActT>(__ldg(&z_u4[c8]), v);
                #pragma unroll
                for (int j = 0; j < 8; j++) g[j] = expf(v[j] - mx) * prob_scale;
                int c0 = c8 << 3;
                if ((unsigned int)(lbl - c0) < 8u) g[lbl - c0] -= fscale;
                dz_u4[c8] = tkm_sm_f8_to_u4<ActT>(g);
            }
        } else {
            for (int c = tid; c < cols; c += 256) {
                float grad = expf(tkm_sm_ld1<ActT>(&z_row[c]) - mx) * prob_scale;
                if (c == lbl) grad -= fscale;
                tkm_sm_st1<ActT>(&dz_row[c], grad);
            }
        }
        return;
    }

    /* loss_kind == 2 (MSE / Brier) */
    float brier_dot = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        float prob = expf(tkm_sm_ld1<ActT>(&z_row[c]) - mx) * inv_sum;
        brier_dot += prob * (prob - (c == lbl ? 1.0f : 0.0f));
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) brier_dot += __shfl_xor_sync(0xffffffffu, brier_dot, m);
    __syncthreads();
    if (lane == 0) s_sum[wid] = brier_dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) s_sum[0] = v;
    }
    __syncthreads();
    brier_dot = s_sum[0];
    __syncthreads();

    float mse_row_sum = 0.0f;
    float mse_scale = (2.0f / (float)cols) * out_scale;
    for (int c = tid; c < cols; c += 256) {
        float prob = expf(tkm_sm_ld1<ActT>(&z_row[c]) - mx) * inv_sum;
        float diff = prob - (c == lbl ? 1.0f : 0.0f);
        mse_row_sum += diff * diff;
        if (dz_row) tkm_sm_st1<ActT>(&dz_row[c], mse_scale * prob * (diff - brier_dot));
    }
    if (loss_acc) {
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) mse_row_sum += __shfl_xor_sync(0xffffffffu, mse_row_sum, m);
        if (lane == 0) s_sum[wid] = mse_row_sum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) atomicAdd(loss_acc, (v / (float)cols) * inv_rows);
        }
    }
}

void tkm_launch_softmax_loss_fwd_bwd(const __half *logits,
                                     const uint8_t *labels_u8,
                                     const int32_t *labels_i32,
                                     const int *d_valid_cnt,
                                     const float *d_loss_scale,
                                     __half *dlogits,
                                     float *loss_acc,
                                     int *corr_acc,
                                     int rows, int cols, int is_eval,
                                     int valid_rows, int loss_kind, float gamma,
                                     int denom_rows_arg, int is_bf16,
                                     cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols >= 256) {
        if (is_bf16) {
            k_softmax_loss_cta_fwd_bwd_t<__nv_bfloat16><<<rows, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(logits),
                labels_u8, labels_i32, d_valid_cnt, d_loss_scale,
                reinterpret_cast<__nv_bfloat16 *>(dlogits),
                loss_acc, corr_acc, rows, cols, is_eval,
                valid_rows, loss_kind, gamma, denom_rows_arg);
        } else {
            k_softmax_loss_cta_fwd_bwd_t<__half><<<rows, 256, 0, stream>>>(
                logits, labels_u8, labels_i32, d_valid_cnt, d_loss_scale,
                dlogits, loss_acc, corr_acc, rows, cols, is_eval,
                valid_rows, loss_kind, gamma, denom_rows_arg);
        }
    } else {
        k_softmax_loss_fwd_bwd_h<<<(rows + 7) / 8, 256, 0, stream>>>(
            logits, labels_u8, labels_i32, d_valid_cnt, d_loss_scale,
            dlogits, loss_acc, corr_acc, rows, cols, is_eval,
            valid_rows, loss_kind, gamma, denom_rows_arg, is_bf16);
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
                                         int rows, int cols, int is_bf16) {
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
            for (int c = lane; c < cols; c += 32) tkm_st_act(&dz_row[c], 0.0f, is_bf16);
        }
        return;
    }

    float mx = -1e30f;
    for (int c = lane; c < cols; c += 32) {
        float v = tkm_ld_act(&z_row[c], is_bf16);
        if (v > mx) mx = v;
    }
    for (int m = 16; m >= 1; m >>= 1) {
        float omx = __shfl_xor_sync(0xffffffffu, mx, m);
        if (omx > mx) mx = omx;
    }

    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) sum += expf(tkm_ld_act(&z_row[c], is_bf16) - mx);
    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);

    float log_p = (tkm_ld_act(&z_row[lbl], is_bf16) - mx) - logf(fmaxf(sum, 1e-30f));
    if (out_logprobs && lane == 0) out_logprobs[r] = log_p;

    if (dz_row && row_weights) {
        float w = row_weights[r];
        float ls = d_loss_scale ? (*d_loss_scale) : 1.0f;
        if (loss_acc && lane == 0) atomicAdd(loss_acc, -w * log_p);
        for (int c = lane; c < cols; c += 32) {
            float prob = expf(tkm_ld_act(&z_row[c], is_bf16) - mx) / fmaxf(sum, 1e-30f);
            float target = (c == lbl) ? 1.0f : 0.0f;
            tkm_st_act(&dz_row[c], (prob - target) * w * ls, is_bf16);
        }
    }
}

/* =========================================================================
   v13.0.0 FP8 (E4M3FN / E5M2) Storage, Dequantization & sm_89+ cublasLt Path
   ========================================================================= */
__global__ void k_fp8_init_default(uint8_t * __restrict__ w_fp8, float * __restrict__ d_scale,
                                   float * __restrict__ d_row_scales, int K, int N,
                                   int is_e5m2, float init_scale) {
    size_t total = (size_t)K * (size_t)N;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0 && d_scale) *d_scale = (init_scale > 0.0f) ? init_scale : 1.0f;
    if (idx < (size_t)N && d_row_scales) d_row_scales[idx] = 1.0f;
    if (idx >= total) return;
    /* Deterministic pseudo-random init in [-1, 1] scaled by init_scale */
    uint32_t h = (uint32_t)idx * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float u = ((float)(h & 0xFFFFu) / 32767.5f) - 1.0f;
    w_fp8[idx] = tkm_f32_to_fp8(u, is_e5m2);
}

/* Dequantize W_fp8[N, K] (row-major out_dim x in_dim) into column-tile [K, n_tile]
   in row-major layout out_act[k * n_tile + n_local] matching cublasGemmEx(OP_N, OP_N) */
__global__ __launch_bounds__(256, 4)
void k_fp8_dequant_tile(const uint8_t * __restrict__ w_fp8,
                        const float * __restrict__ d_scale,
                        const float * __restrict__ d_row_scales,
                        __half * __restrict__ out_act,
                        int K, int N, int n_start, int n_tile,
                        int is_e5m2, int is_bf16) {
    size_t total = (size_t)K * (size_t)n_tile;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int k = (int)(idx / (size_t)n_tile);
    int nl = (int)(idx - (size_t)k * (size_t)n_tile);
    int n = n_start + nl;
    float t_scale = d_scale ? (*d_scale) : 1.0f;
    float r_scale = d_row_scales ? d_row_scales[n] : 1.0f;
    uint8_t q = w_fp8[(size_t)n * (size_t)K + (size_t)k];
    float val = tkm_fp8_to_f32(q, is_e5m2) * t_scale * r_scale;
    tkm_st_act(&out_act[idx], val, is_bf16);
}

/* Stage 1 of multi-block dynamic FP8 activation quantization (CUDA Graph safe):
   Computes global finite max-abs into d_amax_out (must be zero-initialized before launch).
   Uses IEEE-754 non-negative float bit order for atomicMax. */
__global__ __launch_bounds__(256, 4)
void k_fp8_amax_reduce_act(const __half * __restrict__ in_act,
                           float * __restrict__ d_amax_out,
                           int n_elems, int is_bf16) {
    __shared__ float s_max[8];
    float local_max = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += gridDim.x * blockDim.x) {
        float raw = tkm_ld_act(&in_act[i], is_bf16);
        if (isfinite(raw)) {
            float v = fabsf(raw);
            if (v > local_max) local_max = v;
        }
    }
    for (int m = 16; m >= 1; m >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, local_max, m);
        if (om > local_max) local_max = om;
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? s_max[lane] : 0.0f;
        for (int m = 4; m >= 1; m >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, m);
            if (om > bm) bm = om;
        }
        if (lane == 0 && d_amax_out && bm > 0.0f && isfinite(bm)) {
            atomicMax(reinterpret_cast<unsigned int*>(d_amax_out), __float_as_uint(bm));
        }
    }
}

/* Stage 2 of multi-block dynamic FP8 E4M3 activation quantization:
   Reads global finite amax from d_act_scale_pair[1], writes E4M3 scale to d_act_scale_pair[0]
   (zero data race across blocks), and quantizes all activations in parallel (non-finite -> 0). */
__global__ __launch_bounds__(256, 4)
void k_fp8_quantize_act_scaled(const __half * __restrict__ in_act,
                               uint8_t * __restrict__ out_fp8,
                               float * __restrict__ d_act_scale_pair,
                               int n_elems, int is_bf16) {
    float amax = d_act_scale_pair ? d_act_scale_pair[1] : 0.0f;
    float sc = (isfinite(amax) && amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_act_scale_pair) {
        d_act_scale_pair[0] = sc;
    }
    float inv_sc = 1.0f / sc;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += gridDim.x * blockDim.x) {
        float raw = tkm_ld_act(&in_act[i], is_bf16);
        float v = isfinite(raw) ? (raw * inv_sc) : 0.0f;
        out_fp8[i] = tkm_f32_to_fp8(v, 0);
    }
}

/* Post-GEMM per-output-channel row scale epilogue for cublasLt FP8 path,
   guaranteeing exact parity with k_fp8_dequant_tile when d_W_fp8_row_scales != 1.0f. */
__global__ __launch_bounds__(256, 4)
void k_fp8_apply_row_scales(__half * __restrict__ out_act,
                            const float * __restrict__ d_row_scales,
                            int rows, int N_out, int is_bf16) {
    size_t total = (size_t)rows * (size_t)N_out;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = (int)(idx % (size_t)N_out);
        float rs = d_row_scales[col];
        if (rs != 1.0f) {
            float v = tkm_ld_act(&out_act[idx], is_bf16);
            tkm_st_act(&out_act[idx], v * rs, is_bf16);
        }
    }
}

/* sm_89+ Native cublasLtMatmul FP8 Tensor Core GEMM:
   Computes out_act[rows, N_out] = in_act[rows, K] @ W_fp8[N_out, K]^T
   In column-major cuBLAS terms: D[N_out, rows] = W_fp8[K, N_out]^T @ in_fp8[K, rows]
   Strictly adheres to CUDA 13.3 cublasLt.h requirements (TN layout, 16-elem alignment,
   CUBLAS_COMPUTE_32F, CUDA_R_32F scales, A/B device scale pointers, FAST_ACCUM).
   Applies d_W_row_scales post-GEMM so behavior matches k_fp8_dequant_tile for arbitrary row scales.
   Note: activation B matrix is always quantized to E4M3FN (per Ada/Hopper Tensor Core convention).
   Returns 1 if executed natively on sm_89+, 0 to fall back to tiled dequant + cublasGemmEx. */
int tkm_gpu_fp8_cublaslt_gemm(TkmRuntime *rt, const uint8_t *d_W_fp8, const float *d_W_scale,
                              const float *d_W_row_scales, int is_e5m2,
                              const void *d_in_act, void *d_out_act,
                              int rows, int K, int N_out) {
    if (!rt || !rt->cublas_lt || rt->sm_arch < 89) return 0;
    if (rows <= 0 || K <= 0 || N_out <= 0) return 0;
    if ((rows % 16) != 0 || (K % 16) != 0 || (N_out % 16) != 0) return 0;
    size_t act_elems = (size_t)rows * (size_t)K;
    if (act_elems == 0 || act_elems > (size_t)INT_MAX) return 0;
    if (!rt->d_fp8_act_ws || rt->fp8_act_ws_elems < act_elems || !rt->d_fp8_act_scale) return 0;

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t a_desc = NULL, b_desc = NULL, d_desc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    int ok = 0;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    {
        cublasOperation_t op_a = CUBLAS_OP_T;
        cublasOperation_t op_b = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_HOST;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_W_scale, sizeof(d_W_scale)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &rt->d_fp8_act_scale, sizeof(rt->d_fp8_act_scale)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        (void)cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    }

    {
        cudaDataType_t w_type = is_e5m2 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3;
        cudaDataType_t d_type = rt->act_cuda_type;
        if (cublasLtMatrixLayoutCreate(&a_desc, w_type, (uint64_t)K, (uint64_t)N_out, (int64_t)K) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)rows, (int64_t)K) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatrixLayoutCreate(&d_desc, d_type, (uint64_t)N_out, (uint64_t)rows, (int64_t)N_out) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    }

    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    {
        size_t ws_bytes = rt->d_cublas_ws ? rt->cublas_ws_bytes : 0u;
        (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            rt->cublas_lt, desc, a_desc, b_desc, d_desc, d_desc, pref, 1, &heur, &returned);
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            int max_blks = rt->sm_count * 8;
            if (max_blks < 256) max_blks = 256;
            int q_blks = (int)((act_elems + 255) / 256);
            if (q_blks > max_blks) q_blks = max_blks;
            if (q_blks < 1) q_blks = 1;
            CUDA_CHECK(cudaMemsetAsync(rt->d_fp8_act_scale + 1, 0, sizeof(float), rt->stream));
            k_fp8_amax_reduce_act<<<q_blks, 256, 0, rt->stream>>>(
                (const __half*)d_in_act, rt->d_fp8_act_scale + 1, (int)act_elems, is_bf16);
            k_fp8_quantize_act_scaled<<<q_blks, 256, 0, rt->stream>>>(
                (const __half*)d_in_act, rt->d_fp8_act_ws, rt->d_fp8_act_scale,
                (int)act_elems, is_bf16);

            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t ms = cublasLtMatmul(
                rt->cublas_lt, desc,
                &alpha,
                d_W_fp8, a_desc,
                rt->d_fp8_act_ws, b_desc,
                &beta,
                d_out_act, d_desc,
                d_out_act, d_desc,
                &heur.algo,
                rt->d_cublas_ws, ws_bytes,
                rt->stream);
            if (ms == CUBLAS_STATUS_SUCCESS) {
                if (d_W_row_scales) {
                    size_t out_tot = (size_t)rows * (size_t)N_out;
                    int r_blks = (int)((out_tot + 255) / 256);
                    if (r_blks > max_blks) r_blks = max_blks;
                    if (r_blks < 1) r_blks = 1;
                    k_fp8_apply_row_scales<<<r_blks, 256, 0, rt->stream>>>(
                        (__half*)d_out_act, d_W_row_scales, rows, N_out, is_bf16);
                }
                ok = 1;
            }
        }
    }

cleanup:
    if (pref)   cublasLtMatmulPreferenceDestroy(pref);
    if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (desc)   cublasLtMatmulDescDestroy(desc);
    return ok;
}
