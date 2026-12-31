// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_nvrtc.cu -- NVRTC Runtime Compilation, Persistent CUBIN/PTX Cache & PTX Audit */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <dirent.h>
#endif

#include <atomic>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <errno.h>
#include "tkm_gpu_internal.cuh"

static const char *NVRTC_STANDALONE_PRELUDE =
"typedef unsigned char  uint8_t;\n"
"typedef unsigned short uint16_t;\n"
"typedef unsigned int   uint32_t;\n"
"struct __align__(2) __half  { uint16_t x; };\n"
"struct __align__(4) __half2 { uint16_t x, y; };\n"
"__device__ __forceinline__ __half2 __u32_as_h2(uint32_t u) {\n"
"    __half2 r; r.x = (uint16_t)(u & 0xFFFFu); r.y = (uint16_t)(u >> 16); return r;\n"
"}\n"
"__device__ __forceinline__ uint32_t __h2_as_u32(__half2 h) {\n"
"    return ((uint32_t)h.x) | (((uint32_t)h.y) << 16);\n"
"}\n"
"__device__ __forceinline__ __half __ldg(const __half *p) {\n"
"#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)\n"
"    uint16_t v; asm(\"ld.global.nc.u16 %0, [%1];\" : \"=h\"(v) : \"l\"(p)); __half r = {v}; return r;\n"
"#else\n"
"    return *p;\n"
"#endif\n"
"}\n"
"__device__ __forceinline__ __half2 __ldg(const __half2 *p) {\n"
"#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)\n"
"    uint32_t u; asm(\"ld.global.nc.u32 %0, [%1];\" : \"=r\"(u) : \"l\"(p)); return __u32_as_h2(u);\n"
"#else\n"
"    return *p;\n"
"#endif\n"
"}\n"
"__device__ __forceinline__ uint4 __ldg_u4(const uint4 *p) {\n"
"#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)\n"
"    uint4 r; asm(\"ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\" : \"=r\"(r.x), \"=r\"(r.y), \"=r\"(r.z), \"=r\"(r.w) : \"l\"(p)); return r;\n"
"#else\n"
"    return *p;\n"
"#endif\n"
"}\n"
"__device__ __forceinline__ float tkm_sigmoidf(float u) {\n"
"    if (u >= 0.0f) { float e = expf(-u); return 1.0f / (1.0f + e); }\n"
"    float e = expf(u); return e / (1.0f + e);\n"
"}\n"
"__device__ __forceinline__ float tkm_softplusf(float u) {\n"
"    return log1pf(expf(-fabsf(u))) + fmaxf(u, 0.0f);\n"
"}\n"
"#ifdef TKM_USE_BF16\n"
"__device__ __forceinline__ float __half2float(__half h) {\n"
"    return __uint_as_float(((uint32_t)h.x) << 16);\n"
"}\n"
"__device__ __forceinline__ __half __float2half(float f) {\n"
"    __half h;\n"
"#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
"    asm(\"cvt.rn.bf16.f32 %0, %1;\" : \"=h\"(h.x) : \"f\"(f));\n"
"#else\n"
"    uint32_t u = __float_as_uint(f);\n"
"    if ((u & 0x7FFFFFFFu) > 0x7F800000u) { h.x = (uint16_t)((u >> 16) | 0x0040u); }\n"
"    else { uint32_t lsb = (u >> 16) & 1u; h.x = (uint16_t)((u + 0x7FFFu + lsb) >> 16); }\n"
"#endif\n"
"    return h;\n"
"}\n"
"#else\n"
"__device__ __forceinline__ float __half2float(__half h) {\n"
"    float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h.x)); return f;\n"
"}\n"
"__device__ __forceinline__ __half __float2half(float f) {\n"
"    __half h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h.x) : \"f\"(f)); return h;\n"
"}\n"
"#endif\n"
"__device__ __forceinline__ float2 __half22float2(__half2 h) {\n"
"    __half h0 = {h.x}, h1 = {h.y};\n"
"    return make_float2(__half2float(h0), __half2float(h1));\n"
"}\n"
"__device__ __forceinline__ __half2 __float22half2_rn(float2 f) {\n"
"    __half h0 = __float2half(f.x), h1 = __float2half(f.y);\n"
"    __half2 r = {h0.x, h1.x}; return r;\n"
"}\n"
"#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n"
"__device__ __forceinline__ void tkm_mma_m16n8k16_f32(\n"
"    float &d0, float &d1, float &d2, float &d3,\n"
"    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n"
"    uint32_t b0, uint32_t b1,\n"
"    float c0, float c1, float c2, float c3) {\n"
"#ifdef TKM_USE_BF16\n"
"    asm volatile(\n"
"        \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
"        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\"\n"
"        : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n"
"        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n"
"          \"f\"(c0), \"f\"(c1), \"f\"(c2), \"f\"(c3));\n"
"#else\n"
"    asm volatile(\n"
"        \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
"        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\"\n"
"        : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n"
"        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1),\n"
"          \"f\"(c0), \"f\"(c1), \"f\"(c2), \"f\"(c3));\n"
"#endif\n"
"}\n"
"__device__ __forceinline__ uint32_t tkm_pack_h2_u32(__half lo, __half hi) {\n"
"    return ((uint32_t)lo.x) | (((uint32_t)hi.x) << 16);\n"
"}\n"
"__device__ __forceinline__ void tkm_cp_async_cg_16(void *smem_ptr, const void *gmem_ptr) {\n"
"    unsigned long long smem_addr64;\n"
"    asm volatile(\"cvta.to.shared.u64 %0, %1;\" : \"=l\"(smem_addr64) : \"l\"(smem_ptr));\n"
"    unsigned int smem_addr = (unsigned int)smem_addr64;\n"
"    asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\" :: \"r\"(smem_addr), \"l\"(gmem_ptr) : \"memory\");\n"
"}\n"
"__device__ __forceinline__ void tkm_cp_async_commit() {\n"
"    asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n"
"}\n"
"template<int N>\n"
"__device__ __forceinline__ void tkm_cp_async_wait() {\n"
"    asm volatile(\"cp.async.wait_group %0;\\n\" :: \"n\"(N) : \"memory\");\n"
"}\n"
"__device__ __forceinline__ void tkm_jit_load_pair_16_async(\n"
"    __half *s_a, __half *s_b, int hpad,\n"
"    const __half *b_a, int stride_a, const __half *b_b, int stride_b,\n"
"    int row_base, int Seq, int hd, int tid) {\n"
"    for (int i = tid * 8; i < 16 * hd; i += 512) {\n"
"        int r = i / hd, c = i % hd; int g_r = row_base + r;\n"
"        __half *da = s_a + r * hpad + c; __half *db = s_b + r * hpad + c;\n"
"        if (g_r < Seq) {\n"
"            tkm_cp_async_cg_16(da, &b_a[(size_t)g_r * stride_a + c]);\n"
"            tkm_cp_async_cg_16(db, &b_b[(size_t)g_r * stride_b + c]);\n"
"        } else {\n"
"            *reinterpret_cast<uint4*>(da) = make_uint4(0u, 0u, 0u, 0u);\n"
"            *reinterpret_cast<uint4*>(db) = make_uint4(0u, 0u, 0u, 0u);\n"
"        }\n"
"    }\n"
"    tkm_cp_async_commit();\n"
"}\n"
"/* All JIT attention operands use 16-byte aligned shared bases with\n"
"   strides divisible by eight halves. x4 quadrants: TL, BL, TR, BR. */\n"
"__device__ __forceinline__ unsigned tkm_ldm_addr(const __half *p) {\n"
"    unsigned long long addr;\n"
"    asm volatile(\"cvta.to.shared.u64 %0, %1;\" : \"=l\"(addr) : \"l\"(p));\n"
"    return (unsigned)addr;\n"
"}\n"
"/* Warp-level 16x16x16 Tensor Core GEMM: C[16x16] (+)= A[16x16] * B[16x16]^T */\n"
"__device__ __forceinline__ void tkm_tc_gemm_16x16x16_tn(\n"
"    const __half *A, int ldA, const __half *B, int ldB, float *C, int ldC, int accum) {\n"
"    int lane = threadIdx.x & 31;\n"
"    int gid  = lane >> 2;\n"
"    int tid4 = lane & 3;\n"
"    uint32_t a0,a1,a2,a3;\n"
"    unsigned ap = tkm_ldm_addr(A + (lane & 15)*ldA + (lane >> 4)*8);\n"
"    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\"\n"
"                 : \"=r\"(a0),\"=r\"(a1),\"=r\"(a2),\"=r\"(a3) : \"r\"(ap) : \"memory\");\n"
"    #pragma unroll\n"
"    for (int nb = 0; nb < 2; nb++) {\n"
"        int col_off = nb * 8;\n"
"        uint32_t b0,b1;\n"
"        unsigned bp = tkm_ldm_addr(B + (col_off + (lane & 7))*ldB + (lane & 8));\n"
"        asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\"\n"
"                     : \"=r\"(b0),\"=r\"(b1) : \"r\"(bp) : \"memory\");\n"
"        float c0 = accum ? C[gid * ldC + col_off + 2 * tid4]           : 0.0f;\n"
"        float c1 = accum ? C[gid * ldC + col_off + 2 * tid4 + 1]       : 0.0f;\n"
"        float c2 = accum ? C[(gid + 8) * ldC + col_off + 2 * tid4]     : 0.0f;\n"
"        float c3 = accum ? C[(gid + 8) * ldC + col_off + 2 * tid4 + 1] : 0.0f;\n"
"        tkm_mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);\n"
"        C[gid * ldC + col_off + 2 * tid4]           = c0;\n"
"        C[gid * ldC + col_off + 2 * tid4 + 1]       = c1;\n"
"        C[(gid + 8) * ldC + col_off + 2 * tid4]     = c2;\n"
"        C[(gid + 8) * ldC + col_off + 2 * tid4 + 1] = c3;\n"
"    }\n"
"}\n"
"/* Warp-level 16x16x16 Tensor Core GEMM: C[16x16] (+)= A[16x16] * B[16x16] */\n"
"__device__ __forceinline__ void tkm_tc_gemm_16x16x16_nn(\n"
"    const __half *A, int ldA, const __half *B, int ldB, float *C, int ldC, int accum, float *fragment = nullptr) {\n"
"    int lane = threadIdx.x & 31;\n"
"    int gid  = lane >> 2;\n"
"    int tid4 = lane & 3;\n"
"    uint32_t a0,a1,a2,a3;\n"
"    unsigned ap = tkm_ldm_addr(A + (lane & 15)*ldA + (lane >> 4)*8);\n"
"    asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\"\n"
"                 : \"=r\"(a0),\"=r\"(a1),\"=r\"(a2),\"=r\"(a3) : \"r\"(ap) : \"memory\");\n"
"    #pragma unroll\n"
"    for (int nb = 0; nb < 2; nb++) {\n"
"        int col_off = nb * 8;\n"
"        uint32_t b0,b1;\n"
"        unsigned bp = tkm_ldm_addr(B + (lane & 15)*ldB + col_off);\n"
"        asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\"\n"
"                     : \"=r\"(b0),\"=r\"(b1) : \"r\"(bp) : \"memory\");\n"
"        float c0 = accum ? C[gid * ldC + col_off + 2 * tid4]           : 0.0f;\n"
"        float c1 = accum ? C[gid * ldC + col_off + 2 * tid4 + 1]       : 0.0f;\n"
"        float c2 = accum ? C[(gid + 8) * ldC + col_off + 2 * tid4]     : 0.0f;\n"
"        float c3 = accum ? C[(gid + 8) * ldC + col_off + 2 * tid4 + 1] : 0.0f;\n"
"        tkm_mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);\n"
"        if (fragment) {\n"
"            // Keep the native m16n8k16 register layout. Add the rounded\n"
"            // product separately, just like the former shared store/load.\n"
"            fragment[4 * nb + 0] += c0;\n"
"            fragment[4 * nb + 1] += c1;\n"
"            fragment[4 * nb + 2] += c2;\n"
"            fragment[4 * nb + 3] += c3;\n"
"        } else {\n"
"            C[gid * ldC + col_off + 2 * tid4]           = c0;\n"
"            C[gid * ldC + col_off + 2 * tid4 + 1]       = c1;\n"
"            C[(gid + 8) * ldC + col_off + 2 * tid4]     = c2;\n"
"            C[(gid + 8) * ldC + col_off + 2 * tid4 + 1] = c3;\n"
"        }\n"
"    }\n"
"}\n"
"#else\n"
"/* Shared-Memory Tiled Warp Fallback (sm < 80): C[16x16] (+)= A[16x16] * B[16x16]^T */\n"
"__device__ __forceinline__ void tkm_tc_gemm_16x16x16_tn(\n"
"    const __half *A, int ldA, const __half *B, int ldB, float *C, int ldC, int accum) {\n"
"    int lane = threadIdx.x & 31;\n"
"    for (int idx = lane; idx < 256; idx += 32) {\n"
"        int r = idx >> 4, c = idx & 15;\n"
"        float sum = accum ? C[r * ldC + c] : 0.0f;\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 16; k++) {\n"
"            sum = fmaf(__half2float(A[r * ldA + k]), __half2float(B[c * ldB + k]), sum);\n"
"        }\n"
"        C[r * ldC + c] = sum;\n"
"    }\n"
"}\n"
"/* Shared-Memory Tiled Warp Fallback (sm < 80): C[16x16] (+)= A[16x16] * B[16x16] */\n"
"__device__ __forceinline__ void tkm_tc_gemm_16x16x16_nn(\n"
"    const __half *A, int ldA, const __half *B, int ldB, float *C, int ldC, int accum, float *fragment = nullptr) {\n"
"    int lane = threadIdx.x & 31;\n"
"    if (!fragment) {\n"
"        for (int idx = lane; idx < 256; idx += 32) {\n"
"            int r = idx >> 4, c = idx & 15;\n"
"            float sum = accum ? C[r * ldC + c] : 0.0f;\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 16; k++) {\n"
"                sum = fmaf(__half2float(A[r * ldA + k]), __half2float(B[k * ldB + c]), sum);\n"
"            }\n"
"            C[r * ldC + c] = sum;\n"
"        }\n"
"        return;\n"
"    }\n"
"    #pragma unroll\n"
"    for (int j = 0; j < 8; j++) {\n"
"        int r = (lane >> 2) + ((j & 2) << 2);\n"
"        int c = (lane & 3) * 2 + (j & 1) + ((j & 4) << 1);\n"
"        float sum = 0.0f;\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 16; k++) {\n"
"            sum = fmaf(__half2float(A[r * ldA + k]), __half2float(B[k * ldB + c]), sum);\n"
"        }\n"
"        fragment[j] += sum;\n"
"    }\n"
"}\n"
"#endif\n"
"__device__ __forceinline__ __half2 __floats2half2_rn(float fx, float fy) {\n"
"    return __float22half2_rn(make_float2(fx, fy));\n"
"}\n"
"__device__ __forceinline__ float subwarp_reduce_sum(float v, int span) {\n"
"    for (int m = span; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);\n"
"    return v;\n"
"}\n"
"__device__ __forceinline__ float block_reduce_sum_128(float v, float *s_red) {\n"
"    for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);\n"
"    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n"
"    if (lane == 0) s_red[wid] = v;\n"
"    __syncthreads();\n"
"    float tot = (threadIdx.x < 4) ? s_red[threadIdx.x] : 0.0f;\n"
"    if (wid == 0) {\n"
"        for (int m = 2; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, m);\n"
"        if (lane == 0) s_red[0] = tot;\n"
"    }\n"
"    __syncthreads();\n"
"    float res = s_red[0];\n"
"    __syncthreads();\n"
"    return res;\n"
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


/* =========================================================================
   Pure-C SHA-256 & Persistent CUBIN/PTX Disk Cache (.tkm_cache/)
   ========================================================================= */
namespace {

struct TkmSha256Ctx {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buffer[64];
};

static const uint32_t K_SHA256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] <<  8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + K_SHA256[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_init(TkmSha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitcount = 0;
}

static void sha256_update(TkmSha256Ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t*)data;
    size_t idx = (size_t)((ctx->bitcount >> 3) & 63u);
    ctx->bitcount += (uint64_t)len << 3;
    if (idx > 0) {
        size_t take = 64u - idx;
        if (len < take) {
            memcpy(ctx->buffer + idx, p, len);
            return;
        }
        memcpy(ctx->buffer + idx, p, take);
        sha256_transform(ctx->state, ctx->buffer);
        p += take;
        len -= take;
    }
    while (len >= 64u) {
        sha256_transform(ctx->state, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) memcpy(ctx->buffer, p, len);
}

static void sha256_final(TkmSha256Ctx *ctx, uint8_t out[32]) {
    size_t idx = (size_t)((ctx->bitcount >> 3) & 63u);
    ctx->buffer[idx++] = 0x80u;
    if (idx > 56u) {
        memset(ctx->buffer + idx, 0, 64u - idx);
        sha256_transform(ctx->state, ctx->buffer);
        idx = 0;
    }
    memset(ctx->buffer + idx, 0, 56u - idx);
    for (int i = 0; i < 8; i++) {
        ctx->buffer[56 + i] = (uint8_t)(ctx->bitcount >> ((7 - i) * 8));
    }
    sha256_transform(ctx->state, ctx->buffer);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->state[i] >>  8);
        out[i * 4 + 3] = (uint8_t)(ctx->state[i]);
    }
}

static void sha256_oneshot(const void *data, size_t len, uint8_t out[32]) {
    TkmSha256Ctx c;
    sha256_init(&c);
    sha256_update(&c, data, len);
    sha256_final(&c, out);
}

#define TKM_JIT_CACHE_MAGIC   0x544A4954u /* 'TJIT' */
#define TKM_JIT_CACHE_VERSION 1u

struct TkmJitCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t is_cubin;
    uint32_t reserved;
    uint64_t payload_bytes;
    uint8_t  payload_sha256[32];
};

static std::atomic<size_t> g_nvrtc_cache_hits{0};
static std::atomic<size_t> g_nvrtc_cache_misses{0};
static std::atomic<uint64_t> g_nvrtc_tmp_seq{0};

static int nvrtc_cache_is_enabled(char *out_dir, size_t dir_cap, const char *override_dir = NULL) {
    const char *no_cache = getenv("TKM_NO_CACHE");
    if (no_cache && (strcmp(no_cache, "1") == 0 ||
                     strcmp(no_cache, "true") == 0 ||
                     strcmp(no_cache, "TRUE") == 0)) {
        return 0;
    }
    const char *env_dir = override_dir ? override_dir : getenv("TKM_CACHE_DIR");
    const char *dir = (env_dir && env_dir[0] != '\0') ? env_dir : ".tkm_cache";
    size_t dlen = strlen(dir);
    while (dlen > 1 && (dir[dlen - 1] == '/' || dir[dlen - 1] == '\\')) dlen--;
    if (dlen + 1 >= dir_cap) return 0;
    memcpy(out_dir, dir, dlen);
    out_dir[dlen] = '\0';
    return 1;
}

static void nvrtc_ensure_dir_recursive(const char *dir_path) {
    char tmp[1024];
    size_t len = strlen(dir_path);
    if (len == 0 || len >= sizeof(tmp)) return;
    memcpy(tmp, dir_path, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
#ifdef _WIN32
            if (i == 2 && tmp[1] == ':') continue;
            char ch = tmp[i]; tmp[i] = '\0'; _mkdir(tmp); tmp[i] = ch;
#else
            char ch = tmp[i]; tmp[i] = '\0'; mkdir(tmp, 0755); tmp[i] = ch;
#endif
        }
    }
#ifdef _WIN32
    _mkdir(tmp);
#else
    mkdir(tmp, 0755);
#endif
}

static CUresult nvrtc_load_image(CUmodule *out_mod, const char *image, size_t bytes,
                                 uint32_t is_cubin, const TkmNvrtcProbe *probe) {
    if (probe) {
        probe->inspect(image, bytes, is_cubin, probe->context);
        if (probe->reject_load) return CUDA_ERROR_INVALID_IMAGE;
    }
    return cuModuleLoadDataEx(out_mod, image, 0, 0, 0);
}

static int nvrtc_try_load_cached_module(const char *cache_file, CUmodule *out_mod,
                                        const TkmNvrtcProbe *probe) {
    FILE *fp = fopen(cache_file, "rb");
    if (!fp) return 0;
    TkmJitCacheHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr) ||
        hdr.magic != TKM_JIT_CACHE_MAGIC ||
        hdr.version != TKM_JIT_CACHE_VERSION ||
        hdr.payload_bytes == 0 ||
        hdr.payload_bytes > (256ULL << 20)) {
        fclose(fp);
        return 0;
    }
    size_t sz = (size_t)hdr.payload_bytes;
    char *buf = (char*)malloc(sz + 1);
    if (!buf) {
        fclose(fp);
        return 0;
    }
    if (fread(buf, 1, sz, fp) != sz) {
        free(buf);
        fclose(fp);
        remove(cache_file);
        return 0;
    }
    fclose(fp);
    buf[sz] = '\0';

    uint8_t digest[32];
    sha256_oneshot(buf, sz, digest);
    if (memcmp(digest, hdr.payload_sha256, 32) != 0) {
        free(buf);
        remove(cache_file);
        return 0;
    }

    CUresult cr = nvrtc_load_image(out_mod, buf, sz, hdr.is_cubin, probe);
    free(buf);
    if (cr != CUDA_SUCCESS) {
        remove(cache_file);
        return 0;
    }
    return 1;
}

static void nvrtc_store_cached_module(const char *cache_dir, const char *cache_file,
                                      const char *payload, size_t payload_sz, uint32_t is_cubin) {
    nvrtc_ensure_dir_recursive(cache_dir);
    uint64_t seq = g_nvrtc_tmp_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    unsigned long pid = (unsigned long)_getpid();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    char tmp_file[1280];
    int n = snprintf(tmp_file, sizeof(tmp_file), "%s.tmp.%lu.%llu",
                     cache_file, pid, (unsigned long long)seq);
    if (n <= 0 || (size_t)n >= sizeof(tmp_file)) return;

    FILE *fp = fopen(tmp_file, "wb");
    if (!fp) return;

    TkmJitCacheHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = TKM_JIT_CACHE_MAGIC;
    hdr.version       = TKM_JIT_CACHE_VERSION;
    hdr.is_cubin      = is_cubin;
    hdr.payload_bytes = (uint64_t)payload_sz;
    sha256_oneshot(payload, payload_sz, hdr.payload_sha256);

    int ok = (fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr) &&
              fwrite(payload, 1, payload_sz, fp) == payload_sz &&
              fflush(fp) == 0);
    fclose(fp);
    if (!ok) {
        remove(tmp_file);
        return;
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp_file, cache_file, MOVEFILE_REPLACE_EXISTING)) {
        remove(tmp_file);
    }
#else
    if (rename(tmp_file, cache_file) != 0) {
        remove(tmp_file);
    }
#endif
}

static int is_nvrtc_cache_artifact_name(const char *name) {
    if (!name || name[0] == '\0') return 0;
    size_t nlen = strlen(name);
    if (nlen > 7 && strcmp(name + nlen - 7, ".tkmjit") == 0) return 1;
    if (strstr(name, ".tkmjit.tmp.") != NULL) return 1;
    return 0;
}

static void nvrtc_dump_compile_log(nvrtcProgram prog, const char *uname) {
    size_t lsz = 0;
    nvrtcGetProgramLogSize(prog, &lsz);
    char *log = (char*)malloc(lsz + 1);
    if (log) {
        nvrtcGetProgramLog(prog, log);
        log[lsz] = '\0';
        fprintf(stderr, "=== NVRTC Compile Log (%s) ===\n%s\n", uname, log);
        free(log);
    }
}

} /* anonymous namespace */

int tkm_gpu_compile_nvrtc_module_ex2(int strict_ieee, TkmDType dtype, int infer_only,
                                     const char *cuda_src, const char *unit_name, CUmodule *out_mod) {
    int count = 0;
    nvrtcResult status = nvrtcGetNumSupportedArchs(&count);
    if (status != NVRTC_SUCCESS || count <= 0) {
        fprintf(stderr, "[NVRTC Error] Cannot query supported targets: %s (count=%d)\n",
                nvrtcGetErrorString(status), count);
        return 0;
    }
    int *supported = (int*)malloc((size_t)count * sizeof(int));
    if (!supported) return 0;
    status = nvrtcGetSupportedArchs(supported);
    int ok = 0;
    if (status == NVRTC_SUCCESS) {
        ok = tkm_compile_nvrtc_for_archs(strict_ieee, dtype, infer_only, cuda_src, unit_name,
                                         out_mod, supported, count, NULL);
    } else {
        fprintf(stderr, "[NVRTC Error] Cannot enumerate supported targets: %s\n", nvrtcGetErrorString(status));
    }
    free(supported);
    return ok;
}

/* The audit supplies a restricted list to exercise the real PTX path on a
   newer GPU without installing a second toolkit or changing device state. */
int tkm_compile_nvrtc_for_archs(int strict_ieee, TkmDType dtype, int infer_only,
                                const char *cuda_src, const char *unit_name, CUmodule *out_mod,
                                const int *supported, int count, const TkmNvrtcProbe *probe) {
    if (probe && (!probe->inspect || !probe->cache_dir || !*probe->cache_dir)) return 0;
    if (!cuda_src || !out_mod) {
        fprintf(stderr, "[NVRTC Error] Null cuda_src or out_mod passed to tkm_gpu_compile_nvrtc_module.\n");
        return 0;
    }
    const char *dtype_hdr = (dtype == TKM_DTYPE_BF16) ? "#define TKM_USE_BF16 1\n" : "";
    const char *infer_hdr = infer_only ? "#define TKM_INFER_ONLY 1\n" : "";
    size_t full_len = strlen(dtype_hdr) + strlen(infer_hdr) + strlen(NVRTC_STANDALONE_PRELUDE) + strlen(cuda_src) + 64;
    char *full_src = (char*)malloc(full_len);
    if (!full_src) {
        fprintf(stderr, "[NVRTC Error] Out of memory allocating JIT source buffer (%zu bytes).\n", full_len);
        return 0;
    }
    snprintf(full_src, full_len, "%s%s%s\n%s", dtype_hdr, infer_hdr, NVRTC_STANDALONE_PRELUDE, cuda_src);
    size_t src_bytes = strlen(full_src);

    int dev = 0, major = 0, minor = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) {
        fprintf(stderr, "[NVRTC Error] Cannot query device architecture: %s\n", cudaGetErrorString(err));
        free(full_src);
        return 0;
    }
    int device_sm = major * 10 + minor;
    int target = tkm_nvrtc_target(device_sm, dtype, supported, count);
    if (!target) {
        fprintf(stderr, "[NVRTC Error] No compatible %s target for sm_%d.\n",
                dtype == TKM_DTYPE_BF16 ? "BF16" : "FP16", device_sm);
        free(full_src);
        return 0;
    }
    int nvrtc_maj = 0, nvrtc_min = 0, drv_ver = 0;
    if (nvrtcVersion(&nvrtc_maj, &nvrtc_min) != NVRTC_SUCCESS ||
        cuDriverGetVersion(&drv_ver) != CUDA_SUCCESS) {
        fprintf(stderr, "[NVRTC Error] Cannot determine NVRTC or CUDA driver version.\n");
        free(full_src);
        return 0;
    }

    char cache_dir[960];
    char cache_file[1152];
    int use_cache = nvrtc_cache_is_enabled(cache_dir, sizeof(cache_dir), probe ? probe->cache_dir : NULL);
    if (use_cache) {
        TkmSha256Ctx hctx;
        sha256_init(&hctx);
        const char *tag = "TKM_JIT_CACHE_V1";
        sha256_update(&hctx, tag, strlen(tag) + 1);
        int32_t meta[7] = { nvrtc_maj, nvrtc_min, drv_ver, major, minor, strict_ieee ? 1 : 0, target };
        sha256_update(&hctx, meta, sizeof(meta));
        sha256_update(&hctx, full_src, src_bytes);
        uint8_t key[32];
        sha256_final(&hctx, key);

        char hex[65];
        static const char HEX_LUT[] = "0123456789abcdef";
        for (int i = 0; i < 32; i++) {
            hex[i * 2 + 0] = HEX_LUT[(key[i] >> 4) & 0xFu];
            hex[i * 2 + 1] = HEX_LUT[key[i] & 0xFu];
        }
        hex[64] = '\0';
        int pn = snprintf(cache_file, sizeof(cache_file), "%s/%s.tkmjit", cache_dir, hex);
        if (pn > 0 && (size_t)pn < sizeof(cache_file)) {
            if (nvrtc_try_load_cached_module(cache_file, out_mod, probe)) {
                g_nvrtc_cache_hits.fetch_add(1, std::memory_order_relaxed);
                free(full_src);
                return 1;
            }
        } else {
            use_cache = 0;
        }
    }

    g_nvrtc_cache_misses.fetch_add(1, std::memory_order_relaxed);
    const char *uname = unit_name ? unit_name : "tkm_jit_kernels.cu";
    char *bin_buf = NULL;
    size_t bin_sz = 0;
    uint32_t is_cubin = 0;

#if CUDA_VERSION >= 11010
    if (target == device_sm) {
        nvrtcProgram prog_sm;
        NVRTC_CHECK(nvrtcCreateProgram(&prog_sm, full_src, uname, 0, NULL, NULL));
        char sm_opt[32];
        snprintf(sm_opt, sizeof(sm_opt), "--gpu-architecture=sm_%d%d", major, minor);
        const char *opts_fast[]   = { sm_opt, "--use_fast_math", "-std=c++14" };
        const char *opts_strict[] = { sm_opt, "-std=c++14" };
        const char **opts = strict_ieee ? opts_strict : opts_fast;
        int num_opts = strict_ieee ? 2 : 3;
        nvrtcResult res_sm = nvrtcCompileProgram(prog_sm, num_opts, opts);
        if (res_sm == NVRTC_SUCCESS) {
            size_t csz = 0;
            if (nvrtcGetCUBINSize(prog_sm, &csz) == NVRTC_SUCCESS && csz > 64) {
                bin_buf = (char*)malloc(csz + 1);
                if (bin_buf) {
                    NVRTC_CHECK(nvrtcGetCUBIN(prog_sm, bin_buf));
                    bin_buf[csz] = '\0';
                    bin_sz = csz;
                    is_cubin = 1;
                }
            }
        } else if (res_sm != NVRTC_ERROR_INVALID_OPTION) {
            nvrtc_dump_compile_log(prog_sm, uname);
            nvrtcDestroyProgram(&prog_sm);
            free(full_src);
            return 0;
        }
        NVRTC_CHECK(nvrtcDestroyProgram(&prog_sm));
    }
#endif

    if (!bin_buf) {
        nvrtcProgram prog;
        if (nvrtcCreateProgram(&prog, full_src, uname, 0, NULL, NULL) != NVRTC_SUCCESS) {
            free(full_src);
            return 0;
        }
        char arch_opt[32];
        snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d", target);
        const char *opts_fast[]   = { arch_opt, "--use_fast_math", "-std=c++14" };
        const char *opts_strict[] = { arch_opt, "-std=c++14" };
        const char **opts = strict_ieee ? opts_strict : opts_fast;
        int num_opts = strict_ieee ? 2 : 3;
        if (nvrtcCompileProgram(prog, num_opts, opts) != NVRTC_SUCCESS) {
            nvrtc_dump_compile_log(prog, uname);
            nvrtcDestroyProgram(&prog);
            free(full_src);
            return 0;
        }
        size_t ptx_sz = 0;
        NVRTC_CHECK(nvrtcGetPTXSize(prog, &ptx_sz));
        bin_buf = (char*)malloc(ptx_sz + 1);
        if (!bin_buf) {
            fprintf(stderr, "[NVRTC Error] Out of memory allocating PTX buffer (%zu bytes).\n", ptx_sz + 1);
            nvrtcDestroyProgram(&prog);
            free(full_src);
            return 0;
        }
        NVRTC_CHECK(nvrtcGetPTX(prog, bin_buf));
        bin_buf[ptx_sz] = '\0';
        bin_sz = ptx_sz;
        is_cubin = 0;
        NVRTC_CHECK(nvrtcDestroyProgram(&prog));
    }
    free(full_src);

    CUresult cr = nvrtc_load_image(out_mod, bin_buf, bin_sz, is_cubin, probe);
    if (cr != CUDA_SUCCESS) {
        if (!probe || !probe->reject_load) {
            const char *es = NULL;
            cuGetErrorString(cr, &es);
            fprintf(stderr, "[NVRTC Error] %s: cannot load %s_%d on sm_%d (driver %d): %s\n",
                    uname, is_cubin ? "sm" : "compute", target, device_sm, drv_ver, es ? es : "unknown");
        }
        free(bin_buf);
        return 0;
    }
    if (use_cache && bin_sz > 0) {
        nvrtc_store_cached_module(cache_dir, cache_file, bin_buf, bin_sz, is_cubin);
    }
    free(bin_buf);
    return 1;
}

void tkm_gpu_compile_nvrtc_module_ex(int strict_ieee, TkmDType dtype, const char *cuda_src,
                                     const char *unit_name, CUmodule *out_mod) {
    if (!tkm_gpu_compile_nvrtc_module_ex2(strict_ieee, dtype, 0, cuda_src, unit_name, out_mod)) {
        exit(1);
    }
}

void tkm_gpu_compile_nvrtc_module(int strict_ieee, const char *cuda_src,
                                  const char *unit_name, CUmodule *out_mod) {
    tkm_gpu_compile_nvrtc_module_ex(strict_ieee, TKM_DTYPE_FP16, cuda_src, unit_name, out_mod);
}

extern "C" void tkm_nvrtc_cache_get_stats(size_t *out_hits, size_t *out_misses) {
    if (out_hits)   *out_hits   = g_nvrtc_cache_hits.load(std::memory_order_relaxed);
    if (out_misses) *out_misses = g_nvrtc_cache_misses.load(std::memory_order_relaxed);
}

extern "C" void tkm_nvrtc_cache_reset_stats(void) {
    g_nvrtc_cache_hits.store(0, std::memory_order_relaxed);
    g_nvrtc_cache_misses.store(0, std::memory_order_relaxed);
}

extern "C" int tkm_nvrtc_cache_clear(const char *cache_dir) {
    char resolved[960];
    if (cache_dir && cache_dir[0] != '\0') {
        size_t len = strlen(cache_dir);
        while (len > 1 && (cache_dir[len - 1] == '/' || cache_dir[len - 1] == '\\')) len--;
        if (len + 1 >= sizeof(resolved)) return 0;
        memcpy(resolved, cache_dir, len);
        resolved[len] = '\0';
    } else {
        const char *env_dir = getenv("TKM_CACHE_DIR");
        const char *d = (env_dir && env_dir[0] != '\0') ? env_dir : ".tkm_cache";
        size_t len = strlen(d);
        while (len > 1 && (d[len - 1] == '/' || d[len - 1] == '\\')) len--;
        if (len + 1 >= sizeof(resolved)) return 0;
        memcpy(resolved, d, len);
        resolved[len] = '\0';
    }

    int removed = 0;
#ifdef _WIN32
    char pattern[1024];
    int pn = snprintf(pattern, sizeof(pattern), "%s\\*.tkmjit*", resolved);
    if (pn <= 0 || (size_t)pn >= sizeof(pattern)) return 0;
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                is_nvrtc_cache_artifact_name(fd.cFileName)) {
                char fpath[1280];
                int fn = snprintf(fpath, sizeof(fpath), "%s\\%s", resolved, fd.cFileName);
                if (fn > 0 && (size_t)fn < sizeof(fpath) && remove(fpath) == 0) {
                    removed++;
                }
            }
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    DIR *dp = opendir(resolved);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (is_nvrtc_cache_artifact_name(de->d_name)) {
                char fpath[1280];
                int fn = snprintf(fpath, sizeof(fpath), "%s/%s", resolved, de->d_name);
                if (fn > 0 && (size_t)fn < sizeof(fpath) && remove(fpath) == 0) {
                    removed++;
                }
            }
        }
        closedir(dp);
    }
#endif
    return removed;
}

/* Private to one process and one verification round. No persistent files or
   program handles are shared. Only the L1.0/L1.25 workers receive a round.
   A slot's lock spans compilation so concurrent duplicates cannot race.
   Distinct slots compile independently. Failed attempts publish nothing. */
struct AuditSlot {
    std::mutex lock;
    bool passed = false;
};

struct TkmAuditRound {
    std::mutex index_lock;
    std::map<std::string, AuditSlot> slots;
    std::atomic<unsigned> requested{0}, verified{0}, reused{0};
    bool independent;
    explicit TkmAuditRound(bool fresh) : independent(fresh) {}
};

extern "C" TkmAuditRound *tkm_audit_round_new(int independent) {
    return new (std::nothrow) TkmAuditRound(independent != 0);
}
extern "C" void tkm_audit_round_free(TkmAuditRound *round) { delete round; }
extern "C" void tkm_audit_round_counts(TkmAuditRound *round, unsigned counts[3]) {
    counts[0] = round->requested.load();
    counts[1] = round->verified.load();
    counts[2] = round->reused.load();
}

/* Compare complete strings, including the expanded standalone prelude.
   NUL boundaries keep option sequences distinct. The actual architecture
   is an option, so one successful fast target cannot certify a new SM. */
static std::string audit_key(int toolkit, int major, int minor, int bf16, int strict,
                             const char *product, const char *file, const char *source,
                             int count, const char *const *opts) {
    std::string key;
    for (int v : {toolkit, major, minor, bf16, strict, count})
        key.append(reinterpret_cast<const char*>(&v), sizeof(v));
    auto add = [&](const char *s) { key.append(s); key.push_back('\0'); };
    add(product);
    add(file);
    for (int i = 0; i < count; ++i) add(opts[i]);
    add(source);
    return key;
}

class AuditProof {
    TkmAuditRound *round;
    AuditSlot *slot = nullptr;
    std::unique_lock<std::mutex> guard;
public:
    explicit AuditProof(TkmAuditRound *r) : round(r) {}
    bool hit(std::string key) {
        ++round->requested;
        if (round->independent) return false;
        {
            std::lock_guard<std::mutex> lock(round->index_lock);
            slot = &round->slots[std::move(key)];
        }
        guard = std::unique_lock<std::mutex>(slot->lock);
        if (!slot->passed) return false;
        ++round->reused;
        return true;
    }
    void publish() {
        if (slot) slot->passed = true;
        if (round) ++round->verified;
    }
};

extern "C" int tkm_audit_round_checks(void) {
    const char *opts[] = {"--gpu-architecture=sm_80", "-std=c++14"};
    const char *other[] = {"--gpu-architecture=sm_86", "-std=c++14"};
    const char *split[] = {"--gpu-architecture=sm_8", "0-std=c++14"};
    const char *reversed[] = {opts[1], opts[0]};
    auto make = [](int kit, int major, int minor, int dtype, int strict, const char *product,
                   const char *source, const char **options) {
        return audit_key(kit, major, minor, dtype, strict, product, "file", source, 2, options);
    };
    auto key = make(13030, 13, 3, 0, 0, "cubin", "prelude\nkernel", opts);
    TkmAuditRound round(false), fresh(true), next(false);
    if (AuditProof(&round).hit(key)) return 0; /* simulate failed verification */
    {
        AuditProof retry(&round);
        if (retry.hit(key)) return 0;
        retry.publish();
    }
    {
        AuditProof independent(&fresh);
        if (independent.hit(key)) return 0;
        independent.publish();
    }
    if (!AuditProof(&round).hit(key)) return 0;
    if (!AuditProof(&round).hit(key)) return 0;
    unsigned counts[3];
    tkm_audit_round_counts(&round, counts);
    return counts[0] == 4 && counts[1] == 1 && counts[2] == 2 &&
        !AuditProof(&next).hit(key) &&
        !AuditProof(&fresh).hit(key) &&
        key != make(12060, 13, 3, 0, 0, "cubin", "prelude\nkernel", opts) &&
        key != make(13030, 12, 6, 0, 0, "cubin", "prelude\nkernel", opts) &&
        key != make(13030, 13, 2, 0, 0, "cubin", "prelude\nkernel", opts) &&
        key != audit_key(13030, 13, 3, 0, 0, "cubin", "other.cu", "prelude\nkernel", 2, opts) &&
        key != make(13030, 13, 3, 0, 0, "cubin", "prelude\nkernel", reversed) &&
        key != make(13030, 13, 3, 1, 0, "cubin", "prelude\nkernel", opts) &&
        key != make(13030, 13, 3, 0, 1, "cubin", "prelude\nkernel", opts) &&
        key != make(13030, 13, 3, 0, 0, "ptx", "prelude\nkernel", opts) &&
        key != make(13030, 13, 3, 0, 0, "cubin", "other\nkernel", opts) &&
        key != make(13030, 13, 3, 0, 0, "cubin", "prelude\nother", opts) &&
        key != make(13030, 13, 3, 0, 0, "cubin", "prelude\nkernel", other) &&
        key != make(13030, 13, 3, 0, 0, "cubin", "prelude\nkernel", split);
}

extern "C" int tkm_audit_nvrtc_ptx_log(TkmAuditRound *round, const char *cuda_src,
                                       int strict_ieee, char **compile_log) {
    if (compile_log) *compile_log = NULL;
    if (!cuda_src) return 0;
    size_t full_len = strlen(NVRTC_STANDALONE_PRELUDE) + strlen(cuda_src) + 64;
    char *full_src = (char*)malloc(full_len);
    if (!full_src) return 0;
    snprintf(full_src, full_len, "%s\n%s", NVRTC_STANDALONE_PRELUDE, cuda_src);

    const char *opts_fast[]   = { "--gpu-architecture=compute_80", "--use_fast_math", "-std=c++14" };
    const char *opts_strict[] = { "--gpu-architecture=compute_80", "-std=c++14" };
    const char **opts = strict_ieee ? opts_strict : opts_fast;
    int num_opts = strict_ieee ? 2 : 3;
    const char *file = "tkm_headless_audit.cu";
    AuditProof proof(round);
    if (round) {
        int major = 0, minor = 0;
        if (nvrtcVersion(&major, &minor) != NVRTC_SUCCESS) {
            free(full_src);
            return 0;
        }
        if (proof.hit(audit_key(CUDA_VERSION, major, minor, 0, strict_ieee, "ptx",
                                file, full_src, num_opts, opts))) {
            free(full_src);
            return 1;
        }
    }
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, full_src, file, 0, NULL, NULL) != NVRTC_SUCCESS) {
        free(full_src);
        return 0;
    }

    nvrtcResult res = nvrtcCompileProgram(prog, num_opts, opts);
    if (res != NVRTC_SUCCESS) {
        size_t lsz = 0;
        if (compile_log && nvrtcGetProgramLogSize(prog, &lsz) == NVRTC_SUCCESS && lsz && lsz < SIZE_MAX) {
            char *log = (char*)malloc(lsz + 1);
            if (log && nvrtcGetProgramLog(prog, log) == NVRTC_SUCCESS) {
                log[lsz] = '\0';
                *compile_log = log;
            } else free(log);
        }
        nvrtcDestroyProgram(&prog);
        free(full_src);
        return 0;
    }
    size_t ptx_sz = 0;
    int ok = (nvrtcGetPTXSize(prog, &ptx_sz) == NVRTC_SUCCESS && ptx_sz > 64);
    if (nvrtcDestroyProgram(&prog) != NVRTC_SUCCESS) ok = 0;
    if (ok) proof.publish();
    free(full_src);
    return ok;
}

extern "C" int tkm_audit_nvrtc_verify_ptx(const char *cuda_src, int strict_ieee) {
    char *log = NULL;
    int ok = tkm_audit_nvrtc_ptx_log(nullptr, cuda_src, strict_ieee, &log);
    if (log) fprintf(stderr, "=== NVRTC Headless Audit Compile Log ===\n%s\n", log);
    free(log);
    return ok;
}

/* Verbose ptxas output is evidence, not a stable machine-readable API.
   Unknown, incomplete or mismatched records must never certify a kernel.
   Function properties may also be emitted for out-of-line device helpers. */
static long parse_spill_bytes(const char *line, const char *token) {
    const char *end = strstr(line, token);
    if (!end || strstr(end + strlen(token), token)) return -1;
    char delim = end[strlen(token)];
    if (delim && delim != ',' && delim != ' ' && delim != '\t') return -1;
    const char *p = end;
    while (p > line && (p[-1] == ' ' || p[-1] == '\t')) --p;
    if (p == end) return -1;
    end = p;
    while (p > line && p[-1] >= '0' && p[-1] <= '9') --p;
    if (p == end || (p > line && p[-1] != ' ' && p[-1] != '\t')) return -1;
    errno = 0;
    long bytes = strtol(p, NULL, 10);
    return errno == ERANGE ? -1 : bytes;
}

static int incomplete_spill_report(int arch, char *err, size_t cap, const char *reason) {
    if (err && cap) snprintf(err, cap, "INCONCLUSIVE sm_%d ptxas: %s", arch, reason);
    return 0;
}

extern "C" int tkm_audit_parse_ptxas_log(const char *log, size_t size, int arch, int expect_entry,
                                          char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
    if (!log || !size || !*log) return incomplete_spill_report(arch, err, cap, "empty log");
    /* NVRTC may include more than one trailing NUL in its reported size.
       Reject an unterminated buffer or any non-padding data after a NUL. */
    if (log[size - 1] != '\0')
        return incomplete_spill_report(arch, err, cap, "unterminated log");
    for (size_t i = strlen(log); i < size; ++i) {
        if (log[i] != '\0')
            return incomplete_spill_report(arch, err, cap, "embedded NUL");
    }
    char target[32], function[2048] = "";
    snprintf(target, sizeof(target), "' for 'sm_%d'", arch);
    int entries = 0, need_name = 0, need_bytes = 0, need_registers = 0, module = 0;
    for (const char *p = log; *p; ) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        char line[4096];
        if (len >= sizeof(line)) return incomplete_spill_report(arch, err, cap, "overlong record");
        memcpy(line, p, len);
        p = nl ? nl + 1 : p + len;
        while (len && (line[len-1] == '\r' || line[len-1] == ' ' || line[len-1] == '\t')) --len;
        line[len] = '\0';

        const char *entry = strstr(line, "Compiling entry function '");
        const char *props = strstr(line, "Function properties for ");
        /* A truncated second record must not inherit the previous entry's result. */
        if ((!entry && strstr(line, "Compiling entry function")) ||
            (!props && strstr(line, "Function properties for")))
            return incomplete_spill_report(arch, err, cap, "malformed entry or property header");
        if (entry) {
            entry += strlen("Compiling entry function '");
            const char *end = strchr(entry, '\'');
            if (need_name || need_bytes || need_registers || !end || end == entry ||
                (size_t)(end - entry) >= sizeof(function) || strcmp(end, target))
                return incomplete_spill_report(arch, err, cap, "bad entry or incomplete previous entry");
            memcpy(function, entry, (size_t)(end - entry));
            function[end - entry] = '\0';
            ++entries;
            need_name = need_registers = 1;
        } else if (props) {
            props += strlen("Function properties for ");
            if (need_bytes || !*props || strlen(props) >= sizeof(function) ||
                (need_name && strcmp(function, props)))
                return incomplete_spill_report(arch, err, cap, "unmatched function properties");
            memcpy(function, props, strlen(props) + 1);
            need_name = 0;
            need_bytes = 1;
        } else if (strstr(line, "bytes spill") || strstr(line, "bytes stack frame")) {
            long st = parse_spill_bytes(line, "bytes spill stores");
            long ld = parse_spill_bytes(line, "bytes spill loads");
            if (!need_bytes || st < 0 || ld < 0)
                return incomplete_spill_report(arch, err, cap, "missing or invalid store/load counts");
            if (st || ld) {
                if (err && cap) snprintf(err, cap,
                    "SPILL sm_%d kernel '%.160s' register spill: %ld bytes spill stores, %ld bytes spill loads",
                    arch, function, st, ld);
                return 0;
            }
            need_bytes = 0;
        } else if (strstr(line, "Used ") && strstr(line, "register")) {
            if (need_name || need_bytes || !need_registers || parse_spill_bytes(line, "registers") <= 0)
                return incomplete_spill_report(arch, err, cap, "unexpected register summary");
            need_registers = 0;
        } else if (strstr(line, "ptxas") && strstr(line, "bytes gmem")) {
            if (parse_spill_bytes(line, "bytes gmem") < 0)
                return incomplete_spill_report(arch, err, cap, "invalid module byte count");
            module = 1;
        }
    }
    if (need_name || need_bytes || need_registers || (!entries && (expect_entry || !module)))
        return incomplete_spill_report(arch, err, cap, "no complete report for expected kernel");
    return 1;
}

extern "C" int tkm_audit_nvrtc_spill_job(TkmAuditRound *round, const char *cuda_src,
                                         int is_bf16, int strict_ieee, int check_all_archs,
                                         char *err_buf, size_t err_cap, int *covered, size_t capacity) {
    if (!cuda_src) return 0;
    if (err_buf && err_cap > 0) err_buf[0] = '\0';

    int num_sup = 0;
    if (nvrtcGetNumSupportedArchs(&num_sup) != NVRTC_SUCCESS || num_sup <= 0) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "nvrtcGetNumSupportedArchs failed");
        return 0;
    }
    int *sup = (int*)malloc((size_t)num_sup * sizeof(int));
    if (!sup) return 0;
    if (nvrtcGetSupportedArchs(sup) != NVRTC_SUCCESS) {
        free(sup);
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "nvrtcGetSupportedArchs failed");
        return 0;
    }

    static const int ALL_CANDS[]  = { 75, 80, 86, 89, 90, 100, 120 };
    static const int FAST_CANDS[] = { 75, 80, 86, 90, 120 };
    const int *cands = check_all_archs ? ALL_CANDS : FAST_CANDS;
    int num_cands = check_all_archs
        ? (int)(sizeof(ALL_CANDS) / sizeof(ALL_CANDS[0]))
        : (int)(sizeof(FAST_CANDS) / sizeof(FAST_CANDS[0]));

    int targets[12];
    int num_targets = 0;
    int min_arch = is_bf16 ? 80 : 75;
    for (int i = 0; i < num_cands; i++) {
        int a = cands[i];
        if (a < min_arch) continue;
        for (int j = 0; j < num_sup; j++) {
            if (sup[j] == a) {
                targets[num_targets++] = a;
                break;
            }
        }
    }
    if (num_targets == 0) {
        for (int j = num_sup - 1; j >= 0; j--) {
            if (sup[j] >= min_arch) {
                targets[num_targets++] = sup[j];
                break;
            }
        }
    }
    free(sup);
    if (covered && (size_t)num_targets > capacity) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "insufficient target storage");
        return 0;
    }
    if (num_targets == 0) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "no supported sm_%d+ arch in NVRTC", min_arch);
        return 0;
    }

    const char *dtype_hdr = is_bf16 ? "#define TKM_USE_BF16 1\n" : "";
    size_t full_len = strlen(dtype_hdr) + strlen(NVRTC_STANDALONE_PRELUDE) + strlen(cuda_src) + 64;
    char *full_src = (char*)malloc(full_len);
    if (!full_src) return 0;
    snprintf(full_src, full_len, "%s%s\n%s", dtype_hdr, NVRTC_STANDALONE_PRELUDE, cuda_src);
    int has_global = (strstr(cuda_src, "__global__") != NULL) ? 1 : 0;
    int major = 0, minor = 0;
    if (nvrtcVersion(&major, &minor) != NVRTC_SUCCESS) {
        free(full_src);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "INCONCLUSIVE: cannot query NVRTC version");
        return 0;
    }
    /* CUDA 12.9+ can return a cached CUBIN without verbose ptxas output.
       Request fresh evidence here only, never change process-wide caching. */
    const int can_disable_cache = major > 12 || (major == 12 && minor >= 9);

    for (int t = 0; t < num_targets; t++) {
        int arch = targets[t];
        char arch_opt[32];
        snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=sm_%d", arch);
        const char *opts[5] = { arch_opt, "--ptxas-options=-v", "-std=c++14" };
        int num_opts = 3;
        if (!strict_ieee) opts[num_opts++] = "--use_fast_math";
        if (can_disable_cache) opts[num_opts++] = "--no-cache";
        const char *file = "tkm_zero_spill_audit.cu";
        AuditProof proof(round);
        if (round && proof.hit(audit_key(CUDA_VERSION, major, minor, is_bf16, strict_ieee,
                                         "cubin", file, full_src, num_opts, opts))) {
            if (covered) covered[t] = arch; /* verified earlier in this round */
            continue;
        }
        nvrtcProgram prog;
        if (nvrtcCreateProgram(&prog, full_src, file, 0, NULL, NULL) != NVRTC_SUCCESS) {
            free(full_src);
            return 0;
        }

        nvrtcResult res = nvrtcCompileProgram(prog, num_opts, opts);
        size_t lsz = 0;
        nvrtcResult log_result = nvrtcGetProgramLogSize(prog, &lsz);
        char *log = (log_result == NVRTC_SUCCESS && lsz) ? (char*)malloc(lsz) : NULL;
        if (!log || nvrtcGetProgramLog(prog, log) != NVRTC_SUCCESS || log[lsz - 1] != '\0') {
            free(log);
            nvrtcDestroyProgram(&prog);
            free(full_src);
            return incomplete_spill_report(arch, err_buf, err_cap, "cannot read complete NVRTC log");
        }
        if (res != NVRTC_SUCCESS) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "sm_%d NVRTC compile failed: %.240s", arch, log);
            }
            free(log);
            nvrtcDestroyProgram(&prog);
            free(full_src);
            return 0;
        }
        size_t cubin_sz = 0;
        if (nvrtcGetCUBINSize(prog, &cubin_sz) != NVRTC_SUCCESS || cubin_sz <= 64) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "sm_%d nvrtcGetCUBINSize invalid (%zu)", arch, cubin_sz);
            }
            free(log);
            nvrtcDestroyProgram(&prog);
            free(full_src);
            return 0;
        }
        int ok = tkm_audit_parse_ptxas_log(log, lsz, arch, has_global, err_buf, err_cap);
        free(log);
        if (nvrtcDestroyProgram(&prog) != NVRTC_SUCCESS) ok = 0;
        if (!ok) {
            free(full_src);
            return 0;
        }
        proof.publish();
        if (covered) covered[t] = arch;
    }

    free(full_src);
    return 1;
}

extern "C" int tkm_audit_nvrtc_verify_zero_spill_ex(const char *cuda_src, int is_bf16,
                                                    int strict_ieee, int check_all_archs,
                                                    char *err_buf, size_t err_cap) {
    /* Controls (including repeat evidence) and standalone calls always compile. */
    return tkm_audit_nvrtc_spill_job(nullptr, cuda_src, is_bf16, strict_ieee, check_all_archs,
                                      err_buf, err_cap, nullptr, 0);
}

extern "C" int tkm_audit_nvrtc_verify_zero_spill(const char *cuda_src, int strict_ieee,
                                                 int check_all_archs, char *err_buf, size_t err_cap) {
    return tkm_audit_nvrtc_verify_zero_spill_ex(cuda_src, 0, strict_ieee, check_all_archs, err_buf, err_cap);
}

extern "C" int tkm_diagnose_env(TkmDoctorReport *out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));

    int drv_ver = 0, rt_ver = 0;
    if (cudaDriverGetVersion(&drv_ver) == cudaSuccess) {
        out->cuda_driver_version = drv_ver;
    }
    if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess && rt_ver > 0) {
        out->cuda_runtime_version = rt_ver;
    } else {
        out->cuda_runtime_version = CUDART_VERSION;
    }

    int nv_maj = 0, nv_min = 0;
    if (nvrtcVersion(&nv_maj, &nv_min) == NVRTC_SUCCESS) {
        out->nvrtc_major = nv_maj;
        out->nvrtc_minor = nv_min;
    }

    out->cache_enabled = nvrtc_cache_is_enabled(out->cache_dir, sizeof(out->cache_dir));
    if (out->cache_enabled && out->cache_dir[0] != '\0') {
        unsigned long long total_bytes = 0;
        int n_files = 0;
#ifdef _WIN32
        char pattern[600];
        int pn = snprintf(pattern, sizeof(pattern), "%s\\*.tkmjit*", out->cache_dir);
        if (pn > 0 && (size_t)pn < sizeof(pattern)) {
            WIN32_FIND_DATAA fd;
            HANDLE h = FindFirstFileA(pattern, &fd);
            if (h != INVALID_HANDLE_VALUE) {
                do {
                    if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                        is_nvrtc_cache_artifact_name(fd.cFileName)) {
                        n_files++;
                        ULARGE_INTEGER sz;
                        sz.LowPart = fd.nFileSizeLow;
                        sz.HighPart = fd.nFileSizeHigh;
                        total_bytes += (unsigned long long)sz.QuadPart;
                    }
                } while (FindNextFileA(h, &fd));
                FindClose(h);
            }
        }
#else
        DIR *dp = opendir(out->cache_dir);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (is_nvrtc_cache_artifact_name(de->d_name)) {
                    char fpath[768];
                    int fn = snprintf(fpath, sizeof(fpath), "%s/%s", out->cache_dir, de->d_name);
                    struct stat st;
                    if (fn > 0 && (size_t)fn < sizeof(fpath) &&
                        stat(fpath, &st) == 0 && S_ISREG(st.st_mode)) {
                        n_files++;
                        total_bytes += (unsigned long long)st.st_size;
                    }
                }
            }
            closedir(dp);
        }
#endif
        out->cache_files = n_files;
        out->cache_size_mb = (double)total_bytes / (1024.0 * 1024.0);
    }

    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce == cudaErrorInsufficientDriver ||
        (out->cuda_driver_version > 0 && out->cuda_driver_version < out->cuda_runtime_version)) {
        out->driver_ok = 0;
        if (out->cuda_driver_version == 0) {
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "No NVIDIA driver detected (required CUDA runtime %d.%d). Install an NVIDIA GPU driver.",
                     out->cuda_runtime_version / 1000, (out->cuda_runtime_version % 1000) / 10);
        } else {
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "CUDA driver (%d.%d) is older than required runtime (%d.%d). Run 'nvidia-smi' and update the NVIDIA driver.",
                     out->cuda_driver_version / 1000, (out->cuda_driver_version % 1000) / 10,
                     out->cuda_runtime_version / 1000, (out->cuda_runtime_version % 1000) / 10);
        }
        (void)cudaGetLastError();
        return 0;
    }
    if (ce != cudaSuccess || dev_count <= 0) {
        out->driver_ok = 0;
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "No CUDA GPU available (%s).",
                 (ce != cudaSuccess) ? cudaGetErrorString(ce) : "0 devices detected");
        (void)cudaGetLastError();
        return 0;
    }

    out->gpu_count = dev_count;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= dev_count) {
        (void)cudaGetLastError();
        dev = 0;
    }
    struct cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        snprintf(out->gpu_name, sizeof(out->gpu_name), "%s", prop.name);
        out->sm_major = prop.major;
        out->sm_minor = prop.minor;
        out->sm_count = prop.multiProcessorCount;
        int sm = prop.major * 10 + prop.minor;
        out->has_bf16 = (sm >= 80) ? 1 : 0;
        out->has_fp8  = (sm >= 89) ? 1 : 0;
        out->vram_total_mb = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
    }
    size_t free_b = 0, total_b = 0;
    cudaError_t mem_err = cudaMemGetInfo(&free_b, &total_b);
    if (mem_err != cudaSuccess) {
        out->driver_ok = 0;
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "CUDA device %d context/memory query failed (%s).",
                 dev, cudaGetErrorString(mem_err));
        (void)cudaGetLastError();
        return 0;
    }
    out->driver_ok = 1;
    out->vram_free_mb = (double)free_b / (1024.0 * 1024.0);
    if (total_b > 0) out->vram_total_mb = (double)total_b / (1024.0 * 1024.0);
    return 1;
}

