/* ============================================================================
 * tkm_gdn_chunk.cu — GatedDeltaNet Chunk-wise WY Parallel Tensor Core Kernels
 *
 * Implements exact Chunk-wise WY representation (CHUNK_SIZE = 16) for
 * GatedDeltaNet (Yang et al., ICLR 2025, arXiv:2412.06464) using 16x16x16
 * WMMA Tensor Core matmuls for both Forward and Backward passes.
 *
 * Division-free decay products P[i][j] = prod_{m=j+1..i} gamma[m] and
 * G[i] = prod_{m=0..i} gamma[m] guarantee zero NaN even if a custom decay=
 * hook outputs gamma == 0 or negative values, and match k_gdn_recur_fwd/bwd
 * across arbitrary T >= 32 (including non-multiples of 16) and D <= 128.
 * ============================================================================ */

#include "tkm_gpu_internal.cuh"
#include <mma.h>

using namespace nvcuda;

#define TKM_GDN_C 16
#define TKM_GDN_BV 32

/* ----------------------------------------------------------------------------
 * Workspace layout inside a single contiguous float* buffer (d_gdn_wy_ws)
 * ---------------------------------------------------------------------------- */
struct TkmGdnWyPtrs {
    float *Q_hat;      /* [BHC, 16, D16] */
    float *K_hat;      /* [BHC, 16, D16] */
    float *V_buf;      /* [BHC, 16, D16] */
    float *W_buf;      /* [BHC, 16, D16] */
    float *U_buf;      /* [BHC, 16, D16] */
    float *Delta_buf;  /* [BHC, 16, D16] */
    float *G_buf;      /* [BHC, 16] */
    float *P_buf;      /* [BHC, 16, 16] */
    float *T_buf;      /* [BHC, 16, 16] */
    float *gamma_buf;  /* [B * H * T_cap] */
    float *beta_buf;   /* [B * H * T_cap] */
    float *S_chk;      /* [BHC, D16, D16] */
    /* Backward-only buffers (allocated when training_enabled) */
    float *dDelta_buf; /* [BHC, 16, D16] */
    float *Z_buf;      /* [BHC, 16, D16] */
    float *dS_chk;     /* [BHC, D16, D16] */
    float *dgamma_buf; /* [B * H * T_cap] */
    float *dbeta_buf;  /* [B * H * T_cap] */
};

static inline size_t gdn_align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

size_t tkm_gdn_wy_workspace_bytes(int B, int T_cap, int H, int D, int training_enabled) {
    int NC  = (T_cap + TKM_GDN_C - 1) / TKM_GDN_C;
    int D16 = ((D + 15) / 16) * 16;
    size_t BHC = (size_t)B * (size_t)H * (size_t)NC;
    size_t BHT = (size_t)B * (size_t)H * (size_t)T_cap;
    size_t blk_cd = gdn_align64(BHC * TKM_GDN_C * (size_t)D16);
    size_t blk_c  = gdn_align64(BHC * TKM_GDN_C);
    size_t blk_cc = gdn_align64(BHC * TKM_GDN_C * TKM_GDN_C);
    size_t blk_dd = gdn_align64(BHC * (size_t)D16 * (size_t)D16);
    size_t blk_t  = gdn_align64(BHT);

    size_t elems = 6u * blk_cd + blk_c + 2u * blk_cc + 2u * blk_t + blk_dd;
    if (training_enabled) {
        elems += 2u * blk_cd + blk_dd + 2u * blk_t;
    }
    return elems * sizeof(float);
}

static inline TkmGdnWyPtrs gdn_wy_unpack(float *ws, int B, int T_cap, int H, int D, int training_enabled) {
    int NC  = (T_cap + TKM_GDN_C - 1) / TKM_GDN_C;
    int D16 = ((D + 15) / 16) * 16;
    size_t BHC = (size_t)B * (size_t)H * (size_t)NC;
    size_t BHT = (size_t)B * (size_t)H * (size_t)T_cap;
    size_t blk_cd = gdn_align64(BHC * TKM_GDN_C * (size_t)D16);
    size_t blk_c  = gdn_align64(BHC * TKM_GDN_C);
    size_t blk_cc = gdn_align64(BHC * TKM_GDN_C * TKM_GDN_C);
    size_t blk_dd = gdn_align64(BHC * (size_t)D16 * (size_t)D16);
    size_t blk_t  = gdn_align64(BHT);

    TkmGdnWyPtrs p;
    float *cur = ws;
    p.Q_hat     = cur; cur += blk_cd;
    p.K_hat     = cur; cur += blk_cd;
    p.V_buf     = cur; cur += blk_cd;
    p.W_buf     = cur; cur += blk_cd;
    p.U_buf     = cur; cur += blk_cd;
    p.Delta_buf = cur; cur += blk_cd;
    p.G_buf     = cur; cur += blk_c;
    p.P_buf     = cur; cur += blk_cc;
    p.T_buf     = cur; cur += blk_cc;
    p.gamma_buf = cur; cur += blk_t;
    p.beta_buf  = cur; cur += blk_t;
    p.S_chk     = cur; cur += blk_dd;
    if (training_enabled) {
        p.dDelta_buf = cur; cur += blk_cd;
        p.Z_buf      = cur; cur += blk_cd;
        p.dS_chk     = cur; cur += blk_dd;
        p.dgamma_buf = cur; cur += blk_t;
        p.dbeta_buf  = cur; cur += blk_t;
    } else {
        p.dDelta_buf = NULL;
        p.Z_buf      = NULL;
        p.dS_chk     = NULL;
        p.dgamma_buf = NULL;
        p.dbeta_buf  = NULL;
    }
    return p;
}

float *tkm_gdn_wy_get_gamma_ptr(float *ws, int B, int T_cap, int H, int D, int training_enabled) {
    return gdn_wy_unpack(ws, B, T_cap, H, D, training_enabled).gamma_buf;
}
float *tkm_gdn_wy_get_beta_ptr(float *ws, int B, int T_cap, int H, int D, int training_enabled) {
    return gdn_wy_unpack(ws, B, T_cap, H, D, training_enabled).beta_buf;
}
float *tkm_gdn_wy_get_dgamma_ptr(float *ws, int B, int T_cap, int H, int D) {
    return gdn_wy_unpack(ws, B, T_cap, H, D, 1).dgamma_buf;
}
float *tkm_gdn_wy_get_dbeta_ptr(float *ws, int B, int T_cap, int H, int D) {
    return gdn_wy_unpack(ws, B, T_cap, H, D, 1).dbeta_buf;
}

/* ----------------------------------------------------------------------------
 * Act load/store helpers supporting FP16 and BF16 transparently
 * ---------------------------------------------------------------------------- */
__device__ __forceinline__ float gdn_ld_act(const __half *p, size_t idx, int is_bf16) {
    if (is_bf16) {
        return __bfloat162float(__ldg(&((const __nv_bfloat16*)p)[idx]));
    }
    return __half2float(__ldg(&p[idx]));
}

__device__ __forceinline__ void gdn_st_act(__half *p, size_t idx, float v, int is_bf16) {
    if (is_bf16) {
        ((__nv_bfloat16*)p)[idx] = __float2bfloat16(v);
    } else {
        p[idx] = __float2half(v);
    }
}

template <typename T>
__device__ __forceinline__ T gdn_from_float(float v);
template <>
__device__ __forceinline__ __half gdn_from_float<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 gdn_from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ float gdn_to_float(T v);
template <>
__device__ __forceinline__ float gdn_to_float<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float gdn_to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

/* ============================================================================
 * FORWARD KERNEL 1: Preprocess + Intra-chunk WY Factorization
 * Grid:  (B * H * NC)
 * Block: 128 threads (4 warps)
 *
 * Computes normalized Q_hat, K_hat, V_buf, decay tables G & P,
 * unit lower-triangular M = I + strict_lower(beta_i * P[i][j] * (k_i . k_j)),
 * forward-substitutes T = M^{-1}, and computes WY factors:
 *   U = T @ (diag(beta) * V),  W = T @ (diag(beta * G) * K).
 * ============================================================================ */
__global__ __launch_bounds__(128, 2)
static void k_gdn_chunk_wy_prep_fwd(
    const __half * __restrict__ QKV_h,
    const __half * __restrict__ BA_h,
    const float  * __restrict__ b_ba,
    const float  * __restrict__ ext_gamma, /* non-NULL if custom decay/beta hook ran */
    const float  * __restrict__ ext_beta,
    float * __restrict__ Q_hat_out,
    float * __restrict__ K_hat_out,
    float * __restrict__ V_out,
    float * __restrict__ W_out,
    float * __restrict__ U_out,
    float * __restrict__ G_out,
    float * __restrict__ P_out,
    float * __restrict__ T_out,
    float * __restrict__ gamma_store,
    float * __restrict__ beta_store,
    int B, int T_len, int H, int D, int D16, int NC, int is_bf16)
{
    int chunk_gid = blockIdx.x;
    int c  = chunk_gid % NC;
    int bh = chunk_gid / NC;
    int b  = bh / H;
    int h  = bh % H;
    if (b >= B) return;

    int tid = threadIdx.x;
    int t0  = c * TKM_GDN_C;
    int L   = T_len - t0;
    if (L > TKM_GDN_C) L = TKM_GDN_C;
    if (L < 0) L = 0;

    /* SMEM: 27,904 B (~27.25 KB) max at D16=128; s_q_kh reuses s_q for FP16 K_hat WMMA after Q_hat_out store */
    __shared__ alignas(16) union {
        float  f[16][128];
        __half h[16][128];
    } s_q_kh;
    __shared__ alignas(16) float s_k[16][128];
    __shared__ alignas(16) float s_v[16][128];
    __shared__ float s_gamma[16];
    __shared__ float s_beta[16];
    __shared__ float s_G[16];
    __shared__ float s_bg[16];
    __shared__ float s_P[16][16]; /* smem-ok */
    __shared__ alignas(16) float s_M[16][16];
    __shared__ float s_T[16][16]; /* smem-ok */

    int inner = H * D;
    float inv_sqrt_d = rsqrtf((float)D);
    float bias_beta  = b_ba ? b_ba[h]     : -1.0f;
    float bias_alpha = b_ba ? b_ba[H + h] :  2.0f;

    /* 1. Load Q, K, V and zero-pad d >= D or i >= L */
    int total_cd = 16 * D16;
    int d4_cols  = D16 >> 2;
    int total_cd4 = 16 * d4_cols;
    for (int idx = tid; idx < total_cd; idx += 128) {
        int i = idx / D16;
        int d = idx % D16;
        float qv = 0.0f, kv = 0.0f, vv = 0.0f;
        if (i < L && d < D) {
            size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + i);
            const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);
            qv = gdn_ld_act(qkv_r, (size_t)(h * D + d), is_bf16);
            kv = gdn_ld_act(qkv_r, (size_t)(inner + h * D + d), is_bf16);
            vv = gdn_ld_act(qkv_r, (size_t)(2 * inner + h * D + d), is_bf16);
        }
        s_q_kh.f[i][d] = qv;
        s_k[i][d] = kv;
        s_v[i][d] = vv;
    }

    /* Load / compute gamma & beta */
    if (tid < 16) {
        int i = tid;
        if (i < L) {
            int t = t0 + i;
            float gm, bt;
            if (ext_gamma && ext_beta) {
                size_t gidx = (size_t)bh * (size_t)T_len + (size_t)t;
                gm = ext_gamma[gidx];
                bt = ext_beta[gidx];
            } else {
                size_t row = (size_t)b * (size_t)T_len + (size_t)t;
                float raw_b = gdn_ld_act(BA_h, row * (size_t)(2 * H) + (size_t)h, is_bf16) + bias_beta;
                float raw_a = gdn_ld_act(BA_h, row * (size_t)(2 * H) + (size_t)(H + h), is_bf16) + bias_alpha;
                bt = 1.0f / (1.0f + __expf(-raw_b));
                gm = 1.0f / (1.0f + __expf(-raw_a));
                if (gamma_store) gamma_store[(size_t)bh * (size_t)T_len + (size_t)t] = gm;
                if (beta_store)  beta_store[(size_t)bh * (size_t)T_len + (size_t)t]  = bt;
            }
            s_gamma[i] = gm;
            s_beta[i]  = bt;
        } else {
            s_gamma[i] = 1.0f;
            s_beta[i]  = 0.0f;
        }
    }
    __syncthreads();

    /* 2. L2-normalize Q and K per row (16 rows across 128 threads: 8 threads per row) */
    {
        int row_i = tid >> 3;      /* 0..15 */
        int sub   = tid & 7;       /* 0..7 */
        float q_sq = 0.0f, k_sq = 0.0f;
        for (int d = sub; d < D; d += 8) {
            float qv = s_q_kh.f[row_i][d];
            float kv = s_k[row_i][d];
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        /* Reduce across 8 lanes within warp */
        unsigned int mask8 = 0xffu << ((tid & 31) & ~7);
        for (int m = 4; m >= 1; m >>= 1) {
            q_sq += __shfl_xor_sync(mask8, q_sq, m);
            k_sq += __shfl_xor_sync(mask8, k_sq, m);
        }
        float rq = (row_i < L) ? (rsqrtf(q_sq + 1e-6f) * inv_sqrt_d) : 0.0f;
        float rk = (row_i < L) ? rsqrtf(k_sq + 1e-6f) : 0.0f;
        for (int d = sub; d < D16; d += 8) {
            s_q_kh.f[row_i][d] = (d < D && row_i < L) ? (s_q_kh.f[row_i][d] * rq) : 0.0f;
            s_k[row_i][d]      = (d < D && row_i < L) ? (s_k[row_i][d] * rk)      : 0.0f;
        }
    }

    /* 3. Compute G[0..15] and P[16][16] (division-free!) */
    if (tid == 0) {
        float acc = 1.0f;
        for (int i = 0; i < 16; i++) {
            acc *= s_gamma[i];
            s_G[i]  = acc;
            s_bg[i] = s_beta[i] * acc;
        }
    }
    if (tid < 16) {
        int j = tid;
        for (int i = 0; i < j; i++) s_P[i][j] = 0.0f;
        float p = 1.0f;
        s_P[j][j] = 1.0f;
        for (int i = j + 1; i < 16; i++) {
            p *= s_gamma[i];
            s_P[i][j] = p;
        }
    }
    __syncthreads();

    /* Flush Q_hat_out now (float4 vectorized) so s_q_kh can be reused as FP16 K_hat for WMMA */
    size_t base_cd  = (size_t)chunk_gid * 16u * (size_t)D16;
    float4 *Q_hat_f4 = reinterpret_cast<float4 *>(Q_hat_out + base_cd);
    for (int idx4 = tid; idx4 < total_cd4; idx4 += 128) {
        int i = idx4 / d4_cols;
        int d = (idx4 % d4_cols) << 2;
        Q_hat_f4[idx4] = *reinterpret_cast<const float4 *>(&s_q_kh.f[i][d]);
    }
    __syncthreads();

    /* 4. Compute 16x16 lower-triangular M[i][j] = (i==j) ? 1 : (i>j ? beta[i]*P[i][j]*(k_i.k_j) : 0) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    /* K_hat is L2-normalized (values in [-1, 1]): FP16 WMMA 16xD16 @ D16x16 is exact & balanced */
    for (int idx4 = tid; idx4 < total_cd4; idx4 += 128) {
        int i = idx4 / d4_cols;
        int d = (idx4 % d4_cols) << 2;
        float4 kv = *reinterpret_cast<const float4 *>(&s_k[i][d]);
        __half2 h0 = __floats2half2_rn(kv.x, kv.y);
        __half2 h1 = __floats2half2_rn(kv.z, kv.w);
        *reinterpret_cast<__half2 *>(&s_q_kh.h[i][d + 0]) = h0;
        *reinterpret_cast<__half2 *>(&s_q_kh.h[i][d + 2]) = h1;
    }
    __syncthreads();
    if ((tid >> 5) == 0) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < D16; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &s_q_kh.h[0][k], 128);
            wmma::load_matrix_sync(fb, &s_q_kh.h[0][k], 128);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(&s_M[0][0], acc, 16, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (i > j && i < L) {
            val = s_beta[i] * s_P[i][j] * s_M[i][j];
        }
        s_M[i][j] = val;
        s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();
#else
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        float val = 0.0f;
        if (i == j) {
            val = 1.0f;
        } else if (i > j && i < L) {
            float dot = 0.0f;
            for (int d = 0; d < D; d++) {
                dot = fmaf(s_k[i][d], s_k[j][d], dot);
            }
            val = s_beta[i] * s_P[i][j] * dot;
        }
        s_M[i][j] = val;
        s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();
#endif

    /* 5. Forward substitution: T = M^{-1} (16 columns solved in parallel by tid 0..15) */
    if (tid < 16) {
        int col = tid;
        for (int i = col + 1; i < 16; i++) {
            float sum = 0.0f;
            for (int m = col; m < i; m++) {
                sum = fmaf(s_M[i][m], s_T[m][col], sum);
            }
            s_T[i][col] = -sum;
        }
    }
    __syncthreads();

    /* 6. Compute W = T @ (diag(beta * G) * K) and U = T @ (diag(beta) * V) in full FP32 (float4 vectorized) */
    float4 *K_hat_f4 = reinterpret_cast<float4 *>(K_hat_out + base_cd);
    float4 *V_f4     = reinterpret_cast<float4 *>(V_out     + base_cd);
    float4 *W_f4     = reinterpret_cast<float4 *>(W_out     + base_cd);
    float4 *U_f4     = reinterpret_cast<float4 *>(U_out     + base_cd);
    for (int idx4 = tid; idx4 < total_cd4; idx4 += 128) {
        int i = idx4 / d4_cols;
        int d = (idx4 % d4_cols) << 2;
        float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 uv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < L) {
            for (int j = 0; j <= i; j++) {
                float tij = s_T[i][j];
                float c_w = tij * s_bg[j];
                float c_u = tij * s_beta[j];
                float4 kv = *reinterpret_cast<const float4 *>(&s_k[j][d]);
                float4 vv = *reinterpret_cast<const float4 *>(&s_v[j][d]);
                wv.x = fmaf(c_w, kv.x, wv.x); wv.y = fmaf(c_w, kv.y, wv.y);
                wv.z = fmaf(c_w, kv.z, wv.z); wv.w = fmaf(c_w, kv.w, wv.w);
                uv.x = fmaf(c_u, vv.x, uv.x); uv.y = fmaf(c_u, vv.y, uv.y);
                uv.z = fmaf(c_u, vv.z, uv.z); uv.w = fmaf(c_u, vv.w, uv.w);
            }
            if (d + 4 > D) {
                if (d + 0 >= D) { wv.x = 0.0f; uv.x = 0.0f; }
                if (d + 1 >= D) { wv.y = 0.0f; uv.y = 0.0f; }
                if (d + 2 >= D) { wv.z = 0.0f; uv.z = 0.0f; }
                if (d + 3 >= D) { wv.w = 0.0f; uv.w = 0.0f; }
            }
        }
        K_hat_f4[idx4] = *reinterpret_cast<const float4 *>(&s_k[i][d]);
        V_f4[idx4]     = *reinterpret_cast<const float4 *>(&s_v[i][d]);
        W_f4[idx4]     = wv;
        U_f4[idx4]     = uv;
    }

    if (tid < 16) {
        G_out[(size_t)chunk_gid * 16u + (size_t)tid] = s_G[tid];
    }
    size_t base_cc = (size_t)chunk_gid * 256u;
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        P_out[base_cc + (size_t)idx] = s_P[i][j];
        T_out[base_cc + (size_t)idx] = s_T[i][j];
    }
}

/* ============================================================================
 * FORWARD KERNEL 2: Inter-chunk State Propagation (Column-tiled BV=32 + WMMA)
 * Grid:  (B * H, ceil(D16 / 32))
 * Block: 128 threads (4 warps)
 *
 * For each chunk c = 0 .. NC - 1:
 *   1. Save S_c[:, v_off..v_off+32] -> S_chk[bh, c, :, v_off..v_off+32]
 *   2. WS = W_c @ S_c_tile             (16xD16 @ D16x32 via WMMA)
 *   3. Delta_tile = U_c_tile - WS      -> store to Delta_buf
 *   4. S_next_tile = G[15]*S_c_tile + K_tilde_c^T @ Delta_tile (D16x16 @ 16x32 via WMMA)
 * ============================================================================ */
template <typename ActT>
__global__ __launch_bounds__(128, 2)
static void k_gdn_chunk_state_prop_fwd(
    const float * __restrict__ K_hat,
    const float * __restrict__ W_buf,
    const float * __restrict__ U_buf,
    const float * __restrict__ G_buf,
    const float * __restrict__ P_buf,
    float * __restrict__ Delta_buf,
    float * __restrict__ S_chk,
    int B, int H, int D16, int NC)
{
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    int bh    = blockIdx.x;
    int v_blk = blockIdx.y;
    if (bh >= B * H) return;
    int v_off = v_blk * TKM_GDN_BV;
    if (v_off >= D16) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;

    /* Static SMEM: 16384 + 8192 + 4096 + 2048 + 1024 = 31,744 B (~31 KB <= 48 KB) */
    __shared__ alignas(16) float s_S[128][32];
    __shared__ alignas(16) WmmaT s_Sh[128][32];
    __shared__ alignas(16) WmmaT s_wk[16][128];
    __shared__ alignas(16) float s_ws[16][32];
    __shared__ alignas(16) WmmaT s_dh[16][32];

    /* Initialize S_tile = 0 */
    int s_elems = D16 * 32;
    for (int idx = tid; idx < s_elems; idx += 128) {
        s_S[idx >> 5][idx & 31] = 0.0f;
    }
    __syncthreads();

    int n_m_tiles = D16 >> 4; /* D16 / 16 (1..8) */
    int total_s_tiles = n_m_tiles * 2; /* 2 N-tiles (0, 16) */
    int s_elems4  = s_elems >> 2;
    int d4_cols   = D16 >> 2;
    int cd_elems4 = 16 * d4_cols;

    for (int c = 0; c < NC; c++) {
        int chunk_gid = bh * NC + c;
        size_t base_cd = (size_t)chunk_gid * 16u * (size_t)D16;
        size_t base_dd = (size_t)chunk_gid * (size_t)D16 * (size_t)D16;

        /* 1. Save S_c to S_chk (float4 vectorized) and convert to WmmaT in s_Sh */
        for (int idx4 = tid; idx4 < s_elems4; idx4 += 128) {
            int d  = idx4 >> 3;
            int lv = (idx4 & 7) << 2;
            float4 sv = *reinterpret_cast<const float4 *>(&s_S[d][lv]);
            if (v_off + lv < D16) {
                *reinterpret_cast<float4 *>(S_chk + base_dd + (size_t)d * (size_t)D16 + (size_t)(v_off + lv)) = sv;
            }
            s_Sh[d][lv + 0] = gdn_from_float<WmmaT>(sv.x);
            s_Sh[d][lv + 1] = gdn_from_float<WmmaT>(sv.y);
            s_Sh[d][lv + 2] = gdn_from_float<WmmaT>(sv.z);
            s_Sh[d][lv + 3] = gdn_from_float<WmmaT>(sv.w);
        }

        /* Load W_c (16 x D16) into s_wk as WmmaT (float4 vectorized) */
        const float4 *W_f4 = reinterpret_cast<const float4 *>(W_buf + base_cd);
        for (int idx4 = tid; idx4 < cd_elems4; idx4 += 128) {
            int i = idx4 / d4_cols;
            int d = (idx4 % d4_cols) << 2;
            float4 wv = __ldg(&W_f4[idx4]);
            s_wk[i][d + 0] = gdn_from_float<WmmaT>(wv.x);
            s_wk[i][d + 1] = gdn_from_float<WmmaT>(wv.y);
            s_wk[i][d + 2] = gdn_from_float<WmmaT>(wv.z);
            s_wk[i][d + 3] = gdn_from_float<WmmaT>(wv.w);
        }
        __syncthreads();

        /* 2. WS = W_c @ S_c_tile (16 x D16 @ D16 x 32 -> 16 x 32) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (wid < 2) {
            int n_off = wid * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < D16; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_wk[0][k], 128);
                wmma::load_matrix_sync(fb, &s_Sh[k][n_off], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_ws[0][n_off], acc, 32, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < 512; idx += 128) {
            int i = idx >> 5;
            int lv = idx & 31;
            float sum = 0.0f;
            for (int d = 0; d < D16; d++) sum = fmaf(gdn_to_float<WmmaT>(s_wk[i][d]), s_S[d][lv], sum);
            s_ws[i][lv] = sum;
        }
#endif
        __syncthreads();

        /* 3. Delta = U - WS -> store to Delta_buf and s_dh (512 floats = 128 float4, exact 1 per thread) */
        {
            int i  = tid >> 3;
            int lv = (tid & 7) << 2;
            float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v_off + lv < D16) {
                size_t u_off = base_cd + (size_t)i * (size_t)D16 + (size_t)(v_off + lv);
                float4 uv = __ldg(reinterpret_cast<const float4 *>(U_buf + u_off));
                float4 ws = *reinterpret_cast<const float4 *>(&s_ws[i][lv]);
                dv.x = uv.x - ws.x; dv.y = uv.y - ws.y; dv.z = uv.z - ws.z; dv.w = uv.w - ws.w;
                *reinterpret_cast<float4 *>(Delta_buf + u_off) = dv;
            }
            s_dh[i][lv + 0] = gdn_from_float<WmmaT>(dv.x);
            s_dh[i][lv + 1] = gdn_from_float<WmmaT>(dv.y);
            s_dh[i][lv + 2] = gdn_from_float<WmmaT>(dv.z);
            s_dh[i][lv + 3] = gdn_from_float<WmmaT>(dv.w);
        }

        /* Load K_tilde[j][d] = P[15][j] * K_hat[j][d] into s_wk as WmmaT (float4 vectorized) */
        const float  *P_last = P_buf + (size_t)chunk_gid * 256u + 15u * 16u;
        const float4 *K_f4   = reinterpret_cast<const float4 *>(K_hat + base_cd);
        for (int idx4 = tid; idx4 < cd_elems4; idx4 += 128) {
            int j = idx4 / d4_cols;
            int d = (idx4 % d4_cols) << 2;
            float pj = P_last[j];
            float4 kv = __ldg(&K_f4[idx4]);
            s_wk[j][d + 0] = gdn_from_float<WmmaT>(pj * kv.x);
            s_wk[j][d + 1] = gdn_from_float<WmmaT>(pj * kv.y);
            s_wk[j][d + 2] = gdn_from_float<WmmaT>(pj * kv.z);
            s_wk[j][d + 3] = gdn_from_float<WmmaT>(pj * kv.w);
        }
        __syncthreads();

        /* 4. S_next = G[15] * S_c + K_tilde^T @ Delta (D16 x 16 @ 16 x 32 -> D16 x 32) */
        float g_last = G_buf[(size_t)chunk_gid * 16u + 15u];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        for (int tile = wid; tile < total_s_tiles; tile += 4) {
            int m_off = (tile >> 1) * 16;
            int n_off = (tile & 1) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &s_S[m_off][n_off], 32, wmma::mem_row_major);
            for (int e = 0; e < acc.num_elements; e++) acc.x[e] *= g_last;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::col_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &s_wk[0][m_off], 128);
            wmma::load_matrix_sync(fb, &s_dh[0][n_off], 32);
            wmma::mma_sync(acc, fa, fb, acc);
            wmma::store_matrix_sync(&s_S[m_off][n_off], acc, 32, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < s_elems; idx += 128) {
            int d  = idx >> 5;
            int lv = idx & 31;
            float sum = g_last * s_S[d][lv];
            for (int j = 0; j < 16; j++) sum = fmaf(gdn_to_float<WmmaT>(s_wk[j][d]), gdn_to_float<WmmaT>(s_dh[j][lv]), sum);
            s_S[d][lv] = sum;
        }
#endif
        __syncthreads();
    }
}

/* ============================================================================
 * FORWARD KERNEL 3: Intra-chunk Output Fusion (Parallel across all chunks & BV)
 * Grid:  (B * H * NC, ceil(D16 / 32))
 * Block: 128 threads (4 warps)
 *
 * O_tile = (diag(G) * Q_hat) @ S_c_tile + A_causal @ Delta_tile
 * where A_causal[i][j] = (i >= j) ? P[i][j] * (Q_hat[i] . K_hat[j]) : 0.
 * ============================================================================ */
template <typename ActT>
__global__ __launch_bounds__(128, 2)
static void k_gdn_chunk_output_fwd(
    const float * __restrict__ Q_hat,
    const float * __restrict__ K_hat,
    const float * __restrict__ Delta_buf,
    const float * __restrict__ G_buf,
    const float * __restrict__ P_buf,
    const float * __restrict__ S_chk,
    __half      * __restrict__ Out_h,
    int B, int T_len, int H, int D, int D16, int NC, int is_bf16)
{
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    int chunk_gid = blockIdx.x;
    int v_blk     = blockIdx.y;
    int c  = chunk_gid % NC;
    int bh = chunk_gid / NC;
    int b  = bh / H;
    int h  = bh % H;
    if (b >= B) return;
    int v_off = v_blk * TKM_GDN_BV;
    if (v_off >= D) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int t0  = c * TKM_GDN_C;
    int L   = T_len - t0;
    if (L > TKM_GDN_C) L = TKM_GDN_C;

    /* Static SMEM: 4096 + 4096 + 8192 + 1024 + 512 + 1024 + 2048 = 20,992 B (~20.5 KB) */
    __shared__ alignas(16) WmmaT s_q[16][128];
    __shared__ alignas(16) WmmaT s_k[16][128];
    __shared__ alignas(16) WmmaT s_Sh[128][32];
    __shared__ alignas(16) float s_Af[16][16];
    __shared__ alignas(16) WmmaT s_Ah[16][16];
    __shared__ alignas(16) WmmaT s_dh[16][32];
    __shared__ alignas(16) float s_out[16][32];

    size_t base_cd = (size_t)chunk_gid * 16u * (size_t)D16;
    size_t base_dd = (size_t)chunk_gid * (size_t)D16 * (size_t)D16;
    int cd_elems = 16 * D16;

    for (int idx = tid; idx < cd_elems; idx += 128) {
        int i = idx / D16;
        int d = idx % D16;
        s_q[i][d] = gdn_from_float<WmmaT>(Q_hat[base_cd + (size_t)idx]);
        s_k[i][d] = gdn_from_float<WmmaT>(K_hat[base_cd + (size_t)idx]);
    }
    int s_elems = D16 * 32;
    for (int idx = tid; idx < s_elems; idx += 128) {
        int d  = idx >> 5;
        int lv = idx & 31;
        float sv = (v_off + lv < D16) ? S_chk[base_dd + (size_t)d * (size_t)D16 + (size_t)(v_off + lv)] : 0.0f;
        s_Sh[d][lv] = gdn_from_float<WmmaT>(sv);
    }
    for (int idx = tid; idx < 512; idx += 128) {
        int i  = idx >> 5;
        int lv = idx & 31;
        float dv = (v_off + lv < D16) ? Delta_buf[base_cd + (size_t)i * (size_t)D16 + (size_t)(v_off + lv)] : 0.0f;
        s_dh[i][lv] = gdn_from_float<WmmaT>(dv);
    }
    __syncthreads();

    /* 1. Compute Q @ K^T via WMMA (warp 0) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (wid == 0) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < D16; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &s_q[0][k], 128);
            wmma::load_matrix_sync(fb, &s_k[0][k], 128);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(&s_Af[0][0], acc, 16, wmma::mem_row_major);
    }
#else
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        float sum = 0.0f;
        if (i >= j) {
            for (int d = 0; d < D16; d++) sum = fmaf(gdn_to_float<WmmaT>(s_q[i][d]), gdn_to_float<WmmaT>(s_k[j][d]), sum);
        }
        s_Af[i][j] = sum;
    }
#endif
    __syncthreads();

    /* Mask A_causal = (i >= j) ? P[i][j] * (Q K^T)[i][j] : 0, and scale s_q by G[i] */
    const float *P_ptr = P_buf + (size_t)chunk_gid * 256u;
    const float *G_ptr = G_buf + (size_t)chunk_gid * 16u;
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        float av = (i >= j) ? (P_ptr[idx] * s_Af[i][j]) : 0.0f;
        s_Ah[i][j] = gdn_from_float<WmmaT>(av);
    }
    for (int idx = tid; idx < cd_elems; idx += 128) {
        int i = idx / D16;
        int d = idx % D16;
        s_q[i][d] = gdn_from_float<WmmaT>(G_ptr[i] * Q_hat[base_cd + (size_t)idx]);
    }
    __syncthreads();

    /* 2. O = (diag(G) Q) @ S_tile + A_causal @ Delta_tile */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (wid < 2) {
        int n_off = wid * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < D16; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &s_q[0][k], 128);
            wmma::load_matrix_sync(fb, &s_Sh[k][n_off], 32);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &s_Ah[0][0], 16);
            wmma::load_matrix_sync(fb, &s_dh[0][n_off], 32);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(&s_out[0][n_off], acc, 32, wmma::mem_row_major);
    }
#else
    for (int idx = tid; idx < 512; idx += 128) {
        int i  = idx >> 5;
        int lv = idx & 31;
        float sum = 0.0f;
        for (int d = 0; d < D16; d++) sum = fmaf(gdn_to_float<WmmaT>(s_q[i][d]), gdn_to_float<WmmaT>(s_Sh[d][lv]), sum);
        for (int j = 0; j < 16; j++)  sum = fmaf(gdn_to_float<WmmaT>(s_Ah[i][j]), gdn_to_float<WmmaT>(s_dh[j][lv]), sum);
        s_out[i][lv] = sum;
    }
#endif
    __syncthreads();

    /* 3. Write Out_h */
    int inner = H * D;
    for (int idx = tid; idx < 512; idx += 128) {
        int i  = idx >> 5;
        int lv = idx & 31;
        int d  = v_off + lv;
        if (i < L && d < D) {
            size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + i);
            gdn_st_act(Out_h, row * (size_t)inner + (size_t)(h * D + d), s_out[i][lv], is_bf16);
        }
    }
}

/* ============================================================================
 * BACKWARD KERNEL 1: Reverse Inter-chunk dS Propagation + dDelta, Z, dV
 * Grid:  (B * H, ceil(D16 / 32))
 * Block: 128 threads (4 warps)
 *
 * Sweeps chunks c = NC - 1 down to 0:
 *   1. Save dS_next_tile -> dS_chk[bh, c, :, v_off..v_off+32]
 *   2. dDelta = A_causal^T @ dO_tile + K_tilde @ dS_next_tile
 *   3. Z = T^T @ dDelta
 *   4. Write dV = diag(beta) * Z directly into dQKV_h
 *   5. dS_c = G[15] * dS_next + (diag(G) Q)^T @ dO_tile - W^T @ dDelta
 * ============================================================================ */
template <typename ActT>
__global__ __launch_bounds__(128, 2)
static void k_gdn_chunk_dS_prop_bwd(
    const float  * __restrict__ Q_hat,
    const float  * __restrict__ K_hat,
    const float  * __restrict__ W_buf,
    const float  * __restrict__ G_buf,
    const float  * __restrict__ P_buf,
    const float  * __restrict__ T_buf,
    const float  * __restrict__ beta_buf,
    const __half * __restrict__ dOut_h,
    float        * __restrict__ dDelta_buf,
    float        * __restrict__ Z_buf,
    float        * __restrict__ dS_chk,
    __half       * __restrict__ dQKV_h,
    int B, int T_len, int H, int D, int D16, int NC, int is_bf16)
{
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    int bh    = blockIdx.x;
    int v_blk = blockIdx.y;
    int b     = bh / H;
    int h     = bh % H;
    if (b >= B) return;
    int v_off = v_blk * TKM_GDN_BV;
    if (v_off >= D16) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int inner = H * D;

    /* Static SMEM: 16384 + 8192 + 4096 + 4096 + 1024 + 512 + 1024 + 2048 + 1024 = 38,400 B (~37.5 KB <= 48 KB) */
    __shared__ alignas(16) float s_dS[128][32];
    __shared__ alignas(16) WmmaT s_dSh[128][32];
    __shared__ alignas(16) WmmaT s_a[16][128];
    __shared__ alignas(16) WmmaT s_b[16][128];
    __shared__ alignas(16) float s_Af[16][16];
    __shared__ alignas(16) WmmaT s_Ah[16][16];
    __shared__ alignas(16) WmmaT s_do[16][32];
    __shared__ alignas(16) float s_tmp[16][32];
    __shared__ alignas(16) WmmaT s_ddh[16][32];

    int s_elems = D16 * 32;
    for (int idx = tid; idx < s_elems; idx += 128) {
        s_dS[idx >> 5][idx & 31] = 0.0f;
    }
    __syncthreads();

    int n_m_tiles     = D16 >> 4;
    int total_s_tiles = n_m_tiles * 2;
    int s_elems4      = s_elems >> 2;
    int d4_cols       = D16 >> 2;
    int cd_elems      = 16 * D16;
    int cd_elems4     = 16 * d4_cols;

    for (int c = NC - 1; c >= 0; c--) {
        int chunk_gid = bh * NC + c;
        int t0 = c * TKM_GDN_C;
        int L  = T_len - t0;
        if (L > TKM_GDN_C) L = TKM_GDN_C;

        size_t base_cd = (size_t)chunk_gid * 16u * (size_t)D16;
        size_t base_dd = (size_t)chunk_gid * (size_t)D16 * (size_t)D16;

        /* 1. Save dS_next -> dS_chk (float4 vectorized) and cast to WmmaT in s_dSh */
        for (int idx4 = tid; idx4 < s_elems4; idx4 += 128) {
            int d  = idx4 >> 3;
            int lv = (idx4 & 7) << 2;
            float4 sv = *reinterpret_cast<const float4 *>(&s_dS[d][lv]);
            if (v_off + lv < D16) {
                *reinterpret_cast<float4 *>(dS_chk + base_dd + (size_t)d * (size_t)D16 + (size_t)(v_off + lv)) = sv;
            }
            s_dSh[d][lv + 0] = gdn_from_float<WmmaT>(sv.x);
            s_dSh[d][lv + 1] = gdn_from_float<WmmaT>(sv.y);
            s_dSh[d][lv + 2] = gdn_from_float<WmmaT>(sv.z);
            s_dSh[d][lv + 3] = gdn_from_float<WmmaT>(sv.w);
        }

        /* Load Q_hat -> s_a, K_hat -> s_b (float4 vectorized), dO_tile -> s_do */
        const float4 *Q_f4 = reinterpret_cast<const float4 *>(Q_hat + base_cd);
        const float4 *K_f4 = reinterpret_cast<const float4 *>(K_hat + base_cd);
        for (int idx4 = tid; idx4 < cd_elems4; idx4 += 128) {
            int i = idx4 / d4_cols;
            int d = (idx4 % d4_cols) << 2;
            float4 qv = __ldg(&Q_f4[idx4]);
            float4 kv = __ldg(&K_f4[idx4]);
            s_a[i][d + 0] = gdn_from_float<WmmaT>(qv.x);
            s_a[i][d + 1] = gdn_from_float<WmmaT>(qv.y);
            s_a[i][d + 2] = gdn_from_float<WmmaT>(qv.z);
            s_a[i][d + 3] = gdn_from_float<WmmaT>(qv.w);
            s_b[i][d + 0] = gdn_from_float<WmmaT>(kv.x);
            s_b[i][d + 1] = gdn_from_float<WmmaT>(kv.y);
            s_b[i][d + 2] = gdn_from_float<WmmaT>(kv.z);
            s_b[i][d + 3] = gdn_from_float<WmmaT>(kv.w);
        }
        for (int idx = tid; idx < 512; idx += 128) {
            int i  = idx >> 5;
            int lv = idx & 31;
            int d  = v_off + lv;
            float dov = 0.0f;
            if (i < L && d < D) {
                size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + i);
                dov = gdn_ld_act(dOut_h, row * (size_t)inner + (size_t)(h * D + d), is_bf16);
            }
            s_do[i][lv] = gdn_from_float<WmmaT>(dov);
        }
        __syncthreads();

        /* Recompute A_causal = lower_tri((Q @ K^T) * P) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (wid == 0) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < D16; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_a[0][k], 128);
                wmma::load_matrix_sync(fb, &s_b[0][k], 128);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_Af[0][0], acc, 16, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < 256; idx += 128) {
            int i = idx >> 4;
            int j = idx & 15;
            float sum = 0.0f;
            if (i >= j) {
                for (int d = 0; d < D16; d++) sum = fmaf(gdn_to_float<WmmaT>(s_a[i][d]), gdn_to_float<WmmaT>(s_b[j][d]), sum);
            }
            s_Af[i][j] = sum;
        }
#endif
        __syncthreads();

        const float *P_ptr  = P_buf + (size_t)chunk_gid * 256u;
        const float *P_last = P_ptr + 15u * 16u;
        const float *G_ptr  = G_buf + (size_t)chunk_gid * 16u;
        for (int idx = tid; idx < 256; idx += 128) {
            int i = idx >> 4;
            int j = idx & 15;
            s_Ah[i][j] = gdn_from_float<WmmaT>((i >= j) ? (P_ptr[idx] * s_Af[i][j]) : 0.0f);
        }
        /* Scale s_b in-place by P_last[j] -> K_tilde (eliminates duplicate GMEM read of K_hat!) */
        for (int idx = tid; idx < cd_elems; idx += 128) {
            int j = idx / D16;
            int d = idx % D16;
            s_b[j][d] = gdn_from_float<WmmaT>(P_last[j] * gdn_to_float<WmmaT>(s_b[j][d]));
        }
        __syncthreads();

        /* 2. dDelta = A_causal^T @ dO_tile + K_tilde @ dS_next_tile */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (wid < 2) {
            int n_off = wid * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_Ah[0][0], 16);
                wmma::load_matrix_sync(fb, &s_do[0][n_off], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            for (int k = 0; k < D16; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_b[0][k], 128);
                wmma::load_matrix_sync(fb, &s_dSh[k][n_off], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_tmp[0][n_off], acc, 32, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < 512; idx += 128) {
            int i  = idx >> 5;
            int lv = idx & 31;
            float sum = 0.0f;
            for (int m = 0; m < 16; m++)  sum = fmaf(gdn_to_float<WmmaT>(s_Ah[m][i]), gdn_to_float<WmmaT>(s_do[m][lv]), sum);
            for (int d = 0; d < D16; d++) sum = fmaf(gdn_to_float<WmmaT>(s_b[i][d]), s_dS[d][lv], sum);
            s_tmp[i][lv] = sum;
        }
#endif
        __syncthreads();

        /* Store dDelta -> dDelta_buf (float4 vectorized) and s_ddh; load T_buf into s_Ah */
        {
            int i  = tid >> 3;
            int lv = (tid & 7) << 2;
            float4 dd = (i < L && v_off + lv < D16)
                ? *reinterpret_cast<const float4 *>(&s_tmp[i][lv])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v_off + lv < D16) {
                *reinterpret_cast<float4 *>(dDelta_buf + base_cd + (size_t)i * (size_t)D16 + (size_t)(v_off + lv)) = dd;
            }
            s_ddh[i][lv + 0] = gdn_from_float<WmmaT>(dd.x);
            s_ddh[i][lv + 1] = gdn_from_float<WmmaT>(dd.y);
            s_ddh[i][lv + 2] = gdn_from_float<WmmaT>(dd.z);
            s_ddh[i][lv + 3] = gdn_from_float<WmmaT>(dd.w);
        }
        const float *T_ptr = T_buf + (size_t)chunk_gid * 256u;
        for (int idx = tid; idx < 256; idx += 128) {
            s_Ah[idx >> 4][idx & 15] = gdn_from_float<WmmaT>(T_ptr[idx]);
        }
        __syncthreads();

        /* 3. Z = T^T @ dDelta (16 x 16 @ 16 x 32 -> 16 x 32) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (wid < 2) {
            int n_off = wid * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::col_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &s_Ah[0][0], 16);
            wmma::load_matrix_sync(fb, &s_ddh[0][n_off], 32);
            wmma::mma_sync(acc, fa, fb, acc);
            wmma::store_matrix_sync(&s_tmp[0][n_off], acc, 32, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < 512; idx += 128) {
            int i  = idx >> 5;
            int lv = idx & 31;
            float sum = 0.0f;
            for (int m = i; m < 16; m++) sum = fmaf(gdn_to_float<WmmaT>(s_Ah[m][i]), gdn_to_float<WmmaT>(s_ddh[m][lv]), sum);
            s_tmp[i][lv] = sum;
        }
#endif
        __syncthreads();

        /* 4. Store Z -> Z_buf (float4 vectorized) and write dV = beta * Z directly into dQKV_h */
        {
            int i  = tid >> 3;
            int lv = (tid & 7) << 2;
            int d0 = v_off + lv;
            float4 zv = (i < L && d0 < D16)
                ? *reinterpret_cast<const float4 *>(&s_tmp[i][lv])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (d0 < D16) {
                *reinterpret_cast<float4 *>(Z_buf + base_cd + (size_t)i * (size_t)D16 + (size_t)d0) = zv;
            }
            if (i < L && d0 < D) {
                float bt = beta_buf[(size_t)bh * (size_t)T_len + (size_t)(t0 + i)];
                size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + i);
                size_t base_v = row * (size_t)(3 * inner) + (size_t)(2 * inner + h * D + d0);
                if (d0 + 0 < D) gdn_st_act(dQKV_h, base_v + 0, bt * zv.x, is_bf16);
                if (d0 + 1 < D) gdn_st_act(dQKV_h, base_v + 1, bt * zv.y, is_bf16);
                if (d0 + 2 < D) gdn_st_act(dQKV_h, base_v + 2, bt * zv.z, is_bf16);
                if (d0 + 3 < D) gdn_st_act(dQKV_h, base_v + 3, bt * zv.w, is_bf16);
            }
        }

        /* Prepare s_a = diag(G) * Q_hat in-place (zero GMEM read!), s_b = -W_buf (float4 vectorized) */
        const float4 *W_f4 = reinterpret_cast<const float4 *>(W_buf + base_cd);
        for (int idx4 = tid; idx4 < cd_elems4; idx4 += 128) {
            int i = idx4 / d4_cols;
            int d = (idx4 % d4_cols) << 2;
            float gi = G_ptr[i];
            s_a[i][d + 0] = gdn_from_float<WmmaT>(gi * gdn_to_float<WmmaT>(s_a[i][d + 0]));
            s_a[i][d + 1] = gdn_from_float<WmmaT>(gi * gdn_to_float<WmmaT>(s_a[i][d + 1]));
            s_a[i][d + 2] = gdn_from_float<WmmaT>(gi * gdn_to_float<WmmaT>(s_a[i][d + 2]));
            s_a[i][d + 3] = gdn_from_float<WmmaT>(gi * gdn_to_float<WmmaT>(s_a[i][d + 3]));
            float4 wv = __ldg(&W_f4[idx4]);
            s_b[i][d + 0] = gdn_from_float<WmmaT>(-wv.x);
            s_b[i][d + 1] = gdn_from_float<WmmaT>(-wv.y);
            s_b[i][d + 2] = gdn_from_float<WmmaT>(-wv.z);
            s_b[i][d + 3] = gdn_from_float<WmmaT>(-wv.w);
        }
        __syncthreads();

        /* 5. dS_c = G[15] * dS_next + (diag(G) Q)^T @ dO_tile + (-W)^T @ dDelta_tile */
        float g_last = G_ptr[15];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        for (int tile = wid; tile < total_s_tiles; tile += 4) {
            int m_off = (tile >> 1) * 16;
            int n_off = (tile & 1) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &s_dS[m_off][n_off], 32, wmma::mem_row_major);
            for (int e = 0; e < acc.num_elements; e++) acc.x[e] *= g_last;
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_a[0][m_off], 128);
                wmma::load_matrix_sync(fb, &s_do[0][n_off], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::col_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &s_b[0][m_off], 128);
                wmma::load_matrix_sync(fb, &s_ddh[0][n_off], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_dS[m_off][n_off], acc, 32, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < s_elems; idx += 128) {
            int d  = idx >> 5;
            int lv = idx & 31;
            float sum = g_last * s_dS[d][lv];
            for (int i = 0; i < 16; i++) {
                sum = fmaf(gdn_to_float<WmmaT>(s_a[i][d]), gdn_to_float<WmmaT>(s_do[i][lv]), sum);
                sum = fmaf(gdn_to_float<WmmaT>(s_b[i][d]), gdn_to_float<WmmaT>(s_ddh[i][lv]), sum);
            }
            s_dS[d][lv] = sum;
        }
#endif
        __syncthreads();
    }
}

/* ============================================================================
 * BACKWARD KERNEL 2: Intra-chunk Gradients (dQ, dK, d_gamma, d_beta, dBA, db_ba)
 * Grid:  (B * H * NC)
 * Block: 128 threads (4 warps)
 *
 * Parallel across ALL B * H * NC chunks!
 * Loops over V-dimension in BV=32 tiles with WMMA to compute:
 *   dO @ S_c^T, Z @ S_c^T, Delta @ dS_next^T, KS = K @ S_c,
 *   dG_next = frob(S_c, dS_next), dA = dO @ Delta^T, dM = -Z @ Delta^T,
 * then backprops through Q/K L2-norm and built-in/hooked gates.
 * ============================================================================ */
template <typename ActT>
__global__ __launch_bounds__(128, 2)
static void k_gdn_chunk_grads_bwd(
    const __half * __restrict__ QKV_h,
    const __half * __restrict__ dOut_h,
    const float  * __restrict__ Q_hat,
    const float  * __restrict__ K_hat,
    const float  * __restrict__ V_buf,
    const float  * __restrict__ Delta_buf,
    const float  * __restrict__ Z_buf,
    const float  * __restrict__ G_buf,
    const float  * __restrict__ P_buf,
    const float  * __restrict__ gamma_buf,
    const float  * __restrict__ beta_buf,
    const float  * __restrict__ S_chk,
    const float  * __restrict__ dS_chk,
    __half       * __restrict__ dQKV_h,
    __half       * __restrict__ dBA_h,      /* non-NULL for built-in gates */
    float        * __restrict__ db_ba,      /* non-NULL for built-in gates */
    float        * __restrict__ dgamma_out, /* non-NULL for hooked gates */
    float        * __restrict__ dbeta_out,  /* non-NULL for hooked gates */
    int B, int T_len, int H, int D, int D16, int NC, int is_bf16)
{
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    int chunk_gid = blockIdx.x;
    int c  = chunk_gid % NC;
    int bh = chunk_gid / NC;
    int b  = bh / H;
    int h  = bh % H;
    if (b >= B) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int t0  = c * TKM_GDN_C;
    int L   = T_len - t0;
    if (L > TKM_GDN_C) L = TKM_GDN_C;
    int inner = H * D;
    float inv_sqrt_d = rsqrtf((float)D);

    /* Static SMEM:
     * s_dq[16][128] (8K) + s_dk[16][128] (8K) + s_dkt[16][128] (8K) + s_S_tile[128][32] half (8K)
     * + s_do_t[16][32] half (1K) + s_z_t[16][32] half (1K) + s_del_t[16][32] half (1K)
     * + s_ks[16][32] float (2K) + s_dA[16][16] (1K) + s_dM[16][16] (1K)
     * + s_P[16][16] (1K) + s_dP[16][16] (1K) + s_G[16] + s_dG[16] + s_beta[16] + s_dbeta[16] + s_dG_next
     * Total 42,244 B (~41.3 KB) <= 48 KB! */
    __shared__ alignas(16) float s_dq[16][128];
    __shared__ alignas(16) float s_dk[16][128];
    __shared__ alignas(16) float s_dkt[16][128];
    __shared__ alignas(16) WmmaT s_S_tile[128][32];
    __shared__ alignas(16) WmmaT s_do_t[16][32];
    __shared__ alignas(16) WmmaT s_z_t[16][32];
    __shared__ alignas(16) WmmaT s_del_t[16][32];
    __shared__ alignas(16) float  s_ks[16][32];
    __shared__ alignas(16) float  s_dA[16][16];
    __shared__ alignas(16) float  s_dM[16][16];
    __shared__ alignas(16) float  s_P[16][16];
    __shared__ alignas(16) float  s_dP[16][16];
    __shared__ float s_G[16];
    __shared__ float s_dG[16];
    __shared__ float s_beta[16];
    __shared__ float s_dbeta[16];
    __shared__ float s_dG_next;

    size_t base_cd = (size_t)chunk_gid * 16u * (size_t)D16;
    size_t base_dd = (size_t)chunk_gid * (size_t)D16 * (size_t)D16;
    size_t base_cc = (size_t)chunk_gid * 256u;
    int cd_elems   = 16 * D16;

    for (int idx = tid; idx < cd_elems; idx += 128) {
        int i = idx / D16;
        int d = idx % D16;
        s_dq[i][d]  = 0.0f;
        s_dk[i][d]  = 0.0f;
        s_dkt[i][d] = 0.0f;
    }
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        s_dA[i][j] = 0.0f;
        s_dM[i][j] = 0.0f;
        s_P[i][j]  = P_buf[base_cc + (size_t)idx];
        s_dP[i][j] = 0.0f;
    }
    if (tid < 16) {
        s_G[tid]     = G_buf[(size_t)chunk_gid * 16u + (size_t)tid];
        s_dG[tid]    = 0.0f;
        s_beta[tid]  = (tid < L) ? beta_buf[(size_t)bh * (size_t)T_len + (size_t)(t0 + tid)] : 0.0f;
        s_dbeta[tid] = 0.0f;
    }
    if (tid == 0) s_dG_next = 0.0f;
    __syncthreads();

    /* 1. Tile over V-dimension (v_off = 0, 32, ..., D16-32) */
    int n_d_tiles = D16 >> 4;
    float dG_next_part = 0.0f;

    for (int v_off = 0; v_off < D16; v_off += TKM_GDN_BV) {
        /* Load dO_t, Z_t, Delta_t (16 x 32) and S_c[:, v_off..v_off+32] (D16 x 32) */
        for (int idx = tid; idx < 512; idx += 128) {
            int i  = idx >> 5;
            int lv = idx & 31;
            int vd = v_off + lv;
            float dov = 0.0f;
            if (i < L && vd < D) {
                size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + i);
                dov = gdn_ld_act(dOut_h, row * (size_t)inner + (size_t)(h * D + vd), is_bf16);
            }
            s_do_t[i][lv]  = gdn_from_float<WmmaT>(dov);
            s_z_t[i][lv]   = gdn_from_float<WmmaT>((vd < D16) ? Z_buf[base_cd + (size_t)i * (size_t)D16 + (size_t)vd] : 0.0f);
            s_del_t[i][lv] = gdn_from_float<WmmaT>((vd < D16) ? Delta_buf[base_cd + (size_t)i * (size_t)D16 + (size_t)vd] : 0.0f);
        }
        int s_elems = D16 * 32;
        for (int idx = tid; idx < s_elems; idx += 128) {
            int d  = idx >> 5;
            int lv = idx & 31;
            int vd = v_off + lv;
            float sc = (vd < D16) ? S_chk[base_dd + (size_t)d * (size_t)D16 + (size_t)vd] : 0.0f;
            float ds = (vd < D16) ? dS_chk[base_dd + (size_t)d * (size_t)D16 + (size_t)vd] : 0.0f;
            s_S_tile[d][lv] = gdn_from_float<WmmaT>(sc);
            dG_next_part = fmaf(sc, ds, dG_next_part);
        }
        __syncthreads();

        /* Accumulate dA += dO_t @ Delta_t^T (warp 0) and dM += Z_t @ Delta_t^T (warp 1; negated later at Step 6) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (wid == 0) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &s_dA[0][0], 16, wmma::mem_row_major);
            for (int k = 0; k < 32; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_do_t[0][k], 32);
                wmma::load_matrix_sync(fb, &s_del_t[0][k], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_dA[0][0], acc, 16, wmma::mem_row_major);
        } else if (wid == 1) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &s_dM[0][0], 16, wmma::mem_row_major);
            for (int k = 0; k < 32; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_z_t[0][k], 32);
                wmma::load_matrix_sync(fb, &s_del_t[0][k], 32);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(&s_dM[0][0], acc, 16, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < 256; idx += 128) {
            int i = idx >> 4;
            int j = idx & 15;
            float sa = 0.0f, sm = 0.0f;
            for (int lv = 0; lv < 32; lv++) {
                float delv = gdn_to_float<WmmaT>(s_del_t[j][lv]);
                sa = fmaf(gdn_to_float<WmmaT>(s_do_t[i][lv]), delv, sa);
                sm = fmaf(gdn_to_float<WmmaT>(s_z_t[i][lv]),  delv, sm);
            }
            s_dA[i][j] += sa;
            s_dM[i][j] += sm;
        }
#endif

        /* Accumulate s_dq += dO_t @ S_tile^T and s_dk += Z_t @ S_tile^T (across all 4 warps) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        for (int dt = wid; dt < n_d_tiles; dt += 4) {
            int d_off = dt * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> aq, ak;
            wmma::load_matrix_sync(aq, &s_dq[0][d_off], 128, wmma::mem_row_major);
            wmma::load_matrix_sync(ak, &s_dk[0][d_off], 128, wmma::mem_row_major);
            for (int k = 0; k < 32; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fdo, fz;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fs;
                wmma::load_matrix_sync(fdo, &s_do_t[0][k], 32);
                wmma::load_matrix_sync(fz,  &s_z_t[0][k],  32);
                wmma::load_matrix_sync(fs,  &s_S_tile[d_off][k], 32);
                wmma::mma_sync(aq, fdo, fs, aq);
                wmma::mma_sync(ak, fz,  fs, ak);
            }
            wmma::store_matrix_sync(&s_dq[0][d_off], aq, 128, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_dk[0][d_off], ak, 128, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < cd_elems; idx += 128) {
            int i = idx / D16;
            int d = idx % D16;
            float sq = 0.0f, sk = 0.0f;
            for (int lv = 0; lv < 32; lv++) {
                float sv = gdn_to_float<WmmaT>(s_S_tile[d][lv]);
                sq = fmaf(gdn_to_float<WmmaT>(s_do_t[i][lv]), sv, sq);
                sk = fmaf(gdn_to_float<WmmaT>(s_z_t[i][lv]),  sv, sk);
            }
            s_dq[i][d] += sq;
            s_dk[i][d] += sk;
        }
#endif

        /* Compute KS_tile = K_hat @ S_tile (16 x D16 @ D16 x 32 -> 16 x 32) for dG_R and d_beta_R.
         * Reuse dead s_do_t[16][32] to stage K_hat tiles and run on Tensor Cores (2 warps). */
        __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> aks;
            if (wid < 2) wmma::fill_fragment(aks, 0.0f);
            for (int d_off = 0; d_off < D16; d_off += 32) {
                for (int idx = tid; idx < 512; idx += 128) {
                    int i  = idx >> 5;
                    int ld = idx & 31;
                    int dd = d_off + ld;
                    float kv = (i < L && dd < D) ? K_hat[base_cd + (size_t)i * (size_t)D16 + (size_t)dd] : 0.0f;
                    s_do_t[i][ld] = gdn_from_float<WmmaT>(kv);
                }
                __syncthreads();
                if (wid < 2) {
                    int v_col = wid * 16;
                    for (int dk = 0; dk < 32 && (d_off + dk) < D16; dk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fk;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fs;
                        wmma::load_matrix_sync(fk, &s_do_t[0][dk], 32);
                        wmma::load_matrix_sync(fs, &s_S_tile[d_off + dk][v_col], 32);
                        wmma::mma_sync(aks, fk, fs, aks);
                    }
                }
                __syncthreads();
            }
            if (wid < 2) {
                wmma::store_matrix_sync(&s_ks[0][wid * 16], aks, 32, wmma::mem_row_major);
            }
        }
#else
        for (int idx = tid; idx < 512; idx += 128) {
            int i  = idx >> 5;
            int lv = idx & 31;
            float ks = 0.0f;
            if (i < L) {
                for (int d = 0; d < D; d++) {
                    ks = fmaf(K_hat[base_cd + (size_t)i * (size_t)D16 + (size_t)d],
                              gdn_to_float<WmmaT>(s_S_tile[d][lv]), ks);
                }
            }
            s_ks[i][lv] = ks;
        }
#endif
        __syncthreads();

        /* Reduce dG_R[i] -= beta[i] * dot(Z[i], KS[i]) and dbeta_R[i] += dot(Z[i], V[i] - G[i]*KS[i])
         * across all 128 threads (8 threads per row). */
        {
            int i   = tid >> 3;
            int sub = tid & 7;
            float dg_part = 0.0f, db_part = 0.0f;
            if (i < L) {
                float gi = s_G[i];
                for (int lv = sub; lv < 32; lv += 8) {
                    int vd = v_off + lv;
                    if (vd < D) {
                        float zv  = Z_buf[base_cd + (size_t)i * (size_t)D16 + (size_t)vd];
                        float vv  = V_buf[base_cd + (size_t)i * (size_t)D16 + (size_t)vd];
                        float ksv = s_ks[i][lv];
                        dg_part = fmaf(zv, ksv, dg_part);
                        db_part = fmaf(zv, vv - gi * ksv, db_part);
                    }
                }
            }
            dg_part += __shfl_xor_sync(0xffffffffu, dg_part, 4);
            dg_part += __shfl_xor_sync(0xffffffffu, dg_part, 2);
            dg_part += __shfl_xor_sync(0xffffffffu, dg_part, 1);
            db_part += __shfl_xor_sync(0xffffffffu, db_part, 4);
            db_part += __shfl_xor_sync(0xffffffffu, db_part, 2);
            db_part += __shfl_xor_sync(0xffffffffu, db_part, 1);
            if (sub == 0 && i < L) {
                s_dG[i]    -= s_beta[i] * dg_part;
                s_dbeta[i] += db_part;
            }
        }
        __syncthreads();

        /* Load dS_chk[:, v_off..v_off+32] into s_S_tile -> accumulate s_dkt += Delta_t @ dS_tile^T */
        for (int idx = tid; idx < s_elems; idx += 128) {
            int d  = idx >> 5;
            int lv = idx & 31;
            int vd = v_off + lv;
            s_S_tile[d][lv] = gdn_from_float<WmmaT>((vd < D16) ? dS_chk[base_dd + (size_t)d * (size_t)D16 + (size_t)vd] : 0.0f);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        for (int dt = wid; dt < n_d_tiles; dt += 4) {
            int d_off = dt * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> akt;
            wmma::load_matrix_sync(akt, &s_dkt[0][d_off], 128, wmma::mem_row_major);
            for (int k = 0; k < 32; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fdel;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fds;
                wmma::load_matrix_sync(fdel, &s_del_t[0][k], 32);
                wmma::load_matrix_sync(fds,  &s_S_tile[d_off][k], 32);
                wmma::mma_sync(akt, fdel, fds, akt);
            }
            wmma::store_matrix_sync(&s_dkt[0][d_off], akt, 128, wmma::mem_row_major);
        }
#else
        for (int idx = tid; idx < cd_elems; idx += 128) {
            int i = idx / D16;
            int d = idx % D16;
            float skt = 0.0f;
            for (int lv = 0; lv < 32; lv++) {
                skt = fmaf(gdn_to_float<WmmaT>(s_del_t[i][lv]), gdn_to_float<WmmaT>(s_S_tile[d][lv]), skt);
            }
            s_dkt[i][d] += skt;
        }
#endif
        __syncthreads();
    }

    /* Block-reduce dG_next_part across 128 threads -> s_dG_next */
    {
        for (int m = 16; m >= 1; m >>= 1) dG_next_part += __shfl_xor_sync(0xffffffffu, dG_next_part, m);
        if ((tid & 31) == 0) atomicAdd(&s_dG_next, dG_next_part);
    }
    __syncthreads();

    /* Cache K_hat (16 x D16 float <= 8 KB) into dead s_S_tile[128][32] (8 KB) */
    float *s_khat = reinterpret_cast<float*>(&s_S_tile[0][0]);
    for (int idx = tid; idx < cd_elems; idx += 128) {
        s_khat[idx] = K_hat[base_cd + (size_t)idx];
    }
    __syncthreads();

    /* 2. Finalize dG_O and dP_state across all 128 threads (8 threads per row) */
    {
        int i   = tid >> 3;
        int sub = tid & 7;
        float dg_o = 0.0f, dp_st = 0.0f;
        if (i < L) {
            for (int d = sub; d < D; d += 8) {
                float qv = Q_hat[base_cd + (size_t)i * (size_t)D16 + (size_t)d];
                float kv = s_khat[i * D16 + d];
                dg_o  = fmaf(s_dq[i][d],  qv, dg_o);
                dp_st = fmaf(s_dkt[i][d], kv, dp_st);
            }
        }
        dg_o  += __shfl_xor_sync(0xffffffffu, dg_o,  4);
        dg_o  += __shfl_xor_sync(0xffffffffu, dg_o,  2);
        dg_o  += __shfl_xor_sync(0xffffffffu, dg_o,  1);
        dp_st += __shfl_xor_sync(0xffffffffu, dp_st, 4);
        dp_st += __shfl_xor_sync(0xffffffffu, dp_st, 2);
        dp_st += __shfl_xor_sync(0xffffffffu, dp_st, 1);
        if (sub == 0) {
            if (i < L) {
                s_dG[i]     += dg_o;
                s_dP[15][i] += dp_st;
            }
            if (i == 15) s_dG[15] += s_dG_next;
        }
    }
    __syncthreads();

    /* Negate s_dM (since dM = -Z @ Delta^T) and restrict dA to i>=j, dM to i>j;
     * compute dP_A, dP_M, and stash dbeta_M terms in dead s_ks[16][16] (zero duplicate KK dot!) */
    for (int idx = tid; idx < 256; idx += 128) {
        int i = idx >> 4;
        int j = idx & 15;
        float da = (i >= j && i < L) ? s_dA[i][j] : 0.0f;
        float dm = (i > j  && i < L) ? (-s_dM[i][j]) : 0.0f;
        s_dA[i][j] = da;
        s_dM[i][j] = dm;
        float db_term = 0.0f;
        if (i > j && i < L) {
            float qk = 0.0f, kk = 0.0f;
            for (int d = 0; d < D; d++) {
                float kj = s_khat[j * D16 + d];
                qk = fmaf(Q_hat[base_cd + (size_t)i * (size_t)D16 + (size_t)d], kj, qk);
                kk = fmaf(s_khat[i * D16 + d], kj, kk);
            }
            s_dP[i][j] += da * qk + dm * s_beta[i] * kk;
            db_term = dm * s_P[i][j] * kk;
        }
        s_ks[i][j] = db_term;
    }
    __syncthreads();

    /* Reduce dbeta_M[i] = sum_{j<i} s_ks[i][j] across all 128 threads (8 threads per row) */
    {
        int i   = tid >> 3;
        int sub = tid & 7;
        float db_m = (i < L) ? (s_ks[i][sub] + s_ks[i][sub + 8]) : 0.0f;
        db_m += __shfl_xor_sync(0xffffffffu, db_m, 4);
        db_m += __shfl_xor_sync(0xffffffffu, db_m, 2);
        db_m += __shfl_xor_sync(0xffffffffu, db_m, 1);
        if (sub == 0 && i < L) s_dbeta[i] += db_m;
    }

    /* 3. Assemble full dQ_hat and dK_hat (reading cached K_hat from SMEM) */
    for (int idx = tid; idx < cd_elems; idx += 128) {
        int i = idx / D16;
        int d = idx % D16;
        if (i < L && d < D) {
            float dq_h = s_G[i] * s_dq[i][d];
            float dk_h = s_P[15][i] * s_dkt[i][d] - (s_beta[i] * s_G[i]) * s_dk[i][d];

            /* dQ_A[i] += sum_{j <= i} (dA[i][j] * P[i][j]) * K[j] */
            for (int j = 0; j <= i; j++) {
                float w = s_dA[i][j] * s_P[i][j];
                dq_h = fmaf(w, s_khat[j * D16 + d], dq_h);
            }
            /* dK_A[i] += sum_{r >= i} (dA[r][i] * P[r][i]) * Q[r] */
            for (int r = i; r < L; r++) {
                float w = s_dA[r][i] * s_P[r][i];
                dk_h = fmaf(w, Q_hat[base_cd + (size_t)r * (size_t)D16 + (size_t)d], dk_h);
            }
            /* dK_M[i] += sum_{j < i} (dM[i][j]*beta[i]*P[i][j])*K[j] + sum_{r > i} (dM[r][i]*beta[r]*P[r][i])*K[r] */
            float bi = s_beta[i];
            for (int j = 0; j < i; j++) {
                float w = s_dM[i][j] * bi * s_P[i][j];
                dk_h = fmaf(w, s_khat[j * D16 + d], dk_h);
            }
            for (int r = i + 1; r < L; r++) {
                float w = s_dM[r][i] * s_beta[r] * s_P[r][i];
                dk_h = fmaf(w, s_khat[r * D16 + d], dk_h);
            }
            s_dq[i][d] = dq_h;
            s_dk[i][d] = dk_h;
        }
    }
    __syncthreads();

    /* 4. Backprop dQ_hat, dK_hat through L2-norm (8 threads per row, 16 rows = 128 threads) */
    {
        int i   = tid >> 3;
        int sub = tid & 7;
        if (i < L) {
            size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + i);
            const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);
            float q_sq = 0.0f, k_sq = 0.0f;
            float q_dot_dq = 0.0f, k_dot_dk = 0.0f;
            for (int d = sub; d < D; d += 8) {
                float qv = gdn_ld_act(qkv_r, (size_t)(h * D + d), is_bf16);
                float kv = gdn_ld_act(qkv_r, (size_t)(inner + h * D + d), is_bf16);
                q_sq     = fmaf(qv, qv, q_sq);
                k_sq     = fmaf(kv, kv, k_sq);
                q_dot_dq = fmaf(qv, s_dq[i][d], q_dot_dq);
                k_dot_dk = fmaf(kv, s_dk[i][d], k_dot_dk);
            }
            unsigned int mask8 = 0xffu << ((tid & 31) & ~7);
            for (int m = 4; m >= 1; m >>= 1) {
                q_sq     += __shfl_xor_sync(mask8, q_sq, m);
                k_sq     += __shfl_xor_sync(mask8, k_sq, m);
                q_dot_dq += __shfl_xor_sync(mask8, q_dot_dq, m);
                k_dot_dk += __shfl_xor_sync(mask8, k_dot_dk, m);
            }
            float rq = rsqrtf(q_sq + 1e-6f);
            float rk = rsqrtf(k_sq + 1e-6f);
            float sq_scale = rq * inv_sqrt_d;
            float q_coeff  = (rq * rq) * (sq_scale * q_dot_dq);
            float k_coeff  = (rk * rk) * (rk * k_dot_dk);
            __half *dqkv_r = dQKV_h + row * (size_t)(3 * inner);
            for (int d = sub; d < D; d += 8) {
                float qv = gdn_ld_act(qkv_r, (size_t)(h * D + d), is_bf16);
                float kv = gdn_ld_act(qkv_r, (size_t)(inner + h * D + d), is_bf16);
                float dqf = sq_scale * s_dq[i][d] - q_coeff * qv;
                float dkf = rk       * s_dk[i][d] - k_coeff * kv;
                gdn_st_act(dqkv_r, (size_t)(h * D + d),         dqf, is_bf16);
                gdn_st_act(dqkv_r, (size_t)(inner + h * D + d), dkf, is_bf16);
            }
        }
    }

    /* 5. Division-free d_gamma[m] from s_dG and s_dP, then write dBA/db_ba or dgamma/dbeta */
    if (tid < 16) {
        int m = tid;
        float dgam = 0.0f;
        if (m < L) {
            float g_prev = (m == 0) ? 1.0f : s_G[m - 1];
            float sum_g = 0.0f;
            for (int i = m; i < 16; i++) {
                sum_g = fmaf(s_dG[i], s_P[i][m], sum_g);
            }
            dgam = g_prev * sum_g;
            for (int j = 0; j < m; j++) {
                float inner_s = 0.0f;
                for (int i = m; i < 16; i++) {
                    inner_s = fmaf(s_dP[i][j], s_P[i][m], inner_s);
                }
                dgam = fmaf(s_P[m - 1][j], inner_s, dgam);
            }
        }
        float dbet = (m < L) ? s_dbeta[m] : 0.0f;
        if (dgamma_out && dbeta_out) {
            if (m < L) {
                size_t gidx = (size_t)bh * (size_t)T_len + (size_t)(t0 + m);
                dgamma_out[gidx] = dgam;
                dbeta_out[gidx]  = dbet;
            }
        } else {
            float draw_b = 0.0f, draw_a = 0.0f;
            if (m < L) {
                size_t gidx = (size_t)bh * (size_t)T_len + (size_t)(t0 + m);
                float gm = gamma_buf[gidx];
                float bt = beta_buf[gidx];
                draw_b = dbet * bt * (1.0f - bt);
                draw_a = dgam * gm * (1.0f - gm);
                size_t row = (size_t)b * (size_t)T_len + (size_t)(t0 + m);
                gdn_st_act(dBA_h, row * (size_t)(2 * H) + (size_t)h,       draw_b, is_bf16);
                gdn_st_act(dBA_h, row * (size_t)(2 * H) + (size_t)(H + h), draw_a, is_bf16);
            }
            /* Reduce draw_b / draw_a across 16 lanes in warp 0 before atomicAdd */
            unsigned int mask16 = 0x0000ffffu;
            for (int sh = 8; sh >= 1; sh >>= 1) {
                draw_b += __shfl_xor_sync(mask16, draw_b, sh);
                draw_a += __shfl_xor_sync(mask16, draw_a, sh);
            }
            if (m == 0 && db_ba) {
                atomicAdd(&db_ba[h],     draw_b);
                atomicAdd(&db_ba[H + h], draw_a);
            }
        }
    }
}

/* ============================================================================
 * Host Launchers
 * ============================================================================ */
void tkm_gdn_chunk_wy_fwd(
    const __half *QKV_h, const __half *BA_h, const float *b_ba,
    __half *Out_h, float *wy_ws,
    int use_ext_gates, int training_enabled,
    int B, int T_len, int H, int D, int is_bf16, cudaStream_t stream)
{
    if (D <= 0 || D > 128 || T_len <= 0 || B <= 0 || H <= 0 || !wy_ws) {
        fprintf(stderr, "[TKM GDN Error] Invalid chunk-WY fwd dimensions (B=%d T=%d H=%d D=%d; max D=128).\n", B, T_len, H, D);
        return;
    }
    int NC  = (T_len + TKM_GDN_C - 1) / TKM_GDN_C;
    int D16 = ((D + 15) / 16) * 16;
    int BHC = B * H * NC;
    int n_vblks = (D16 + TKM_GDN_BV - 1) / TKM_GDN_BV;

    TkmGdnWyPtrs p = gdn_wy_unpack(wy_ws, B, T_len, H, D, training_enabled);

    k_gdn_chunk_wy_prep_fwd<<<BHC, 128, 0, stream>>>(
        QKV_h, BA_h, b_ba,
        use_ext_gates ? p.gamma_buf : NULL,
        use_ext_gates ? p.beta_buf  : NULL,
        p.Q_hat, p.K_hat, p.V_buf, p.W_buf, p.U_buf,
        p.G_buf, p.P_buf, p.T_buf,
        use_ext_gates ? NULL : p.gamma_buf,
        use_ext_gates ? NULL : p.beta_buf,
        B, T_len, H, D, D16, NC, is_bf16);

    dim3 grid_prop(B * H, n_vblks);
    dim3 grid_out(BHC, n_vblks);
    if (is_bf16) {
        k_gdn_chunk_state_prop_fwd<__nv_bfloat16><<<grid_prop, 128, 0, stream>>>(
            p.K_hat, p.W_buf, p.U_buf, p.G_buf, p.P_buf,
            p.Delta_buf, p.S_chk,
            B, H, D16, NC);
        k_gdn_chunk_output_fwd<__nv_bfloat16><<<grid_out, 128, 0, stream>>>(
            p.Q_hat, p.K_hat, p.Delta_buf, p.G_buf, p.P_buf, p.S_chk,
            Out_h, B, T_len, H, D, D16, NC, is_bf16);
    } else {
        k_gdn_chunk_state_prop_fwd<__half><<<grid_prop, 128, 0, stream>>>(
            p.K_hat, p.W_buf, p.U_buf, p.G_buf, p.P_buf,
            p.Delta_buf, p.S_chk,
            B, H, D16, NC);
        k_gdn_chunk_output_fwd<__half><<<grid_out, 128, 0, stream>>>(
            p.Q_hat, p.K_hat, p.Delta_buf, p.G_buf, p.P_buf, p.S_chk,
            Out_h, B, T_len, H, D, D16, NC, is_bf16);
    }
}

void tkm_gdn_chunk_wy_bwd(
    const __half *QKV_h, const __half *dOut_h,
    __half *dQKV_h, __half *dBA_h, float *db_ba,
    float *wy_ws, int use_ext_gates,
    int B, int T_len, int H, int D, int is_bf16, cudaStream_t stream)
{
    if (D <= 0 || D > 128 || T_len <= 0 || B <= 0 || H <= 0 || !wy_ws) {
        fprintf(stderr, "[TKM GDN Error] Invalid chunk-WY bwd dimensions (B=%d T=%d H=%d D=%d; max D=128).\n", B, T_len, H, D);
        return;
    }
    int NC  = (T_len + TKM_GDN_C - 1) / TKM_GDN_C;
    int D16 = ((D + 15) / 16) * 16;
    int BHC = B * H * NC;
    int n_vblks = (D16 + TKM_GDN_BV - 1) / TKM_GDN_BV;

    TkmGdnWyPtrs p = gdn_wy_unpack(wy_ws, B, T_len, H, D, 1);

    dim3 grid_prop(B * H, n_vblks);
    if (is_bf16) {
        k_gdn_chunk_dS_prop_bwd<__nv_bfloat16><<<grid_prop, 128, 0, stream>>>(
            p.Q_hat, p.K_hat, p.W_buf, p.G_buf, p.P_buf, p.T_buf, p.beta_buf,
            dOut_h, p.dDelta_buf, p.Z_buf, p.dS_chk, dQKV_h,
            B, T_len, H, D, D16, NC, is_bf16);
        k_gdn_chunk_grads_bwd<__nv_bfloat16><<<BHC, 128, 0, stream>>>(
            QKV_h, dOut_h,
            p.Q_hat, p.K_hat, p.V_buf, p.Delta_buf, p.Z_buf,
            p.G_buf, p.P_buf, p.gamma_buf, p.beta_buf, p.S_chk, p.dS_chk,
            dQKV_h,
            use_ext_gates ? NULL : dBA_h,
            use_ext_gates ? NULL : db_ba,
            use_ext_gates ? p.dgamma_buf : NULL,
            use_ext_gates ? p.dbeta_buf  : NULL,
            B, T_len, H, D, D16, NC, is_bf16);
    } else {
        k_gdn_chunk_dS_prop_bwd<__half><<<grid_prop, 128, 0, stream>>>(
            p.Q_hat, p.K_hat, p.W_buf, p.G_buf, p.P_buf, p.T_buf, p.beta_buf,
            dOut_h, p.dDelta_buf, p.Z_buf, p.dS_chk, dQKV_h,
            B, T_len, H, D, D16, NC, is_bf16);
        k_gdn_chunk_grads_bwd<__half><<<BHC, 128, 0, stream>>>(
            QKV_h, dOut_h,
            p.Q_hat, p.K_hat, p.V_buf, p.Delta_buf, p.Z_buf,
            p.G_buf, p.P_buf, p.gamma_buf, p.beta_buf, p.S_chk, p.dS_chk,
            dQKV_h,
            use_ext_gates ? NULL : dBA_h,
            use_ext_gates ? NULL : db_ba,
            use_ext_gates ? p.dgamma_buf : NULL,
            use_ext_gates ? p.dbeta_buf  : NULL,
            B, T_len, H, D, D16, NC, is_bf16);
    }
}
