// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_v12_kernels.cuh -- Tokamak v12.0.0 Generative Diffusion & Flow-Matching Kernels
 *   1. Warp & CTA Reduction Helpers
 *   2. Sinusoidal Timestep Embedding & External Conditioning Input/Grad Kernels
 *   3. Spatial GroupNorm (FP32 Two-Pass Centered Variance + Exact Adjoint dX/dgamma/dbeta)
 *   4. Adaptive LayerNorm / RMSNorm (AdaLN-Zero) & Broadcast Add/Mul Kernels
 *   5. Nearest & Half-Pixel Bilinear Upsample2D, Unpatchify (ChannelToSpace) & Channel Concat
 *   6. Generalized Warp-Cooperative Spatial FlashAttention (hd in [8, 512], MAX_CPR = 4, 6, 16)
 *   7. Continuous Target MSELoss Kernel (Diffusion Noising / CFG / Solvers live in src/tkm_diffusion.cu)
 */
#ifndef TKM_V12_KERNELS_CUH
#define TKM_V12_KERNELS_CUH

/* =========================================================================
   1. Warp & CTA Reduction Helpers (Deadlock-Free Full-Mask 0xffffffffu)
   ========================================================================= */
__device__ __forceinline__ float v12_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float v12_cta256_sum(float v, float *s_red) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = v12_warp_sum(v);
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 8) ? s_red[lane] : 0.0f;
        total = v12_warp_sum(total);
        if (lane == 0) s_red[0] = total;
    }
    __syncthreads();
    total = s_red[0];
    __syncthreads();
    return total;
}


/* =========================================================================
   2. Sinusoidal Timestep Embedding & External Conditioning Input / Grads
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_v12_time_embed_fwd_h(const float * __restrict__ d_timesteps,
                            __half * __restrict__ out,
                            int B, int dim, float max_period, int flip_sin_to_cos) {
    int half_d = dim >> 1;
    int total  = B * half_d;
    int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int b = idx / half_d;
    int i = idx % half_d;
    float t = d_timesteps ? d_timesteps[b] : (float)((b + 1) * 100);
    float freq = expf(-logf(fmaxf(max_period, 1.0f)) * (float)i / (float)half_d);
    float arg  = t * freq;
    float sn = sinf(arg), cs = cosf(arg);
    __half *row = out + (size_t)b * (size_t)dim;
    if (flip_sin_to_cos) {
        row[i]          = __float2half(cs);
        row[half_d + i] = __float2half(sn);
    } else {
        row[i]          = __float2half(sn);
        row[half_d + i] = __float2half(cs);
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_cond_input_fwd_h(const __half * __restrict__ d_cond_h,
                            __half * __restrict__ out,
                            int B, int dim, int cond_cap_dim, int cond_active) {
    int total = B * dim;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / dim, c = idx % dim;
    if (cond_active && d_cond_h && c < cond_cap_dim) {
        out[idx] = d_cond_h[(size_t)b * (size_t)cond_cap_dim + (size_t)c];
    } else {
        out[idx] = __float2half(0.0f);
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_cond_input_bwd_h(const __half * __restrict__ dout,
                            float * __restrict__ d_cond_grad_f32,
                            const float * __restrict__ d_loss_scale,
                            int B, int dim, int cond_cap_dim) {
    int total = B * dim;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total || !d_cond_grad_f32) return;
    int b = idx / dim, c = idx % dim;
    if (c >= cond_cap_dim) return;
    float inv_ls = 1.0f;
    if (d_loss_scale) {
        float ls = *d_loss_scale;
        if (ls > 0.0f) inv_ls = 1.0f / ls;
    }
    atomicAdd(&d_cond_grad_f32[(size_t)b * (size_t)cond_cap_dim + (size_t)c],
              __half2float(__ldg(&dout[idx])) * inv_ls);
}

/* =========================================================================
   3. Spatial GroupNorm (groups=G, Two-Pass Centered FP32 Reduction)
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_fwd_h(const __half * __restrict__ x,
                           const float * __restrict__ gamma,
                           const float * __restrict__ beta,
                           __half * __restrict__ y,
                           float * __restrict__ save_stats,
                           int B, int S, int C, int G, float eps) {
    __shared__ float s_red[8];
    int bg = blockIdx.x;
    if (bg >= B * G) return;
    int b = bg / G;
    int g = bg % G;
    int K = C / G;
    int M = S * K;
    int c_base = g * K;
    const __half *xb = x + (size_t)b * (size_t)S * (size_t)C;
    __half *yb       = y + (size_t)b * (size_t)S * (size_t)C;

    float sum_x = 0.0f;
    for (int idx = threadIdx.x; idx < M; idx += 256) {
        int s = idx / K, k = idx % K;
        sum_x += __half2float(__ldg(&xb[(size_t)s * (size_t)C + (size_t)(c_base + k)]));
    }
    float mean = v12_cta256_sum(sum_x, s_red) / (float)M;

    float sum_sq = 0.0f;
    for (int idx = threadIdx.x; idx < M; idx += 256) {
        int s = idx / K, k = idx % K;
        float d = __half2float(__ldg(&xb[(size_t)s * (size_t)C + (size_t)(c_base + k)])) - mean;
        sum_sq = fmaf(d, d, sum_sq);
    }
    float var  = v12_cta256_sum(sum_sq, s_red) / (float)M;
    float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);

    if (save_stats && threadIdx.x == 0) {
        save_stats[bg]         = mean;
        save_stats[B * G + bg] = rstd;
    }

    for (int idx = threadIdx.x; idx < M; idx += 256) {
        int s = idx / K, k = idx % K;
        int c = c_base + k;
        size_t off = (size_t)s * (size_t)C + (size_t)c;
        float xh = (__half2float(__ldg(&xb[off])) - mean) * rstd;
        float gm = gamma ? gamma[c] : 1.0f;
        float bt = beta  ? beta[c]  : 0.0f;
        yb[off] = __float2half(fmaf(gm, xh, bt));
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_bwd_dx_h(const __half * __restrict__ x,
                              const __half * __restrict__ dy,
                              const float * __restrict__ gamma,
                              const float * __restrict__ save_stats,
                              __half * __restrict__ dx,
                              int B, int S, int C, int G) {
    __shared__ float s_red[8];
    int bg = blockIdx.x;
    if (bg >= B * G) return;
    int b = bg / G;
    int g = bg % G;
    int K = C / G;
    int M = S * K;
    int c_base = g * K;
    float mean = save_stats[bg];
    float rstd = save_stats[B * G + bg];

    const __half *xb  = x  + (size_t)b * (size_t)S * (size_t)C;
    const __half *dyb = dy + (size_t)b * (size_t)S * (size_t)C;
    __half *dxb       = dx + (size_t)b * (size_t)S * (size_t)C;

    float sum_dxh = 0.0f, sum_dxh_xh = 0.0f;
    for (int idx = threadIdx.x; idx < M; idx += 256) {
        int s = idx / K, k = idx % K;
        int c = c_base + k;
        size_t off = (size_t)s * (size_t)C + (size_t)c;
        float xh  = (__half2float(__ldg(&xb[off])) - mean) * rstd;
        float gm  = gamma ? gamma[c] : 1.0f;
        float dxh = __half2float(__ldg(&dyb[off])) * gm;
        sum_dxh    += dxh;
        sum_dxh_xh  = fmaf(dxh, xh, sum_dxh_xh);
    }
    float c1 = v12_cta256_sum(sum_dxh, s_red) / (float)M;
    float c2 = v12_cta256_sum(sum_dxh_xh, s_red) / (float)M;

    for (int idx = threadIdx.x; idx < M; idx += 256) {
        int s = idx / K, k = idx % K;
        int c = c_base + k;
        size_t off = (size_t)s * (size_t)C + (size_t)c;
        float xh  = (__half2float(__ldg(&xb[off])) - mean) * rstd;
        float gm  = gamma ? gamma[c] : 1.0f;
        float dxh = __half2float(__ldg(&dyb[off])) * gm;
        float g_x = rstd * (dxh - c1 - xh * c2);
        dxb[off]  = __float2half(__half2float(dxb[off]) + g_x);
    }
}

/* 2D Coalesced Split-Reduce: block=(32, 8), grid=((C+31)/32, grid_y).
 * Coalesces 32 consecutive channels per warp (Sec/Req ~2) and splits B*S across gridDim.y. */
__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_bwd_params_h(const __half * __restrict__ x,
                                  const __half * __restrict__ dy,
                                  const float * __restrict__ save_stats,
                                  float * __restrict__ dgamma,
                                  float * __restrict__ dbeta,
                                  int B, int S, int C, int G) {
    __shared__ float s_dg[8][32]; /* smem-row-only */
    __shared__ float s_db[8][32]; /* smem-row-only */
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int c  = blockIdx.x * 32 + tx;
    int K  = C / G;
    int g  = (c < C) ? (c / K) : 0;
    int BS = B * S;
    int bs_stride = gridDim.y * 8;
    int bs_start  = blockIdx.y * 8 + ty;

    float acc_dg = 0.0f, acc_db = 0.0f;
    if (c < C) {
        for (int bs = bs_start; bs < BS; bs += bs_stride) {
            int b  = bs / S;
            int bg = b * G + g;
            float mean = __ldg(&save_stats[bg]);
            float rstd = __ldg(&save_stats[B * G + bg]);
            size_t off = (size_t)bs * (size_t)C + (size_t)c;
            float xh  = (__half2float(__ldg(&x[off])) - mean) * rstd;
            float g_y = __half2float(__ldg(&dy[off]));
            acc_dg = fmaf(g_y, xh, acc_dg);
            acc_db += g_y;
        }
    }
    s_dg[ty][tx] = acc_dg;
    s_db[ty][tx] = acc_db;
    __syncthreads();
    if (ty == 0 && c < C) {
        float dg = 0.0f, db = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            dg += s_dg[i][tx];
            db += s_db[i][tx];
        }
        if (dgamma) atomicAdd(&dgamma[c], dg);
        if (dbeta)  atomicAdd(&dbeta[c],  db);
    }
}

/* =========================================================================
   4. Adaptive LayerNorm / RMSNorm (AdaLN) & Spatial Broadcast Add / Mul
   ========================================================================= */
template <int MAX_K>
__global__ __launch_bounds__(256, (MAX_K >= 16) ? 2 : 4)
void k_v12_adaln_fwd_warp_h(const __half * __restrict__ x,
                            const __half * __restrict__ mod,
                            __half * __restrict__ y,
                            float * __restrict__ save_stats,
                            int B, int S, int C, float eps, int is_rms) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r    = blockIdx.x * 8 + wid;
    int rows = B * S;
    if (r >= rows) return;
    int b = r / S;

    const __half *xr   = x   + (size_t)r * (size_t)C;
    const __half *modb = mod + (size_t)b * (size_t)(2 * C);
    __half *yr         = y   + (size_t)r * (size_t)C;

    float vx[MAX_K];
    float sx = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_K; k++) {
        int c = k * 32 + lane;
        if (c < C) {
            float v = __half2float(__ldg(&xr[c]));
            vx[k] = v;
            sx += v;
        }
    }
    float mean = is_rms ? 0.0f : (v12_warp_sum(sx) / (float)C);

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_K; k++) {
        int c = k * 32 + lane;
        if (c < C) {
            float d = vx[k] - mean;
            sq = fmaf(d, d, sq);
        }
    }
    float var  = v12_warp_sum(sq) / (float)C;
    float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);

    if (save_stats && lane == 0) {
        save_stats[r]        = mean;
        save_stats[rows + r] = rstd;
    }

    #pragma unroll
    for (int k = 0; k < MAX_K; k++) {
        int c = k * 32 + lane;
        if (c < C) {
            float xh    = (vx[k] - mean) * rstd;
            float shift = __half2float(__ldg(&modb[c]));
            float scale = __half2float(__ldg(&modb[C + c]));
            yr[c] = __float2half(fmaf(1.0f + scale, xh, shift));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_adaln_fwd_h(const __half * __restrict__ x,
                       const __half * __restrict__ mod,
                       __half * __restrict__ y,
                       float * __restrict__ save_stats,
                       int B, int S, int C, float eps, int is_rms) {
    __shared__ float s_red[8];
    int r = blockIdx.x;
    int rows = B * S;
    if (r >= rows) return;
    int b = r / S;

    const __half *xr   = x   + (size_t)r * (size_t)C;
    const __half *modb = mod + (size_t)b * (size_t)(2 * C);
    __half *yr         = y   + (size_t)r * (size_t)C;

    float mean = 0.0f;
    if (!is_rms) {
        float sx = 0.0f;
        for (int c = threadIdx.x; c < C; c += 256) sx += __half2float(__ldg(&xr[c]));
        mean = v12_cta256_sum(sx, s_red) / (float)C;
    }

    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += 256) {
        float d = __half2float(__ldg(&xr[c])) - mean;
        sq = fmaf(d, d, sq);
    }
    float var  = v12_cta256_sum(sq, s_red) / (float)C;
    float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);

    if (save_stats && threadIdx.x == 0) {
        save_stats[r]        = mean;
        save_stats[rows + r] = rstd;
    }

    for (int c = threadIdx.x; c < C; c += 256) {
        float xh    = (__half2float(__ldg(&xr[c])) - mean) * rstd;
        float shift = __half2float(__ldg(&modb[c]));
        float scale = __half2float(__ldg(&modb[C + c]));
        yr[c] = __float2half(fmaf(1.0f + scale, xh, shift));
    }
}

template <int MAX_K>
__global__ __launch_bounds__(256, (MAX_K >= 16) ? 2 : 4)
void k_v12_adaln_bwd_dx_warp_h(const __half * __restrict__ x,
                               const __half * __restrict__ mod,
                               const __half * __restrict__ dy,
                               const float * __restrict__ save_stats,
                               __half * __restrict__ dx,
                               int B, int S, int C, int is_rms) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r    = blockIdx.x * 8 + wid;
    int rows = B * S;
    if (r >= rows) return;
    int b = r / S;
    float mean = __ldg(&save_stats[r]);
    float rstd = __ldg(&save_stats[rows + r]);

    const __half *xr   = x   + (size_t)r * (size_t)C;
    const __half *modb = mod + (size_t)b * (size_t)(2 * C);
    const __half *dyr  = dy  + (size_t)r * (size_t)C;
    __half *dxr        = dx  + (size_t)r * (size_t)C;

    float vxh[MAX_K], vdxh[MAX_K];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_K; k++) {
        int c = k * 32 + lane;
        if (c < C) {
            float xh    = (__half2float(__ldg(&xr[c])) - mean) * rstd;
            float scale = __half2float(__ldg(&modb[C + c]));
            float dxh   = __half2float(__ldg(&dyr[c])) * (1.0f + scale);
            vxh[k]  = xh;
            vdxh[k] = dxh;
            s1 += dxh;
            s2  = fmaf(dxh, xh, s2);
        }
    }
    float m1 = is_rms ? 0.0f : (v12_warp_sum(s1) / (float)C);
    float m2 = v12_warp_sum(s2) / (float)C;

    #pragma unroll
    for (int k = 0; k < MAX_K; k++) {
        int c = k * 32 + lane;
        if (c < C) {
            float gx = rstd * (vdxh[k] - m1 - vxh[k] * m2);
            dxr[c]   = __float2half(__half2float(dxr[c]) + gx);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_adaln_bwd_dx_h(const __half * __restrict__ x,
                          const __half * __restrict__ mod,
                          const __half * __restrict__ dy,
                          const float * __restrict__ save_stats,
                          __half * __restrict__ dx,
                          int B, int S, int C, int is_rms) {
    __shared__ float s_red[8];
    int r = blockIdx.x;
    int rows = B * S;
    if (r >= rows) return;
    int b = r / S;
    float mean = save_stats[r];
    float rstd = save_stats[rows + r];

    const __half *xr   = x   + (size_t)r * (size_t)C;
    const __half *modb = mod + (size_t)b * (size_t)(2 * C);
    const __half *dyr  = dy  + (size_t)r * (size_t)C;
    __half *dxr        = dx  + (size_t)r * (size_t)C;

    float s1 = 0.0f, s2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += 256) {
        float xh    = (__half2float(__ldg(&xr[c])) - mean) * rstd;
        float scale = __half2float(__ldg(&modb[C + c]));
        float dxh   = __half2float(__ldg(&dyr[c])) * (1.0f + scale);
        s1 += dxh;
        s2  = fmaf(dxh, xh, s2);
    }
    float m1 = is_rms ? 0.0f : (v12_cta256_sum(s1, s_red) / (float)C);
    float m2 = v12_cta256_sum(s2, s_red) / (float)C;

    for (int c = threadIdx.x; c < C; c += 256) {
        float xh    = (__half2float(__ldg(&xr[c])) - mean) * rstd;
        float scale = __half2float(__ldg(&modb[C + c]));
        float dxh   = __half2float(__ldg(&dyr[c])) * (1.0f + scale);
        float gx    = rstd * (dxh - m1 - xh * m2);
        dxr[c]      = __float2half(__half2float(dxr[c]) + gx);
    }
}

/* 2D Coalesced Tile Reduction: block=(32, 8), grid=((C+31)/32, B).
 * Thread (tx, ty) coalesces along C (32 consecutive channels per warp) and reduces along S. */
__global__ __launch_bounds__(256, 4)
void k_v12_adaln_bwd_dmod_h(const __half * __restrict__ x,
                            const __half * __restrict__ dy,
                            const float * __restrict__ save_stats,
                            __half * __restrict__ dmod,
                            int B, int S, int C) {
    __shared__ float s_sh[8][32]; /* smem-row-only */
    __shared__ float s_sc[8][32]; /* smem-row-only */
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int c  = blockIdx.x * 32 + tx;
    int b  = blockIdx.y;
    if (b >= B) return;
    int rows = B * S;

    float acc_shift = 0.0f, acc_scale = 0.0f;
    if (c < C) {
        for (int s = ty; s < S; s += 8) {
            int r = b * S + s;
            float mean = __ldg(&save_stats[r]);
            float rstd = __ldg(&save_stats[rows + r]);
            size_t off = (size_t)r * (size_t)C + (size_t)c;
            float xh  = (__half2float(__ldg(&x[off])) - mean) * rstd;
            float g_y = __half2float(__ldg(&dy[off]));
            acc_shift += g_y;
            acc_scale  = fmaf(g_y, xh, acc_scale);
        }
    }
    s_sh[ty][tx] = acc_shift;
    s_sc[ty][tx] = acc_scale;
    __syncthreads();
    if (ty == 0 && c < C) {
        float d_sh = 0.0f, d_sc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            d_sh += s_sh[i][tx];
            d_sc += s_sc[i][tx];
        }
        __half *dm = dmod + (size_t)b * (size_t)(2 * C);
        dm[c]     = __float2half(__half2float(dm[c])     + d_sh);
        dm[C + c] = __float2half(__half2float(dm[C + c]) + d_sc);
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_fwd_h(const __half * __restrict__ a,
                           const __half * __restrict__ b_vec,
                           __half * __restrict__ out,
                           int B, int S, int C) {
    size_t total = (size_t)B * (size_t)S * (size_t)C;
    size_t idx   = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;
    size_t c  = idx % (size_t)C;
    size_t b  = idx / ((size_t)S * (size_t)C);
    float va = __half2float(__ldg(&a[idx]));
    float vb = __half2float(__ldg(&b_vec[b * (size_t)C + c]));
    out[idx] = __float2half(va + vb);
}

__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_bwd_da_h(const __half * __restrict__ dout,
                              __half * __restrict__ da,
                              int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    da[idx] = __float2half(__half2float(da[idx]) + __half2float(__ldg(&dout[idx])));
}

/* 2D Coalesced Tile Reduction: block=(32, 8), grid=((C+31)/32, B). */
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_bwd_db_h(const __half * __restrict__ dout,
                              __half * __restrict__ db,
                              int B, int S, int C) {
    __shared__ float s_acc[8][32]; /* smem-row-only */
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int c  = blockIdx.x * 32 + tx;
    int b  = blockIdx.y;
    if (b >= B) return;
    float acc = 0.0f;
    if (c < C) {
        size_t base = (size_t)b * (size_t)S * (size_t)C + (size_t)c;
        for (int s = ty; s < S; s += 8) {
            acc += __half2float(__ldg(&dout[base + (size_t)s * (size_t)C]));
        }
    }
    s_acc[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && c < C) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) sum += s_acc[i][tx];
        size_t bc = (size_t)b * (size_t)C + (size_t)c;
        db[bc] = __float2half(__half2float(db[bc]) + sum);
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_fwd_h(const __half * __restrict__ a,
                           const __half * __restrict__ b_vec,
                           __half * __restrict__ out,
                           int B, int S, int C) {
    int total = B * S * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c  = idx % C;
    int b  = idx / (S * C);
    float va = __half2float(__ldg(&a[idx]));
    float vb = __half2float(__ldg(&b_vec[(size_t)b * (size_t)C + (size_t)c]));
    out[idx] = __float2half(va * vb);
}

__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_bwd_da_h(const __half * __restrict__ dout,
                              const __half * __restrict__ b_vec,
                              __half * __restrict__ da,
                              int B, int S, int C) {
    int total = B * S * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c  = idx % C;
    int b  = idx / (S * C);
    float g  = __half2float(__ldg(&dout[idx])) * __half2float(__ldg(&b_vec[(size_t)b * (size_t)C + (size_t)c]));
    da[idx]  = __float2half(__half2float(da[idx]) + g);
}

/* 2D Coalesced Tile Reduction: block=(32, 8), grid=((C+31)/32, B). */
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_bwd_db_h(const __half * __restrict__ dout,
                              const __half * __restrict__ a,
                              __half * __restrict__ db,
                              int B, int S, int C) {
    __shared__ float s_acc[8][32]; /* smem-row-only */
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int c  = blockIdx.x * 32 + tx;
    int b  = blockIdx.y;
    if (b >= B) return;
    float acc = 0.0f;
    if (c < C) {
        size_t base = (size_t)b * (size_t)S * (size_t)C + (size_t)c;
        for (int s = ty; s < S; s += 8) {
            size_t off = base + (size_t)s * (size_t)C;
            acc = fmaf(__half2float(__ldg(&dout[off])), __half2float(__ldg(&a[off])), acc);
        }
    }
    s_acc[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && c < C) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) sum += s_acc[i][tx];
        size_t bc = (size_t)b * (size_t)C + (size_t)c;
        db[bc] = __float2half(__half2float(db[bc]) + sum);
    }
}

/* Standalone scalar-safe OP_BIAS for odd-channel RGB outputs (e.g. C = 3) */
__global__ __launch_bounds__(256, 4)
void k_v12_odd_bias_fwd_h(const __half * __restrict__ in_h,
                          const float * __restrict__ bias,
                          __half * __restrict__ out_h,
                          int rows, int C) {
    int total = rows * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float b = bias ? bias[c] : 0.0f;
    out_h[idx] = __float2half(__half2float(__ldg(&in_h[idx])) + b);
}

/* =========================================================================
   5. Upsample2D (Nearest & Bilinear), Unpatchify (ChannelToSpace) & Concat
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_nearest_fwd_h(const __half * __restrict__ in_h,
                                    __half * __restrict__ out_h,
                                    int B, int H_in, int W_in, int C, int r) {
    int H_out = H_in * r, W_out = W_in * r;
    int total = B * H_out * W_out * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c   = idx % C,     rem = idx / C;
    int ow  = rem % W_out, tmp = rem / W_out;
    int oh  = tmp % H_out, b   = tmp / H_out;
    int ih  = oh / r,      iw  = ow / r;
    size_t in_idx = (((size_t)b * (size_t)H_in + (size_t)ih) * (size_t)W_in + (size_t)iw) * (size_t)C + (size_t)c;
    out_h[idx] = __ldg(&in_h[in_idx]);
}

__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_nearest_bwd_h(const __half * __restrict__ dout_h,
                                    __half * __restrict__ din_h,
                                    int B, int H_in, int W_in, int C, int r) {
    int H_out = H_in * r, W_out = W_in * r;
    int total = B * H_in * W_in * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c   = idx % C,    rem = idx / C;
    int iw  = rem % W_in, tmp = rem / W_in;
    int ih  = tmp % H_in, b   = tmp / H_in;

    float sum = __half2float(din_h[idx]);
    for (int kh = 0; kh < r; kh++) {
        int oh = ih * r + kh;
        for (int kw = 0; kw < r; kw++) {
            int ow = iw * r + kw;
            size_t out_idx = (((size_t)b * (size_t)H_out + (size_t)oh) * (size_t)W_out + (size_t)ow) * (size_t)C + (size_t)c;
            sum += __half2float(__ldg(&dout_h[out_idx]));
        }
    }
    din_h[idx] = __float2half(sum);
}

__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_bilinear_fwd_h(const __half * __restrict__ in_h,
                                     __half * __restrict__ out_h,
                                     int B, int H_in, int W_in, int C, int r) {
    int H_out = H_in * r, W_out = W_in * r;
    int total = B * H_out * W_out * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c   = idx % C,     rem = idx / C;
    int ow  = rem % W_out, tmp = rem / W_out;
    int oh  = tmp % H_out, b   = tmp / H_out;

    float fy = fminf(fmaxf(((float)oh + 0.5f) / (float)r - 0.5f, 0.0f), (float)(H_in - 1));
    float fx = fminf(fmaxf(((float)ow + 0.5f) / (float)r - 0.5f, 0.0f), (float)(W_in - 1));
    int y0 = (int)floorf(fy), y1 = (y0 + 1 < H_in) ? (y0 + 1) : (H_in - 1);
    int x0 = (int)floorf(fx), x1 = (x0 + 1 < W_in) ? (x0 + 1) : (W_in - 1);
    float ay = fy - (float)y0, ax = fx - (float)x0;

    const __half *ib = in_h + (size_t)b * (size_t)H_in * (size_t)W_in * (size_t)C + (size_t)c;
    float v00 = __half2float(__ldg(&ib[((size_t)y0 * (size_t)W_in + (size_t)x0) * (size_t)C]));
    float v01 = __half2float(__ldg(&ib[((size_t)y0 * (size_t)W_in + (size_t)x1) * (size_t)C]));
    float v10 = __half2float(__ldg(&ib[((size_t)y1 * (size_t)W_in + (size_t)x0) * (size_t)C]));
    float v11 = __half2float(__ldg(&ib[((size_t)y1 * (size_t)W_in + (size_t)x1) * (size_t)C]));

    float top = fmaf(ax, v01 - v00, v00);
    float bot = fmaf(ax, v11 - v10, v10);
    out_h[idx] = __float2half(fmaf(ay, bot - top, top));
}

__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_bilinear_bwd_h(const __half * __restrict__ dout_h,
                                     __half * __restrict__ din_h,
                                     int B, int H_in, int W_in, int C, int r) {
    int H_out = H_in * r, W_out = W_in * r;
    int total = B * H_in * W_in * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c   = idx % C,    rem = idx / C;
    int iw  = rem % W_in, tmp = rem / W_in;
    int ih  = tmp % H_in, b   = tmp / H_in;

    int oh_min = (ih > 0) ? ((ih - 1) * r) : 0;
    int oh_max = (ih + 2 <= H_in - 1) ? ((ih + 2) * r - 1) : (H_out - 1);
    int ow_min = (iw > 0) ? ((iw - 1) * r) : 0;
    int ow_max = (iw + 2 <= W_in - 1) ? ((iw + 2) * r - 1) : (W_out - 1);

    const __half *ob = dout_h + (size_t)b * (size_t)H_out * (size_t)W_out * (size_t)C + (size_t)c;
    float sum = __half2float(din_h[idx]);
    for (int oh = oh_min; oh <= oh_max; oh++) {
        float fy = fminf(fmaxf(((float)oh + 0.5f) / (float)r - 0.5f, 0.0f), (float)(H_in - 1));
        int y0 = (int)floorf(fy), y1 = (y0 + 1 < H_in) ? (y0 + 1) : (H_in - 1);
        float ay = fy - (float)y0;
        float wy = ((y0 == ih) ? (1.0f - ay) : 0.0f) + ((y1 == ih) ? ay : 0.0f);
        if (wy == 0.0f) continue;
        for (int ow = ow_min; ow <= ow_max; ow++) {
            float fx = fminf(fmaxf(((float)ow + 0.5f) / (float)r - 0.5f, 0.0f), (float)(W_in - 1));
            int x0 = (int)floorf(fx), x1 = (x0 + 1 < W_in) ? (x0 + 1) : (W_in - 1);
            float ax = fx - (float)x0;
            float wx = ((x0 == iw) ? (1.0f - ax) : 0.0f) + ((x1 == iw) ? ax : 0.0f);
            if (wx == 0.0f) continue;
            float dy_val = __half2float(__ldg(&ob[((size_t)oh * (size_t)W_out + (size_t)ow) * (size_t)C]));
            sum = fmaf(dy_val, wy * wx, sum);
        }
    }
    din_h[idx] = __float2half(sum);
}

/* Exact transpose of OP_PIXEL_SHUFFLE: [B, H_in, W_in, C_out * r^2] -> [B, H_in*r, W_in*r, C_out] */
__global__ __launch_bounds__(256, 4)
void k_v12_pixel_unshuffle_fwd_h(const __half * __restrict__ in_h,
                                 __half * __restrict__ out_h,
                                 int B, int H_in, int W_in, int C_out, int r) {
    int H_out = H_in * r, W_out = W_in * r;
    int C_in  = C_out * r * r;
    int total = B * H_out * W_out * C_out;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int oc  = idx % C_out, rem = idx / C_out;
    int ow  = rem % W_out, tmp = rem / W_out;
    int oh  = tmp % H_out, b   = tmp / H_out;
    int ih  = oh / r, kh = oh % r;
    int iw  = ow / r, kw = ow % r;
    int ic  = (kh * r + kw) * C_out + oc;
    size_t in_idx = (((size_t)b * (size_t)H_in + (size_t)ih) * (size_t)W_in + (size_t)iw) * (size_t)C_in + (size_t)ic;
    out_h[idx] = __ldg(&in_h[in_idx]);
}

__global__ __launch_bounds__(256, 4)
void k_v12_pixel_unshuffle_bwd_h(const __half * __restrict__ dout_h,
                                 __half * __restrict__ din_h,
                                 int B, int H_in, int W_in, int C_out, int r) {
    int H_out = H_in * r, W_out = W_in * r;
    int C_in  = C_out * r * r;
    int total = B * H_in * W_in * C_in;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ic  = idx % C_in, rem = idx / C_in;
    int iw  = rem % W_in, tmp = rem / W_in;
    int ih  = tmp % H_in, b   = tmp / H_in;
    int tap = ic / C_out, oc  = ic % C_out;
    int kh  = tap / r,    kw  = tap % r;
    int oh  = ih * r + kh, ow = iw * r + kw;
    size_t out_idx = (((size_t)b * (size_t)H_out + (size_t)oh) * (size_t)W_out + (size_t)ow) * (size_t)C_out + (size_t)oc;
    din_h[idx] = __float2half(__half2float(din_h[idx]) + __half2float(__ldg(&dout_h[out_idx])));
}

__global__ __launch_bounds__(256, 4)
void k_v12_concat_fwd_h(const __half * __restrict__ a,
                        const __half * __restrict__ b_in,
                        __half * __restrict__ out,
                        int rows, int C0, int C1) {
    int C_tot = C0 + C1;
    int total = rows * C_tot;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / C_tot, c = idx % C_tot;
    if (c < C0) out[idx] = __ldg(&a[(size_t)r * (size_t)C0 + (size_t)c]);
    else        out[idx] = __ldg(&b_in[(size_t)r * (size_t)C1 + (size_t)(c - C0)]);
}

__global__ __launch_bounds__(256, 4)
void k_v12_concat_bwd_h(const __half * __restrict__ dout,
                        __half * __restrict__ da,
                        __half * __restrict__ db,
                        int rows, int C0, int C1) {
    int C_tot = C0 + C1;
    int total = rows * C_tot;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = idx / C_tot, c = idx % C_tot;
    float g = __half2float(__ldg(&dout[idx]));
    if (c < C0) {
        size_t o0 = (size_t)r * (size_t)C0 + (size_t)c;
        da[o0] = __float2half(__half2float(da[o0]) + g);
    } else {
        size_t o1 = (size_t)r * (size_t)C1 + (size_t)(c - C0);
        db[o1] = __float2half(__half2float(db[o1]) + g);
    }
}

/* =========================================================================
   6. Generalized Spatial FlashAttention (Arbitrary Even hd in [8, 512])
   ========================================================================= */
template <int MAX_CPR>
__global__ __launch_bounds__(256, 2)
void k_v12_spatial_attn_fwd_h(const __half * __restrict__ Q,
                              const __half * __restrict__ K_in,
                              const __half * __restrict__ V_in,
                              __half * __restrict__ Out,
                              float * __restrict__ lse_out,
                              const int32_t * __restrict__ d_active_q_rows,
                              const int32_t * __restrict__ d_kv_len,
                              int B, int q_len_cap, int kv_len_cap,
                              int q_heads, int kv_heads, int hd,
                              int q_stride, int kv_stride, int out_stride, float scale,
                              int is_bf16, float softcap = 0.0f) {
    int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;

    int q_len = q_len_cap;
    if (d_active_q_rows) {
        int ar = *d_active_q_rows;
        int cand = (B > 0) ? (ar / B) : ar;
        if (cand > 0 && cand < q_len) q_len = cand;
    }
    int total_warps = B * q_len * q_heads;
    if (warp_global >= total_warps) return;

    int kv_len = d_kv_len ? *d_kv_len : kv_len_cap;
    if (kv_len <= 0 || kv_len > kv_len_cap) kv_len = kv_len_cap;

    int qh  = warp_global % q_heads;
    int tq  = warp_global / q_heads;
    int qi  = tq % q_len;
    int b   = tq / q_len;
    int kvh = qh / (q_heads / kv_heads);

    const __half *q_vec = Q    + ((size_t)b * (size_t)q_len_cap  + (size_t)qi) * (size_t)q_stride + (size_t)(qh * hd);
    const __half *kb    = K_in +  (size_t)b * (size_t)kv_len_cap * (size_t)kv_stride + (size_t)(kvh * hd);
    const __half *vb    = V_in +  (size_t)b * (size_t)kv_len_cap * (size_t)kv_stride + (size_t)(kvh * hd);

    float q_reg[MAX_CPR];
    float o_acc[MAX_CPR];
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        q_reg[c] = (d < hd) ? tkm_ld_act(&q_vec[d], is_bf16) : 0.0f;
        o_acc[c] = 0.0f;
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    for (int kj = 0; kj < kv_len; kj++) {
        const __half *k_vec = kb + (size_t)kj * (size_t)kv_stride;
        const __half *v_vec = vb + (size_t)kj * (size_t)kv_stride;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            if (d < hd) dot = fmaf(q_reg[c], tkm_ld_act(&k_vec[d], is_bf16), dot);
        }
        dot = v12_warp_sum(dot) * scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float m_new = fmaxf(m_prev, dot);
        float alpha = expf(m_prev - m_new);
        float p     = expf(dot    - m_new);
        l_prev = fmaf(l_prev, alpha, p);
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            float vv = (d < hd) ? tkm_ld_act(&v_vec[d], is_bf16) : 0.0f;
            o_acc[c] = fmaf(o_acc[c], alpha, p * vv);
        }
        m_prev = m_new;
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    __half *out_vec = Out + ((size_t)b * (size_t)q_len_cap + (size_t)qi) * (size_t)out_stride + (size_t)(qh * hd);
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        if (d < hd) tkm_st_act(&out_vec[d], o_acc[c] * inv_l, is_bf16);
    }
    if (lse_out && lane == 0) {
        lse_out[((size_t)b * (size_t)q_len_cap + (size_t)qi) * (size_t)q_heads + (size_t)qh] =
            m_prev + logf(fmaxf(l_prev, 1e-20f));
    }
}

template <int MAX_CPR>
__global__ __launch_bounds__(256, 2)
void k_v12_spatial_attn_bwd_dq_h(const __half * __restrict__ Q,
                                 const __half * __restrict__ K_in,
                                 const __half * __restrict__ V_in,
                                 const __half * __restrict__ Out,
                                 const __half * __restrict__ dOut,
                                 const float * __restrict__ lse_in,
                                 __half * __restrict__ dQ,
                                 const int32_t * __restrict__ d_kv_len,
                                 int B, int q_len, int kv_len_cap,
                                 int q_heads, int kv_heads, int hd,
                                 int q_stride, int kv_stride, int out_stride,
                                 float scale, int accum_dq, int is_bf16, float softcap,
                                 float * __restrict__ delta) {
    int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total_warps = B * q_len * q_heads;
    if (warp_global >= total_warps) return;

    int kv_len = d_kv_len ? *d_kv_len : kv_len_cap;
    if (kv_len <= 0 || kv_len > kv_len_cap) kv_len = kv_len_cap;

    int qh  = warp_global % q_heads;
    int tq  = warp_global / q_heads;
    int qi  = tq % q_len;
    int b   = tq / q_len;
    int kvh = qh / (q_heads / kv_heads);

    size_t q_off   = ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_stride   + (size_t)(qh * hd);
    size_t out_off = ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)out_stride + (size_t)(qh * hd);
    const __half *q_vec  = Q    + q_off;
    const __half *o_vec  = Out  + out_off;
    const __half *do_vec = dOut + out_off;
    const __half *kb     = K_in + (size_t)b * (size_t)kv_len_cap * (size_t)kv_stride + (size_t)(kvh * hd);
    const __half *vb     = V_in + (size_t)b * (size_t)kv_len_cap * (size_t)kv_stride + (size_t)(kvh * hd);

    float q_reg[MAX_CPR], do_reg[MAX_CPR], dq_acc[MAX_CPR];
    float D_val = 0.0f;
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        q_reg[c]  = (d < hd) ? tkm_ld_act(&q_vec[d], is_bf16)  : 0.0f;
        do_reg[c] = (d < hd) ? tkm_ld_act(&do_vec[d], is_bf16) : 0.0f;
        float ov  = (d < hd) ? tkm_ld_act(&o_vec[d], is_bf16)  : 0.0f;
        D_val     = fmaf(do_reg[c], ov, D_val);
        dq_acc[c] = 0.0f;
    }
    D_val = v12_warp_sum(D_val);
    if (MAX_CPR == 2 && lane == 0) delta[warp_global] = D_val;
    float lse = lse_in[((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_heads + (size_t)qh];

    for (int kj = 0; kj < kv_len; kj++) {
        const __half *k_vec = kb + (size_t)kj * (size_t)kv_stride;
        const __half *v_vec = vb + (size_t)kj * (size_t)kv_stride;
        float dot = 0.0f, dov = 0.0f;
        float k_local[MAX_CPR];
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            if (MAX_CPR == 2) {
                // The narrow head can retain K for the dQ update.
                k_local[c] = d < hd ? tkm_ld_act(&k_vec[d], is_bf16) : 0.0f;
                float v = d < hd ? tkm_ld_act(&v_vec[d], is_bf16) : 0.0f;
                dot = fmaf(q_reg[c], k_local[c], dot);
                dov = fmaf(do_reg[c], v, dov);
            } else if (d < hd) {
                dot = fmaf(q_reg[c],  tkm_ld_act(&k_vec[d], is_bf16), dot);
                dov = fmaf(do_reg[c], tkm_ld_act(&v_vec[d], is_bf16), dov);
            }
        }
        dot = v12_warp_sum(dot) * scale;
        dov = v12_warp_sum(dov);
        float slope = 1.0f;
        if (softcap > 0.0f) {
            float th = tanhf(dot / softcap);
            dot = softcap * th;
            slope = 1.0f - th * th;
        }
        float p  = expf(dot - lse);
        float ds = p * (dov - D_val) * scale * slope;
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            if (MAX_CPR == 2) dq_acc[c] = fmaf(ds, k_local[c], dq_acc[c]);
            else if (d < hd) dq_acc[c] = fmaf(ds, tkm_ld_act(&k_vec[d], is_bf16), dq_acc[c]);
        }
    }

    __half *dq_vec = dQ + q_off;
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        if (d < hd) {
            float prev = accum_dq ? tkm_ld_act(&dq_vec[d], is_bf16) : 0.0f;
            tkm_st_act(&dq_vec[d], prev + dq_acc[c], is_bf16);
        }
    }
}

template <int MAX_CPR>
__global__ __launch_bounds__(256, 1)
void k_v12_spatial_attn_bwd_dkv_h(const __half * __restrict__ Q,
                                  const __half * __restrict__ K_in,
                                  const __half * __restrict__ V_in,
                                  const __half * __restrict__ Out,
                                  const __half * __restrict__ dOut,
                                  const float * __restrict__ lse_in,
                                  __half * __restrict__ dK,
                                  __half * __restrict__ dV,
                                  const int32_t * __restrict__ d_kv_len,
                                  int B, int q_len, int kv_len_cap,
                                  int q_heads, int kv_heads, int hd,
                                  int q_stride, int kv_stride, int out_stride,
                                  float scale, int accum_dkv, int is_bf16, float softcap,
                                  const float * __restrict__ delta) {
    int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int kv_len = d_kv_len ? *d_kv_len : kv_len_cap;
    if (kv_len <= 0 || kv_len > kv_len_cap) kv_len = kv_len_cap;

    int total_warps = B * kv_len * kv_heads;
    if (warp_global >= total_warps) return;

    int kvh = warp_global % kv_heads;
    int tk  = warp_global / kv_heads;
    int kj  = tk % kv_len;
    int b   = tk / kv_len;
    int gqa_rep = q_heads / kv_heads;

    size_t kv_off = ((size_t)b * (size_t)kv_len_cap + (size_t)kj) * (size_t)kv_stride + (size_t)(kvh * hd);
    const __half *k_vec = K_in + kv_off;
    const __half *v_vec = V_in + kv_off;

    float k_reg[MAX_CPR], v_reg[MAX_CPR], dk_acc[MAX_CPR], dv_acc[MAX_CPR];
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        k_reg[c]  = (d < hd) ? tkm_ld_act(&k_vec[d], is_bf16) : 0.0f;
        v_reg[c]  = (d < hd) ? tkm_ld_act(&v_vec[d], is_bf16) : 0.0f;
        dk_acc[c] = 0.0f;
        dv_acc[c] = 0.0f;
    }

    for (int qi = 0; qi < q_len; qi++) {
        for (int r = 0; r < gqa_rep; r++) {
            int qh = kvh * gqa_rep + r;
            const __half *q_vec  = Q    + ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_stride   + (size_t)(qh * hd);
            const __half *o_vec  = Out  + ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)out_stride + (size_t)(qh * hd);
            const __half *do_vec = dOut + ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)out_stride + (size_t)(qh * hd);
            float dot = 0.0f, dov = 0.0f, D_val = 0.0f;
            float q_loc[MAX_CPR], do_loc[MAX_CPR];
            #pragma unroll
            for (int c = 0; c < MAX_CPR; c++) {
                int d = lane + c * 32;
                q_loc[c]  = (d < hd) ? tkm_ld_act(&q_vec[d], is_bf16)  : 0.0f;
                do_loc[c] = (d < hd) ? tkm_ld_act(&do_vec[d], is_bf16) : 0.0f;
                float ov  = (MAX_CPR != 2 && d < hd) ? tkm_ld_act(&o_vec[d], is_bf16)  : 0.0f;
                dot   = fmaf(q_loc[c],  k_reg[c], dot);
                dov   = fmaf(do_loc[c], v_reg[c], dov);
                D_val = fmaf(do_loc[c], ov,       D_val);
            }
            dot   = v12_warp_sum(dot) * scale;
            dov   = v12_warp_sum(dov);
            size_t row = ((size_t)b * q_len + qi) * q_heads + qh;
            // Only the narrow specialization shares dQ's row dot product.
            D_val = (MAX_CPR == 2) ? delta[row] : v12_warp_sum(D_val);
            float lse = lse_in[row];
            float slope = 1.0f;
            if (softcap > 0.0f) {
                float th = tanhf(dot / softcap);
                dot = softcap * th;
                slope = 1.0f - th * th;
            }
            float p   = expf(dot - lse);
            float ds  = p * (dov - D_val) * scale * slope;
            #pragma unroll
            for (int c = 0; c < MAX_CPR; c++) {
                int d = lane + c * 32;
                if (d < hd) {
                    dv_acc[c] = fmaf(p,  do_loc[c], dv_acc[c]);
                    dk_acc[c] = fmaf(ds, q_loc[c],  dk_acc[c]);
                }
            }
        }
    }

    __half *dk_vec = dK + kv_off;
    __half *dv_vec = dV + kv_off;
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        if (d < hd) {
            float pk = accum_dkv ? tkm_ld_act(&dk_vec[d], is_bf16) : 0.0f;
            float pv = accum_dkv ? tkm_ld_act(&dv_vec[d], is_bf16) : 0.0f;
            tkm_st_act(&dk_vec[d], pk + dk_acc[c], is_bf16);
            tkm_st_act(&dv_vec[d], pv + dv_acc[c], is_bf16);
        }
    }
}

/* =========================================================================
   7. Continuous Regression MSELoss Kernel
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_v12_mse_loss_fwd_bwd_h(const __half * __restrict__ pred,
                              const float * __restrict__ target_f32,
                              const float * __restrict__ d_loss_scale,
                              __half * __restrict__ dpred,
                              float * __restrict__ d_loss_buf,
                              int total_elems, int valid_elems, int is_eval, int is_bf16) {
    __shared__ float s_red[8];
    if (total_elems <= 0) return;
    int norm_n = (valid_elems > 0) ? valid_elems : total_elems;
    float inv_n = 1.0f / (float)norm_n;
    float ls    = (!is_eval && d_loss_scale) ? *d_loss_scale : 1.0f;
    float g_sc  = 2.0f * ls * inv_n;

    float sq_acc = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += gridDim.x * blockDim.x) {
        float p    = tkm_ld_act(&pred[idx], is_bf16);
        float t    = target_f32 ? target_f32[idx] : 0.0f;
        float diff = (idx < norm_n) ? (p - t) : 0.0f;
        sq_acc = fmaf(diff, diff, sq_acc);
        if (!is_eval && dpred) {
            tkm_st_act(&dpred[idx], tkm_ld_act(&dpred[idx], is_bf16) + g_sc * diff, is_bf16);
        }
    }
    float blk_sum = v12_cta256_sum(sq_acc, s_red);
    if (threadIdx.x == 0 && d_loss_buf) {
        atomicAdd(d_loss_buf, blk_sum * inv_n);
    }
}


#endif /* TKM_V12_KERNELS_CUH */
