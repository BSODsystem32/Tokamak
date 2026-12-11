// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_v12_kernels.cuh -- Tokamak v12.0.0 Generative Diffusion & Flow-Matching Kernels
 *   1. Sinusoidal Timestep Embedding & External Conditioning Input/Grad Kernels
 *   2. Spatial GroupNorm (FP32 Two-Pass Centered Variance + Exact Adjoint dX/dgamma/dbeta)
 *   3. Adaptive LayerNorm / RMSNorm (AdaLN-Zero) & Broadcast Add/Mul Kernels
 *   4. Nearest & Half-Pixel Bilinear Upsample2D, Unpatchify (ChannelToSpace) & Channel Concat
 *   5. Generalized Warp-Cooperative Spatial FlashAttention (hd in [8, 512], MAX_CPR = 4, 6, 16)
 *   6. Continuous Target MSELoss & In-VRAM Diffusion Noising / CFG / 4-Solver Step Kernels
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

/* Philox-style stateless 4-round counter-based Box-Muller Gaussian pair */
__device__ __forceinline__ float2 v12_philox_normal2(uint64_t seed, uint64_t subseq, uint32_t step_ctr) {
    uint32_t c0 = (uint32_t)(subseq & 0xffffffffu);
    uint32_t c1 = (uint32_t)(subseq >> 32);
    uint32_t c2 = step_ctr;
    uint32_t c3 = 0x9E3779B9u;
    uint32_t k0 = (uint32_t)(seed & 0xffffffffu);
    uint32_t k1 = (uint32_t)(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 7; r++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)(p1 & 0xffffffffu);
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)(p0 & 0xffffffffu);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    float u1 = ((float)(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(c2 >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float rad = sqrtf(-2.0f * logf(fmaxf(u1, 1e-12f)));
    float ang = 6.283185307179586f * u2;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    return make_float2(rad * cs, rad * sn);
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

__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_bwd_params_h(const __half * __restrict__ x,
                                  const __half * __restrict__ dy,
                                  const float * __restrict__ save_stats,
                                  float * __restrict__ dgamma,
                                  float * __restrict__ dbeta,
                                  int B, int S, int C, int G) {
    __shared__ float s_red[8];
    int c = blockIdx.x;
    if (c >= C) return;
    int K = C / G;
    int g = c / K;
    int BS = B * S;

    float acc_dg = 0.0f, acc_db = 0.0f;
    for (int bs = threadIdx.x; bs < BS; bs += 256) {
        int b  = bs / S;
        int bg = b * G + g;
        float mean = save_stats[bg];
        float rstd = save_stats[B * G + bg];
        size_t off = (size_t)bs * (size_t)C + (size_t)c;
        float xh = (__half2float(__ldg(&x[off])) - mean) * rstd;
        float g_y = __half2float(__ldg(&dy[off]));
        acc_dg = fmaf(g_y, xh, acc_dg);
        acc_db += g_y;
    }
    float dg = v12_cta256_sum(acc_dg, s_red);
    float db = v12_cta256_sum(acc_db, s_red);
    if (threadIdx.x == 0) {
        if (dgamma) dgamma[c] += dg;
        if (dbeta)  dbeta[c]  += db;
    }
}

/* =========================================================================
   4. Adaptive LayerNorm / RMSNorm (AdaLN) & Spatial Broadcast Add / Mul
   ========================================================================= */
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

__global__ __launch_bounds__(256, 4)
void k_v12_adaln_bwd_dmod_h(const __half * __restrict__ x,
                            const __half * __restrict__ dy,
                            const float * __restrict__ save_stats,
                            __half * __restrict__ dmod,
                            int B, int S, int C) {
    __shared__ float s_red[8];
    int bc = blockIdx.x;
    if (bc >= B * C) return;
    int b = bc / C, c = bc % C;
    int rows = B * S;

    float acc_shift = 0.0f, acc_scale = 0.0f;
    for (int s = threadIdx.x; s < S; s += 256) {
        int r = b * S + s;
        float mean = save_stats[r];
        float rstd = save_stats[rows + r];
        size_t off = (size_t)r * (size_t)C + (size_t)c;
        float xh  = (__half2float(__ldg(&x[off])) - mean) * rstd;
        float g_y = __half2float(__ldg(&dy[off]));
        acc_shift += g_y;
        acc_scale  = fmaf(g_y, xh, acc_scale);
    }
    float d_sh = v12_cta256_sum(acc_shift, s_red);
    float d_sc = v12_cta256_sum(acc_scale, s_red);
    if (threadIdx.x == 0) {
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
    int total = B * S * C;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c  = idx % C;
    int b  = idx / (S * C);
    float va = __half2float(__ldg(&a[idx]));
    float vb = __half2float(__ldg(&b_vec[(size_t)b * (size_t)C + (size_t)c]));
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

__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_bwd_db_h(const __half * __restrict__ dout,
                              __half * __restrict__ db,
                              int B, int S, int C) {
    __shared__ float s_red[8];
    int bc = blockIdx.x;
    if (bc >= B * C) return;
    int b = bc / C, c = bc % C;
    float acc = 0.0f;
    for (int s = threadIdx.x; s < S; s += 256) {
        acc += __half2float(__ldg(&dout[((size_t)b * (size_t)S + (size_t)s) * (size_t)C + (size_t)c]));
    }
    float sum = v12_cta256_sum(acc, s_red);
    if (threadIdx.x == 0) {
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

__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_bwd_db_h(const __half * __restrict__ dout,
                              const __half * __restrict__ a,
                              __half * __restrict__ db,
                              int B, int S, int C) {
    __shared__ float s_red[8];
    int bc = blockIdx.x;
    if (bc >= B * C) return;
    int b = bc / C, c = bc % C;
    float acc = 0.0f;
    for (int s = threadIdx.x; s < S; s += 256) {
        size_t off = ((size_t)b * (size_t)S + (size_t)s) * (size_t)C + (size_t)c;
        acc = fmaf(__half2float(__ldg(&dout[off])), __half2float(__ldg(&a[off])), acc);
    }
    float sum = v12_cta256_sum(acc, s_red);
    if (threadIdx.x == 0) {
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
                              int q_stride, int kv_stride, int out_stride, float scale) {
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
        q_reg[c] = (d < hd) ? __half2float(__ldg(&q_vec[d])) : 0.0f;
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
            if (d < hd) dot = fmaf(q_reg[c], __half2float(__ldg(&k_vec[d])), dot);
        }
        dot = v12_warp_sum(dot) * scale;
        float m_new = fmaxf(m_prev, dot);
        float alpha = expf(m_prev - m_new);
        float p     = expf(dot    - m_new);
        l_prev = fmaf(l_prev, alpha, p);
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            float vv = (d < hd) ? __half2float(__ldg(&v_vec[d])) : 0.0f;
            o_acc[c] = fmaf(o_acc[c], alpha, p * vv);
        }
        m_prev = m_new;
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    __half *out_vec = Out + ((size_t)b * (size_t)q_len_cap + (size_t)qi) * (size_t)out_stride + (size_t)(qh * hd);
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        if (d < hd) out_vec[d] = __float2half(o_acc[c] * inv_l);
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
                                 float scale, int accum_dq) {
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
        q_reg[c]  = (d < hd) ? __half2float(__ldg(&q_vec[d]))  : 0.0f;
        do_reg[c] = (d < hd) ? __half2float(__ldg(&do_vec[d])) : 0.0f;
        float ov  = (d < hd) ? __half2float(__ldg(&o_vec[d]))  : 0.0f;
        D_val     = fmaf(do_reg[c], ov, D_val);
        dq_acc[c] = 0.0f;
    }
    D_val = v12_warp_sum(D_val);
    float lse = lse_in[((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_heads + (size_t)qh];

    for (int kj = 0; kj < kv_len; kj++) {
        const __half *k_vec = kb + (size_t)kj * (size_t)kv_stride;
        const __half *v_vec = vb + (size_t)kj * (size_t)kv_stride;
        float dot = 0.0f, dov = 0.0f;
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            if (d < hd) {
                dot = fmaf(q_reg[c],  __half2float(__ldg(&k_vec[d])), dot);
                dov = fmaf(do_reg[c], __half2float(__ldg(&v_vec[d])), dov);
            }
        }
        dot = v12_warp_sum(dot) * scale;
        dov = v12_warp_sum(dov);
        float p  = expf(dot - lse);
        float ds = p * (dov - D_val) * scale;
        #pragma unroll
        for (int c = 0; c < MAX_CPR; c++) {
            int d = lane + c * 32;
            if (d < hd) dq_acc[c] = fmaf(ds, __half2float(__ldg(&k_vec[d])), dq_acc[c]);
        }
    }

    __half *dq_vec = dQ + q_off;
    #pragma unroll
    for (int c = 0; c < MAX_CPR; c++) {
        int d = lane + c * 32;
        if (d < hd) {
            float prev = accum_dq ? __half2float(dq_vec[d]) : 0.0f;
            dq_vec[d]  = __float2half(prev + dq_acc[c]);
        }
    }
}

template <int MAX_CPR>
__global__ __launch_bounds__(256, 2)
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
                                  float scale, int accum_dkv) {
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
        k_reg[c]  = (d < hd) ? __half2float(__ldg(&k_vec[d])) : 0.0f;
        v_reg[c]  = (d < hd) ? __half2float(__ldg(&v_vec[d])) : 0.0f;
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
                q_loc[c]  = (d < hd) ? __half2float(__ldg(&q_vec[d]))  : 0.0f;
                do_loc[c] = (d < hd) ? __half2float(__ldg(&do_vec[d])) : 0.0f;
                float ov  = (d < hd) ? __half2float(__ldg(&o_vec[d]))  : 0.0f;
                dot   = fmaf(q_loc[c],  k_reg[c], dot);
                dov   = fmaf(do_loc[c], v_reg[c], dov);
                D_val = fmaf(do_loc[c], ov,       D_val);
            }
            dot   = v12_warp_sum(dot) * scale;
            dov   = v12_warp_sum(dov);
            D_val = v12_warp_sum(D_val);
            float lse = lse_in[((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_heads + (size_t)qh];
            float p   = expf(dot - lse);
            float ds  = p * (dov - D_val) * scale;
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
            float pk = accum_dkv ? __half2float(dk_vec[d]) : 0.0f;
            float pv = accum_dkv ? __half2float(dv_vec[d]) : 0.0f;
            dk_vec[d] = __float2half(pk + dk_acc[c]);
            dv_vec[d] = __float2half(pv + dv_acc[c]);
        }
    }
}

/* =========================================================================
   7. Continuous Regression MSELoss & In-VRAM Diffusion Noising / Solvers
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_v12_mse_loss_fwd_bwd_h(const __half * __restrict__ pred,
                              const float * __restrict__ target_f32,
                              const float * __restrict__ d_loss_scale,
                              __half * __restrict__ dpred,
                              float * __restrict__ d_loss_buf,
                              int total_elems, int valid_elems, int is_eval) {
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
        float p    = __half2float(__ldg(&pred[idx]));
        float t    = target_f32 ? target_f32[idx] : 0.0f;
        float diff = (idx < norm_n) ? (p - t) : 0.0f;
        sq_acc = fmaf(diff, diff, sq_acc);
        if (!is_eval && dpred) {
            dpred[idx] = __float2half(__half2float(dpred[idx]) + g_sc * diff);
        }
    }
    float blk_sum = v12_cta256_sum(sq_acc, s_red);
    if (threadIdx.x == 0 && d_loss_buf) {
        atomicAdd(d_loss_buf, blk_sum * inv_n);
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_randn_f32(float * __restrict__ out, int n, uint64_t seed, uint32_t step_ctr) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx2 * 2;
    if (base >= n) return;
    float2 g = v12_philox_normal2(seed, (uint64_t)idx2, step_ctr);
    out[base] = g.x;
    if (base + 1 < n) out[base + 1] = g.y;
}

__global__ __launch_bounds__(256, 4)
void k_v12_scale_f32_inplace(float * __restrict__ buf, float scale, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] *= scale;
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_q_sample(const float * __restrict__ clean_f32,
                         const float * __restrict__ alphas_cumprod,
                         float * __restrict__ out_timesteps,
                         __half * __restrict__ out_noisy_h,
                         float * __restrict__ out_target_f32,
                         int B, int L, int num_train_ts, int pred_type,
                         float flow_shift, uint64_t seed, uint32_t step_ctr) {
    int total = B * L;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x) {
        int b = idx / L;
        float2 u_rnd = v12_philox_normal2(seed ^ 0xA5A5A5A55A5A5A5Aull, (uint64_t)b, step_ctr);
        /* Map Gaussian to uniform via logistic / hash for timestep selection */
        uint32_t h_t = (uint32_t)((seed + (uint64_t)b * 0x9E3779B97F4A7C15ull + (uint64_t)step_ctr * 0xBF58476D1CE4E5B9ull) >> 16);
        h_t ^= h_t >> 16; h_t *= 0x85ebca6bu; h_t ^= h_t >> 13; h_t *= 0xc2b2ae35u; h_t ^= h_t >> 16;
        (void)u_rnd;

        float2 n2 = v12_philox_normal2(seed, (uint64_t)(idx >> 1), step_ctr);
        float eps = (idx & 1) ? n2.y : n2.x;
        float x0  = clean_f32[idx];

        if (pred_type == 2) { /* TKM_PRED_FLOW_MATCH */
            float u = ((float)(h_t & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
            float s = (flow_shift > 0.0f) ? flow_shift : 1.0f;
            float t = (s * u) / (1.0f + (s - 1.0f) * u);
            t = fminf(fmaxf(t, 1e-4f), 1.0f - 1e-4f);
            if ((idx % L) == 0 && out_timesteps) out_timesteps[b] = t * (float)(num_train_ts > 0 ? num_train_ts : 1000);
            out_noisy_h[idx]    = __float2half((1.0f - t) * x0 + t * eps);
            out_target_f32[idx] = eps - x0;
        } else {
            int T = (num_train_ts > 1) ? num_train_ts : 1000;
            int ti = (int)(h_t % (uint32_t)T);
            if ((idx % L) == 0 && out_timesteps) out_timesteps[b] = (float)ti;
            float ab = alphas_cumprod ? alphas_cumprod[ti] : (1.0f - (float)(ti + 1) / (float)(T + 1));
            float a_t = sqrtf(fmaxf(ab, 1e-8f));
            float s_t = sqrtf(fmaxf(1.0f - ab, 1e-8f));
            out_noisy_h[idx] = __float2half(a_t * x0 + s_t * eps);
            if (pred_type == 1) { /* TKM_PRED_V_PRED */
                out_target_f32[idx] = a_t * eps - s_t * x0;
            } else {              /* TKM_PRED_EPSILON */
                out_target_f32[idx] = eps;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_stage_model_in(const float * __restrict__ latents_f32,
                               __half * __restrict__ arena_in_h,
                               int B_out, int L, int cfg_active, float in_scale) {
    int B_lat = cfg_active ? (B_out >> 1) : B_out;
    int total = B_out * L;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b_out = idx / L, l = idx % L;
    int b_lat = b_out % B_lat;
    arena_in_h[idx] = __float2half(latents_f32[(size_t)b_lat * (size_t)L + (size_t)l] * in_scale);
}

__global__ __launch_bounds__(256, 4)
void k_v12_diff_solver_step(float * __restrict__ latents_f32,
                            float * __restrict__ prev_x0_f32,
                            const __half * __restrict__ model_out_h,
                            int B_lat, int L, int cfg_active, float guidance_scale,
                            int sched_type, int pred_type, int step_idx,
                            float t_cur, float t_next,
                            float alpha_bar_t, float alpha_bar_prev,
                            float sigma_cur, float sigma_next,
                            float prev_h, float eta, uint64_t seed) {
    int total = B_lat * L;
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / L, l = idx % L;

    float m_pred;
    if (cfg_active) {
        float u = __half2float(__ldg(&model_out_h[(size_t)b * (size_t)L + (size_t)l]));
        float c = __half2float(__ldg(&model_out_h[(size_t)(B_lat + b) * (size_t)L + (size_t)l]));
        m_pred  = fmaf(guidance_scale, c - u, u);
    } else {
        m_pred  = __half2float(__ldg(&model_out_h[idx]));
    }

    float x = latents_f32[idx];
    if (sched_type == 0) { /* TKM_SCHED_RECTIFIED_FLOW */
        latents_f32[idx] = fmaf(t_next - t_cur, m_pred, x);
        return;
    }

    if (sched_type == 2) { /* TKM_SCHED_EULER_DISCRETE (sigma-space) */
        float c_out_v = sigma_cur;
        float x0_pred;
        if (pred_type == 1) {
            float denom = sigma_cur * sigma_cur + 1.0f;
            x0_pred = (x - sigma_cur * sqrtf(denom) * m_pred) / denom;
        } else {
            x0_pred = x - c_out_v * m_pred;
        }
        float d = (x - x0_pred) / fmaxf(sigma_cur, 1e-6f);
        latents_f32[idx] = fmaf(sigma_next - sigma_cur, d, x);
        return;
    }

    float a_t = sqrtf(fmaxf(alpha_bar_t, 1e-8f));
    float s_t = sqrtf(fmaxf(1.0f - alpha_bar_t, 1e-8f));
    float eps_pred, x0_pred;
    if (pred_type == 1) { /* V_PRED */
        x0_pred  = a_t * x - s_t * m_pred;
        eps_pred = s_t * x + a_t * m_pred;
    } else if (pred_type == 2) { /* FLOW_MATCH */
        x0_pred  = x - t_cur * m_pred;
        eps_pred = x + (1.0f - t_cur) * m_pred;
    } else { /* EPSILON */
        eps_pred = m_pred;
        x0_pred  = (x - s_t * eps_pred) / a_t;
    }

    if (sched_type == 3) { /* TKM_SCHED_DPMSOLVER_2M */
        float a_next = sqrtf(fmaxf(alpha_bar_prev, 1e-8f));
        float s_next = sqrtf(fmaxf(1.0f - alpha_bar_prev, 1e-8f));
        if (alpha_bar_prev >= 0.99999f) {
            latents_f32[idx] = x0_pred;
            if (prev_x0_f32) prev_x0_f32[idx] = x0_pred;
            return;
        }
        float lam_t    = logf(a_t / s_t);
        float lam_next = logf(a_next / fmaxf(s_next, 1e-8f));
        float h        = lam_next - lam_t;
        float D_val    = x0_pred;
        if (step_idx > 0 && prev_x0_f32 && prev_h > 1e-7f) {
            float r_i = prev_h / fmaxf(h, 1e-7f);
            float x0_prev = prev_x0_f32[idx];
            D_val = (1.0f + 0.5f / r_i) * x0_pred - (0.5f / r_i) * x0_prev;
        }
        if (prev_x0_f32) prev_x0_f32[idx] = x0_pred;
        latents_f32[idx] = (s_next / s_t) * x - a_next * expm1f(-h) * D_val;
        return;
    }

    /* TKM_SCHED_DDIM */
    float a_prev = sqrtf(fmaxf(alpha_bar_prev, 1e-8f));
    float one_m_prev = fmaxf(1.0f - alpha_bar_prev, 0.0f);
    float sig_eta = 0.0f;
    if (eta > 0.0f && alpha_bar_prev < 0.99999f && (1.0f - alpha_bar_t) > 1e-8f) {
        sig_eta = eta * sqrtf((one_m_prev / (1.0f - alpha_bar_t)) *
                              fmaxf(1.0f - alpha_bar_t / alpha_bar_prev, 0.0f));
    }
    float dir_xt = sqrtf(fmaxf(one_m_prev - sig_eta * sig_eta, 0.0f)) * eps_pred;
    float z = 0.0f;
    if (sig_eta > 0.0f) {
        float2 n2 = v12_philox_normal2(seed ^ 0x55AA55AA55AA55AAull, (uint64_t)(idx >> 1), (uint32_t)step_idx);
        z = (idx & 1) ? n2.y : n2.x;
    }
    latents_f32[idx] = a_prev * x0_pred + dir_xt + sig_eta * z;
}

#endif /* TKM_V12_KERNELS_CUH */
