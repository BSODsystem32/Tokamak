// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_gpu.cu -- Core GPU Runtime Lifecycle, Graph Execution & Optimizer Engine */
#include "tkm_gpu_internal.cuh"
#include "tkm_jit_attention.h"

__global__ void k_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, int n, int is_bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tkm_st_act(&dst[i], src[i], is_bf16);
}

__global__ void k_f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n, int is_bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = tkm_ld_act(&src[i], is_bf16);
}

__global__ void k_fill_f16(__half * __restrict__ dst, int n, float val, int is_bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tkm_st_act(&dst[i], val, is_bf16);
}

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

__global__ void k_perturb_f16(__half * __restrict__ ptr, int idx, float delta, int is_bf16) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float v = tkm_ld_act(&ptr[idx], is_bf16);
        tkm_st_act(&ptr[idx], v + delta, is_bf16);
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

/* 128-bit uint4 (8x half) vectorized im2col: 8x fewer threads & index divs, LDG.128/STG.128. */
__global__ __launch_bounds__(256, 4)
void k_im2col_vec4_h(const uint4 * __restrict__ in_v4, uint4 * __restrict__ col_v4,
                     int N, int H_in, int W_in, int C8,
                     int H_out, int W_out, int k_sz, int stride_hw, int pad) {
    int total = N * H_out * W_out * C8;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c8  = idx % C8, rem = idx / C8;
    int ox  = rem % W_out, tmp = rem / W_out;
    int oy  = tmp % H_out, n = tmp / H_out;
    int row = (n * H_out + oy) * W_out + ox;
    size_t col_stride = (size_t)k_sz * (size_t)k_sz * (size_t)C8;
    const uint4 *src_n = in_v4 + (size_t)n * (size_t)H_in * (size_t)W_in * (size_t)C8 + c8;
    uint4 *dst_r = col_v4 + (size_t)row * col_stride + c8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    int tap = 0;
    for (int ky = 0; ky < k_sz; ky++) {
        int iy = oy * stride_hw - pad + ky;
        int y_ok = ((unsigned)iy < (unsigned)H_in);
        for (int kx = 0; kx < k_sz; kx++) {
            int ix = ox * stride_hw - pad + kx;
            dst_r[(size_t)tap * (size_t)C8] = (y_ok && (unsigned)ix < (unsigned)W_in)
                ? __ldg(&src_n[((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C8])
                : z4;
            tap++;
        }
    }
}

/* 128-bit uint4 (8x half) vectorized col2im: fast-path stride_hw==1/2 (zero inner idiv/imod). */
__global__ __launch_bounds__(256, 4)
void k_col2im_vec4_h(const uint4 * __restrict__ col_v4, uint4 * __restrict__ din_v4,
                     int N, int H_in, int W_in, int C8,
                     int H_out, int W_out, int k_sz, int stride_hw, int pad) {
    int total = N * H_in * W_in * C8;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c8 = idx % C8, rem = idx / C8;
    int ix = rem % W_in, tmp = rem / W_in;
    int iy = tmp % H_in, n = tmp / H_in;
    size_t col_stride = (size_t)k_sz * (size_t)k_sz * (size_t)C8;

    union { uint4 u; __half2 h[4]; } cur, pk;
    cur.u = din_v4[idx];
    float2 s0 = __half22float2(cur.h[0]), s1 = __half22float2(cur.h[1]);
    float2 s2 = __half22float2(cur.h[2]), s3 = __half22float2(cur.h[3]);

    if (stride_hw == 1) {
        for (int ky = 0; ky < k_sz; ky++) {
            int oy = iy + pad - ky;
            if ((unsigned)oy >= (unsigned)H_out) continue;
            int row_y = (n * H_out + oy) * W_out;
            int tap_y = ky * k_sz;
            for (int kx = 0; kx < k_sz; kx++) {
                int ox = ix + pad - kx;
                if ((unsigned)ox >= (unsigned)W_out) continue;
                size_t off = (size_t)(row_y + ox) * col_stride + (size_t)(tap_y + kx) * (size_t)C8 + (size_t)c8;
                pk.u = __ldg(&col_v4[off]);
                float2 v0 = __half22float2(pk.h[0]), v1 = __half22float2(pk.h[1]);
                float2 v2 = __half22float2(pk.h[2]), v3 = __half22float2(pk.h[3]);
                s0.x += v0.x; s0.y += v0.y; s1.x += v1.x; s1.y += v1.y;
                s2.x += v2.x; s2.y += v2.y; s3.x += v3.x; s3.y += v3.y;
            }
        }
    } else if (stride_hw == 2) {
        for (int ky = 0; ky < k_sz; ky++) {
            int nom_y = iy + pad - ky;
            if (nom_y < 0 || (nom_y & 1) != 0) continue;
            int oy = nom_y >> 1;
            if (oy >= H_out) continue;
            int row_y = (n * H_out + oy) * W_out;
            int tap_y = ky * k_sz;
            for (int kx = 0; kx < k_sz; kx++) {
                int nom_x = ix + pad - kx;
                if (nom_x < 0 || (nom_x & 1) != 0) continue;
                int ox = nom_x >> 1;
                if (ox >= W_out) continue;
                size_t off = (size_t)(row_y + ox) * col_stride + (size_t)(tap_y + kx) * (size_t)C8 + (size_t)c8;
                pk.u = __ldg(&col_v4[off]);
                float2 v0 = __half22float2(pk.h[0]), v1 = __half22float2(pk.h[1]);
                float2 v2 = __half22float2(pk.h[2]), v3 = __half22float2(pk.h[3]);
                s0.x += v0.x; s0.y += v0.y; s1.x += v1.x; s1.y += v1.y;
                s2.x += v2.x; s2.y += v2.y; s3.x += v3.x; s3.y += v3.y;
            }
        }
    } else {
        for (int ky = 0; ky < k_sz; ky++) {
            int nom_y = iy + pad - ky;
            if (nom_y < 0 || (nom_y % stride_hw) != 0) continue;
            int oy = nom_y / stride_hw;
            if (oy >= H_out) continue;
            int row_y = (n * H_out + oy) * W_out;
            int tap_y = ky * k_sz;
            for (int kx = 0; kx < k_sz; kx++) {
                int nom_x = ix + pad - kx;
                if (nom_x < 0 || (nom_x % stride_hw) != 0) continue;
                int ox = nom_x / stride_hw;
                if (ox >= W_out) continue;
                size_t off = (size_t)(row_y + ox) * col_stride + (size_t)(tap_y + kx) * (size_t)C8 + (size_t)c8;
                pk.u = __ldg(&col_v4[off]);
                float2 v0 = __half22float2(pk.h[0]), v1 = __half22float2(pk.h[1]);
                float2 v2 = __half22float2(pk.h[2]), v3 = __half22float2(pk.h[3]);
                s0.x += v0.x; s0.y += v0.y; s1.x += v1.x; s1.y += v1.y;
                s2.x += v2.x; s2.y += v2.y; s3.x += v3.x; s3.y += v3.y;
            }
        }
    }
    cur.h[0] = __float22half2_rn(s0); cur.h[1] = __float22half2_rn(s1);
    cur.h[2] = __float22half2_rn(s2); cur.h[3] = __float22half2_rn(s3);
    din_v4[idx] = cur.u;
}

static inline TkmFastDiv tkm_make_fastdiv(uint32_t d) {
    TkmFastDiv f;
    f.d = d;
    if (d <= 1u) {
        f.mul = 0u;
        f.shift = 0u;
        return f;
    }
    uint32_t l = 0;
    while ((1ULL << l) < (uint64_t)d) l++;
    uint32_t s = l - 1u;
    uint64_t m = ((1ULL << (32u + s)) + (uint64_t)d - 1ULL) / (uint64_t)d;
    f.mul = (uint32_t)m;
    f.shift = s;
    return f;
}

__device__ __forceinline__ uint32_t tkm_fast_div(uint32_t x, TkmFastDiv f) {
    return (f.d == 1u) ? x : (__umulhi(x, f.mul) >> f.shift);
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
void k_im2col_general_coalesced_h(const __half * __restrict__ in, __half * __restrict__ col,
                                  int N, int H_in, int W_in, int C_in,
                                  int H_out, int W_out, int k_sz, int stride_hw, int pad,
                                  TkmFastDiv fd_Kcol, TkmFastDiv fd_Wout, TkmFastDiv fd_Hout,
                                  TkmFastDiv fd_Cin, TkmFastDiv fd_ksz, uint32_t total) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    uint32_t row   = tkm_fast_div(idx, fd_Kcol);
    uint32_t col_k = idx - row * fd_Kcol.d;

    uint32_t tmp = tkm_fast_div(row, fd_Wout);
    uint32_t ox  = row - tmp * fd_Wout.d;
    uint32_t n   = tkm_fast_div(tmp, fd_Hout);
    uint32_t oy  = tmp - n * fd_Hout.d;

    uint32_t tap = tkm_fast_div(col_k, fd_Cin);
    uint32_t c   = col_k - tap * fd_Cin.d;
    uint32_t ky  = tkm_fast_div(tap, fd_ksz);
    uint32_t kx  = tap - ky * fd_ksz.d;

    int iy = (int)oy * stride_hw - pad + (int)ky;
    int ix = (int)ox * stride_hw - pad + (int)kx;

    col[idx] = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
        ? __ldg(&in[(((size_t)n * (size_t)H_in + (size_t)iy) * (size_t)W_in + (size_t)ix) * (size_t)C_in + (size_t)c])
        : __float2half(0.0f);
}

static inline void tkm_launch_im2col_general_h(
    const __half *in, __half *col,
    int N, int H_in, int W_in, int C_in,
    int H_out, int W_out, int k_sz, int stride_hw, int pad,
    cudaStream_t stream) {
    int rows = N * H_out * W_out;
    if (rows <= 0 || C_in <= 0 || k_sz <= 0) return;
    uint64_t K_col = (uint64_t)k_sz * (uint64_t)k_sz * (uint64_t)C_in;
    uint64_t total_col = (uint64_t)rows * K_col;
    /* Output-coalesced zero-division path eliminates strided store amplification
     * and SM under-utilization for small-channel (C_in < 8: RGB/RGBA/Latent/Gray)
     * Conv2D / ViT patch-embed shapes across all SM counts. */
    if (k_sz > 1 && C_in < 8 && total_col <= 0x7fffffffULL) {
        TkmFastDiv fd_Kcol = tkm_make_fastdiv((uint32_t)K_col);
        TkmFastDiv fd_Wout = tkm_make_fastdiv((uint32_t)W_out);
        TkmFastDiv fd_Hout = tkm_make_fastdiv((uint32_t)H_out);
        TkmFastDiv fd_Cin  = tkm_make_fastdiv((uint32_t)C_in);
        TkmFastDiv fd_ksz  = tkm_make_fastdiv((uint32_t)k_sz);
        uint32_t tot32 = (uint32_t)total_col;
        k_im2col_general_coalesced_h<<<(tot32 + 255u) / 256u, 256, 0, stream>>>(
            in, col, N, H_in, W_in, C_in, H_out, W_out, k_sz, stride_hw, pad,
            fd_Kcol, fd_Wout, fd_Hout, fd_Cin, fd_ksz, tot32);
    } else {
        int elems = rows * C_in;
        k_im2col_general_h<<<(elems + 255) / 256, 256, 0, stream>>>(
            in, col, N, H_in, W_in, C_in, H_out, W_out, k_sz, stride_hw, pad);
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

__global__ void k_accum_hidden_rows_f32(const __half * __restrict__ src_h,
                                        float * __restrict__ acc_f32,
                                        int B, int seq_cap, int row_start,
                                        int row_count, int H, int is_bf16) {
    int total = B * H;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / H;
    int h = idx % H;
    float sum = 0.0f;
    const __half *row_p = src_h + ((size_t)b * (size_t)seq_cap + (size_t)row_start) * (size_t)H + (size_t)h;
    for (int r = 0; r < row_count; r++) {
        sum += tkm_ld_act(&row_p[(size_t)r * (size_t)H], is_bf16);
    }
    acc_f32[idx] += sum;
}

__global__ void k_extract_last_token_f32(const __half * __restrict__ src_h,
                                         float * __restrict__ dst_f32,
                                         int B, int seq_cap, int last_s, int C, int is_bf16) {
    int total = B * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int b = idx / C, c = idx % C;
    dst_f32[idx] = tkm_ld_act(&src_h[((size_t)b * seq_cap + last_s) * C + c], is_bf16);
}

__global__ void k_softmax_fwd_h(const __half * __restrict__ logits, __half * __restrict__ probs,
                                int rows, int cols, int is_bf16) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float mx = -1e30f;
    for (int c = 0; c < cols; c++) mx = fmaxf(mx, tkm_ld_act(&logits[r * cols + c], is_bf16));
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) sum += expf(tkm_ld_act(&logits[r * cols + c], is_bf16) - mx);
    for (int c = 0; c < cols; c++) {
        float p = expf(tkm_ld_act(&logits[r * cols + c], is_bf16) - mx) / sum;
        tkm_st_act(&probs[r * cols + c], p, is_bf16);
    }
}

__global__ void k_softmax_bwd_h(const __half * __restrict__ probs, const __half * __restrict__ dprobs,
                                __half * __restrict__ dlogits, int rows, int cols, int is_bf16) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float dot = 0.0f;
    for (int c = 0; c < cols; c++) {
        int idx = r * cols + c;
        dot += tkm_ld_act(&probs[idx], is_bf16) * tkm_ld_act(&dprobs[idx], is_bf16);
    }
    for (int c = 0; c < cols; c++) {
        int idx = r * cols + c;
        float p = tkm_ld_act(&probs[idx], is_bf16);
        float dx = p * (tkm_ld_act(&dprobs[idx], is_bf16) - dot);
        float prev = tkm_ld_act(&dlogits[idx], is_bf16);
        tkm_st_act(&dlogits[idx], prev + dx, is_bf16);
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
                                   int rows, int C2, int vocab_size, int is_bf16) {
    int idx2 = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * C2;
    if (idx2 >= total) return;
    int r = idx2 / C2, c2 = idx2 - r * C2;
    if (mm_ctrl && mm_ctrl[0] != 0 && mm_slots && mm_slots[r] >= 0) return;
    int tok = token_ids ? token_ids[r] : 0;
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    float2 dy = tkm_ld_act2(&dout_h2[idx2], is_bf16);
    size_t base = (size_t)tok * (size_t)(C2 * 2) + (size_t)(c2 * 2);
    atomicAdd(&dtable_f32[base + 0], dy.x);
    atomicAdd(&dtable_f32[base + 1], dy.y);
}

__device__ __forceinline__ int find_tensor_slot(const SgdTensorList *sgd, int64_t idx) {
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
    int64_t total = (sgd->count > 0) ? sgd->offset[sgd->count] : 0;
    double local_sq = 0.0;
    int    local_inf = 0;

    if (total > 0) {
        int tid = threadIdx.x;
        int64_t chunk = (total + (int64_t)gridDim.x - 1) / (int64_t)gridDim.x;
        int64_t blk_start = (int64_t)blockIdx.x * chunk;
        int64_t blk_end   = blk_start + chunk;
        if (blk_end > total) blk_end = total;

        if (blk_start < blk_end) {
            int t = find_tensor_slot(sgd, blk_start);
            int64_t cur = blk_start;
            while (cur < blk_end && t < sgd->count) {
                int64_t t_start = sgd->offset[t];
                int64_t t_end   = sgd->offset[t + 1];
                int64_t seg_end = (t_end < blk_end) ? t_end : blk_end;
                int64_t len     = seg_end - cur;
                if (len > 0) {
                    const float *g_base = sgd->grad[t] + (cur - t_start);
                    int head = (int)((4u - (unsigned int)(((uintptr_t)g_base >> 2) & 3u)) & 3u);
                    if ((int64_t)head > len) head = (int)len;
                    if (tid < head) {
                        float g = __ldg(&g_base[tid]);
                        if (!isfinite(g)) local_inf = 1;
                        else local_sq += (double)g * (double)g;
                    }
                    int64_t rem = len - (int64_t)head;
                    int64_t n_vec = rem >> 2;
                    if (n_vec > 0) {
                        const float4 *g4 = reinterpret_cast<const float4 *>(g_base + head);
                        float chunk_sq = 0.0f;
                        int cnt = 0;
                        for (int64_t i = (int64_t)tid; i < n_vec; i += 256) {
                            float4 v = __ldg(&g4[i]);
                            if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w))) {
                                local_inf = 1;
                            } else {
                                chunk_sq = fmaf(v.x, v.x, chunk_sq);
                                chunk_sq = fmaf(v.y, v.y, chunk_sq);
                                chunk_sq = fmaf(v.z, v.z, chunk_sq);
                                chunk_sq = fmaf(v.w, v.w, chunk_sq);
                            }
                            if (++cnt == 16) {
                                local_sq += (double)chunk_sq;
                                chunk_sq = 0.0f;
                                cnt = 0;
                            }
                        }
                        if (cnt > 0) local_sq += (double)chunk_sq;
                    }
                    int64_t tail_off = (int64_t)head + (n_vec << 2);
                    int tail_len = (int)(len - tail_off);
                    if (tid < tail_len) {
                        float g = __ldg(&g_base[tail_off + tid]);
                        if (!isfinite(g)) local_inf = 1;
                        else local_sq += (double)g * (double)g;
                    }
                }
                cur = seg_end;
                t++;
            }
        }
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

__global__ void k_advance_rng_seed(uint32_t * __restrict__ d_seed) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && d_seed) {
        *d_seed += 0x9E3779B9u;
    }
}

__global__ void k_sync_scheduled_lr(const TkmOptState * __restrict__ st,
                                    const float * __restrict__ d_base_lr,
                                    float * __restrict__ d_lr,
                                    int lr_sched, int warmup_steps, int total_steps, float min_lr_ratio) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (!d_base_lr || !d_lr) return;
    uint32_t s = st ? st->step : 0u;
    *d_lr = tkm_compute_scheduled_lr(*d_base_lr, s, lr_sched, warmup_steps, total_steps, min_lr_ratio);
}

__global__ void k_opt_finalize_scale(TkmOptState * __restrict__ st,
                                     float grad_clip, int dynamic_scale, int accum_steps,
                                     const float * __restrict__ d_base_lr,
                                     float * __restrict__ d_lr,
                                     int lr_sched, int warmup_steps, int total_steps, float min_lr_ratio) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float S = (st->loss_scale > 0.0f) ? st->loss_scale : 1.0f;
    int K_acc = (accum_steps > 1) ? accum_steps : 1;
    double S_eff       = (double)S * (double)K_acc;
    double norm_scaled = sqrt(st->grad_sq_sum);
    double true_norm   = norm_scaled / S_eff;
    if (st->found_inf || !isfinite(true_norm)) {
        st->found_inf      = 1;
        st->eff_grad_scale = 0.0f;
        if (dynamic_scale) {
            st->loss_scale = fmaxf(S * 0.5f, 1.0f);
            st->good_steps = 0u;
        }
        return;
    }
    if (lr_sched != TKM_LR_NONE && d_base_lr && d_lr) {
        *d_lr = tkm_compute_scheduled_lr(*d_base_lr, st->step, lr_sched, warmup_steps, total_steps, min_lr_ratio);
    }
    double clip_coef = 1.0;
    if (grad_clip > 0.0f && true_norm > (double)grad_clip) {
        clip_coef = (double)grad_clip / (true_norm + 1e-12);
    }
    st->eff_grad_scale = (float)(clip_coef / S_eff);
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
                            const float * __restrict__ d_lr, float momentum, float wd, uint32_t * __restrict__ d_seed,
                            int is_bf16) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_seed) *d_seed += 0x9E3779B9u;
    if (st && st->found_inf) return;
    int nt = sgd->count;
    if (nt <= 0) return;
    int64_t total = sgd->offset[nt];
    float lr = *d_lr;
    float gscale = st ? st->eff_grad_scale : 1.0f;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int t = find_tensor_slot(sgd, idx);
        int local = (int)(idx - sgd->offset[t]);
        if (local < sgd->size[t]) {
            float p = sgd->master[t][local];
            float g = sgd->grad[t][local] * gscale;
            if (sgd->apply_wd[t]) g = fmaf(wd, p, g);
            float v = fmaf(momentum, sgd->vel[t][local], g);
            p = fmaf(-lr, fmaf(momentum, v, g), p);
            sgd->vel[t][local]    = v;
            sgd->master[t][local] = p;
            if (sgd->fp16_w[t] != NULL) {
                tkm_st_act(&sgd->fp16_w[t][local], p, is_bf16);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_tkm_multi_tensor_adamw(const SgdTensorList * __restrict__ sgd,
                              const TkmOptState * __restrict__ st,
                              const float * __restrict__ d_lr,
                              float beta1, float beta2, float eps, float wd,
                              uint32_t * __restrict__ d_seed,
                              int is_bf16) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_seed) *d_seed += 0x9E3779B9u;
    if (!st || st->found_inf) return;
    int nt = sgd->count;
    if (nt <= 0) return;
    int64_t total = sgd->offset[nt];
    float lr = *d_lr;
    float gscale = st->eff_grad_scale;
    float step_f = (float)(st->step > 0u ? st->step : 1u);
    float inv_bc1 = 1.0f / (1.0f - powf(beta1, step_f));
    float inv_bc2 = 1.0f / (1.0f - powf(beta2, step_f));
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int t = find_tensor_slot(sgd, idx);
        int local = (int)(idx - sgd->offset[t]);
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
                tkm_st_act(&sgd->fp16_w[t][local], p, is_bf16);
            }
        }
    }
}

#include "tkm_v11_kernels.cuh"
#include "tkm_v12_kernels.cuh"

static void sgd_host_ensure_cap(SgdTensorList *sgd, int min_cap) {
    if (sgd->cap >= min_cap) return;
    int new_cap = (sgd->cap > 0) ? (sgd->cap * 2) : 256;
    while (new_cap < min_cap) new_cap *= 2;
    int old_cap = sgd->cap;

    sgd->master              = (float**)realloc(sgd->master, (size_t)new_cap * sizeof(float*));
    sgd->fp16_w              = (__half**)realloc(sgd->fp16_w, (size_t)new_cap * sizeof(__half*));
    sgd->vel                 = (float**)realloc(sgd->vel, (size_t)new_cap * sizeof(float*));
    sgd->var                 = (float**)realloc(sgd->var, (size_t)new_cap * sizeof(float*));
    sgd->grad                = (const float**)realloc(sgd->grad, (size_t)new_cap * sizeof(const float*));
    sgd->apply_wd            = (uint8_t*)realloc(sgd->apply_wd, (size_t)new_cap * sizeof(uint8_t));
    sgd->zero_grad_each_step = (uint8_t*)realloc(sgd->zero_grad_each_step, (size_t)new_cap * sizeof(uint8_t));
    sgd->offset              = (int64_t*)realloc(sgd->offset, (size_t)(new_cap + 1) * sizeof(int64_t));
    sgd->size                = (int*)realloc(sgd->size, (size_t)new_cap * sizeof(int));

    if (!sgd->master || !sgd->fp16_w || !sgd->vel || !sgd->var || !sgd->grad ||
        !sgd->apply_wd || !sgd->zero_grad_each_step || !sgd->offset || !sgd->size) {
        fprintf(stderr, "[TKM Error] Out of host memory growing SgdTensorList to %d.\n", new_cap);
        exit(1);
    }
    size_t add = (size_t)(new_cap - old_cap);
    memset(sgd->master + old_cap, 0, add * sizeof(float*));
    memset(sgd->fp16_w + old_cap, 0, add * sizeof(__half*));
    memset(sgd->vel + old_cap, 0, add * sizeof(float*));
    memset(sgd->var + old_cap, 0, add * sizeof(float*));
    memset(sgd->grad + old_cap, 0, add * sizeof(const float*));
    memset(sgd->apply_wd + old_cap, 0, add * sizeof(uint8_t));
    memset(sgd->zero_grad_each_step + old_cap, 0, add * sizeof(uint8_t));
    memset(sgd->size + old_cap, 0, add * sizeof(int));
    if (old_cap == 0) sgd->offset[0] = 0;
    memset(sgd->offset + old_cap + 1, 0, add * sizeof(int64_t));
    sgd->cap = new_cap;
}

static void sgd_host_free(SgdTensorList *sgd) {
    if (!sgd) return;
    free(sgd->master);
    free(sgd->fp16_w);
    free(sgd->vel);
    free(sgd->var);
    free(sgd->grad);
    free(sgd->apply_wd);
    free(sgd->zero_grad_each_step);
    free(sgd->offset);
    free(sgd->size);
    memset(sgd, 0, sizeof(*sgd));
}

static void upload_sgd_tensor_list(TkmRuntime *rt) {
    const SgdTensorList *hs = &rt->h_sgd;
    int nt = hs->count;
    int cap = (nt > 0) ? nt : 1;
    size_t off_master = 0;
    size_t off_fp16   = off_master + (size_t)cap * sizeof(float*);
    size_t off_vel    = off_fp16   + (size_t)cap * sizeof(__half*);
    size_t off_var    = off_vel    + (size_t)cap * sizeof(float*);
    size_t off_grad   = off_var    + (size_t)cap * sizeof(float*);
    size_t off_offset = off_grad   + (size_t)cap * sizeof(const float*);
    size_t off_size   = off_offset + (size_t)(cap + 1) * sizeof(int64_t);
    size_t off_wd     = off_size   + (size_t)cap * sizeof(int);
    size_t off_zero   = off_wd     + (size_t)cap * sizeof(uint8_t);
    size_t total_sz   = (off_zero  + (size_t)cap * sizeof(uint8_t) + 255u) & ~255u;

    CUDA_CHECK(cudaMalloc(&rt->d_sgd_arena, total_sz));
    CUDA_CHECK(cudaMemset(rt->d_sgd_arena, 0, total_sz));
    uint8_t *base = (uint8_t*)rt->d_sgd_arena;

    SgdTensorList ds;
    memset(&ds, 0, sizeof(ds));
    ds.count               = nt;
    ds.cap                 = cap;
    ds.master              = (float**)(base + off_master);
    ds.fp16_w              = (__half**)(base + off_fp16);
    ds.vel                 = (float**)(base + off_vel);
    ds.var                 = (float**)(base + off_var);
    ds.grad                = (const float**)(base + off_grad);
    ds.offset              = (int64_t*)(base + off_offset);
    ds.size                = (int*)(base + off_size);
    ds.apply_wd            = (uint8_t*)(base + off_wd);
    ds.zero_grad_each_step = (uint8_t*)(base + off_zero);

    if (nt > 0) {
        CUDA_CHECK(cudaMemcpy(ds.master,              hs->master,              (size_t)nt * sizeof(float*),       cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.fp16_w,              hs->fp16_w,              (size_t)nt * sizeof(__half*),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.vel,                 hs->vel,                 (size_t)nt * sizeof(float*),       cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.var,                 hs->var,                 (size_t)nt * sizeof(float*),       cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.grad,                hs->grad,                (size_t)nt * sizeof(const float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.offset,              hs->offset,              (size_t)(nt + 1) * sizeof(int64_t),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.size,                hs->size,                (size_t)nt * sizeof(int),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.apply_wd,            hs->apply_wd,            (size_t)nt * sizeof(uint8_t),      cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds.zero_grad_each_step, hs->zero_grad_each_step, (size_t)nt * sizeof(uint8_t),      cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&rt->d_sgd, sizeof(SgdTensorList)));
    CUDA_CHECK(cudaMemcpy(rt->d_sgd, &ds, sizeof(SgdTensorList), cudaMemcpyHostToDevice));
}

static void alloc_and_register_param(const TkmRuntime *rt, SgdTensorList *sgd, int is_adamw, uint8_t apply_wd, uint8_t zero_each_step,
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
        int is_bf16 = (rt && rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        CUDA_CHECK(cudaMalloc(d_h, (size_t)n * sizeof(__half)));
        k_f32_to_f16<<<(n + 255) / 256, 256>>>(*d_m, *d_h, n, is_bf16);
        CUDA_CHECK(cudaStreamSynchronize(0));
    }

    sgd_host_ensure_cap(sgd, sgd->count + 1);
    int idx = sgd->count++;
    sgd->master[idx]              = *d_m;
    sgd->fp16_w[idx]              = d_h ? *d_h : NULL;
    sgd->vel[idx]                 = *d_v;
    sgd->var[idx]                 = (is_adamw && d_v2) ? *d_v2 : NULL;
    sgd->grad[idx]                = *d_g;
    sgd->apply_wd[idx]            = apply_wd;
    sgd->zero_grad_each_step[idx] = zero_each_step;
    sgd->size[idx]                = n;
    sgd->offset[idx + 1]          = sgd->offset[idx] + (int64_t)n;
}

static void alloc_inference_param(const TkmRuntime *rt, SgdTensorList *sgd, float **d_f, __half **d_h, int n,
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
        if (rt && rt->compute_dtype == TKM_DTYPE_BF16) {
            uint16_t *b16 = (uint16_t*)h16;
            for (int i = 0; i < n; i++) b16[i] = tkm_f32_to_bf16_bits(h[i]);
        } else {
            for (int i = 0; i < n; i++) h16[i] = __float2half(h[i]);
        }
        CUDA_CHECK(cudaMalloc(d_h, (size_t)n * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(*d_h, h16, (size_t)n * sizeof(__half), cudaMemcpyHostToDevice));
        free(h16);
    }
    free(h);
    if (sgd) {
        sgd_host_ensure_cap(sgd, sgd->count + 1);
        int idx = sgd->count++;
        sgd->master[idx] = d_f ? *d_f : NULL;
        sgd->fp16_w[idx] = d_h ? *d_h : NULL;
        sgd->size[idx]   = n;
        sgd->offset[idx + 1] = sgd->offset[idx] + (int64_t)n;
    }
}


static int is_node_resource_active(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    if (!n->dead) return 1;
    for (int i = 1; i < g->num_nodes; i++) {
        const TkmNode *m = &g->nodes[i];
        if (m->dead || (m->op != OP_MUL && m->op != OP_USER_FLUID) || (m->left_len == 0 && m->right_len == 0)) continue;
        for (int k = 0; k < m->left_len; k++)  if (m->left_nodes[k] == nid) return 1;
        for (int k = 0; k < m->right_len; k++) if (m->right_nodes[k] == nid) return 1;
    }
    return 0;
}

/* Audit parameter synchronization must follow the allocator, including
   dead nodes that are still referenced by a fused left/right chain. */
extern "C" int tkm_audit_node_resource_active(const TkmGraph *g, int nid) {
    return g && nid >= 0 && nid < g->num_nodes && is_node_resource_active(g, nid);
}

static int is_node_ckpt_save_shared(const TkmGraph *g, int training_enabled, int nid) {
    if (!training_enabled || nid < 1 || nid >= g->num_nodes) return 0;
    const TkmNode *n = &g->nodes[nid];
    if (n->dead || n->ckpt_id <= 0 || n->ckpt_id > g->num_ckpt_blocks) return 0;
    if (n->plasma_grp >= 0) {
        int out_nid = g->groups[n->plasma_grp].out_node_id;
        return (out_nid >= 0 && out_nid < g->num_nodes && g->nodes[out_nid].ckpt_recompute) ? 1 : 0;
    }
    return n->ckpt_recompute ? 1 : 0;
}

static size_t compute_node_ckpt_save_bytes(const TkmGraph *g, int nid) {
    const TkmNode *n = &g->nodes[nid];
    int rows = g->batch_size * n->H * n->W;
    int C = n->C;
    if (C <= 0 || rows <= 0) return 0;
    size_t total = 0;
    if (n->op == OP_MIXPOOL) {
        size_t msz = (size_t)rows * (size_t)(C / 2) * sizeof(uint16_t);
        total += (msz + 255u) & ~(size_t)255u;
    } else if (n->op == OP_GQA_ATTN) {
        size_t lsz = (size_t)rows * (size_t)n->q_heads * sizeof(float);
        total += (lsz + 255u) & ~(size_t)255u;
    } else if (n->op == OP_GROUPNORM) {
        int G = (n->norm_groups > 0) ? n->norm_groups : 32;
        size_t ssz = 2u * (size_t)g->batch_size * (size_t)G * sizeof(float);
        total += (ssz + 255u) & ~(size_t)255u;
    } else if (n->op == OP_ADALN) {
        size_t ssz = 2u * (size_t)rows * sizeof(float);
        total += (ssz + 255u) & ~(size_t)255u;
    } else if (n->op == OP_FC && n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS) {
        size_t xsz = (size_t)rows * (size_t)C * sizeof(__half);
        total += (xsz + 255u) & ~(size_t)255u;
    }
    const TkmOpSpec *spec = tkm_find_spec_for_node(g, n);
    if (spec) {
        uint32_t f = spec->res_flags;
        if ((f & RES_SAVE_ISTD) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
            size_t istd_elems = (size_t)rows;
            if (n->op == OP_QKNORM) {
                int hd = n->head_dim > 0 ? n->head_dim : 64;
                int nh = (n->q_c > 0 ? (n->q_c + n->k_c) : C) / hd;
                if (nh < 1) nh = 1;
                istd_elems *= (size_t)nh;
            }
            size_t isz = istd_elems * sizeof(float);
            total += (isz + 255u) & ~(size_t)255u;
        }
        if ((f & RES_SAVE_XHAT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
            size_t xsz = (size_t)rows * (size_t)C * sizeof(__half);
            total += (xsz + 255u) & ~(size_t)255u;
        }
        if (f & RES_SAVE_MASK) {
            size_t msz = (size_t)rows * (size_t)(C / 2) * sizeof(uint16_t);
            total += (msz + 255u) & ~(size_t)255u;
        }
    }
    return total;
}

// Two channels per lane pay off on sufficiently large query grids.
// Use the same shape test for workspace sizing and backward dispatch.
static bool spatial_delta_candidate(const TkmNode *n, bool bf16) {
    const bool cross = n->op == OP_CROSS_ATTN;
    const int width = n->head_dim;
    const int queries = n->H * n->W;
    // CrossGQA also checks the active context length at launch.
    if (cross && (!bf16 || queries < 256 || width > 64)) return false;
    if (!cross && width >= 64) return false;
    return width <= 32 || queries >= 512 || (queries >= 128 && n->q_heads >= 2);
}

static void init_node_resources(TkmRuntime *rt, SgdTensorList *sgd, int nid, size_t *ckpt_cur_off) {
    if (!is_node_resource_active(&rt->graph, nid)) return;
    const TkmNode *n = &rt->graph.nodes[nid];
    NodeGpuState *st = &rt->nstate[nid];
    int rows = rt->graph.batch_size * n->H * n->W;
    int C = n->C;
    if (C <= 0) return;

    int share_ckpt_save = (rt->d_ckpt_aux_arena && ckpt_cur_off &&
                           is_node_ckpt_save_shared(&rt->graph, rt->training_enabled, nid)) ? 1 : 0;
    st->save_aliased = (uint8_t)share_ckpt_save;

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
            alloc_and_register_param(rt, sgd, is_adamw, 1, 1, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     n->vocab_size * C, 0.02f, 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, n->vocab_size * C, 0.02f, 0.0f);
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
            st->d_W_fp8     = tst->d_W_fp8;
            st->d_W_fp8_scale = tst->d_W_fp8_scale;
            st->d_W_fp8_row_scales = tst->d_W_fp8_row_scales;
        } else if (n->quant_type == TKM_QUANT_FP8_E4M3 || n->quant_type == TKM_QUANT_FP8_E5M2) {
            st->quant_type = n->quant_type;
            st->quant_group_size = 0;
            size_t n_elems = (size_t)C * (size_t)in_c;
            int is_e5m2 = (n->quant_type == TKM_QUANT_FP8_E5M2) ? 1 : 0;
            CUDA_CHECK(cudaMalloc(&st->d_W_fp8, n_elems * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&st->d_W_fp8_scale, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&st->d_W_fp8_row_scales, (size_t)C * sizeof(float)));
            int init_blks = (int)((n_elems + 255) / 256);
            if (init_blks < 1) init_blks = 1;
            k_fp8_init_default<<<init_blks, 256>>>(
                st->d_W_fp8, st->d_W_fp8_scale, st->d_W_fp8_row_scales,
                in_c, C, is_e5m2, sqrtf(2.0f / (float)in_c));
            CUDA_CHECK(cudaStreamSynchronize(0));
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
            alloc_and_register_param(rt, sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     in_c * C, sqrtf(2.0f / (float)in_c), 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, in_c * C,
                                  sqrtf(2.0f / (float)in_c), 0.0f);
        }

        if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE) {
            st->bias_elems = C;
            if (train_base) {
                alloc_and_register_param(rt, sgd, is_adamw, 0, 1,
                    &st->d_bias, &st->d_bias_h, &st->d_vbias, &st->d_v2bias, &st->d_dbias,
                    C, 0.0f, 0.0f);
            } else {
                alloc_inference_param(rt, base_sgd, &st->d_bias, &st->d_bias_h, C, 0.0f, 0.0f);
                if (rt->training_enabled) {
                    CUDA_CHECK(cudaMalloc(&st->d_dbias, (size_t)C * sizeof(float)));
                    CUDA_CHECK(cudaMemset(st->d_dbias, 0, (size_t)C * sizeof(float)));
                }
            }
            if (n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS && rt->training_enabled) {
                size_t xsz = (size_t)rows * (size_t)C * sizeof(__half);
                if (share_ckpt_save) {
                    st->d_save_xhat = (__half*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
                    *ckpt_cur_off += (xsz + 255u) & ~(size_t)255u;
                } else {
                    CUDA_CHECK(cudaMalloc(&st->d_save_xhat, xsz));
                    CUDA_CHECK(cudaMemset(st->d_save_xhat, 0, xsz));
                }
            }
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
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 0,
                        &st->d_lora_A_master[s], &st->d_lora_A_h[s],
                        &st->d_lora_vA[s], &st->d_lora_v2A[s], &st->d_lora_dA[s],
                        in_c * st->lora_r, 1.0f / sqrtf((float)in_c), 0.0f);
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 0,
                        &st->d_lora_B_master[s], &st->d_lora_B_h[s],
                        &st->d_lora_vB[s], &st->d_lora_v2B[s], &st->d_lora_dB[s],
                        st->lora_r * Ns, 0.0f, 0.0f);
                } else {
                    alloc_inference_param(rt, sgd, NULL, &st->d_lora_A_h[s],
                                          in_c * st->lora_r, 1.0f / sqrtf((float)in_c), 0.0f);
                    alloc_inference_param(rt, sgd, NULL, &st->d_lora_B_h[s],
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
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, (int)(router_elems + sh_gt_elems), sqrtf(2.0f / (float)in_c), 0.0f);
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
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, (int)(router_elems + sh_gt_elems), sqrtf(2.0f / (float)in_c), 0.0f);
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
                alloc_and_register_param(rt, sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                         (int)total_fp16, sqrtf(2.0f / (float)in_c), 0.0f);
            } else {
                alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, (int)total_fp16, sqrtf(2.0f / (float)in_c), 0.0f);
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
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 0,
                                             &st->d_lora_A_master[s], &st->d_lora_A_h[s],
                                             &st->d_lora_vA[s], &st->d_lora_v2A[s], &st->d_lora_dA[s],
                                             Ks * st->lora_r, init_a, 0.0f);
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 0,
                                             &st->d_lora_B_master[s], &st->d_lora_B_h[s],
                                             &st->d_lora_vB[s], &st->d_lora_v2B[s], &st->d_lora_dB[s],
                                             st->lora_r * Ns, 0.0f, 0.0f);
                } else {
                    alloc_inference_param(rt, sgd, NULL, &st->d_lora_A_h[s], Ks * st->lora_r, init_a, 0.0f);
                    alloc_inference_param(rt, sgd, NULL, &st->d_lora_B_h[s], st->lora_r * Ns, 0.0f, 0.0f);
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
            alloc_and_register_param(rt, sgd, is_adamw, 1, 1, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     st->in_dim * C, 0.02f, 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, st->in_dim * C, 0.02f, 0.0f);
        }
    } else if (n->op == OP_CONV) {
        int in_c = rt->graph.nodes[n->in0].C;
        int kh = n->k > 0 ? n->k : 3;
        st->in_dim = kh * kh * in_c; st->out_dim = C;
        if (train_base) {
            alloc_and_register_param(rt, sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     st->in_dim * C, sqrtf(2.0f / (float)st->in_dim), 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, st->in_dim * C,
                                  sqrtf(2.0f / (float)st->in_dim), 0.0f);
        }
    } else if (n->op == OP_CONV1D) {
        int in_c = rt->graph.nodes[n->in0].C;
        int kw = n->k > 0 ? n->k : 3;
        int groups = n->conv_groups > 0 ? n->conv_groups : 1;
        st->in_dim = kw * (in_c / groups);
        st->out_dim = C;
        if (train_base) {
            alloc_and_register_param(rt, sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     st->in_dim * C, sqrtf(2.0f / (float)st->in_dim), 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, st->in_dim * C,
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
            alloc_and_register_param(rt, sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                     wn, sqrtf(2.0f / (float)C), 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, wn, sqrtf(2.0f / (float)C), 0.0f);
        }
        if (!n->no_bias) {
            int bn = Q_dim + 2 * KV_dim + C;
            st->bias_elems = bn;
            if (train_base) {
                alloc_and_register_param(rt, sgd, is_adamw, 0, 1, &st->d_bias, NULL, &st->d_vbias, &st->d_v2bias, &st->d_dbias,
                                         bn, 0.0f, 0.0f);
            } else {
                alloc_inference_param(rt, base_sgd, &st->d_bias, NULL, bn, 0.0f, 0.0f);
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
            size_t bytes = (size_t)max_q * qh * sizeof(float);
            if (spatial_delta_candidate(n, rt->compute_dtype == TKM_DTYPE_BF16) && bytes > rt->attn_delta_bytes)
                rt->attn_delta_bytes = bytes;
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
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, C * (2 * H), sqrtf(1.0f / (float)C), 0.0f);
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
            alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, C * (2 * H), sqrtf(1.0f / (float)C), 0.0f);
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
                alloc_and_register_param(rt, sgd, is_adamw, 1, 0, &st->d_W_master, &st->d_W_h, &st->d_vW, &st->d_v2W, &st->d_dW,
                                         wn, sqrtf(2.0f / (float)C), 0.0f);
            } else {
                alloc_inference_param(rt, base_sgd, NULL, &st->d_W_h, wn, sqrtf(2.0f / (float)C), 0.0f);
            }
        }
        if (train_base) {
            alloc_and_register_param(rt, sgd, is_adamw, 0, 1, &st->d_bias, NULL, &st->d_vbias, &st->d_v2bias, &st->d_dbias,
                                     bn, 0.0f, 0.0f);
        } else {
            alloc_inference_param(rt, base_sgd, &st->d_bias, NULL, bn, 0.0f, 0.0f);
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
        /* v14.0.0: Optional per-head learnable weights for GatedDeltaNet decay/beta hooks */
        if (TKM_HAS_HOOK(n->ssm_decay_spec_id)) {
            const TkmOpSpec *sp = tkm_find_spec_by_id(&rt->graph, n->ssm_decay_spec_id);
            if (sp && (sp->res_flags & RES_PARAM_WEIGHT)) {
                st->hook_w_len = H;
                if (train_base) {
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 1,
                        &st->d_hook_w, NULL, &st->d_vhook_w, &st->d_v2hook_w, &st->d_dhook_w,
                        H, 0.0f, sp->default_fval);
                } else {
                    alloc_inference_param(rt, base_sgd, &st->d_hook_w, NULL, H, 0.0f, sp->default_fval);
                }
            }
        }
        if (TKM_HAS_HOOK(n->ssm_beta_spec_id)) {
            const TkmOpSpec *sp = tkm_find_spec_by_id(&rt->graph, n->ssm_beta_spec_id);
            if (sp && (sp->res_flags & RES_PARAM_WEIGHT)) {
                st->hook_w2_len = H;
                if (train_base) {
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 1,
                        &st->d_hook_w2, NULL, &st->d_vhook_w2, &st->d_v2hook_w2, &st->d_dhook_w2,
                        H, 0.0f, sp->default_fval);
                } else {
                    alloc_inference_param(rt, base_sgd, &st->d_hook_w2, NULL, H, 0.0f, sp->default_fval);
                }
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
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 0,
                                             &st->d_lora_A_master[s], &st->d_lora_A_h[s],
                                             &st->d_lora_vA[s], &st->d_lora_v2A[s], &st->d_lora_dA[s],
                                             Ks * st->lora_r, 1.0f / sqrtf((float)Ks), 0.0f);
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 0,
                                             &st->d_lora_B_master[s], &st->d_lora_B_h[s],
                                             &st->d_lora_vB[s], &st->d_lora_v2B[s], &st->d_lora_dB[s],
                                             st->lora_r * Ns, 0.0f, 0.0f);
                } else {
                    alloc_inference_param(rt, sgd, NULL, &st->d_lora_A_h[s], Ks * st->lora_r, 1.0f / sqrtf((float)Ks), 0.0f);
                    alloc_inference_param(rt, sgd, NULL, &st->d_lora_B_h[s], st->lora_r * Ns, 0.0f, 0.0f);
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
        /* v14.2.0: Pre-allocate Chunk-wise WY workspace (CUDA Graph safe) for T >= 32, D <= 128 without custom state_update= */
        if (n->W >= 32 && D > 0 && D <= 128 && !TKM_HAS_HOOK(n->ssm_state_spec_id)) {
            size_t wy_bytes = tkm_gdn_wy_workspace_bytes(rt->graph.batch_size, n->W, H, D, rt->training_enabled);
            CUDA_CHECK(cudaMalloc(&st->d_gdn_wy_ws, wy_bytes));
            CUDA_CHECK(cudaMemset(st->d_gdn_wy_ws, 0, wy_bytes));
        }
    } else if (n->op == OP_MIXPOOL) {
        size_t msz = (size_t)rows * (C / 2) * sizeof(uint16_t);
        if (share_ckpt_save) {
            st->d_save_mask = (uint16_t*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (msz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_mask, msz));
            CUDA_CHECK(cudaMemset(st->d_save_mask, 0, msz));
        }
    } else if (n->op == OP_GQA_ATTN) {
        size_t lsz = (size_t)rows * n->q_heads * sizeof(float);
        // dQ and dKV run consecutively on rt->stream. A single row
        // workspace covers every eligible attention node, including replay.
        const bool hook = st->jit_hook_bwd && st->jit_hook_bwd2;
        const bool reuse_delta = hook ? !st->jit_attn_legacy
                                      : spatial_delta_candidate(n, rt->compute_dtype == TKM_DTYPE_BF16);
        if (rt->training_enabled && reuse_delta && lsz > rt->attn_delta_bytes)
            rt->attn_delta_bytes = lsz;
        if (share_ckpt_save) {
            st->d_save_istd = (float*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (lsz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_istd, lsz));
            CUDA_CHECK(cudaMemset(st->d_save_istd, 0, lsz));
        }
        /* v14.0.0: Optional per-head learnable weights for GQA score (d_hook_w) and attn_norm (d_hook_w2) */
        int qh = n->q_heads > 0 ? n->q_heads : 1;
        if (TKM_HAS_HOOK(n->attn_score_spec_id)) {
            const TkmOpSpec *sp = tkm_find_spec_by_id(&rt->graph, n->attn_score_spec_id);
            if (sp && (sp->res_flags & RES_PARAM_WEIGHT)) {
                st->hook_w_len = qh;
                if (train_base) {
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 1,
                        &st->d_hook_w, NULL, &st->d_vhook_w, &st->d_v2hook_w, &st->d_dhook_w,
                        qh, 0.0f, sp->default_fval);
                } else {
                    alloc_inference_param(rt, base_sgd, &st->d_hook_w, NULL, qh, 0.0f, sp->default_fval);
                }
            }
        }
        if (TKM_HAS_HOOK(n->attn_norm_spec_id)) {
            const TkmOpSpec *sp = tkm_find_spec_by_id(&rt->graph, n->attn_norm_spec_id);
            if (sp && (sp->res_flags & RES_PARAM_WEIGHT)) {
                st->hook_w2_len = qh;
                if (train_base) {
                    alloc_and_register_param(rt, sgd, is_adamw, 0, 1,
                        &st->d_hook_w2, NULL, &st->d_vhook_w2, &st->d_v2hook_w2, &st->d_dhook_w2,
                        qh, 0.0f, sp->default_fval);
                } else {
                    alloc_inference_param(rt, base_sgd, &st->d_hook_w2, NULL, qh, 0.0f, sp->default_fval);
                }
            }
        }
    } else if (n->op == OP_GROUPNORM) {
        int G = (n->norm_groups > 0) ? n->norm_groups : 32;
        size_t ssz = 2u * (size_t)rt->graph.batch_size * (size_t)G * sizeof(float);
        if (share_ckpt_save) {
            st->d_save_istd = (float*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (ssz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_istd, ssz));
            CUDA_CHECK(cudaMemset(st->d_save_istd, 0, ssz));
        }
    } else if (n->op == OP_ADALN) {
        size_t ssz = 2u * (size_t)rows * sizeof(float);
        if (share_ckpt_save) {
            st->d_save_istd = (float*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (ssz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_istd, ssz));
            CUDA_CHECK(cudaMemset(st->d_save_istd, 0, ssz));
        }
    }

    const TkmOpSpec *spec = tkm_find_spec_for_node(&rt->graph, n);
    if (!spec) return;
    uint32_t f = spec->res_flags;
    if ((f & RES_PARAM_BIAS) && !n->no_bias && (n->op != OP_QKNORM || n->q_c > 0)) {
        if (train_base)
            alloc_and_register_param(rt, sgd, is_adamw, 0, 1, &st->d_bias, NULL, &st->d_vbias, &st->d_v2bias, &st->d_dbias, C, 0.0f, 0.0f);
        else {
            alloc_inference_param(rt, base_sgd, &st->d_bias, NULL, C, 0.0f, 0.0f);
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
            alloc_and_register_param(rt, sgd, is_adamw, 0, 1, &st->d_w_vec, NULL, &st->d_vw_vec, &st->d_v2w_vec, &st->d_dw_vec, C, 0.0f, init_w);
        else {
            alloc_inference_param(rt, base_sgd, &st->d_w_vec, NULL, C, 0.0f, init_w);
            if (rt->training_enabled) {
                CUDA_CHECK(cudaMalloc(&st->d_dw_vec, (size_t)C * sizeof(float)));
                CUDA_CHECK(cudaMemset(st->d_dw_vec, 0, (size_t)C * sizeof(float)));
            }
        }
    }
    if (f & RES_PARAM_BETA) {
        if (train_base)
            alloc_and_register_param(rt, sgd, is_adamw, 0, 1, &st->d_beta, NULL, &st->d_vbeta, &st->d_v2beta, &st->d_dbeta, C, 0.0f, 0.0f);
        else {
            alloc_inference_param(rt, base_sgd, &st->d_beta, NULL, C, 0.0f, 0.0f);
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
        size_t isz = istd_elems * sizeof(float);
        if (share_ckpt_save) {
            st->d_save_istd = (float*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (isz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_istd, isz));
            CUDA_CHECK(cudaMemset(st->d_save_istd, 0, isz));
        }
    }
    if ((f & RES_SAVE_XHAT) && (n->op != OP_QKNORM || n->q_c == 0 || n->has_qknorm)) {
        size_t xsz = (size_t)rows * C * sizeof(__half);
        if (share_ckpt_save) {
            st->d_save_xhat = (__half*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (xsz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_xhat, xsz));
            CUDA_CHECK(cudaMemset(st->d_save_xhat, 0, xsz));
        }
    }
    if (f & RES_SAVE_MASK) {
        size_t msz = (size_t)rows * (C / 2) * sizeof(uint16_t);
        if (share_ckpt_save) {
            st->d_save_mask = (uint16_t*)(rt->d_ckpt_aux_arena + *ckpt_cur_off);
            *ckpt_cur_off += (msz + 255u) & ~(size_t)255u;
        } else {
            CUDA_CHECK(cudaMalloc(&st->d_save_mask, msz));
            CUDA_CHECK(cudaMemset(st->d_save_mask, 0, msz));
        }
    }
}

static TkmRuntime *tkm_runtime_ignite_mode_dev(const TkmGraph *g_in, const char *cuda_src, int training_enabled, int strict_ieee, int device_id) {
    if (!g_in || g_in->num_nodes <= 0 || !g_in->nodes || !cuda_src) return NULL;
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) return NULL;
    if (device_id < 0 || device_id >= dev_cnt) device_id = 0;
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaFree(0);
    TkmRuntime *rt = (TkmRuntime*)calloc(1, sizeof(TkmRuntime));
    if (!rt || !tkm_graph_clone(&rt->graph, g_in)) {
        free(rt);
        return NULL;
    }
    tkm_plan_memory_ex(&rt->graph, training_enabled);
    const TkmGraph *g = &rt->graph;
    size_t n_nodes_alloc  = (size_t)(g->num_nodes > 0 ? g->num_nodes : 1);
    size_t n_groups_alloc = (size_t)(g->num_groups > 0 ? g->num_groups : 1);
    rt->nstate             = (NodeGpuState*)calloc(n_nodes_alloc, sizeof(NodeGpuState));
    rt->fwd_funcs          = (CUfunction*)calloc(n_groups_alloc, sizeof(CUfunction));
    rt->bwd_funcs          = (CUfunction*)calloc(n_groups_alloc, sizeof(CUfunction));
    rt->h_exec_grp_scratch = (uint8_t*)calloc(n_groups_alloc, sizeof(uint8_t));
    rt->compute_dtype      = g->compute_dtype;
    rt->act_cuda_type      = (g->compute_dtype == TKM_DTYPE_BF16) ? CUDA_R_16BF : CUDA_R_16F;
    rt->device_id          = device_id;
    {
        int maj = 8, min = 0, sm_cnt = 32;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_id);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device_id);
        if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, device_id) != cudaSuccess || sm_cnt < 1) {
            sm_cnt = 32;
        }
        rt->sm_arch = maj * 10 + min;
        rt->sm_count = sm_cnt;
        rt->cublas_ws_bytes = (rt->sm_arch >= 90) ? (32u * 1024u * 1024u) : (8u * 1024u * 1024u);
    }
    rt->training_enabled = training_enabled;
    rt->strict_ieee = strict_ieee;
    rt->last_lr = -1.0f;

    if (rt->compute_dtype == TKM_DTYPE_BF16) {
        if (rt->sm_arch < 80) {
            fprintf(stderr, "[TKM GPU Error] BF16 requires sm_80+ GPU (detected sm_%d on device %d).\n",
                    rt->sm_arch, device_id);
            free(rt->h_exec_grp_scratch);
            free(rt->bwd_funcs);
            free(rt->fwd_funcs);
            free(rt->nstate);
            tkm_graph_free(&rt->graph);
            free(rt);
            return NULL;
        }
        for (int i = 1; i < g->num_nodes; i++) {
            const TkmNode *n = &g->nodes[i];
            if (n->dead) continue;
            if (n->quant_type == TKM_QUANT_W4A16 || n->quant_type == TKM_QUANT_W8A16 || n->op == OP_MOE_FFN) {
                fprintf(stderr, "[TKM GPU Error] BF16 runtime does not yet support W4A16/W8A16 or MoE_FFN (node %d).\n", i);
                free(rt->h_exec_grp_scratch);
                free(rt->bwd_funcs);
                free(rt->fwd_funcs);
                free(rt->nstate);
                tkm_graph_free(&rt->graph);
                free(rt);
                return NULL;
            }
        }
    }

    CUDA_CHECK(cudaStreamCreateWithFlags(&rt->stream, cudaStreamNonBlocking));
    CUBLAS_CHECK(cublasCreate(&rt->cublas));
    CUBLAS_CHECK(cublasSetStream(rt->cublas, rt->stream));
    CUBLAS_CHECK(cublasSetPointerMode(rt->cublas, CUBLAS_POINTER_MODE_DEVICE));
    (void)cublasLtCreate(&rt->cublas_lt);
    CUDA_CHECK(cudaMalloc(&rt->d_cublas_ws, rt->cublas_ws_bytes));
    CUDA_CHECK(cudaMemset(rt->d_cublas_ws, 0, rt->cublas_ws_bytes));
    CUBLAS_CHECK(cublasSetWorkspace(rt->cublas, rt->d_cublas_ws, rt->cublas_ws_bytes));

    if (!tkm_gpu_compile_nvrtc_module_ex2(strict_ieee, rt->compute_dtype, !training_enabled,
                                          cuda_src, "tkm_jit_kernels.cu", &rt->nvrtc_mod)) {
        cudaFree(rt->d_cublas_ws);
        if (rt->cublas_lt) cublasLtDestroy(rt->cublas_lt);
        cublasDestroy(rt->cublas);
        cudaStreamDestroy(rt->stream);
        free(rt->h_exec_grp_scratch);
        free(rt->bwd_funcs);
        free(rt->fwd_funcs);
        free(rt->nstate);
        tkm_graph_free(&rt->graph);
        free(rt);
        return NULL;
    }

    for (int i = 0; i < g->num_groups; i++) {
        CU_CHECK(cuModuleGetFunction(&rt->fwd_funcs[i], rt->nvrtc_mod, g->groups[i].fwd_sig.func_name));
        if (training_enabled) {
            CU_CHECK(cuModuleGetFunction(&rt->bwd_funcs[i], rt->nvrtc_mod, g->groups[i].bwd_sig.func_name));
        }
    }
    bool probed_mma64[2] = {};
    /* v14.0.0: Bind Programmable Attention & GatedDeltaNet JIT Hook kernels */
    for (int i = 0; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->op == OP_GQA_ATTN &&
            (TKM_HAS_HOOK(n->attn_score_spec_id) || TKM_HAS_HOOK(n->attn_mask_spec_id) || TKM_HAS_HOOK(n->attn_norm_spec_id))) {
            char fname[64];
            // Callers can pass CUDA source emitted by an older library. Bind
            // every hook in this node to the same launch ABI. A missing v2
            // symbol is the only reason to try the old entry points.
            snprintf(fname, sizeof(fname), "tkm_jit_attn_fwd_n%d_v2", i);
            CUresult found = cuModuleGetFunction(&rt->nstate[i].jit_hook_fwd, rt->nvrtc_mod, fname);
            if (found == CUDA_ERROR_NOT_FOUND) {
                rt->nstate[i].jit_attn_legacy = true;
                snprintf(fname, sizeof(fname), "tkm_jit_attn_fwd_n%d", i);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_fwd, rt->nvrtc_mod, fname));
            } else {
                CU_CHECK(found);
            }
            if (training_enabled) {
                const char *suffix = rt->nstate[i].jit_attn_legacy ? "" : "_v2";
                snprintf(fname, sizeof(fname), "tkm_jit_attn_bwd_dq_n%d%s", i, suffix);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_bwd, rt->nvrtc_mod, fname));
                snprintf(fname, sizeof(fname), "tkm_jit_attn_bwd_dkv_n%d%s", i, suffix);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_bwd2, rt->nvrtc_mod, fname));
            }
        } else if (n->op == OP_GQA_ATTN && rt->sm_arch >= 80 &&
                   (n->head_dim == 64 || n->head_dim == 128)) {
            // The device and dtype are fixed before this walk. Do not query
            // unused specializations or opt into backward SMEM for inference.
            int slot = n->head_dim == 128;
            if (!probed_mma64[slot]) {
                rt->mma64[slot] = tkm_mma64_caps(n->head_dim,
                    rt->compute_dtype == TKM_DTYPE_BF16, training_enabled != 0);
                probed_mma64[slot] = true;
            }
        } else if (n->op == OP_GATED_DELTANET &&
                   (TKM_HAS_HOOK(n->ssm_decay_spec_id) || TKM_HAS_HOOK(n->ssm_beta_spec_id) || TKM_HAS_HOOK(n->ssm_state_spec_id))) {
            char fname[64];
            snprintf(fname, sizeof(fname), "tkm_jit_gdn_fwd_n%d", i);
            CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_fwd, rt->nvrtc_mod, fname));
            if (training_enabled) {
                snprintf(fname, sizeof(fname), "tkm_jit_gdn_bwd_n%d", i);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_bwd, rt->nvrtc_mod, fname));
            }
            if (!TKM_HAS_HOOK(n->ssm_state_spec_id)) {
                snprintf(fname, sizeof(fname), "tkm_jit_gdn_gate_fwd_n%d", i);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_gdn_gate_fwd, rt->nvrtc_mod, fname));
                if (training_enabled) {
                    snprintf(fname, sizeof(fname), "tkm_jit_gdn_gate_bwd_n%d", i);
                    CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_gdn_gate_bwd, rt->nvrtc_mod, fname));
                }
            }
        }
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
            if (cn->quant_type == TKM_QUANT_W4A16 || cn->quant_type == TKM_QUANT_W8A16 ||
                cn->quant_type == TKM_QUANT_FP8_E4M3 || cn->quant_type == TKM_QUANT_FP8_E5M2) {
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
                if (cn->quant_type == TKM_QUANT_FP8_E4M3 || cn->quant_type == TKM_QUANT_FP8_E5M2) {
                    size_t act_ws = (size_t)g->batch_size * cn->H * cn->W * (size_t)in0->C;
                    if (act_ws > rt->fp8_act_ws_elems) rt->fp8_act_ws_elems = act_ws;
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
    if (rt->fp8_act_ws_elems > 0) {
        CUDA_CHECK(cudaMalloc(&rt->d_fp8_act_ws, rt->fp8_act_ws_elems * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(rt->d_fp8_act_ws, 0, rt->fp8_act_ws_elems * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&rt->d_fp8_act_scale, 2 * sizeof(float)));
        float init_sc[2] = { 1.0f, 0.0f };
        CUDA_CHECK(cudaMemcpy(rt->d_fp8_act_scale, init_sc, 2 * sizeof(float), cudaMemcpyHostToDevice));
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
    {
        float init_sched_lr = tkm_compute_scheduled_lr(
            init_lr, 0u, (int)g->opt.lr_sched, g->opt.warmup_steps, g->opt.total_steps, g->opt.min_lr_ratio);
        CUDA_CHECK(cudaMalloc(&rt->d_lr,      sizeof(float))); CUDA_CHECK(cudaMemcpy(rt->d_lr,      &init_sched_lr, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&rt->d_base_lr, sizeof(float))); CUDA_CHECK(cudaMemcpy(rt->d_base_lr, &init_lr,       sizeof(float), cudaMemcpyHostToDevice));
    }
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

    for (int i = 0; i < g->num_nodes; i++) {
        if (rt->graph.nodes[i].C == 0 && rt->graph.nodes[i].in0 >= 0) {
            int p_id = rt->graph.nodes[i].in0;
            rt->graph.nodes[i].H = rt->graph.nodes[p_id].H;
            rt->graph.nodes[i].W = rt->graph.nodes[p_id].W;
            rt->graph.nodes[i].C = (rt->graph.nodes[p_id].c_out > 0) ? rt->graph.nodes[p_id].c_out : rt->graph.nodes[p_id].C;
        }
    }
    size_t *ckpt_blk_offsets = NULL;
    if (training_enabled && rt->graph.num_ckpt_blocks > 0) {
        ckpt_blk_offsets = (size_t*)calloc((size_t)(rt->graph.num_ckpt_blocks + 1), sizeof(size_t));
        size_t max_aux = 0;
        for (int i = 1; i < rt->graph.num_nodes; i++) {
            int cid = rt->graph.nodes[i].ckpt_id;
            if (cid > 0 && cid <= rt->graph.num_ckpt_blocks &&
                is_node_ckpt_save_shared(&rt->graph, training_enabled, i)) {
                ckpt_blk_offsets[cid] += compute_node_ckpt_save_bytes(&rt->graph, i);
                if (ckpt_blk_offsets[cid] > max_aux) max_aux = ckpt_blk_offsets[cid];
            }
        }
        if (max_aux > 0) {
            rt->ckpt_aux_arena_bytes = max_aux;
            CUDA_CHECK(cudaMalloc(&rt->d_ckpt_aux_arena, max_aux));
            CUDA_CHECK(cudaMemset(rt->d_ckpt_aux_arena, 0, max_aux));
        }
        memset(ckpt_blk_offsets, 0, (size_t)(rt->graph.num_ckpt_blocks + 1) * sizeof(size_t));
    }

    memset(&rt->h_sgd, 0, sizeof(SgdTensorList));
    sgd_host_ensure_cap(&rt->h_sgd, 256);
    for (int i = 0; i < g->num_nodes; i++) {
        int cid = rt->graph.nodes[i].ckpt_id;
        size_t *off_ptr = (ckpt_blk_offsets && cid > 0 && cid <= rt->graph.num_ckpt_blocks)
                          ? &ckpt_blk_offsets[cid] : NULL;
        init_node_resources(rt, &rt->h_sgd, i, off_ptr);
    }
    free(ckpt_blk_offsets);
    if (rt->attn_delta_bytes)
        CUDA_CHECK(cudaMalloc(&rt->attn_delta, rt->attn_delta_bytes));
    rt->total_sgd_elems = (rt->h_sgd.count > 0) ? rt->h_sgd.offset[rt->h_sgd.count] : 0;
    upload_sgd_tensor_list(rt);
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

    printf("  [TKM GPU Engine] Ignited %d NVRTC Kernels (%s, dev=%d, sm_%d) | %d Learnable Tensors (%lld params) | %.2f MB Arena\n",
           g->num_groups * 2,
           (rt->compute_dtype == TKM_DTYPE_BF16) ? "BF16" : "FP16",
           rt->device_id, rt->sm_arch,
           rt->h_sgd.count, (long long)rt->total_sgd_elems, g->total_arena_bytes / (1024.0 * 1024.0));
    return rt;
}

static TkmRuntime *tkm_runtime_ignite_mode(const TkmGraph *g_in, const char *cuda_src, int training_enabled, int strict_ieee) {
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    return tkm_runtime_ignite_mode_dev(g_in, cuda_src, training_enabled, strict_ieee, cur_dev);
}

extern "C" TkmRuntime *tkm_runtime_ignite_on_device(const TkmGraph *g, const char *cuda_src, int device_id, int training_enabled) {
    return tkm_runtime_ignite_mode_dev(g, cuda_src, training_enabled, 0, device_id);
}

extern "C" TkmDType tkm_runtime_get_dtype(const TkmRuntime *rt) {
    return rt ? rt->compute_dtype : TKM_DTYPE_FP16;
}

extern "C" int tkm_runtime_has_native_fp8_tc(const TkmRuntime *rt) {
    return (rt && rt->cublas_lt && rt->sm_arch >= 89) ? 1 : 0;
}

extern "C" int tkm_runtime_get_device(const TkmRuntime *rt) {
    return rt ? rt->device_id : 0;
}

extern "C" char *tkm_runtime_export_arena_json(const TkmRuntime *rt) {
    if (!rt) return NULL;
    return tkm_graph_export_arena_json(&rt->graph, rt->training_enabled);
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

void *tkm_gpu_resolve_arg_ptr(TkmRuntime *rt, const TkmKernelArg *a) {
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
        ptrs[i]  = tkm_gpu_resolve_arg_ptr(rt, &sig->args[i]);
        kargs[i] = (void*)&ptrs[i];
    }
    CU_CHECK(cuLaunchKernel(fn, sig->grid_x, 1, 1, sig->block_x, 1, 1, 0, (CUstream)rt->stream, kargs, NULL));
}

static __global__ void k_fc_epilogue_fwd_h(
    __half * __restrict__ Y,
    const float * __restrict__ bias,
    __half * __restrict__ aux_z,
    int rows, int N_out, int epi_kind, int is_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * N_out;
    if (idx >= total) return;
    int col = idx % N_out;
    float v = is_bf16 ? __bfloat162float(((const __nv_bfloat16*)Y)[idx]) : __half2float(Y[idx]);
    if (bias) v += bias[col];
    if (aux_z) {
        if (is_bf16) ((__nv_bfloat16*)aux_z)[idx] = __float2bfloat16(v);
        else         aux_z[idx] = __float2half(v);
    }
    if (epi_kind == TKM_EPILOGUE_RELU_BIAS) {
        v = (v > 0.0f) ? v : 0.0f;
    } else if (epi_kind == TKM_EPILOGUE_GELU_BIAS) {
        v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
    if (is_bf16) ((__nv_bfloat16*)Y)[idx] = __float2bfloat16(v);
    else         Y[idx] = __float2half(v);
}

static __global__ void k_fc_drelu_inplace_h(
    __half * __restrict__ dY,
    const __half * __restrict__ Y,
    int total, int is_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float yv = is_bf16 ? __bfloat162float(((const __nv_bfloat16*)Y)[idx]) : __half2float(Y[idx]);
    if (yv <= 0.0f) {
        if (is_bf16) ((__nv_bfloat16*)dY)[idx] = __float2bfloat16(0.0f);
        else         dY[idx] = __float2half(0.0f);
    }
}

static __global__ void k_fc_dgelu_inplace_h(
    __half * __restrict__ dY,
    const __half * __restrict__ Z,
    int total, int is_bf16
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float z  = is_bf16 ? __bfloat162float(((const __nv_bfloat16*)Z)[idx])  : __half2float(Z[idx]);
    float dy = is_bf16 ? __bfloat162float(((const __nv_bfloat16*)dY)[idx]) : __half2float(dY[idx]);
    float k  = 0.7978845608f * (z + 0.044715f * z * z * z);
    float t  = tanhf(k);
    float dg = 0.5f * (1.0f + t) + 0.5f * z * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * z * z);
    float out = dy * dg;
    if (is_bf16) ((__nv_bfloat16*)dY)[idx] = __float2bfloat16(out);
    else         dY[idx] = __float2half(out);
}

static __global__ void k_fc_bgrad_bwd_h(
    const __half * __restrict__ dY,
    float * __restrict__ dbias,
    int rows, int N_out, int accum, int is_bf16
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N_out) return;
    float s = 0.0f;
    for (int r = 0; r < rows; r++) {
        int idx = r * N_out + col;
        s += is_bf16 ? __bfloat162float(((const __nv_bfloat16*)dY)[idx]) : __half2float(dY[idx]);
    }
    if (accum) dbias[col] += s;
    else       dbias[col]  = s;
}

static int tkm_cublaslt_fc_fwd(TkmRuntime *rt, NodeGpuState *st, const TkmNode *n,
                               int rows, int K, int N_out,
                               const void *in_ptr, void *out_ptr) {
    if (!rt || !rt->cublas_lt || !st->d_bias_h || !rt->d_cublas_ws) return 0;
    if (st->lt_fwd_ready == -1 && st->lt_fwd_rows == rows) return 0;

    int want_gelu_aux = (n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS && rt->training_enabled && st->d_save_xhat) ? 1 : 0;
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    if (n->cublaslt_epilogue == TKM_EPILOGUE_RELU_BIAS) epi = CUBLASLT_EPILOGUE_RELU_BIAS;
    else if (n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS)
        epi = want_gelu_aux ? CUBLASLT_EPILOGUE_GELU_AUX_BIAS : CUBLASLT_EPILOGUE_GELU_BIAS;

    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t a_desc = NULL, b_desc = NULL, d_desc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    int ok = 0;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    {
        cublasOperation_t op_n = CUBLAS_OP_N;
        /* v14.2.1: Use HOST pointer mode (alpha=1, beta=0) — CUDA 13.3 cuBLASLt on sm_86
         * silently drops A*B under DEVICE pointer mode + EPILOGUE_BIAS for certain rows (e.g. 512, 1500).
         * HOST scalar mode is 100% CUDA-Graph-capture safe and lets cuBLASLt skip reading C when beta==0. */
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_HOST;
        cudaDataType_t bias_dt = rt->act_cuda_type;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &st->d_bias_h, sizeof(st->d_bias_h)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (want_gelu_aux) {
            int64_t aux_ld = (int64_t)N_out;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &st->d_save_xhat, sizeof(st->d_save_xhat)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
            if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        }
    }

    if (cublasLtMatrixLayoutCreate(&a_desc, rt->act_cuda_type, (uint64_t)N_out, (uint64_t)K, (int64_t)N_out) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cublasLtMatrixLayoutCreate(&b_desc, rt->act_cuda_type, (uint64_t)K, (uint64_t)rows, (int64_t)K) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cublasLtMatrixLayoutCreate(&d_desc, rt->act_cuda_type, (uint64_t)N_out, (uint64_t)rows, (int64_t)N_out) != CUBLAS_STATUS_SUCCESS) goto cleanup;

    {
        size_t ws_bytes = rt->cublas_ws_bytes;
        if (st->lt_fwd_ready != 1 || st->lt_fwd_rows != rows) {
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) goto cleanup;
            (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            cublasLtMatmulHeuristicResult_t heur;
            int returned = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                rt->cublas_lt, desc, a_desc, b_desc, d_desc, d_desc, pref, 1, &heur, &returned);
            if (hs != CUBLAS_STATUS_SUCCESS || returned <= 0 || heur.state != CUBLAS_STATUS_SUCCESS) {
                st->lt_fwd_ready = -1;
                st->lt_fwd_rows  = rows;
                goto cleanup;
            }
            st->lt_fwd_algo  = heur.algo;
            st->lt_fwd_rows  = rows;
            st->lt_fwd_ready = 1;
        }

        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t ms = cublasLtMatmul(
            rt->cublas_lt, desc,
            &alpha,
            st->d_W_h, a_desc,
            in_ptr, b_desc,
            &beta,
            out_ptr, d_desc,
            out_ptr, d_desc,
            &st->lt_fwd_algo,
            rt->d_cublas_ws, ws_bytes,
            rt->stream);
        if (ms == CUBLAS_STATUS_SUCCESS) {
            ok = 1;
        } else {
            st->lt_fwd_ready = -1;
            st->lt_fwd_rows  = rows;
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

static int tkm_cublaslt_fc_bwd_dw_dbias(TkmRuntime *rt, NodeGpuState *st,
                                        int rows, int K, int N_out,
                                        const void *in_act, const void *dout) {
    if (!rt || !rt->cublas_lt || !st->d_dW || !st->d_dbias || !rt->d_cublas_ws) return 0;
    if (st->lt_bwd_ready == -1 && st->lt_bwd_rows == rows) return 0;

    cublasLtMatmulDesc_t desc = NULL;
    cublasLtMatrixLayout_t a_desc = NULL, b_desc = NULL, d_desc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    int ok = 0;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    {
        cublasOperation_t op_a = CUBLAS_OP_N;
        cublasOperation_t op_b = CUBLAS_OP_T;
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_HOST;
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BGRADA;
        cudaDataType_t bgrad_dt = CUDA_R_32F;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &st->d_dbias, sizeof(st->d_dbias)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bgrad_dt, sizeof(bgrad_dt)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    }

    if (cublasLtMatrixLayoutCreate(&a_desc, rt->act_cuda_type, (uint64_t)N_out, (uint64_t)rows, (int64_t)N_out) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cublasLtMatrixLayoutCreate(&b_desc, rt->act_cuda_type, (uint64_t)K, (uint64_t)rows, (int64_t)K) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_32F, (uint64_t)N_out, (uint64_t)K, (int64_t)N_out) != CUBLAS_STATUS_SUCCESS) goto cleanup;

    {
        size_t ws_bytes = rt->cublas_ws_bytes;
        if (st->lt_bwd_ready != 1 || st->lt_bwd_rows != rows) {
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) goto cleanup;
            (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            cublasLtMatmulHeuristicResult_t heur;
            int returned = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                rt->cublas_lt, desc, a_desc, b_desc, d_desc, d_desc, pref, 1, &heur, &returned);
            if (hs != CUBLAS_STATUS_SUCCESS || returned <= 0 || heur.state != CUBLAS_STATUS_SUCCESS) {
                st->lt_bwd_ready = -1;
                st->lt_bwd_rows  = rows;
                goto cleanup;
            }
            st->lt_bwd_algo  = heur.algo;
            st->lt_bwd_rows  = rows;
            st->lt_bwd_ready = 1;
        }

        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t ms = cublasLtMatmul(
            rt->cublas_lt, desc,
            &alpha,
            dout, a_desc,
            in_act, b_desc,
            &beta,
            st->d_dW, d_desc,
            st->d_dW, d_desc,
            &st->lt_bwd_algo,
            rt->d_cublas_ws, ws_bytes,
            rt->stream);
        if (ms == CUBLAS_STATUS_SUCCESS) {
            ok = 1;
        } else {
            st->lt_bwd_ready = -1;
            st->lt_bwd_rows  = rows;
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

static void tkm_dispatch_w4a16_gemv_row1(TkmRuntime *rt,
                                         const void *in_ptr,
                                         const uint32_t *d_q4,
                                         const __half *d_sc,
                                         const uint8_t *d_zp,
                                         void *out_ptr,
                                         const int32_t *d_active_rows,
                                         int K, int N_out, int gs) {
    int pow2_gs = (gs >= 32 && (gs & (gs - 1)) == 0);
    int k32_ok  = ((K & 31) == 0 && pow2_gs);
    if (k32_ok && K < 2048 && N_out >= 1024) {
        k_w4a16_gemv_qw_fwd_h<<<(N_out + 31) / 32, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr,
            d_active_rows, K, N_out, gs);
        return;
    }
    if (k32_ok && K >= 2048) {
        k_w4a16_gemv_w128_fwd_h<<<(N_out + 3) / 4, 128, 0, rt->stream>>>(
            (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr,
            d_active_rows, K, N_out, gs);
        return;
    }
    if (k32_ok && K < 2048) {
        k_w4a16_gemv_hw_fwd_h<<<(N_out + 15) / 16, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr,
            d_active_rows, K, N_out, gs);
    } else if (!d_active_rows) {
        dim3 g4((N_out + 7) / 8, 1);
        k_w4a16_gemv_fwd_h<<<g4, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr,
            1, K, N_out, gs);
    } else {
        k_w4a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, d_q4, d_sc, d_zp, (__half*)out_ptr,
            d_active_rows, 1, K, N_out, gs);
    }
}

void tkm_gpu_exec_fc_or_quant_lora_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
                                         int rows, const int32_t *d_active_rows,
                                         const void *in_ptr, void *out_ptr) {
    NodeGpuState *st = &rt->nstate[nid];
    int K = st->in_dim, N_out = st->out_dim;
    int epilogue_applied = 0;
    if (st->quant_type == TKM_QUANT_W4A16) {
        int gs = st->quant_group_size;
        if (rows == 1) {
            tkm_dispatch_w4a16_gemv_row1(rt, in_ptr, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                                         out_ptr, d_active_rows, K, N_out, gs);
        } else if (rows <= 8) {
            k_w4a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q4, st->d_W_qscales, st->d_W_qzeros,
                (__half*)out_ptr, d_active_rows, rows, K, N_out, gs);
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
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (st->quant_type == TKM_QUANT_W8A16) {
        int gs = st->quant_group_size;
        int w8_hw_ok = ((K & 15) == 0 && K < 2048 && gs >= 16 && (gs & (gs - 1)) == 0);
        if (rows == 1 && w8_hw_ok) {
            k_w8a16_gemv_hw_fwd_h<<<(N_out + 15) / 16, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q8, st->d_W_qscales,
                (__half*)out_ptr, d_active_rows, K, N_out, gs);
        } else if (rows == 1 && !d_active_rows) {
            dim3 g8((N_out + 7) / 8, 1);
            k_w8a16_gemv_fwd_h<<<g8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q8, st->d_W_qscales,
                (__half*)out_ptr, 1, K, N_out, gs);
        } else if (rows <= 8) {
            k_w8a16_multirow_gemv_fwd_h<<<(N_out + 7) / 8, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, st->d_W_q8, st->d_W_qscales,
                (__half*)out_ptr, d_active_rows, rows, K, N_out, gs);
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
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (st->quant_type == TKM_QUANT_FP8_E4M3 || st->quant_type == TKM_QUANT_FP8_E5M2) {
        int is_e5m2 = (st->quant_type == TKM_QUANT_FP8_E5M2) ? 1 : 0;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        if (!tkm_gpu_fp8_cublaslt_gemm(rt, st->d_W_fp8, st->d_W_fp8_scale, st->d_W_fp8_row_scales,
                                       is_e5m2, in_ptr, out_ptr, rows, K, N_out)) {
            for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
                int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
                size_t tile_elems = (size_t)K * (size_t)cur_n;
                int blks = (int)((tile_elems + 255) / 256);
                if (blks < 1) blks = 1;
                k_fp8_dequant_tile<<<blks, 256, 0, rt->stream>>>(
                    st->d_W_fp8, st->d_W_fp8_scale, st->d_W_fp8_row_scales,
                    rt->d_w4_dequant_ws, K, N_out, n0, cur_n, is_e5m2, is_bf16);
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cur_n, rows, K, rt->d_one,
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (n->op == OP_FC && n->tie_nid >= 0) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_out, rows, K, rt->d_one,
            st->d_W_h, rt->act_cuda_type, K,
            in_ptr, rt->act_cuda_type, K,
            rt->d_zero, out_ptr, rt->act_cuda_type, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE &&
               st->lora_r == 0 && tkm_cublaslt_fc_fwd(rt, st, n, rows, K, N_out, in_ptr, out_ptr)) {
        epilogue_applied = 1;
    } else {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            N_out, rows, K, rt->d_one,
            st->d_W_h, rt->act_cuda_type, N_out,
            in_ptr, rt->act_cuda_type, K,
            rt->d_zero, out_ptr, rt->act_cuda_type, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (st->lora_r > 0 && st->lora_slices > 0 && rt->d_lora_tmp_ws) {
        int r = st->lora_r;
        int col_off = 0;
        for (int s = 0; s < st->lora_slices; s++) {
            int Ns = st->lora_slice_n[s];
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, rows, K, rt->d_one,
                st->d_lora_A_h[s], rt->act_cuda_type, r,
                in_ptr, rt->act_cuda_type, K,
                rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                Ns, rows, r, st->d_lora_scale,
                st->d_lora_B_h[s], rt->act_cuda_type, Ns,
                rt->d_lora_tmp_ws, rt->act_cuda_type, r,
                rt->d_one, ((__half*)out_ptr) + col_off, rt->act_cuda_type, N_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            col_off += Ns;
        }
    }

    if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE && !epilogue_applied) {
        int total = rows * N_out;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        __half *aux_z = (n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS && rt->training_enabled) ? st->d_save_xhat : NULL;
        k_fc_epilogue_fwd_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
            (__half*)out_ptr, st->d_bias, aux_z, rows, N_out, n->cublaslt_epilogue, is_bf16);
    }
}

void tkm_gpu_exec_fc_or_quant_lora_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                      int rows, const void *in_ptr, void *out_ptr) {
    tkm_gpu_exec_fc_or_quant_lora_fwd_ex(rt, nid, n, rows, NULL, in_ptr, out_ptr);
}

static void exec_raw_quant_proj_fwd(TkmRuntime *rt, int quant_type, int gs,
                                    const uint32_t *d_q4, const int8_t *d_q8,
                                    const __half *d_sc, const uint8_t *d_zp,
                                    int rows, const int32_t *d_active_rows,
                                    int K, int N_out, const void *in_ptr, void *out_ptr) {
    if (quant_type == TKM_QUANT_W4A16) {
        if (rows == 1) {
            tkm_dispatch_w4a16_gemv_row1(rt, in_ptr, d_q4, d_sc, d_zp,
                                         out_ptr, d_active_rows, K, N_out, gs);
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
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    } else if (quant_type == TKM_QUANT_W8A16) {
        int w8_hw_ok = ((K & 15) == 0 && K < 2048 && gs >= 16 && (gs & (gs - 1)) == 0);
        if (rows == 1 && w8_hw_ok) {
            k_w8a16_gemv_hw_fwd_h<<<(N_out + 15) / 16, 256, 0, rt->stream>>>(
                (const __half*)in_ptr, d_q8, d_sc, (__half*)out_ptr, d_active_rows, K, N_out, gs);
        } else if (rows == 1 && !d_active_rows) {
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
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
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
                rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                ((const __half*)dout) + n0, rt->act_cuda_type, N_out,
                bt, din, rt->act_cuda_type, K,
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
                rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                ((const __half*)dout) + n0, rt->act_cuda_type, N_out,
                bt, din, rt->act_cuda_type, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

void tkm_gpu_exec_conv1d_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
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
            st->d_W_h, rt->act_cuda_type, N_out,
            rt->d_col_ws, rt->act_cuda_type, K,
            rt->d_zero, out_ptr, rt->act_cuda_type, N_out,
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
                dout, rt->act_cuda_type, N_out, rt->d_col_ws, rt->act_cuda_type, K,
                beta_p, st->d_dW, CUDA_R_32F, N_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (din && in0->cat != CAT_COORD) {
            int in_elems = B_run * W_in * in_c;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, N_out, rt->d_one,
                st->d_W_h, rt->act_cuda_type, N_out, dout, rt->act_cuda_type, N_out,
                rt->d_zero, rt->d_col_ws, rt->act_cuda_type, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_col2im_1d_h<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_col_ws, (__half*)din, B_run, W_in, in_c, W_out, kw, stride, pad_l);
        }
    } else {
        if (st->d_dW) {
            int dw_tot = st->in_dim * st->out_dim;
            int64_t bw_tot = (int64_t)B_run * (int64_t)W_out;
            int cta2d_thresh = rt->sm_count * 256;
            if (cta2d_thresh < 4096)  cta2d_thresh = 4096;
            if (cta2d_thresh > 20480) cta2d_thresh = 20480;
            int64_t bw_min_2d = (dw_tot <= 4096) ? 32 : 128;
            if (dw_tot > 0 && dw_tot <= 256 && bw_tot >= 128) {
                k_conv1d_grouped_bwd_dw_cta_h<<<dw_tot, 128, 0, rt->stream>>>(
                    (const __half*)in_act, (const __half*)dout, st->d_dW,
                    B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups, accum_param);
            } else if (dw_tot > 0 && dw_tot <= cta2d_thresh && bw_tot >= bw_min_2d) {
                dim3 blk2d(32, 8);
                k_conv1d_grouped_bwd_dw_2d_h<<<(dw_tot + 31) / 32, blk2d, 0, rt->stream>>>(
                    (const __half*)in_act, (const __half*)dout, st->d_dW,
                    B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups, accum_param);
            } else if (dw_tot > 0) {
                k_conv1d_grouped_bwd_dw_h<<<(dw_tot + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_act, (const __half*)dout, st->d_dW,
                    B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups, accum_param);
            }
        }
        if (din && in0->cat != CAT_COORD) {
            int dx_tot = B_run * W_in * in_c;
            k_conv1d_grouped_bwd_dx_h<<<(dx_tot + 255) / 256, 256, 0, rt->stream>>>(
                (const __half*)dout, st->d_W_h, (__half*)din,
                B_run, W_in, in_c, W_out, n->C, kw, stride, pad_l, groups);
        }
    }
}

void tkm_gpu_project_cross_kv_node(TkmRuntime *rt, int nid, const TkmNode *n,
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
        W_k, rt->act_cuda_type, KV_dim, ctx_ptr, rt->act_cuda_type, C_ctx,
        rt->d_zero, st->d_cross_k, rt->act_cuda_type, KV_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        KV_dim, kv_rows, C_ctx, rt->d_one,
        W_v, rt->act_cuda_type, KV_dim, ctx_ptr, rt->act_cuda_type, C_ctx,
        rt->d_zero, st->d_cross_v, rt->act_cuda_type, KV_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (st->d_bias) {
        const float *b_k = st->d_bias + Q_dim;
        const float *b_v = b_k + KV_dim;
        int tot = kv_rows * KV_dim;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_k, b_k, NULL, kv_rows, KV_dim, is_bf16);
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_v, b_v, NULL, kv_rows, KV_dim, is_bf16);
    }
}

void tkm_gpu_exec_cross_attn_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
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
        W_q, rt->act_cuda_type, Q_dim, in_ptr, rt->act_cuda_type, C,
        rt->d_zero, st->d_cross_q, rt->act_cuda_type, Q_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (st->d_bias) {
        int tot = q_rows * Q_dim;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_bias, d_active_q_rows, q_rows, Q_dim, is_bf16);
    }

    int kv_len_fb = rt->cross_ctx_active ? rt->cross_ctx_len : q_len_cap;
    const int32_t *d_kv_len = rt->cross_ctx_active ? rt->d_cross_ctx_len : NULL;
    if (save_for_bwd || !rt->cross_ctx_active) {
        const __half *ctx_src = rt->cross_ctx_active ? rt->d_cross_ctx_h : (const __half*)in_ptr;
        tkm_gpu_project_cross_kv_node(rt, nid, n, ctx_src, B_run, kv_len_fb);
    }

    int total_warps = q_rows * qh;
    float sc = 1.0f / sqrtf((float)hd);
    if (hd <= 128 && !is_bf16) {
        k_cross_attn_fwd_h<<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, sc, is_bf16);
    } else if (hd <= 128) {
        k_v12_spatial_attn_fwd_h<4><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, is_bf16);
    } else if (hd <= 192) {
        k_v12_spatial_attn_fwd_h<6><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, is_bf16);
    } else {
        k_v12_spatial_attn_fwd_h<16><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, is_bf16);
    }

    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        C, q_rows, Q_dim, rt->d_one,
        W_o, rt->act_cuda_type, C, st->d_cross_o, rt->act_cuda_type, Q_dim,
        rt->d_zero, out_ptr, rt->act_cuda_type, C,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (st->d_bias) {
        const float *b_o = st->d_bias + Q_dim + 2 * KV_dim;
        int tot = q_rows * C;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            (__half*)out_ptr, b_o, d_active_q_rows, q_rows, C, is_bf16);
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

    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (st->d_dbias) {
        float *db_o = st->d_dbias + Q_dim + 2 * KV_dim;
        k_reduce_bias_bwd_h<<<(C + 255) / 256, 256, 0, rt->stream>>>(
            (const __half*)dout, db_o, q_rows, C, accum_param, is_bf16);
    }
    if (st->d_dW) {
        float *dW_o = st->d_dW + (size_t)C * (size_t)Q_dim + 2u * (size_t)C_ctx * (size_t)KV_dim;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            C, Q_dim, q_rows, rt->d_one,
            dout, rt->act_cuda_type, C, st->d_cross_o, rt->act_cuda_type, Q_dim,
            beta_p, dW_o, CUDA_R_32F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        Q_dim, q_rows, C, rt->d_one,
        W_o, rt->act_cuda_type, C, dout, rt->act_cuda_type, C,
        rt->d_zero, st->d_cross_do, rt->act_cuda_type, Q_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    float sc = 1.0f / sqrtf((float)hd);
    int q_warps  = q_rows * qh;
    int kv_warps = kv_rows * kvh;
    if (hd <= 128 && !is_bf16) {
        k_cross_attn_bwd_dq_h<<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, B_run, q_len, kv_len, qh, kvh, hd, sc);
        k_cross_attn_bwd_dkv_h<<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, B_run, q_len, kv_len, qh, kvh, hd, sc);
    } else if (spatial_delta_candidate(n, is_bf16) && kv_len >= 256) {
        k_v12_spatial_attn_bwd_dq_h<2><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, rt->attn_delta);
        k_v12_spatial_attn_bwd_dkv_h<2><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, rt->attn_delta);
    } else if (hd <= 128) {
        k_v12_spatial_attn_bwd_dq_h<4><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, NULL);
        k_v12_spatial_attn_bwd_dkv_h<4><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, NULL);
    } else if (hd <= 192) {
        k_v12_spatial_attn_bwd_dq_h<6><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, NULL);
        k_v12_spatial_attn_bwd_dkv_h<6><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, NULL);
    } else {
        k_v12_spatial_attn_bwd_dq_h<16><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, NULL);
        k_v12_spatial_attn_bwd_dkv_h<16><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16, 0.0f, NULL);
    }

    if (st->d_dbias) {
        k_reduce_bias_bwd_h<<<(Q_dim  + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_dq, st->d_dbias,                     q_rows,  Q_dim,  accum_param, is_bf16);
        k_reduce_bias_bwd_h<<<(KV_dim + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_dk, st->d_dbias + Q_dim,             kv_rows, KV_dim, accum_param, is_bf16);
        k_reduce_bias_bwd_h<<<(KV_dim + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_dv, st->d_dbias + Q_dim + KV_dim,    kv_rows, KV_dim, accum_param, is_bf16);
    }
    if (st->d_dW) {
        float *dW_q = st->d_dW;
        float *dW_k = dW_q + (size_t)C * (size_t)Q_dim;
        float *dW_v = dW_k + (size_t)C_ctx * (size_t)KV_dim;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            Q_dim, C, q_rows, rt->d_one,
            st->d_cross_dq, rt->act_cuda_type, Q_dim, in_act, rt->act_cuda_type, C,
            beta_p, dW_q, CUDA_R_32F, Q_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            KV_dim, C_ctx, kv_rows, rt->d_one,
            st->d_cross_dk, rt->act_cuda_type, KV_dim, ctx_act, rt->act_cuda_type, C_ctx,
            beta_p, dW_k, CUDA_R_32F, KV_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            KV_dim, C_ctx, kv_rows, rt->d_one,
            st->d_cross_dv, rt->act_cuda_type, KV_dim, ctx_act, rt->act_cuda_type, C_ctx,
            beta_p, dW_v, CUDA_R_32F, KV_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (din && rt->graph.nodes[n->in0].cat != CAT_COORD) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C, q_rows, Q_dim, rt->d_one,
            W_q, rt->act_cuda_type, Q_dim, st->d_cross_dq, rt->act_cuda_type, Q_dim,
            rt->d_one, din, rt->act_cuda_type, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    __half *dctx_dst = rt->cross_ctx_active ? rt->d_cross_ctx_grad_h : (__half*)din;
    if (dctx_dst && (rt->cross_ctx_active || rt->graph.nodes[n->in0].cat != CAT_COORD)) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C_ctx, kv_rows, KV_dim, rt->d_one,
            W_k, rt->act_cuda_type, KV_dim, st->d_cross_dk, rt->act_cuda_type, KV_dim,
            rt->d_one, dctx_dst, rt->act_cuda_type, C_ctx,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C_ctx, kv_rows, KV_dim, rt->d_one,
            W_v, rt->act_cuda_type, KV_dim, st->d_cross_dv, rt->act_cuda_type, KV_dim,
            rt->d_one, dctx_dst, rt->act_cuda_type, C_ctx,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

void tkm_gpu_exec_gdn_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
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
        st->d_W_h, rt->act_cuda_type, 2 * H, in_ptr, rt->act_cuda_type, C,
        rt->d_zero, st->d_gdn_ba, rt->act_cuda_type, 2 * H,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
        exec_raw_quant_proj_fwd(rt, st->quant_type, st->quant_group_size,
                                st->d_W_q4, st->d_W_q8, st->d_W_qscales, st->d_W_qzeros,
                                rows, (B_run == 1 ? d_active_rows : NULL), C, 3 * inner, in_ptr, st->d_gdn_qkv);
    } else {
        const __half *W_qkv = st->d_W_h + (size_t)C * (size_t)(2 * H);
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            3 * inner, rows, C, rt->d_one,
            W_qkv, rt->act_cuda_type, 3 * inner, in_ptr, rt->act_cuda_type, C,
            rt->d_zero, st->d_gdn_qkv, rt->act_cuda_type, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, C, rt->d_one,
            st->d_lora_A_h[0], rt->act_cuda_type, r, in_ptr, rt->act_cuda_type, C,
            rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            3 * inner, rows, r, st->d_lora_scale,
            st->d_lora_B_h[0], rt->act_cuda_type, 3 * inner, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            rt->d_one, st->d_gdn_qkv, rt->act_cuda_type, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    int use_wy = (!stateful && !spec_mode && !d_active_rows && T_run == T_cap && T_cap >= 32 &&
                  D > 0 && D <= 128 &&
                  !TKM_HAS_HOOK(n->ssm_state_spec_id) && st->d_gdn_wy_ws != NULL);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;

    if (use_wy) {
        int use_ext_gates = (st->jit_gdn_gate_fwd != NULL) ? 1 : 0;
        if (use_ext_gates) {
            float *gam_p = tkm_gdn_wy_get_gamma_ptr(st->d_gdn_wy_ws, B_run, T_cap, H, D, rt->training_enabled);
            float *bet_p = tkm_gdn_wy_get_beta_ptr(st->d_gdn_wy_ws, B_run, T_cap, H, D, rt->training_enabled);
            const float *hw_dec = st->d_hook_w;
            const float *hw_bet = st->d_hook_w2;
            void *gargs[] = {
                &st->d_gdn_ba, &st->d_bias, &hw_dec, &hw_bet,
                &gam_p, &bet_p, &B_run, &T_cap, &H
            };
            unsigned int n_g = (unsigned int)((B_run * H * T_cap + 255) / 256);
            CU_CHECK(cuLaunchKernel(st->jit_gdn_gate_fwd, n_g, 1, 1, 256, 1, 1,
                                    0, (CUstream)rt->stream, gargs, NULL));
        }
        tkm_gdn_chunk_wy_fwd(
            st->d_gdn_qkv, st->d_gdn_ba, st->d_bias, st->d_gdn_o,
            st->d_gdn_wy_ws, use_ext_gates, rt->training_enabled,
            B_run, T_cap, H, D, is_bf16, rt->stream);
    } else if (st->jit_hook_fwd) {
        float *st_io  = stateful ? st->d_gdn_state : NULL;
        float *sp_out = spec_mode ? st->d_gdn_spec_states : NULL;
        float *ck_st  = save_for_bwd ? st->d_gdn_chk_states : NULL;
        int ld_st     = stateful ? 1 : 0;
        const float *hw_dec = st->d_hook_w;
        const float *hw_bet = st->d_hook_w2;
        void *kargs[] = {
            &st->d_gdn_qkv, &st->d_gdn_ba, &st->d_bias, &st->d_gdn_o,
            &st_io, &sp_out, &ck_st, &d_active_rows, &d_seq_slots,
            &hw_dec, &hw_bet,
            &B_run, &T_run, &T_cap, &H, &D, &ld_st
        };
        unsigned int gdn_nt = (D <= 32) ? 32u : ((D <= 64) ? 64u : 128u);
        CU_CHECK(cuLaunchKernel(st->jit_hook_fwd, (unsigned int)(B_run * H), 1, 1, gdn_nt, 1, 1,
                                0, (CUstream)rt->stream, kargs, NULL));
    } else {
        launch_gdn_recur_fwd(
            st->d_gdn_qkv, st->d_gdn_ba, st->d_bias, st->d_gdn_o,
            stateful ? st->d_gdn_state : NULL,
            spec_mode ? st->d_gdn_spec_states : NULL,
            save_for_bwd ? st->d_gdn_chk_states : NULL,
            d_active_rows, d_seq_slots,
            B_run, T_run, T_cap, H, D, stateful ? 1 : 0, rt->stream);
    }

    if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
        exec_raw_quant_proj_fwd(rt, st->quant_type, st->quant_group_size,
                                st->d_moe_down_q4, st->d_moe_down_q8,
                                st->d_moe_down_qscales, st->d_moe_down_qzeros,
                                rows, (B_run == 1 ? d_active_rows : NULL), inner, C, st->d_gdn_o, out_ptr);
    } else {
        const __half *W_out = st->d_W_h + (size_t)C * (size_t)(2 * H + 3 * inner);
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            C, rows, inner, rt->d_one,
            W_out, rt->act_cuda_type, C, st->d_gdn_o, rt->act_cuda_type, inner,
            rt->d_zero, out_ptr, rt->act_cuda_type, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, inner, rt->d_one,
            st->d_lora_A_h[1], rt->act_cuda_type, r, st->d_gdn_o, rt->act_cuda_type, inner,
            rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            C, rows, r, st->d_lora_scale,
            st->d_lora_B_h[1], rt->act_cuda_type, C, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            rt->d_one, out_ptr, rt->act_cuda_type, C,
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
                dout, rt->act_cuda_type, C, st->d_gdn_o, rt->act_cuda_type, inner,
                beta_p, dW_out, CUDA_R_32F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            inner, rows, C, rt->d_one,
            W_out, rt->act_cuda_type, C, dout, rt->act_cuda_type, C,
            rt->d_zero, st->d_gdn_do, rt->act_cuda_type, inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, inner, rt->d_one,
            st->d_lora_A_h[1], rt->act_cuda_type, r, st->d_gdn_o, rt->act_cuda_type, inner,
            rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            C, r, rows, st->d_lora_scale,
            dout, rt->act_cuda_type, C, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            beta_p, st->d_lora_dB[1], CUDA_R_32F, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            r, rows, C, st->d_lora_scale,
            st->d_lora_B_h[1], rt->act_cuda_type, C, dout, rt->act_cuda_type, C,
            rt->d_zero, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            r, inner, rows, rt->d_one,
            rt->d_lora_dtmp_ws, rt->act_cuda_type, r, st->d_gdn_o, rt->act_cuda_type, inner,
            beta_p, st->d_lora_dA[1], CUDA_R_32F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            inner, rows, r, rt->d_one,
            st->d_lora_A_h[1], rt->act_cuda_type, r, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
            rt->d_one, st->d_gdn_do, rt->act_cuda_type, inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (st->d_dbias && !accum_param) {
        CUDA_CHECK(cudaMemsetAsync(st->d_dbias, 0, (size_t)(2 * H) * sizeof(float), rt->stream));
    }
    int use_wy = (T >= 32 && D > 0 && D <= 128 && !TKM_HAS_HOOK(n->ssm_state_spec_id) && st->d_gdn_wy_ws != NULL);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (use_wy) {
        int use_ext_gates = (st->jit_gdn_gate_bwd != NULL) ? 1 : 0;
        if (use_ext_gates) {
            if (st->d_dhook_w && !accum_param)
                CUDA_CHECK(cudaMemsetAsync(st->d_dhook_w, 0, (size_t)st->hook_w_len * sizeof(float), rt->stream));
            if (st->d_dhook_w2 && !accum_param)
                CUDA_CHECK(cudaMemsetAsync(st->d_dhook_w2, 0, (size_t)st->hook_w2_len * sizeof(float), rt->stream));
        }
        tkm_gdn_chunk_wy_bwd(
            st->d_gdn_qkv, st->d_gdn_do,
            st->d_gdn_dqkv, st->d_gdn_dba, st->d_dbias,
            st->d_gdn_wy_ws, use_ext_gates,
            B_run, T, H, D, is_bf16, rt->stream);
        if (use_ext_gates) {
            const float *dgam_p = tkm_gdn_wy_get_dgamma_ptr(st->d_gdn_wy_ws, B_run, T, H, D);
            const float *dbet_p = tkm_gdn_wy_get_dbeta_ptr(st->d_gdn_wy_ws, B_run, T, H, D);
            const float *hw_dec = st->d_hook_w;
            const float *hw_bet = st->d_hook_w2;
            void *gargs[] = {
                &st->d_gdn_ba, &st->d_bias, &dgam_p, &dbet_p,
                &hw_dec, &hw_bet, &st->d_gdn_dba, &st->d_dbias,
                &st->d_dhook_w, &st->d_dhook_w2, &B_run, &T, &H
            };
            CU_CHECK(cuLaunchKernel(st->jit_gdn_gate_bwd, (unsigned int)(B_run * H), 1, 1, 256, 1, 1,
                                    0, (CUstream)rt->stream, gargs, NULL));
        }
    } else if (st->jit_hook_bwd) {
        if (st->d_dhook_w && !accum_param)
            CUDA_CHECK(cudaMemsetAsync(st->d_dhook_w, 0, (size_t)st->hook_w_len * sizeof(float), rt->stream));
        if (st->d_dhook_w2 && !accum_param)
            CUDA_CHECK(cudaMemsetAsync(st->d_dhook_w2, 0, (size_t)st->hook_w2_len * sizeof(float), rt->stream));
        const float *hw_dec = st->d_hook_w;
        const float *hw_bet = st->d_hook_w2;
        void *kargs[] = {
            &st->d_gdn_qkv, &st->d_gdn_ba, &st->d_bias, &st->d_gdn_do,
            &st->d_gdn_chk_states, &st->d_gdn_chunk_ws,
            &st->d_gdn_dqkv, &st->d_gdn_dba, &st->d_dbias,
            &hw_dec, &hw_bet, &st->d_dhook_w, &st->d_dhook_w2,
            &B_run, &T, &H, &D
        };
        unsigned int gdn_nt = (D <= 32) ? 32u : ((D <= 64) ? 64u : 128u);
        CU_CHECK(cuLaunchKernel(st->jit_hook_bwd, (unsigned int)(B_run * H), 1, 1, gdn_nt, 1, 1,
                                0, (CUstream)rt->stream, kargs, NULL));
    } else {
        launch_gdn_recur_bwd(
            st->d_gdn_qkv, st->d_gdn_ba, st->d_bias, st->d_gdn_do,
            st->d_gdn_chk_states, st->d_gdn_chunk_ws,
            st->d_gdn_dqkv, st->d_gdn_dba, st->d_dbias, B_run, T, H, D, rt->stream);
    }

    if (st->d_dW && st->quant_type == TKM_QUANT_NONE) {
        float *dW_ba  = st->d_dW;
        float *dW_qkv = st->d_dW + (size_t)C * (size_t)(2 * H);
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            2 * H, C, rows, rt->d_one,
            st->d_gdn_dba, rt->act_cuda_type, 2 * H, in_act, rt->act_cuda_type, C,
            beta_p, dW_ba, CUDA_R_32F, 2 * H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            3 * inner, C, rows, rt->d_one,
            st->d_gdn_dqkv, rt->act_cuda_type, 3 * inner, in_act, rt->act_cuda_type, C,
            beta_p, dW_qkv, CUDA_R_32F, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    if (din && rt->graph.nodes[n->in0].cat != CAT_COORD) {
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            C, rows, 2 * H, rt->d_one,
            st->d_W_h, rt->act_cuda_type, 2 * H, st->d_gdn_dba, rt->act_cuda_type, 2 * H,
            rt->d_one, din, rt->act_cuda_type, C,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (st->quant_type == TKM_QUANT_W4A16 || st->quant_type == TKM_QUANT_W8A16) {
            exec_raw_quant_proj_bwd_dx(rt, st->quant_type, st->quant_group_size,
                                       st->d_W_q4, st->d_W_q8, st->d_W_qscales, st->d_W_qzeros,
                                       rows, C, 3 * inner, st->d_gdn_dqkv, din, rt->d_one);
        } else {
            const __half *W_qkv = st->d_W_h + (size_t)C * (size_t)(2 * H);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C, rows, 3 * inner, rt->d_one,
                W_qkv, rt->act_cuda_type, 3 * inner, st->d_gdn_dqkv, rt->act_cuda_type, 3 * inner,
                rt->d_one, din, rt->act_cuda_type, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    if (st->lora_r > 0 && st->lora_slices >= 2 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) {
        int r = st->lora_r;
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            r, rows, C, rt->d_one,
            st->d_lora_A_h[0], rt->act_cuda_type, r, in_act, rt->act_cuda_type, C,
            rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            3 * inner, r, rows, st->d_lora_scale,
            st->d_gdn_dqkv, rt->act_cuda_type, 3 * inner, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
            beta_p, st->d_lora_dB[0], CUDA_R_32F, 3 * inner,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            r, rows, 3 * inner, st->d_lora_scale,
            st->d_lora_B_h[0], rt->act_cuda_type, 3 * inner, st->d_gdn_dqkv, rt->act_cuda_type, 3 * inner,
            rt->d_zero, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            r, C, rows, rt->d_one,
            rt->d_lora_dtmp_ws, rt->act_cuda_type, r, in_act, rt->act_cuda_type, C,
            beta_p, st->d_lora_dA[0], CUDA_R_32F, r,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (din && rt->graph.nodes[n->in0].cat != CAT_COORD) {
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C, rows, r, rt->d_one,
                st->d_lora_A_h[0], rt->act_cuda_type, r, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
                rt->d_one, din, rt->act_cuda_type, C,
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

void tkm_gpu_exec_moe_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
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

    if (E <= 0 || E > 256 || K_top <= 0 || K_top > E) {
        fprintf(stderr, "[TKM MoE Error] Node #%d (%s) invalid MoE config (E=%d, K_top=%d; supported: 1 <= K_top <= E <= 256).\n",
                nid, n->tag, E, K_top);
        exit(1);
    }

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
    } else if (rows >= 8 && !d_active_rows && st->quant_type == TKM_QUANT_NONE &&
               rt->act_cuda_type == CUDA_R_16F && st->lora_r == 0 &&
               rows <= st->moe_max_rows && st->d_moe_grp_off) {
        /* Device-side CUDA-Graph-safe Grouped WMMA Tensor Core MoE Forward (zero host sync). */
        int total_rk = rows * K_top;
        int max_m_tiles = (total_rk + 31) / 32 + E;
        const __half *W_gu = st->d_W_h + (size_t)C * (size_t)E;
        const __half *W_dn = W_gu + (size_t)E * (size_t)C * (size_t)(2 * D);
        CUDA_CHECK(cudaMemsetAsync(st->d_moe_grp_cnt, 0, (size_t)E * sizeof(int32_t), rt->stream));
        k_moe_group_hist<<<(total_rk + 255) / 256, 256, 0, rt->stream>>>(st->d_moe_topk_idx, st->d_moe_grp_cnt, total_rk, E);
        k_moe_group_scan<<<1, 256, 0, rt->stream>>>(st->d_moe_grp_cnt, st->d_moe_grp_off, E);
        k_moe_group_gather_x<<<total_rk, 256, 0, rt->stream>>>(
            (const __half*)in_ptr, st->d_moe_topk_idx, st->d_moe_grp_off, st->d_moe_grp_cnt,
            st->d_moe_grp_rk, st->d_moe_rk_to_pos, st->d_moe_grp_x, rows, C, K_top, E);
        {
            dim3 g_gu((2 * D + 31) / 32, max_m_tiles);
            k_moe_grouped_wmma_ab_nn_f16<<<g_gu, 128, 0, rt->stream>>>(
                st->d_moe_grp_x, W_gu, st->d_moe_grp_off, st->d_moe_grp_gu, E, 2 * D, C);
        }
        k_moe_grouped_swiglu_h<<<(total_rk * D + 255) / 256, 256, 0, rt->stream>>>(
            st->d_moe_grp_gu, st->d_moe_grp_rk, st->d_moe_grp_h,
            save_for_bwd ? st->d_moe_h : NULL, save_for_bwd ? st->d_moe_uv : NULL, total_rk, D);
        {
            dim3 g_dn((C + 31) / 32, max_m_tiles);
            k_moe_grouped_wmma_ab_nn_f16<<<g_dn, 128, 0, rt->stream>>>(
                st->d_moe_grp_h, W_dn, st->d_moe_grp_off, st->d_moe_grp_y, E, C, D);
        }
        k_moe_grouped_combine_h<<<(rows * C + 255) / 256, 256, 0, rt->stream>>>(
            st->d_moe_grp_y, st->d_moe_rk_to_pos, st->d_moe_topk_w,
            (__half*)out_ptr, save_for_bwd ? st->d_moe_ye : NULL, rows, C, K_top);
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
                    W_gu_e, rt->act_cuda_type, 2 * D, xe, rt->act_cuda_type, C,
                    rt->d_zero, gue, rt->act_cuda_type, 2 * D,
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
                    W_dn_e, rt->act_cuda_type, C, he, rt->act_cuda_type, D,
                    rt->d_zero, ye, rt->act_cuda_type, C,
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
                st->d_lora_A_h[0], rt->act_cuda_type, r, in_ptr, rt->act_cuda_type, C,
                rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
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
                st->d_lora_B_h[1], rt->act_cuda_type, C, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
                rt->d_one, out_ptr, rt->act_cuda_type, C,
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
                W_sh_gu, rt->act_cuda_type, 2 * S, in_ptr, rt->act_cuda_type, C,
                rt->d_zero, st->d_moe_sh_gu, rt->act_cuda_type, 2 * S,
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
                W_sh_dn, rt->act_cuda_type, C, st->d_moe_sh_h, rt->act_cuda_type, S,
                rt->d_zero, st->d_moe_sh_y, rt->act_cuda_type, C,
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
        if (rows >= 8 && rt->act_cuda_type == CUDA_R_16F &&
            rows <= st->moe_max_rows && st->d_moe_grp_off) {
            /* Device-side CUDA-Graph-safe Grouped WMMA Tensor Core MoE Backward (zero host sync). */
            int total_rk = rows * K_top;
            int max_m_tiles = (total_rk + 31) / 32 + E;
            k_moe_group_gather_dout_w_h<<<(total_rk * C + 255) / 256, 256, 0, rt->stream>>>(
                (const __half*)dout, st->d_moe_grp_rk, st->d_moe_topk_w,
                st->d_moe_grp_y, total_rk, C, K_top);
            if (st->d_dW) {
                float *dW_router = st->d_dW;
                float *dW_dn     = st->d_dW + router_elems + gu_elems;
                k_moe_bwd_dw_router<<<(int)((router_elems + 255) / 256), 256, 0, rt->stream>>>(
                    (const __half*)in_act, st->d_moe_dg, dW_router, rows, C, E);
                dim3 g_dwdn((C + 31) / 32, (D + 31) / 32, E);
                k_moe_grouped_wmma_atb_f32<<<g_dwdn, 128, 0, rt->stream>>>(
                    st->d_moe_grp_h, st->d_moe_grp_y, st->d_moe_grp_off, dW_dn, D, C);
            }
            {
                dim3 g_dh((D + 31) / 32, max_m_tiles);
                k_moe_grouped_wmma_ab_nt_f16<<<g_dh, 128, 0, rt->stream>>>(
                    st->d_moe_grp_y, W_dn, st->d_moe_grp_off, st->d_moe_grp_h, E, D, C);
            }
            k_moe_grouped_swiglu_bwd_h<<<(total_rk * D + 255) / 256, 256, 0, rt->stream>>>(
                st->d_moe_grp_h, st->d_moe_grp_rk, st->d_moe_uv,
                st->d_moe_grp_gu, total_rk, D);
            if (st->d_dW) {
                float *dW_gu = st->d_dW + router_elems;
                dim3 g_dwgu((2 * D + 31) / 32, (C + 31) / 32, E);
                k_moe_grouped_wmma_atb_f32<<<g_dwgu, 128, 0, rt->stream>>>(
                    st->d_moe_grp_x, st->d_moe_grp_gu, st->d_moe_grp_off, dW_gu, C, 2 * D);
            }
            if (has_din) {
                dim3 g_dx((C + 31) / 32, max_m_tiles);
                k_moe_grouped_wmma_ab_nt_f16<<<g_dx, 128, 0, rt->stream>>>(
                    st->d_moe_grp_gu, W_gu, st->d_moe_grp_off, st->d_moe_grp_x, E, C, 2 * D);
                k_moe_grouped_scatter_dx_h<<<(rows * C + 255) / 256, 256, 0, rt->stream>>>(
                    st->d_moe_grp_x, st->d_moe_rk_to_pos, W_router, st->d_moe_dg,
                    (__half*)din, rows, C, E, K_top);
            }
        } else {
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
                dout, rt->act_cuda_type, C, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
                beta_p, st->d_lora_dB[1], CUDA_R_32F, C,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                r, rows, C, st->d_lora_scale,
                st->d_lora_B_h[1], rt->act_cuda_type, C, dout, rt->act_cuda_type, C,
                rt->d_zero, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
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
                st->d_lora_A_h[0], rt->act_cuda_type, r, in_act, rt->act_cuda_type, C,
                rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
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
                rt->d_lora_dtmp_ws, rt->act_cuda_type, r, in_act, rt->act_cuda_type, C,
                beta_p, st->d_lora_dA[0], CUDA_R_32F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (has_din) {
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    C, rows, r, rt->d_one,
                    st->d_lora_A_h[0], rt->act_cuda_type, r, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
                    rt->d_one, din, rt->act_cuda_type, C,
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
                    d_sh_dout, rt->act_cuda_type, C, st->d_moe_sh_h, rt->act_cuda_type, S,
                    beta_p, dW_sh_dn, CUDA_R_32F, C,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                S, rows, C, rt->d_one,
                W_sh_dn, rt->act_cuda_type, C, d_sh_dout, rt->act_cuda_type, C,
                rt->d_zero, st->d_moe_sh_dh, rt->act_cuda_type, S,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_moe_shared_swiglu_bwd_h<<<(rows * S + 255) / 256, 256, 0, rt->stream>>>(
                st->d_moe_sh_dh, st->d_moe_sh_uv, st->d_moe_sh_dgu, rows, S);
            if (st->d_dW) {
                float *dW_sh_gu = st->d_dW + routed_fp16;
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    2 * S, C, rows, rt->d_one,
                    st->d_moe_sh_dgu, rt->act_cuda_type, 2 * S, in_act, rt->act_cuda_type, C,
                    beta_p, dW_sh_gu, CUDA_R_32F, 2 * S,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            if (has_din) {
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    C, rows, 2 * S, rt->d_one,
                    W_sh_gu, rt->act_cuda_type, 2 * S, st->d_moe_sh_dgu, rt->act_cuda_type, 2 * S,
                    rt->d_one, din, rt->act_cuda_type, C,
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
void tkm_gpu_exec_fc_or_quant_lora_bwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                      int rows, const void *in_act, const void *dout,
                                      void *din, int accum_param) {
    NodeGpuState *st = &rt->nstate[nid];
    int K = st->in_dim, N_out = st->out_dim;
    const float *beta_p = accum_param ? rt->d_one : rt->d_zero;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    int dbias_done = 0;
    if (n->op == OP_FC && n->cublaslt_epilogue == TKM_EPILOGUE_RELU_BIAS) {
        int total = rows * N_out;
        const __half *out_act = (const __half*)(rt->d_arena + n->out_offset);
        k_fc_drelu_inplace_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
            (__half*)dout, out_act, total, is_bf16);
    } else if (n->op == OP_FC && n->cublaslt_epilogue == TKM_EPILOGUE_GELU_BIAS && st->d_save_xhat) {
        int total = rows * N_out;
        k_fc_dgelu_inplace_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
            (__half*)dout, st->d_save_xhat, total, is_bf16);
    }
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
                rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                ((const __half*)dout) + n0, rt->act_cuda_type, N_out,
                rt->d_one, din, rt->act_cuda_type, K,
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
                rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                ((const __half*)dout) + n0, rt->act_cuda_type, N_out,
                rt->d_one, din, rt->act_cuda_type, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else if (st->quant_type == TKM_QUANT_FP8_E4M3 || st->quant_type == TKM_QUANT_FP8_E5M2) {
        int is_e5m2 = (st->quant_type == TKM_QUANT_FP8_E5M2) ? 1 : 0;
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        for (int n0 = 0; n0 < N_out; n0 += TKM_DEQUANT_N_TILE) {
            int cur_n = (N_out - n0 < TKM_DEQUANT_N_TILE) ? (N_out - n0) : TKM_DEQUANT_N_TILE;
            size_t tile_elems = (size_t)K * (size_t)cur_n;
            int blks = (int)((tile_elems + 255) / 256);
            if (blks < 1) blks = 1;
            k_fp8_dequant_tile<<<blks, 256, 0, rt->stream>>>(
                st->d_W_fp8, st->d_W_fp8_scale, st->d_W_fp8_row_scales,
                rt->d_w4_dequant_ws, K, N_out, n0, cur_n, is_e5m2, is_bf16);
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, cur_n, rt->d_one,
                rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                ((const __half*)dout) + n0, rt->act_cuda_type, N_out,
                rt->d_one, din, rt->act_cuda_type, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else if (n->op == OP_FC && n->tie_nid >= 0) {
        if (st->d_dW) {
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                K, N_out, rows, rt->d_one,
                in_act, rt->act_cuda_type, K, dout, rt->act_cuda_type, N_out,
                rt->d_one, st->d_dW, CUDA_R_32F, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            K, rows, N_out, rt->d_one,
            st->d_W_h, rt->act_cuda_type, K, dout, rt->act_cuda_type, N_out,
            rt->d_one, din, rt->act_cuda_type, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        if (st->d_dW) {
            if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE &&
                st->d_dbias && !accum_param &&
                tkm_cublaslt_fc_bwd_dw_dbias(rt, st, rows, K, N_out, in_act, dout)) {
                dbias_done = 1;
            } else {
                CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    N_out, K, rows, rt->d_one,
                    dout, rt->act_cuda_type, N_out, in_act, rt->act_cuda_type, K,
                    beta_p, st->d_dW, CUDA_R_32F, N_out,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            K, rows, N_out, rt->d_one,
            st->d_W_h, rt->act_cuda_type, N_out, dout, rt->act_cuda_type, N_out,
            rt->d_one, din, rt->act_cuda_type, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (n->op == OP_FC && n->cublaslt_epilogue != TKM_EPILOGUE_NONE && st->d_dbias && !dbias_done) {
        k_fc_bgrad_bwd_h<<<(N_out + 255) / 256, 256, 0, rt->stream>>>(
            (const __half*)dout, st->d_dbias, rows, N_out, accum_param, is_bf16);
    }

    if (st->lora_r > 0 && st->lora_slices > 0 && rt->d_lora_tmp_ws && rt->d_lora_dtmp_ws) {
        int r = st->lora_r;
        int col_off = 0;
        for (int s = 0; s < st->lora_slices; s++) {
            int Ns = st->lora_slice_n[s];
            const __half *dY_s = ((const __half*)dout) + col_off;
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                r, rows, K, rt->d_one,
                st->d_lora_A_h[s], rt->act_cuda_type, r,
                in_act, rt->act_cuda_type, K,
                rt->d_zero, rt->d_lora_tmp_ws, rt->act_cuda_type, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                Ns, r, rows, st->d_lora_scale,
                dY_s, rt->act_cuda_type, N_out,
                rt->d_lora_tmp_ws, rt->act_cuda_type, r,
                beta_p, st->d_lora_dB[s], CUDA_R_32F, Ns,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                r, rows, Ns, st->d_lora_scale,
                st->d_lora_B_h[s], rt->act_cuda_type, Ns,
                dY_s, rt->act_cuda_type, N_out,
                rt->d_zero, rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                r, K, rows, rt->d_one,
                rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
                in_act, rt->act_cuda_type, K,
                beta_p, st->d_lora_dA[s], CUDA_R_32F, r,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                K, rows, r, rt->d_one,
                st->d_lora_A_h[s], rt->act_cuda_type, r,
                rt->d_lora_dtmp_ws, rt->act_cuda_type, r,
                rt->d_one, din, rt->act_cuda_type, K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            col_off += Ns;
        }
    }
}

static void execute_forward_range(TkmRuntime *rt, int is_eval, int valid_examples,
                                  int start_nid, int stop_nid, int recompute_ckpt_id) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    uint8_t *executed_grp = (recompute_ckpt_id > 0) ? NULL : rt->h_exec_grp_scratch;
    if (executed_grp && g->num_groups > 0) memset(executed_grp, 0, (size_t)g->num_groups);

    int lo = (start_nid > 1) ? start_nid : 1;
    int limit = (stop_nid > 0 && stop_nid < g->num_nodes) ? stop_nid : (g->num_nodes - 1);
    for (int i = lo; i <= limit; i++) {
        if (rt->kv.enabled && rt->kv.prefill_active && i > rt->kv.logits_nid) break;
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (g->groups[gid].out_node_id == i && (!executed_grp || !executed_grp[gid])) {
                if (recompute_ckpt_id > 0 && (!n->ckpt_recompute || n->ckpt_id != recompute_ckpt_id)) continue;
                if (executed_grp) executed_grp[gid] = 1;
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
        if (recompute_ckpt_id > 0 && (!n->ckpt_recompute || n->ckpt_id != recompute_ckpt_id)) continue;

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
                if (n->C <= 128) {
                    k_v12_adaln_fwd_warp_h<4><<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, mod_ptr, (__half*)out_ptr,
                        st->d_save_istd, B, S, n->C, eps, n->adaln_rms);
                } else if (n->C <= 256) {
                    k_v12_adaln_fwd_warp_h<8><<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, mod_ptr, (__half*)out_ptr,
                        st->d_save_istd, B, S, n->C, eps, n->adaln_rms);
                } else if (n->C <= 512) {
                    k_v12_adaln_fwd_warp_h<16><<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, mod_ptr, (__half*)out_ptr,
                        st->d_save_istd, B, S, n->C, eps, n->adaln_rms);
                } else {
                    k_v12_adaln_fwd_h<<<rows, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, mod_ptr, (__half*)out_ptr,
                        st->d_save_istd, B, S, n->C, eps, n->adaln_rms);
                }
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
                tkm_gpu_exec_moe_fwd_ex(rt, i, n, act_rows, NULL, (!is_eval && rt->training_enabled), in_ptr, out_ptr);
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
                            tkm_gpu_exec_fc_or_quant_lora_fwd(rt, i, n, B * clen, in_ptr, out_ptr);
                        } else {
                            for (int b = 0; b < B; b++) {
                                const __half *row_in = ((const __half*)in_ptr) + ((size_t)b * Seq + (size_t)(clen - 1)) * K_in;
                                tkm_gpu_exec_fc_or_quant_lora_fwd(rt, i, n, 1, row_in, ((__half*)out_ptr) + (size_t)b * N_out);
                            }
                        }
                    }
                    break;
                }
                if (rt->audit_fc_counts) ++rt->audit_fc_counts[n->op == OP_FC_QKV_FUSED];
                tkm_gpu_exec_fc_or_quant_lora_fwd(rt, i, n, rows, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                int stateful = (rt->kv.enabled && rt->kv.prefill_active && n->causal) ? 1 : 0;
                int t_run    = stateful ? rt->kv.prefill_chunk_len : n->W;
                tkm_gpu_exec_conv1d_fwd(rt, i, n, B, t_run, n->W, NULL, NULL, stateful, 0, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                int q_cap = n->H * n->W;
                tkm_gpu_exec_cross_attn_fwd(rt, i, n, B, q_cap, NULL, (!is_eval && rt->training_enabled), in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                int stateful = (rt->kv.enabled && rt->kv.prefill_active) ? 1 : 0;
                int t_run    = stateful ? rt->kv.prefill_chunk_len : n->W;
                tkm_gpu_exec_gdn_fwd(rt, i, n, B, t_run, n->W, NULL, NULL, stateful, 0,
                             (!is_eval && !stateful && rt->training_enabled), in_ptr, out_ptr);
                break;
            }
            case OP_CONV: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int kh = n->k > 0 ? n->k : 3, st = n->s > 0 ? n->s : 1, pad = n->p;
                if (in0->C == 1 && n->C == 32 && in0->H == 28 && in0->W == 28 &&
                    kh == 3 && st == 1 && pad == 1 && n->pad_r == 0 && n->pad_b == 0) {
                    k_conv1_direct_c1_to_c32_fwd_h<<<B, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, rt->nstate[i].d_W_h, (__half*)out_ptr, B, in0->H, in0->W);
                } else {
                    if ((in0->C & 7) == 0 && ((((uintptr_t)in_ptr) | ((uintptr_t)rt->d_col_ws)) & 15) == 0) {
                        int C8 = in0->C >> 3;
                        int elems_v4 = B * n->H * n->W * C8;
                        k_im2col_vec4_h<<<(elems_v4 + 255) / 256, 256, 0, rt->stream>>>(
                            (const uint4*)in_ptr, (uint4*)rt->d_col_ws, B, in0->H, in0->W, C8,
                            n->H, n->W, kh, st, pad);
                    } else {
                        tkm_launch_im2col_general_h(
                            (const __half*)in_ptr, rt->d_col_ws, B, in0->H, in0->W, in0->C,
                            n->H, n->W, kh, st, pad, rt->stream);
                    }
                    int K = rt->nstate[i].in_dim, N_out = rt->nstate[i].out_dim;
                    CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        N_out, rows, K, rt->d_one,
                        rt->nstate[i].d_W_h, rt->act_cuda_type, N_out,
                        rt->d_col_ws, rt->act_cuda_type, K,
                        rt->d_zero, out_ptr, rt->act_cuda_type, N_out,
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
                    tkm_gpu_launch_gqa_kvcache_step(rt, n, slot, B, clen, Seq, NULL, Q_p, K_p, V_p, (__half*)out_ptr);
                    break;
                }
                dim3 grid(B * n->q_heads, (Seq + 31) / 32);
                float sc = 1.0f / sqrtf((float)hd);
                if (rt->nstate[i].jit_hook_fwd) {
                    __half *out_h = (__half*)out_ptr;
                    float *lse_p = rt->nstate[i].d_save_istd;
                    const float *hw_p  = rt->nstate[i].d_hook_w;
                    const float *hw2_p = rt->nstate[i].d_hook_w2;
                    int qh = n->q_heads, kvh = n->kv_heads, caus = n->causal;
                    float scap = n->attn_softcap;
                    int win = n->sliding_window, w2d = n->window_2d, gw = n->W;
                    void *kargs[] = {
                        &Q_p, &K_p, &V_p, &out_h, &lse_p, &hw_p, &hw2_p,
                        &B, &Seq, &qh, &kvh, &q_stride, &kv_stride,
                        &sc, &caus, &scap, &win, &w2d, &gw
                    };
                    const int threads = rt->nstate[i].jit_attn_legacy ? 64 : 64 * tkm_jit_query_groups(hd);
                    CU_CHECK(cuLaunchKernel(rt->nstate[i].jit_hook_fwd, grid.x, grid.y, 1, threads, 1, 1,
                                            0, (CUstream)rt->stream, kargs, NULL));
                    break;
                }
                int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
                if (!tkm_gpu_launch_flash_attn_tc_fwd(rt, n, i, Q_p, K_p, V_p, (__half*)out_ptr,
                                                      grid, B, Seq, q_stride, kv_stride, sc)) {
                    int total_warps = B * Seq * n->q_heads;
                    int out_stride = n->q_heads * hd;
                    float *lse_p = (!is_eval && rt->training_enabled) ? rt->nstate[i].d_save_istd : NULL;
                    if (hd <= 128) {
                        k_v12_spatial_attn_fwd_h<4><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc, is_bf16, n->attn_softcap);
                    } else if (hd <= 192) {
                        k_v12_spatial_attn_fwd_h<6><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc, is_bf16, n->attn_softcap);
                    } else {
                        k_v12_spatial_attn_fwd_h<16><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc, is_bf16, n->attn_softcap);
                    }
                }
                break;
            }
            case OP_FLATTEN:
                if (out_ptr != in_ptr)
                    CUDA_CHECK(cudaMemcpyAsync(out_ptr, in_ptr, n->out_bytes, cudaMemcpyDeviceToDevice, rt->stream));
                break;
            case OP_SOFTMAX: {
                int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
                k_softmax_fwd_h<<<(rows + 255) / 256, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr, (__half*)out_ptr, rows, n->C, is_bf16);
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
                        tkm_gpu_exec_fc_or_quant_lora_fwd(rt, head_id, hn, cur, head_in + (size_t)r0 * K_in, logits_buf);
                        tkm_launch_softmax_loss_fwd_bwd(
                            logits_buf,
                            rt->use_i32_labels ? NULL : (rt->d_labels + r0),
                            rt->use_i32_labels ? (rt->d_labels_i32 + r0) : NULL,
                            (!is_eval && rt->use_i32_labels) ? rt->d_valid_lbl_cnt : NULL,
                            (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                            dlogits_buf,
                            rt->d_loss_buf, rt->d_corr_buf, cur, in_cols, is_eval,
                            cur_valid, loss_kind, n->fval, rows, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0,
                            rt->stream);
                        if (!is_eval && rt->training_enabled && dlogits_buf && head_din) {
                            tkm_gpu_exec_fc_or_quant_lora_bwd(rt, head_id, hn, cur,
                                head_in + (size_t)r0 * K_in, dlogits_buf,
                                head_din + (size_t)r0 * K_in, (r0 > 0));
                        }
                    }
                    break;
                }
                tkm_launch_softmax_loss_fwd_bwd(
                    (const __half*)in_ptr,
                    rt->use_i32_labels ? NULL : rt->d_labels,
                    rt->use_i32_labels ? rt->d_labels_i32 : NULL,
                    (!is_eval && rt->use_i32_labels) ? rt->d_valid_lbl_cnt : NULL,
                    (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                    (__half*)dout_ptr,
                    rt->d_loss_buf, rt->d_corr_buf, rows, in_cols, is_eval,
                    is_eval ? (valid_examples * rows + B - 1) / B : rows, loss_kind, n->fval, rows,
                    (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0,
                    rt->stream);
                break;
            }
            case OP_MSE_LOSS: {
                void *dout_ptr = rt->d_grad_arena ? (rt->d_grad_arena + g->nodes[n->in0].grad_offset) : NULL;
                int in_cols = g->nodes[n->in0].C;
                int total_el = rows * in_cols;
                int valid_el = is_eval ? ((valid_examples * rows + B - 1) / B) * in_cols : total_el;
                int blks = (total_el + 255) / 256;
                int max_blks = rt->sm_count * 8;
                if (max_blks < 512) max_blks = 512;
                if (blks > max_blks) blks = max_blks;
                if (blks < 1) blks = 1;
                k_v12_mse_loss_fwd_bwd_h<<<blks, 256, 0, rt->stream>>>(
                    (const __half*)in_ptr,
                    rt->d_target_f32,
                    (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                    (__half*)dout_ptr,
                    rt->d_loss_buf,
                    total_el, valid_el, is_eval,
                    (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
                break;
            }
            default: break;
        }
    }
}

void tkm_gpu_execute_forward_pass_upto(TkmRuntime *rt, int is_eval, int valid_examples, int stop_nid) {
    execute_forward_range(rt, is_eval, valid_examples, 1, stop_nid, 0);
}

void tkm_gpu_execute_forward_pass(TkmRuntime *rt, int is_eval, int valid_examples) {
    tkm_gpu_execute_forward_pass_upto(rt, is_eval, valid_examples, rt->graph.num_nodes - 1);
}

void tkm_gpu_execute_backward_pass_ex(TkmRuntime *rt, int start_nid, int accum_param) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;
    uint8_t *executed_grp = rt->h_exec_grp_scratch;
    if (g->num_groups > 0) memset(executed_grp, 0, (size_t)g->num_groups);
    int hi = (start_nid > 0 && start_nid < g->num_nodes) ? start_nid : (g->num_nodes - 1);
    int last_recomputed_ckpt = -1;
    for (int i = hi; i >= 1; i--) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead || n->op == OP_SOFTMAX_CE || n->op == OP_SOFTMAX_FOCAL ||
            n->op == OP_SOFTMAX_MSE || n->op == OP_MSE_LOSS) continue;

        if (n->ckpt_id > 0 && n->ckpt_id != last_recomputed_ckpt) {
            int cid = n->ckpt_id;
            int blk_lo = i, blk_hi = i, has_recomp = 0;
            for (int k = 1; k < g->num_nodes; k++) {
                if (g->nodes[k].dead || g->nodes[k].ckpt_id != cid) continue;
                if (k < blk_lo) blk_lo = k;
                if (k > blk_hi) blk_hi = k;
                if (g->nodes[k].ckpt_recompute) has_recomp = 1;
            }
            if (has_recomp) {
                execute_forward_range(rt, 0, B, blk_lo, blk_hi, cid);
            }
            last_recomputed_ckpt = cid;
        }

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
                        rows, C2, n->vocab_size, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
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
                    {
                        int BS = B * S;
                        int grid_y = (BS + 63) / 64;
                        if (grid_y > 16) grid_y = 16;
                        if (grid_y < 1)  grid_y = 1;
                        dim3 gn_grid((n->C + 31) / 32, grid_y);
                        dim3 gn_blk(32, 8);
                        k_v12_groupnorm_bwd_params_h<<<gn_grid, gn_blk, 0, rt->stream>>>(
                            (const __half*)in_act, (const __half*)dout, st->d_save_istd,
                            st->d_dw_vec, st->d_dbeta, B, S, n->C, G);
                    }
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
                    if (n->C <= 128) {
                        k_v12_adaln_bwd_dx_warp_h<4><<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                            (const __half*)in_act, mod_act, (const __half*)dout,
                            st->d_save_istd, (__half*)din, B, S, n->C, n->adaln_rms);
                    } else if (n->C <= 256) {
                        k_v12_adaln_bwd_dx_warp_h<8><<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                            (const __half*)in_act, mod_act, (const __half*)dout,
                            st->d_save_istd, (__half*)din, B, S, n->C, n->adaln_rms);
                    } else if (n->C <= 512) {
                        k_v12_adaln_bwd_dx_warp_h<16><<<(rows + 7) / 8, 256, 0, rt->stream>>>(
                            (const __half*)in_act, mod_act, (const __half*)dout,
                            st->d_save_istd, (__half*)din, B, S, n->C, n->adaln_rms);
                    } else {
                        k_v12_adaln_bwd_dx_h<<<rows, 256, 0, rt->stream>>>(
                            (const __half*)in_act, mod_act, (const __half*)dout,
                            st->d_save_istd, (__half*)din, B, S, n->C, n->adaln_rms);
                    }
                }
                {
                    dim3 dmod_grid((n->C + 31) / 32, B);
                    dim3 dmod_blk(32, 8);
                    k_v12_adaln_bwd_dmod_h<<<dmod_grid, dmod_blk, 0, rt->stream>>>(
                        (const __half*)in_act, (const __half*)dout,
                        st->d_save_istd, dmod, B, S, n->C);
                }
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
                {
                    dim3 db_grid((n->C + 31) / 32, B);
                    dim3 db_blk(32, 8);
                    k_v12_bcast_add_bwd_db_h<<<db_grid, db_blk, 0, rt->stream>>>(
                        (const __half*)dout, db, B, S, n->C);
                }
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
                {
                    dim3 db_grid((n->C + 31) / 32, B);
                    dim3 db_blk(32, 8);
                    k_v12_bcast_mul_bwd_db_h<<<db_grid, db_blk, 0, rt->stream>>>(
                        (const __half*)dout, (const __half*)in_act, db, B, S, n->C);
                }
                break;
            }
            case OP_BIAS: {
                int total = rows * n->C;
                if (g->nodes[n->in0].cat != CAT_COORD) {
                    k_v12_bcast_add_bwd_da_h<<<(total + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, (__half*)din, total);
                }
                if (rt->nstate[i].d_dbias) {
                    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
                    k_reduce_bias_bwd_h<<<(n->C + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)dout, rt->nstate[i].d_dbias, rows, n->C, accum_param, is_bf16);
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
                tkm_gpu_exec_fc_or_quant_lora_bwd(rt, i, n, rows, in_act, dout, din, accum_param);
                break;
            }
            case OP_CONV: {
                const TkmNode *in0 = &g->nodes[n->in0];
                int kh = n->k > 0 ? n->k : 3, st = n->s > 0 ? n->s : 1, pad = n->p;
                const float *conv_beta = accum_param ? rt->d_one : rt->d_zero;
                if (in0->C == 1 && n->C == 32 && in0->H == 28 && in0->W == 28 &&
                    kh == 3 && st == 1 && pad == 1 && n->pad_r == 0 && n->pad_b == 0) {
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
                        if ((in0->C & 7) == 0 && ((((uintptr_t)in_act) | ((uintptr_t)rt->d_col_ws)) & 15) == 0) {
                            int C8 = in0->C >> 3;
                            int out_col_v4 = B * n->H * n->W * C8;
                            k_im2col_vec4_h<<<(out_col_v4 + 255) / 256, 256, 0, rt->stream>>>(
                                (const uint4*)in_act, (uint4*)rt->d_col_ws, B, in0->H, in0->W, C8,
                                n->H, n->W, kh, st, pad);
                        } else {
                            tkm_launch_im2col_general_h(
                                (const __half*)in_act, rt->d_col_ws, B, in0->H, in0->W, in0->C,
                                n->H, n->W, kh, st, pad, rt->stream);
                        }
                        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            N_out, K, rows, rt->d_one,
                            dout, rt->act_cuda_type, N_out, rt->d_col_ws, rt->act_cuda_type, K,
                            conv_beta, rt->nstate[i].d_dW, CUDA_R_32F, N_out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                    if (in0->cat != CAT_COORD) {
                        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            K, rows, N_out, rt->d_one,
                            rt->nstate[i].d_W_h, rt->act_cuda_type, N_out, dout, rt->act_cuda_type, N_out,
                            rt->d_zero, rt->d_col_ws, rt->act_cuda_type, K,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        if ((in0->C & 7) == 0 && ((((uintptr_t)rt->d_col_ws) | ((uintptr_t)din)) & 15) == 0) {
                            int C8 = in0->C >> 3;
                            int in_v4 = B * in0->H * in0->W * C8;
                            k_col2im_vec4_h<<<(in_v4 + 255) / 256, 256, 0, rt->stream>>>(
                                (const uint4*)rt->d_col_ws, (uint4*)din, B, in0->H, in0->W, C8,
                                n->H, n->W, kh, st, pad);
                        } else {
                            int in_elems = B * in0->H * in0->W * in0->C;
                            k_col2im_general_h<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                                rt->d_col_ws, (__half*)din, B, in0->H, in0->W, in0->C,
                                n->H, n->W, kh, st, pad);
                        }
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
                if (rt->nstate[i].jit_hook_bwd && rt->nstate[i].jit_hook_bwd2) {
                    if (rt->nstate[i].d_dhook_w && !accum_param) {
                        CUDA_CHECK(cudaMemsetAsync(rt->nstate[i].d_dhook_w, 0,
                                                   (size_t)rt->nstate[i].hook_w_len * sizeof(float), rt->stream));
                    }
                    if (rt->nstate[i].d_dhook_w2 && !accum_param) {
                        CUDA_CHECK(cudaMemsetAsync(rt->nstate[i].d_dhook_w2, 0,
                                                   (size_t)rt->nstate[i].hook_w2_len * sizeof(float), rt->stream));
                    }
                    const __half *O_p  = (const __half*)out_act;
                    const __half *dO_p = (const __half*)dout;
                    const float *lse_p = rt->nstate[i].d_save_istd;
                    const float *hw_p  = rt->nstate[i].d_hook_w;
                    const float *hw2_p = rt->nstate[i].d_hook_w2;
                    float *hdw_p       = rt->nstate[i].d_dhook_w;
                    float *hdw2_p      = rt->nstate[i].d_dhook_w2;
                    int qh = n->q_heads, kvh = n->kv_heads, caus = n->causal;
                    float scap = n->attn_softcap;
                    int win = n->sliding_window, w2d = n->window_2d, gw = n->W;
                    // The v2 dQ signature appends a single argument. The driver
                    // reads the parameter count encoded in the loaded function.
                    const bool legacy = rt->nstate[i].jit_attn_legacy;
                    void *kargs_q[] = {
                        &Q_p, &K_p, &V_p, &O_p, &dO_p, &lse_p, &hw_p, &hw2_p, &dQ_p, &hdw_p, &hdw2_p,
                        &B, &Seq, &qh, &kvh, &q_stride, &kv_stride,
                        &sc, &caus, &scap, &win, &w2d, &gw, &rt->attn_delta
                    };
                    const int dq_threads = legacy ? 64 : 64 * tkm_jit_query_groups(hd);
                    CU_CHECK(cuLaunchKernel(rt->nstate[i].jit_hook_bwd, grid_q.x, grid_q.y, 1, dq_threads, 1, 1,
                                            0, (CUstream)rt->stream, kargs_q, NULL));
                    const void *row_data = legacy ? (const void*)O_p : (const void*)rt->attn_delta;
                    void *kargs_kv[] = {
                        &Q_p, &K_p, &V_p, &row_data, &dO_p, &lse_p, &hw_p, &hw2_p, &dK_p, &dV_p,
                        &B, &Seq, &qh, &kvh, &q_stride, &kv_stride,
                        &sc, &caus, &scap, &win, &w2d, &gw
                    };
                    // Extra warps split columns, sharing scores in the same CTA.
                    const int dkv_threads = legacy ? 64 : 64 * tkm_jit_dkv_groups(hd);
                    CU_CHECK(cuLaunchKernel(rt->nstate[i].jit_hook_bwd2, grid_kv.x, grid_kv.y, 1, dkv_threads, 1, 1,
                                            0, (CUstream)rt->stream, kargs_kv, NULL));
                    break;
                }
                int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
                if (tkm_gpu_launch_flash_attn_tc_bwd_dq(rt, n, i, Q_p, K_p, V_p,
                                                        (const __half*)out_act, (const __half*)dout, dQ_p,
                                                        grid_q, B, Seq, q_stride, kv_stride, sc)) {
                    tkm_gpu_launch_flash_attn_tc_bwd_dkv(rt, n, i, Q_p, K_p, V_p,
                                                         (const __half*)out_act, (const __half*)dout, dK_p, dV_p,
                                                         grid_kv, B, Seq, q_stride, kv_stride, sc);
                } else {
                    int q_warps  = B * Seq * n->q_heads;
                    int kv_warps = B * Seq * n->kv_heads;
                    int out_stride = n->q_heads * hd;
                    if (spatial_delta_candidate(n, is_bf16)) {
                        k_v12_spatial_attn_bwd_dq_h<2><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, rt->attn_delta);
                        k_v12_spatial_attn_bwd_dkv_h<2><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, rt->attn_delta);
                    } else if (hd <= 128) {
                        k_v12_spatial_attn_bwd_dq_h<4><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, NULL);
                        k_v12_spatial_attn_bwd_dkv_h<4><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, NULL);
                    } else if (hd <= 192) {
                        k_v12_spatial_attn_bwd_dq_h<6><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, NULL);
                        k_v12_spatial_attn_bwd_dkv_h<6><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, NULL);
                    } else {
                        k_v12_spatial_attn_bwd_dq_h<16><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, NULL);
                        k_v12_spatial_attn_bwd_dkv_h<16><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16, n->attn_softcap, NULL);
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
                    (const __half*)out_act, (const __half*)dout, (__half*)din, rows, n->C,
                    (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
                break;
            default: break;
        }
    }
}

void tkm_gpu_execute_backward_pass(TkmRuntime *rt) {
    tkm_gpu_execute_backward_pass_ex(rt, rt->graph.num_nodes - 1, 0);
}

void tkm_gpu_run_optimizer_or_advance_rng(TkmRuntime *rt, int run_opt, int accum_steps, int allow_lr_sched) {
    const TkmGraph *g = &rt->graph;
    if (run_opt) {
        if (rt->total_sgd_elems > 0) {
            int64_t opt_blks64 = (rt->total_sgd_elems + 255) / 256;
            int red_blks = (opt_blks64 > 512) ? 512 : (int)opt_blks64;
            int opt_blks = (opt_blks64 > 65535) ? 65535 : (int)opt_blks64;
            k_opt_reduce_grad_norm<<<red_blks, 256, 0, rt->stream>>>(rt->d_sgd, rt->d_opt_state);
            k_opt_finalize_scale<<<1, 1, 0, rt->stream>>>(
                rt->d_opt_state, g->opt.grad_clip, g->opt.dynamic_loss_scale, accum_steps,
                allow_lr_sched ? rt->d_base_lr : NULL, allow_lr_sched ? rt->d_lr : NULL,
                allow_lr_sched ? (int)g->opt.lr_sched : (int)TKM_LR_NONE,
                g->opt.warmup_steps, g->opt.total_steps, g->opt.min_lr_ratio);
            int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
            if (g->opt.type == OPT_ADAMW) {
                k_tkm_multi_tensor_adamw<<<opt_blks, 256, 0, rt->stream>>>(
                    rt->d_sgd, rt->d_opt_state, rt->d_lr,
                    g->opt.beta1, g->opt.beta2, g->opt.eps, g->opt.weight_decay, rt->d_seed, is_bf16);
            } else {
                k_tkm_multi_tensor_sgd<<<opt_blks, 256, 0, rt->stream>>>(
                    rt->d_sgd, rt->d_opt_state, rt->d_lr,
                    g->opt.momentum, g->opt.weight_decay, rt->d_seed, is_bf16);
            }
        } else {
            k_advance_rng_seed<<<1, 1, 0, rt->stream>>>(rt->d_seed);
        }
    } else {
        k_advance_rng_seed<<<1, 1, 0, rt->stream>>>(rt->d_seed);
    }
}

static void record_step_phase_stream(TkmRuntime *rt, int clear_loss, int zero_params,
                                     int accum_param, int run_opt, int accum_steps) {
    const TkmGraph *g = &rt->graph;
    int B = g->batch_size;

    if (clear_loss)
        CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    CUDA_CHECK(cudaMemsetAsync(rt->d_grad_arena, 0, g->grad_arena_bytes, rt->stream));
    if (zero_params) {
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
    }

    tkm_gpu_execute_forward_pass(rt, 0, B);
    tkm_gpu_execute_backward_pass_ex(rt, g->num_nodes - 1, accum_param);
    tkm_gpu_run_optimizer_or_advance_rng(rt, run_opt, accum_steps, clear_loss);
}

void tkm_gpu_record_full_step_stream(TkmRuntime *rt, int clear_loss) {
    record_step_phase_stream(rt, clear_loss, 1, 0, 1, 1);
}

size_t tkm_gpu_runtime_label_elements(const TkmGraph *g) {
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

static TkmRuntime *tkm_load_buffer_mode(const char *dsl_data, size_t dsl_size, int batch_size, int training_enabled) {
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
    tkm_plan_memory_ex(g, training_enabled);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = training_enabled
        ? tkm_runtime_ignite(g, cuda_src)
        : tkm_runtime_ignite_inference(g, cuda_src);
    free(cuda_src);
    free(dsl_text);
    tkm_graph_free(g);
    free(g);
    return rt;
}

static TkmRuntime *tkm_load_file_mode(const char *tkm_path, int batch_size, int training_enabled) {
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

    TkmRuntime *rt = tkm_load_buffer_mode(dsl, (size_t)sz, batch_size, training_enabled);
    free(dsl);
    return rt;
}

TkmRuntime *tkm_load_string(const char *dsl_text, int batch_size) {
    if (!dsl_text || batch_size <= 0) return NULL;
    return tkm_load_buffer_mode(dsl_text, strlen(dsl_text), batch_size, 1);
}

TkmRuntime *tkm_load_buffer(const char *dsl_data, size_t dsl_size, int batch_size) {
    return tkm_load_buffer_mode(dsl_data, dsl_size, batch_size, 1);
}

TkmRuntime *tkm_load_file(const char *tkm_path, int batch_size) {
    return tkm_load_file_mode(tkm_path, batch_size, 1);
}

TkmRuntime *tkm_load_string_inference(const char *dsl_text, int batch_size) {
    if (!dsl_text || batch_size <= 0) return NULL;
    return tkm_load_buffer_mode(dsl_text, strlen(dsl_text), batch_size, 0);
}

TkmRuntime *tkm_load_buffer_inference(const char *dsl_data, size_t dsl_size, int batch_size) {
    return tkm_load_buffer_mode(dsl_data, dsl_size, batch_size, 0);
}

TkmRuntime *tkm_load_file_inference(const char *tkm_path, int batch_size) {
    return tkm_load_file_mode(tkm_path, batch_size, 0);
}

int tkm_gpu_graph_first_embedding_vocab(const TkmGraph *g) {
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].op == OP_EMBEDDING)
            return g->nodes[i].vocab_size;
    }
    return 0;
}

void tkm_gpu_invalidate_step_graphs(TkmRuntime *rt) {
    if (!rt) return;
    if (rt->graph_captured || rt->accum_first_captured || rt->accum_mid_captured) {
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        if (rt->step_exec)         { cudaGraphExecDestroy(rt->step_exec);         rt->step_exec = NULL; }
        if (rt->step_graph)        { cudaGraphDestroy(rt->step_graph);            rt->step_graph = NULL; }
        if (rt->accum_first_exec)  { cudaGraphExecDestroy(rt->accum_first_exec);  rt->accum_first_exec = NULL; }
        if (rt->accum_first_graph) { cudaGraphDestroy(rt->accum_first_graph);     rt->accum_first_graph = NULL; }
        if (rt->accum_mid_exec)    { cudaGraphExecDestroy(rt->accum_mid_exec);    rt->accum_mid_exec = NULL; }
        if (rt->accum_mid_graph)   { cudaGraphDestroy(rt->accum_mid_graph);       rt->accum_mid_graph = NULL; }
        rt->graph_captured       = 0;
        rt->accum_first_captured = 0;
        rt->accum_mid_captured   = 0;
    }
    rt->grad_accum_idx = 0;
}

void tkm_gpu_stage_step_lr(TkmRuntime *rt, float lr) {
    if (lr != rt->last_lr) {
        rt->last_lr = lr;
        *rt->h_pin_lr = lr;
        CUDA_CHECK(cudaMemcpyAsync(rt->d_base_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        if (rt->graph.opt.lr_sched == TKM_LR_NONE) {
            CUDA_CHECK(cudaMemcpyAsync(rt->d_lr, rt->h_pin_lr, sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        } else {
            k_sync_scheduled_lr<<<1, 1, 0, rt->stream>>>(
                rt->d_opt_state, rt->d_base_lr, rt->d_lr,
                (int)rt->graph.opt.lr_sched, rt->graph.opt.warmup_steps,
                rt->graph.opt.total_steps, rt->graph.opt.min_lr_ratio);
        }
    }
}

void tkm_gpu_launch_training_step_graph(TkmRuntime *rt, const char *label) {
    int K = (rt->graph.opt.grad_accum_steps > 1) ? rt->graph.opt.grad_accum_steps : 1;
    if (K <= 1) {
        if (!rt->graph_captured) {
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            record_step_phase_stream(rt, 1, 1, 0, 1, 1);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
            CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
            rt->graph_captured = 1;
            printf("  [CUDA Graph] Full %s+%s step captured into single cudaGraphExec_t!\n",
                   label ? label : "Fwd+Bwd",
                   rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
        }
        CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));
        rt->grad_accum_idx = 0;
        return;
    }

    int idx = rt->grad_accum_idx;
    if (idx < 0 || idx >= K) idx = 0;
    if (idx == 0) {
        if (!rt->accum_first_captured) {
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            record_step_phase_stream(rt, 1, 1, 0, 0, K);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->accum_first_graph));
            CUDA_CHECK(tkm_graph_instantiate(&rt->accum_first_exec, rt->accum_first_graph));
            rt->accum_first_captured = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(rt->accum_first_exec, rt->stream));
    } else if (idx < K - 1) {
        if (!rt->accum_mid_captured) {
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            record_step_phase_stream(rt, 1, 0, 1, 0, K);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->accum_mid_graph));
            CUDA_CHECK(tkm_graph_instantiate(&rt->accum_mid_exec, rt->accum_mid_graph));
            rt->accum_mid_captured = 1;
        }
        CUDA_CHECK(cudaGraphLaunch(rt->accum_mid_exec, rt->stream));
    } else {
        if (!rt->graph_captured) {
            CUDA_CHECK(cudaStreamSynchronize(rt->stream));
            CUDA_CHECK(cudaStreamBeginCapture(rt->stream, cudaStreamCaptureModeGlobal));
            record_step_phase_stream(rt, 1, 0, 1, 1, K);
            CUDA_CHECK(cudaStreamEndCapture(rt->stream, &rt->step_graph));
            CUDA_CHECK(tkm_graph_instantiate(&rt->step_exec, rt->step_graph));
            rt->graph_captured = 1;
            printf("  [CUDA Graph] GradAccum(x%d) %s+%s graphs captured into cudaGraphExec_t!\n",
                   K, label ? label : "Fwd+Bwd",
                   rt->graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
        }
        CUDA_CHECK(cudaGraphLaunch(rt->step_exec, rt->stream));
    }
    rt->grad_accum_idx = (idx + 1) % K;
}

int tkm_runtime_set_grad_accum_steps(TkmRuntime *rt, int accum_steps) {
    if (!rt || !rt->training_enabled || accum_steps < 1) return 0;
    TKM_SET_DEV(rt);
    if (rt->graph.opt.grad_accum_steps != accum_steps) {
        tkm_gpu_invalidate_step_graphs(rt);
        rt->graph.opt.grad_accum_steps = accum_steps;
    }
    rt->grad_accum_idx = 0;
    return 1;
}

int tkm_runtime_get_grad_accum_index(const TkmRuntime *rt) {
    return rt ? rt->grad_accum_idx : 0;
}

int tkm_runtime_set_lr_schedule(TkmRuntime *rt, TkmLrSchedType sched,
                                int warmup_steps, int total_steps, float min_lr_ratio) {
    if (!rt || !rt->training_enabled) return 0;
    if (sched < TKM_LR_NONE || sched > TKM_LR_CONSTANT_WARMUP) return 0;
    if (warmup_steps < 0 || total_steps < 0) return 0;
    if (!isfinite(min_lr_ratio) || min_lr_ratio < 0.0f || min_lr_ratio > 1.0f) return 0;
    TKM_SET_DEV(rt);
    if ((sched == TKM_LR_COSINE || sched == TKM_LR_LINEAR) && total_steps <= warmup_steps) {
        fprintf(stderr, "[TKM Warning] tkm_runtime_set_lr_schedule: total_steps (%d) <= warmup_steps (%d) for %s schedule; LR will remain at peak after warmup.\n",
                total_steps, warmup_steps, sched == TKM_LR_COSINE ? "cosine" : "linear");
    }
    tkm_gpu_invalidate_step_graphs(rt);
    rt->graph.opt.lr_sched     = sched;
    rt->graph.opt.warmup_steps = warmup_steps;
    rt->graph.opt.total_steps  = total_steps;
    rt->graph.opt.min_lr_ratio = min_lr_ratio;
    rt->last_lr = -1.0f;
    k_sync_scheduled_lr<<<1, 1, 0, rt->stream>>>(
        rt->d_opt_state, rt->d_base_lr, rt->d_lr,
        (int)sched, warmup_steps, total_steps, min_lr_ratio);
    return 1;
}

float tkm_runtime_get_current_lr(TkmRuntime *rt) {
    if (!rt || !rt->d_lr) return 0.0f;
    TKM_SET_DEV(rt);
    float h_lr = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&h_lr, rt->d_lr, sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return h_lr;
}

void tkm_gpu_ensure_step_label_mode(TkmRuntime *rt, int want_i32) {
    if (rt->use_i32_labels != want_i32) {
        rt->use_i32_labels = want_i32;
        tkm_gpu_invalidate_step_graphs(rt);
    }
}

float tkm_runtime_step(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, float lr) {
    if (!rt || !rt->training_enabled) return 0.0f;
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    tkm_gpu_ensure_step_label_mode(rt, 0);
    int B = rt->graph.batch_size;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;

    tkm_gpu_stage_step_lr(rt, lr);
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems, is_bf16);
        int emb_v = tkm_gpu_graph_first_embedding_vocab(&rt->graph);
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_elems, emb_v);
        }
    }
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels, tkm_gpu_runtime_label_elements(&rt->graph) * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
    }

    tkm_gpu_launch_training_step_graph(rt, "Fwd+Bwd");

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
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    tkm_gpu_ensure_step_label_mode(rt, 1);
    int B = rt->graph.batch_size;
    int in_elems = B * rt->graph.nodes[0].H * rt->graph.nodes[0].W * rt->graph.nodes[0].C;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;

    tkm_gpu_stage_step_lr(rt, lr);
    if (h_input) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float), cudaMemcpyHostToDevice, rt->stream));
        k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems, is_bf16);
        int emb_v = tkm_gpu_graph_first_embedding_vocab(&rt->graph);
        if (emb_v > 0) {
            k_f32_to_i32_clamp<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
                rt->d_input_f32, rt->d_tokens_i32, in_elems, emb_v);
        }
    }
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, tkm_gpu_runtime_label_elements(&rt->graph) * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }

    tkm_gpu_launch_training_step_graph(rt, "Fwd+Bwd (i32)");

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
    CUDA_CHECK(cudaSetDevice(rt->device_id));
    tkm_gpu_ensure_step_label_mode(rt, 1);
    size_t tok_elems = (size_t)rt->graph.batch_size * rt->graph.nodes[0].H * rt->graph.nodes[0].W;

    tkm_gpu_stage_step_lr(rt, lr);
    CUDA_CHECK(cudaMemcpyAsync(rt->d_tokens_i32, h_tokens, tok_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    if (h_labels) {
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels_i32, h_labels, tkm_gpu_runtime_label_elements(&rt->graph) * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
    }

    tkm_gpu_launch_training_step_graph(rt, "Token-LM Fwd+Bwd");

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

    CUDA_CHECK(cudaSetDevice(rt->device_id));
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(rt->d_input_f32, h_input, (size_t)in_elems * sizeof(float),
                               cudaMemcpyHostToDevice, rt->stream));
    k_f32_to_f16<<<(in_elems + 255) / 256, 256, 0, rt->stream>>>(
        rt->d_input_f32, (__half*)(rt->d_arena + g->nodes[0].out_offset), in_elems, is_bf16);
    tkm_gpu_execute_forward_pass(rt, 1, B);
    CUDA_CHECK(cudaMemcpyAsync(host_output, rt->d_arena + output->out_offset,
                               output_elems * sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (is_bf16) {
        const uint16_t *b_out = (const uint16_t*)host_output;
        for (size_t i = 0; i < output_elems; i++) h_output[i] = tkm_bf16_bits_to_f32(b_out[i]);
    } else {
        for (size_t i = 0; i < output_elems; i++) h_output[i] = __half2float(host_output[i]);
    }
    free(host_output);
    return output_elems;
}

/* Evaluate single scalar loss of current state on GPU */
float tkm_eval_current_loss(TkmRuntime *rt) {
    if (!rt) return 0.0f;
    TKM_SET_DEV(rt);
    CUDA_CHECK(cudaMemsetAsync(rt->d_loss_buf, 0, sizeof(float), rt->stream));
    tkm_gpu_execute_forward_pass(rt, 0, rt->graph.batch_size);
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
    TKM_SET_DEV(rt);
    __half *ptr = (__half*)(rt->d_arena + n->out_offset);
    k_perturb_f16<<<1, 1, 0, rt->stream>>>(ptr, elem_idx, delta, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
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
    TKM_SET_DEV(rt);
    __half val_h;
    CUDA_CHECK(cudaMemcpyAsync(&val_h, (__half*)(rt->d_grad_arena + n->grad_offset) + elem_idx, sizeof(__half), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (rt->compute_dtype == TKM_DTYPE_BF16) {
        uint16_t b16 = 0;
        memcpy(&b16, &val_h, 2);
        uint32_t u = ((uint32_t)b16) << 16;
        float f = 0.0f;
        memcpy(&f, &u, 4);
        return f;
    }
    return __half2float(val_h);
}

int tkm_runtime_eval(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, int count) {
    if (!rt || !h_input || !h_labels || count <= 0) return 0;
    TKM_SET_DEV(rt);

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
            rt->d_input_f32, (__half*)(rt->d_arena + rt->graph.nodes[0].out_offset), in_elems,
            (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
        CUDA_CHECK(cudaMemcpyAsync(rt->d_labels, h_labels + offset, (size_t)valid_examples * sizeof(uint8_t), cudaMemcpyHostToDevice, rt->stream));
        if (valid_examples < B) {
            CUDA_CHECK(cudaMemsetAsync(rt->d_labels + valid_examples, 0,
                                       (size_t)(B - valid_examples) * sizeof(uint8_t), rt->stream));
        }
        tkm_gpu_execute_forward_pass(rt, 1, valid_examples);
    }
    CUDA_CHECK(cudaMemcpyAsync(&total_correct, rt->d_corr_buf, sizeof(int), cudaMemcpyDeviceToHost, rt->stream));
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return total_correct;
}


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
            k_f16_to_f32<<<(n + 255) / 256, 256, 0, rt->stream>>>(rt->h_sgd.fp16_w[i], d_tmp, (int)n,
                                                                   (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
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
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        if (rt->h_sgd.master[i]) {
            CUDA_CHECK(cudaMemcpy(rt->h_sgd.master[i], h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
            if (rt->h_sgd.fp16_w[i]) {
                k_f32_to_f16<<<(n + 255) / 256, 256>>>(rt->h_sgd.master[i], rt->h_sgd.fp16_w[i], n, is_bf16);
            }
        } else if (rt->h_sgd.fp16_w[i]) {
            float *d_tmp = NULL;
            CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_tmp, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
            k_f32_to_f16<<<(n + 255) / 256, 256>>>(d_tmp, rt->h_sgd.fp16_w[i], n, is_bf16);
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
    printf("  [TKM I/O] Saved %d learnable tensors (%lld params) to '%s'\n",
           rt->h_sgd.count, (long long)rt->total_sgd_elems, bin_path);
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
        printf("  [TKM I/O] Loaded %d learnable tensors (%lld params) from '%s'\n",
               rt->h_sgd.count, (long long)rt->total_sgd_elems, bin_path);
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

    if (ds->sample_elems == 0 ||
        num_samples > SIZE_MAX / ds->sample_elems ||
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
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        __half *h_images_h = (__half*)malloc(num_samples * ds->sample_elems * sizeof(__half));
        if (!h_images_h) { tkm_dataset_free(ds); return NULL; }
        if (is_bf16) {
            __nv_bfloat16 *h_bf16 = (__nv_bfloat16*)h_images_h;
            for (size_t i = 0; i < num_samples * ds->sample_elems; i++)
                h_bf16[i] = __float2bfloat16(h_images[i]);
        } else {
            for (size_t i = 0; i < num_samples * ds->sample_elems; i++)
                h_images_h[i] = __float2half(h_images[i]);
        }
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
        tkm_gpu_record_full_step_stream(rt, 0);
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
                (int)((size_t)rt->graph.batch_size * ds->sample_elems),
                (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
            tkm_gpu_record_full_step_stream(rt, 0);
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


void tkm_runtime_free(TkmRuntime *rt) {
    if (!rt) return;
    (void)cudaSetDevice(rt->device_id);
    cudaStreamSynchronize(rt->stream);
    if (rt->cublas_lt)        cublasLtDestroy(rt->cublas_lt);
    if (rt->d_fp8_act_ws)     cudaFree(rt->d_fp8_act_ws);
    if (rt->d_fp8_act_scale)  cudaFree(rt->d_fp8_act_scale);
    tkm_gpu_free_kv_cache(rt);
    tkm_gpu_free_paged_kv(rt);
    if (rt->nvrtc_mod)    cuModuleUnload(rt->nvrtc_mod);
    tkm_gpu_invalidate_step_graphs(rt);
    if (rt->diff_fwd_exec)   cudaGraphExecDestroy(rt->diff_fwd_exec);
    if (rt->diff_fwd_graph)  cudaGraphDestroy(rt->diff_fwd_graph);
    if (rt->d_arena)          cudaFree(rt->d_arena);
    if (rt->d_grad_arena)     cudaFree(rt->d_grad_arena);
    if (rt->d_ckpt_aux_arena) cudaFree(rt->d_ckpt_aux_arena);
    if (rt->d_input_f32)     cudaFree(rt->d_input_f32);
    if (rt->local_output)    cudaFree(rt->local_output);
    if (rt->local_ready)     cudaEventDestroy(rt->local_ready);
    if (rt->d_tokens_i32)    cudaFree(rt->d_tokens_i32);
    if (rt->d_labels)        cudaFree(rt->d_labels);
    if (rt->d_labels_i32)    cudaFree(rt->d_labels_i32);
    if (rt->d_valid_lbl_cnt) cudaFree(rt->d_valid_lbl_cnt);
    if (rt->d_col_ws)        cudaFree(rt->d_col_ws);
    if (rt->d_w4_dequant_ws) cudaFree(rt->d_w4_dequant_ws);
    if (rt->attn_delta) cudaFree(rt->attn_delta);
    if (rt->d_lora_tmp_ws)   cudaFree(rt->d_lora_tmp_ws);
    if (rt->d_lora_dtmp_ws)  cudaFree(rt->d_lora_dtmp_ws);
    if (rt->d_cublas_ws)     cudaFree(rt->d_cublas_ws);
    if (rt->d_sgd)           cudaFree(rt->d_sgd);
    if (rt->d_sgd_arena)     cudaFree(rt->d_sgd_arena);
    sgd_host_free(&rt->h_sgd);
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
    if (rt->d_base_lr)          cudaFree(rt->d_base_lr);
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
    for (int i = 0; rt->nstate && i < rt->graph.num_nodes; i++) {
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
        if (st->d_gdn_wy_ws)       cudaFree(st->d_gdn_wy_ws);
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
            if (st->d_W_fp8)            cudaFree(st->d_W_fp8);
            if (st->d_W_fp8_scale)      cudaFree(st->d_W_fp8_scale);
            if (st->d_W_fp8_row_scales) cudaFree(st->d_W_fp8_row_scales);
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
        if (st->d_bias_h)   cudaFree(st->d_bias_h);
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
        if (st->d_hook_w)   cudaFree(st->d_hook_w);
        if (st->d_vhook_w)  cudaFree(st->d_vhook_w);
        if (st->d_v2hook_w) cudaFree(st->d_v2hook_w);
        if (st->d_dhook_w)  cudaFree(st->d_dhook_w);
        if (st->d_hook_w2)  cudaFree(st->d_hook_w2);
        if (st->d_vhook_w2) cudaFree(st->d_vhook_w2);
        if (st->d_v2hook_w2) cudaFree(st->d_v2hook_w2);
        if (st->d_dhook_w2) cudaFree(st->d_dhook_w2);
        if (!st->save_aliased) {
            if (st->d_save_istd) cudaFree(st->d_save_istd);
            if (st->d_save_xhat) cudaFree(st->d_save_xhat);
            if (st->d_save_mask) cudaFree(st->d_save_mask);
        }
    }
    free(rt->nstate);
    free(rt->fwd_funcs);
    free(rt->bwd_funcs);
    free(rt->h_exec_grp_scratch);
    tkm_graph_free(&rt->graph);
    cublasDestroy(rt->cublas);
    cudaStreamDestroy(rt->stream);
    free(rt);
}

/* v14.2.0 Audit Bridge: Direct kernel-level numerical equivalence between
 * Chunk-wise WY Tensor Core engine and v14.1.1 warp-specialized recurrence. */
extern "C" int tkm_audit_gdn_wy_vs_recur(
    int B, int T, int H, int D,
    float *max_out_err, float *max_dqkv_err, float *max_dba_err, float *max_db_err)
{
    int inner = H * D;
    size_t n_qkv = (size_t)B * (size_t)T * (size_t)(3 * inner);
    size_t n_ba  = (size_t)B * (size_t)T * (size_t)(2 * H);
    size_t n_o   = (size_t)B * (size_t)T * (size_t)inner;
    size_t n_b   = (size_t)(2 * H);

    __half *h_qkv = (__half*)malloc(n_qkv * sizeof(__half));
    __half *h_ba  = (__half*)malloc(n_ba  * sizeof(__half));
    __half *h_do  = (__half*)malloc(n_o   * sizeof(__half));
    float  *h_bba = (float*)malloc(n_b    * sizeof(float));
    __half *h_o_ref    = (__half*)malloc(n_o   * sizeof(__half));
    __half *h_o_wy     = (__half*)malloc(n_o   * sizeof(__half));
    __half *h_dqkv_ref = (__half*)malloc(n_qkv * sizeof(__half));
    __half *h_dqkv_wy  = (__half*)malloc(n_qkv * sizeof(__half));
    __half *h_dba_ref  = (__half*)malloc(n_ba  * sizeof(__half));
    __half *h_dba_wy   = (__half*)malloc(n_ba  * sizeof(__half));
    float  *h_db_ref   = (float*)malloc(n_b    * sizeof(float));
    float  *h_db_wy    = (float*)malloc(n_b    * sizeof(float));

    for (size_t i = 0; i < n_qkv; i++) h_qkv[i] = __float2half(0.35f * sinf((float)(i + 1) * 0.173f));
    for (size_t i = 0; i < n_ba;  i++) h_ba[i]  = __float2half(0.45f * cosf((float)(i + 3) * 0.211f));
    for (size_t i = 0; i < n_o;   i++) h_do[i]  = __float2half(0.30f * sinf((float)(i + 7) * 0.137f));
    for (int h = 0; h < H; h++) { h_bba[h] = -0.8f + 0.1f * h; h_bba[H + h] = 1.6f - 0.15f * h; }

    __half *d_qkv, *d_ba, *d_do, *d_o_ref, *d_o_wy, *d_dqkv_ref, *d_dqkv_wy, *d_dba_ref, *d_dba_wy;
    float  *d_bba, *d_db_ref, *d_db_wy, *d_chk, *d_cws, *d_wy_ws;
    int num_chk = (T + TKM_GDN_CHK - 1) / TKM_GDN_CHK;
    size_t wy_bytes = tkm_gdn_wy_workspace_bytes(B, T, H, D, 1);

    CUDA_CHECK(cudaMalloc(&d_qkv,      n_qkv * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ba,       n_ba  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_do,       n_o   * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_bba,      n_b   * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_ref,    n_o   * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o_wy,     n_o   * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dqkv_ref, n_qkv * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dqkv_wy,  n_qkv * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dba_ref,  n_ba  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dba_wy,   n_ba  * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_db_ref,   n_b   * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_db_wy,    n_b   * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_chk,      (size_t)B * (size_t)num_chk * (size_t)H * (size_t)D * (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cws,      (size_t)B * (size_t)H * (size_t)TKM_GDN_CHK * (size_t)D * (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wy_ws,    wy_bytes));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv, n_qkv * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ba,  h_ba,  n_ba  * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_do,  h_do,  n_o   * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bba, h_bba, n_b   * sizeof(float),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_db_ref, 0, n_b * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_db_wy,  0, n_b * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_wy_ws,  0, wy_bytes));

    /* Reference: Recurrence Fwd + Bwd */
    launch_gdn_recur_fwd(d_qkv, d_ba, d_bba, d_o_ref, NULL, NULL, d_chk, NULL, NULL, B, T, T, H, D, 0, 0);
    launch_gdn_recur_bwd(d_qkv, d_ba, d_bba, d_do, d_chk, d_cws, d_dqkv_ref, d_dba_ref, d_db_ref, B, T, H, D, 0);

    /* Candidate: Chunk-wise WY Fwd + Bwd */
    tkm_gdn_chunk_wy_fwd(d_qkv, d_ba, d_bba, d_o_wy, d_wy_ws, 0, 1, B, T, H, D, 0, 0);
    tkm_gdn_chunk_wy_bwd(d_qkv, d_do, d_dqkv_wy, d_dba_wy, d_db_wy, d_wy_ws, 0, B, T, H, D, 0, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_o_ref,    d_o_ref,    n_o   * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o_wy,     d_o_wy,     n_o   * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dqkv_ref, d_dqkv_ref, n_qkv * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dqkv_wy,  d_dqkv_wy,  n_qkv * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dba_ref,  d_dba_ref,  n_ba  * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dba_wy,   d_dba_wy,   n_ba  * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_db_ref,   d_db_ref,   n_b   * sizeof(float),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_db_wy,    d_db_wy,    n_b   * sizeof(float),  cudaMemcpyDeviceToHost));

    float eo = 0.0f, eq = 0.0f, eb = 0.0f, ed = 0.0f;
    for (size_t i = 0; i < n_o;   i++) { float d = fabsf(__half2float(h_o_wy[i])    - __half2float(h_o_ref[i]));    if (d > eo) eo = d; }
    for (size_t i = 0; i < n_qkv; i++) { float d = fabsf(__half2float(h_dqkv_wy[i]) - __half2float(h_dqkv_ref[i])); if (d > eq) eq = d; }
    for (size_t i = 0; i < n_ba;  i++) { float d = fabsf(__half2float(h_dba_wy[i])  - __half2float(h_dba_ref[i]));  if (d > eb) eb = d; }
    for (size_t i = 0; i < n_b;   i++) {
        float denom = fmaxf(1.0f, fabsf(h_db_ref[i]));
        float d = fabsf(h_db_wy[i] - h_db_ref[i]) / denom;
        if (d > ed) ed = d;
    }
    if (max_out_err)  *max_out_err  = eo;
    if (max_dqkv_err) *max_dqkv_err = eq;
    if (max_dba_err)  *max_dba_err  = eb;
    if (max_db_err)   *max_db_err   = ed;

    cudaFree(d_qkv); cudaFree(d_ba); cudaFree(d_do); cudaFree(d_bba);
    cudaFree(d_o_ref); cudaFree(d_o_wy); cudaFree(d_dqkv_ref); cudaFree(d_dqkv_wy);
    cudaFree(d_dba_ref); cudaFree(d_dba_wy); cudaFree(d_db_ref); cudaFree(d_db_wy);
    cudaFree(d_chk); cudaFree(d_cws); cudaFree(d_wy_ws);
    free(h_qkv); free(h_ba); free(h_do); free(h_bba);
    free(h_o_ref); free(h_o_wy); free(h_dqkv_ref); free(h_dqkv_wy);
    free(h_dba_ref); free(h_dba_wy); free(h_db_ref); free(h_db_wy);
    return 0;
}

