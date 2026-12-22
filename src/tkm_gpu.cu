// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_gpu.cu -- Core GPU Runtime Lifecycle, Graph Execution & Optimizer Engine */
#include "tkm_gpu_internal.cuh"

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


template <typename T>
struct TkmWmmaActTrait {
    using type = __half;
    static constexpr bool supported = true;
};
template <>
struct TkmWmmaActTrait<__nv_bfloat16> {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    using type = __half;
    static constexpr bool supported = false;
#else
    using type = __nv_bfloat16;
    static constexpr bool supported = true;
#endif
};

template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(64, 4)
void k_gqa_flash_attn_tc_fwd(const ActT * __restrict__ Q_ptr,
                             const ActT * __restrict__ K_ptr,
                             const ActT * __restrict__ V_ptr,
                             ActT * __restrict__ out,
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

    static_assert(sizeof(ActT) == 2 && alignof(ActT) >= 2, "ActT must be 16-bit half/bf16 for 32-bit vectorized loads");
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    alignas(4) __shared__ WmmaT  s_q[32][HEAD_PAD];
    alignas(4) __shared__ WmmaT  s_k[16][HEAD_PAD];
    alignas(4) __shared__ WmmaT  s_v[16][HEAD_PAD];
    __shared__ float  s_scores[2][16][SMEM_PAD_16];
    alignas(4) __shared__ WmmaT  s_p[2][16][SMEM_PAD_16];
    __shared__ float  s_out[2][16][HEAD_PAD];

    const ActT *b_q   = Q_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const ActT *b_k   = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v   = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT       *b_out = out   + (size_t)b * Seq * out_stride;

    for (int i = tid * 2; i < 32 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = q_blk * 32 + r;
        if (g_r < Seq) {
            *reinterpret_cast<uint32_t*>(&s_q[r][c]) =
                *reinterpret_cast<const uint32_t*>(&b_q[(size_t)g_r * q_row_stride + c]);
        } else {
            *reinterpret_cast<uint32_t*>(&s_q[r][c]) = 0u;
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> frag_q[HEAD_DIM / 16];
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
                *reinterpret_cast<uint32_t*>(&s_k[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                *reinterpret_cast<uint32_t*>(&s_v[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_v[(size_t)g_r * kv_row_stride + c]);
            } else {
                *reinterpret_cast<uint32_t*>(&s_k[r][c]) = 0u;
                *reinterpret_cast<uint32_t*>(&s_v[r][c]) = 0u;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s;
        wmma::fill_fragment(frag_s, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_k;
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
                s_p[warp_id][lane][c] = tkm_from_float<WmmaT>(p);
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

        wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> frag_p;
        wmma::load_matrix_sync(frag_p, &s_p[warp_id][0][0], SMEM_PAD_16);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM / 16; d++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_o;
            wmma::load_matrix_sync(frag_o, &s_out[warp_id][0][d * 16], HEAD_PAD, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> frag_v;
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
        ActT *dst_row = b_out + (size_t)(q_base + lane) * out_stride + q_h * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d += 2) {
            dst_row[d]     = tkm_from_float<ActT>(s_out[warp_id][lane][d] * inv_l);
            dst_row[d + 1] = tkm_from_float<ActT>(s_out[warp_id][lane][d + 1] * inv_l);
        }
    }
}

/* Pass 1 of GQA FlashAttention-2 Backward: Query-Centric Exact dQ (Zero Atomics) */
template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(64, 4)
void k_gqa_flash_attn_tc_bwd_dq(const ActT * __restrict__ Q_ptr,
                                const ActT * __restrict__ K_ptr,
                                const ActT * __restrict__ V_ptr,
                                const ActT * __restrict__ out,
                                const ActT * __restrict__ dout,
                                const float * __restrict__ save_lse,
                                ActT * __restrict__ dQ_ptr,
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

    static_assert(sizeof(ActT) == 2 && alignof(ActT) >= 2, "ActT must be 16-bit half/bf16 for 32-bit vectorized loads");
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    alignas(4) __shared__ WmmaT  s_q[32][HEAD_PAD];
    alignas(4) __shared__ WmmaT  s_do[32][HEAD_PAD];
    alignas(4) __shared__ WmmaT  s_k[16][HEAD_PAD];
    alignas(4) __shared__ WmmaT  s_v[16][HEAD_PAD];
    __shared__ float  s_s[2][16][SMEM_PAD_16];
    __shared__ float  s_dp[2][16][SMEM_PAD_16];
    alignas(4) __shared__ WmmaT  s_ds[2][16][SMEM_PAD_16];
    alignas(4) __shared__ WmmaT  s_dq_h[2][16][HEAD_PAD];

    const ActT *b_q    = Q_ptr  + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const ActT *b_k    = K_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v    = V_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_out  = out    + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    const ActT *b_dout = dout   + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    ActT       *b_dq   = dQ_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;

    for (int i = tid * 2; i < 32 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = q_blk * 32 + r;
        if (g_r < Seq) {
            *reinterpret_cast<uint32_t*>(&s_q[r][c]) =
                *reinterpret_cast<const uint32_t*>(&b_q[(size_t)g_r * q_row_stride + c]);
            *reinterpret_cast<uint32_t*>(&s_do[r][c]) =
                *reinterpret_cast<const uint32_t*>(&b_dout[(size_t)g_r * out_stride + c]);
        } else {
            *reinterpret_cast<uint32_t*>(&s_q[r][c])  = 0u;
            *reinterpret_cast<uint32_t*>(&s_do[r][c]) = 0u;
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> frag_q[HEAD_DIM / 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> frag_do[HEAD_DIM / 16];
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
        const ActT *o_ptr  = b_out  + (size_t)(q_base + lane) * out_stride;
        const ActT *do_ptr = b_dout + (size_t)(q_base + lane) * out_stride;
        float sum_d = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) sum_d += tkm_to_float<ActT>(o_ptr[d]) * tkm_to_float<ActT>(do_ptr[d]);
        D_row = sum_d;
    }

    for (int kv_base = 0; kv_base < Seq; kv_base += 16) {
        for (int i = tid * 2; i < 16 * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM, c = i % HEAD_DIM;
            int g_r = kv_base + r;
            if (g_r < Seq) {
                *reinterpret_cast<uint32_t*>(&s_k[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                *reinterpret_cast<uint32_t*>(&s_v[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_v[(size_t)g_r * kv_row_stride + c]);
            } else {
                *reinterpret_cast<uint32_t*>(&s_k[r][c]) = 0u;
                *reinterpret_cast<uint32_t*>(&s_v[r][c]) = 0u;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s, frag_dp;
        wmma::fill_fragment(frag_s, 0.0f);
        wmma::fill_fragment(frag_dp, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_kt, frag_vt;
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
                s_ds[warp_id][lane][c] = tkm_from_float<WmmaT>(ds_ij);
            }
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> frag_ds;
        wmma::load_matrix_sync(frag_ds, &s_ds[warp_id][0][0], SMEM_PAD_16);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM / 16; d++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> frag_k_row;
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
                s_dq_h[warp_id][lane][d * 16 + c] = tkm_from_float<WmmaT>(s_s[warp_id][lane][c]);
            }
        }
        __syncwarp();
    }

    if (lane < 16 && (q_base + lane) < Seq) {
        ActT *dq_row = b_dq + (size_t)(q_base + lane) * q_row_stride;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) {
            dq_row[d] = tkm_from_float<ActT>(tkm_to_float<ActT>(dq_row[d]) + tkm_to_float<WmmaT>(s_dq_h[warp_id][lane][d]));
        }
    }
}

/* Pass 2 of GQA FlashAttention-2 Backward: KV-Centric Exact dK & dV with Cross-Group Reduction (Zero Atomics) */
template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(64, 4)
void k_gqa_flash_attn_tc_bwd_dkv(const ActT * __restrict__ Q_ptr,
                                 const ActT * __restrict__ K_ptr,
                                 const ActT * __restrict__ V_ptr,
                                 const ActT * __restrict__ out,
                                 const ActT * __restrict__ dout,
                                 const float * __restrict__ save_lse,
                                 ActT * __restrict__ dK_ptr,
                                 ActT * __restrict__ dV_ptr,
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

    static_assert(sizeof(ActT) == 2 && alignof(ActT) >= 2, "ActT must be 16-bit half/bf16 for 32-bit vectorized loads");
    using WmmaT = typename TkmWmmaActTrait<ActT>::type;
    if (!TkmWmmaActTrait<ActT>::supported) return;

    alignas(4) __shared__ WmmaT  s_q[16][HEAD_PAD];
    alignas(4) __shared__ WmmaT  s_do[16][HEAD_PAD];
    __shared__ float  s_s[2][16][SMEM_PAD_16];
    __shared__ float  s_dp[2][16][SMEM_PAD_16];
    alignas(4) __shared__ WmmaT  s_pt[2][16][SMEM_PAD_16];
    alignas(4) __shared__ WmmaT  s_dst[2][16][SMEM_PAD_16];
    __shared__ float  s_lse[16];
    __shared__ float  s_D[16];

    const ActT *b_k = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT *b_dk      = dK_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT *b_dv      = dV_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;

    /* Reuse s_q (warp 0) and s_do (warp 1) to stage K_warp and V_warp into register WMMA fragments */
    wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_kt[HEAD_DIM / 16];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_vt[HEAD_DIM / 16];

    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        WmmaT *dst_k = (warp_id == 0) ? &s_q[r][c] : &s_do[r][c];
        if (g_r < Seq) {
            *reinterpret_cast<uint32_t*>(dst_k) = *reinterpret_cast<const uint32_t*>(&b_k[(size_t)g_r * kv_row_stride + c]);
        } else {
            *reinterpret_cast<uint32_t*>(dst_k) = 0u;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        const WmmaT *src_k = (warp_id == 0) ? &s_q[0][ks * 16] : &s_do[0][ks * 16];
        wmma::load_matrix_sync(frag_kt[ks], src_k, HEAD_PAD);
    }
    __syncthreads();

    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        WmmaT *dst_v = (warp_id == 0) ? &s_q[r][c] : &s_do[r][c];
        if (g_r < Seq) {
            *reinterpret_cast<uint32_t*>(dst_v) = *reinterpret_cast<const uint32_t*>(&b_v[(size_t)g_r * kv_row_stride + c]);
        } else {
            *reinterpret_cast<uint32_t*>(dst_v) = 0u;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        const WmmaT *src_v = (warp_id == 0) ? &s_q[0][ks * 16] : &s_do[0][ks * 16];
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
        const ActT *b_q    = Q_ptr + (size_t)b * Seq * q_row_stride + q_h * HEAD_DIM;
        const ActT *b_out  = out   + (size_t)b * Seq * out_stride   + q_h * HEAD_DIM;
        const ActT *b_dout = dout  + (size_t)b * Seq * out_stride   + q_h * HEAD_DIM;

        for (int q_tile = 0; q_tile < Seq; q_tile += 16) {
            if (causal && (q_tile + 15) < (kv_blk * 32)) continue;

            for (int i = tid * 2; i < 16 * HEAD_DIM; i += 128) {
                int r = i / HEAD_DIM, c = i % HEAD_DIM;
                int g_r = q_tile + r;
                if (g_r < Seq) {
                    *reinterpret_cast<uint32_t*>(&s_q[r][c]) =
                        *reinterpret_cast<const uint32_t*>(&b_q[(size_t)g_r * q_row_stride + c]);
                    *reinterpret_cast<uint32_t*>(&s_do[r][c]) =
                        *reinterpret_cast<const uint32_t*>(&b_dout[(size_t)g_r * out_stride + c]);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_q[r][c])  = 0u;
                    *reinterpret_cast<uint32_t*>(&s_do[r][c]) = 0u;
                }
            }
            if (tid < 16) {
                int g_r = q_tile + tid;
                if (g_r < Seq) {
                    s_lse[tid] = save_lse[(b * Q_H + q_h) * Seq + g_r];
                    const ActT *o_p  = b_out  + (size_t)g_r * out_stride;
                    const ActT *do_p = b_dout + (size_t)g_r * out_stride;
                    float sum_d = 0.0f;
                    for (int d = 0; d < HEAD_DIM; d++) sum_d += tkm_to_float<ActT>(o_p[d]) * tkm_to_float<ActT>(do_p[d]);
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
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fq, fdo;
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
                    s_pt[warp_id][lane][r]  = tkm_from_float<WmmaT>(p_rc);
                    s_dst[warp_id][lane][r] = tkm_from_float<WmmaT>(ds_rc);
                }
            }
            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> frag_pt, frag_dst;
            wmma::load_matrix_sync(frag_pt,  &s_pt[warp_id][0][0],  SMEM_PAD_16);
            wmma::load_matrix_sync(frag_dst, &s_dst[warp_id][0][0], SMEM_PAD_16);
            #pragma unroll
            for (int d = 0; d < HEAD_DIM / 16; d++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fq_row, fdo_row;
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
            ActT *dk_row = b_dk + (size_t)k_pos * kv_row_stride + d * 16;
            ActT *dv_row = b_dv + (size_t)k_pos * kv_row_stride + d * 16;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                dk_row[c] = tkm_from_float<ActT>(tkm_to_float<ActT>(dk_row[c]) + s_s[warp_id][lane][c]);
                dv_row[c] = tkm_from_float<ActT>(tkm_to_float<ActT>(dv_row[c]) + s_dp[warp_id][lane][c]);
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
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int t = find_tensor_slot(sgd, idx);
        int local = (int)(idx - sgd->offset[t]);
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
        int maj = 8, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_id);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, device_id);
        rt->sm_arch = maj * 10 + min;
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
    CUDA_CHECK(cudaMalloc(&rt->d_cublas_ws, 8 * 1024 * 1024));
    CUDA_CHECK(cudaMemset(rt->d_cublas_ws, 0, 8 * 1024 * 1024));
    CUBLAS_CHECK(cublasSetWorkspace(rt->cublas, rt->d_cublas_ws, 8 * 1024 * 1024));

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
    /* v14.0.0: Bind Programmable Attention & GatedDeltaNet JIT Hook kernels */
    for (int i = 0; i < g->num_nodes; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->op == OP_GQA_ATTN &&
            (TKM_HAS_HOOK(n->attn_score_spec_id) || TKM_HAS_HOOK(n->attn_mask_spec_id) || TKM_HAS_HOOK(n->attn_norm_spec_id))) {
            char fname[64];
            snprintf(fname, sizeof(fname), "tkm_jit_attn_fwd_n%d", i);
            CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_fwd, rt->nvrtc_mod, fname));
            if (training_enabled) {
                snprintf(fname, sizeof(fname), "tkm_jit_attn_bwd_dq_n%d", i);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_bwd, rt->nvrtc_mod, fname));
                snprintf(fname, sizeof(fname), "tkm_jit_attn_bwd_dkv_n%d", i);
                CU_CHECK(cuModuleGetFunction(&rt->nstate[i].jit_hook_bwd2, rt->nvrtc_mod, fname));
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

void tkm_gpu_exec_fc_or_quant_lora_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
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
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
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
                    rt->d_w4_dequant_ws, rt->act_cuda_type, cur_n,
                    in_ptr, rt->act_cuda_type, K,
                    rt->d_zero, ((__half*)out_ptr) + n0, rt->act_cuda_type, N_out,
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
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_k, b_k, NULL, kv_rows, KV_dim);
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(st->d_cross_v, b_v, NULL, kv_rows, KV_dim);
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
    if (st->d_bias) {
        int tot = q_rows * Q_dim;
        k_add_bias_row_h<<<(tot + 255) / 256, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_bias, d_active_q_rows, q_rows, Q_dim);
    }

    int kv_len_fb = rt->cross_ctx_active ? rt->cross_ctx_len : q_len_cap;
    const int32_t *d_kv_len = rt->cross_ctx_active ? rt->d_cross_ctx_len : NULL;
    if (save_for_bwd || !rt->cross_ctx_active) {
        const __half *ctx_src = rt->cross_ctx_active ? rt->d_cross_ctx_h : (const __half*)in_ptr;
        tkm_gpu_project_cross_kv_node(rt, nid, n, ctx_src, B_run, kv_len_fb);
    }

    int total_warps = q_rows * qh;
    float sc = 1.0f / sqrtf((float)hd);
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (hd <= 128 && !is_bf16) {
        k_cross_attn_fwd_h<<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o,
            save_for_bwd ? st->d_cross_lse : NULL,
            d_active_q_rows, d_kv_len, B_run, q_len_cap, kv_len_fb, qh, kvh, hd, sc);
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
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (hd <= 128 && !is_bf16) {
        k_cross_attn_bwd_dq_h<<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, B_run, q_len, kv_len, qh, kvh, hd, sc);
        k_cross_attn_bwd_dkv_h<<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, B_run, q_len, kv_len, qh, kvh, hd, sc);
    } else if (hd <= 128) {
        k_v12_spatial_attn_bwd_dq_h<4><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16);
        k_v12_spatial_attn_bwd_dkv_h<4><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16);
    } else if (hd <= 192) {
        k_v12_spatial_attn_bwd_dq_h<6><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16);
        k_v12_spatial_attn_bwd_dkv_h<6><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16);
    } else {
        k_v12_spatial_attn_bwd_dq_h<16><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dq, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16);
        k_v12_spatial_attn_bwd_dkv_h<16><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
            st->d_cross_q, st->d_cross_k, st->d_cross_v, st->d_cross_o, st->d_cross_do, st->d_cross_lse,
            st->d_cross_dk, st->d_cross_dv, NULL, B_run, q_len, kv_len, qh, kvh, hd, Q_dim, KV_dim, Q_dim, sc, 0, is_bf16);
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

    if (st->jit_hook_fwd) {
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
    if (st->jit_hook_bwd) {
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

void tkm_gpu_launch_gqa_kvcache_step(TkmRuntime *rt, const TkmNode *n, int slot,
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

void tkm_gpu_exec_fc_or_quant_lora_bwd(TkmRuntime *rt, int nid, const TkmNode *n,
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
            CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                N_out, K, rows, rt->d_one,
                dout, rt->act_cuda_type, N_out, in_act, rt->act_cuda_type, K,
                beta_p, st->d_dW, CUDA_R_32F, N_out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            K, rows, N_out, rt->d_one,
            st->d_W_h, rt->act_cuda_type, N_out, dout, rt->act_cuda_type, N_out,
            rt->d_one, din, rt->act_cuda_type, K,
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
                    int elems = B * n->H * n->W * in0->C;
                    k_im2col_general_h<<<(elems + 255) / 256, 256, 0, rt->stream>>>(
                        (const __half*)in_ptr, rt->d_col_ws, B, in0->H, in0->W, in0->C,
                        n->H, n->W, kh, st, pad);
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
                    CU_CHECK(cuLaunchKernel(rt->nstate[i].jit_hook_fwd, grid.x, grid.y, 1, 64, 1, 1,
                                            0, (CUstream)rt->stream, kargs, NULL));
                    break;
                }
                int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
                if (hd == 64 && is_bf16) {
                    k_gqa_flash_attn_tc_fwd<64, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (__nv_bfloat16*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 80 && is_bf16) {
                    k_gqa_flash_attn_tc_fwd<80, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (__nv_bfloat16*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 96 && is_bf16) {
                    k_gqa_flash_attn_tc_fwd<96, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (__nv_bfloat16*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 128 && is_bf16) {
                    k_gqa_flash_attn_tc_fwd<128, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (__nv_bfloat16*)out_ptr, rt->nstate[i].d_save_istd,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                        sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 64) {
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
                            q_stride, kv_stride, out_stride, sc, is_bf16);
                    } else if (hd <= 192) {
                        k_v12_spatial_attn_fwd_h<6><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc, is_bf16);
                    } else {
                        k_v12_spatial_attn_fwd_h<16><<<(total_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (__half*)out_ptr, lse_p,
                            NULL, NULL, B, Seq, Seq, n->q_heads, n->kv_heads, hd,
                            q_stride, kv_stride, out_stride, sc, is_bf16);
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
                        k_softmax_loss_fwd_bwd_h<<<(cur + 7) / 8, 256, 0, rt->stream>>>(
                            logits_buf,
                            rt->use_i32_labels ? NULL : (rt->d_labels + r0),
                            rt->use_i32_labels ? (rt->d_labels_i32 + r0) : NULL,
                            (!is_eval && rt->use_i32_labels) ? rt->d_valid_lbl_cnt : NULL,
                            (!is_eval && rt->d_opt_state) ? &rt->d_opt_state->loss_scale : NULL,
                            dlogits_buf,
                            rt->d_loss_buf, rt->d_corr_buf, cur, in_cols, is_eval,
                            cur_valid, loss_kind, n->fval, rows, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
                        if (!is_eval && rt->training_enabled && dlogits_buf && head_din) {
                            tkm_gpu_exec_fc_or_quant_lora_bwd(rt, head_id, hn, cur,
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
                    is_eval ? (valid_examples * rows + B - 1) / B : rows, loss_kind, n->fval, rows,
                    (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);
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
                        int out_col_elems = B * n->H * n->W * in0->C;
                        k_im2col_general_h<<<(out_col_elems + 255) / 256, 256, 0, rt->stream>>>(
                            (const __half*)in_act, rt->d_col_ws, B, in0->H, in0->W, in0->C,
                            n->H, n->W, kh, st, pad);
                        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                            N_out, K, rows, rt->d_one,
                            dout, rt->act_cuda_type, N_out, rt->d_col_ws, rt->act_cuda_type, K,
                            conv_beta, rt->nstate[i].d_dW, CUDA_R_32F, N_out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                    if (in0->cat != CAT_COORD) {
                        int in_elems = B * in0->H * in0->W * in0->C;
                        CUBLAS_CHECK(cublasGemmEx(rt->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            K, rows, N_out, rt->d_one,
                            rt->nstate[i].d_W_h, rt->act_cuda_type, N_out, dout, rt->act_cuda_type, N_out,
                            rt->d_zero, rt->d_col_ws, rt->act_cuda_type, K,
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
                    void *kargs_q[] = {
                        &Q_p, &K_p, &V_p, &O_p, &dO_p, &lse_p, &hw_p, &hw2_p, &dQ_p, &hdw_p, &hdw2_p,
                        &B, &Seq, &qh, &kvh, &q_stride, &kv_stride,
                        &sc, &caus, &scap, &win, &w2d, &gw
                    };
                    CU_CHECK(cuLaunchKernel(rt->nstate[i].jit_hook_bwd, grid_q.x, grid_q.y, 1, 64, 1, 1,
                                            0, (CUstream)rt->stream, kargs_q, NULL));
                    void *kargs_kv[] = {
                        &Q_p, &K_p, &V_p, &O_p, &dO_p, &lse_p, &hw_p, &hw2_p, &dK_p, &dV_p,
                        &B, &Seq, &qh, &kvh, &q_stride, &kv_stride,
                        &sc, &caus, &scap, &win, &w2d, &gw
                    };
                    CU_CHECK(cuLaunchKernel(rt->nstate[i].jit_hook_bwd2, grid_kv.x, grid_kv.y, 1, 64, 1, 1,
                                            0, (CUstream)rt->stream, kargs_kv, NULL));
                    break;
                }
                int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
                if (hd == 64 && is_bf16) {
                    k_gqa_flash_attn_tc_bwd_dq<64, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<64, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 80 && is_bf16) {
                    k_gqa_flash_attn_tc_bwd_dq<80, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<80, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 96 && is_bf16) {
                    k_gqa_flash_attn_tc_bwd_dq<96, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<96, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 128 && is_bf16) {
                    k_gqa_flash_attn_tc_bwd_dq<128, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dQ_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                    k_gqa_flash_attn_tc_bwd_dkv<128, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
                        (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                        (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                        rt->nstate[i].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
                        B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                        n->attn_softcap, n->sliding_window, n->window_2d, n->W);
                } else if (hd == 64) {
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
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16);
                        k_v12_spatial_attn_bwd_dkv_h<4><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16);
                    } else if (hd <= 192) {
                        k_v12_spatial_attn_bwd_dq_h<6><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16);
                        k_v12_spatial_attn_bwd_dkv_h<6><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16);
                    } else {
                        k_v12_spatial_attn_bwd_dq_h<16><<<(q_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dQ_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16);
                        k_v12_spatial_attn_bwd_dkv_h<16><<<(kv_warps + 7) / 8, 256, 0, rt->stream>>>(
                            Q_p, K_p, V_p, (const __half*)out_act, (const __half*)dout,
                            rt->nstate[i].d_save_istd, dK_p, dV_p, NULL,
                            B, Seq, Seq, n->q_heads, n->kv_heads, hd, q_stride, kv_stride, out_stride, sc, 1, is_bf16);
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
    float h_lr = 0.0f;
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    CUDA_CHECK(cudaMemcpy(&h_lr, rt->d_lr, sizeof(float), cudaMemcpyDeviceToHost));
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
    __half val_h;
    CUDA_CHECK(cudaMemcpy(&val_h, (__half*)(rt->d_grad_arena + n->grad_offset) + elem_idx, sizeof(__half), cudaMemcpyDeviceToHost));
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

