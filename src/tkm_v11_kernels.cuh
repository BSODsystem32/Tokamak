// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
// src/tkm_v11_kernels.cuh -- Tokamak v11.0.0 CUDA Kernels:
//   1. OP_CONV1D (im2col/col2im + grouped/depthwise + causal stateful ring-buffer)
//   2. OP_CROSS_ATTN (CrossGQA encoder-decoder attention + analytical backward)
//   3. OP_GATED_DELTANET (Gated Delta Rule linear recurrence + 16-step checkpointed adjoint)

#ifndef TKM_V11_KERNELS_CUH
#define TKM_V11_KERNELS_CUH

/* =========================================================================
   1. 1D Convolution (OP_CONV1D) Kernels (Dense, Grouped/Depthwise & Causal State)
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_im2col_1d_h(const __half * __restrict__ src,
                   __half * __restrict__ col,
                   int B, int W_in, int C_in, int W_out, int kw, int st, int pad_l) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B * W_out * C_in;
    if (idx >= total) return;

    int ci = idx % C_in;
    int t  = idx / C_in;
    int ox = t % W_out;
    int b  = t / W_out;

    int row_idx = b * W_out + ox;
    int K_col   = kw * C_in;
    int base_x  = ox * st - pad_l;
    const __half *src_b = src + (size_t)b * (size_t)W_in * (size_t)C_in;
    __half *dst_r = col + (size_t)row_idx * (size_t)K_col;

    for (int kx = 0; kx < kw; kx++) {
        int ix = base_x + kx;
        __half v = (ix >= 0 && ix < W_in) ? src_b[(size_t)ix * (size_t)C_in + (size_t)ci] : __float2half(0.0f);
        dst_r[kx * C_in + ci] = v;
    }
}

__global__ __launch_bounds__(256, 4)
void k_col2im_1d_h(const __half * __restrict__ dcol,
                   __half * __restrict__ din,
                   int B, int W_in, int C_in, int W_out, int kw, int st, int pad_l) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B * W_in * C_in;
    if (idx >= total) return;

    int ci = idx % C_in;
    int t  = idx / C_in;
    int ix = t % W_in;
    int b  = t / W_in;

    int K_col = kw * C_in;
    float sum = __half2float(din[idx]);
    for (int kx = 0; kx < kw; kx++) {
        int num = ix + pad_l - kx;
        if (num >= 0 && (num % st) == 0) {
            int ox = num / st;
            if (ox < W_out) {
                size_t r = (size_t)b * (size_t)W_out + (size_t)ox;
                sum += __half2float(dcol[r * (size_t)K_col + (size_t)(kx * C_in + ci)]);
            }
        }
    }
    din[idx] = __float2half(sum);
}

__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_fwd_h(const __half * __restrict__ X,
                            const __half * __restrict__ W,
                            __half * __restrict__ Y,
                            int B, int W_in, int C_in, int W_out, int C_out,
                            int kw, int st, int pad_l, int groups) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B * W_out * C_out;
    if (idx >= total) return;

    int co = idx % C_out;
    int t  = idx / C_out;
    int ox = t % W_out;
    int b  = t / W_out;

    int Cin_g  = C_in / groups;
    int Cout_g = C_out / groups;
    int g      = co / Cout_g;
    int base_x = ox * st - pad_l;
    const __half *xb = X + (size_t)b * (size_t)W_in * (size_t)C_in + (size_t)(g * Cin_g);

    float acc = 0.0f;
    for (int kx = 0; kx < kw; kx++) {
        int ix = base_x + kx;
        if (ix >= 0 && ix < W_in) {
            const __half *x_frame = xb + (size_t)ix * (size_t)C_in;
            const __half *w_k = W + (size_t)(kx * Cin_g) * (size_t)C_out + (size_t)co;
            for (int ci = 0; ci < Cin_g; ci++) {
                acc = fmaf(__half2float(__ldg(&x_frame[ci])),
                           __half2float(__ldg(&w_k[(size_t)ci * (size_t)C_out])), acc);
            }
        }
    }
    Y[idx] = __float2half(acc);
}

__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_bwd_dx_h(const __half * __restrict__ dY,
                               const __half * __restrict__ W,
                               __half * __restrict__ dX,
                               int B, int W_in, int C_in, int W_out, int C_out,
                               int kw, int st, int pad_l, int groups) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B * W_in * C_in;
    if (idx >= total) return;

    int ci = idx % C_in;
    int t  = idx / C_in;
    int ix = t % W_in;
    int b  = t / W_in;

    int Cin_g   = C_in / groups;
    int Cout_g  = C_out / groups;
    int g       = ci / Cin_g;
    int ci_loc  = ci % Cin_g;
    int co_base = g * Cout_g;

    float acc = __half2float(dX[idx]);
    for (int kx = 0; kx < kw; kx++) {
        int num = ix + pad_l - kx;
        if (num >= 0 && (num % st) == 0) {
            int ox = num / st;
            if (ox < W_out) {
                const __half *dy_r = dY + ((size_t)b * (size_t)W_out + (size_t)ox) * (size_t)C_out + (size_t)co_base;
                const __half *w_r  = W + (size_t)(kx * Cin_g + ci_loc) * (size_t)C_out + (size_t)co_base;
                for (int co_l = 0; co_l < Cout_g; co_l++) {
                    acc = fmaf(__half2float(__ldg(&dy_r[co_l])), __half2float(__ldg(&w_r[co_l])), acc);
                }
            }
        }
    }
    dX[idx] = __float2half(acc);
}

__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_bwd_dw_h(const __half * __restrict__ X,
                               const __half * __restrict__ dY,
                               float * __restrict__ dW,
                               int B, int W_in, int C_in, int W_out, int C_out,
                               int kw, int st, int pad_l, int groups, int accum) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int Cin_g = C_in / groups;
    int total = kw * Cin_g * C_out;
    if (idx >= total) return;

    int co     = idx % C_out;
    int kci    = idx / C_out;
    int ci_loc = kci % Cin_g;
    int kx     = kci / Cin_g;
    int Cout_g = C_out / groups;
    int g      = co / Cout_g;
    int ci     = g * Cin_g + ci_loc;

    float acc = 0.0f;
    for (int b = 0; b < B; b++) {
        const __half *xb  = X  + (size_t)b * (size_t)W_in  * (size_t)C_in;
        const __half *dyb = dY + (size_t)b * (size_t)W_out * (size_t)C_out;
        for (int ox = 0; ox < W_out; ox++) {
            int ix = ox * st - pad_l + kx;
            if (ix >= 0 && ix < W_in) {
                acc = fmaf(__half2float(__ldg(&xb[(size_t)ix * (size_t)C_in + (size_t)ci])),
                           __half2float(__ldg(&dyb[(size_t)ox * (size_t)C_out + (size_t)co])), acc);
            }
        }
    }
    if (accum) dW[idx] += acc;
    else       dW[idx]  = acc;
}

__global__ __launch_bounds__(256, 4)
void k_conv1d_causal_state_fwd_h(const __half * __restrict__ X,
                                 const __half * __restrict__ W,
                                 __half * __restrict__ state_buf,
                                 const int32_t * __restrict__ d_seq_slots,
                                 const int32_t * __restrict__ d_active_len,
                                 __half * __restrict__ Y,
                                 int B_active, int T_run, int T_cap, int C_in, int C_out,
                                 int kw, int groups, int update_state) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int act_t = d_active_len ? *d_active_len : T_run;
    if (act_t > T_run) act_t = T_run;
    int total = B_active * act_t * C_out;
    if (idx >= total) return;

    int co = idx % C_out;
    int rem = idx / C_out;
    int ox = rem % act_t;
    int b  = rem / act_t;

    int slot_b = d_seq_slots ? d_seq_slots[b] : b;
    int hist_len = kw - 1;
    int Cin_g  = C_in / groups;
    int Cout_g = C_out / groups;
    int g      = co / Cout_g;
    int base_x = ox - hist_len;
    const __half *xb = X + (size_t)b * (size_t)T_cap * (size_t)C_in;
    const __half *sb = (state_buf && hist_len > 0)
                       ? (state_buf + (size_t)slot_b * (size_t)hist_len * (size_t)C_in) : NULL;

    float acc = 0.0f;
    for (int kx = 0; kx < kw; kx++) {
        int ix = base_x + kx;
        const __half *frame = NULL;
        if (ix >= 0) {
            frame = xb + (size_t)ix * (size_t)C_in + (size_t)(g * Cin_g);
        } else if (sb) {
            int h_idx = hist_len + ix;
            if (h_idx >= 0 && h_idx < hist_len) {
                frame = sb + (size_t)h_idx * (size_t)C_in + (size_t)(g * Cin_g);
            }
        }
        if (frame) {
            const __half *w_k = W + (size_t)(kx * Cin_g) * (size_t)C_out + (size_t)co;
            for (int ci = 0; ci < Cin_g; ci++) {
                acc = fmaf(__half2float(__ldg(&frame[ci])),
                           __half2float(__ldg(&w_k[(size_t)ci * (size_t)C_out])), acc);
            }
        }
    }
    Y[((size_t)b * (size_t)T_cap + (size_t)ox) * (size_t)C_out + (size_t)co] = __float2half(acc);
    (void)update_state;
}

__global__ __launch_bounds__(256, 4)
void k_conv1d_causal_state_commit_h(const __half * __restrict__ X,
                                    __half * __restrict__ state_buf,
                                    const int32_t * __restrict__ d_seq_slots,
                                    const int32_t * __restrict__ d_emitted_len,
                                    int B_active, int T_run, int T_cap, int C_in, int hist_len) {
    if (!state_buf || hist_len <= 0) return;
    int emit_t = d_emitted_len ? d_emitted_len[0] : T_run;
    if (emit_t <= 0) return;
    if (emit_t > T_cap) emit_t = T_cap;

    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B_active * C_in;
    if (idx >= total) return;

    int ci = idx % C_in;
    int b  = idx / C_in;
    int slot_b = d_seq_slots ? d_seq_slots[b] : b;
    __half *sb = state_buf + (size_t)slot_b * (size_t)hist_len * (size_t)C_in;
    const __half *xb = X + (size_t)b * (size_t)T_cap * (size_t)C_in;

    __half next_vals[16];
    int cap_h = (hist_len <= 16) ? hist_len : 16;
    for (int h = 0; h < cap_h; h++) {
        int src_pos = emit_t - cap_h + h;
        if (src_pos >= 0) {
            next_vals[h] = xb[(size_t)src_pos * (size_t)C_in + (size_t)ci];
        } else {
            int old_h = cap_h + src_pos;
            next_vals[h] = (old_h >= 0 && old_h < cap_h) ? sb[(size_t)old_h * (size_t)C_in + (size_t)ci] : __float2half(0.0f);
        }
    }
    for (int h = 0; h < cap_h; h++) {
        sb[(size_t)h * (size_t)C_in + (size_t)ci] = next_vals[h];
    }
}

/* =========================================================================
   2. Encoder-Decoder Cross-Attention (OP_CROSS_ATTN / CrossGQA) Kernels
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_add_bias_row_h(__half * __restrict__ Y,
                      const float * __restrict__ bias,
                      const int32_t * __restrict__ d_active_rows,
                      int max_rows, int N) {
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = act_rows * N;
    if (idx >= total) return;
    int col = idx % N;
    Y[idx] = __float2half(__half2float(Y[idx]) + bias[col]);
}

__global__ __launch_bounds__(256, 4)
void k_reduce_bias_bwd_h(const __half * __restrict__ dY,
                         float * __restrict__ dbias,
                         int rows, int N, int accum) {
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= N) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; r++) {
        sum += __half2float(__ldg(&dY[(size_t)r * (size_t)N + (size_t)col]));
    }
    if (accum) dbias[col] += sum;
    else       dbias[col]  = sum;
}

__global__ __launch_bounds__(256, 4)
void k_cross_attn_fwd_h(const __half * __restrict__ Q,
                        const __half * __restrict__ K_enc,
                        const __half * __restrict__ V_enc,
                        __half * __restrict__ Out,
                        float * __restrict__ lse_out,
                        const int32_t * __restrict__ d_active_q_rows,
                        const int32_t * __restrict__ d_kv_len,
                        int B, int q_len_cap, int kv_len_fallback,
                        int q_heads, int kv_heads, int hd, float scale) {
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

    int kv_len = d_kv_len ? *d_kv_len : kv_len_fallback;
    if (kv_len <= 0) kv_len = kv_len_fallback;

    int qh = warp_global % q_heads;
    int tq = warp_global / q_heads;
    int qi = tq % q_len;
    int b  = tq / q_len;

    int kvh = qh / (q_heads / kv_heads);
    int q_stride  = q_heads * hd;
    int kv_stride = kv_heads * hd;
    const __half *q_vec = Q + ((size_t)b * (size_t)q_len_cap + (size_t)qi) * (size_t)q_stride + (size_t)(qh * hd);
    const __half *kb    = K_enc + (size_t)b * (size_t)kv_len * (size_t)kv_stride + (size_t)(kvh * hd);
    const __half *vb    = V_enc + (size_t)b * (size_t)kv_len * (size_t)kv_stride + (size_t)(kvh * hd);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        if (d < hd) q_reg[c] = __half2float(__ldg(&q_vec[d]));
    }

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    for (int kj = 0; kj < kv_len; kj++) {
        const __half *k_vec = kb + (size_t)kj * (size_t)kv_stride;
        const __half *v_vec = vb + (size_t)kj * (size_t)kv_stride;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < hd) dot = fmaf(q_reg[c], __half2float(__ldg(&k_vec[d])), dot);
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, sh);
        }
        float score = dot * scale;
        float m_new = fmaxf(m_prev, score);
        float alpha = __expf(m_prev - m_new);
        float p     = __expf(score - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < hd) o_acc[c] = fmaf(p, __half2float(__ldg(&v_vec[d])), o_acc[c] * alpha);
        }
    }

    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    __half *o_vec = Out + ((size_t)b * (size_t)q_len_cap + (size_t)qi) * (size_t)q_stride + (size_t)(qh * hd);
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        if (d < hd) o_vec[d] = __float2half(o_acc[c] * inv_l);
    }
    if (lse_out && lane == 0) {
        lse_out[((size_t)b * (size_t)q_len_cap + (size_t)qi) * (size_t)q_heads + (size_t)qh] =
            m_prev + logf(fmaxf(l_prev, 1e-30f));
    }
}

__global__ __launch_bounds__(256, 4)
void k_cross_attn_bwd_dq_h(const __half * __restrict__ Q,
                           const __half * __restrict__ K_enc,
                           const __half * __restrict__ V_enc,
                           const __half * __restrict__ Out,
                           const __half * __restrict__ dOut,
                           const float * __restrict__ lse,
                           __half * __restrict__ dQ,
                           int B, int q_len, int kv_len,
                           int q_heads, int kv_heads, int hd, float scale) {
    int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total_warps = B * q_len * q_heads;
    if (warp_global >= total_warps) return;

    int qh  = warp_global % q_heads;
    int tq  = warp_global / q_heads;
    int qi  = tq % q_len;
    int b   = tq / q_len;
    int kvh = qh / (q_heads / kv_heads);

    int q_stride  = q_heads * hd;
    int kv_stride = kv_heads * hd;
    size_t q_off  = ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_stride + (size_t)(qh * hd);
    const __half *q_vec  = Q    + q_off;
    const __half *o_vec  = Out  + q_off;
    const __half *do_vec = dOut + q_off;
    const __half *kb     = K_enc + (size_t)b * (size_t)kv_len * (size_t)kv_stride + (size_t)(kvh * hd);
    const __half *vb     = V_enc + (size_t)b * (size_t)kv_len * (size_t)kv_stride + (size_t)(kvh * hd);

    float q_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float row_D = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        if (d < hd) {
            q_reg[c]  = __half2float(__ldg(&q_vec[d]));
            do_reg[c] = __half2float(__ldg(&do_vec[d]));
            row_D     = fmaf(do_reg[c], __half2float(__ldg(&o_vec[d])), row_D);
        }
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) row_D += __shfl_xor_sync(0xffffffffu, row_D, sh);

    float lse_val = lse[((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_heads + (size_t)qh];
    for (int kj = 0; kj < kv_len; kj++) {
        const __half *k_vec = kb + (size_t)kj * (size_t)kv_stride;
        const __half *v_vec = vb + (size_t)kj * (size_t)kv_stride;
        float dot = 0.0f, dp = 0.0f;
        float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < hd) {
                k_reg[c] = __half2float(__ldg(&k_vec[d]));
                dot = fmaf(q_reg[c], k_reg[c], dot);
                dp  = fmaf(do_reg[c], __half2float(__ldg(&v_vec[d])), dp);
            }
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, sh);
            dp  += __shfl_xor_sync(0xffffffffu, dp, sh);
        }
        float p  = __expf(dot * scale - lse_val);
        float ds = p * (dp - row_D) * scale;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < hd) dq_acc[c] = fmaf(ds, k_reg[c], dq_acc[c]);
        }
    }

    __half *dq_vec = dQ + q_off;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        if (d < hd) dq_vec[d] = __float2half(dq_acc[c]);
    }
}

__global__ __launch_bounds__(256, 4)
void k_cross_attn_bwd_dkv_h(const __half * __restrict__ Q,
                            const __half * __restrict__ K_enc,
                            const __half * __restrict__ V_enc,
                            const __half * __restrict__ Out,
                            const __half * __restrict__ dOut,
                            const float * __restrict__ lse,
                            __half * __restrict__ dK_enc,
                            __half * __restrict__ dV_enc,
                            int B, int q_len, int kv_len,
                            int q_heads, int kv_heads, int hd, float scale) {
    int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total_warps = B * kv_len * kv_heads;
    if (warp_global >= total_warps) return;

    int kvh = warp_global % kv_heads;
    int tk  = warp_global / kv_heads;
    int kj  = tk % kv_len;
    int b   = tk / kv_len;

    int q_per_kv  = q_heads / kv_heads;
    int q_stride  = q_heads * hd;
    int kv_stride = kv_heads * hd;
    size_t kv_off = ((size_t)b * (size_t)kv_len + (size_t)kj) * (size_t)kv_stride + (size_t)(kvh * hd);
    const __half *k_vec = K_enc + kv_off;
    const __half *v_vec = V_enc + kv_off;

    float k_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float v_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float dk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        if (d < hd) {
            k_reg[c] = __half2float(__ldg(&k_vec[d]));
            v_reg[c] = __half2float(__ldg(&v_vec[d]));
        }
    }

    for (int g = 0; g < q_per_kv; g++) {
        int qh = kvh * q_per_kv + g;
        for (int qi = 0; qi < q_len; qi++) {
            size_t q_off = ((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_stride + (size_t)(qh * hd);
            const __half *q_vec  = Q    + q_off;
            const __half *o_vec  = Out  + q_off;
            const __half *do_vec = dOut + q_off;
            float q_reg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
            float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dot = 0.0f, dp = 0.0f, row_D = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane + c * 32;
                if (d < hd) {
                    q_reg[c]  = __half2float(__ldg(&q_vec[d]));
                    do_reg[c] = __half2float(__ldg(&do_vec[d]));
                    dot   = fmaf(q_reg[c], k_reg[c], dot);
                    dp    = fmaf(do_reg[c], v_reg[c], dp);
                    row_D = fmaf(do_reg[c], __half2float(__ldg(&o_vec[d])), row_D);
                }
            }
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
                dot   += __shfl_xor_sync(0xffffffffu, dot, sh);
                dp    += __shfl_xor_sync(0xffffffffu, dp, sh);
                row_D += __shfl_xor_sync(0xffffffffu, row_D, sh);
            }
            float lse_val = lse[((size_t)b * (size_t)q_len + (size_t)qi) * (size_t)q_heads + (size_t)qh];
            float p  = __expf(dot * scale - lse_val);
            float ds = p * (dp - row_D) * scale;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = lane + c * 32;
                if (d < hd) {
                    dk_acc[c] = fmaf(ds, q_reg[c], dk_acc[c]);
                    dv_acc[c] = fmaf(p, do_reg[c], dv_acc[c]);
                }
            }
        }
    }

    __half *dk_vec = dK_enc + kv_off;
    __half *dv_vec = dV_enc + kv_off;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = lane + c * 32;
        if (d < hd) {
            dk_vec[d] = __float2half(dk_acc[c]);
            dv_vec[d] = __float2half(dv_acc[c]);
        }
    }
}

/* =========================================================================
   3. Gated DeltaNet Linear-Recurrent State-Space (OP_GATED_DELTANET) Kernels
   ========================================================================= */
#define TKM_GDN_CHK 16

__device__ __forceinline__ float gdn_block_sum_128(float v, float *s_red) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    if (lane == 0) s_red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float wsum = (lane < 4) ? s_red[lane] : 0.0f;
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
        if (lane == 0) s_red[0] = wsum;
    }
    __syncthreads();
    float total = s_red[0];
    __syncthreads();
    return total;
}

template <int D_FIXED>
__global__ __launch_bounds__(128, 2)
void k_gdn_recur_fwd(const __half * __restrict__ QKV_h,
                     const __half * __restrict__ BA_h,
                     const float * __restrict__ b_ba,
                     __half * __restrict__ Out_h,
                     float * __restrict__ state_inout,
                     float * __restrict__ spec_states_out,
                     float * __restrict__ chk_states,
                     const int32_t * __restrict__ d_active_rows,
                     const int32_t * __restrict__ d_seq_slots,
                     int B, int T_run, int T_cap, int H, int D_arg, int load_state) {
    constexpr int S_CAP = (D_FIXED > 0) ? D_FIXED : 128;
    constexpr int U_FAC = (D_FIXED > 0) ? D_FIXED : 1;
    const int D = (D_FIXED > 0) ? D_FIXED : D_arg;

    __shared__ float s_q[S_CAP];
    __shared__ float s_k[S_CAP];
    __shared__ float s_red[4];

    int bh  = blockIdx.x;
    int b   = bh / H;
    int h   = bh % H;
    int tid = threadIdx.x;
    if (b >= B) return;

    int act_t = T_run;
    if (d_active_rows) {
        int cand = *d_active_rows;
        if (cand > 0 && cand < act_t) act_t = cand;
    }

    int slot_b = d_seq_slots ? d_seq_slots[b] : b;
    size_t head_state_elems = (size_t)D * (size_t)D;
    float *st_ptr = state_inout
        ? (state_inout + ((size_t)slot_b * (size_t)H + (size_t)h) * head_state_elems)
        : NULL;

    float s_col[S_CAP];
    #pragma unroll U_FAC
    for (int i = 0; i < D; i++) {
        s_col[i] = (load_state && st_ptr && tid < D) ? st_ptr[(size_t)i * (size_t)D + (size_t)tid] : 0.0f;
    }

    int inner = H * D;
    float inv_sqrt_d = rsqrtf((float)D);
    float bias_beta  = b_ba ? b_ba[h]     : -1.0f;
    float bias_alpha = b_ba ? b_ba[H + h] :  2.0f;
    int num_chk = (T_cap + TKM_GDN_CHK - 1) / TKM_GDN_CHK;

    for (int t = 0; t < act_t; t++) {
        if (chk_states && (t & (TKM_GDN_CHK - 1)) == 0 && tid < D) {
            int chk_idx = t / TKM_GDN_CHK;
            float *cp = chk_states + (((size_t)b * (size_t)num_chk + (size_t)chk_idx) * (size_t)H + (size_t)h) * head_state_elems;
            #pragma unroll U_FAC
            for (int i = 0; i < D; i++) cp[(size_t)i * (size_t)D + (size_t)tid] = s_col[i];
        }

        size_t row = (size_t)b * (size_t)T_cap + (size_t)t;
        const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);
        float qv = (tid < D) ? __half2float(__ldg(&qkv_r[h * D + tid])) : 0.0f;
        float kv = (tid < D) ? __half2float(__ldg(&qkv_r[inner + h * D + tid])) : 0.0f;
        float vv = (tid < D) ? __half2float(__ldg(&qkv_r[2 * inner + h * D + tid])) : 0.0f;

        float q_sq = gdn_block_sum_128(qv * qv, s_red);
        float k_sq = gdn_block_sum_128(kv * kv, s_red);
        float rq   = rsqrtf(q_sq + 1e-6f);
        float rk   = rsqrtf(k_sq + 1e-6f);

        if (tid < D) {
            s_q[tid] = qv * rq * inv_sqrt_d;
            s_k[tid] = kv * rk;
        }
        __syncthreads();

        float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;
        float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;
        float beta  = 1.0f / (1.0f + __expf(-raw_b));
        float gamma = 1.0f / (1.0f + __expf(-raw_a));

        if (tid < D) {
            float u = 0.0f;
            #pragma unroll U_FAC
            for (int i = 0; i < D; i++) {
                u = fmaf(s_col[i], s_k[i], u);
            }
            u *= gamma;
            float delta = beta * (vv - u);
            float o_val = 0.0f;
            #pragma unroll U_FAC
            for (int i = 0; i < D; i++) {
                float ns = fmaf(gamma, s_col[i], s_k[i] * delta);
                s_col[i] = ns;
                o_val = fmaf(ns, s_q[i], o_val);
            }
            Out_h[row * (size_t)inner + (size_t)(h * D + tid)] = __float2half(o_val);
            if (spec_states_out) {
                float *sp = spec_states_out + (((size_t)t * (size_t)B + (size_t)b) * (size_t)H + (size_t)h) * head_state_elems;
                #pragma unroll U_FAC
                for (int i = 0; i < D; i++) sp[(size_t)i * (size_t)D + (size_t)tid] = s_col[i];
            }
        }
        __syncthreads();
    }

    if (st_ptr && !spec_states_out && tid < D) {
        #pragma unroll U_FAC
        for (int i = 0; i < D; i++) {
            st_ptr[(size_t)i * (size_t)D + (size_t)tid] = s_col[i];
        }
    }
}

static inline void launch_gdn_recur_fwd(
    const __half *QKV_h, const __half *BA_h, const float *b_ba, __half *Out_h,
    float *state_inout, float *spec_states_out, float *chk_states,
    const int32_t *d_active_rows, const int32_t *d_seq_slots,
    int B, int T_run, int T_cap, int H, int D, int load_state, cudaStream_t stream) {
    if (D == 32) {
        k_gdn_recur_fwd<32><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, Out_h, state_inout, spec_states_out, chk_states,
            d_active_rows, d_seq_slots, B, T_run, T_cap, H, D, load_state);
    } else if (D == 64) {
        k_gdn_recur_fwd<64><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, Out_h, state_inout, spec_states_out, chk_states,
            d_active_rows, d_seq_slots, B, T_run, T_cap, H, D, load_state);
    } else if (D == 128) {
        k_gdn_recur_fwd<128><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, Out_h, state_inout, spec_states_out, chk_states,
            d_active_rows, d_seq_slots, B, T_run, T_cap, H, D, load_state);
    } else {
        k_gdn_recur_fwd<0><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, Out_h, state_inout, spec_states_out, chk_states,
            d_active_rows, d_seq_slots, B, T_run, T_cap, H, D, load_state);
    }
}

__global__ __launch_bounds__(256, 4)
void k_gdn_commit_spec_state(float * __restrict__ state_dst,
                             const float * __restrict__ spec_states,
                             const int32_t * __restrict__ d_spec_out_i32,
                             int B, int H, int D, int max_m) {
    int emitted = d_spec_out_i32 ? d_spec_out_i32[0] : 1;
    if (emitted < 1) emitted = 1;
    if (emitted > max_m) emitted = max_m;
    int step_idx = emitted - 1;

    size_t total = (size_t)B * (size_t)H * (size_t)D * (size_t)D;
    size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (idx >= total) return;
    state_dst[idx] = spec_states[(size_t)step_idx * total + idx];
}

template <int D_FIXED>
__global__ __launch_bounds__(128, 2)
void k_gdn_recur_bwd(const __half * __restrict__ QKV_h,
                     const __half * __restrict__ BA_h,
                     const float * __restrict__ b_ba,
                     const __half * __restrict__ dOut_h,
                     const float * __restrict__ chk_states,
                     float * __restrict__ chunk_ws,
                     __half * __restrict__ dQKV_h,
                     __half * __restrict__ dBA_h,
                     float * __restrict__ db_ba,
                     int B, int T, int H, int D_arg) {
    constexpr int S_CAP = (D_FIXED > 0) ? D_FIXED : 128;
    constexpr int U_FAC = (D_FIXED > 0) ? D_FIXED : 1;
    const int D = (D_FIXED > 0) ? D_FIXED : D_arg;

    __shared__ float s_q[S_CAP];
    __shared__ float s_k[S_CAP];
    __shared__ float s_red[4];
    __shared__ float s_dq[4][S_CAP];
    __shared__ float s_dk[4][S_CAP];

    int bh   = blockIdx.x;
    int b    = bh / H;
    int h    = bh % H;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (b >= B) return;

    int inner = H * D;
    float inv_sqrt_d = rsqrtf((float)D);
    float bias_beta  = b_ba ? b_ba[h]     : -1.0f;
    float bias_alpha = b_ba ? b_ba[H + h] :  2.0f;
    int num_chk = (T + TKM_GDN_CHK - 1) / TKM_GDN_CHK;
    size_t head_state_elems = (size_t)D * (size_t)D;

    float ds_col[S_CAP];
    #pragma unroll U_FAC
    for (int i = 0; i < D; i++) ds_col[i] = 0.0f;

    float db_beta_acc  = 0.0f;
    float db_alpha_acc = 0.0f;
    float *my_ws = chunk_ws + (size_t)bh * (size_t)TKM_GDN_CHK * head_state_elems;

    for (int chk = num_chk - 1; chk >= 0; chk--) {
        int t_start = chk * TKM_GDN_CHK;
        int t_end   = t_start + TKM_GDN_CHK;
        if (t_end > T) t_end = T;
        int c_len = t_end - t_start;

        /* Replay 16-step chunk forward into my_ws[t_loc] = S_{t-1} */
        {
            const float *cp = chk_states + (((size_t)b * (size_t)num_chk + (size_t)chk) * (size_t)H + (size_t)h) * head_state_elems;
            if (tid < D) {
                #pragma unroll U_FAC
                for (int i = 0; i < D; i++) {
                    my_ws[(size_t)i * (size_t)D + (size_t)tid] = cp[(size_t)i * (size_t)D + (size_t)tid];
                }
            }
            __syncthreads();

            for (int tl = 0; tl < c_len - 1; tl++) {
                int t = t_start + tl;
                size_t row = (size_t)b * (size_t)T + (size_t)t;
                const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);
                float kv = (tid < D) ? __half2float(__ldg(&qkv_r[inner + h * D + tid])) : 0.0f;
                float vv = (tid < D) ? __half2float(__ldg(&qkv_r[2 * inner + h * D + tid])) : 0.0f;
                float k_sq = gdn_block_sum_128(kv * kv, s_red);
                float rk   = rsqrtf(k_sq + 1e-6f);
                if (tid < D) s_k[tid] = kv * rk;
                __syncthreads();

                float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;
                float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;
                float beta  = 1.0f / (1.0f + __expf(-raw_b));
                float gamma = 1.0f / (1.0f + __expf(-raw_a));

                if (tid < D) {
                    const float *prev_s = my_ws + (size_t)tl * head_state_elems;
                    float       *next_s = my_ws + (size_t)(tl + 1) * head_state_elems;
                    float u = 0.0f;
                    #pragma unroll U_FAC
                    for (int i = 0; i < D; i++) {
                        u = fmaf(prev_s[(size_t)i * (size_t)D + (size_t)tid], s_k[i], u);
                    }
                    u *= gamma;
                    float delta = beta * (vv - u);
                    #pragma unroll U_FAC
                    for (int i = 0; i < D; i++) {
                        float sp = prev_s[(size_t)i * (size_t)D + (size_t)tid];
                        next_s[(size_t)i * (size_t)D + (size_t)tid] = fmaf(gamma, sp, s_k[i] * delta);
                    }
                }
                __syncthreads();
            }
        }

        /* Reverse-time adjoint over t = t_end - 1 .. t_start */
        for (int tl = c_len - 1; tl >= 0; tl--) {
            int t = t_start + tl;
            size_t row = (size_t)b * (size_t)T + (size_t)t;
            const __half *qkv_r = QKV_h + row * (size_t)(3 * inner);
            float qv  = (tid < D) ? __half2float(__ldg(&qkv_r[h * D + tid])) : 0.0f;
            float kv  = (tid < D) ? __half2float(__ldg(&qkv_r[inner + h * D + tid])) : 0.0f;
            float vv  = (tid < D) ? __half2float(__ldg(&qkv_r[2 * inner + h * D + tid])) : 0.0f;
            float doj = (tid < D) ? __half2float(__ldg(&dOut_h[row * (size_t)inner + (size_t)(h * D + tid)])) : 0.0f;

            float q_sq = gdn_block_sum_128(qv * qv, s_red);
            float k_sq = gdn_block_sum_128(kv * kv, s_red);
            float rq   = rsqrtf(q_sq + 1e-6f);
            float rk   = rsqrtf(k_sq + 1e-6f);

            if (tid < D) {
                s_q[tid] = qv * rq * inv_sqrt_d;
                s_k[tid] = kv * rk;
            }
            __syncthreads();

            float raw_b = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)h])) + bias_beta;
            float raw_a = __half2float(__ldg(&BA_h[row * (size_t)(2 * H) + (size_t)(H + h)])) + bias_alpha;
            float beta  = 1.0f / (1.0f + __expf(-raw_b));
            float gamma = 1.0f / (1.0f + __expf(-raw_a));

            const float *prev_s = my_ws + (size_t)tl * head_state_elems;
            float u_j = 0.0f;
            float ddelta_j = 0.0f;
            if (tid < D) {
                #pragma unroll U_FAC
                for (int i = 0; i < D; i++) {
                    float sp = prev_s[(size_t)i * (size_t)D + (size_t)tid];
                    u_j = fmaf(sp, s_k[i], u_j);
                    float g_ij = ds_col[i] + s_q[i] * doj;
                    ddelta_j = fmaf(g_ij, s_k[i], ddelta_j);
                }
                u_j *= gamma;
            }
            float delta_j = (tid < D) ? (beta * (vv - u_j)) : 0.0f;
            float dv_j    = (tid < D) ? (beta * ddelta_j) : 0.0f;
            float du_j    = (tid < D) ? (-beta * ddelta_j) : 0.0f;
            float dbeta_part = (tid < D) ? (ddelta_j * (vv - u_j)) : 0.0f;

            float dgamma_part = 0.0f;
            #pragma unroll U_FAC
            for (int i = 0; i < D; i++) {
                float sp = (tid < D) ? prev_s[(size_t)i * (size_t)D + (size_t)tid] : 0.0f;
                float st_ij = fmaf(gamma, sp, s_k[i] * delta_j);
                float g_ij  = (tid < D) ? (ds_col[i] + s_q[i] * doj) : 0.0f;
                float m_ij  = fmaf(s_k[i], du_j, g_ij);
                if (tid < D) {
                    dgamma_part = fmaf(sp, m_ij, dgamma_part);
                    ds_col[i]   = gamma * m_ij;
                }
                float dq_p = (tid < D) ? (st_ij * doj) : 0.0f;
                float dk_p = (tid < D) ? fmaf(gamma * sp, du_j, g_ij * delta_j) : 0.0f;
                #pragma unroll
                for (int sh = 16; sh >= 1; sh >>= 1) {
                    dq_p += __shfl_xor_sync(0xffffffffu, dq_p, sh);
                    dk_p += __shfl_xor_sync(0xffffffffu, dk_p, sh);
                }
                if (lane == 0) {
                    s_dq[wid][i] = dq_p;
                    s_dk[wid][i] = dk_p;
                }
            }
            __syncthreads();

            float dbeta  = gdn_block_sum_128(dbeta_part, s_red);
            float dgamma = gdn_block_sum_128(dgamma_part, s_red);
            float draw_b = dbeta  * beta  * (1.0f - beta);
            float draw_a = dgamma * gamma * (1.0f - gamma);

            float dq_hat = (tid < D) ? (s_dq[0][tid] + s_dq[1][tid] + s_dq[2][tid] + s_dq[3][tid]) : 0.0f;
            float dk_hat = (tid < D) ? (s_dk[0][tid] + s_dk[1][tid] + s_dk[2][tid] + s_dk[3][tid]) : 0.0f;

            float tdq = (rq * inv_sqrt_d) * dq_hat;
            float tdk = rk * dk_hat;
            float q_dot_tdq = gdn_block_sum_128(qv * tdq, s_red);
            float k_dot_tdk = gdn_block_sum_128(kv * tdk, s_red);

            if (tid < D) {
                float dq_final = tdq - (rq * rq) * q_dot_tdq * qv;
                float dk_final = tdk - (rk * rk) * k_dot_tdk * kv;
                __half *dqkv_r = dQKV_h + row * (size_t)(3 * inner);
                dqkv_r[h * D + tid]             = __float2half(dq_final);
                dqkv_r[inner + h * D + tid]     = __float2half(dk_final);
                dqkv_r[2 * inner + h * D + tid] = __float2half(dv_j);
            }
            if (tid == 0) {
                dBA_h[row * (size_t)(2 * H) + (size_t)h]         = __float2half(draw_b);
                dBA_h[row * (size_t)(2 * H) + (size_t)(H + h)]   = __float2half(draw_a);
                db_beta_acc  += draw_b;
                db_alpha_acc += draw_a;
            }
            __syncthreads();
        }
    }

    if (db_ba && tid == 0) {
        atomicAdd(&db_ba[h],     db_beta_acc);
        atomicAdd(&db_ba[H + h], db_alpha_acc);
    }
}

static inline void launch_gdn_recur_bwd(
    const __half *QKV_h, const __half *BA_h, const float *b_ba, const __half *dOut_h,
    const float *chk_states, float *chunk_ws,
    __half *dQKV_h, __half *dBA_h, float *db_ba,
    int B, int T, int H, int D, cudaStream_t stream) {
    if (D == 32) {
        k_gdn_recur_bwd<32><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, dOut_h, chk_states, chunk_ws, dQKV_h, dBA_h, db_ba, B, T, H, D);
    } else if (D == 64) {
        k_gdn_recur_bwd<64><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, dOut_h, chk_states, chunk_ws, dQKV_h, dBA_h, db_ba, B, T, H, D);
    } else if (D == 128) {
        k_gdn_recur_bwd<128><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, dOut_h, chk_states, chunk_ws, dQKV_h, dBA_h, db_ba, B, T, H, D);
    } else {
        k_gdn_recur_bwd<0><<<B * H, 128, 0, stream>>>(
            QKV_h, BA_h, b_ba, dOut_h, chk_states, chunk_ws, dQKV_h, dBA_h, db_ba, B, T, H, D);
    }
}

/* =========================================================================
   4. v11.0.0 Sparse MoE Upgrades:
      - Token-Grouped Batched GEMM Gather/SwiGLU/Deterministic Combine
      - Shared Expert (Un-gated DeepSeek-style & Sigmoid-gated Qwen2-MoE-style)
      - Exact MoE LoRA / QLoRA Forward & Analytical Backward (FP16 / W8A16 / W4A16)
      - Single-Expert Staged Execution for Pinned Host RAM Offloading
   ========================================================================= */
__global__ __launch_bounds__(256, 4)
void k_moe_group_hist(const int32_t * __restrict__ topk_idx,
                      int32_t * __restrict__ grp_cnt,
                      int total_rk, int E) {
    int rk = blockIdx.x * 256 + threadIdx.x;
    if (rk >= total_rk) return;
    int e = topk_idx[rk];
    if (e >= 0 && e < E) atomicAdd(&grp_cnt[e], 1);
}

__global__ __launch_bounds__(256, 1)
void k_moe_group_scan(int32_t * __restrict__ grp_cnt,
                      int32_t * __restrict__ grp_off,
                      int E) {
    if (threadIdx.x == 0) {
        int acc = 0;
        grp_off[0] = 0;
        for (int e = 0; e < E; e++) {
            acc += grp_cnt[e];
            grp_off[e + 1] = acc;
            grp_cnt[e] = 0;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_group_gather_x(const __half * __restrict__ X,
                          const int32_t * __restrict__ topk_idx,
                          const int32_t * __restrict__ grp_off,
                          int32_t * __restrict__ grp_cnt,
                          int32_t * __restrict__ grp_rk,
                          int32_t * __restrict__ rk_to_pos,
                          __half * __restrict__ grp_x,
                          int rows, int C, int K_top, int E) {
    int rk = blockIdx.x;
    if (rk >= rows * K_top) return;
    __shared__ int s_pos;
    if (threadIdx.x == 0) {
        int e = topk_idx[rk];
        if (e < 0 || e >= E) e = 0;
        int slot = atomicAdd(&grp_cnt[e], 1);
        int pos  = grp_off[e] + slot;
        grp_rk[pos]    = rk;
        rk_to_pos[rk]  = pos;
        s_pos = pos;
    }
    __syncthreads();
    int pos = s_pos;
    int r   = rk / K_top;
    const __half *src = X + (size_t)r * (size_t)C;
    __half       *dst = grp_x + (size_t)pos * (size_t)C;
    for (int c = threadIdx.x; c < C; c += 256) {
        dst[c] = src[c];
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_grouped_swiglu_h(const __half * __restrict__ grp_gu,
                            const int32_t * __restrict__ grp_rk,
                            __half * __restrict__ grp_h,
                            __half * __restrict__ ungrp_h,
                            float * __restrict__ ungrp_uv,
                            int total_rk, int D) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_rk * D) return;
    int pos = idx / D;
    int d   = idx % D;
    float u = __half2float(__ldg(&grp_gu[(size_t)pos * (size_t)(2 * D) + (size_t)d]));
    float v = __half2float(__ldg(&grp_gu[(size_t)pos * (size_t)(2 * D) + (size_t)(D + d)]));
    float sig = 1.0f / (1.0f + __expf(-u));
    __half hv = __float2half((u * sig) * v);
    grp_h[idx] = hv;
    if (ungrp_h || ungrp_uv) {
        int rk = grp_rk[pos];
        if (ungrp_h) ungrp_h[(size_t)rk * (size_t)D + (size_t)d] = hv;
        if (ungrp_uv) {
            ungrp_uv[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = u;
            ungrp_uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = v;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_grouped_combine_h(const __half * __restrict__ grp_y,
                             const int32_t * __restrict__ rk_to_pos,
                             const float * __restrict__ topk_w,
                             __half * __restrict__ Out,
                             float * __restrict__ out_ye,
                             int rows, int C, int K_top) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * C) return;
    int r = idx / C;
    int c = idx % C;
    float total = 0.0f;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int pos = rk_to_pos[rk];
        float yv = __half2float(__ldg(&grp_y[(size_t)pos * (size_t)C + (size_t)c]));
        if (out_ye) out_ye[rk * (size_t)C + (size_t)c] = yv;
        total = fmaf(topk_w[rk], yv, total);
    }
    Out[idx] = __float2half(total);
}

/* --- Shared Expert Kernels --- */
__global__ __launch_bounds__(256, 4)
void k_moe_shared_gate_fwd_h(const __half * __restrict__ X,
                             const __half * __restrict__ w_sh_gate,
                             float * __restrict__ out_gprob,
                             const int32_t * __restrict__ d_active_rows,
                             int max_rows, int C) {
    int r    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (r >= act_rows) return;
    const __half *xr = X + (size_t)r * (size_t)C;
    float acc = 0.0f;
    for (int c = lane; c < C; c += 32) {
        acc = fmaf(__half2float(__ldg(&xr[c])), __half2float(__ldg(&w_sh_gate[c])), acc);
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
    if (lane == 0) out_gprob[r] = 1.0f / (1.0f + __expf(-acc));
}

__global__ __launch_bounds__(256, 4)
void k_moe_shared_swiglu_fwd_h(const __half * __restrict__ sh_gu,
                               __half * __restrict__ sh_h,
                               float * __restrict__ sh_uv,
                               const int32_t * __restrict__ d_active_rows,
                               int max_rows, int S) {
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= act_rows * S) return;
    int r = idx / S;
    int d = idx % S;
    float u = __half2float(__ldg(&sh_gu[(size_t)r * (size_t)(2 * S) + (size_t)d]));
    float v = __half2float(__ldg(&sh_gu[(size_t)r * (size_t)(2 * S) + (size_t)(S + d)]));
    float sig = 1.0f / (1.0f + __expf(-u));
    sh_h[idx] = __float2half((u * sig) * v);
    if (sh_uv) {
        sh_uv[(size_t)r * (size_t)(2 * S) + (size_t)d]     = u;
        sh_uv[(size_t)r * (size_t)(2 * S) + (size_t)(S + d)] = v;
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_shared_accum_fwd_h(const __half * __restrict__ sh_y,
                              const float * __restrict__ gprob,
                              __half * __restrict__ Out,
                              float * __restrict__ out_sh_ys,
                              const int32_t * __restrict__ d_active_rows,
                              int max_rows, int C, int has_gate) {
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= act_rows * C) return;
    int r = idx / C;
    float yv = __half2float(__ldg(&sh_y[idx]));
    if (out_sh_ys) out_sh_ys[idx] = yv;
    float g = has_gate ? gprob[r] : 1.0f;
    Out[idx] = __float2half(__half2float(Out[idx]) + g * yv);
}

__global__ __launch_bounds__(256, 4)
void k_moe_shared_gate_bwd_h(const __half * __restrict__ X,
                             const __half * __restrict__ dOut,
                             const float * __restrict__ sh_ys,
                             const float * __restrict__ gprob,
                             const __half * __restrict__ w_sh_gate,
                             __half * __restrict__ d_sh_y,
                             __half * __restrict__ dIn,
                             float * __restrict__ dw_sh_gate,
                             int rows, int C) {
    int r    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= rows) return;

    float g = gprob[r];
    float dg = 0.0f;
    for (int c = lane; c < C; c += 32) {
        size_t idx = (size_t)r * (size_t)C + (size_t)c;
        float dy = __half2float(__ldg(&dOut[idx]));
        d_sh_y[idx] = __float2half(g * dy);
        dg = fmaf(dy, sh_ys[idx], dg);
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) dg += __shfl_xor_sync(0xffffffffu, dg, sh);
    float dz = dg * g * (1.0f - g);

    for (int c = lane; c < C; c += 32) {
        size_t idx = (size_t)r * (size_t)C + (size_t)c;
        if (dIn) {
            float prev = __half2float(dIn[idx]);
            dIn[idx] = __float2half(prev + dz * __half2float(__ldg(&w_sh_gate[c])));
        }
        if (dw_sh_gate) {
            atomicAdd(&dw_sh_gate[c], dz * __half2float(__ldg(&X[idx])));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_shared_swiglu_bwd_h(const __half * __restrict__ d_sh_h,
                               const float * __restrict__ sh_uv,
                               __half * __restrict__ d_sh_gu,
                               int rows, int S) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= rows * S) return;
    int r = idx / S;
    int d = idx % S;
    float dh = __half2float(__ldg(&d_sh_h[idx]));
    float u  = sh_uv[(size_t)r * (size_t)(2 * S) + (size_t)d];
    float v  = sh_uv[(size_t)r * (size_t)(2 * S) + (size_t)(S + d)];
    float sig = 1.0f / (1.0f + __expf(-u));
    float silu_u  = u * sig;
    float dsilu_u = sig * (1.0f + u * (1.0f - sig));
    d_sh_gu[(size_t)r * (size_t)(2 * S) + (size_t)d]         = __float2half(dh * v * dsilu_u);
    d_sh_gu[(size_t)r * (size_t)(2 * S) + (size_t)(S + d)]   = __float2half(dh * silu_u);
}

/* --- MoE LoRA / QLoRA Forward & Backward Kernels --- */
__global__ __launch_bounds__(256, 4)
void k_moe_lora_add_uv_recompute_h(const __half * __restrict__ XA,
                                   const __half * __restrict__ B0,
                                   const float * __restrict__ d_lora_scale,
                                   const int32_t * __restrict__ topk_idx,
                                   float * __restrict__ uv_inout,
                                   __half * __restrict__ h_out,
                                   const int32_t * __restrict__ d_active_rows,
                                   int max_rows, int E, int D, int K_top, int r_lora) {
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= act_rows * K_top * D) return;

    int rk = idx / D;
    int d  = idx % D;
    int r  = rk / K_top;
    int e  = topk_idx[rk];
    if (e < 0 || e >= E) e = 0;

    float sc = *d_lora_scale;
    int N0 = E * 2 * D;
    int col_u = e * 2 * D + d;
    int col_v = col_u + D;
    const __half *xa_r = XA + (size_t)r * (size_t)r_lora;

    float du = 0.0f, dv = 0.0f;
    for (int j = 0; j < r_lora; j++) {
        float xaj = __half2float(__ldg(&xa_r[j]));
        const __half *b0j = B0 + (size_t)j * (size_t)N0;
        du = fmaf(xaj, __half2float(__ldg(&b0j[col_u])), du);
        dv = fmaf(xaj, __half2float(__ldg(&b0j[col_v])), dv);
    }
    float u = uv_inout[(size_t)rk * (size_t)(2 * D) + (size_t)d]     + sc * du;
    float v = uv_inout[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] + sc * dv;
    uv_inout[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = u;
    uv_inout[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = v;

    float sig = 1.0f / (1.0f + __expf(-u));
    h_out[(size_t)rk * (size_t)D + (size_t)d] = __float2half((u * sig) * v);
}

__global__ __launch_bounds__(256, 4)
void k_moe_lora_down_proj_a_h(const __half * __restrict__ H_in,
                              const __half * __restrict__ A1,
                              const int32_t * __restrict__ topk_idx,
                              const float * __restrict__ topk_w,
                              __half * __restrict__ HA_out,
                              const int32_t * __restrict__ d_active_rows,
                              int max_rows, int E, int D, int K_top, int r_lora) {
    int rj   = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int act_rows = d_active_rows ? *d_active_rows : max_rows;
    if (act_rows > max_rows) act_rows = max_rows;
    if (rj >= act_rows * r_lora) return;

    int r = rj / r_lora;
    int j = rj % r_lora;
    float total = 0.0f;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int e = topk_idx[rk];
        if (e < 0 || e >= E) e = 0;
        float wm = topk_w[rk];
        const __half *hr  = H_in + rk * (size_t)D;
        const __half *a1e = A1 + (size_t)(e * D) * (size_t)r_lora + (size_t)j;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            acc = fmaf(__half2float(__ldg(&hr[d])), __half2float(__ldg(&a1e[(size_t)d * (size_t)r_lora])), acc);
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) total = fmaf(wm, acc, total);
    }
    if (lane == 0) HA_out[rj] = __float2half(total);
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_duv_quant(const __half * __restrict__ dOut,
                         const __half * __restrict__ H_in,
                         const __half * __restrict__ W_dn_f16,
                         const uint32_t * __restrict__ W_dn_q4,
                         const int8_t * __restrict__ W_dn_q8,
                         const __half * __restrict__ W_dn_sc,
                         const uint8_t * __restrict__ W_dn_zp,
                         const __half * __restrict__ dHA,
                         const __half * __restrict__ A1,
                         const int32_t * __restrict__ topk_idx,
                         const float * __restrict__ topk_w,
                         const float * __restrict__ uv,
                         float * __restrict__ out_duv,
                         float * __restrict__ out_dw_tok,
                         int rows, int C, int D, int K_top, int quant_type, int gs, int r_lora) {
    int d    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk   = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r    = rk / K_top;
    if (r >= rows || d >= D) return;

    int e = topk_idx[rk];
    float wm = topk_w[rk];
    const __half *dy_r = dOut + (size_t)r * (size_t)C;
    float acc = 0.0f;
    if (quant_type == TKM_QUANT_W4A16) {
        int K8 = D >> 3, ng = D / gs;
        int d_w = d >> 3, d_q = d & 7;
        int g = d / gs;
        for (int c = lane; c < C; c += 32) {
            int row_d = e * C + c;
            uint32_t pq = __ldg(&W_dn_q4[(size_t)row_d * (size_t)K8 + (size_t)d_w]);
            float sc = __half2float(__ldg(&W_dn_sc[(size_t)row_d * (size_t)ng + (size_t)g]));
            float zp = (float)__ldg(&W_dn_zp[(size_t)row_d * (size_t)ng + (size_t)g]);
            float wv = ((float)((pq >> (4 * d_q)) & 0xFu) - zp) * sc;
            acc = fmaf(__half2float(__ldg(&dy_r[c])), wv, acc);
        }
    } else if (quant_type == TKM_QUANT_W8A16) {
        int ng = D / gs, g = d / gs;
        for (int c = lane; c < C; c += 32) {
            int row_d = e * C + c;
            float sc = __half2float(__ldg(&W_dn_sc[(size_t)row_d * (size_t)ng + (size_t)g]));
            float wv = (float)__ldg(&W_dn_q8[(size_t)row_d * (size_t)D + (size_t)d]) * sc;
            acc = fmaf(__half2float(__ldg(&dy_r[c])), wv, acc);
        }
    } else if (W_dn_f16) {
        const __half *wd = W_dn_f16 + ((size_t)e * (size_t)D + (size_t)d) * (size_t)C;
        for (int c = lane; c < C; c += 32) {
            acc = fmaf(__half2float(__ldg(&dy_r[c])), __half2float(__ldg(&wd[c])), acc);
        }
    }
    if (r_lora > 0 && dHA && A1) {
        const __half *dha_r = dHA + (size_t)r * (size_t)r_lora;
        const __half *a1_row = A1 + (size_t)(e * D + d) * (size_t)r_lora;
        for (int j = lane; j < r_lora; j += 32) {
            acc = fmaf(__half2float(__ldg(&dha_r[j])), __half2float(__ldg(&a1_row[j])), acc);
        }
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
    if (lane == 0) {
        if (out_dw_tok && H_in) {
            float hv = __half2float(__ldg(&H_in[(size_t)rk * (size_t)D + (size_t)d]));
            atomicAdd(&out_dw_tok[rk], hv * acc);
        }
        float dh = wm * acc;
        float u  = uv[(size_t)rk * (size_t)(2 * D) + (size_t)d];
        float v  = uv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)];
        float sig = 1.0f / (1.0f + __expf(-u));
        float silu_u  = u * sig;
        float dsilu_u = sig * (1.0f + u * (1.0f - sig));
        out_duv[(size_t)rk * (size_t)(2 * D) + (size_t)d]     = dh * v * dsilu_u;
        out_duv[(size_t)rk * (size_t)(2 * D) + (size_t)(D + d)] = dh * silu_u;
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_lora_down_da1(const __half * __restrict__ H_in,
                         const __half * __restrict__ dHA,
                         const int32_t * __restrict__ topk_idx,
                         const float * __restrict__ topk_w,
                         float * __restrict__ dA1,
                         int rows, int E, int D, int K_top, int r_lora, int accum) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= E * D * r_lora) return;
    int j  = idx % r_lora;
    int ed = idx / r_lora;
    int d  = ed % D;
    int e  = ed / D;
    float acc = 0.0f;
    for (int r = 0; r < rows; r++) {
        float dha_v = __half2float(__ldg(&dHA[(size_t)r * (size_t)r_lora + (size_t)j]));
        for (int m = 0; m < K_top; m++) {
            size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
            if (topk_idx[rk] == e) {
                acc = fmaf(topk_w[rk] * __half2float(__ldg(&H_in[rk * (size_t)D + (size_t)d])), dha_v, acc);
            }
        }
    }
    if (accum) dA1[idx] += acc;
    else       dA1[idx]  = acc;
}

__global__ __launch_bounds__(256, 4)
void k_moe_lora_gu_db0_dxa(const __half * __restrict__ XA,
                           const __half * __restrict__ B0,
                           const float * __restrict__ d_lora_scale,
                           const int32_t * __restrict__ topk_idx,
                           const float * __restrict__ duv,
                           float * __restrict__ dB0,
                           __half * __restrict__ dXA,
                           int rows, int E, int D, int K_top, int r_lora) {
    int rj   = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (rj >= rows * r_lora) return;
    int r = rj / r_lora;
    int j = rj % r_lora;
    float sc = *d_lora_scale;
    float xaj = __half2float(__ldg(&XA[rj]));
    int N0 = E * 2 * D;
    const __half *b0j = B0 + (size_t)j * (size_t)N0;

    float dxa_acc = 0.0f;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        int e = topk_idx[rk];
        const float *duvr = duv + rk * (size_t)(2 * D);
        for (int col = lane; col < 2 * D; col += 32) {
            float gval = duvr[col] * sc;
            dxa_acc = fmaf(gval, __half2float(__ldg(&b0j[e * 2 * D + col])), dxa_acc);
            if (dB0) {
                atomicAdd(&dB0[(size_t)j * (size_t)N0 + (size_t)(e * 2 * D + col)], xaj * gval);
            }
        }
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) dxa_acc += __shfl_xor_sync(0xffffffffu, dxa_acc, sh);
    if (lane == 0) dXA[rj] = __float2half(dxa_acc);
}

__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dx_quant(const __half * __restrict__ W_router,
                        const uint32_t * __restrict__ W_gu_q4,
                        const int8_t * __restrict__ W_gu_q8,
                        const __half * __restrict__ W_gu_sc,
                        const uint8_t * __restrict__ W_gu_zp,
                        const int32_t * __restrict__ topk_idx,
                        const float * __restrict__ dg,
                        const float * __restrict__ duv,
                        __half * __restrict__ dIn,
                        int rows, int C, int D, int E, int K_top, int quant_type, int gs) {
    int c    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r    = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (r >= rows || c >= C) return;

    float acc = 0.0f;
    if (W_router && dg) {
        const __half *wr_row = W_router + (size_t)c * (size_t)E;
        const float  *dgr    = dg + (size_t)r * (size_t)E;
        for (int e = lane; e < E; e += 32) {
            acc = fmaf(dgr[e], __half2float(__ldg(&wr_row[e])), acc);
        }
    }
    if (quant_type == TKM_QUANT_W4A16) {
        int K8 = C >> 3, ng = C / gs;
        int c_w = c >> 3, c_q = c & 7, g = c / gs;
        for (int m = 0; m < K_top; m++) {
            size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
            int e = topk_idx[rk];
            const float *duvr = duv + rk * (size_t)(2 * D);
            for (int col = lane; col < 2 * D; col += 32) {
                int row_g = e * 2 * D + col;
                uint32_t pq = __ldg(&W_gu_q4[(size_t)row_g * (size_t)K8 + (size_t)c_w]);
                float sc = __half2float(__ldg(&W_gu_sc[(size_t)row_g * (size_t)ng + (size_t)g]));
                float zp = (float)__ldg(&W_gu_zp[(size_t)row_g * (size_t)ng + (size_t)g]);
                float wv = ((float)((pq >> (4 * c_q)) & 0xFu) - zp) * sc;
                acc = fmaf(duvr[col], wv, acc);
            }
        }
    } else if (quant_type == TKM_QUANT_W8A16) {
        int ng = C / gs, g = c / gs;
        for (int m = 0; m < K_top; m++) {
            size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
            int e = topk_idx[rk];
            const float *duvr = duv + rk * (size_t)(2 * D);
            for (int col = lane; col < 2 * D; col += 32) {
                int row_g = e * 2 * D + col;
                float sc = __half2float(__ldg(&W_gu_sc[(size_t)row_g * (size_t)ng + (size_t)g]));
                float wv = (float)__ldg(&W_gu_q8[(size_t)row_g * (size_t)C + (size_t)c]) * sc;
                acc = fmaf(duvr[col], wv, acc);
            }
        }
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
    if (lane == 0) {
        float prev = __half2float(dIn[(size_t)r * (size_t)C + (size_t)c]);
        dIn[(size_t)r * (size_t)C + (size_t)c] = __float2half(prev + acc);
    }
}

/* --- Single-Expert Staged Kernels for Pinned Host RAM Offloading --- */
__global__ __launch_bounds__(256, 4)
void k_moe_staged_gu_silu_f16(const __half * __restrict__ X,
                              const __half * __restrict__ stage_gu,
                              const int32_t * __restrict__ topk_idx,
                              __half * __restrict__ out_h,
                              int rows, int C, int D, int K_top, int target_e) {
    int d    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk   = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r    = rk / K_top;
    if (r >= rows || d >= D) return;
    if (topk_idx[rk] != target_e) return;

    const __half *xr = X + (size_t)r * (size_t)C;
    float acc_u = 0.0f, acc_v = 0.0f;
    for (int k = lane; k < C; k += 32) {
        float xv = __half2float(__ldg(&xr[k]));
        const __half *wk = stage_gu + (size_t)k * (size_t)(2 * D);
        acc_u = fmaf(xv, __half2float(__ldg(&wk[d])), acc_u);
        acc_v = fmaf(xv, __half2float(__ldg(&wk[D + d])), acc_v);
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, m);
        acc_v += __shfl_xor_sync(0xffffffffu, acc_v, m);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + __expf(-acc_u));
        out_h[(size_t)rk * (size_t)D + (size_t)d] = __float2half((acc_u * sig) * acc_v);
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_staged_down_accum_f16(const __half * __restrict__ H_in,
                                 const __half * __restrict__ stage_dn,
                                 const int32_t * __restrict__ topk_idx,
                                 const float * __restrict__ topk_w,
                                 __half * __restrict__ Out,
                                 int rows, int C, int D, int K_top, int target_e) {
    int c    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r    = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (r >= rows || c >= C) return;

    float add_val = 0.0f;
    int hit = 0;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        if (topk_idx[rk] != target_e) continue;
        hit = 1;
        float wm = topk_w[rk];
        const __half *hr = H_in + rk * (size_t)D;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            acc = fmaf(__half2float(__ldg(&hr[d])),
                       __half2float(__ldg(&stage_dn[(size_t)d * (size_t)C + (size_t)c])), acc);
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) add_val = fmaf(wm, acc, add_val);
    }
    if (hit && lane == 0) {
        size_t oidx = (size_t)r * (size_t)C + (size_t)c;
        Out[oidx] = __float2half(__half2float(Out[oidx]) + add_val);
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_staged_gu_silu_quant(const __half * __restrict__ X,
                                const uint32_t * __restrict__ gu_q4,
                                const int8_t * __restrict__ gu_q8,
                                const __half * __restrict__ gu_sc,
                                const uint8_t * __restrict__ gu_zp,
                                const int32_t * __restrict__ topk_idx,
                                __half * __restrict__ out_h,
                                int rows, int C, int D, int K_top, int quant_type, int gs, int target_e) {
    int d    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int rk   = blockIdx.y;
    int lane = threadIdx.x & 31;
    int r    = rk / K_top;
    if (r >= rows || d >= D) return;
    if (topk_idx[rk] != target_e) return;

    int ng = C / gs;
    const __half *xr = X + (size_t)r * (size_t)C;
    float acc_u = 0.0f, acc_v = 0.0f;
    if (quant_type == TKM_QUANT_W4A16) {
        int K8 = C >> 3;
        const __half2 *x2  = reinterpret_cast<const __half2*>(xr);
        const uint32_t *qg = gu_q4 + (size_t)d * (size_t)K8;
        const uint32_t *qu = gu_q4 + (size_t)(D + d) * (size_t)K8;
        const __half   *sg = gu_sc + (size_t)d * (size_t)ng;
        const __half   *su = gu_sc + (size_t)(D + d) * (size_t)ng;
        const uint8_t  *zg = gu_zp + (size_t)d * (size_t)ng;
        const uint8_t  *zu = gu_zp + (size_t)(D + d) * (size_t)ng;
        for (int k8 = lane; k8 < K8; k8 += 32) {
            int g = (k8 << 3) / gs;
            float gs_g = __half2float(__ldg(&sg[g])), gz_g = (float)__ldg(&zg[g]);
            float gs_u = __half2float(__ldg(&su[g])), gz_u = (float)__ldg(&zu[g]);
            uint32_t pg = __ldg(&qg[k8]), pu = __ldg(&qu[k8]);
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                float2 xv = __half22float2(__ldg(&x2[k8 * 4 + b]));
                uint32_t bg = (pg >> (8 * b)) & 0xFFu, bu = (pu >> (8 * b)) & 0xFFu;
                acc_u = fmaf(xv.x, ((float)(bg & 0xFu) - gz_g) * gs_g, acc_u);
                acc_u = fmaf(xv.y, ((float)((bg >> 4) & 0xFu) - gz_g) * gs_g, acc_u);
                acc_v = fmaf(xv.x, ((float)(bu & 0xFu) - gz_u) * gs_u, acc_v);
                acc_v = fmaf(xv.y, ((float)((bu >> 4) & 0xFu) - gz_u) * gs_u, acc_v);
            }
        }
    } else {
        const int8_t *qg = gu_q8 + (size_t)d * (size_t)C;
        const int8_t *qu = gu_q8 + (size_t)(D + d) * (size_t)C;
        const __half *sg = gu_sc + (size_t)d * (size_t)ng;
        const __half *su = gu_sc + (size_t)(D + d) * (size_t)ng;
        for (int k = lane; k < C; k += 32) {
            int g = k / gs;
            float xv = __half2float(__ldg(&xr[k]));
            acc_u = fmaf(xv, (float)__ldg(&qg[k]) * __half2float(__ldg(&sg[g])), acc_u);
            acc_v = fmaf(xv, (float)__ldg(&qu[k]) * __half2float(__ldg(&su[g])), acc_v);
        }
    }
    #pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, m);
        acc_v += __shfl_xor_sync(0xffffffffu, acc_v, m);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + __expf(-acc_u));
        out_h[(size_t)rk * (size_t)D + (size_t)d] = __float2half((acc_u * sig) * acc_v);
    }
}

__global__ __launch_bounds__(256, 4)
void k_moe_staged_down_accum_quant(const __half * __restrict__ H_in,
                                   const uint32_t * __restrict__ dn_q4,
                                   const int8_t * __restrict__ dn_q8,
                                   const __half * __restrict__ dn_sc,
                                   const uint8_t * __restrict__ dn_zp,
                                   const int32_t * __restrict__ topk_idx,
                                   const float * __restrict__ topk_w,
                                   __half * __restrict__ Out,
                                   int rows, int C, int D, int K_top, int quant_type, int gs, int target_e) {
    int c    = blockIdx.x * 8 + (threadIdx.x >> 5);
    int r    = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (r >= rows || c >= C) return;

    int ng = D / gs;
    float add_val = 0.0f;
    int hit = 0;
    for (int m = 0; m < K_top; m++) {
        size_t rk = (size_t)r * (size_t)K_top + (size_t)m;
        if (topk_idx[rk] != target_e) continue;
        hit = 1;
        float wm = topk_w[rk];
        float acc = 0.0f;
        if (quant_type == TKM_QUANT_W4A16) {
            int K8 = D >> 3;
            const __half2 *h2  = reinterpret_cast<const __half2*>(H_in + rk * (size_t)D);
            const uint32_t *qd = dn_q4 + (size_t)c * (size_t)K8;
            const __half   *sd = dn_sc + (size_t)c * (size_t)ng;
            const uint8_t  *zd = dn_zp + (size_t)c * (size_t)ng;
            for (int d8 = lane; d8 < K8; d8 += 32) {
                int g = (d8 << 3) / gs;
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
        } else {
            const __half *hr = H_in + rk * (size_t)D;
            const int8_t *qd = dn_q8 + (size_t)c * (size_t)D;
            const __half *sd = dn_sc + (size_t)c * (size_t)ng;
            for (int d = lane; d < D; d += 32) {
                int g = d / gs;
                acc = fmaf(__half2float(__ldg(&hr[d])), (float)__ldg(&qd[d]) * __half2float(__ldg(&sd[g])), acc);
            }
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, sh);
        if (lane == 0) add_val = fmaf(wm, acc, add_val);
    }
    if (hit && lane == 0) {
        size_t oidx = (size_t)r * (size_t)C + (size_t)c;
        Out[oidx] = __float2half(__half2float(Out[oidx]) + add_val);
    }
}

/* =========================================================================
   5. v11.0.0 Block-Table Paged KV-Cache (CoW) & Continuous Batching Kernels
   Physical Pool Layout (block_size = 16):
     FP16 : [num_blocks * 16, KV_H, HEAD_DIM] (__half)
     INT8 : [num_blocks * 16, KV_H, HEAD_DIM] (int8_t) + [num_blocks * 16, KV_H] (__half scale)
   ========================================================================= */
#define TKM_PAGED_BLOCK_SIZE 16

__global__ __launch_bounds__(256, 4)
void k_paged_kv_copy_block_h(const __half * __restrict__ K_pool,
                             const __half * __restrict__ V_pool,
                             __half * __restrict__ K_dst_pool,
                             __half * __restrict__ V_dst_pool,
                             int src_blk, int dst_blk, int num_toks, int KV_H, int hd) {
    int total_h2 = num_toks * KV_H * (hd / 2);
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_h2) return;
    size_t stride_blk = (size_t)TKM_PAGED_BLOCK_SIZE * (size_t)KV_H * (size_t)hd;
    size_t off = (size_t)idx * 2u;
    *reinterpret_cast<__half2*>(K_dst_pool + (size_t)dst_blk * stride_blk + off) =
        *reinterpret_cast<const __half2*>(K_pool + (size_t)src_blk * stride_blk + off);
    *reinterpret_cast<__half2*>(V_dst_pool + (size_t)dst_blk * stride_blk + off) =
        *reinterpret_cast<const __half2*>(V_pool + (size_t)src_blk * stride_blk + off);
}

__global__ __launch_bounds__(256, 4)
void k_paged_kv_copy_block_q8(const int8_t * __restrict__ K_pool,
                              const int8_t * __restrict__ V_pool,
                              const __half * __restrict__ K_sc,
                              const __half * __restrict__ V_sc,
                              int8_t * __restrict__ K_dst,
                              int8_t * __restrict__ V_dst,
                              __half * __restrict__ K_sc_dst,
                              __half * __restrict__ V_sc_dst,
                              int src_blk, int dst_blk, int num_toks, int KV_H, int hd) {
    int total = num_toks * KV_H * hd;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < total) {
        size_t s_off = (size_t)src_blk * (size_t)(TKM_PAGED_BLOCK_SIZE * KV_H * hd) + (size_t)idx;
        size_t d_off = (size_t)dst_blk * (size_t)(TKM_PAGED_BLOCK_SIZE * KV_H * hd) + (size_t)idx;
        K_dst[d_off] = K_pool[s_off];
        V_dst[d_off] = V_pool[s_off];
    }
    int total_sc = num_toks * KV_H;
    if (idx < total_sc) {
        size_t s_sc = (size_t)src_blk * (size_t)(TKM_PAGED_BLOCK_SIZE * KV_H) + (size_t)idx;
        size_t d_sc = (size_t)dst_blk * (size_t)(TKM_PAGED_BLOCK_SIZE * KV_H) + (size_t)idx;
        K_sc_dst[d_sc] = K_sc[s_sc];
        V_sc_dst[d_sc] = V_sc[s_sc];
    }
}

__global__ __launch_bounds__(256, 4)
void k_paged_kv_write_h(const __half * __restrict__ K_src,
                        const __half * __restrict__ V_src,
                        __half * __restrict__ K_pool,
                        __half * __restrict__ V_pool,
                        const int32_t * __restrict__ d_block_table,
                        const int32_t * __restrict__ d_seq_ids,
                        const int32_t * __restrict__ d_base_pos,
                        int B_run, int act_clen, int seq_cap, int max_blocks_per_seq,
                        int KV_H, int hd, int kv_row_stride) {
    int hd2 = hd / 2;
    int total_h2 = B_run * act_clen * KV_H * hd2;
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_h2) return;

    int d2   = idx % hd2; int rem = idx / hd2;
    int kv_h = rem % KV_H; rem /= KV_H;
    int s    = rem % act_clen;
    int b    = rem / act_clen;

    int seq_id  = d_seq_ids[b];
    int dst_pos = d_base_pos[b] + s;
    int blk_idx = dst_pos >> 4;
    int blk_off = dst_pos & 15;
    if (seq_id < 0 || blk_idx < 0 || blk_idx >= max_blocks_per_seq) return;
    int phy_blk = d_block_table[(size_t)seq_id * (size_t)max_blocks_per_seq + (size_t)blk_idx];
    if (phy_blk < 0) return;

    size_t phy_tok = (size_t)phy_blk * (size_t)TKM_PAGED_BLOCK_SIZE + (size_t)blk_off;
    size_t src_off = ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)kv_row_stride + (size_t)kv_h * (size_t)hd + (size_t)(d2 * 2);
    size_t dst_off = (phy_tok * (size_t)KV_H + (size_t)kv_h) * (size_t)hd + (size_t)(d2 * 2);
    *reinterpret_cast<__half2*>(K_pool + dst_off) = *reinterpret_cast<const __half2*>(K_src + src_off);
    *reinterpret_cast<__half2*>(V_pool + dst_off) = *reinterpret_cast<const __half2*>(V_src + src_off);
}

template<int HEAD_DIM>
__global__ __launch_bounds__(256, 4)
void k_paged_kv_write_q8(const __half * __restrict__ K_src,
                         const __half * __restrict__ V_src,
                         int8_t * __restrict__ K_q8,
                         int8_t * __restrict__ V_q8,
                         __half * __restrict__ K_sc,
                         __half * __restrict__ V_sc,
                         const int32_t * __restrict__ d_block_table,
                         const int32_t * __restrict__ d_seq_ids,
                         const int32_t * __restrict__ d_base_pos,
                         int B_run, int act_clen, int seq_cap, int max_blocks_per_seq,
                         int KV_H, int kv_row_stride) {
    constexpr int E = HEAD_DIM / 32;
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int head_idx = blockIdx.x * 8 + warp_id;
    int total_h  = B_run * act_clen * KV_H;
    if (head_idx >= total_h) return;

    int kv_h = head_idx % KV_H;
    int rem  = head_idx / KV_H;
    int s    = rem % act_clen;
    int b    = rem / act_clen;

    int seq_id  = d_seq_ids[b];
    int dst_pos = d_base_pos[b] + s;
    int blk_idx = dst_pos >> 4;
    int blk_off = dst_pos & 15;
    if (seq_id < 0 || blk_idx < 0 || blk_idx >= max_blocks_per_seq) return;
    int phy_blk = d_block_table[(size_t)seq_id * (size_t)max_blocks_per_seq + (size_t)blk_idx];
    if (phy_blk < 0) return;

    size_t phy_tok  = (size_t)phy_blk * (size_t)TKM_PAGED_BLOCK_SIZE + (size_t)blk_off;
    size_t src_base = ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)kv_row_stride + (size_t)kv_h * (size_t)HEAD_DIM;
    size_t dst_head = phy_tok * (size_t)KV_H + (size_t)kv_h;
    size_t dst_base = dst_head * (size_t)HEAD_DIM;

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
void k_gqa_paged_attn_fwd_h(const __half * __restrict__ Q_ptr,
                            const __half * __restrict__ K_pool,
                            const __half * __restrict__ V_pool,
                            __half * __restrict__ Out_ptr,
                            const int32_t * __restrict__ d_block_table,
                            const int32_t * __restrict__ d_seq_ids,
                            const int32_t * __restrict__ d_base_pos,
                            int B_run, int act_clen, int seq_cap, int max_blocks_per_seq,
                            int Q_H, int KV_H, int q_row_stride,
                            float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h = blockIdx.x % Q_H;
    int b   = blockIdx.x / Q_H;
    int s   = blockIdx.y;
    if (b >= B_run || s >= act_clen) return;

    int wid    = threadIdx.x >> 5;
    int lane   = threadIdx.x & 31;
    int kv_h   = q_h / (Q_H / KV_H);
    int seq_id = d_seq_ids[b];
    if (seq_id < 0) return;

    int base_pos = d_base_pos[b];
    int q_pos    = base_pos + s;
    int max_k    = causal ? q_pos : (base_pos + act_clen - 1);
    if (max_k < 0) max_k = 0;
    int min_k    = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    const int32_t *bt = d_block_table + (size_t)seq_id * (size_t)max_blocks_per_seq;

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)q_row_stride + (size_t)q_h * (size_t)HEAD_DIM);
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
        int phy_blk = __ldg(&bt[t >> 4]);
        size_t phy_tok = (size_t)phy_blk * (size_t)TKM_PAGED_BLOCK_SIZE + (size_t)(t & 15);
        const __half2 *k2 = reinterpret_cast<const __half2*>(
            K_pool + (phy_tok * (size_t)KV_H + (size_t)kv_h) * (size_t)HEAD_DIM);
        const __half2 *v2 = reinterpret_cast<const __half2*>(
            V_pool + (phy_tok * (size_t)KV_H + (size_t)kv_h) * (size_t)HEAD_DIM);
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            float2 kv = __half22float2(__ldg(&k2[lane * H2_PER_LANE + u]));
            dot = fmaf(rq[u].x, kv.x, dot);
            dot = fmaf(rq[u].y, kv.y, dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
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

    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    #pragma unroll
    for (int u = 0; u < H2_PER_LANE; u++) s_acc[wid][lane * H2_PER_LANE + u] = acc[u];
    __syncthreads();

    if (wid == 0) {
        float m_glob = -1e30f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);
        }
        float w_sc[NUM_WARPS];
        float l_glob = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            w_sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_glob) : 0.0f;
            l_glob += s_l[w] * w_sc[w];
        }
        float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        __half2 *o2 = reinterpret_cast<__half2*>(
            Out_ptr + ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)(Q_H * HEAD_DIM) + (size_t)q_h * (size_t)HEAD_DIM);
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int col = lane * H2_PER_LANE + u;
            float2 sum = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; w++) {
                float2 v = s_acc[w][col];
                sum.x = fmaf(w_sc[w], v.x, sum.x);
                sum.y = fmaf(w_sc[w], v.y, sum.y);
            }
            o2[col] = __floats2half2_rn(sum.x * inv_l, sum.y * inv_l);
        }
    }
}

template<int HEAD_DIM, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void k_gqa_paged_attn_fwd_q8(const __half * __restrict__ Q_ptr,
                             const int8_t * __restrict__ K_q8,
                             const int8_t * __restrict__ V_q8,
                             const __half * __restrict__ K_sc,
                             const __half * __restrict__ V_sc,
                             __half * __restrict__ Out_ptr,
                             const int32_t * __restrict__ d_block_table,
                             const int32_t * __restrict__ d_seq_ids,
                             const int32_t * __restrict__ d_base_pos,
                             int B_run, int act_clen, int seq_cap, int max_blocks_per_seq,
                             int Q_H, int KV_H, int q_row_stride,
                             float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h = blockIdx.x % Q_H;
    int b   = blockIdx.x / Q_H;
    int s   = blockIdx.y;
    if (b >= B_run || s >= act_clen) return;

    int wid    = threadIdx.x >> 5;
    int lane   = threadIdx.x & 31;
    int kv_h   = q_h / (Q_H / KV_H);
    int seq_id = d_seq_ids[b];
    if (seq_id < 0) return;

    int base_pos = d_base_pos[b];
    int q_pos    = base_pos + s;
    int max_k    = causal ? q_pos : (base_pos + act_clen - 1);
    if (max_k < 0) max_k = 0;
    int min_k    = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    const int32_t *bt = d_block_table + (size_t)seq_id * (size_t)max_blocks_per_seq;

    const __half2 *q2 = reinterpret_cast<const __half2*>(
        Q_ptr + ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)q_row_stride + (size_t)q_h * (size_t)HEAD_DIM);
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
        int phy_blk = __ldg(&bt[t >> 4]);
        size_t phy_tok  = (size_t)phy_blk * (size_t)TKM_PAGED_BLOCK_SIZE + (size_t)(t & 15);
        size_t head_off = phy_tok * (size_t)KV_H + (size_t)kv_h;
        float ks = __half2float(__ldg(&K_sc[head_off]));
        float vs = __half2float(__ldg(&V_sc[head_off]));
        const int8_t *kq = K_q8 + head_off * (size_t)HEAD_DIM;
        const int8_t *vq = V_q8 + head_off * (size_t)HEAD_DIM;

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
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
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
        float m_glob = -1e30f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            if (s_l[w] > 0.0f) m_glob = fmaxf(m_glob, s_m[w]);
        }
        float w_sc[NUM_WARPS];
        float l_glob = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; w++) {
            w_sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_glob) : 0.0f;
            l_glob += s_l[w] * w_sc[w];
        }
        float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        __half2 *o2 = reinterpret_cast<__half2*>(
            Out_ptr + ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)(Q_H * HEAD_DIM) + (size_t)q_h * (size_t)HEAD_DIM);
        #pragma unroll
        for (int u = 0; u < H2_PER_LANE; u++) {
            int col = lane * H2_PER_LANE + u;
            float2 sum = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; w++) {
                float2 v = s_acc[w][col];
                sum.x = fmaf(w_sc[w], v.x, sum.x);
                sum.y = fmaf(w_sc[w], v.y, sum.y);
            }
            o2[col] = __floats2half2_rn(sum.x * inv_l, sum.y * inv_l);
        }
    }
}

__global__ __launch_bounds__(32, 4)
void k_gqa_paged_attn_generic_h(const __half * __restrict__ Q_ptr,
                                const __half * __restrict__ K_pool,
                                const __half * __restrict__ V_pool,
                                __half * __restrict__ Out_ptr,
                                const int32_t * __restrict__ d_block_table,
                                const int32_t * __restrict__ d_seq_ids,
                                const int32_t * __restrict__ d_base_pos,
                                int B_run, int act_clen, int seq_cap, int max_blocks_per_seq,
                                int Q_H, int KV_H, int hd, int q_row_stride,
                                float scale, int causal, float softcap, int window) {
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (b >= B_run || s >= act_clen) return;
    int seq_id = d_seq_ids[b];
    if (seq_id < 0) return;

    int kv_h = q_h / (Q_H / KV_H);
    int q_pos = d_base_pos[b] + s;
    int max_k = causal ? q_pos : (d_base_pos[b] + act_clen - 1);
    if (max_k < 0) max_k = 0;
    int min_k = (causal && window > 0 && (q_pos - window + 1) > 0) ? (q_pos - window + 1) : 0;
    const int32_t *bt = d_block_table + (size_t)seq_id * (size_t)max_blocks_per_seq;
    const __half  *qh = Q_ptr + ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)q_row_stride + (size_t)q_h * (size_t)hd;

    float rq[8], acc[8];
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int d = lane + u * 32;
        rq[u]  = (d < hd) ? (__half2float(__ldg(&qh[d])) * scale) : 0.0f;
        acc[u] = 0.0f;
    }
    float m_w = -1e30f, l_w = 0.0f;
    for (int t = min_k; t <= max_k; t++) {
        if (!causal && window > 0 && abs(q_pos - t) >= window) continue;
        int phy_blk = __ldg(&bt[t >> 4]);
        size_t phy_tok = (size_t)phy_blk * (size_t)TKM_PAGED_BLOCK_SIZE + (size_t)(t & 15);
        const __half *kh = K_pool + (phy_tok * (size_t)KV_H + (size_t)kv_h) * (size_t)hd;
        const __half *vh = V_pool + (phy_tok * (size_t)KV_H + (size_t)kv_h) * (size_t)hd;
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int d = lane + u * 32;
            if (d < hd) dot = fmaf(rq[u], __half2float(__ldg(&kh[d])), dot);
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;
        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p     = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int d = lane + u * 32;
            if (d < hd) acc[u] = fmaf(p, __half2float(__ldg(&vh[d])), acc[u] * alpha);
        }
    }
    float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    __half *oh = Out_ptr + ((size_t)b * (size_t)seq_cap + (size_t)s) * (size_t)(Q_H * hd) + (size_t)q_h * (size_t)hd;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int d = lane + u * 32;
        if (d < hd) oh[d] = __float2half(acc[u] * inv_l);
    }
}

__global__ __launch_bounds__(256, 4)
void k_paged_record_history(const int32_t * __restrict__ d_seq_ids,
                            const int32_t * __restrict__ d_base_pos,
                            const int32_t * __restrict__ d_tokens,
                            int32_t * __restrict__ d_history,
                            int B_run, int act_clen, int seq_cap, int max_seq_len) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= B_run * act_clen) return;
    int b = idx / act_clen;
    int s = idx % act_clen;
    int seq_id = d_seq_ids[b];
    int pos    = d_base_pos[b] + s;
    if (seq_id >= 0 && pos >= 0 && pos < max_seq_len) {
        d_history[(size_t)seq_id * (size_t)max_seq_len + (size_t)pos] =
            d_tokens[(size_t)b * (size_t)seq_cap + (size_t)s];
    }
}

__global__ __launch_bounds__(256, 2)
void k_paged_sample_batch_f32(const float * __restrict__ d_logits,
                              float * __restrict__ d_ws,
                              const TkmSampleCfg * __restrict__ d_cfgs,
                              uint64_t * __restrict__ d_rng_states,
                              const int32_t * __restrict__ d_seq_ids,
                              const int32_t * __restrict__ d_history,
                              const int32_t * __restrict__ d_hist_lens,
                              const uint32_t * __restrict__ d_bitmasks,
                              const int32_t * __restrict__ d_mask_active,
                              int32_t * __restrict__ d_sampled_tok,
                              int B_run, int V, int max_seq_len, int mask_words) {
    int b = blockIdx.x;
    if (b >= B_run || V <= 0) return;
    int tid    = threadIdx.x;
    int seq_id = d_seq_ids[b];
    if (seq_id < 0) return;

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

    const float *logits_b = d_logits + (size_t)b * (size_t)V;
    float *ws_b           = d_ws     + (size_t)b * (size_t)V;
    TkmSampleCfg cfg      = d_cfgs[b];
    int hist_len          = d_hist_lens ? d_hist_lens[b] : 0;
    if (hist_len > max_seq_len) hist_len = max_seq_len;
    if (hist_len < 0) hist_len = 0;
    int mask_act = (d_mask_active && d_mask_active[b] != 0 && d_bitmasks) ? 1 : 0;
    const uint32_t *mask_b = mask_act ? (d_bitmasks + (size_t)b * (size_t)mask_words) : NULL;

    for (int v = tid; v < V; v += 256) {
        float x = logits_b[v];
        if (!isfinite(x)) x = (x > 0.0f) ? 1e30f : -1e30f;
        ws_b[v] = x;
    }
    __syncthreads();

    float gmin = 0.0f, gmax = 0.0f;
    int32_t gargmax = 0, unmasked_cnt = V;
    const int32_t *hist_ptr = (d_history && hist_len > 0) ? (d_history + (size_t)seq_id * (size_t)max_seq_len) : NULL;
    sample_prepare_logits_256(ws_b, cfg, hist_ptr, hist_len, V, max_seq_len,
                              mask_b, mask_act, s_val, s_idx, s_recent, s_i8,
                              &gmin, &gmax, &gargmax, &unmasked_cnt);

    if (cfg.temperature <= 0.0f || cfg.top_k == 1 || cfg.top_p <= 0.0f ||
        unmasked_cnt <= 1 || gmax <= -3.0e38f) {
        if (tid == 0) d_sampled_tok[b] = gargmax;
        return;
    }

    if (tid == 0) {
        uint64_t z = (d_rng_states[seq_id] += 0x9E3779B97F4A7C15ULL);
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

__global__ __launch_bounds__(256, 4)
void k_pos_embed_1d_fwd_h2(const __half2 * __restrict__ in_ptr,
                           const __half * __restrict__ W_pos,
                           __half2 * __restrict__ out_ptr,
                           const int32_t * __restrict__ d_pos_off,
                           int B_run, int seq_cap, int max_len, int C2) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B_run * seq_cap * C2;
    if (idx >= total) return;
    int c2  = idx % C2;
    int row = idx / C2;
    int s   = row % seq_cap;
    int b   = row / seq_cap;
    int pos = s;
    if (d_pos_off) {
        int p0 = d_pos_off[0];
        pos = (p0 < 0) ? (d_pos_off[1 + b] + s) : (p0 + s);
    }
    if (pos < 0) pos = 0;
    if (pos >= max_len) pos = max_len - 1;
    const __half2 *w2 = reinterpret_cast<const __half2*>(W_pos + (size_t)pos * (size_t)(C2 * 2));
    float2 xv = __half22float2(__ldg(&in_ptr[idx]));
    float2 wv = __half22float2(__ldg(&w2[c2]));
    out_ptr[idx] = __floats2half2_rn(xv.x + wv.x, xv.y + wv.y);
}

__global__ __launch_bounds__(256, 4)
void k_pos_embed_1d_bwd_h2(const __half2 * __restrict__ dout,
                           __half2 * __restrict__ din,
                           float * __restrict__ dW,
                           int B, int seq_len, int max_len, int C2) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = B * seq_len * C2;
    if (idx >= total) return;
    int c2  = idx % C2;
    int row = idx / C2;
    int s   = row % seq_len;
    float2 g2 = __half22float2(__ldg(&dout[idx]));
    if (din) {
        float2 cur = __half22float2(din[idx]);
        din[idx] = __floats2half2_rn(cur.x + g2.x, cur.y + g2.y);
    }
    if (dW) {
        int pos = (s < max_len) ? s : (max_len - 1);
        size_t woff = (size_t)pos * (size_t)(C2 * 2) + (size_t)(c2 * 2);
        atomicAdd(&dW[woff + 0], g2.x);
        atomicAdd(&dW[woff + 1], g2.y);
    }
}

#endif /* TKM_V11_KERNELS_CUH */
