// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_kv_kernels.cu -- Dense KV-Cache & FlashDecoding Split-KV Kernels (FP16/Q8/Q4) & Step Launcher */
#include "tkm_gpu_internal.cuh"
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
    size_t total_h2 = (size_t)B * chunk_len * KV_H * (hd / 2);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_h2) return;
    int act_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    int base_pos = *d_base_pos;
    int hd2 = hd / 2;
    int d2 = idx % hd2;
    size_t rem = idx / hd2;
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
                              const int32_t * __restrict__ d_dyn_clen,
                              int B, int chunk_len, int seq_cap, int max_seq_len,
                              int Q_H, int KV_H, int q_row_stride,
                              float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = tkm_kv_row();
    int eff_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (eff_clen < 1) eff_clen = 1;
    if (eff_clen > chunk_len) eff_clen = chunk_len;
    if (b >= B || s >= eff_clen) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + eff_clen - 1);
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
        if (H2_PER_LANE == 2) {
            uint2 kv_u2 = __ldg(reinterpret_cast<const uint2*>(&k2[lane * 2]));
            float2 kv0 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u2.x));
            float2 kv1 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u2.y));
            dot = fmaf(rq[0].x, kv0.x, dot);
            dot = fmaf(rq[0].y, kv0.y, dot);
            dot = fmaf(rq[1].x, kv1.x, dot);
            dot = fmaf(rq[1].y, kv1.y, dot);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                float2 kv = __half22float2(__ldg(&k2[lane * H2_PER_LANE + u]));
                dot = fmaf(rq[u].x, kv.x, dot);
                dot = fmaf(rq[u].y, kv.y, dot);
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float p     = __expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        if (H2_PER_LANE == 2) {
            uint2 vv_u2 = __ldg(reinterpret_cast<const uint2*>(&v2[lane * 2]));
            float2 vv0 = __half22float2(*reinterpret_cast<const __half2*>(&vv_u2.x));
            float2 vv1 = __half22float2(*reinterpret_cast<const __half2*>(&vv_u2.y));
            acc[0].x = fmaf(p, vv0.x, acc[0].x * alpha);
            acc[0].y = fmaf(p, vv0.y, acc[0].y * alpha);
            acc[1].x = fmaf(p, vv1.x, acc[1].x * alpha);
            acc[1].y = fmaf(p, vv1.y, acc[1].y * alpha);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                float2 vv = __half22float2(__ldg(&v2[lane * H2_PER_LANE + u]));
                acc[u].x = fmaf(p, vv.x, acc[u].x * alpha);
                acc[u].y = fmaf(p, vv.y, acc[u].y * alpha);
            }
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
    size_t head_idx = (size_t)blockIdx.x * 8 + warp_id;
    size_t total_h  = (size_t)B * chunk_len * KV_H;
    if (head_idx >= total_h) return;

    int kv_h = head_idx % KV_H;
    size_t rem = head_idx / KV_H;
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
                               const int32_t * __restrict__ d_dyn_clen,
                               int B, int chunk_len, int seq_cap, int max_seq_len,
                               int Q_H, int KV_H, int q_row_stride,
                               float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = tkm_kv_row();
    int eff_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (eff_clen < 1) eff_clen = 1;
    if (eff_clen > chunk_len) eff_clen = chunk_len;
    if (b >= B || s >= eff_clen) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + eff_clen - 1);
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
        if (H2_PER_LANE == 2) {
            uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kq + lane * 4));
            dot = fmaf(rq[0].x, (float)(int8_t)((k4 >>  0) & 0xFF), dot);
            dot = fmaf(rq[0].y, (float)(int8_t)((k4 >>  8) & 0xFF), dot);
            dot = fmaf(rq[1].x, (float)(int8_t)((k4 >> 16) & 0xFF), dot);
            dot = fmaf(rq[1].y, (float)(int8_t)((k4 >> 24) & 0xFF), dot);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                uint16_t k2p = __ldg(reinterpret_cast<const uint16_t*>(kq + (lane * H2_PER_LANE + u) * 2));
                dot = fmaf(rq[u].x, (float)(int8_t)(k2p & 0xFF), dot);
                dot = fmaf(rq[u].y, (float)(int8_t)(k2p >> 8),   dot);
            }
        }
        dot *= ks;
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float p     = __expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        float p_vs = p * vs;
        if (H2_PER_LANE == 2) {
            uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vq + lane * 4));
            acc[0].x = fmaf(p_vs, (float)(int8_t)((v4 >>  0) & 0xFF), acc[0].x * alpha);
            acc[0].y = fmaf(p_vs, (float)(int8_t)((v4 >>  8) & 0xFF), acc[0].y * alpha);
            acc[1].x = fmaf(p_vs, (float)(int8_t)((v4 >> 16) & 0xFF), acc[1].x * alpha);
            acc[1].y = fmaf(p_vs, (float)(int8_t)((v4 >> 24) & 0xFF), acc[1].y * alpha);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                uint16_t v2p = __ldg(reinterpret_cast<const uint16_t*>(vq + (lane * H2_PER_LANE + u) * 2));
                acc[u].x = fmaf(p_vs, (float)(int8_t)(v2p & 0xFF), acc[u].x * alpha);
                acc[u].y = fmaf(p_vs, (float)(int8_t)(v2p >> 8),   acc[u].y * alpha);
            }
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
    size_t head_idx = (size_t)blockIdx.x * 8 + warp_id;
    size_t total_h  = (size_t)B * chunk_len * KV_H;
    if (head_idx >= total_h) return;

    int kv_h = head_idx % KV_H;
    size_t rem = head_idx / KV_H;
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
                               const int32_t * __restrict__ d_dyn_clen,
                               int B, int chunk_len, int seq_cap, int max_seq_len,
                               int Q_H, int KV_H, int q_row_stride,
                               float scale, int causal, float softcap, int window) {
    constexpr int H2_PER_LANE = HEAD_DIM / 64;
    constexpr int NG = HEAD_DIM / 32;
    int q_h  = blockIdx.x % Q_H;
    int b    = blockIdx.x / Q_H;
    int s    = tkm_kv_row();
    int eff_clen = d_dyn_clen ? *d_dyn_clen : chunk_len;
    if (eff_clen < 1) eff_clen = 1;
    if (eff_clen > chunk_len) eff_clen = chunk_len;
    if (b >= B || s >= eff_clen) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kv_h = q_h / (Q_H / KV_H);
    int g_lane = (lane * H2_PER_LANE * 2) >> 5;

    int base_pos = *d_base_pos;
    int q_pos = base_pos + s;
    if (q_pos >= max_seq_len) q_pos = max_seq_len - 1;
    int max_k = causal ? q_pos : (base_pos + eff_clen - 1);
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
        if (H2_PER_LANE == 2) {
            uint2 kv_u2 = __ldg(reinterpret_cast<const uint2*>(&k2[lane * 2]));
            float2 kv0 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u2.x));
            float2 kv1 = __half22float2(*reinterpret_cast<const __half2*>(&kv_u2.y));
            dot = fmaf(rq[0].x, kv0.x, dot);
            dot = fmaf(rq[0].y, kv0.y, dot);
            dot = fmaf(rq[1].x, kv1.x, dot);
            dot = fmaf(rq[1].y, kv1.y, dot);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                float2 kv = __half22float2(__ldg(&k2[lane * H2_PER_LANE + u]));
                dot = fmaf(rq[u].x, kv.x, dot);
                dot = fmaf(rq[u].y, kv.y, dot);
            }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;
        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float p     = __expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        if (H2_PER_LANE == 2) {
            uint2 vv_u2 = __ldg(reinterpret_cast<const uint2*>(&v2[lane * 2]));
            float2 vv0 = __half22float2(*reinterpret_cast<const __half2*>(&vv_u2.x));
            float2 vv1 = __half22float2(*reinterpret_cast<const __half2*>(&vv_u2.y));
            acc[0].x = fmaf(p, vv0.x, acc[0].x * alpha);
            acc[0].y = fmaf(p, vv0.y, acc[0].y * alpha);
            acc[1].x = fmaf(p, vv1.x, acc[1].x * alpha);
            acc[1].y = fmaf(p, vv1.y, acc[1].y * alpha);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                float2 vv = __half22float2(__ldg(&v2[lane * H2_PER_LANE + u]));
                acc[u].x = fmaf(p, vv.x, acc[u].x * alpha);
                acc[u].y = fmaf(p, vv.y, acc[u].y * alpha);
            }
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
        if (H2_PER_LANE == 2) {
            uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kq + lane * 4));
            dot = fmaf(rq[0].x, (float)(int8_t)((k4 >>  0) & 0xFF), dot);
            dot = fmaf(rq[0].y, (float)(int8_t)((k4 >>  8) & 0xFF), dot);
            dot = fmaf(rq[1].x, (float)(int8_t)((k4 >> 16) & 0xFF), dot);
            dot = fmaf(rq[1].y, (float)(int8_t)((k4 >> 24) & 0xFF), dot);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                uint16_t k2p = __ldg(reinterpret_cast<const uint16_t*>(kq + (lane * H2_PER_LANE + u) * 2));
                dot = fmaf(rq[u].x, (float)(int8_t)(k2p & 0xFF), dot);
                dot = fmaf(rq[u].y, (float)(int8_t)(k2p >> 8),   dot);
            }
        }
        dot *= ks;
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, m);
        if (softcap > 0.0f) dot = tanhf(dot / softcap) * softcap;
        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float p     = __expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        float p_vs = p * vs;
        if (H2_PER_LANE == 2) {
            uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vq + lane * 4));
            acc[0].x = fmaf(p_vs, (float)(int8_t)((v4 >>  0) & 0xFF), acc[0].x * alpha);
            acc[0].y = fmaf(p_vs, (float)(int8_t)((v4 >>  8) & 0xFF), acc[0].y * alpha);
            acc[1].x = fmaf(p_vs, (float)(int8_t)((v4 >> 16) & 0xFF), acc[1].x * alpha);
            acc[1].y = fmaf(p_vs, (float)(int8_t)((v4 >> 24) & 0xFF), acc[1].y * alpha);
        } else {
            #pragma unroll
            for (int u = 0; u < H2_PER_LANE; u++) {
                uint16_t v2p = __ldg(reinterpret_cast<const uint16_t*>(vq + (lane * H2_PER_LANE + u) * 2));
                acc[u].x = fmaf(p_vs, (float)(int8_t)(v2p & 0xFF), acc[u].x * alpha);
                acc[u].y = fmaf(p_vs, (float)(int8_t)(v2p >> 8),   acc[u].y * alpha);
            }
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

void tkm_gpu_launch_gqa_kvcache_step(TkmRuntime *rt, const TkmNode *n, int slot,
                                    int B, int clen, int seq_cap,
                                    const int32_t *d_dyn_clen,
                                    const __half *Q_p, const __half *K_p, const __half *V_p,
                                    __half *out_ptr) {
    int hd = n->head_dim;
    if (hd != 64 && hd != 128) {
        fprintf(stderr, "[TKM KV-Cache Error] Unsupported head_dim=%d (only 64 and 128 are supported).\n", hd);
        return;
    }
    int fused = (n->in1 < 0);
    int q_stride  = fused ? ((n->q_heads + 2 * n->kv_heads) * hd) : (n->q_heads * hd);
    int kv_stride = fused ? q_stride : (n->kv_heads * hd);
    float sc = 1.0f / sqrtf((float)hd);
    int n_splits = rt->kv.splitkv_num_splits;
    dim3 grid_kv = tkm_kv_grid(B, n->q_heads, clen);
    int use_split = (n_splits > 1 && grid_kv.z == 1 && clen <= rt->kv.splitkv_max_clen &&
                     rt->kv.d_splitkv_ml && rt->kv.d_splitkv_acc) ? 1 : 0;

    if (rt->kv.kv_quant == TKM_KV_INT8) {
        unsigned wr_blks = tkm_kv_write_blocks((size_t)B * clen * n->kv_heads, 8);
        if (hd == 64) {
            k_kvcache_write_q8<64><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
            tkm_check_launch("k_kvcache_write_q8", n->id, wr_blks, 256);
        } else {
            k_kvcache_write_q8<128><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
            tkm_check_launch("k_kvcache_write_q8", n->id, wr_blks, 256);
        }
        if (use_split) {
            dim3 g_part(grid_kv.x, grid_kv.y, n_splits);
            dim3 g_red = grid_kv;
            if (hd == 64) {
                k_gqa_splitkv_part_q8<64, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_part_q8", n->id, g_part, 128);
                k_gqa_splitkv_reduce_h<64><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_reduce_h", n->id, g_red, 32);
            } else {
                k_gqa_splitkv_part_q8<128, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_part_q8", n->id, g_part, 128);
                k_gqa_splitkv_reduce_h<128><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_reduce_h", n->id, g_red, 32);
            }
        } else {
            if (hd == 64) {
                k_gqa_kvcache_attn_fwd_q8<64, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
                tkm_check_launch("k_gqa_kvcache_attn_fwd_q8", n->id, grid_kv, 256);
            } else {
                k_gqa_kvcache_attn_fwd_q8<128, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q8[slot], rt->kv.d_v_q8[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    out_ptr, rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
                tkm_check_launch("k_gqa_kvcache_attn_fwd_q8", n->id, grid_kv, 256);
            }
        }
    } else if (rt->kv.kv_quant == TKM_KV_INT4) {
        unsigned wr_blks = tkm_kv_write_blocks((size_t)B * clen * n->kv_heads, 8);
        if (hd == 64) {
            k_kvcache_write_q4<64><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
            tkm_check_launch("k_kvcache_write_q4", n->id, wr_blks, 256);
        } else {
            k_kvcache_write_q4<128><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                n->kv_heads, kv_stride);
            tkm_check_launch("k_kvcache_write_q4", n->id, wr_blks, 256);
        }
        if (use_split) {
            dim3 g_part(grid_kv.x, grid_kv.y, n_splits);
            dim3 g_red = grid_kv;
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
                tkm_check_launch("k_gqa_splitkv_part_q4", n->id, g_part, 128);
                k_gqa_splitkv_reduce_h<64><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_reduce_h", n->id, g_red, 32);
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
                tkm_check_launch("k_gqa_splitkv_part_q4", n->id, g_part, 128);
                k_gqa_splitkv_reduce_h<128><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_reduce_h", n->id, g_red, 32);
            }
        } else {
            if (hd == 64) {
                k_gqa_kvcache_attn_fwd_q4<64, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                    rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                    out_ptr, rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
                tkm_check_launch("k_gqa_kvcache_attn_fwd_q4", n->id, grid_kv, 256);
            } else {
                k_gqa_kvcache_attn_fwd_q4<128, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_q4[slot], rt->kv.d_v_q4[slot],
                    rt->kv.d_k_sc[slot], rt->kv.d_v_sc[slot],
                    rt->kv.d_k_zp[slot], rt->kv.d_v_zp[slot],
                    rt->kv.d_k_ex_val[slot], rt->kv.d_k_ex_idx[slot],
                    out_ptr, rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
                tkm_check_launch("k_gqa_kvcache_attn_fwd_q4", n->id, grid_kv, 256);
            }
        }
    } else {
        unsigned wr_blks = tkm_kv_write_blocks((size_t)B * clen * n->kv_heads * (hd / 2), 256);
        k_kvcache_write_h<<<wr_blks, 256, 0, rt->stream>>>(
            K_p, V_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
            rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
            n->kv_heads, hd, kv_stride);
        tkm_check_launch("k_kvcache_write_h", n->id, wr_blks, 256);
        if (use_split) {
            dim3 g_part(grid_kv.x, grid_kv.y, n_splits);
            dim3 g_red = grid_kv;
            if (hd == 64) {
                k_gqa_splitkv_part_h<64, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_part_h", n->id, g_part, 128);
                k_gqa_splitkv_reduce_h<64><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_reduce_h", n->id, g_red, 32);
            } else {
                k_gqa_splitkv_part_h<128, 4><<<g_part, 128, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_part_h", n->id, g_part, 128);
                k_gqa_splitkv_reduce_h<128><<<g_red, 32, 0, rt->stream>>>(
                    rt->kv.d_splitkv_ml, rt->kv.d_splitkv_acc, out_ptr,
                    rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->causal, n->sliding_window, n_splits);
                tkm_check_launch("k_gqa_splitkv_reduce_h", n->id, g_red, 32);
            }
        } else {
            if (hd == 64) {
                k_gqa_kvcache_attn_fwd_h<64, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
                tkm_check_launch("k_gqa_kvcache_attn_fwd_h", n->id, grid_kv, 256);
            } else {
                k_gqa_kvcache_attn_fwd_h<128, 8><<<grid_kv, 256, 0, rt->stream>>>(
                    Q_p, rt->kv.d_k_cache[slot], rt->kv.d_v_cache[slot],
                    out_ptr, rt->kv.d_kv_pos, d_dyn_clen, B, clen, seq_cap, rt->kv.max_seq_len,
                    n->q_heads, n->kv_heads, q_stride, sc, n->causal,
                    n->attn_softcap, n->sliding_window);
                tkm_check_launch("k_gqa_kvcache_attn_fwd_h", n->id, grid_kv, 256);
            }
        }
    }
}
