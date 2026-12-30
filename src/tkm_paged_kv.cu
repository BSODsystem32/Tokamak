// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_paged_kv.cu -- Block-Table Paged KV-Cache (CoW Prefix Sharing) & Batch Decode */
#include "tkm_gpu_internal.cuh"
#include "tkm_sampling_helpers.cuh"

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
    size_t total_h2 = (size_t)B_run * act_clen * KV_H * hd2;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_h2) return;

    int d2   = idx % hd2; size_t rem = idx / hd2;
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
    size_t head_idx = (size_t)blockIdx.x * 8 + warp_id;
    size_t total_h  = (size_t)B_run * act_clen * KV_H;
    if (head_idx >= total_h) return;

    int kv_h = head_idx % KV_H;
    size_t rem = head_idx / KV_H;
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
    int s   = tkm_kv_row();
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
        int blk_idx = t >> 4;
        if (blk_idx < 0 || blk_idx >= max_blocks_per_seq) continue;
        int phy_blk = __ldg(&bt[blk_idx]);
        if (phy_blk < 0) continue;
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
    int s   = tkm_kv_row();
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
        int blk_idx = t >> 4;
        if (blk_idx < 0 || blk_idx >= max_blocks_per_seq) continue;
        int phy_blk = __ldg(&bt[blk_idx]);
        if (phy_blk < 0) continue;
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
    int s    = tkm_kv_row();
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
        int blk_idx = t >> 4;
        if (blk_idx < 0 || blk_idx >= max_blocks_per_seq) continue;
        int phy_blk = __ldg(&bt[blk_idx]);
        if (phy_blk < 0) continue;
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

__global__ __launch_bounds__(TKM_MAX_PAGED_SEQS)
void k_paged_publish_step(const TkmPagedStep * __restrict__ steps,
                            int32_t * __restrict__ seq_ids, int32_t * __restrict__ positions,
                            int32_t * __restrict__ tokens, int32_t * __restrict__ rope,
                            int32_t * __restrict__ history, int32_t * __restrict__ lengths,
                            int32_t * __restrict__ table, int pitch, int batch, int cap, int max_len) {
    int b = threadIdx.x;
    if (b == 0) rope[0] = -1;
    if (b >= cap) return;
    if (b >= batch) {
        tokens[b] = rope[b + 1] = 0;
        return;
    }
    TkmPagedStep step = steps[b];
    int sid = step.sid, pos = step.position;
    seq_ids[b] = sid;
    positions[b] = rope[b + 1] = pos;
    tokens[b] = step.token;
    if (step.dirty_block >= 0)
        table[(size_t)sid * pitch + pos / TKM_PAGED_BLOCK_SIZE] = step.dirty_block;
    history[(size_t)sid * max_len + pos] = step.token;
    lengths[b] = pos + 1;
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

void tkm_gpu_free_paged_kv(TkmRuntime *rt) {
    if (!rt) return;
    TkmPagedKv *pk = &rt->paged;
    if (pk->prefill_mod)     cuModuleUnload(pk->prefill_mod);
    if (pk->batch_mod)       cuModuleUnload(pk->batch_mod);
    if (pk->d_prefill_arena) cudaFree(pk->d_prefill_arena);
    if (pk->d_batch_arena)   cudaFree(pk->d_batch_arena);
    if (pk->d_block_table)   cudaFree(pk->d_block_table);
    if (pk->h_steps)         cudaFreeHost(pk->h_steps);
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
    tkm_graph_free(&pk->prefill_graph);
    tkm_graph_free(&pk->batch_graph);
    free(pk->node_to_kv_slot);
    free(pk->prefill_fwd_funcs);
    free(pk->batch_fwd_funcs);
    free(pk->h_block_table);
    memset(pk, 0, sizeof(*pk));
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
    tkm_graph_clone(dst_g, src_g);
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
        int bx = 256;
        tkm_compute_plasma_group_launch_dims(dst_g, pg, batch_sz * seq_len,
                                             &pg->fwd_sig.grid_x, &pg->bwd_sig.grid_x, &bx);
        pg->fwd_sig.block_x = pg->bwd_sig.block_x = bx;
    }
    tkm_plan_memory_ex(dst_g, 0);
}

extern "C" void tkm_build_paged_sub_graph_for_audit(const TkmGraph *src_g, TkmGraph *dst_g,
                                                    int logits_nid, int batch_sz, int seq_len) {
    init_sub_graph_for_batch_seq(src_g, dst_g, logits_nid, batch_sz, seq_len);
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
    dim3 grid_attn = tkm_kv_grid(B_run, n->q_heads, act_clen);

    if (pk->kv_quant == TKM_KV_INT8 && (hd == 64 || hd == 128) && pk->d_k_pool_q8[slot]) {
        unsigned wr_blks = tkm_kv_write_blocks((size_t)B_run * act_clen * n->kv_heads, 8);
        if (hd == 64) {
            k_paged_kv_write_q8<64><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot],
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq, n->kv_heads, kv_stride);
            tkm_check_launch("k_paged_kv_write_q8", n->id, wr_blks, 256);
            k_gqa_paged_attn_fwd_q8<64, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
            tkm_check_launch("k_gqa_paged_attn_fwd_q8", n->id, grid_attn, 256);
        } else {
            k_paged_kv_write_q8<128><<<wr_blks, 256, 0, rt->stream>>>(
                K_p, V_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot],
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq, n->kv_heads, kv_stride);
            tkm_check_launch("k_paged_kv_write_q8", n->id, wr_blks, 256);
            k_gqa_paged_attn_fwd_q8<128, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_q8[slot], pk->d_v_pool_q8[slot],
                pk->d_k_pool_sc[slot], pk->d_v_pool_sc[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
            tkm_check_launch("k_gqa_paged_attn_fwd_q8", n->id, grid_attn, 256);
        }
    } else {
        unsigned wr_blks = tkm_kv_write_blocks((size_t)B_run * act_clen * n->kv_heads * (hd / 2), 256);
        k_paged_kv_write_h<<<wr_blks, 256, 0, rt->stream>>>(
            K_p, V_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot],
            pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
            B_run, act_clen, seq_cap, pk->max_blocks_per_seq, n->kv_heads, hd, kv_stride);
        tkm_check_launch("k_paged_kv_write_h", n->id, wr_blks, 256);
        if (hd == 64) {
            k_gqa_paged_attn_fwd_h<64, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
            tkm_check_launch("k_gqa_paged_attn_fwd_h", n->id, grid_attn, 256);
        } else if (hd == 128) {
            k_gqa_paged_attn_fwd_h<128, 8><<<grid_attn, 256, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
            tkm_check_launch("k_gqa_paged_attn_fwd_h", n->id, grid_attn, 256);
        } else {
            k_gqa_paged_attn_generic_h<<<grid_attn, 32, 0, rt->stream>>>(
                Q_p, pk->d_k_pool_h[slot], pk->d_v_pool_h[slot], out_ptr,
                pk->d_block_table, pk->d_seq_ids, pk->d_base_pos,
                B_run, act_clen, seq_cap, pk->max_blocks_per_seq,
                n->q_heads, n->kv_heads, hd, q_stride, sc, n->causal, n->attn_softcap, n->sliding_window);
            tkm_check_launch("k_gqa_paged_attn_generic_h", n->id, grid_attn, 32);
        }
    }
}

/* Audit only. Bypass prompt chunking on a dedicated, single-sequence cache,
   but exercise the same block allocator, KV writer and attention dispatch. */
extern "C" int tkm_audit_paged_step(TkmRuntime *rt, int rows, int hd, TkmKvQuantType quant,
                                    const __half *values, __half *output) {
    TkmPagedKv *pk = &rt->paged;
    if (!pk->enabled || pk->max_sequences != 1 || pk->num_kv_layers != 1 ||
        pk->kv_layer_heads[0] != 1 || pk->kv_layer_hd[0] != hd || pk->kv_quant != quant ||
        rows <= 0 || rows > pk->max_seq_len || tkm_runtime_paged_alloc_seq(rt) != 0) return 0;

    // Include a guard row for the extra CTA on an odd two-plane grid.
    const size_t elems = ((size_t)rows + 1) * hd;
    const size_t bytes = elems * sizeof(__half);
    __half *buf = NULL;
    cudaStream_t stream = rt->stream;
    // Finish the allocation-time table upload before rewriting the host table.
    int ok = cudaStreamSynchronize(stream) == cudaSuccess && paged_prepare_write_range(rt, 0, 0, rows);
    if (ok) {
        pk->seq_len[0] = rows;
        ok = cudaMalloc(&buf, 4 * bytes) == cudaSuccess &&
             cudaMemsetAsync(buf, 0, 2 * bytes, stream) == cudaSuccess &&
             cudaMemcpyAsync(buf + 2 * elems, values, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
             cudaMemcpyAsync(buf + 3 * elems, output, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
             cudaMemcpyAsync(pk->d_block_table, pk->h_block_table, pk->max_blocks_per_seq * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream) == cudaSuccess &&
             cudaMemsetAsync(pk->d_seq_ids, 0, sizeof(int32_t), stream) == cudaSuccess &&
             cudaMemsetAsync(pk->d_base_pos, 0, sizeof(int32_t), stream) == cudaSuccess;
    }
    if (ok) {
        TkmNode n = {};
        n.head_dim = hd;
        n.q_heads = n.kv_heads = 1;
        n.causal = n.sliding_window = 1;
        n.in1 = 0; // separate Q, K and V
        launch_gqa_paged_step(rt, &n, 0, 1, rows, rows + 1,
                              buf, buf + elems, buf + 2 * elems, buf + 3 * elems);
        ok = cudaPeekAtLastError() == cudaSuccess &&
             cudaMemcpyAsync(output, buf + 3 * elems, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) ok = 0;
    if (buf && cudaFree(buf) != cudaSuccess) ok = 0;
    tkm_runtime_paged_free_seq(rt, 0);
    return ok;
}

static void exec_paged_sub_graph(TkmRuntime *rt, const TkmGraph *sg, uint8_t *arena,
                                 const CUfunction *fwd_funcs,
                                 int B_run, int act_clen, int seq_cap,
                                 int is_prefill, int need_logits) {
    TkmPagedKv *pk = &rt->paged;
    pk->paged_pos_active = 1;

    uint8_t *executed_grp = rt->h_exec_grp_scratch;
    if (sg->num_groups > 0) memset(executed_grp, 0, (size_t)sg->num_groups);
    for (int i = 1; i <= pk->logits_nid; i++) {
        const TkmNode *n = &sg->nodes[i];
        if (n->dead) continue;

        if (n->plasma_grp >= 0) {
            int gid = n->plasma_grp;
            if (sg->groups[gid].out_node_id == i && !executed_grp[gid]) {
                executed_grp[gid] = 1;
                tkm_gpu_launch_sub_plasma_sig(rt, sg, arena, fwd_funcs[gid], &sg->groups[gid].fwd_sig);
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
                tkm_gpu_exec_moe_fwd_ex(rt, i, n, rows, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_FC:
            case OP_FC_TWIN_FUSED:
            case OP_FC_QKV_FUSED: {
                if (is_prefill && i == pk->logits_nid && n->op == OP_FC) {
                    if (need_logits) {
                        int K_in = rt->nstate[i].in_dim;
                        const __half *row_in = ((const __half*)in_ptr) + (size_t)(act_clen - 1) * (size_t)K_in;
                        tkm_gpu_exec_fc_or_quant_lora_fwd(rt, i, n, 1, row_in, out_ptr);
                    }
                    break;
                }
                tkm_gpu_exec_fc_or_quant_lora_fwd(rt, i, n, rows, in_ptr, out_ptr);
                break;
            }
            case OP_CONV1D: {
                tkm_gpu_exec_conv1d_fwd(rt, i, n, B_run, act_clen, seq_cap, NULL, pk->d_seq_ids,
                                n->causal ? 1 : 0, 0, in_ptr, out_ptr);
                break;
            }
            case OP_CROSS_ATTN: {
                tkm_gpu_exec_cross_attn_fwd(rt, i, n, B_run, seq_cap, NULL, 0, in_ptr, out_ptr);
                break;
            }
            case OP_GATED_DELTANET: {
                tkm_gpu_exec_gdn_fwd(rt, i, n, B_run, act_clen, seq_cap, NULL, pk->d_seq_ids,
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
    TKM_SET_DEV(rt);
    if (rt->compute_dtype == TKM_DTYPE_BF16) {
        fprintf(stderr, "[TKM API Error] Paged KV-cache does not yet support BF16 runtimes; use FP16.\n");
        return 0;
    }
    TkmPagedKvCfg c = cfg ? *cfg : tkm_paged_kv_cfg_default();
    if (c.block_size <= 0) c.block_size = TKM_PAGED_BLOCK_SIZE;
    if (c.block_size != TKM_PAGED_BLOCK_SIZE) return 0;
    if (c.num_blocks < 4 || c.max_sequences < 1 || c.max_sequences > TKM_MAX_PAGED_SEQS || c.max_seq_len < 16) return 0;
    if (c.kv_quant != TKM_KV_FP16 && c.kv_quant != TKM_KV_INT8) return 0;

    const TkmGraph *g = &rt->graph;
    if (tkm_gpu_graph_first_embedding_vocab(g) <= 0) return 0;

    int last_id = g->num_nodes - 1;
    while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int logits_nid = last_id;
    if (g->nodes[last_id].op == OP_SOFTMAX_CE ||
        g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
        g->nodes[last_id].op == OP_SOFTMAX_MSE) {
        logits_nid = g->nodes[last_id].in0;
    }
    if (logits_nid <= 0 || g->nodes[logits_nid].out_buf_id < 0) return 0;
    if (!tkm_kv_layout_supported(g, logits_nid)) return 0;

    tkm_gpu_free_paged_kv(rt);
    TkmPagedKv *pk = &rt->paged;
    size_t n_nodes_alloc = (size_t)(g->num_nodes > 0 ? g->num_nodes : 1);
    pk->node_to_kv_slot = (int*)malloc(n_nodes_alloc * sizeof(int));
    for (size_t i = 0; i < n_nodes_alloc; i++) pk->node_to_kv_slot[i] = -1;

    int num_kv = 0, has_rec = 0;
    for (int i = 1; i <= logits_nid; i++) {
        const TkmNode *n = &g->nodes[i];
        if (n->dead) continue;
        if (n->op == OP_GQA_ATTN) {
            if (n->head_dim <= 0 || n->head_dim > 256) {
                fprintf(stderr, "[TKM Paged-KV Error] Node #%d (%s) head_dim=%d exceeds Paged-KV max 256.\n", i, n->tag, n->head_dim);
                free(pk->node_to_kv_slot); pk->node_to_kv_slot = NULL;
                return 0;
            }
            if (num_kv >= TKM_MAX_KV_LAYERS) {
                free(pk->node_to_kv_slot); pk->node_to_kv_slot = NULL;
                return 0;
            }
            pk->node_to_kv_slot[i]      = num_kv;
            pk->kv_layer_heads[num_kv]  = n->kv_heads;
            pk->kv_layer_hd[num_kv]     = n->head_dim;
            num_kv++;
        } else if (n->op == OP_GATED_DELTANET || (n->op == OP_CONV1D && n->causal)) {
            has_rec = 1;
        }
    }
    if (num_kv == 0 && !has_rec) {
        free(pk->node_to_kv_slot); pk->node_to_kv_slot = NULL;
        return 0;
    }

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
    pk->prefill_chunk_cap = (g_seq > 0) ? (g_seq < 64 ? g_seq : 64) : 32;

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
    int ws_realloc = (req_w4_ws > rt->w4_dequant_ws_elems || req_lora_ws > rt->lora_tmp_ws_elems);
    if (ws_realloc) {
        tkm_gpu_invalidate_step_graphs(rt);
        tkm_gpu_destroy_kv_graphs(rt);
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
    if (ws_realloc) {
        tkm_gpu_recapture_kv_decode_graph(rt);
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
        tkm_gpu_free_paged_kv(rt);
        return 0;
    }
    for (size_t p = 0; p < nb; p++) pk->h_block_parent[p] = -2;
    for (size_t i = 0; i < bt_elems; i++) pk->h_block_table[i] = -1;
    for (int s = 0; s < TKM_MAX_PAGED_SEQS; s++) pk->seq_last_seed[s] = UINT64_MAX;

    CUDA_CHECK(cudaMalloc(&pk->d_block_table, bt_elems * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(pk->d_block_table, pk->h_block_table, bt_elems * sizeof(int32_t), cudaMemcpyHostToDevice));

    init_sub_graph_for_batch_seq(g, &pk->prefill_graph, logits_nid, 1, pk->prefill_chunk_cap);
    char *pf_src = tkm_codegen_cuda_string(&pk->prefill_graph);
    if (!tkm_gpu_compile_nvrtc_module_ex2(rt->strict_ieee, rt->compute_dtype, 1,
                                          pf_src, "tkm_paged_prefill.cu", &pk->prefill_mod)) {
        free(pf_src);
        fprintf(stderr, "[TKM NVRTC Error] Failed to compile tkm_paged_prefill.cu\n");
        exit(1);
    }
    free(pf_src);
    pk->prefill_fwd_funcs = (CUfunction*)calloc((size_t)(pk->prefill_graph.num_groups > 0 ? pk->prefill_graph.num_groups : 1), sizeof(CUfunction));
    for (int gid = 0; gid < pk->prefill_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&pk->prefill_fwd_funcs[gid], pk->prefill_mod,
                                     pk->prefill_graph.groups[gid].fwd_sig.func_name));
    }
    size_t pf_sz = pk->prefill_graph.total_arena_bytes > 0 ? pk->prefill_graph.total_arena_bytes : 256;
    CUDA_CHECK(cudaMalloc(&pk->d_prefill_arena, pf_sz));
    CUDA_CHECK(cudaMemset(pk->d_prefill_arena, 0, pf_sz));

    init_sub_graph_for_batch_seq(g, &pk->batch_graph, logits_nid, pk->max_sequences, 1);
    char *bt_src = tkm_codegen_cuda_string(&pk->batch_graph);
    if (!tkm_gpu_compile_nvrtc_module_ex2(rt->strict_ieee, rt->compute_dtype, 1,
                                          bt_src, "tkm_paged_batch.cu", &pk->batch_mod)) {
        free(bt_src);
        fprintf(stderr, "[TKM NVRTC Error] Failed to compile tkm_paged_batch.cu\n");
        exit(1);
    }
    free(bt_src);
    pk->batch_fwd_funcs = (CUfunction*)calloc((size_t)(pk->batch_graph.num_groups > 0 ? pk->batch_graph.num_groups : 1), sizeof(CUfunction));
    for (int gid = 0; gid < pk->batch_graph.num_groups; gid++) {
        CU_CHECK(cuModuleGetFunction(&pk->batch_fwd_funcs[gid], pk->batch_mod,
                                     pk->batch_graph.groups[gid].fwd_sig.func_name));
    }
    size_t ba_sz = pk->batch_graph.total_arena_bytes > 0 ? pk->batch_graph.total_arena_bytes : 256;
    CUDA_CHECK(cudaMalloc(&pk->d_batch_arena, ba_sz));
    CUDA_CHECK(cudaMemset(pk->d_batch_arena, 0, ba_sz));

    int out_c = g->nodes[logits_nid].C;
    pk->mask_words = (out_c + 31) / 32;
    // Keep direct copies for tables no larger than a full batch of
    // descriptors (64 x 16 bytes). Larger tables only publish active rows.
    if (bt_elems * sizeof(int32_t) > TKM_MAX_PAGED_SEQS * sizeof(TkmPagedStep)) {
        // With UVA, cudaMallocHost returns the same address on host and device.
        // Each lane loads one aligned 16-byte record, once. Keep the bulk
        // path where mapped host memory is unavailable.
        int uva = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, rt->device_id));
        if (uva) {
            CUDA_CHECK(cudaMallocHost(&pk->h_steps, pk->max_sequences * sizeof(TkmPagedStep)));
        }
    }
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
    TKM_SET_DEV(rt);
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
    TKM_SET_DEV(rt);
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
    TKM_SET_DEV(rt);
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
    TKM_SET_DEV(rt);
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
        int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
        if (ln->op == OP_FC) {
            k_f16_to_f32<<<(out_c + 255) / 256, 256, 0, rt->stream>>>(out_h, pk->d_logits_f32, out_c, is_bf16);
        } else {
            k_extract_last_token_f32<<<(out_c + 255) / 256, 256, 0, rt->stream>>>(
                out_h, pk->d_logits_f32, 1, S_cap, last_clen - 1, out_c, is_bf16);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_last_logits, pk->d_logits_f32,
                                   (size_t)out_c * sizeof(float), cudaMemcpyDeviceToHost, rt->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
}

int tkm_runtime_paged_prefill_chunk(
    TkmRuntime    *rt,
    int            seq_id,
    const int32_t *h_full_prompt,
    int            total_prefill_len,
    int            max_chunk_tokens,
    int           *out_cached_tokens,
    int           *out_done) {
    if (out_cached_tokens) *out_cached_tokens = 0;
    if (out_done) *out_done = 0;
    if (!rt || !rt->paged.enabled || !h_full_prompt || total_prefill_len <= 0) return 0;
    TkmPagedKv *pk = &rt->paged;
    if (seq_id < 0 || seq_id >= pk->max_sequences || !pk->seq_active[seq_id]) return 0;
    if (total_prefill_len > pk->max_seq_len) return 0;

    int start_len = pk->seq_len[seq_id];
    if (start_len >= total_prefill_len) {
        if (out_done) *out_done = 1;
        return 1;
    }

    int32_t *bt = pk->h_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq;
    int matched = 0;

    /* Full-prompt Zero-Copy CoW Prefix Cache lookup on first chunk */
    if (start_len == 0 && pk->enable_prefix_caching && !pk->has_recurrent_nodes && !rt->cross_ctx_active) {
        int parent_blk = -1;
        uint64_t prev_hash = 0ULL;
        for (int b_idx = 0; (b_idx + 1) * TKM_PAGED_BLOCK_SIZE <= total_prefill_len; b_idx++) {
            const int32_t *t16 = h_full_prompt + (size_t)b_idx * TKM_PAGED_BLOCK_SIZE;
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
                                       h_full_prompt, (size_t)matched * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, rt->stream));
            pk->seq_len[seq_id]    = matched;
            pk->prefix_cache_hits += (size_t)matched;
            if (out_cached_tokens) *out_cached_tokens = matched;
        }
    }

    int cur_pos   = pk->seq_len[seq_id];
    int rem_total = total_prefill_len - cur_pos;
    if (rem_total <= 0) {
        CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq,
                                   bt, (size_t)pk->max_blocks_per_seq * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaStreamSynchronize(rt->stream));
        if (out_done) *out_done = 1;
        return 1;
    }

    int step_len = (max_chunk_tokens > 0 && max_chunk_tokens < rem_total) ? max_chunk_tokens : rem_total;
    if (!paged_prepare_write_range(rt, seq_id, cur_pos, step_len)) return 0;

    CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table + (size_t)seq_id * (size_t)pk->max_blocks_per_seq,
                               bt, (size_t)pk->max_blocks_per_seq * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));
    CUDA_CHECK(cudaMemcpyAsync(pk->d_history + (size_t)seq_id * (size_t)pk->max_seq_len + (size_t)cur_pos,
                               h_full_prompt + cur_pos, (size_t)step_len * sizeof(int32_t),
                               cudaMemcpyHostToDevice, rt->stream));

    int32_t sid32 = (int32_t)seq_id;
    CUDA_CHECK(cudaMemcpyAsync(pk->d_seq_ids, &sid32, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));

    int prev_full_blks = cur_pos / TKM_PAGED_BLOCK_SIZE;
    int S_cap = pk->prefill_chunk_cap;
    for (int off = 0; off < step_len; off += S_cap) {
        int clen = (step_len - off < S_cap) ? (step_len - off) : S_cap;
        int32_t bpos = (int32_t)pk->seq_len[seq_id];
        CUDA_CHECK(cudaMemcpyAsync(pk->d_rope_pos, &bpos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(pk->d_base_pos, &bpos, sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (clen < S_cap) {
            CUDA_CHECK(cudaMemsetAsync(pk->d_tok_in_i32, 0, (size_t)S_cap * sizeof(int32_t), rt->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(pk->d_tok_in_i32, h_full_prompt + cur_pos + off,
                                   (size_t)clen * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        exec_paged_sub_graph(rt, &pk->prefill_graph, pk->d_prefill_arena, pk->prefill_fwd_funcs,
                             1, clen, S_cap, 1, 0);
        pk->seq_len[seq_id] += clen;
    }

    if (pk->enable_prefix_caching && !pk->has_recurrent_nodes && !rt->cross_ctx_active) {
        int new_full_blks = pk->seq_len[seq_id] / TKM_PAGED_BLOCK_SIZE;
        for (int b_idx = prev_full_blks; b_idx < new_full_blks; b_idx++) {
            int parent_blk = (b_idx > 0) ? bt[b_idx - 1] : -1;
            paged_try_register_cached_block(pk, bt[b_idx], parent_blk,
                                            h_full_prompt + (size_t)b_idx * TKM_PAGED_BLOCK_SIZE);
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(rt->stream));
    if (out_done) *out_done = (pk->seq_len[seq_id] >= total_prefill_len) ? 1 : 0;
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
    int32_t prep_slot[TKM_MAX_PAGED_SEQS];
    int32_t prep_prev_blk[TKM_MAX_PAGED_SEQS];
    for (int b = 0; b < batch_count; b++) {
        int sid = h_seq_ids[b];
        if (sid < 0 || sid >= pk->max_sequences || !pk->seq_active[sid] || seen_seq[sid]) return 0;
        if (pk->seq_len[sid] >= pk->max_seq_len) return 0;
        seen_seq[sid] = 1;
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
        if (pk->h_steps) {
            pk->h_steps[b] = {sid, pk->seq_len[sid], h_step_tokens[b],
                              cur_after == prep_prev_blk[b] ? -1 : cur_after};
        }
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

    if (pk->h_steps) {
        /* Publish only after the entire batch commits. Each unique sequence
           changes at most one slot. Both public callers synchronize rt->stream
           before the next batch can reuse this pinned host buffer. */
        k_paged_publish_step<<<1, TKM_MAX_PAGED_SEQS, 0, rt->stream>>>(
            pk->h_steps, pk->d_seq_ids, pk->d_base_pos, pk->d_tok_in_i32, pk->d_rope_pos,
            pk->d_history, pk->d_hist_lens, pk->d_block_table, pk->max_blocks_per_seq,
            batch_count, pk->max_sequences, pk->max_seq_len);
        tkm_check_launch("k_paged_publish_step", pk->logits_nid, 1, TKM_MAX_PAGED_SEQS);
    } else {
        int32_t h_bpos[TKM_MAX_PAGED_SEQS], h_hlen[TKM_MAX_PAGED_SEQS];
        int32_t h_rope[1 + TKM_MAX_PAGED_SEQS] = {-1};
        for (int b = 0; b < batch_count; ++b) {
            h_bpos[b] = h_rope[b + 1] = pk->seq_len[h_seq_ids[b]];
            h_hlen[b] = h_bpos[b] + 1;
        }
        size_t bt_elems = (size_t)pk->max_sequences * (size_t)pk->max_blocks_per_seq;
        CUDA_CHECK(cudaMemcpyAsync(pk->d_block_table, pk->h_block_table, bt_elems * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(pk->d_seq_ids,     h_seq_ids, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(pk->d_base_pos,    h_bpos, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(pk->d_hist_lens,   h_hlen, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        CUDA_CHECK(cudaMemcpyAsync(pk->d_rope_pos,    h_rope, (size_t)(1 + pk->max_sequences) * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));
        if (batch_count < pk->max_sequences) {
            CUDA_CHECK(cudaMemsetAsync(pk->d_tok_in_i32, 0, (size_t)pk->max_sequences * sizeof(int32_t), rt->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(pk->d_tok_in_i32,  h_step_tokens, (size_t)batch_count * sizeof(int32_t), cudaMemcpyHostToDevice, rt->stream));

        k_paged_record_history<<<(batch_count + 255) / 256, 256, 0, rt->stream>>>(
            pk->d_seq_ids, pk->d_base_pos, pk->d_tok_in_i32, pk->d_history, batch_count, 1, 1, pk->max_seq_len);
        tkm_check_launch("k_paged_record_history", pk->logits_nid, (batch_count + 255) / 256, 256);
    }

    exec_paged_sub_graph(rt, &pk->batch_graph, pk->d_batch_arena, pk->batch_fwd_funcs,
                         batch_count, 1, 1, 0, 1);

    int out_c = pk->batch_graph.nodes[pk->logits_nid].C;
    int out_elems = batch_count * out_c;
    k_f16_to_f32<<<(out_elems + 255) / 256, 256, 0, rt->stream>>>(
        (const __half*)(pk->d_batch_arena + pk->batch_graph.nodes[pk->logits_nid].out_offset),
        pk->d_logits_f32, out_elems, (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0);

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
    TKM_SET_DEV(rt);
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
    TKM_SET_DEV(rt);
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

