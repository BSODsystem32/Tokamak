// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_flash_attn_bwd_dq.cu -- FlashAttention-2 Tensor Core (WMMA) Backward dQ Kernels & Dispatcher */
#include "tkm_gpu_internal.cuh"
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

    alignas(16) __shared__ WmmaT  s_q[32][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_do[32][HEAD_PAD];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ WmmaT  s_k[2][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_v[2][16][HEAD_PAD];
#else
    alignas(16) __shared__ WmmaT  s_k[1][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_v[1][16][HEAD_PAD];
#endif
    __shared__ float  s_s[2][16][SMEM_PAD_16];
    __shared__ float  s_dp[2][16][SMEM_PAD_16];
    alignas(16) __shared__ WmmaT  s_ds[2][16][SMEM_PAD_16];

    const ActT *b_q    = Q_ptr  + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const ActT *b_k    = K_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v    = V_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_out  = out    + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    const ActT *b_dout = dout   + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    ActT       *b_dq   = dQ_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;

    const bool qdo_aligned4 = ((((uintptr_t)b_q | (uintptr_t)b_dout) & 3u) == 0u) && ((q_row_stride & 1) == 0) && ((out_stride & 1) == 0);
    for (int i = tid * 2; i < 32 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = q_blk * 32 + r;
        if (g_r < Seq) {
            if (qdo_aligned4) {
                *reinterpret_cast<uint32_t*>(&s_q[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_q[(size_t)g_r * q_row_stride + c]);
                *reinterpret_cast<uint32_t*>(&s_do[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_dout[(size_t)g_r * out_stride + c]);
            } else {
                const WmmaT *qp  = reinterpret_cast<const WmmaT*>(&b_q[(size_t)g_r * q_row_stride + c]);
                const WmmaT *dop = reinterpret_cast<const WmmaT*>(&b_dout[(size_t)g_r * out_stride + c]);
                s_q[r][c]  = qp[0];  s_q[r][c + 1]  = qp[1];
                s_do[r][c] = dop[0]; s_do[r][c + 1] = dop[1];
            }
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
        lse_row = save_lse[((size_t)b * (size_t)Q_H + (size_t)q_h) * (size_t)Seq + (size_t)(q_base + lane)];
        const ActT *o_ptr  = b_out  + (size_t)(q_base + lane) * out_stride;
        const ActT *do_ptr = b_dout + (size_t)(q_base + lane) * out_stride;
        float sum_d = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) sum_d += tkm_to_float<ActT>(o_ptr[d]) * tkm_to_float<ActT>(do_ptr[d]);
        D_row = sum_d;
    }

    const int kv_end = causal ? (((q_blk + 1) * 32 < Seq) ? ((q_blk + 1) * 32) : Seq) : Seq;
    const int num_tiles = (kv_end + 15) >> 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const bool use_cp_async = ((((uintptr_t)b_k | (uintptr_t)b_v) & 15u) == 0u) && ((kv_row_stride & 7) == 0);
    if (num_tiles > 0) {
        if (use_cp_async) {
            tkm_fa2_load_pair_16_async<HEAD_DIM, HEAD_PAD>(s_k[0], s_v[0], b_k, kv_row_stride, b_v, kv_row_stride, 0, Seq, tid);
        } else {
            tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_k[0], s_v[0], b_k, kv_row_stride, b_v, kv_row_stride, 0, Seq, tid);
        }
    }
#endif

    for (int t = 0; t < num_tiles; t++) {
        int kv_base = t * 16;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        int cur = t & 1;
        if (use_cp_async) {
            if (t + 1 < num_tiles) {
                tkm_fa2_load_pair_16_async<HEAD_DIM, HEAD_PAD>(s_k[cur ^ 1], s_v[cur ^ 1], b_k, kv_row_stride, b_v, kv_row_stride, kv_base + 16, Seq, tid);
                tkm_cp_async_wait<1>();
            } else {
                tkm_cp_async_wait<0>();
            }
        } else if (t > 0) {
            tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_k[cur], s_v[cur], b_k, kv_row_stride, b_v, kv_row_stride, kv_base, Seq, tid);
        }
        __syncthreads();
#else
        const int cur = 0;
        tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_k[0], s_v[0], b_k, kv_row_stride, b_v, kv_row_stride, kv_base, Seq, tid);
        __syncthreads();
#endif

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s, frag_dp;
        wmma::fill_fragment(frag_s, 0.0f);
        wmma::fill_fragment(frag_dp, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_kt, frag_vt;
            wmma::load_matrix_sync(frag_kt, &s_k[cur][0][ks * 16], HEAD_PAD);
            wmma::load_matrix_sync(frag_vt, &s_v[cur][0][ks * 16], HEAD_PAD);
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
            wmma::load_matrix_sync(frag_k_row, &s_k[cur][0][d * 16], HEAD_PAD);
            wmma::mma_sync(frag_dq[d], frag_ds, frag_k_row, frag_dq[d]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int d = 0; d < HEAD_DIM / 16; d++) {
        /* Fixed stride: SMEM_PAD_16 (24) matching s_s[2][16][SMEM_PAD_16] */
        wmma::store_matrix_sync(&s_s[warp_id][0][0], frag_dq[d], SMEM_PAD_16, wmma::mem_row_major);
        __syncwarp();
        if (lane < 16 && (q_base + lane) < Seq) {
            ActT *dq_row = b_dq + (size_t)(q_base + lane) * q_row_stride + d * 16;
            #pragma unroll
            for (int c = 0; c < 16; c++) {
                dq_row[c] = tkm_from_float<ActT>(tkm_to_float<ActT>(dq_row[c]) + s_s[warp_id][lane][c]);
            }
        }
        __syncwarp();
    }
}

int tkm_gpu_launch_flash_attn_tc_bwd_dq(TkmRuntime *rt, const TkmNode *n, int nid,
                                        const __half *Q_p, const __half *K_p, const __half *V_p,
                                        const __half *out_act, const __half *dout, __half *dQ_p,
                                        dim3 grid_q, int B, int Seq,
                                        int q_stride, int kv_stride, float sc) {
    int hd = n->head_dim;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (hd == 64 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<64, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 80 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<80, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 96 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<96, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 128 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<128, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 64) {
        k_gqa_flash_attn_tc_bwd_dq<64><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 80) {
        k_gqa_flash_attn_tc_bwd_dq<80><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 96) {
        k_gqa_flash_attn_tc_bwd_dq<96><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 128) {
        k_gqa_flash_attn_tc_bwd_dq<128><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    }
    return 0;
}
