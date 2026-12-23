// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_flash_attn_bwd_dkv.cu -- FlashAttention-2 Tensor Core (WMMA) Backward dK/dV Kernels & Dispatcher */
#include "tkm_gpu_internal.cuh"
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ WmmaT  s_q[2][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_do[2][16][HEAD_PAD];
#else
    alignas(16) __shared__ WmmaT  s_q[1][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_do[1][16][HEAD_PAD];
#endif
    __shared__ float  s_s[2][16][SMEM_PAD_16];
    __shared__ float  s_dp[2][16][SMEM_PAD_16];
    alignas(16) __shared__ WmmaT  s_pt[2][16][SMEM_PAD_16];
    alignas(16) __shared__ WmmaT  s_dst[2][16][SMEM_PAD_16];
    __shared__ float  s_lse[16];
    __shared__ float  s_D[16];

    const ActT *b_k = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT *b_dk      = dK_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT *b_dv      = dV_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;

    /* Reuse s_q (warp 0) and s_do (warp 1) to stage K_warp and V_warp into register WMMA fragments */
    wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_kt[HEAD_DIM / 16];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_vt[HEAD_DIM / 16];

    const bool kv_aligned4 = ((((uintptr_t)b_k | (uintptr_t)b_v) & 3u) == 0u) && ((kv_row_stride & 1) == 0);
    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        WmmaT *dst_k = (warp_id == 0) ? &s_q[0][r][c] : &s_do[0][r][c];
        if (g_r < Seq) {
            if (kv_aligned4) {
                *reinterpret_cast<uint32_t*>(dst_k) = *reinterpret_cast<const uint32_t*>(&b_k[(size_t)g_r * kv_row_stride + c]);
            } else {
                const WmmaT *kp = reinterpret_cast<const WmmaT*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                dst_k[0] = kp[0]; dst_k[1] = kp[1];
            }
        } else {
            *reinterpret_cast<uint32_t*>(dst_k) = 0u;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        const WmmaT *src_k = (warp_id == 0) ? &s_q[0][0][ks * 16] : &s_do[0][0][ks * 16];
        wmma::load_matrix_sync(frag_kt[ks], src_k, HEAD_PAD);
    }
    __syncthreads();

    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        WmmaT *dst_v = (warp_id == 0) ? &s_q[0][r][c] : &s_do[0][r][c];
        if (g_r < Seq) {
            if (kv_aligned4) {
                *reinterpret_cast<uint32_t*>(dst_v) = *reinterpret_cast<const uint32_t*>(&b_v[(size_t)g_r * kv_row_stride + c]);
            } else {
                const WmmaT *vp = reinterpret_cast<const WmmaT*>(&b_v[(size_t)g_r * kv_row_stride + c]);
                dst_v[0] = vp[0]; dst_v[1] = vp[1];
            }
        } else {
            *reinterpret_cast<uint32_t*>(dst_v) = 0u;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
        const WmmaT *src_v = (warp_id == 0) ? &s_q[0][0][ks * 16] : &s_do[0][0][ks * 16];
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

        const int q_start = causal ? (kv_blk * 32) : 0;
        if (q_start >= Seq) continue;
        const int num_tiles = (Seq - q_start + 15) >> 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const bool use_cp_async = ((((uintptr_t)b_q | (uintptr_t)b_dout) & 15u) == 0u) && ((q_row_stride & 7) == 0) && ((out_stride & 7) == 0);
        if (use_cp_async) {
            tkm_fa2_load_pair_16_async<HEAD_DIM, HEAD_PAD>(s_q[0], s_do[0], b_q, q_row_stride, b_dout, out_stride, q_start, Seq, tid);
        } else {
            tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_q[0], s_do[0], b_q, q_row_stride, b_dout, out_stride, q_start, Seq, tid);
        }
#endif

        for (int t = 0; t < num_tiles; t++) {
            int q_tile = q_start + t * 16;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            int cur = t & 1;
            if (use_cp_async && (t + 1 < num_tiles)) {
                tkm_fa2_load_pair_16_async<HEAD_DIM, HEAD_PAD>(s_q[cur ^ 1], s_do[cur ^ 1], b_q, q_row_stride, b_dout, out_stride, q_tile + 16, Seq, tid);
            } else if (!use_cp_async && t > 0) {
                tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_q[cur], s_do[cur], b_q, q_row_stride, b_dout, out_stride, q_tile, Seq, tid);
            }
#else
            const int cur = 0;
            tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_q[0], s_do[0], b_q, q_row_stride, b_dout, out_stride, q_tile, Seq, tid);
#endif
            if (tid < 16) {
                int g_r = q_tile + tid;
                if (g_r < Seq) {
                    s_lse[tid] = save_lse[((size_t)b * (size_t)Q_H + (size_t)q_h) * (size_t)Seq + (size_t)g_r];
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if (use_cp_async) {
                if (t + 1 < num_tiles) tkm_cp_async_wait<1>();
                else tkm_cp_async_wait<0>();
            }
#endif
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s, frag_dp;
            wmma::fill_fragment(frag_s, 0.0f);
            wmma::fill_fragment(frag_dp, 0.0f);
            #pragma unroll
            for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fq, fdo;
                wmma::load_matrix_sync(fq,  &s_q[cur][0][ks * 16],  HEAD_PAD);
                wmma::load_matrix_sync(fdo, &s_do[cur][0][ks * 16], HEAD_PAD);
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
                wmma::load_matrix_sync(fq_row,  &s_q[cur][0][d * 16],  HEAD_PAD);
                wmma::load_matrix_sync(fdo_row, &s_do[cur][0][d * 16], HEAD_PAD);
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

int tkm_gpu_launch_flash_attn_tc_bwd_dkv(TkmRuntime *rt, const TkmNode *n, int nid,
                                         const __half *Q_p, const __half *K_p, const __half *V_p,
                                         const __half *out_act, const __half *dout,
                                         __half *dK_p, __half *dV_p,
                                         dim3 grid_kv, int B, int Seq,
                                         int q_stride, int kv_stride, float sc) {
    int hd = n->head_dim;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    if (hd == 64 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<64, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 80 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<80, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 96 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<96, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 128 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<128, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 64) {
        k_gqa_flash_attn_tc_bwd_dkv<64><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 80) {
        k_gqa_flash_attn_tc_bwd_dkv<80><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 96) {
        k_gqa_flash_attn_tc_bwd_dkv<96><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    } else if (hd == 128) {
        k_gqa_flash_attn_tc_bwd_dkv<128><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        return 1;
    }
    return 0;
}
