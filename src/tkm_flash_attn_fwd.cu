// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_flash_attn_fwd.cu -- FlashAttention-2 Tensor Core (WMMA + sm_80 mma.sync) Forward Kernels & Dispatcher */
#include "tkm_fa2_mma.cuh"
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

    alignas(16) __shared__ WmmaT  s_q[32][HEAD_PAD];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    alignas(16) __shared__ WmmaT  s_k[2][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_v[2][16][HEAD_PAD];
#else
    alignas(16) __shared__ WmmaT  s_k[1][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_v[1][16][HEAD_PAD];
#endif
    __shared__ float  s_scores[2][16][SMEM_PAD_16];
    alignas(16) __shared__ WmmaT  s_p[2][16][SMEM_PAD_16];
    __shared__ float  s_out[2][16][HEAD_PAD];

    const ActT *b_q   = Q_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const ActT *b_k   = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v   = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT       *b_out = out   + (size_t)b * Seq * out_stride;

    const bool q_aligned4 = (((uintptr_t)b_q & 3u) == 0u) && ((q_row_stride & 1) == 0);
    for (int i = tid * 2; i < 32 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = q_blk * 32 + r;
        if (g_r < Seq) {
            if (q_aligned4) {
                *reinterpret_cast<uint32_t*>(&s_q[r][c]) =
                    *reinterpret_cast<const uint32_t*>(&b_q[(size_t)g_r * q_row_stride + c]);
            } else {
                const WmmaT *qp = reinterpret_cast<const WmmaT*>(&b_q[(size_t)g_r * q_row_stride + c]);
                s_q[r][c] = qp[0]; s_q[r][c + 1] = qp[1];
            }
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

    const auto tiles = tkm_fa2_tiles<32, 16, false>(q_blk, Seq, causal, window);
    const int kv_start = tiles.first;
    const int num_tiles = tiles.count;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const bool use_cp_async = ((((uintptr_t)b_k | (uintptr_t)b_v) & 15u) == 0u) && ((kv_row_stride & 7) == 0);
    if (num_tiles > 0) {
        if (use_cp_async) {
            tkm_fa2_load_pair_16_async<HEAD_DIM, HEAD_PAD>(s_k[0], s_v[0], b_k, kv_row_stride, b_v, kv_row_stride, kv_start, Seq, tid);
        } else {
            tkm_fa2_load_pair_16_sync<HEAD_DIM, HEAD_PAD>(s_k[0], s_v[0], b_k, kv_row_stride, b_v, kv_row_stride, kv_start, Seq, tid);
        }
    }
#endif

    for (int t = 0; t < num_tiles; t++) {
        int kv_base = kv_start + t * 16;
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

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s;
        wmma::fill_fragment(frag_s, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> frag_k;
            wmma::load_matrix_sync(frag_k, &s_k[cur][0][ks * 16], HEAD_PAD);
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
            wmma::load_matrix_sync(frag_v, &s_v[cur][0][d * 16], HEAD_PAD);
            wmma::mma_sync(frag_o, frag_p, frag_v, frag_o);
            wmma::store_matrix_sync(&s_out[warp_id][0][d * 16], frag_o, HEAD_PAD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    if (lane < 16 && (q_base + lane) < Seq) {
        float safe_l = fmaxf(l_row, 1e-20f);
        float inv_l  = 1.0f / safe_l;
        if (save_lse) save_lse[((size_t)b * (size_t)Q_H + (size_t)q_h) * (size_t)Seq + (size_t)(q_base + lane)] = m_row + __logf(safe_l);
        ActT *dst_row = b_out + (size_t)(q_base + lane) * out_stride + q_h * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d += 2) {
            dst_row[d]     = tkm_from_float<ActT>(s_out[warp_id][lane][d] * inv_l);
            dst_row[d + 1] = tkm_from_float<ActT>(s_out[warp_id][lane][d + 1] * inv_l);
        }
    }
}

/* =========================================================================
   v14.3.0 Ampere+ (sm_80+) FlashAttention-2 Forward: mma.sync.m16n8k16 + ldmatrix
   Tile: Br=64, Bc=64, 4 warps (128 threads).
   SMEM: s_q + s_k + s_v = 24 KB (HD=64) / 48 KB (HD=128), zero SMEM for S/P/O.
   ========================================================================= */
template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(128, (HEAD_DIM == 64) ? 3 : 2)
void k_gqa_flash_attn_mma64_fwd(const ActT * __restrict__ Q_ptr,
                                const ActT * __restrict__ K_ptr,
                                const ActT * __restrict__ V_ptr,
                                ActT * __restrict__ out,
                                float * __restrict__ save_lse,
                                int B, int Seq, int Q_H, int KV_H,
                                int q_row_stride, int kv_row_stride,
                                float scale, int causal, float softcap, int window,
                                int win_2d, int grid_w) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int D_TILES = HEAD_DIM / 8; /* 8 for HD=64, 16 for HD=128 */
    const int q_h     = blockIdx.x % Q_H;
    const int b       = blockIdx.x / Q_H;
    const int q_blk   = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2; /* 0..7 */
    const int tig     = lane & 3;  /* 0..3 */

    const int group_g     = Q_H / KV_H;
    const int kv_h        = q_h / group_g;
    const int q_blk_base  = q_blk * 64;
    const int q_warp_base = q_blk_base + warp_id * 16;
    const int out_stride  = Q_H * HEAD_DIM;

    alignas(16) __shared__ ActT s_q[64 * HEAD_DIM];
    alignas(16) __shared__ ActT s_k[64 * HEAD_DIM];
    alignas(16) __shared__ ActT s_v[64 * HEAD_DIM];

    const ActT *b_q   = Q_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const ActT *b_k   = K_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v   = V_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT       *b_out = out   + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;

    const bool use_cp_q  = (((uintptr_t)b_q & 15u) == 0u) && ((q_row_stride & 7) == 0);
    const bool use_cp_kv = ((((uintptr_t)b_k | (uintptr_t)b_v) & 15u) == 0u) && ((kv_row_stride & 7) == 0);

    if (use_cp_q) {
        tkm_fa2_load_tile64_async<HEAD_DIM>(s_q, b_q, q_row_stride, q_blk_base, Seq, tid);
        tkm_cp_async_commit();
    } else {
        tkm_fa2_load_tile64_sync<HEAD_DIM>(s_q, b_q, q_row_stride, q_blk_base, Seq, tid);
    }

    float o_reg[D_TILES][4];
    #pragma unroll
    for (int d = 0; d < D_TILES; d++) {
        o_reg[d][0] = 0.0f; o_reg[d][1] = 0.0f; o_reg[d][2] = 0.0f; o_reg[d][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f,   l_row1 = 0.0f;

    // A single physical tile cannot be pruned, even with a narrow window.
    const auto tiles = Seq <= 64 ? TkmFa2Tiles{0, 1} :
        tkm_fa2_tiles<64, 64, false>(q_blk, Seq, causal, window);
    const int kv_start = tiles.first;
    const int num_tiles = tiles.count;

    if (use_cp_q) tkm_cp_async_wait<0>();
    __syncthreads();

    if (num_tiles > 0) {
        if (use_cp_kv) {
            tkm_fa2_load_tile64_async<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_start, Seq, tid);
            tkm_cp_async_commit();
        } else {
            tkm_fa2_load_tile64_sync<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_start, Seq, tid);
        }
    }

    const int q_pos0 = q_warp_base + gid;
    const int q_pos1 = q_warp_base + gid + 8;

    for (int t = 0; t < num_tiles; t++) {
        const int kv_base = kv_start + t * 64;
        if (use_cp_kv) {
            tkm_fa2_load_tile64_async<HEAD_DIM>(s_v, b_v, kv_row_stride, kv_base, Seq, tid);
            tkm_cp_async_commit();
            tkm_cp_async_wait<1>();
            __syncthreads();
        } else {
            if (t > 0) tkm_fa2_load_tile64_sync<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_base, Seq, tid);
            tkm_fa2_load_tile64_sync<HEAD_DIM>(s_v, b_v, kv_row_stride, kv_base, Seq, tid);
            __syncthreads();
        }

        /* 1. S = Q * K^T  ([16 x 64] in registers) */
        float s_reg[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            s_reg[nt][0] = 0.0f; s_reg[nt][1] = 0.0f; s_reg[nt][2] = 0.0f; s_reg[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < HEAD_DIM; ks += 16) {
            uint32_t aq0, aq1, aq2, aq3;
            tkm_ld_a_16x16<HEAD_DIM>(aq0, aq1, aq2, aq3, s_q, warp_id * 16, ks, lane);
            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                uint32_t bk0, bk1, bk2, bk3;
                tkm_ld_bt_16x16<HEAD_DIM>(bk0, bk1, bk2, bk3, s_k, nt * 8, ks, lane);
                tkm_mma_m16n8k16<ActT>(s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                                       aq0, aq1, aq2, aq3, bk0, bk1);
                tkm_mma_m16n8k16<ActT>(s_reg[nt + 1][0], s_reg[nt + 1][1], s_reg[nt + 1][2], s_reg[nt + 1][3],
                                       aq0, aq1, aq2, aq3, bk2, bk3);
            }
        }

        /* 2. Register-level online softmax (4-lane shuffle, zero SMEM) */
        float rmax0 = m_row0, rmax1 = m_row1;
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const int kc0 = kv_base + nt * 8 + tig * 2;
            const int kc1 = kc0 + 1;

            float v00 = tkm_fa2_is_masked(q_pos0, kc0, Seq, causal, window, win_2d, grid_w)
                        ? -1e30f : ((softcap > 0.0f) ? (tanhf(s_reg[nt][0] * scale / softcap) * softcap) : (s_reg[nt][0] * scale));
            float v01 = tkm_fa2_is_masked(q_pos0, kc1, Seq, causal, window, win_2d, grid_w)
                        ? -1e30f : ((softcap > 0.0f) ? (tanhf(s_reg[nt][1] * scale / softcap) * softcap) : (s_reg[nt][1] * scale));
            float v10 = tkm_fa2_is_masked(q_pos1, kc0, Seq, causal, window, win_2d, grid_w)
                        ? -1e30f : ((softcap > 0.0f) ? (tanhf(s_reg[nt][2] * scale / softcap) * softcap) : (s_reg[nt][2] * scale));
            float v11 = tkm_fa2_is_masked(q_pos1, kc1, Seq, causal, window, win_2d, grid_w)
                        ? -1e30f : ((softcap > 0.0f) ? (tanhf(s_reg[nt][3] * scale / softcap) * softcap) : (s_reg[nt][3] * scale));

            s_reg[nt][0] = v00; s_reg[nt][1] = v01; s_reg[nt][2] = v10; s_reg[nt][3] = v11;
            rmax0 = fmaxf(rmax0, fmaxf(v00, v01));
            rmax1 = fmaxf(rmax1, fmaxf(v10, v11));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        const float alpha0 = (m_row0 <= -1e29f && rmax0 <= -1e29f) ? 0.0f : __expf(m_row0 - rmax0);
        const float alpha1 = (m_row1 <= -1e29f && rmax1 <= -1e29f) ? 0.0f : __expf(m_row1 - rmax1);

        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            o_reg[d][0] *= alpha0; o_reg[d][1] *= alpha0;
            o_reg[d][2] *= alpha1; o_reg[d][3] *= alpha1;
        }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int nt0 = k * 2;
            const int nt1 = nt0 + 1;
            float p00 = (s_reg[nt0][0] <= -1e29f) ? 0.0f : __expf(s_reg[nt0][0] - rmax0);
            float p01 = (s_reg[nt0][1] <= -1e29f) ? 0.0f : __expf(s_reg[nt0][1] - rmax0);
            float p10 = (s_reg[nt0][2] <= -1e29f) ? 0.0f : __expf(s_reg[nt0][2] - rmax1);
            float p11 = (s_reg[nt0][3] <= -1e29f) ? 0.0f : __expf(s_reg[nt0][3] - rmax1);
            float q00 = (s_reg[nt1][0] <= -1e29f) ? 0.0f : __expf(s_reg[nt1][0] - rmax0);
            float q01 = (s_reg[nt1][1] <= -1e29f) ? 0.0f : __expf(s_reg[nt1][1] - rmax0);
            float q10 = (s_reg[nt1][2] <= -1e29f) ? 0.0f : __expf(s_reg[nt1][2] - rmax1);
            float q11 = (s_reg[nt1][3] <= -1e29f) ? 0.0f : __expf(s_reg[nt1][3] - rmax1);
            rsum0 += (p00 + p01) + (q00 + q01);
            rsum1 += (p10 + p11) + (q10 + q11);
            p_reg[k][0] = tkm_pack_f32x2<ActT>(p00, p01);
            p_reg[k][1] = tkm_pack_f32x2<ActT>(p10, p11);
            p_reg[k][2] = tkm_pack_f32x2<ActT>(q00, q01);
            p_reg[k][3] = tkm_pack_f32x2<ActT>(q10, q11);
        }
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        l_row0 = l_row0 * alpha0 + rsum0; m_row0 = rmax0;
        l_row1 = l_row1 * alpha1 + rsum1; m_row1 = rmax1;

        /* Done reading s_k: prefetch K[t+1] while waiting for V[t] */
        __syncthreads();
        if (use_cp_kv) {
            if (t + 1 < num_tiles) {
                tkm_fa2_load_tile64_async<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_base + 64, Seq, tid);
                tkm_cp_async_commit();
                tkm_cp_async_wait<1>();
            } else {
                tkm_cp_async_wait<0>();
            }
            __syncthreads();
        }

        /* 3. O += P * V  (P directly from registers, V via ldmatrix.trans) */
        #pragma unroll 1
        for (int k = 0; k < 4; k++) {
            uint32_t pk0 = p_reg[k][0], pk1 = p_reg[k][1], pk2 = p_reg[k][2], pk3 = p_reg[k][3];
            #pragma unroll
            for (int d = 0; d < D_TILES; d += 2) {
                uint32_t bv0, bv1, bv2, bv3;
                tkm_ld_b_trans_16x16<HEAD_DIM>(bv0, bv1, bv2, bv3, s_v, k * 16, d * 8, lane);
                tkm_mma_m16n8k16<ActT>(o_reg[d][0], o_reg[d][1], o_reg[d][2], o_reg[d][3],
                                       pk0, pk1, pk2, pk3, bv0, bv1);
                tkm_mma_m16n8k16<ActT>(o_reg[d + 1][0], o_reg[d + 1][1], o_reg[d + 1][2], o_reg[d + 1][3],
                                       pk0, pk1, pk2, pk3, bv2, bv3);
            }
        }
        __syncthreads();
    }

    /* 4. Direct register-to-GMEM epilogue + LSE write */
    const float safe_l0 = fmaxf(l_row0, 1e-20f);
    const float safe_l1 = fmaxf(l_row1, 1e-20f);
    const float inv_l0  = 1.0f / safe_l0;
    const float inv_l1  = 1.0f / safe_l1;

    if (save_lse && tig == 0) {
        size_t lse_base = ((size_t)b * (size_t)Q_H + (size_t)q_h) * (size_t)Seq;
        if (q_pos0 < Seq) save_lse[lse_base + (size_t)q_pos0] = m_row0 + __logf(safe_l0);
        if (q_pos1 < Seq) save_lse[lse_base + (size_t)q_pos1] = m_row1 + __logf(safe_l1);
    }

    if (q_pos0 < Seq) {
        ActT *dst0 = b_out + (size_t)q_pos0 * out_stride;
        int aligned0 = (((uintptr_t)dst0 & 3u) == 0u);
        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            int col = d * 8 + tig * 2;
            uint32_t packed = tkm_pack_f32x2<ActT>(o_reg[d][0] * inv_l0, o_reg[d][1] * inv_l0);
            if (aligned0) {
                *reinterpret_cast<uint32_t*>(&dst0[col]) = packed;
            } else {
                const ActT *p2 = reinterpret_cast<const ActT*>(&packed);
                dst0[col]     = p2[0];
                dst0[col + 1] = p2[1];
            }
        }
    }
    if (q_pos1 < Seq) {
        ActT *dst1 = b_out + (size_t)q_pos1 * out_stride;
        int aligned1 = (((uintptr_t)dst1 & 3u) == 0u);
        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            int col = d * 8 + tig * 2;
            uint32_t packed = tkm_pack_f32x2<ActT>(o_reg[d][2] * inv_l1, o_reg[d][3] * inv_l1);
            if (aligned1) {
                *reinterpret_cast<uint32_t*>(&dst1[col]) = packed;
            } else {
                const ActT *p2 = reinterpret_cast<const ActT*>(&packed);
                dst1[col]     = p2[0];
                dst1[col + 1] = p2[1];
            }
        }
    }
#endif
}

bool tkm_probe_mma64_fwd(int hd, bool bf16) {
    const void *fn = hd == 64
        ? (bf16 ? (const void*)k_gqa_flash_attn_mma64_fwd<64, __nv_bfloat16> : (const void*)k_gqa_flash_attn_mma64_fwd<64, __half>)
        : (bf16 ? (const void*)k_gqa_flash_attn_mma64_fwd<128, __nv_bfloat16> : (const void*)k_gqa_flash_attn_mma64_fwd<128, __half>);
    bool available;
    CUDA_CHECK(tkm_mma64_available(fn, &available));
    return available;
}

int tkm_gpu_launch_flash_attn_tc_fwd(TkmRuntime *rt, const TkmNode *n, int nid,
                                     const __half *Q_p, const __half *K_p, const __half *V_p,
                                     __half *out_ptr, dim3 grid, int B, int Seq,
                                     int q_stride, int kv_stride, float sc) {
    int hd = n->head_dim;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    const bool eligible = rt->sm_arch >= 80 && (hd == 64 || hd == 128);
    if (eligible) CUDA_CHECK(cudaPeekAtLastError());
    if (eligible && rt->mma64[hd == 128].fwd) {
        dim3 grid64(grid.x, (unsigned int)((Seq + 63) / 64), 1);
        if (hd == 64 && is_bf16) {
            k_gqa_flash_attn_mma64_fwd<64, __nv_bfloat16><<<grid64, 128, 0, rt->stream>>>(
                (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                (__nv_bfloat16*)out_ptr, rt->nstate[nid].d_save_istd,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_fwd", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else if (hd == 128 && is_bf16) {
            k_gqa_flash_attn_mma64_fwd<128, __nv_bfloat16><<<grid64, 128, 0, rt->stream>>>(
                (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                (__nv_bfloat16*)out_ptr, rt->nstate[nid].d_save_istd,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_fwd", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else if (hd == 64) {
            k_gqa_flash_attn_mma64_fwd<64, __half><<<grid64, 128, 0, rt->stream>>>(
                Q_p, K_p, V_p, out_ptr, rt->nstate[nid].d_save_istd,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_fwd", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else {
            k_gqa_flash_attn_mma64_fwd<128, __half><<<grid64, 128, 0, rt->stream>>>(
                Q_p, K_p, V_p, out_ptr, rt->nstate[nid].d_save_istd,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
                sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_fwd", nid, grid64, 128);
            return TKM_FA2_MMA64;
        }
    }
    if (hd == 64 && is_bf16) {
        k_gqa_flash_attn_tc_fwd<64, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (__nv_bfloat16*)out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 80 && is_bf16) {
        k_gqa_flash_attn_tc_fwd<80, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (__nv_bfloat16*)out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 96 && is_bf16) {
        k_gqa_flash_attn_tc_fwd<96, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (__nv_bfloat16*)out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 128 && is_bf16) {
        k_gqa_flash_attn_tc_fwd<128, __nv_bfloat16><<<grid, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (__nv_bfloat16*)out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 64) {
        k_gqa_flash_attn_tc_fwd<64><<<grid, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 80) {
        k_gqa_flash_attn_tc_fwd<80><<<grid, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 96) {
        k_gqa_flash_attn_tc_fwd<96><<<grid, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 128) {
        k_gqa_flash_attn_tc_fwd<128><<<grid, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_ptr, rt->nstate[nid].d_save_istd,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride,
            sc, n->causal, n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_fwd", nid, grid, 64);
        return TKM_FA2_WMMA32;
    }
    return 0;
}
