// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_flash_attn_bwd_dq.cu -- FlashAttention-2 Tensor Core (WMMA + sm_80 mma.sync) Backward dQ Kernels & Dispatcher */
#include "tkm_fa2_mma.cuh"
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

/* =========================================================================
   v14.3.0 Ampere+ (sm_80+) FlashAttention-2 Backward dQ: mma.sync.m16n8k16 + ldmatrix
   Tile: Br=64, Bc=32, 4 warps (128 threads), zero atomics.
   Dynamic SMEM: s_q(64) + s_do(64) + s_k(32) + s_v(32) = 24 KB (HD=64) / 48 KB (HD=128).
   ========================================================================= */
template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(128, (HEAD_DIM == 64) ? 3 : 2)
void k_gqa_flash_attn_mma64_bwd_dq(const ActT * __restrict__ Q_ptr,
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int D_TILES = HEAD_DIM / 8;
    constexpr int TILE64_ELEMS = 64 * HEAD_DIM;
    constexpr int TILE32_ELEMS = 32 * HEAD_DIM;
    const int q_h     = blockIdx.x % Q_H;
    const int b       = blockIdx.x / Q_H;
    const int q_blk   = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tig     = lane & 3;

    const int group_g     = Q_H / KV_H;
    const int kv_h        = q_h / group_g;
    const int q_blk_base  = q_blk * 64;
    const int q_warp_base = q_blk_base + warp_id * 16;
    const int out_stride  = Q_H * HEAD_DIM;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    ActT *s_q  = reinterpret_cast<ActT*>(smem_raw);
    ActT *s_do = s_q  + TILE64_ELEMS;
    ActT *s_k  = s_do + TILE64_ELEMS;
    ActT *s_v  = s_k  + TILE32_ELEMS;

    const ActT *b_q    = Q_ptr  + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;
    const ActT *b_k    = K_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v    = V_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_out  = out    + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    const ActT *b_dout = dout   + (size_t)b * Seq * out_stride    + q_h * HEAD_DIM;
    ActT       *b_dq   = dQ_ptr + (size_t)b * Seq * q_row_stride  + q_h * HEAD_DIM;

    const bool use_cp_q  = (((uintptr_t)b_q & 15u) == 0u) && ((q_row_stride & 7) == 0);
    const bool use_cp_do = (((uintptr_t)b_dout & 15u) == 0u) && ((out_stride & 7) == 0);
    const bool use_cp_kv = ((((uintptr_t)b_k | (uintptr_t)b_v) & 15u) == 0u) && ((kv_row_stride & 7) == 0);

    if (use_cp_q)  tkm_fa2_load_tile64_async<HEAD_DIM>(s_q,  b_q,    q_row_stride, q_blk_base, Seq, tid);
    else           tkm_fa2_load_tile64_sync<HEAD_DIM> (s_q,  b_q,    q_row_stride, q_blk_base, Seq, tid);
    if (use_cp_do) tkm_fa2_load_tile64_async<HEAD_DIM>(s_do, b_dout, out_stride,   q_blk_base, Seq, tid);
    else           tkm_fa2_load_tile64_sync<HEAD_DIM> (s_do, b_dout, out_stride,   q_blk_base, Seq, tid);
    if (use_cp_q || use_cp_do) {
        tkm_cp_async_commit();
        tkm_cp_async_wait<0>();
    }

    /* Cooperatively compute D_row[0..1] = sum_d(O * dO) across the 4 lanes sharing each row */
    const int q_pos0 = q_warp_base + gid;
    const int q_pos1 = q_warp_base + gid + 8;
    const size_t lse_base = ((size_t)b * (size_t)Q_H + (size_t)q_h) * (size_t)Seq;
    const float lse0 = (q_pos0 < Seq) ? save_lse[lse_base + (size_t)q_pos0] : 0.0f;
    const float lse1 = (q_pos1 < Seq) ? save_lse[lse_base + (size_t)q_pos1] : 0.0f;

    const bool use_vec_o = use_cp_do && (((uintptr_t)b_out & 15u) == 0u);
    float d0_part = 0.0f, d1_part = 0.0f;
    if (q_pos0 < Seq) {
        const ActT *o0  = b_out  + (size_t)q_pos0 * out_stride;
        const ActT *do0 = b_dout + (size_t)q_pos0 * out_stride;
        if (use_vec_o) {
            #pragma unroll
            for (int c = tig * 8; c < HEAD_DIM; c += 32) {
                d0_part += tkm_fa2_dot8_u4<ActT>(*reinterpret_cast<const uint4*>(&o0[c]),
                                                 *reinterpret_cast<const uint4*>(&do0[c]));
            }
        } else {
            #pragma unroll
            for (int c = tig * 2; c < HEAD_DIM; c += 8) {
                d0_part += tkm_to_float<ActT>(o0[c])     * tkm_to_float<ActT>(do0[c])
                         + tkm_to_float<ActT>(o0[c + 1]) * tkm_to_float<ActT>(do0[c + 1]);
            }
        }
    }
    if (q_pos1 < Seq) {
        const ActT *o1  = b_out  + (size_t)q_pos1 * out_stride;
        const ActT *do1 = b_dout + (size_t)q_pos1 * out_stride;
        if (use_vec_o) {
            #pragma unroll
            for (int c = tig * 8; c < HEAD_DIM; c += 32) {
                d1_part += tkm_fa2_dot8_u4<ActT>(*reinterpret_cast<const uint4*>(&o1[c]),
                                                 *reinterpret_cast<const uint4*>(&do1[c]));
            }
        } else {
            #pragma unroll
            for (int c = tig * 2; c < HEAD_DIM; c += 8) {
                d1_part += tkm_to_float<ActT>(o1[c])     * tkm_to_float<ActT>(do1[c])
                         + tkm_to_float<ActT>(o1[c + 1]) * tkm_to_float<ActT>(do1[c + 1]);
            }
        }
    }
    d0_part += __shfl_xor_sync(0xffffffffu, d0_part, 1);
    d0_part += __shfl_xor_sync(0xffffffffu, d0_part, 2);
    d1_part += __shfl_xor_sync(0xffffffffu, d1_part, 1);
    d1_part += __shfl_xor_sync(0xffffffffu, d1_part, 2);
    const float D_row0 = d0_part, D_row1 = d1_part;

    float dq_reg[D_TILES][4];
    #pragma unroll
    for (int d = 0; d < D_TILES; d++) {
        dq_reg[d][0] = 0.0f; dq_reg[d][1] = 0.0f; dq_reg[d][2] = 0.0f; dq_reg[d][3] = 0.0f;
    }

    __syncthreads();

    const auto tiles = tkm_fa2_tiles<64, 32, false>(q_blk, Seq, causal, window);
    const int kv_start = tiles.first;
    const int num_tiles = tiles.count;

    for (int t = 0; t < num_tiles; t++) {
        const int kv_base = kv_start + t * 32;
        if (use_cp_kv) {
            tkm_fa2_load_tile32_async<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_base, Seq, tid);
            tkm_fa2_load_tile32_async<HEAD_DIM>(s_v, b_v, kv_row_stride, kv_base, Seq, tid);
            tkm_cp_async_commit();
            tkm_cp_async_wait<0>();
        } else {
            tkm_fa2_load_tile32_sync<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_base, Seq, tid);
            tkm_fa2_load_tile32_sync<HEAD_DIM>(s_v, b_v, kv_row_stride, kv_base, Seq, tid);
        }
        __syncthreads();

        /* Process Bc=32 tile directly (keeps SMEM <= 48 KB at HD=128 for 2+ CTAs/SM) */
        {
            float s_sub[4][4], dp_sub[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                s_sub[nt][0] = 0.0f;  s_sub[nt][1] = 0.0f;  s_sub[nt][2] = 0.0f;  s_sub[nt][3] = 0.0f;
                dp_sub[nt][0] = 0.0f; dp_sub[nt][1] = 0.0f; dp_sub[nt][2] = 0.0f; dp_sub[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < HEAD_DIM; ks += 16) {
                uint32_t aq0, aq1, aq2, aq3, ado0, ado1, ado2, ado3;
                tkm_ld_a_16x16<HEAD_DIM>(aq0,  aq1,  aq2,  aq3,  s_q,  warp_id * 16, ks, lane);
                tkm_ld_a_16x16<HEAD_DIM>(ado0, ado1, ado2, ado3, s_do, warp_id * 16, ks, lane);
                #pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    uint32_t bk0, bk1, bk2, bk3, bv0, bv1, bv2, bv3;
                    tkm_ld_bt_16x16<HEAD_DIM>(bk0, bk1, bk2, bk3, s_k, nt * 8, ks, lane);
                    tkm_ld_bt_16x16<HEAD_DIM>(bv0, bv1, bv2, bv3, s_v, nt * 8, ks, lane);
                    tkm_mma_m16n8k16<ActT>(s_sub[nt][0],     s_sub[nt][1],     s_sub[nt][2],     s_sub[nt][3],     aq0,  aq1,  aq2,  aq3,  bk0, bk1);
                    tkm_mma_m16n8k16<ActT>(s_sub[nt + 1][0], s_sub[nt + 1][1], s_sub[nt + 1][2], s_sub[nt + 1][3], aq0,  aq1,  aq2,  aq3,  bk2, bk3);
                    tkm_mma_m16n8k16<ActT>(dp_sub[nt][0],     dp_sub[nt][1],     dp_sub[nt][2],     dp_sub[nt][3],     ado0, ado1, ado2, ado3, bv0, bv1);
                    tkm_mma_m16n8k16<ActT>(dp_sub[nt + 1][0], dp_sub[nt + 1][1], dp_sub[nt + 1][2], dp_sub[nt + 1][3], ado0, ado1, ado2, ado3, bv2, bv3);
                }
            }

            /* Compute dS_sub in registers and pack into 2x [16 x 16] MMA A fragments */
            uint32_t ds_reg[2][4];
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                float ds_v[2][4];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int nt = k * 2 + h;
                    const int kc0 = kv_base + nt * 8 + tig * 2;
                    const int kc1 = kc0 + 1;

                    auto eval_ds = [&](int qp, int kp, float s_val, float dp_val, float lse_v, float D_v) -> float {
                        if (tkm_fa2_is_masked(qp, kp, Seq, causal, window, win_2d, grid_w)) return 0.0f;
                        float u = s_val * scale;
                        float t_cap = (softcap > 0.0f) ? tanhf(u / softcap) : 0.0f;
                        float sc_eff = (softcap > 0.0f) ? (t_cap * softcap) : u;
                        float p_ij = __expf(sc_eff - lse_v);
                        float cap_d = (softcap > 0.0f) ? (1.0f - t_cap * t_cap) : 1.0f;
                        return p_ij * (dp_val - D_v) * cap_d * scale;
                    };

                    ds_v[h][0] = eval_ds(q_pos0, kc0, s_sub[nt][0], dp_sub[nt][0], lse0, D_row0);
                    ds_v[h][1] = eval_ds(q_pos0, kc1, s_sub[nt][1], dp_sub[nt][1], lse0, D_row0);
                    ds_v[h][2] = eval_ds(q_pos1, kc0, s_sub[nt][2], dp_sub[nt][2], lse1, D_row1);
                    ds_v[h][3] = eval_ds(q_pos1, kc1, s_sub[nt][3], dp_sub[nt][3], lse1, D_row1);
                }
                ds_reg[k][0] = tkm_pack_f32x2<ActT>(ds_v[0][0], ds_v[0][1]);
                ds_reg[k][1] = tkm_pack_f32x2<ActT>(ds_v[0][2], ds_v[0][3]);
                ds_reg[k][2] = tkm_pack_f32x2<ActT>(ds_v[1][0], ds_v[1][1]);
                ds_reg[k][3] = tkm_pack_f32x2<ActT>(ds_v[1][2], ds_v[1][3]);
            }

            /* dQ += dS_sub * K_sub */
            #pragma unroll
            for (int k = 0; k < 2; k++) {
                #pragma unroll
                for (int d = 0; d < D_TILES; d += 2) {
                    uint32_t bk0, bk1, bk2, bk3;
                    tkm_ld_b_trans_16x16<HEAD_DIM>(bk0, bk1, bk2, bk3, s_k, k * 16, d * 8, lane);
                    tkm_mma_m16n8k16<ActT>(dq_reg[d][0], dq_reg[d][1], dq_reg[d][2], dq_reg[d][3],
                                           ds_reg[k][0], ds_reg[k][1], ds_reg[k][2], ds_reg[k][3], bk0, bk1);
                    tkm_mma_m16n8k16<ActT>(dq_reg[d + 1][0], dq_reg[d + 1][1], dq_reg[d + 1][2], dq_reg[d + 1][3],
                                           ds_reg[k][0], ds_reg[k][1], ds_reg[k][2], ds_reg[k][3], bk2, bk3);
                }
            }
        }
        __syncthreads();
    }

    /* Direct register accumulate into dQ_ptr (preserving prior gradient contributions) */
    if (q_pos0 < Seq) {
        ActT *dst0 = b_dq + (size_t)q_pos0 * q_row_stride;
        int aligned0 = (((uintptr_t)dst0 & 3u) == 0u);
        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            int col = d * 8 + tig * 2;
            float v0 = tkm_to_float<ActT>(dst0[col])     + dq_reg[d][0];
            float v1 = tkm_to_float<ActT>(dst0[col + 1]) + dq_reg[d][1];
            uint32_t packed = tkm_pack_f32x2<ActT>(v0, v1);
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
        ActT *dst1 = b_dq + (size_t)q_pos1 * q_row_stride;
        int aligned1 = (((uintptr_t)dst1 & 3u) == 0u);
        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            int col = d * 8 + tig * 2;
            float v0 = tkm_to_float<ActT>(dst1[col])     + dq_reg[d][2];
            float v1 = tkm_to_float<ActT>(dst1[col + 1]) + dq_reg[d][3];
            uint32_t packed = tkm_pack_f32x2<ActT>(v0, v1);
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

static constexpr size_t tkm_mma64_bwd_dq_smem(int hd) {
    return 192 * (size_t)hd * sizeof(__half);
}

template<int HEAD_DIM, typename ActT>
static void tkm_launch_mma64_bwd_dq_inst(const ActT *Q_p, const ActT *K_p, const ActT *V_p,
                                         const ActT *out_act, const ActT *dout,
                                         const float *save_lse, ActT *dQ_p,
                                         dim3 grid64, cudaStream_t stream,
                                         int B, int Seq, int Q_H, int KV_H,
                                         int q_stride, int kv_stride, float sc,
                                         int causal, float softcap, int window,
                                         int win_2d, int grid_w) {
    constexpr size_t SMEM_BYTES = tkm_mma64_bwd_dq_smem(HEAD_DIM);
    k_gqa_flash_attn_mma64_bwd_dq<HEAD_DIM, ActT><<<grid64, 128, SMEM_BYTES, stream>>>(
        Q_p, K_p, V_p, out_act, dout, save_lse, dQ_p,
        B, Seq, Q_H, KV_H, q_stride, kv_stride, sc, causal, softcap, window, win_2d, grid_w);
}

bool tkm_probe_mma64_bwd_dq(int hd, bool bf16) {
    const void *fn = hd == 64
        ? (bf16 ? (const void*)k_gqa_flash_attn_mma64_bwd_dq<64, __nv_bfloat16> : (const void*)k_gqa_flash_attn_mma64_bwd_dq<64, __half>)
        : (bf16 ? (const void*)k_gqa_flash_attn_mma64_bwd_dq<128, __nv_bfloat16> : (const void*)k_gqa_flash_attn_mma64_bwd_dq<128, __half>);
    bool available;
    CUDA_CHECK(tkm_mma64_available(fn, &available, tkm_mma64_bwd_dq_smem(hd)));
    return available;
}

int tkm_gpu_launch_flash_attn_tc_bwd_dq(TkmRuntime *rt, const TkmNode *n, int nid,
                                        const __half *Q_p, const __half *K_p, const __half *V_p,
                                        const __half *out_act, const __half *dout, __half *dQ_p,
                                        dim3 grid_q, int B, int Seq,
                                        int q_stride, int kv_stride, float sc) {
    int hd = n->head_dim;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    const bool eligible = rt->sm_arch >= 80 && (hd == 64 || hd == 128);
    if (eligible) CUDA_CHECK(cudaPeekAtLastError());
    if (eligible && rt->mma64[hd == 128].dq) {
        dim3 grid64(grid_q.x, (unsigned int)((Seq + 63) / 64), 1);
        if (hd == 64 && is_bf16) {
            tkm_launch_mma64_bwd_dq_inst<64, __nv_bfloat16>(
                (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dq", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else if (hd == 128 && is_bf16) {
            tkm_launch_mma64_bwd_dq_inst<128, __nv_bfloat16>(
                (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dq", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else if (hd == 64) {
            tkm_launch_mma64_bwd_dq_inst<64, __half>(
                Q_p, K_p, V_p, out_act, dout,
                rt->nstate[nid].d_save_istd, dQ_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dq", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else {
            tkm_launch_mma64_bwd_dq_inst<128, __half>(
                Q_p, K_p, V_p, out_act, dout,
                rt->nstate[nid].d_save_istd, dQ_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dq", nid, grid64, 128);
            return TKM_FA2_MMA64;
        }
    }
    if (hd == 64 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<64, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 80 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<80, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 96 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<96, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 128 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dq<128, __nv_bfloat16><<<grid_q, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 64) {
        k_gqa_flash_attn_tc_bwd_dq<64><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 80) {
        k_gqa_flash_attn_tc_bwd_dq<80><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 96) {
        k_gqa_flash_attn_tc_bwd_dq<96><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 128) {
        k_gqa_flash_attn_tc_bwd_dq<128><<<grid_q, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dQ_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dq", nid, grid_q, 64);
        return TKM_FA2_WMMA32;
    }
    return 0;
}
