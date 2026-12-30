// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/* src/tkm_flash_attn_bwd_dkv.cu -- FlashAttention-2 Tensor Core (WMMA + sm_80 mma.sync) Backward dK/dV Kernels & Dispatcher */
#include "tkm_fa2_mma.cuh"
/* Pass 2 of GQA FlashAttention-2 Backward: KV-Centric Exact dK & dV with Cross-Group Reduction (Zero Atomics) */
template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(64, (HEAD_DIM >= 96) ? 2 : 3)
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
    /* Keep K_warp and V_warp in SMEM instead of holding 2*(HEAD_DIM/16) matrix_b
     * WMMA fragments in registers simultaneously with frag_dk/frag_dv (0 spills sm_75..sm_120). */
    alignas(16) __shared__ WmmaT  s_k[2][16][HEAD_PAD];
    alignas(16) __shared__ WmmaT  s_v[2][16][HEAD_PAD];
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

    const bool kv_aligned4 = ((((uintptr_t)b_k | (uintptr_t)b_v) & 3u) == 0u) && ((kv_row_stride & 1) == 0);
    for (int i = lane * 2; i < 16 * HEAD_DIM; i += 64) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = kv_base + r;
        WmmaT *dst_k = &s_k[warp_id][r][c];
        WmmaT *dst_v = &s_v[warp_id][r][c];
        if (g_r < Seq) {
            if (kv_aligned4) {
                *reinterpret_cast<uint32_t*>(dst_k) = *reinterpret_cast<const uint32_t*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                *reinterpret_cast<uint32_t*>(dst_v) = *reinterpret_cast<const uint32_t*>(&b_v[(size_t)g_r * kv_row_stride + c]);
            } else {
                const WmmaT *kp = reinterpret_cast<const WmmaT*>(&b_k[(size_t)g_r * kv_row_stride + c]);
                const WmmaT *vp = reinterpret_cast<const WmmaT*>(&b_v[(size_t)g_r * kv_row_stride + c]);
                dst_k[0] = kp[0]; dst_k[1] = kp[1];
                dst_v[0] = vp[0]; dst_v[1] = vp[1];
            }
        } else {
            *reinterpret_cast<uint32_t*>(dst_k) = 0u;
            *reinterpret_cast<uint32_t*>(dst_v) = 0u;
        }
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

        const auto tiles = tkm_fa2_tiles<32, 16, true>(kv_blk, Seq, causal, window);
        const int q_start = tiles.first;
        const int num_tiles = tiles.count;
        // A surplus CTA must not prefetch a tile it will never wait on.
        if (!num_tiles) return;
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
            #pragma unroll 1
            for (int ks = 0; ks < HEAD_DIM / 16; ks++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaT, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &s_q[cur][0][ks * 16],  HEAD_PAD);
                wmma::load_matrix_sync(fb, &s_k[warp_id][0][ks * 16], HEAD_PAD);
                wmma::mma_sync(frag_s,  fa, fb, frag_s);
                wmma::load_matrix_sync(fa, &s_do[cur][0][ks * 16], HEAD_PAD);
                wmma::load_matrix_sync(fb, &s_v[warp_id][0][ks * 16], HEAD_PAD);
                wmma::mma_sync(frag_dp, fa, fb, frag_dp);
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
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaT, wmma::row_major> fb_row;
                wmma::load_matrix_sync(fb_row, &s_q[cur][0][d * 16], HEAD_PAD);
                wmma::mma_sync(frag_dk[d], frag_dst, fb_row, frag_dk[d]);
                wmma::load_matrix_sync(fb_row, &s_do[cur][0][d * 16], HEAD_PAD);
                wmma::mma_sync(frag_dv[d], frag_pt,  fb_row, frag_dv[d]);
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
   v14.3.0 Ampere+ (sm_80+) FlashAttention-2 Backward dK/dV: mma.sync.m16n8k16 + ldmatrix
   Tile: Bc=64, Br=32, 4 warps (128 threads), zero atomics.
   Computes S^T = K*Q^T and dP^T = V*dO^T directly in registers so P^T and dS^T require ZERO SMEM transpose!
   Dynamic SMEM: s_k(64) + s_v(64) + s_q(32) + s_do(32) + s_lse[32] + s_D[32] = 24.25 KB (HD=64) / 48.25 KB (HD=128).
   ========================================================================= */
template<int HEAD_DIM, typename ActT = __half>
__global__ __launch_bounds__(128, 2)
void k_gqa_flash_attn_mma64_bwd_dkv(const ActT * __restrict__ Q_ptr,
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int D_TILES = HEAD_DIM / 8;
    constexpr int TILE64_ELEMS = 64 * HEAD_DIM;
    constexpr int TILE32_ELEMS = 32 * HEAD_DIM;
    const int kv_h    = blockIdx.x % KV_H;
    const int b       = blockIdx.x / KV_H;
    const int kv_blk  = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tig     = lane & 3;

    const int group_g      = Q_H / KV_H;
    const int kv_blk_base  = kv_blk * 64;
    const int kv_warp_base = kv_blk_base + warp_id * 16;
    const int out_stride   = Q_H * HEAD_DIM;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    ActT  *s_k   = reinterpret_cast<ActT*>(smem_raw);
    ActT  *s_v   = s_k  + TILE64_ELEMS;
    ActT  *s_q   = s_v  + TILE64_ELEMS;
    ActT  *s_do  = s_q  + TILE32_ELEMS;
    float *s_lse = reinterpret_cast<float*>(s_do + TILE32_ELEMS);
    float *s_D   = s_lse + 32;

    const ActT *b_k = K_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    const ActT *b_v = V_ptr  + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT       *b_dk = dK_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;
    ActT       *b_dv = dV_ptr + (size_t)b * Seq * kv_row_stride + kv_h * HEAD_DIM;

    const bool use_cp_kv = ((((uintptr_t)b_k | (uintptr_t)b_v) & 15u) == 0u) && ((kv_row_stride & 7) == 0);
    if (use_cp_kv) {
        tkm_fa2_load_tile64_async<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_blk_base, Seq, tid);
        tkm_fa2_load_tile64_async<HEAD_DIM>(s_v, b_v, kv_row_stride, kv_blk_base, Seq, tid);
        tkm_cp_async_commit();
        tkm_cp_async_wait<0>();
    } else {
        tkm_fa2_load_tile64_sync<HEAD_DIM>(s_k, b_k, kv_row_stride, kv_blk_base, Seq, tid);
        tkm_fa2_load_tile64_sync<HEAD_DIM>(s_v, b_v, kv_row_stride, kv_blk_base, Seq, tid);
    }

    float dk_reg[D_TILES][4];
    float dv_reg[D_TILES][4];
    #pragma unroll
    for (int d = 0; d < D_TILES; d++) {
        dk_reg[d][0] = 0.0f; dk_reg[d][1] = 0.0f; dk_reg[d][2] = 0.0f; dk_reg[d][3] = 0.0f;
        dv_reg[d][0] = 0.0f; dv_reg[d][1] = 0.0f; dv_reg[d][2] = 0.0f; dv_reg[d][3] = 0.0f;
    }

    __syncthreads();

    const int k_pos0 = kv_warp_base + gid;
    const int k_pos1 = kv_warp_base + gid + 8;

    for (int g_idx = 0; g_idx < group_g; g_idx++) {
        const int q_h = kv_h * group_g + g_idx;
        const ActT *b_q    = Q_ptr + (size_t)b * Seq * q_row_stride + q_h * HEAD_DIM;
        const ActT *b_out  = out   + (size_t)b * Seq * out_stride   + q_h * HEAD_DIM;
        const ActT *b_dout = dout  + (size_t)b * Seq * out_stride   + q_h * HEAD_DIM;

        const auto tiles = tkm_fa2_tiles<64, 32, true>(kv_blk, Seq, causal, window);
        const int q_start = tiles.first;
        const int num_tiles = tiles.count;
        const bool use_cp_q  = (((uintptr_t)b_q & 15u) == 0u) && ((q_row_stride & 7) == 0);
        const bool use_cp_do = (((uintptr_t)b_dout & 15u) == 0u) && ((out_stride & 7) == 0);
        const bool use_vec_o = use_cp_do && (((uintptr_t)b_out & 15u) == 0u);
        const size_t lse_base = ((size_t)b * (size_t)Q_H + (size_t)q_h) * (size_t)Seq;

        for (int t = 0; t < num_tiles; t++) {
            const int q_tile = q_start + t * 32;
            if (use_cp_q)  tkm_fa2_load_tile32_async<HEAD_DIM>(s_q,  b_q,    q_row_stride, q_tile, Seq, tid);
            else           tkm_fa2_load_tile32_sync<HEAD_DIM> (s_q,  b_q,    q_row_stride, q_tile, Seq, tid);
            if (use_cp_do) tkm_fa2_load_tile32_async<HEAD_DIM>(s_do, b_dout, out_stride,   q_tile, Seq, tid);
            else           tkm_fa2_load_tile32_sync<HEAD_DIM> (s_do, b_dout, out_stride,   q_tile, Seq, tid);
            if (use_cp_q || use_cp_do) tkm_cp_async_commit();

            /* Compute s_lse[0..31] and s_D[0..31] using 4 threads per Q row (vectorized, overlapped with cp.async!) */
            {
                const int qr = tid >> 2;
                const int qt = tid & 3;
                const int g_r = q_tile + qr;
                float d_part = 0.0f;
                if (g_r < Seq) {
                    const ActT *o_p  = b_out  + (size_t)g_r * out_stride;
                    const ActT *do_p = b_dout + (size_t)g_r * out_stride;
                    if (use_vec_o) {
                        #pragma unroll
                        for (int c = qt * 8; c < HEAD_DIM; c += 32) {
                            d_part += tkm_fa2_dot8_u4<ActT>(*reinterpret_cast<const uint4*>(&o_p[c]),
                                                            *reinterpret_cast<const uint4*>(&do_p[c]));
                        }
                    } else {
                        #pragma unroll
                        for (int c = qt * 2; c < HEAD_DIM; c += 8) {
                            d_part += tkm_to_float<ActT>(o_p[c])     * tkm_to_float<ActT>(do_p[c])
                                    + tkm_to_float<ActT>(o_p[c + 1]) * tkm_to_float<ActT>(do_p[c + 1]);
                        }
                    }
                }
                d_part += __shfl_xor_sync(0xffffffffu, d_part, 1);
                d_part += __shfl_xor_sync(0xffffffffu, d_part, 2);
                if (qt == 0) {
                    s_lse[qr] = (g_r < Seq) ? save_lse[lse_base + (size_t)g_r] : 0.0f;
                    s_D[qr]   = d_part;
                }
            }

            if (use_cp_q || use_cp_do) tkm_cp_async_wait<0>();
            __syncthreads();

            /* Process Br=32 Q tile directly (keeps SMEM <= 48.25 KB at HD=128 for 2+ CTAs/SM) */
            {
                /* S^T = K_warp * Q_sub^T  ([16_kv x 32_q]), dP^T = V_warp * dO_sub^T  ([16_kv x 32_q]) */
                float st_sub[4][4], dpt_sub[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    st_sub[nt][0] = 0.0f;  st_sub[nt][1] = 0.0f;  st_sub[nt][2] = 0.0f;  st_sub[nt][3] = 0.0f;
                    dpt_sub[nt][0] = 0.0f; dpt_sub[nt][1] = 0.0f; dpt_sub[nt][2] = 0.0f; dpt_sub[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < HEAD_DIM; ks += 16) {
                    uint32_t ak0, ak1, ak2, ak3, av0, av1, av2, av3;
                    tkm_ld_a_16x16<HEAD_DIM>(ak0, ak1, ak2, ak3, s_k, warp_id * 16, ks, lane);
                    tkm_ld_a_16x16<HEAD_DIM>(av0, av1, av2, av3, s_v, warp_id * 16, ks, lane);
                    #pragma unroll
                    for (int nt = 0; nt < 4; nt += 2) {
                        uint32_t bq0, bq1, bq2, bq3, bdo0, bdo1, bdo2, bdo3;
                        tkm_ld_bt_16x16<HEAD_DIM>(bq0,  bq1,  bq2,  bq3,  s_q,  nt * 8, ks, lane);
                        tkm_ld_bt_16x16<HEAD_DIM>(bdo0, bdo1, bdo2, bdo3, s_do, nt * 8, ks, lane);
                        tkm_mma_m16n8k16<ActT>(st_sub[nt][0],     st_sub[nt][1],     st_sub[nt][2],     st_sub[nt][3],     ak0, ak1, ak2, ak3, bq0,  bq1);
                        tkm_mma_m16n8k16<ActT>(st_sub[nt + 1][0], st_sub[nt + 1][1], st_sub[nt + 1][2], st_sub[nt + 1][3], ak0, ak1, ak2, ak3, bq2,  bq3);
                        tkm_mma_m16n8k16<ActT>(dpt_sub[nt][0],     dpt_sub[nt][1],     dpt_sub[nt][2],     dpt_sub[nt][3],     av0, av1, av2, av3, bdo0, bdo1);
                        tkm_mma_m16n8k16<ActT>(dpt_sub[nt + 1][0], dpt_sub[nt + 1][1], dpt_sub[nt + 1][2], dpt_sub[nt + 1][3], av0, av1, av2, av3, bdo2, bdo3);
                    }
                }

                /* Compute P^T and dS^T directly in registers (no SMEM transpose!) */
                uint32_t pt_reg[2][4], dst_reg[2][4];
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    float pv[2][4], dsv[2][4];
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int nt = k * 2 + h;
                        const int qr0 = nt * 8 + tig * 2;
                        const int qr1 = qr0 + 1;
                        const int qp0 = q_tile + qr0;
                        const int qp1 = q_tile + qr1;
                        const float lse_q0 = s_lse[qr0], D_q0 = s_D[qr0];
                        const float lse_q1 = s_lse[qr1], D_q1 = s_D[qr1];

                        auto eval_p_ds = [&](int qp, int kp, float s_val, float dp_val, float lse_v, float D_v,
                                             float &p_out, float &ds_out) {
                            if (tkm_fa2_is_masked(qp, kp, Seq, causal, window, win_2d, grid_w)) {
                                p_out = 0.0f; ds_out = 0.0f; return;
                            }
                            float u = s_val * scale;
                            float t_cap = (softcap > 0.0f) ? tanhf(u / softcap) : 0.0f;
                            float sc_eff = (softcap > 0.0f) ? (t_cap * softcap) : u;
                            float p_ij = __expf(sc_eff - lse_v);
                            float cap_d = (softcap > 0.0f) ? (1.0f - t_cap * t_cap) : 1.0f;
                            p_out  = p_ij;
                            ds_out = p_ij * (dp_val - D_v) * cap_d * scale;
                        };

                        eval_p_ds(qp0, k_pos0, st_sub[nt][0], dpt_sub[nt][0], lse_q0, D_q0, pv[h][0], dsv[h][0]);
                        eval_p_ds(qp1, k_pos0, st_sub[nt][1], dpt_sub[nt][1], lse_q1, D_q1, pv[h][1], dsv[h][1]);
                        eval_p_ds(qp0, k_pos1, st_sub[nt][2], dpt_sub[nt][2], lse_q0, D_q0, pv[h][2], dsv[h][2]);
                        eval_p_ds(qp1, k_pos1, st_sub[nt][3], dpt_sub[nt][3], lse_q1, D_q1, pv[h][3], dsv[h][3]);
                    }
                    pt_reg[k][0]  = tkm_pack_f32x2<ActT>(pv[0][0],  pv[0][1]);
                    pt_reg[k][1]  = tkm_pack_f32x2<ActT>(pv[0][2],  pv[0][3]);
                    pt_reg[k][2]  = tkm_pack_f32x2<ActT>(pv[1][0],  pv[1][1]);
                    pt_reg[k][3]  = tkm_pack_f32x2<ActT>(pv[1][2],  pv[1][3]);
                    dst_reg[k][0] = tkm_pack_f32x2<ActT>(dsv[0][0], dsv[0][1]);
                    dst_reg[k][1] = tkm_pack_f32x2<ActT>(dsv[0][2], dsv[0][3]);
                    dst_reg[k][2] = tkm_pack_f32x2<ActT>(dsv[1][0], dsv[1][1]);
                    dst_reg[k][3] = tkm_pack_f32x2<ActT>(dsv[1][2], dsv[1][3]);
                }

                /* dK += dS^T * Q_sub, dV += P^T * dO_sub */
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    #pragma unroll
                    for (int d = 0; d < D_TILES; d += 2) {
                        uint32_t bq0, bq1, bq2, bq3, bdo0, bdo1, bdo2, bdo3;
                        tkm_ld_b_trans_16x16<HEAD_DIM>(bq0,  bq1,  bq2,  bq3,  s_q,  k * 16, d * 8, lane);
                        tkm_ld_b_trans_16x16<HEAD_DIM>(bdo0, bdo1, bdo2, bdo3, s_do, k * 16, d * 8, lane);
                        tkm_mma_m16n8k16<ActT>(dk_reg[d][0],     dk_reg[d][1],     dk_reg[d][2],     dk_reg[d][3],     dst_reg[k][0], dst_reg[k][1], dst_reg[k][2], dst_reg[k][3], bq0,  bq1);
                        tkm_mma_m16n8k16<ActT>(dk_reg[d + 1][0], dk_reg[d + 1][1], dk_reg[d + 1][2], dk_reg[d + 1][3], dst_reg[k][0], dst_reg[k][1], dst_reg[k][2], dst_reg[k][3], bq2,  bq3);
                        tkm_mma_m16n8k16<ActT>(dv_reg[d][0],     dv_reg[d][1],     dv_reg[d][2],     dv_reg[d][3],     pt_reg[k][0],  pt_reg[k][1],  pt_reg[k][2],  pt_reg[k][3],  bdo0, bdo1);
                        tkm_mma_m16n8k16<ActT>(dv_reg[d + 1][0], dv_reg[d + 1][1], dv_reg[d + 1][2], dv_reg[d + 1][3], pt_reg[k][0],  pt_reg[k][1],  pt_reg[k][2],  pt_reg[k][3],  bdo2, bdo3);
                    }
                }
            }
            __syncthreads();
        }
    }

    /* Direct register accumulate into dK_ptr & dV_ptr */
    if (k_pos0 < Seq) {
        ActT *dk0 = b_dk + (size_t)k_pos0 * kv_row_stride;
        ActT *dv0 = b_dv + (size_t)k_pos0 * kv_row_stride;
        int aligned0 = ((((uintptr_t)dk0 | (uintptr_t)dv0) & 3u) == 0u);
        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            int col = d * 8 + tig * 2;
            uint32_t pk_k = tkm_pack_f32x2<ActT>(
                tkm_to_float<ActT>(dk0[col]) + dk_reg[d][0], tkm_to_float<ActT>(dk0[col + 1]) + dk_reg[d][1]);
            uint32_t pk_v = tkm_pack_f32x2<ActT>(
                tkm_to_float<ActT>(dv0[col]) + dv_reg[d][0], tkm_to_float<ActT>(dv0[col + 1]) + dv_reg[d][1]);
            if (aligned0) {
                *reinterpret_cast<uint32_t*>(&dk0[col]) = pk_k;
                *reinterpret_cast<uint32_t*>(&dv0[col]) = pk_v;
            } else {
                const ActT *p2k = reinterpret_cast<const ActT*>(&pk_k);
                const ActT *p2v = reinterpret_cast<const ActT*>(&pk_v);
                dk0[col] = p2k[0]; dk0[col + 1] = p2k[1];
                dv0[col] = p2v[0]; dv0[col + 1] = p2v[1];
            }
        }
    }
    if (k_pos1 < Seq) {
        ActT *dk1 = b_dk + (size_t)k_pos1 * kv_row_stride;
        ActT *dv1 = b_dv + (size_t)k_pos1 * kv_row_stride;
        int aligned1 = ((((uintptr_t)dk1 | (uintptr_t)dv1) & 3u) == 0u);
        #pragma unroll
        for (int d = 0; d < D_TILES; d++) {
            int col = d * 8 + tig * 2;
            uint32_t pk_k = tkm_pack_f32x2<ActT>(
                tkm_to_float<ActT>(dk1[col]) + dk_reg[d][2], tkm_to_float<ActT>(dk1[col + 1]) + dk_reg[d][3]);
            uint32_t pk_v = tkm_pack_f32x2<ActT>(
                tkm_to_float<ActT>(dv1[col]) + dv_reg[d][2], tkm_to_float<ActT>(dv1[col + 1]) + dv_reg[d][3]);
            if (aligned1) {
                *reinterpret_cast<uint32_t*>(&dk1[col]) = pk_k;
                *reinterpret_cast<uint32_t*>(&dv1[col]) = pk_v;
            } else {
                const ActT *p2k = reinterpret_cast<const ActT*>(&pk_k);
                const ActT *p2v = reinterpret_cast<const ActT*>(&pk_v);
                dk1[col] = p2k[0]; dk1[col + 1] = p2k[1];
                dv1[col] = p2v[0]; dv1[col + 1] = p2v[1];
            }
        }
    }
#endif
}

static constexpr size_t tkm_mma64_bwd_dkv_smem(int hd) {
    return 192 * (size_t)hd * sizeof(__half) + 64 * sizeof(float);
}

template<int HEAD_DIM, typename ActT>
static void tkm_launch_mma64_bwd_dkv_inst(const ActT *Q_p, const ActT *K_p, const ActT *V_p,
                                          const ActT *out_act, const ActT *dout,
                                          const float *save_lse, ActT *dK_p, ActT *dV_p,
                                          dim3 grid64, cudaStream_t stream,
                                          int B, int Seq, int Q_H, int KV_H,
                                          int q_stride, int kv_stride, float sc,
                                          int causal, float softcap, int window,
                                          int win_2d, int grid_w) {
    constexpr size_t SMEM_BYTES = tkm_mma64_bwd_dkv_smem(HEAD_DIM);
    k_gqa_flash_attn_mma64_bwd_dkv<HEAD_DIM, ActT><<<grid64, 128, SMEM_BYTES, stream>>>(
        Q_p, K_p, V_p, out_act, dout, save_lse, dK_p, dV_p,
        B, Seq, Q_H, KV_H, q_stride, kv_stride, sc, causal, softcap, window, win_2d, grid_w);
}

bool tkm_probe_mma64_bwd_dkv(int hd, bool bf16) {
    const void *fn = hd == 64
        ? (bf16 ? (const void*)k_gqa_flash_attn_mma64_bwd_dkv<64, __nv_bfloat16> : (const void*)k_gqa_flash_attn_mma64_bwd_dkv<64, __half>)
        : (bf16 ? (const void*)k_gqa_flash_attn_mma64_bwd_dkv<128, __nv_bfloat16> : (const void*)k_gqa_flash_attn_mma64_bwd_dkv<128, __half>);
    bool available;
    CUDA_CHECK(tkm_mma64_available(fn, &available, tkm_mma64_bwd_dkv_smem(hd)));
    return available;
}

int tkm_gpu_launch_flash_attn_tc_bwd_dkv(TkmRuntime *rt, const TkmNode *n, int nid,
                                         const __half *Q_p, const __half *K_p, const __half *V_p,
                                         const __half *out_act, const __half *dout,
                                         __half *dK_p, __half *dV_p,
                                         dim3 grid_kv, int B, int Seq,
                                         int q_stride, int kv_stride, float sc) {
    int hd = n->head_dim;
    int is_bf16 = (rt->compute_dtype == TKM_DTYPE_BF16) ? 1 : 0;
    const bool eligible = rt->sm_arch >= 80 && (hd == 64 || hd == 128);
    if (eligible) CUDA_CHECK(cudaPeekAtLastError());
    if (eligible && rt->mma64[hd == 128].dkv) {
        dim3 grid64(grid_kv.x, (unsigned int)((Seq + 63) / 64), 1);
        if (hd == 64 && is_bf16) {
            tkm_launch_mma64_bwd_dkv_inst<64, __nv_bfloat16>(
                (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dkv", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else if (hd == 128 && is_bf16) {
            tkm_launch_mma64_bwd_dkv_inst<128, __nv_bfloat16>(
                (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
                (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
                rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dkv", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else if (hd == 64) {
            tkm_launch_mma64_bwd_dkv_inst<64, __half>(
                Q_p, K_p, V_p, out_act, dout,
                rt->nstate[nid].d_save_istd, dK_p, dV_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dkv", nid, grid64, 128);
            return TKM_FA2_MMA64;
        } else {
            tkm_launch_mma64_bwd_dkv_inst<128, __half>(
                Q_p, K_p, V_p, out_act, dout,
                rt->nstate[nid].d_save_istd, dK_p, dV_p, grid64, rt->stream,
                B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
                n->attn_softcap, n->sliding_window, n->window_2d, n->W);
            tkm_check_launch("k_gqa_flash_attn_mma64_bwd_dkv", nid, grid64, 128);
            return TKM_FA2_MMA64;
        }
    }
    if (hd == 64 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<64, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 80 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<80, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 96 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<96, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 128 && is_bf16) {
        k_gqa_flash_attn_tc_bwd_dkv<128, __nv_bfloat16><<<grid_kv, 64, 0, rt->stream>>>(
            (const __nv_bfloat16*)Q_p, (const __nv_bfloat16*)K_p, (const __nv_bfloat16*)V_p,
            (const __nv_bfloat16*)out_act, (const __nv_bfloat16*)dout,
            rt->nstate[nid].d_save_istd, (__nv_bfloat16*)dK_p, (__nv_bfloat16*)dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 64) {
        k_gqa_flash_attn_tc_bwd_dkv<64><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 80) {
        k_gqa_flash_attn_tc_bwd_dkv<80><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 96) {
        k_gqa_flash_attn_tc_bwd_dkv<96><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    } else if (hd == 128) {
        k_gqa_flash_attn_tc_bwd_dkv<128><<<grid_kv, 64, 0, rt->stream>>>(
            Q_p, K_p, V_p, out_act, dout,
            rt->nstate[nid].d_save_istd, dK_p, dV_p,
            B, Seq, n->q_heads, n->kv_heads, q_stride, kv_stride, sc, n->causal,
            n->attn_softcap, n->sliding_window, n->window_2d, n->W);
        tkm_check_launch("k_gqa_flash_attn_tc_bwd_dkv", nid, grid_kv, 64);
        return TKM_FA2_WMMA32;
    }
    return 0;
}

extern "C" int tkm_audit_fa2_direct_fwd_bwd(
    int mode_mask, int use_mma64, int is_bf16,
    const __half *Q_p, const __half *K_p, const __half *V_p,
    __half *O_p, const __half *dO_p, float *lse_p,
    __half *dQ_p, __half *dK_p, __half *dV_p,
    int B, int Seq, int Q_H, int KV_H, int HD,
    int causal, float softcap, int window, int win_2d, int grid_w) {
    if (mode_mask <= 0 || (mode_mask & ~7) ||
        !tkm_audit_fa2_shape(B, Seq, Q_H, KV_H, HD) ||
        !Q_p || !K_p || !V_p || !O_p || !lse_p ||
        ((mode_mask & 6) && !dO_p) || ((mode_mask & 2) && !dQ_p) ||
        ((mode_mask & 4) && (!dK_p || !dV_p)) ||
        (win_2d && grid_w <= 0)) return 0;
    // Surface inherited errors before dispatch without consuming them.
    CUDA_CHECK(cudaPeekAtLastError());
    TkmNode node; memset(&node, 0, sizeof(node));
    node.head_dim = HD; node.q_heads = Q_H; node.kv_heads = KV_H;
    node.causal = causal; node.attn_softcap = softcap;
    node.sliding_window = window; node.window_2d = win_2d; node.W = grid_w;

    NodeGpuState nst; memset(&nst, 0, sizeof(nst));
    nst.d_save_istd = lse_p;
    TkmRuntime rt; memset(&rt, 0, sizeof(rt));
    rt.compute_dtype = is_bf16 ? TKM_DTYPE_BF16 : TKM_DTYPE_FP16;
    int device, major, minor;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    rt.sm_arch = major * 10 + minor;
    // Explicit WMMA coverage keeps the zeroed capabilities even on SM80+.
    if (use_mma64 && rt.sm_arch >= 80)
        rt.mma64[HD == 128] = tkm_mma64_caps(HD, is_bf16 != 0, (mode_mask & 6) != 0);
    rt.stream = 0;
    rt.nstate = &nst;

    const int q_stride  = Q_H  * HD;
    const int kv_stride = KV_H * HD;
    const float sc = 1.0f / sqrtf((float)HD);
    dim3 gq((unsigned int)(B * Q_H),  1u + (Seq - 1u) / 32u, 1);
    dim3 gkv((unsigned int)(B * KV_H), 1u + (Seq - 1u) / 32u, 1);

    auto launched = [&](int actual, const char *stage) {
        CUDA_CHECK(cudaPeekAtLastError());
        if (tkm_audit_fa2_matches(use_mma64, actual)) return true;
        fprintf(stderr, "[FA2 dispatch] %s expected=%s actual=%s\n", stage,
                use_mma64 ? "MMA64" : "WMMA32",
                actual == TKM_FA2_MMA64 ? "MMA64" : actual == TKM_FA2_WMMA32 ? "WMMA32" : "none");
        return false;
    };
    if (mode_mask & 1) {
        if (!launched(tkm_gpu_launch_flash_attn_tc_fwd(&rt, &node, 0, Q_p, K_p, V_p, O_p, gq, B, Seq, q_stride, kv_stride, sc), "fwd")) return 0;
    }
    if (mode_mask & 2) {
        if (!launched(tkm_gpu_launch_flash_attn_tc_bwd_dq(&rt, &node, 0, Q_p, K_p, V_p, O_p, dO_p, dQ_p, gq, B, Seq, q_stride, kv_stride, sc), "bwd_dq")) return 0;
    }
    if (mode_mask & 4) {
        if (!launched(tkm_gpu_launch_flash_attn_tc_bwd_dkv(&rt, &node, 0, Q_p, K_p, V_p, O_p, dO_p, dK_p, dV_p, gkv, B, Seq, q_stride, kv_stride, sc), "bwd_dkv")) return 0;
    }
    return 1;
}
