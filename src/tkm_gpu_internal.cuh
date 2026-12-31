// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

#ifndef TKM_GPU_INTERNAL_CUH
#define TKM_GPU_INTERNAL_CUH

#include "tkm.h"
#include "tkm_cuda_dispatch.cuh"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <nvrtc.h>

using namespace nvcuda;

/* =========================================================================
   v13.0.0 Unified FP16 / BF16 / FP8 (E4M3FN & E5M2) Conversion Helpers
   ========================================================================= */
static __host__ __device__ __forceinline__ uint16_t tkm_f32_to_bf16_bits(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat16 b = __float2bfloat16(f);
    return __bfloat16_as_ushort(b);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
#endif
}

static __host__ __device__ __forceinline__ float tkm_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

static __device__ __forceinline__ float tkm_ld_act(const __half *p, int is_bf16) {
    if (is_bf16) return tkm_bf16_bits_to_f32(*(const uint16_t*)p);
    return __half2float(*p);
}

static __device__ __forceinline__ void tkm_st_act(__half *p, float v, int is_bf16) {
    if (is_bf16) *(uint16_t*)p = tkm_f32_to_bf16_bits(v);
    else *p = __float2half(v);
}

static __device__ __forceinline__ float2 tkm_ld_act2(const __half2 *p, int is_bf16) {
    if (is_bf16) {
        const uint16_t *u = (const uint16_t*)p;
        return make_float2(tkm_bf16_bits_to_f32(u[0]), tkm_bf16_bits_to_f32(u[1]));
    }
    return __half22float2(*p);
}

static __device__ __forceinline__ void tkm_st_act2(__half2 *p, float x, float y, int is_bf16) {
    if (is_bf16) {
        uint16_t *u = (uint16_t*)p;
        u[0] = tkm_f32_to_bf16_bits(x);
        u[1] = tkm_f32_to_bf16_bits(y);
    } else {
        *p = __floats2half2_rn(x, y);
    }
}

template <typename T> static __device__ __forceinline__ T tkm_from_float(float f);
template <> __device__ __forceinline__ __half tkm_from_float<__half>(float f) { return __float2half(f); }
template <> __device__ __forceinline__ __nv_bfloat16 tkm_from_float<__nv_bfloat16>(float f) { return __float2bfloat16(f); }

template <typename T> static __device__ __forceinline__ float tkm_to_float(T x);
template <> __device__ __forceinline__ float tkm_to_float<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float tkm_to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

/* OCP FP8 E4M3FN (max=448.0, bias=7) & E5M2 (max=57344.0, bias=15) exact conversions */
static __host__ __device__ __forceinline__ uint8_t tkm_f32_to_fp8(float f, int is_e5m2) {
    return (uint8_t)__nv_cvt_float_to_fp8(f, __NV_SATFINITE, is_e5m2 ? __NV_E5M2 : __NV_E4M3);
}

static __host__ __device__ __forceinline__ float tkm_fp8_to_f32(uint8_t v, int is_e5m2) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)v, is_e5m2 ? __NV_E5M2 : __NV_E4M3);
    return __half2float(__half(hr));
}

/* =========================================================================
   v14.2.0 Ampere (sm_80+) 16-Byte Asynchronous Global->Shared Copy Helpers
   ========================================================================= */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __device__ __forceinline__ void tkm_cp_async_cg_16(void *smem_ptr, const void *gmem_ptr) {
    unsigned long long smem_addr64;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(smem_addr64) : "l"(smem_ptr));
    unsigned int smem_addr = (unsigned int)smem_addr64;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
static __device__ __forceinline__ void tkm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template<int N>
static __device__ __forceinline__ void tkm_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template<int HEAD_DIM, int HEAD_PAD, typename WmmaT, typename ActT>
static __device__ __forceinline__ void tkm_fa2_load_pair_16_async(
    WmmaT (*s_a)[HEAD_PAD], WmmaT (*s_b)[HEAD_PAD],
    const ActT *b_a, int stride_a, const ActT *b_b, int stride_b,
    int row_base, int Seq, int tid) {
    #pragma unroll
    for (int i = tid * 8; i < 16 * HEAD_DIM; i += 512) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = row_base + r;
        if (g_r < Seq) {
            tkm_cp_async_cg_16(&s_a[r][c], &b_a[(size_t)g_r * stride_a + c]);
            tkm_cp_async_cg_16(&s_b[r][c], &b_b[(size_t)g_r * stride_b + c]);
        } else {
            *reinterpret_cast<uint4*>(&s_a[r][c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_b[r][c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    tkm_cp_async_commit();
}
#endif

template<int HEAD_DIM, int HEAD_PAD, typename WmmaT, typename ActT>
static __device__ __forceinline__ void tkm_fa2_load_pair_16_sync(
    WmmaT (*s_a)[HEAD_PAD], WmmaT (*s_b)[HEAD_PAD],
    const ActT *b_a, int stride_a, const ActT *b_b, int stride_b,
    int row_base, int Seq, int tid) {
    const bool aligned4 = ((((uintptr_t)b_a | (uintptr_t)b_b) & 3u) == 0u) && ((stride_a & 1) == 0) && ((stride_b & 1) == 0);
    for (int i = tid * 2; i < 16 * HEAD_DIM; i += 128) {
        int r = i / HEAD_DIM, c = i % HEAD_DIM;
        int g_r = row_base + r;
        if (g_r < Seq) {
            if (aligned4) {
                *reinterpret_cast<uint32_t*>(&s_a[r][c]) = *reinterpret_cast<const uint32_t*>(&b_a[(size_t)g_r * stride_a + c]);
                *reinterpret_cast<uint32_t*>(&s_b[r][c]) = *reinterpret_cast<const uint32_t*>(&b_b[(size_t)g_r * stride_b + c]);
            } else {
                s_a[r][c]     = reinterpret_cast<const WmmaT*>(&b_a[(size_t)g_r * stride_a + c])[0];
                s_a[r][c + 1] = reinterpret_cast<const WmmaT*>(&b_a[(size_t)g_r * stride_a + c])[1];
                s_b[r][c]     = reinterpret_cast<const WmmaT*>(&b_b[(size_t)g_r * stride_b + c])[0];
                s_b[r][c + 1] = reinterpret_cast<const WmmaT*>(&b_b[(size_t)g_r * stride_b + c])[1];
            }
        } else {
            *reinterpret_cast<uint32_t*>(&s_a[r][c]) = 0u;
            *reinterpret_cast<uint32_t*>(&s_b[r][c]) = 0u;
        }
    }
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA Error] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while(0)

#define CU_CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char *_s; cuGetErrorString(_r, &_s); \
        fprintf(stderr, "[CU Driver Error] %s:%d: %s\n", __FILE__, __LINE__, _s); \
        exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[cuBLAS Error] %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while(0)

#define NVRTC_CHECK(call) do { \
    nvrtcResult _r = (call); \
    if (_r != NVRTC_SUCCESS) { \
        fprintf(stderr, "[NVRTC Error] %s:%d: %s\n", __FILE__, __LINE__, nvrtcGetErrorString(_r)); \
        exit(1); \
    } \
} while(0)

#define TKM_DEQUANT_N_TILE 16384


#define SMEM_PAD_16            24
#define TKM_SPLITKV_MAX_SPLITS 16
#define TKM_SPLITKV_MIN_CHUNK  128
#define TKM_GDN_CHK            16
#define TKM_PAGED_BLOCK_SIZE   16
#define TKM_WEIGHT_MAGIC       0x544B4D31u

struct TkmSchedule {
    float peak_lr;
    float min_lr_ratio;
    uint32_t total_steps;
    uint32_t warmup_steps;
};


struct SgdTensorList {
    int           count;
    int           cap;
    float       **master;
    __half      **fp16_w;
    float       **vel;
    float       **var;
    const float **grad;
    uint8_t      *apply_wd;
    uint8_t      *zero_grad_each_step;
    int64_t      *offset;
    int          *size;
};

struct TkmOptState {
    double   grad_sq_sum;
    int      found_inf;
    int      inject_inf_once;
    uint32_t step;
    uint32_t good_steps;
    float    loss_scale;
    float    eff_grad_scale;
};


struct NodeGpuState {
    int       in_dim, out_dim;
    int       bias_elems;
    int       aliased_weights;
    float    *d_W_master, *d_vW, *d_v2W, *d_dW;
    __half   *d_W_h;

    int       quant_type;
    int       quant_group_size;
    uint32_t *d_W_q4;
    int8_t   *d_W_q8;
    __half   *d_W_qscales;
    uint8_t  *d_W_qzeros;
    uint8_t  *d_W_fp8;
    float    *d_W_fp8_scale;
    float    *d_W_fp8_row_scales;

    uint32_t *d_moe_down_q4;
    int8_t   *d_moe_down_q8;
    __half   *d_moe_down_qscales;
    uint8_t  *d_moe_down_qzeros;
    int       moe_max_rows;
    int32_t  *d_moe_topk_idx;
    float    *d_moe_topk_w;
    __half   *d_moe_h;
    float    *d_moe_probs;
    float    *d_moe_uv;
    float    *d_moe_ye;
    float    *d_moe_dw_tok;
    float    *d_moe_dg;
    float    *d_moe_duv;

    /* v11.0.0 MoE Shared Expert, Grouped GEMM & Host Offload State */
    uint32_t *d_moe_sh_gu_q4, *d_moe_sh_dn_q4;
    int8_t   *d_moe_sh_gu_q8, *d_moe_sh_dn_q8;
    __half   *d_moe_sh_gu_sc, *d_moe_sh_dn_sc;
    uint8_t  *d_moe_sh_gu_zp, *d_moe_sh_dn_zp;
    __half   *d_moe_sh_gu, *d_moe_sh_h, *d_moe_sh_y;
    __half   *d_moe_sh_dgu, *d_moe_sh_dh, *d_moe_sh_dy;
    float    *d_moe_sh_uv, *d_moe_sh_ys, *d_moe_sh_gprob;
    int32_t  *d_moe_grp_cnt, *d_moe_grp_off, *d_moe_grp_rk, *d_moe_rk_to_pos;
    int32_t  *h_pin_grp_off;
    __half   *d_moe_grp_x, *d_moe_grp_gu, *d_moe_grp_h, *d_moe_grp_y;
    int       moe_offloaded;
    void     *h_pin_moe_gu, *h_pin_moe_gu_sc, *h_pin_moe_gu_zp;
    void     *h_pin_moe_dn, *h_pin_moe_dn_sc, *h_pin_moe_dn_zp;
    void     *d_moe_stage_gu[2], *d_moe_stage_gu_sc[2], *d_moe_stage_gu_zp[2];
    void     *d_moe_stage_dn[2], *d_moe_stage_dn_sc[2], *d_moe_stage_dn_zp[2];
    int32_t  *h_pin_moe_topk_idx;

    int       lora_r;
    float     lora_alpha;
    float    *d_lora_scale;
    int       lora_slices;
    int       lora_slice_n[3];
    int       lora_slice_k[3];
    float    *d_lora_A_master[3], *d_lora_vA[3], *d_lora_v2A[3], *d_lora_dA[3];
    __half   *d_lora_A_h[3];
    float    *d_lora_B_master[3], *d_lora_vB[3], *d_lora_v2B[3], *d_lora_dB[3];
    __half   *d_lora_B_h[3];

    /* v11.0.0 Causal Conv1D, CrossGQA & GatedDeltaNet State */
    __half   *d_conv1d_state;
    __half   *d_conv1d_spec_in;
    int       cross_max_q_rows;
    int       cross_kv_cap;
    __half   *d_cross_q, *d_cross_k, *d_cross_v, *d_cross_o;
    __half   *d_cross_dq, *d_cross_dk, *d_cross_dv, *d_cross_do;
    float    *d_cross_lse;
    int       gdn_max_rows;
    int       gdn_state_slots;
    __half   *d_gdn_qkv, *d_gdn_ba, *d_gdn_o;
    __half   *d_gdn_dqkv, *d_gdn_dba, *d_gdn_do;
    float    *d_gdn_state;
    float    *d_gdn_spec_states;
    float    *d_gdn_chk_states;
    float    *d_gdn_chunk_ws;
    float    *d_gdn_wy_ws;

    float    *d_bias,  *d_vbias,  *d_v2bias,  *d_dbias;
    __half   *d_bias_h;
    /* v14.2.0: Cached cuBLASLt epilogue heuristics (CUDA Graph safe) */
    int                  lt_fwd_ready;
    int                  lt_fwd_rows;
    cublasLtMatmulAlgo_t lt_fwd_algo;
    int                  lt_bwd_ready;
    int                  lt_bwd_rows;
    cublasLtMatmulAlgo_t lt_bwd_algo;
    float    *d_w_vec, *d_vw_vec, *d_v2w_vec, *d_dw_vec;
    float    *d_beta,  *d_vbeta,  *d_v2beta,  *d_dbeta;
    float    *d_save_istd;
    __half   *d_save_xhat;
    uint16_t *d_save_mask;
    uint8_t   save_aliased;
    /* v14.0.0: Programmable Attention & SSM JIT Hook functions + per-head learnable params */
    CUfunction jit_hook_fwd;
    CUfunction jit_hook_bwd;
    CUfunction jit_hook_bwd2;
    bool jit_attn_legacy;
    CUfunction jit_gdn_gate_fwd;
    CUfunction jit_gdn_gate_bwd;
    float    *d_hook_w,  *d_vhook_w,  *d_v2hook_w,  *d_dhook_w;
    int       hook_w_len;
    float    *d_hook_w2, *d_vhook_w2, *d_v2hook_w2, *d_dhook_w2;
    int       hook_w2_len;
};

struct TkmDataset {
    TkmRuntime *rt;
    const float *h_images;
    const uint8_t *h_labels;
    size_t num_samples;
    size_t sample_elems;
    int resident;

    __half *d_images_h;
    uint8_t *d_labels_u8;
    uint32_t *d_order;
    uint32_t *d_batch_idx;
    uint32_t *d_global_step;
    TkmSchedule *d_sched;
    uint32_t *h_pin_order;

    float *h_pin_in[2];
    uint8_t *h_pin_lbl[2];
    float *h_pin_lr[2];
    cudaEvent_t slot_done[2];
    cudaGraph_t stream_graph[2];
    cudaGraphExec_t stream_exec[2];
    cudaGraph_t resident_graph;
    cudaGraphExec_t resident_exec;
    int graphs_captured;
};

#define TKM_MAX_KV_LAYERS 256

struct TkmKvCache {
    int             enabled;
    int             max_seq_len;
    int             cur_pos;
    int             logits_nid;
    int             num_kv_layers;
    int            *node_to_kv_slot;
    TkmKvQuantType  kv_quant;
    __half         *d_k_cache[TKM_MAX_KV_LAYERS];
    __half         *d_v_cache[TKM_MAX_KV_LAYERS];
    int8_t         *d_k_q8[TKM_MAX_KV_LAYERS];
    int8_t         *d_v_q8[TKM_MAX_KV_LAYERS];
    uint8_t        *d_k_q4[TKM_MAX_KV_LAYERS];
    uint8_t        *d_v_q4[TKM_MAX_KV_LAYERS];
    __half         *d_k_sc[TKM_MAX_KV_LAYERS];
    __half         *d_v_sc[TKM_MAX_KV_LAYERS];
    __half         *d_k_zp[TKM_MAX_KV_LAYERS];
    __half         *d_v_zp[TKM_MAX_KV_LAYERS];
    __half2        *d_k_ex_val[TKM_MAX_KV_LAYERS];
    uint8_t        *d_k_ex_idx[TKM_MAX_KV_LAYERS];
    int32_t        *d_kv_pos;

    int             prefill_active;
    int             prefill_chunk_len;

    TkmGraph        decode_graph;
    CUmodule        decode_mod;
    CUfunction     *decode_fwd_funcs;
    uint8_t        *d_decode_arena;
    float          *d_decode_in_f32;
    int32_t        *d_decode_tok_i32;
    float          *d_decode_logits_f32;
    float          *d_sample_ws_f32;
    TkmSampleCfg    h_sample_cfg;
    TkmSampleCfg   *d_sample_cfg;
    uint64_t       *d_sample_rng;
    int32_t        *d_sampled_tok_i32;
    int32_t        *d_token_history;
    uint32_t       *d_vocab_bitmask;
    int32_t        *d_vocab_mask_active;
    uint32_t       *d_spec_vocab_bitmasks;
    int32_t        *d_spec_mask_steps;
    int             vocab_mask_words;
    int             spec_verify_active;
    int32_t        *d_spec_out_i32;
    int             mm_active;
    int             mm_num_vis;
    __half         *d_mm_embeds_h;
    size_t          mm_embeds_cap;
    int32_t        *d_mm_slot_map;
    size_t          mm_slot_cap;
    cudaGraph_t     decode_cgraph;
    cudaGraphExec_t decode_exec;
    int             decode_captured;

    /* v9.0.0 Static Speculative Verify Graph + Multi-Row Dispatch + Split-KV */
    int             spec_seq_cap;
    TkmGraph        spec_graph;
    CUmodule        spec_mod;
    CUfunction     *spec_fwd_funcs;
    uint8_t        *d_spec_arena;
    int32_t        *d_spec_ctrl;      /* [0]=num_draft, [1]=M, [2..9]=padded tokens */
    int32_t        *d_spec_num_draft;
    int32_t        *d_spec_m;
    int32_t        *d_spec_tok_i32;
    cudaGraph_t     spec_cgraph;
    cudaGraphExec_t spec_exec;
    int             spec_captured;

    int             splitkv_num_splits;
    int             splitkv_max_q_heads;
    int             splitkv_max_hd;
    int             splitkv_max_clen;
    float2         *d_splitkv_ml;
    float          *d_splitkv_acc;
};

#define TKM_MAX_PAGED_SEQS 64

struct alignas(16) TkmPagedStep {
    int32_t sid, position, token, dirty_block;
};

static_assert(sizeof(TkmPagedStep) == 16, "One packed descriptor per active sequence");

struct TkmPagedKv {
    int             enabled;
    int             num_blocks;
    int             block_size;
    int             max_sequences;
    int             max_seq_len;
    int             max_blocks_per_seq;
    int             enable_prefix_caching;
    int             has_recurrent_nodes;
    TkmKvQuantType  kv_quant;

    int             logits_nid;
    int             num_kv_layers;
    int            *node_to_kv_slot;
    int             kv_layer_heads[TKM_MAX_KV_LAYERS];
    int             kv_layer_hd[TKM_MAX_KV_LAYERS];

    __half         *d_k_pool_h[TKM_MAX_KV_LAYERS];
    __half         *d_v_pool_h[TKM_MAX_KV_LAYERS];
    int8_t         *d_k_pool_q8[TKM_MAX_KV_LAYERS];
    int8_t         *d_v_pool_q8[TKM_MAX_KV_LAYERS];
    __half         *d_k_pool_sc[TKM_MAX_KV_LAYERS];
    __half         *d_v_pool_sc[TKM_MAX_KV_LAYERS];

    int32_t        *h_block_ref_cnt;
    uint8_t        *h_block_cached;
    int32_t        *h_block_parent;
    uint64_t       *h_block_hash;
    uint64_t       *h_block_lru;
    int32_t        *h_block_tokens;
    uint64_t        lru_clock;

    uint8_t         seq_active[TKM_MAX_PAGED_SEQS];
    int32_t         seq_len[TKM_MAX_PAGED_SEQS];
    uint64_t        seq_last_seed[TKM_MAX_PAGED_SEQS];
    int32_t        *h_block_table;
    int32_t        *d_block_table;
    size_t          prefix_cache_hits;
    size_t          cow_copies;

    int             prefill_chunk_cap;
    TkmGraph        prefill_graph;
    CUmodule        prefill_mod;
    CUfunction     *prefill_fwd_funcs;
    uint8_t        *d_prefill_arena;

    TkmGraph        batch_graph;
    CUmodule        batch_mod;
    CUfunction     *batch_fwd_funcs;
    uint8_t        *d_batch_arena;

    int             paged_pos_active;
    int32_t        *d_rope_pos;
    TkmPagedStep   *h_steps;
    int32_t        *d_seq_ids;
    int32_t        *d_base_pos;
    int32_t        *d_hist_lens;
    int32_t        *d_tok_in_i32;
    float          *d_logits_f32;
    float          *d_sample_ws_f32;
    TkmSampleCfg   *d_sample_cfgs;
    uint64_t       *d_rng_states;
    int32_t        *d_history;
    int32_t        *d_sampled_tok;
    int             mask_words;
    uint32_t       *d_bitmasks;
    int32_t        *d_mask_active;
};

struct TkmMma64Caps {
    bool fwd, dq, dkv;
};

struct TkmRuntime {
    TkmGraph        graph;
    TkmDType        compute_dtype;
    cudaDataType_t  act_cuda_type;
    int             device_id;
    int             sm_arch;
    int             sm_count;
    int             training_enabled;
    int             strict_ieee;
    TkmMma64Caps    mma64[2];  // D64 and D128 on this runtime's device and dtype.
    int            *audit_fc_counts;  /* optional host-only [ordinary, fused QKV] counters */
    cudaStream_t    stream;
    cublasHandle_t  cublas;
    cublasLtHandle_t cublas_lt;
    uint8_t        *d_fp8_act_ws;
    size_t          fp8_act_ws_elems;
    float          *d_fp8_act_scale;
    CUmodule        nvrtc_mod;
    CUfunction     *fwd_funcs;
    CUfunction     *bwd_funcs;
    uint8_t        *h_exec_grp_scratch;

    uint8_t        *d_arena;
    uint8_t        *d_grad_arena;
    uint8_t        *d_ckpt_aux_arena;
    size_t          ckpt_aux_arena_bytes;
    float          *d_input_f32;
    /* Synchronous, same-device TP calls only. */
    float          *local_output;
    size_t          local_capacity;
    cudaEvent_t     local_ready;
    int32_t        *d_tokens_i32;
    uint8_t        *d_labels;
    int32_t        *d_labels_i32;
    int            *d_valid_lbl_cnt;
    int             use_i32_labels;
    __half         *d_col_ws;
    __half         *d_w4_dequant_ws;
    float          *attn_delta;
    size_t          attn_delta_bytes;
    size_t          w4_dequant_ws_elems;
    __half         *d_lora_tmp_ws;
    __half         *d_lora_dtmp_ws;
    size_t          lora_tmp_ws_elems;
    void           *d_cublas_ws;
    size_t          cublas_ws_bytes;
    float          *d_one, *d_zero;
    int32_t        *d_zero_i32;
    int32_t        *d_mrope_pos;
    size_t          mrope_pos_cap;
    int32_t        *d_mm_train_ctrl;
    int32_t        *d_mm_train_slots;
    __half         *d_mm_train_embeds_h;
    float          *d_mm_train_grads_f32;
    int             mm_train_emb_dim;
    int             mm_train_last_num_vis;
    float          *d_tok_weights_f32;
    float          *d_tok_logprobs_f32;
    size_t          tok_align_cap;
    float          *d_emb_pool_f32;
    size_t          emb_pool_cap;
    uint64_t        grpo_step_ctr;
    float          *d_lr;
    float          *d_base_lr;
    float          *d_loss_buf;
    int            *d_corr_buf;
    uint32_t       *d_seed;
    TkmOptState    *d_opt_state;
    float          *h_pin_loss;
    float          *h_pin_lr;
    int64_t         total_sgd_elems;
    SgdTensorList   h_sgd;
    SgdTensorList  *d_sgd;
    void           *d_sgd_arena;

    cudaGraph_t     step_graph;
    cudaGraphExec_t step_exec;
    int             graph_captured;
    cudaGraph_t     accum_first_graph;
    cudaGraphExec_t accum_first_exec;
    int             accum_first_captured;
    cudaGraph_t     accum_mid_graph;
    cudaGraphExec_t accum_mid_exec;
    int             accum_mid_captured;
    int             grad_accum_idx;
    float           last_lr;

    TkmKvCache      kv;
    TkmPagedKv      paged;
    int             has_moe_offload;
    cudaStream_t    moe_xfer_stream;
    cudaEvent_t     moe_xfer_done[2];
    cudaEvent_t     moe_comp_done[2];
    int             cross_ctx_active;
    int             cross_ctx_len;
    int             cross_ctx_dim;
    int             cross_ctx_cap_len;
    int32_t        *d_cross_ctx_len;
    __half         *d_cross_ctx_h;
    __half         *d_cross_ctx_grad_h;
    float          *d_cross_ctx_grad_f32;

    /* v12.0.0 Generative Diffusion, Conditioning & Continuous Regression State */
    float          *d_diff_timesteps_f32;
    int             diff_cond_dim;
    int32_t        *d_diff_cond_active;
    __half         *d_diff_cond_h;
    float          *d_diff_cond_grad_f32;
    float          *d_target_f32;
    size_t          target_elems_cap;
    float          *d_diff_alphas_bar;
    int             diff_alphas_cap;
    uint32_t        diff_step_ctr;
    cudaGraph_t     diff_fwd_graph;
    cudaGraphExec_t diff_fwd_exec;
    int             diff_fwd_captured;
    int             diff_fwd_pred_nid;
    NodeGpuState   *nstate;
};


struct TkmKvSnapshot {
    int             batch_size;
    int             max_tokens;
    int             saved_tokens;
    int             num_kv_layers;
    TkmKvQuantType  kv_quant;
    int             layer_kv_heads[TKM_MAX_KV_LAYERS];
    int             layer_head_dim[TKM_MAX_KV_LAYERS];
    __half         *h_k_cache[TKM_MAX_KV_LAYERS];
    __half         *h_v_cache[TKM_MAX_KV_LAYERS];
    int8_t         *h_k_q8[TKM_MAX_KV_LAYERS];
    int8_t         *h_v_q8[TKM_MAX_KV_LAYERS];
    uint8_t        *h_k_q4[TKM_MAX_KV_LAYERS];
    uint8_t        *h_v_q4[TKM_MAX_KV_LAYERS];
    __half         *h_k_sc[TKM_MAX_KV_LAYERS];
    __half         *h_v_sc[TKM_MAX_KV_LAYERS];
    __half         *h_k_zp[TKM_MAX_KV_LAYERS];
    __half         *h_v_zp[TKM_MAX_KV_LAYERS];
    __half2        *h_k_ex_val[TKM_MAX_KV_LAYERS];
    uint8_t        *h_k_ex_idx[TKM_MAX_KV_LAYERS];
    int32_t        *h_token_history;
};

static inline cudaError_t tkm_graph_instantiate(cudaGraphExec_t *pExec, cudaGraph_t graph) {
#if CUDART_VERSION >= 12000
    return cudaGraphInstantiate(pExec, graph, 0);
#else
    return cudaGraphInstantiate(pExec, graph, NULL, NULL, 0);
#endif
}

/* Shared core ABI & sub-graph helpers (src/tkm_core.c, src/tkm_paged_kv.cu, src/tkm_gpu.cu) */
extern "C" {
void tkm_core_set_quiet_diag(int quiet);
void tkm_compute_plasma_group_launch_dims(const TkmGraph *g, const PlasmaGroup *pg,
                                          int rows, int *out_fwd_grid_x,
                                          int *out_bwd_grid_x, int *out_block_x);
void tkm_rebuild_all_group_abis(TkmGraph *g);
void tkm_build_paged_sub_graph_for_audit(const TkmGraph *src_g, TkmGraph *dst_g,
                                         int logits_nid, int batch_sz, int seq_len);
}
#define TKM_SET_DEV(rt) do { if ((rt) && (rt)->device_id >= 0) CUDA_CHECK(cudaSetDevice((rt)->device_id)); } while (0)

void tkm_gpu_invalidate_step_graphs(TkmRuntime *rt);
void tkm_gpu_destroy_kv_graphs(TkmRuntime *rt);
void tkm_gpu_recapture_kv_decode_graph(TkmRuntime *rt);

/* NVRTC compilation & cache interface (src/tkm_nvrtc.cu) */
void tkm_gpu_compile_nvrtc_module(int strict_ieee, const char *cuda_src,
                                  const char *unit_name, CUmodule *out_mod);
void tkm_gpu_compile_nvrtc_module_ex(int strict_ieee, TkmDType dtype, const char *cuda_src,
                                     const char *unit_name, CUmodule *out_mod);
int  tkm_gpu_compile_nvrtc_module_ex2(int strict_ieee, TkmDType dtype, int infer_only,
                                      const char *cuda_src, const char *unit_name, CUmodule *out_mod);

/* FP8 cuBLASLt GEMM dispatcher (src/tkm_quant_moe_kernels.cu) */
int  tkm_gpu_fp8_cublaslt_gemm(TkmRuntime *rt, const uint8_t *d_W_fp8, const float *d_W_scale,
                               const float *d_W_row_scales, int is_e5m2,
                               const void *d_in_act, void *d_out_act,
                               int rows, int K, int N_out);

/* Internal cross-module runtime functions */
void tkm_gpu_exec_fc_or_quant_lora_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
                                         int rows, const int32_t *d_active_rows,
                                         const void *in_ptr, void *out_ptr);
void tkm_gpu_exec_fc_or_quant_lora_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                      int rows, const void *in_ptr, void *out_ptr);
void tkm_gpu_exec_conv1d_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                            int B_run, int T_run, int T_cap,
                            const int32_t *d_active_len, const int32_t *d_seq_slots,
                            int stateful, int spec_mode,
                            const void *in_ptr, void *out_ptr);
void tkm_gpu_project_cross_kv_node(TkmRuntime *rt, int nid, const TkmNode *n,
                                  const __half *ctx_ptr, int B_run, int kv_len);
void tkm_gpu_exec_cross_attn_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                int B_run, int q_len_cap, const int32_t *d_active_q_rows,
                                int save_for_bwd, const void *in_ptr, void *out_ptr);
void tkm_gpu_exec_gdn_fwd(TkmRuntime *rt, int nid, const TkmNode *n,
                         int B_run, int T_run, int T_cap,
                         const int32_t *d_active_rows, const int32_t *d_seq_slots,
                         int stateful, int spec_mode, int save_for_bwd,
                         const void *in_ptr, void *out_ptr);
/* v14.2.0: GatedDeltaNet Chunk-wise WY Parallel Tensor Core engine (src/tkm_gdn_chunk.cu) */
size_t tkm_gdn_wy_workspace_bytes(int B, int T_cap, int H, int D, int training_enabled);
float *tkm_gdn_wy_get_gamma_ptr(float *ws, int B, int T_cap, int H, int D, int training_enabled);
float *tkm_gdn_wy_get_beta_ptr(float *ws, int B, int T_cap, int H, int D, int training_enabled);
float *tkm_gdn_wy_get_dgamma_ptr(float *ws, int B, int T_cap, int H, int D);
float *tkm_gdn_wy_get_dbeta_ptr(float *ws, int B, int T_cap, int H, int D);
void tkm_gdn_chunk_wy_fwd(const __half *QKV_h, const __half *BA_h, const float *b_ba,
                          __half *Out_h, float *wy_ws,
                          int use_ext_gates, int training_enabled,
                          int B, int T_len, int H, int D, int is_bf16, cudaStream_t stream);
void tkm_gdn_chunk_wy_bwd(const __half *QKV_h, const __half *dOut_h,
                          __half *dQKV_h, __half *dBA_h, float *db_ba,
                          float *wy_ws, int use_ext_gates,
                          int B, int T_len, int H, int D, int is_bf16, cudaStream_t stream);

/* MoE, KV-cache & Tensor Core FlashAttention-2 dispatchers (src/tkm_gpu.cu, src/tkm_flash_attn_*.cu) */
void tkm_gpu_exec_moe_fwd_ex(TkmRuntime *rt, int nid, const TkmNode *n,
                            int rows, const int32_t *d_active_rows,
                            int save_for_bwd, const void *in_ptr, void *out_ptr);
void tkm_gpu_launch_gqa_kvcache_step(TkmRuntime *rt, const TkmNode *n, int slot,
                                    int B, int clen, int seq_cap,
                                    const int32_t *d_dyn_clen,
                                    const __half *Q_p, const __half *K_p, const __half *V_p,
                                    __half *out_ptr);
bool tkm_probe_mma64_fwd(int hd, bool bf16);
bool tkm_probe_mma64_bwd_dq(int hd, bool bf16);
bool tkm_probe_mma64_bwd_dkv(int hd, bool bf16);

static inline TkmMma64Caps tkm_mma64_caps(int hd, bool bf16, bool training) {
    return {tkm_probe_mma64_fwd(hd, bf16),
            training && tkm_probe_mma64_bwd_dq(hd, bf16),
            training && tkm_probe_mma64_bwd_dkv(hd, bf16)};
}

int tkm_gpu_launch_flash_attn_tc_fwd(TkmRuntime *rt, const TkmNode *n, int nid,
                                     const __half *Q_p, const __half *K_p, const __half *V_p,
                                     __half *out_ptr, dim3 grid, int B, int Seq,
                                     int q_stride, int kv_stride, float sc);
int tkm_gpu_launch_flash_attn_tc_bwd_dq(TkmRuntime *rt, const TkmNode *n, int nid,
                                        const __half *Q_p, const __half *K_p, const __half *V_p,
                                        const __half *out_act, const __half *dout, __half *dQ_p,
                                        dim3 grid_q, int B, int Seq,
                                        int q_stride, int kv_stride, float sc);
int tkm_gpu_launch_flash_attn_tc_bwd_dkv(TkmRuntime *rt, const TkmNode *n, int nid,
                                         const __half *Q_p, const __half *K_p, const __half *V_p,
                                         const __half *out_act, const __half *dout,
                                         __half *dK_p, __half *dV_p,
                                         dim3 grid_kv, int B, int Seq,
                                         int q_stride, int kv_stride, float sc);

/* Shared WMMA activation trait for FP16/BF16 Tensor Core FlashAttention-2 kernels */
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
void tkm_gpu_exec_fc_or_quant_lora_bwd(TkmRuntime *rt, int nid, const TkmNode *n,
                                      int rows, const void *in_act, const void *dout,
                                      void *din, int accum_param);
void tkm_gpu_execute_forward_pass_upto(TkmRuntime *rt, int is_eval, int valid_examples, int stop_nid);
void tkm_gpu_execute_forward_pass(TkmRuntime *rt, int is_eval, int valid_examples);
void tkm_gpu_execute_backward_pass_ex(TkmRuntime *rt, int start_nid, int accum_param);
void tkm_gpu_execute_backward_pass(TkmRuntime *rt);
void tkm_gpu_record_full_step_stream(TkmRuntime *rt, int clear_loss);
size_t tkm_gpu_runtime_label_elements(const TkmGraph *g);
int tkm_gpu_graph_first_embedding_vocab(const TkmGraph *g);
void tkm_gpu_ensure_step_label_mode(TkmRuntime *rt, int want_i32);
void tkm_gpu_invalidate_step_graphs(TkmRuntime *rt);
void tkm_gpu_stage_step_lr(TkmRuntime *rt, float lr);
void tkm_gpu_launch_training_step_graph(TkmRuntime *rt, const char *label);
void tkm_gpu_run_optimizer_or_advance_rng(TkmRuntime *rt, int run_opt, int accum_steps, int allow_lr_sched);
extern "C" TkmRuntime *tkm_runtime_ignite_ex(const TkmGraph *g, const char *cuda_src, int training_enabled, int strict_ieee);
void *tkm_gpu_resolve_arg_ptr(TkmRuntime *rt, const TkmKernelArg *a);
void tkm_gpu_free_kv_cache(TkmRuntime *rt);
void tkm_gpu_free_paged_kv(TkmRuntime *rt);
void tkm_gpu_launch_sub_plasma_sig(TkmRuntime *rt, const TkmGraph *sub_g, uint8_t *sub_arena,
                                  CUfunction fn, const TkmKernelSig *sig);
void tkm_gpu_record_decode_step_stream(TkmRuntime *rt);

/* Shared device kernel prototypes */
__global__ void k_w4a16_init_default(uint32_t * __restrict__ q4,
                                     __half * __restrict__ scales,
                                     uint8_t * __restrict__ zeros,
                                     int K, int N, int group_size, float init_scale);
__global__ __launch_bounds__(256, 4)
void k_w4a16_gemv_hw_fwd_h(const __half * __restrict__ X,
                           const uint32_t * __restrict__ W_q4,
                           const __half * __restrict__ scales,
                           const uint8_t * __restrict__ zeros,
                           __half * __restrict__ Y,
                           const int32_t * __restrict__ d_active_rows,
                           int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w4a16_gemv_qw_fwd_h(const __half * __restrict__ X,
                           const uint32_t * __restrict__ W_q4,
                           const __half * __restrict__ scales,
                           const uint8_t * __restrict__ zeros,
                           __half * __restrict__ Y,
                           const int32_t * __restrict__ d_active_rows,
                           int K, int N_out, int group_size);
__global__ __launch_bounds__(128, 8)
void k_w4a16_gemv_w128_fwd_h(const __half * __restrict__ X,
                                const uint32_t * __restrict__ W_q4,
                                const __half * __restrict__ scales,
                                const uint8_t * __restrict__ zeros,
                                __half * __restrict__ Y,
                                const int32_t * __restrict__ d_active_rows,
                                int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w4a16_gemv_fwd_h(const __half * __restrict__ X,
                        const uint32_t * __restrict__ W_q4,
                        const __half * __restrict__ scales,
                        const uint8_t * __restrict__ zeros,
                        __half * __restrict__ Y,
                        int rows, int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w4a16_multirow_gemv_fwd_h(const __half * __restrict__ X,
                                 const uint32_t * __restrict__ W_q4,
                                 const __half * __restrict__ scales,
                                 const uint8_t * __restrict__ zeros,
                                 __half * __restrict__ Y,
                                 const int32_t * __restrict__ d_active_rows,
                                 int rows, int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w4a16_dequant_to_f16(const uint32_t * __restrict__ W_q4,
                            const __half * __restrict__ scales,
                            const uint8_t * __restrict__ zeros,
                            __half * __restrict__ W_out,
                            int K, int N_out, int group_size);
__global__ __launch_bounds__(128, 4)
void k_w4a16_wmma_gemm_fwd_h(const __half * __restrict__ X,
                             const uint32_t * __restrict__ W_q4,
                             const __half * __restrict__ scales,
                             const uint8_t * __restrict__ zeros,
                             __half * __restrict__ Y,
                             int M, int K, int N_out, int group_size);
__global__ void k_w8a16_init_default(int8_t * __restrict__ q8,
                                     __half * __restrict__ scales,
                                     int K, int N, int group_size, float init_scale);
__global__ __launch_bounds__(256, 4)
void k_w8a16_gemv_hw_fwd_h(const __half * __restrict__ X,
                           const int8_t * __restrict__ W_q8,
                           const __half * __restrict__ scales,
                           __half * __restrict__ Y,
                           const int32_t * __restrict__ d_active_rows,
                           int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w8a16_gemv_fwd_h(const __half * __restrict__ X,
                        const int8_t * __restrict__ W_q8,
                        const __half * __restrict__ scales,
                        __half * __restrict__ Y,
                        int rows, int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w8a16_multirow_gemv_fwd_h(const __half * __restrict__ X,
                                 const int8_t * __restrict__ W_q8,
                                 const __half * __restrict__ scales,
                                 __half * __restrict__ Y,
                                 const int32_t * __restrict__ d_active_rows,
                                 int rows, int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_w8a16_dequant_to_f16(const int8_t * __restrict__ W_q8,
                            const __half * __restrict__ scales,
                            __half * __restrict__ W_out,
                            int K, int N_out, int group_size);
__global__ __launch_bounds__(256, 4)
void k_moe_router_topk_fwd(const __half * __restrict__ X,
                           const __half * __restrict__ W_router,
                           int32_t * __restrict__ out_topk_idx,
                           float * __restrict__ out_topk_w,
                           float * __restrict__ out_probs,
                           const int32_t * __restrict__ d_active_rows,
                           int max_rows, int C, int E, int K_top, int norm_topk);
__global__ __launch_bounds__(256, 4)
void k_moe_gu_silu_fwd_f16(const __half * __restrict__ X,
                           const __half * __restrict__ W_gu,
                           const int32_t * __restrict__ topk_idx,
                           __half * __restrict__ out_h,
                           float * __restrict__ out_uv,
                           const int32_t * __restrict__ d_active_rows,
                           int max_rows, int C, int D, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_gu_silu_fwd_w8(const __half * __restrict__ X,
                          const int8_t * __restrict__ W_q8,
                          const __half * __restrict__ W_sc,
                          const int32_t * __restrict__ topk_idx,
                          __half * __restrict__ out_h,
                          float * __restrict__ out_uv,
                          const int32_t * __restrict__ d_active_rows,
                          int max_rows, int C, int D, int K_top, int group_size);
__global__ __launch_bounds__(256, 4)
void k_moe_gu_silu_fwd_w4(const __half * __restrict__ X,
                          const uint32_t * __restrict__ W_q4,
                          const __half * __restrict__ W_sc,
                          const uint8_t * __restrict__ W_zp,
                          const int32_t * __restrict__ topk_idx,
                          __half * __restrict__ out_h,
                          float * __restrict__ out_uv,
                          const int32_t * __restrict__ d_active_rows,
                          int max_rows, int C, int D, int K_top, int group_size);
__global__ __launch_bounds__(256, 4)
void k_moe_down_combine_fwd_f16(const __half * __restrict__ H_in,
                                const __half * __restrict__ W_down,
                                const int32_t * __restrict__ topk_idx,
                                const float * __restrict__ topk_w,
                                __half * __restrict__ Out,
                                float * __restrict__ out_ye,
                                const int32_t * __restrict__ d_active_rows,
                                int max_rows, int C, int D, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_down_combine_fwd_w8(const __half * __restrict__ H_in,
                               const int8_t * __restrict__ W_q8,
                               const __half * __restrict__ W_sc,
                               const int32_t * __restrict__ topk_idx,
                               const float * __restrict__ topk_w,
                               __half * __restrict__ Out,
                               const int32_t * __restrict__ d_active_rows,
                               int max_rows, int C, int D, int K_top, int group_size);
__global__ __launch_bounds__(256, 4)
void k_moe_down_combine_fwd_w4(const __half * __restrict__ H_in,
                               const uint32_t * __restrict__ W_q4,
                               const __half * __restrict__ W_sc,
                               const uint8_t * __restrict__ W_zp,
                               const int32_t * __restrict__ topk_idx,
                               const float * __restrict__ topk_w,
                               __half * __restrict__ Out,
                               const int32_t * __restrict__ d_active_rows,
                               int max_rows, int C, int D, int K_top, int group_size);
__global__ __launch_bounds__(256, 4)
void k_moe_bwd_w_and_dg(const __half * __restrict__ dOut,
                        const float * __restrict__ ye,
                        const float * __restrict__ probs,
                        const int32_t * __restrict__ topk_idx,
                        const float * __restrict__ topk_w,
                        float * __restrict__ out_dw_tok,
                        float * __restrict__ out_dg,
                        int rows, int C, int E, int K_top, int norm_topk);
__global__ __launch_bounds__(256, 4)
void k_moe_bwd_duv_f16(const __half * __restrict__ dOut,
                       const __half * __restrict__ W_down,
                       const int32_t * __restrict__ topk_idx,
                       const float * __restrict__ topk_w,
                       const float * __restrict__ uv,
                       float * __restrict__ out_duv,
                       int rows, int C, int D, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dx_f16(const __half * __restrict__ W_router,
                      const __half * __restrict__ W_gu,
                      const int32_t * __restrict__ topk_idx,
                      const float * __restrict__ dg,
                      const float * __restrict__ duv,
                      __half * __restrict__ dIn,
                      int rows, int C, int D, int E, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dw_router(const __half * __restrict__ X,
                         const float * __restrict__ dg,
                         float * __restrict__ dW_router,
                         int rows, int C, int E);
__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dw_gu(const __half * __restrict__ X,
                     const int32_t * __restrict__ topk_idx,
                     const float * __restrict__ duv,
                     float * __restrict__ dW_gu,
                     int rows, int C, int D, int E, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_bwd_dw_down(const __half * __restrict__ H_in,
                       const __half * __restrict__ dOut,
                       const int32_t * __restrict__ topk_idx,
                       const float * __restrict__ topk_w,
                       float * __restrict__ dW_down,
                       int rows, int C, int D, int E, int K_top);
__global__ void k_embedding_w8_fwd_h2(const int32_t * __restrict__ token_ids,
                                      const int8_t * __restrict__ w_q8,
                                      const __half * __restrict__ scales,
                                      __half2 * __restrict__ out_h2,
                                      int rows, int C2, int vocab_size, int group_size);
__global__ void k_embedding_w4_fwd_h2(const int32_t * __restrict__ token_ids,
                                      const uint32_t * __restrict__ w_q4,
                                      const __half * __restrict__ scales,
                                      const uint8_t * __restrict__ zeros,
                                      __half2 * __restrict__ out_h2,
                                      int rows, int C2, int vocab_size, int group_size);
__global__ void k_count_valid_labels_i32(const int32_t * __restrict__ labels, int rows, int cols, int * __restrict__ out_valid);
void tkm_launch_softmax_loss_fwd_bwd(const __half *logits,
                                     const uint8_t *labels_u8,
                                     const int32_t *labels_i32,
                                     const int *d_valid_cnt,
                                     const float *d_loss_scale,
                                     __half *dlogits,
                                     float *loss_acc,
                                     int *corr_acc,
                                     int rows, int cols, int is_eval,
                                     int valid_rows, int loss_kind, float gamma,
                                     int denom_rows_arg, int is_bf16,
                                     cudaStream_t stream);
__global__ __launch_bounds__(256, 4)
void k_softmax_loss_fwd_bwd_h(const __half * __restrict__ logits,
                              const uint8_t * __restrict__ labels_u8,
                              const int32_t * __restrict__ labels_i32,
                              const int * __restrict__ d_valid_cnt,
                              const float * __restrict__ d_loss_scale,
                              __half * __restrict__ dlogits,
                              float * __restrict__ loss_acc,
                              int * __restrict__ corr_acc,
                              int rows, int cols, int is_eval,
                              int valid_rows, int loss_kind, float gamma,
                              int denom_rows_arg, int is_bf16);
__global__ __launch_bounds__(256, 4)
void k_token_logprob_and_weighted_grad_h(const __half * __restrict__ logits,
                                         const int32_t * __restrict__ labels_i32,
                                         const float * __restrict__ row_weights,
                                         const float * __restrict__ d_loss_scale,
                                         float * __restrict__ out_logprobs,
                                         __half * __restrict__ dlogits,
                                         float * __restrict__ loss_acc,
                                         int rows, int cols, int is_bf16 = 0);
__global__ void k_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, int n, int is_bf16);
__global__ void k_f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n, int is_bf16);
__global__ void k_fill_f16(__half * __restrict__ dst, int n, float val, int is_bf16);
__global__ void k_fp8_init_default(uint8_t * __restrict__ w_fp8, float * __restrict__ d_scale,
                                   float * __restrict__ d_row_scales, int K, int N,
                                   int is_e5m2, float init_scale);
__global__ __launch_bounds__(256, 4)
void k_fp8_dequant_tile(const uint8_t * __restrict__ w_fp8,
                        const float * __restrict__ d_scale,
                        const float * __restrict__ d_row_scales,
                        __half * __restrict__ out_act,
                        int K, int N, int n_start, int n_tile,
                        int is_e5m2, int is_bf16);
__global__ __launch_bounds__(256, 4)
void k_fp8_amax_reduce_act(const __half * __restrict__ in_act,
                           float * __restrict__ d_amax_out,
                           int n_elems, int is_bf16);
__global__ __launch_bounds__(256, 4)
void k_fp8_quantize_act_scaled(const __half * __restrict__ in_act,
                               uint8_t * __restrict__ out_fp8,
                               float * __restrict__ d_act_scale_pair,
                               int n_elems, int is_bf16);
__global__ __launch_bounds__(256, 4)
void k_fp8_apply_row_scales(__half * __restrict__ out_act,
                            const float * __restrict__ d_row_scales,
                            int rows, int N_out, int is_bf16);
__global__ void k_resident_gather(const __half * __restrict__ images,
                                  const uint8_t * __restrict__ labels,
                                  const uint32_t * __restrict__ order,
                                  __half * __restrict__ batch_images,
                                  uint8_t * __restrict__ batch_labels,
                                  const uint32_t * __restrict__ batch_idx,
                                  int sample_elems, int batch_size);
__global__ void k_resident_advance_lr(float * __restrict__ d_lr,
                                      uint32_t * __restrict__ batch_idx,
                                      uint32_t * __restrict__ global_step,
                                      const TkmSchedule * __restrict__ sched);
__global__ void k_perturb_f16(__half * __restrict__ ptr, int idx, float delta, int is_bf16);
__global__ __launch_bounds__(256, 4)
void k_mixpool2x2_fwd_h2(const __half2 * __restrict__ in, __half2 * __restrict__ out,
                         uint16_t * __restrict__ mask, int N, int H_out, int W_out, int C2, float ratio);
__global__ __launch_bounds__(256, 4)
void k_mixpool2x2_bwd_h2(const __half2 * __restrict__ dout, const uint16_t * __restrict__ mask,
                         __half2 * __restrict__ din, int N, int H_out, int W_out, int C2, float ratio);
__global__ __launch_bounds__(256, 4)
void k_conv1_direct_c1_to_c32_fwd_h(const __half * __restrict__ in, const __half * __restrict__ W_h,
                                    __half * __restrict__ out, int N, int H, int W_dim);
__global__ __launch_bounds__(256, 4)
void k_conv1_direct_c1_to_c32_dW_h(const __half * __restrict__ in, const __half * __restrict__ dout,
                                   float * __restrict__ dW, int N, int H, int W_dim);
__global__ __launch_bounds__(256, 4)
void k_conv1_direct_c1_to_c32_din_h(const __half * __restrict__ dout, const __half * __restrict__ W_h,
                                    __half * __restrict__ din, int N, int H, int W_dim);
__global__ __launch_bounds__(256, 4)
void k_im2col_vec4_h(const uint4 * __restrict__ in_v4, uint4 * __restrict__ col_v4,
                     int N, int H_in, int W_in, int C8,
                     int H_out, int W_out, int k_sz, int stride_hw, int pad);
__global__ __launch_bounds__(256, 4)
void k_col2im_vec4_h(const uint4 * __restrict__ col_v4, uint4 * __restrict__ din_v4,
                     int N, int H_in, int W_in, int C8,
                     int H_out, int W_out, int k_sz, int stride_hw, int pad);
struct TkmFastDiv {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

__global__ __launch_bounds__(256, 4)
void k_im2col_general_h(const __half * __restrict__ in, __half * __restrict__ col,
                        int N, int H_in, int W_in, int C_in,
                        int H_out, int W_out, int k_sz, int stride_hw, int pad);
__global__ __launch_bounds__(256, 4)
void k_im2col_general_coalesced_h(const __half * __restrict__ in, __half * __restrict__ col,
                                  int N, int H_in, int W_in, int C_in,
                                  int H_out, int W_out, int k_sz, int stride_hw, int pad,
                                  TkmFastDiv fd_Kcol, TkmFastDiv fd_Wout, TkmFastDiv fd_Hout,
                                  TkmFastDiv fd_Cin, TkmFastDiv fd_ksz, uint32_t total);
__global__ __launch_bounds__(256, 4)
void k_col2im_general_h(const __half * __restrict__ col, __half * __restrict__ din,
                        int N, int H_in, int W_in, int C_in,
                        int H_out, int W_out, int k_sz, int stride_hw, int pad);
__global__ __launch_bounds__(256, 4)
void k_pos_embed_2d_fwd_h2(const __half2 * __restrict__ in_ptr,
                           const __half * __restrict__ W_h,
                           __half2 * __restrict__ out_ptr,
                           int B, int H, int W, int G, int C2, int mode);
__global__ __launch_bounds__(256, 4)
void k_pos_embed_2d_bwd_h2(const __half2 * __restrict__ dout,
                           __half2 * __restrict__ din,
                           float * __restrict__ dW_f32,
                           int B, int H, int W, int G, int C2, int mode);
__global__ __launch_bounds__(256, 4)
void k_pixel_shuffle_fwd_h2(const __half2 * __restrict__ in_ptr,
                            __half2 * __restrict__ out_ptr,
                            int B, int H_out, int W_out, int C_in2, int r);
__global__ __launch_bounds__(256, 4)
void k_pixel_shuffle_bwd_h2(const __half2 * __restrict__ dout,
                            __half2 * __restrict__ din,
                            int B, int H_out, int W_out, int C_in2, int r);
__global__ __launch_bounds__(256, 4)
void k_scatter_multimodal_embeds_h2(const int32_t * __restrict__ slot_map,
                                    const __half2 * __restrict__ vis_embeds,
                                    __half2 * __restrict__ out_h2,
                                    int rows, int C2, int num_vis);
__global__ __launch_bounds__(256, 4)
void k_scatter_multimodal_embeds_ctrl_h2(const int32_t * __restrict__ d_ctrl,
                                         const int32_t * __restrict__ slot_map,
                                         const __half2 * __restrict__ vis_embeds,
                                         __half2 * __restrict__ out_h2,
                                         int rows, int C2);
__global__ __launch_bounds__(256, 4)
void k_gather_multimodal_grads_ctrl_h2(const int32_t * __restrict__ d_ctrl,
                                       const int32_t * __restrict__ slot_map,
                                       const __half2 * __restrict__ dout_h2,
                                       float * __restrict__ out_vis_grads_f32,
                                       int rows, int C2,
                                       const float * __restrict__ d_loss_scale);
__global__ __launch_bounds__(256, 4)
void k_kvcache_write_h(const __half * __restrict__ K_src,
                       const __half * __restrict__ V_src,
                       __half * __restrict__ K_cache,
                       __half * __restrict__ V_cache,
                       const int32_t * __restrict__ d_base_pos,
                       const int32_t * __restrict__ d_dyn_clen,
                       int B, int chunk_len, int seq_cap, int max_seq_len,
                       int KV_H, int hd, int kv_row_stride);
__global__ void k_kvcache_record_and_advance(int32_t * __restrict__ d_pos, int max_seq_len, int B,
                                             const int32_t * __restrict__ d_step_tok,
                                             int32_t * __restrict__ d_history);
__global__ void k_accum_hidden_rows_f32(const __half * __restrict__ src_h,
                                        float * __restrict__ acc_f32,
                                        int B, int seq_cap, int row_start,
                                        int row_count, int H, int is_bf16 = 0);
__global__ void k_extract_last_token_f32(const __half * __restrict__ src_h,
                                         float * __restrict__ dst_f32,
                                         int B, int seq_cap, int last_s, int C, int is_bf16 = 0);
__global__ void k_softmax_fwd_h(const __half * __restrict__ logits, __half * __restrict__ probs,
                                int rows, int cols, int is_bf16 = 0);
__global__ void k_softmax_bwd_h(const __half * __restrict__ probs, const __half * __restrict__ dprobs,
                                __half * __restrict__ dlogits, int rows, int cols, int is_bf16 = 0);
__global__ void k_u8_to_i32(const uint8_t * __restrict__ src, int32_t * __restrict__ dst, int n);
__global__ void k_f32_to_i32_clamp(const float * __restrict__ src, int32_t * __restrict__ dst, int n, int vocab);
__global__ void k_embedding_fwd_h2(const int32_t * __restrict__ token_ids,
                                   const __half2 * __restrict__ table_h2,
                                   __half2 * __restrict__ out_h2,
                                   int rows, int C2, int vocab_size);
__global__ void k_embedding_bwd_h2(const int32_t * __restrict__ token_ids,
                                   const int32_t * __restrict__ mm_ctrl,
                                   const int32_t * __restrict__ mm_slots,
                                   const __half2 * __restrict__ dout_h2,
                                   float * __restrict__ dtable_f32,
                                   int rows, int C2, int vocab_size, int is_bf16 = 0);
__host__ __device__ __forceinline__ float tkm_compute_scheduled_lr(
    float peak, uint32_t s, int lr_sched, int warmup_steps, int total_steps, float min_lr_ratio) {
    if (lr_sched == TKM_LR_NONE) return peak;
    float ratio = fminf(fmaxf(min_lr_ratio, 0.0f), 1.0f);
    float min_lr = peak * ratio;
    int ws = (warmup_steps > 0) ? warmup_steps : 0;
    int ts = (total_steps > 0) ? total_steps : 0;
    if (ws > 0 && (int)s < ws) {
        return peak * ((float)(s + 1u) / (float)ws);
    } else if (lr_sched == TKM_LR_COSINE && ts > ws) {
        int dec_steps = ts - ws;
        float prog = fminf((float)((int)(s + 1u) - ws) / (float)dec_steps, 1.0f);
        return min_lr + 0.5f * (peak - min_lr) * (1.0f + cosf(3.14159265358979323846f * prog));
    } else if (lr_sched == TKM_LR_LINEAR && ts > ws) {
        int dec_steps = ts - ws;
        float prog = fminf((float)((int)(s + 1u) - ws) / (float)dec_steps, 1.0f);
        return peak + (min_lr - peak) * prog;
    }
    return peak;
}

__global__ void k_opt_begin_step(TkmOptState * __restrict__ st);
__global__ void k_advance_rng_seed(uint32_t * __restrict__ d_seed);
__global__ __launch_bounds__(256, 4)
void k_opt_reduce_grad_norm(const SgdTensorList * __restrict__ sgd, TkmOptState * __restrict__ st);
__global__ void k_opt_finalize_scale(TkmOptState * __restrict__ st,
                                     float grad_clip, int dynamic_scale, int accum_steps,
                                     const float * __restrict__ d_base_lr,
                                     float * __restrict__ d_lr,
                                     int lr_sched, int warmup_steps, int total_steps, float min_lr_ratio);
__global__ __launch_bounds__(256, 4)
void k_tkm_multi_tensor_sgd(const SgdTensorList * __restrict__ sgd,
                            const TkmOptState * __restrict__ st,
                            const float * __restrict__ d_lr, float momentum, float wd, uint32_t * __restrict__ d_seed,
                            int is_bf16 = 0);
__global__ __launch_bounds__(256, 4)
void k_tkm_multi_tensor_adamw(const SgdTensorList * __restrict__ sgd,
                              const TkmOptState * __restrict__ st,
                              const float * __restrict__ d_lr,
                              float beta1, float beta2, float eps, float wd,
                              uint32_t * __restrict__ d_seed,
                              int is_bf16 = 0);
__global__ __launch_bounds__(256, 4)
void k_im2col_1d_h(const __half * __restrict__ src,
                   __half * __restrict__ col,
                   int B, int W_in, int C_in, int W_out, int kw, int st, int pad_l);
__global__ __launch_bounds__(256, 4)
void k_col2im_1d_h(const __half * __restrict__ dcol,
                   __half * __restrict__ din,
                   int B, int W_in, int C_in, int W_out, int kw, int st, int pad_l);
__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_fwd_h(const __half * __restrict__ X,
                            const __half * __restrict__ W,
                            __half * __restrict__ Y,
                            int B, int W_in, int C_in, int W_out, int C_out,
                            int kw, int st, int pad_l, int groups);
__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_bwd_dx_h(const __half * __restrict__ dY,
                               const __half * __restrict__ W,
                               __half * __restrict__ dX,
                               int B, int W_in, int C_in, int W_out, int C_out,
                               int kw, int st, int pad_l, int groups);
__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_bwd_dw_h(const __half * __restrict__ X,
                               const __half * __restrict__ dY,
                               float * __restrict__ dW,
                               int B, int W_in, int C_in, int W_out, int C_out,
                               int kw, int st, int pad_l, int groups, int accum);
__global__ __launch_bounds__(128, 4)
void k_conv1d_grouped_bwd_dw_cta_h(const __half * __restrict__ X,
                                   const __half * __restrict__ dY,
                                   float * __restrict__ dW,
                                   int B, int W_in, int C_in, int W_out, int C_out,
                                   int kw, int st, int pad_l, int groups, int accum);
__global__ __launch_bounds__(256, 4)
void k_conv1d_grouped_bwd_dw_2d_h(const __half * __restrict__ X,
                                  const __half * __restrict__ dY,
                                  float * __restrict__ dW,
                                  int B, int W_in, int C_in, int W_out, int C_out,
                                  int kw, int st, int pad_l, int groups, int accum);
__global__ __launch_bounds__(256, 4)
void k_conv1d_causal_state_fwd_h(const __half * __restrict__ X,
                                 const __half * __restrict__ W,
                                 __half * __restrict__ state_buf,
                                 const int32_t * __restrict__ d_seq_slots,
                                 const int32_t * __restrict__ d_active_len,
                                 __half * __restrict__ Y,
                                 int B_active, int T_run, int T_cap, int C_in, int C_out,
                                 int kw, int groups, int update_state);
__global__ __launch_bounds__(256, 4)
void k_conv1d_causal_state_commit_h(const __half * __restrict__ X,
                                    __half * __restrict__ state_buf,
                                    const int32_t * __restrict__ d_seq_slots,
                                    const int32_t * __restrict__ d_emitted_len,
                                    int B_active, int T_run, int T_cap, int C_in, int hist_len);
__global__ __launch_bounds__(256, 4)
void k_add_bias_row_h(__half * __restrict__ Y,
                      const float * __restrict__ bias,
                      const int32_t * __restrict__ d_active_rows,
                      int max_rows, int N, int is_bf16 = 0);
__global__ __launch_bounds__(256, 4)
void k_reduce_bias_bwd_h(const __half * __restrict__ dY,
                         float * __restrict__ dbias,
                         int rows, int N, int accum, int is_bf16 = 0);
__global__ __launch_bounds__(256, 4)
void k_cross_attn_fwd_h(const __half * __restrict__ Q,
                        const __half * __restrict__ K_enc,
                        const __half * __restrict__ V_enc,
                        __half * __restrict__ Out,
                        float * __restrict__ lse_out,
                        const int32_t * __restrict__ d_active_q_rows,
                        const int32_t * __restrict__ d_kv_len,
                        int B, int q_len_cap, int kv_len_fallback,
                        int q_heads, int kv_heads, int hd, float scale, int is_bf16 = 0);
__global__ __launch_bounds__(256, 4)
void k_cross_attn_bwd_dq_h(const __half * __restrict__ Q,
                           const __half * __restrict__ K_enc,
                           const __half * __restrict__ V_enc,
                           const __half * __restrict__ Out,
                           const __half * __restrict__ dOut,
                           const float * __restrict__ lse,
                           __half * __restrict__ dQ,
                           int B, int q_len, int kv_len,
                           int q_heads, int kv_heads, int hd, float scale);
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
                            int q_heads, int kv_heads, int hd, float scale);
__global__ __launch_bounds__(256, 4)
void k_gdn_commit_spec_state(float * __restrict__ state_dst,
                             const float * __restrict__ spec_states,
                             const int32_t * __restrict__ d_spec_out_i32,
                             int B, int H, int D, int max_m);
__global__ __launch_bounds__(256, 4)
void k_moe_group_hist(const int32_t * __restrict__ topk_idx,
                      int32_t * __restrict__ grp_cnt,
                      int total_rk, int E);
__global__ __launch_bounds__(256, 1)
void k_moe_group_scan(int32_t * __restrict__ grp_cnt,
                      int32_t * __restrict__ grp_off,
                      int E);
__global__ __launch_bounds__(256, 4)
void k_moe_group_gather_x(const __half * __restrict__ X,
                          const int32_t * __restrict__ topk_idx,
                          const int32_t * __restrict__ grp_off,
                          int32_t * __restrict__ grp_cnt,
                          int32_t * __restrict__ grp_rk,
                          int32_t * __restrict__ rk_to_pos,
                          __half * __restrict__ grp_x,
                          int rows, int C, int K_top, int E);
__global__ __launch_bounds__(256, 4)
void k_moe_grouped_swiglu_h(const __half * __restrict__ grp_gu,
                            const int32_t * __restrict__ grp_rk,
                            __half * __restrict__ grp_h,
                            __half * __restrict__ ungrp_h,
                            float * __restrict__ ungrp_uv,
                            int total_rk, int D);
__global__ __launch_bounds__(256, 4)
void k_moe_grouped_combine_h(const __half * __restrict__ grp_y,
                             const int32_t * __restrict__ rk_to_pos,
                             const float * __restrict__ topk_w,
                             __half * __restrict__ Out,
                             float * __restrict__ out_ye,
                             int rows, int C, int K_top);
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_wmma_ab_nn_f16(const __half * __restrict__ A_grp,
                                  const __half * __restrict__ B_all,
                                  const int32_t * __restrict__ grp_off,
                                  __half * __restrict__ C_grp,
                                  int E, int N, int K);
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_wmma_ab_nt_f16(const __half * __restrict__ A_grp,
                                  const __half * __restrict__ B_all,
                                  const int32_t * __restrict__ grp_off,
                                  __half * __restrict__ C_grp,
                                  int E, int N, int K);
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_wmma_atb_f32(const __half * __restrict__ A_grp,
                                const __half * __restrict__ B_grp,
                                const int32_t * __restrict__ grp_off,
                                float * __restrict__ dW_all,
                                int M, int N);
__global__ __launch_bounds__(256, 4)
void k_moe_group_gather_dout_w_h(const __half * __restrict__ dOut,
                                 const int32_t * __restrict__ grp_rk,
                                 const float * __restrict__ topk_w,
                                 __half * __restrict__ grp_dout_w,
                                 int total_rk, int C, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_grouped_swiglu_bwd_h(const __half * __restrict__ grp_dh,
                                const int32_t * __restrict__ grp_rk,
                                const float * __restrict__ ungrp_uv,
                                __half * __restrict__ grp_duv,
                                int total_rk, int D);
__global__ __launch_bounds__(256, 4)
void k_moe_grouped_scatter_dx_h(const __half * __restrict__ grp_dx,
                                const int32_t * __restrict__ rk_to_pos,
                                const __half * __restrict__ W_router,
                                const float * __restrict__ dg,
                                __half * __restrict__ dIn,
                                int rows, int C, int E, int K_top);
__global__ __launch_bounds__(256, 4)
void k_moe_shared_gate_fwd_h(const __half * __restrict__ X,
                             const __half * __restrict__ w_sh_gate,
                             float * __restrict__ out_gprob,
                             const int32_t * __restrict__ d_active_rows,
                             int max_rows, int C);
__global__ __launch_bounds__(256, 4)
void k_moe_shared_swiglu_fwd_h(const __half * __restrict__ sh_gu,
                               __half * __restrict__ sh_h,
                               float * __restrict__ sh_uv,
                               const int32_t * __restrict__ d_active_rows,
                               int max_rows, int S);
__global__ __launch_bounds__(256, 4)
void k_moe_shared_accum_fwd_h(const __half * __restrict__ sh_y,
                              const float * __restrict__ gprob,
                              __half * __restrict__ Out,
                              float * __restrict__ out_sh_ys,
                              const int32_t * __restrict__ d_active_rows,
                              int max_rows, int C, int has_gate);
__global__ __launch_bounds__(256, 4)
void k_moe_shared_gate_bwd_h(const __half * __restrict__ X,
                             const __half * __restrict__ dOut,
                             const float * __restrict__ sh_ys,
                             const float * __restrict__ gprob,
                             const __half * __restrict__ w_sh_gate,
                             __half * __restrict__ d_sh_y,
                             __half * __restrict__ dIn,
                             float * __restrict__ dw_sh_gate,
                             int rows, int C);
__global__ __launch_bounds__(256, 4)
void k_moe_shared_swiglu_bwd_h(const __half * __restrict__ d_sh_h,
                               const float * __restrict__ sh_uv,
                               __half * __restrict__ d_sh_gu,
                               int rows, int S);
__global__ __launch_bounds__(256, 4)
void k_moe_lora_add_uv_recompute_h(const __half * __restrict__ XA,
                                   const __half * __restrict__ B0,
                                   const float * __restrict__ d_lora_scale,
                                   const int32_t * __restrict__ topk_idx,
                                   float * __restrict__ uv_inout,
                                   __half * __restrict__ h_out,
                                   const int32_t * __restrict__ d_active_rows,
                                   int max_rows, int E, int D, int K_top, int r_lora);
__global__ __launch_bounds__(256, 4)
void k_moe_lora_down_proj_a_h(const __half * __restrict__ H_in,
                              const __half * __restrict__ A1,
                              const int32_t * __restrict__ topk_idx,
                              const float * __restrict__ topk_w,
                              __half * __restrict__ HA_out,
                              const int32_t * __restrict__ d_active_rows,
                              int max_rows, int E, int D, int K_top, int r_lora);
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
                         int rows, int C, int D, int K_top, int quant_type, int gs, int r_lora);
__global__ __launch_bounds__(256, 4)
void k_moe_lora_down_da1(const __half * __restrict__ H_in,
                         const __half * __restrict__ dHA,
                         const int32_t * __restrict__ topk_idx,
                         const float * __restrict__ topk_w,
                         float * __restrict__ dA1,
                         int rows, int E, int D, int K_top, int r_lora, int accum);
__global__ __launch_bounds__(256, 4)
void k_moe_lora_gu_db0_dxa(const __half * __restrict__ XA,
                           const __half * __restrict__ B0,
                           const float * __restrict__ d_lora_scale,
                           const int32_t * __restrict__ topk_idx,
                           const float * __restrict__ duv,
                           float * __restrict__ dB0,
                           __half * __restrict__ dXA,
                           int rows, int E, int D, int K_top, int r_lora);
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
                        int rows, int C, int D, int E, int K_top, int quant_type, int gs);
__global__ __launch_bounds__(256, 4)
void k_moe_staged_gu_silu_f16(const __half * __restrict__ X,
                              const __half * __restrict__ stage_gu,
                              const int32_t * __restrict__ topk_idx,
                              __half * __restrict__ out_h,
                              int rows, int C, int D, int K_top, int target_e);
__global__ __launch_bounds__(256, 4)
void k_moe_staged_down_accum_f16(const __half * __restrict__ H_in,
                                 const __half * __restrict__ stage_dn,
                                 const int32_t * __restrict__ topk_idx,
                                 const float * __restrict__ topk_w,
                                 __half * __restrict__ Out,
                                 int rows, int C, int D, int K_top, int target_e);
__global__ __launch_bounds__(256, 4)
void k_moe_staged_gu_silu_quant(const __half * __restrict__ X,
                                const uint32_t * __restrict__ gu_q4,
                                const int8_t * __restrict__ gu_q8,
                                const __half * __restrict__ gu_sc,
                                const uint8_t * __restrict__ gu_zp,
                                const int32_t * __restrict__ topk_idx,
                                __half * __restrict__ out_h,
                                int rows, int C, int D, int K_top, int quant_type, int gs, int target_e);
__global__ __launch_bounds__(256, 4)
void k_moe_staged_down_accum_quant(const __half * __restrict__ H_in,
                                   const uint32_t * __restrict__ dn_q4,
                                   const int8_t * __restrict__ dn_q8,
                                   const __half * __restrict__ dn_sc,
                                   const uint8_t * __restrict__ dn_zp,
                                   const int32_t * __restrict__ topk_idx,
                                   const float * __restrict__ topk_w,
                                   __half * __restrict__ Out,
                                   int rows, int C, int D, int K_top, int quant_type, int gs, int target_e);
__global__ __launch_bounds__(256, 4)
void k_v12_time_embed_fwd_h(const float * __restrict__ d_timesteps,
                            __half * __restrict__ out,
                            int B, int dim, float max_period, int flip_sin_to_cos);
__global__ __launch_bounds__(256, 4)
void k_v12_cond_input_fwd_h(const __half * __restrict__ d_cond_h,
                            __half * __restrict__ out,
                            int B, int dim, int cond_cap_dim, int cond_active);
__global__ __launch_bounds__(256, 4)
void k_v12_cond_input_bwd_h(const __half * __restrict__ dout,
                            float * __restrict__ d_cond_grad_f32,
                            const float * __restrict__ d_loss_scale,
                            int B, int dim, int cond_cap_dim);
__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_fwd_h(const __half * __restrict__ x,
                           const float * __restrict__ gamma,
                           const float * __restrict__ beta,
                           __half * __restrict__ y,
                           float * __restrict__ save_stats,
                           int B, int S, int C, int G, float eps);
__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_bwd_dx_h(const __half * __restrict__ x,
                              const __half * __restrict__ dy,
                              const float * __restrict__ gamma,
                              const float * __restrict__ save_stats,
                              __half * __restrict__ dx,
                              int B, int S, int C, int G);
__global__ __launch_bounds__(256, 4)
void k_v12_groupnorm_bwd_params_h(const __half * __restrict__ x,
                                  const __half * __restrict__ dy,
                                  const float * __restrict__ save_stats,
                                  float * __restrict__ dgamma,
                                  float * __restrict__ dbeta,
                                  int B, int S, int C, int G);
template <int MAX_K>
__global__ __launch_bounds__(256, (MAX_K >= 16) ? 2 : 4)
void k_v12_adaln_fwd_warp_h(const __half * __restrict__ x,
                            const __half * __restrict__ mod,
                            __half * __restrict__ y,
                            float * __restrict__ save_stats,
                            int B, int S, int C, float eps, int is_rms);
__global__ __launch_bounds__(256, 4)
void k_v12_adaln_fwd_h(const __half * __restrict__ x,
                       const __half * __restrict__ mod,
                       __half * __restrict__ y,
                       float * __restrict__ save_stats,
                       int B, int S, int C, float eps, int is_rms);
template <int MAX_K>
__global__ __launch_bounds__(256, (MAX_K >= 16) ? 2 : 4)
void k_v12_adaln_bwd_dx_warp_h(const __half * __restrict__ x,
                               const __half * __restrict__ mod,
                               const __half * __restrict__ dy,
                               const float * __restrict__ save_stats,
                               __half * __restrict__ dx,
                               int B, int S, int C, int is_rms);
__global__ __launch_bounds__(256, 4)
void k_v12_adaln_bwd_dx_h(const __half * __restrict__ x,
                          const __half * __restrict__ mod,
                          const __half * __restrict__ dy,
                          const float * __restrict__ save_stats,
                          __half * __restrict__ dx,
                          int B, int S, int C, int is_rms);
__global__ __launch_bounds__(256, 4)
void k_v12_adaln_bwd_dmod_h(const __half * __restrict__ x,
                            const __half * __restrict__ dy,
                            const float * __restrict__ save_stats,
                            __half * __restrict__ dmod,
                            int B, int S, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_fwd_h(const __half * __restrict__ a,
                           const __half * __restrict__ b_vec,
                           __half * __restrict__ out,
                           int B, int S, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_bwd_da_h(const __half * __restrict__ dout,
                              __half * __restrict__ da,
                              int total);
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_add_bwd_db_h(const __half * __restrict__ dout,
                              __half * __restrict__ db,
                              int B, int S, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_fwd_h(const __half * __restrict__ a,
                           const __half * __restrict__ b_vec,
                           __half * __restrict__ out,
                           int B, int S, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_bwd_da_h(const __half * __restrict__ dout,
                              const __half * __restrict__ b_vec,
                              __half * __restrict__ da,
                              int B, int S, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_bcast_mul_bwd_db_h(const __half * __restrict__ dout,
                              const __half * __restrict__ a,
                              __half * __restrict__ db,
                              int B, int S, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_odd_bias_fwd_h(const __half * __restrict__ in_h,
                          const float * __restrict__ bias,
                          __half * __restrict__ out_h,
                          int rows, int C);
__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_nearest_fwd_h(const __half * __restrict__ in_h,
                                    __half * __restrict__ out_h,
                                    int B, int H_in, int W_in, int C, int r);
__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_nearest_bwd_h(const __half * __restrict__ dout_h,
                                    __half * __restrict__ din_h,
                                    int B, int H_in, int W_in, int C, int r);
__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_bilinear_fwd_h(const __half * __restrict__ in_h,
                                     __half * __restrict__ out_h,
                                     int B, int H_in, int W_in, int C, int r);
__global__ __launch_bounds__(256, 4)
void k_v12_upsample2d_bilinear_bwd_h(const __half * __restrict__ dout_h,
                                     __half * __restrict__ din_h,
                                     int B, int H_in, int W_in, int C, int r);
__global__ __launch_bounds__(256, 4)
void k_v12_pixel_unshuffle_fwd_h(const __half * __restrict__ in_h,
                                 __half * __restrict__ out_h,
                                 int B, int H_in, int W_in, int C_out, int r);
__global__ __launch_bounds__(256, 4)
void k_v12_pixel_unshuffle_bwd_h(const __half * __restrict__ dout_h,
                                 __half * __restrict__ din_h,
                                 int B, int H_in, int W_in, int C_out, int r);
__global__ __launch_bounds__(256, 4)
void k_v12_concat_fwd_h(const __half * __restrict__ a,
                        const __half * __restrict__ b_in,
                        __half * __restrict__ out,
                        int rows, int C0, int C1);
__global__ __launch_bounds__(256, 4)
void k_v12_concat_bwd_h(const __half * __restrict__ dout,
                        __half * __restrict__ da,
                        __half * __restrict__ db,
                        int rows, int C0, int C1);
__global__ __launch_bounds__(256, 4)
void k_v12_mse_loss_fwd_bwd_h(const __half * __restrict__ pred,
                              const float * __restrict__ target_f32,
                              const float * __restrict__ d_loss_scale,
                              __half * __restrict__ dpred,
                              float * __restrict__ d_loss_buf,
                              int total_elems, int valid_elems, int is_eval);
__global__ __launch_bounds__(256, 4)
void k_pos_embed_1d_fwd_h2(const __half2 * __restrict__ in_ptr,
                           const __half * __restrict__ W_pos,
                           __half2 * __restrict__ out_ptr,
                           const int32_t * __restrict__ d_pos_off,
                           int B_run, int seq_cap, int max_len, int C2);
__global__ __launch_bounds__(256, 4)
void k_pos_embed_1d_bwd_h2(const __half2 * __restrict__ dout,
                           __half2 * __restrict__ din,
                           float * __restrict__ dW,
                           int B, int seq_len, int max_len, int C2);

#endif /* TKM_GPU_INTERNAL_CUH */
