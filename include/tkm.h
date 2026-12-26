// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * include/tkm.h -- Tokamak (tkm) v14.5.0 Complete JIT Engine & C API Header
 *   1. Loop Macro Expansion (`block x N: { ... }`) & Hierarchical Scope Naming
 *   2. Multi-Scheme PRNGs (Xorshift32, Wang+Xorshift32, PCG32, Philox4x32-7)
 *   3. Fused 2D Coordinate+Pixel Augmentation, Twin-Branch GLU, & 3-Way QKV+QKNorm+M-RoPE/2D-RoPE
 *   4. In-Graph AdamW, GradNorm Clip, Dynamic Loss Scaler, GradAccum, LR Scheduler & Hybrid GatedDeltaNet SSM
 *   5. Stateful Quantized KV-Cache, Block-Table Paged KV-Cache (CoW Prefix Sharing) & Continuous Batching
 *   6. Two-Phase Liveness Arena Reuse, Dynamic IR, Persistent CUBIN Cache, Multi-Shard .safetensors & .gguf I/O
 *   7. Grouped Sparse MoE (Shared Expert + LoRA + Host Offload), Conv1D, CrossGQA & Multimodal / Audio Engine
 *   8. Generative Diffusion & Rectified Flow-Matching Engine (DiT, UNet, AutoencoderKL VAE, Multi-Solver CFG)
 */
#ifndef TKM_H
#define TKM_H

#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(TKM_BUILD_DLL)
#define TKM_API __declspec(dllexport)
#elif defined(_WIN32) && defined(TKM_USE_DLL)
#define TKM_API __declspec(dllimport)
#else
#define TKM_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TKM_VERSION_MAJOR 14
#define TKM_VERSION_MINOR 5
#define TKM_VERSION_PATCH 0
#define TKM_VERSION_STR   "14.5.0"

#define TKM_MAX_NODES     4096
#define TKM_MAX_GROUPS    1024
#define TKM_MAX_BUFFERS   2048
#define TKM_MAX_CHAIN     8
#define TKM_MAX_GROUP_OPS 32
#define TKM_MAX_KARGS     48
#define TKM_MAX_TENSORS   4096
#define TKM_MAX_SPEC_DRAFT 16

typedef enum {
    RNG_DEFAULT = 0,
    RNG_XORSHIFT32,
    RNG_WANG_XORSHIFT32,
    RNG_PCG32,
    RNG_PHILOX
} TkmRngType;

typedef enum {
    OPT_SGD = 0,
    OPT_ADAMW
} TkmOptType;

typedef enum {
    TKM_DTYPE_FP16 = 0,
    TKM_DTYPE_BF16 = 1
} TkmDType;

typedef enum {
    TKM_QUANT_NONE     = 0,
    TKM_QUANT_FP16     = 0,
    TKM_QUANT_W4A16    = 1,
    TKM_QUANT_W8A16    = 2,
    TKM_QUANT_FP8_E4M3 = 3,
    TKM_QUANT_FP8_E5M2 = 4
} TkmQuantType;

typedef enum {
    TKM_KV_FP16 = 0,
    TKM_KV_INT8 = 1,
    TKM_KV_INT4 = 2
} TkmKvQuantType;

typedef enum {
    TKM_LR_NONE            = 0,
    TKM_LR_COSINE          = 1,
    TKM_LR_LINEAR          = 2,
    TKM_LR_CONSTANT_WARMUP = 3
} TkmLrSchedType;

typedef struct {
    TkmOptType     type;
    float          momentum;            /* SGD Nesterov momentum (default 0.9f) */
    float          beta1;               /* AdamW beta1 (default 0.9f) */
    float          beta2;               /* AdamW beta2 (default 0.999f) */
    float          eps;                 /* AdamW eps (default 1e-8f) */
    float          weight_decay;        /* SGD default 1e-4f; AdamW default 0.01f */
    float          grad_clip;           /* Global L2 grad norm clip (0.0f = disabled) */
    float          init_loss_scale;     /* Initial loss scale (1.0f unscaled; 1024.0f when dynamic) */
    int            dynamic_loss_scale;  /* 1 = automatic in-graph backoff & growth */
    int            grad_accum_steps;    /* Micro-batches per optimizer update (default 1) */
    TkmLrSchedType lr_sched;            /* In-VRAM LR schedule (default TKM_LR_NONE) */
    int            warmup_steps;        /* Optimizer steps for linear warmup (default 0) */
    int            total_steps;         /* Total optimizer steps for decay (default 0) */
    float          min_lr_ratio;        /* Floor ratio min_lr / peak_lr (default 0.0f) */
} TkmOptimizerCfg;

typedef enum {
    RES_NONE         = 0,
    RES_PARAM_BIAS   = (1 << 0),
    RES_PARAM_WEIGHT = (1 << 1),
    RES_PARAM_BETA   = (1 << 2),
    RES_SAVE_ISTD    = (1 << 3),
    RES_SAVE_XHAT    = (1 << 4),
    RES_SAVE_MASK    = (1 << 5),
    RES_RNG_SEED     = (1 << 6),
    RES_BRANCH_IN    = (1 << 7),
    RES_AUG_PIXEL    = (1 << 8),
    RES_AUG_COLOR    = (1 << 9)
} TkmResourceFlags;

typedef enum {
    CAT_META = 0,
    CAT_ANCHOR,
    CAT_SPATIAL,
    CAT_COORD,
    CAT_NORM,
    CAT_FLUID
} TkmOpCat;

typedef enum {
    OP_NONE = 0,
    OP_INPUT,
    /* Anchors */
    OP_CONV, OP_CONV1D, OP_FC, OP_EMBEDDING, OP_POS_EMBED_2D, OP_TIME_EMBED,
    OP_FC_TWIN_FUSED, OP_FC_QKV_FUSED,
    OP_GQA_ATTN, OP_CROSS_ATTN, OP_MOE_FFN, OP_GATED_DELTANET,
    /* Spatial */
    OP_MIXPOOL, OP_AVGPOOL, OP_FLATTEN, OP_PIXEL_SHUFFLE, OP_PIXEL_UNSHUFFLE,
    OP_UPSAMPLE2D, OP_CONCAT,
    /* Fusable 2D Coordinate & Pixel Augmentation Bricks */
    OP_BORDER_REFLECT,
    OP_RAND_SHIFT, OP_RAND_ROTATE, OP_RAND_SCALE, OP_RAND_FLIPX, OP_RAND_FLIPY,
    OP_RAND_ELASTIC, OP_RAND_NOISE, OP_RAND_CUTOUT, OP_RAND_BRIGHTNESS, OP_RAND_CONTRAST,
    OP_RAND_SATURATION, OP_RAND_HUE, OP_RAND_GRAYSCALE, OP_RAND_CHANNEL_SCALE,
    OP_RAND_SOLARIZE, OP_RAND_ERASING,
    /* Norms */
    OP_BN, OP_LN, OP_RMSNORM, OP_L2NORM, OP_QKNORM, OP_GROUPNORM, OP_ADALN,
    /* Fluid Activations & Modulations */
    OP_BIAS, OP_SILU, OP_RELU, OP_RELU2, OP_LEAKY_RELU, OP_ELU,
    OP_GELU, OP_MISH, OP_HARDSWISH, OP_HARDSIGMOID, OP_TANH, OP_SIGMOID,
    OP_SWISH_BETA, OP_SIN, OP_COSGATE, OP_SOFTCAP, OP_CLAMP,
    OP_SCALE, OP_LAYERSCALE, OP_DYT, OP_PRELU, OP_XATLU,
    OP_ROPE, OP_DROP, OP_ADD, OP_MUL,
    OP_SOFTMAX, OP_SOFTMAX_CE, OP_SOFTMAX_FOCAL, OP_SOFTMAX_MSE, OP_MSE_LOSS,
    OP_USER_FLUID,
    OP_COUNT
} TkmOpType;

typedef struct {
    TkmOpType        op;
    const char      *dsl_name;
    TkmOpCat         cat;
    uint32_t         res_flags;
    float            default_fval;
    const char      *fwd_cuda;
    const char      *bwd_cuda;
    const char      *fwd_expr;
    const char      *bwd_expr;
    const char      *bwd_w_expr;
    const char      *citation;
    /* v14.0.0: Multi-variable programmable defop & Hook metadata (zero-initialized for built-ins) */
    int              num_inputs;
    int              num_params;
    char             param_names[8][16];
    const char      *bwd_input_exprs[3];
} TkmOpSpec;

typedef enum {
    KARG_IN_MAIN = 0, KARG_OUT_MAIN, KARG_DOUT_MAIN, KARG_DIN_MAIN,
    KARG_BRANCH_IN, KARG_DBRANCH_OUT,
    KARG_BIAS, KARG_DBIAS, KARG_WEIGHT_VEC, KARG_DWEIGHT_VEC, KARG_BETA, KARG_DBETA,
    KARG_SAVE_ISTD, KARG_SAVE_XHAT, KARG_SAVE_MASK, KARG_STEP_SEED,
    KARG_POS_OFFSET, KARG_MROPE_POS
} TkmArgKind;

typedef struct {
    TkmArgKind kind;
    int        node_id;
    char       c_type[32];
    char       c_name[32];
} TkmKernelArg;

typedef struct {
    char         func_name[64];
    TkmKernelArg args[TKM_MAX_KARGS];
    int          num_args;
    int          grid_x, block_x;
} TkmKernelSig;

/* MAINTENANCE NOTE: If you add any field to TkmNode that affects PlasmaGroup CUDA codegen,
 * you MUST also update tkm_nodes_struct_equal() in src/tkm_core.c (kernel deduplication). */
typedef struct {
    int        id;
    int        spec_id;
    char       tag[32];
    char       scope_name[128];
    char       tie_target[128];
    TkmOpType  op;
    TkmOpCat   cat;
    int        dead;

    int        in0, in1, in2;
    int        users;
    int        plasma_grp;

    int        c_out, k, s, p;
    int        vocab_size;
    int        tie_nid;
    int        no_bias;
    int        is_token_input;
    int        q_c, k_c, v_c;
    int        q_heads, kv_heads, head_dim;
    int        has_qknorm, has_rope, causal;
    int        qkv_prep_nid;
    int        orig_fc_ids[3];
    int        orig_bias_ids[3];
    float      fval;
    float      fval2;
    float      rope_theta, rope_scale, rope_low_freq_factor, rope_high_freq_factor;
    float      rope_original_context_length;
    TkmRngType rng_type;

    TkmQuantType quant_type;
    int        quant_explicit;
    int        quant_group_size;
    int        lora_r;
    int        lora_explicit;
    float      lora_alpha;
    float      attn_softcap;
    int        sliding_window;
    int        chunk_rows;
    int        chunk_explicit;
    int        pos2d_mode;
    int        mrope_sections[3];
    int        moe_experts;
    int        moe_top_k;
    int        moe_interm;
    int        moe_norm_topk;
    int        moe_shared_interm;
    int        moe_shared_gate;
    int        moe_host_offload;
    int        conv_groups;
    int        pad_r, pad_b;
    int        ctx_dim;
    int        rope_2d;
    int        window_2d;
    int        norm_groups;
    int        upsample_mode;
    int        time_flip_sin_to_cos;
    int        is_ext_cond;
    int        adaln_rms;
    int        fval_explicit;
    /* v14.0.0: Programmable Attention & SSM Hook spec IDs (TKM_HOOK_NONE = default built-in) */
    int        attn_score_spec_id;
    int        attn_mask_spec_id;
    int        attn_norm_spec_id;
    int        ssm_decay_spec_id;
    int        ssm_beta_spec_id;
    int        ssm_state_spec_id;
    /* v14.2.0: cuBLASLt Epilogue Fusion (0=NONE, 1=BIAS, 2=RELU_BIAS, 3=GELU_BIAS) */
    int        cublaslt_epilogue;
    int        fused_bias_nid;

    int        left_nodes[TKM_MAX_CHAIN];
    int        left_len;
    int        right_nodes[TKM_MAX_CHAIN];
    int        right_len;

    int        H, W, C;
    int        out_buf_id;
    int        live_birth, live_death;
    int        ckpt_id;
    int        ckpt_recompute;
    int        recomp_birth, recomp_death;
    size_t     out_offset, grad_offset, out_bytes;
} TkmNode;

typedef struct {
    int          id;
    int          anchor_id;
    int          node_ids[TKM_MAX_GROUP_OPS];
    int          count;
    int          has_norm;
    int          is_twin_epilogue;
    int          is_coord_group;
    int          is_qkv_prep;
    int          use_reflect_border;
    int          out_node_id;
    int          H, W, C;
    int          dup_of_group;       /* -1 if canonical; >= 0 index of canonical group sharing kernel */
    int          is_vec4_pointwise;  /* 1 if eligible for 128-bit uint4 (8x FP16/BF16) vectorization */
    TkmKernelSig fwd_sig;
    TkmKernelSig bwd_sig;
} PlasmaGroup;

#define TKM_GRAPH_INIT_MAGIC 0x544B4752u
#define TKM_HOOK_NONE        (-1000000)
#define TKM_HAS_HOOK(sid)    ((sid) != TKM_HOOK_NONE)

#define TKM_EPILOGUE_NONE      0
#define TKM_EPILOGUE_BIAS      1
#define TKM_EPILOGUE_RELU_BIAS 2
#define TKM_EPILOGUE_GELU_BIAS 3

typedef struct TkmGraph {
    uint32_t         init_magic;
    TkmNode         *nodes;
    int              num_nodes;
    int              nodes_cap;
    PlasmaGroup     *groups;
    int              num_groups;
    int              groups_cap;
    TkmOpSpec       *custom_ops;       /* Graph-scoped static defop specs (owned by TkmGraph) */
    int              num_custom_ops;
    int              custom_ops_cap;
    int              uses_global_custom_ops; /* 1 if this graph references process-wide custom ops */
    int              batch_size;
    TkmRngType       default_rng;
    TkmOptimizerCfg  opt;
    TkmQuantType     default_quant;
    TkmKvQuantType   default_kv_quant;
    TkmDType         compute_dtype;
    int              default_quant_group;
    int              default_lora_r;
    float            default_lora_alpha;
    int              freeze_base;
    int              default_checkpoint;
    int              num_ckpt_blocks;
    size_t           total_arena_bytes;
    size_t           grad_arena_bytes;
    size_t           naive_arena_bytes;
    int              memory_planned;     /* 0=unplanned, 1=inference, 2=training */
} TkmGraph;

typedef struct {
    const char *name;
    int  (*match)(const TkmGraph *g, int node_id);
    void (*apply)(TkmGraph *g, int node_id);
} TkmFusionRule;

const TkmOpSpec     *tkm_find_spec_by_op(TkmOpType op);
const TkmOpSpec     *tkm_find_spec_by_name(const char *dsl_name);
const TkmOpSpec     *tkm_find_spec_by_index(int index);
const TkmOpSpec     *tkm_find_spec_by_node(const TkmNode *node);
const TkmOpSpec     *tkm_find_spec_for_node(const TkmGraph *g, const TkmNode *node);
const TkmOpSpec     *tkm_find_spec_by_id(const TkmGraph *g, int spec_id);
const TkmOpSpec     *tkm_find_spec_in_graph(const TkmGraph *g, const char *dsl_name, int *out_spec_id);
int                  tkm_get_spec_index(const TkmOpSpec *spec);
int                  tkm_get_spec_count(void);
/* Global custom op registration (single-threaded, call before graph build/compile;
 * static cap TKM_MAX_CUSTOM_OPS=128; rejects conflicting redefinition to prevent UAF). */
TKM_API int          tkm_register_formula_op(const char *dsl_name,
                                             const char *fwd_expr,
                                             const char *bwd_expr,
                                             const char *bwd_w_expr,
                                             int         has_weight,
                                             float       default_fval,
                                             const char *citation);
TKM_API void         tkm_reset_custom_ops(void);
int                  tkm_is_global_custom_spec_id(int spec_id);
void                 tkm_custom_ops_retain(void);
void                 tkm_custom_ops_release(void);
int                  tkm_custom_ops_active_owners(void);
TKM_API int          tkm_graph_register_formula_op(TkmGraph   *g,
                                                   const char *dsl_name,
                                                   const char *fwd_expr,
                                                   const char *bwd_expr,
                                                   const char *bwd_w_expr,
                                                   int         has_weight,
                                                   float       default_fval,
                                                   const char *citation);
/* v14.0.0: Multi-variable programmable defop / Hook registration (graph-scoped & global) */
TKM_API int          tkm_graph_register_multivar_op(TkmGraph          *g,
                                                    const char        *dsl_name,
                                                    const char *const *param_names,
                                                    int                num_params,
                                                    const char        *fwd_expr,
                                                    int                has_weight,
                                                    float              default_fval,
                                                    const char        *citation);
TKM_API int          tkm_register_multivar_op(const char        *dsl_name,
                                              const char *const *param_names,
                                              int                num_params,
                                              const char        *fwd_expr,
                                              int                has_weight,
                                              float              default_fval,
                                              const char        *citation);
int                  tkm_eval_math_expr(const char *expr, float x, float fval, float *out_value);
int                  tkm_eval_math_expr_w(const char *expr, float x, float w, float fval, float *out_value);
int                  tkm_eval_math_expr_w_f64(const char *expr, double x, double w, double fval, double *out_value);
const TkmFusionRule *tkm_get_fusion_rules(int *out_count);
const char          *tkm_rng_name(TkmRngType r);
const char          *tkm_rng_struct_name(TkmRngType r);
TkmRngType           tkm_parse_rng_name(const char *s);

TKM_API int   tkm_verify_registry(void);
TKM_API void  tkm_graph_init(TkmGraph *g);
TKM_API void  tkm_graph_free(TkmGraph *g);
TKM_API int   tkm_graph_clone(TkmGraph *dst, const TkmGraph *src);
TKM_API int   tkm_graph_alloc_node(TkmGraph *g);
TKM_API int   tkm_graph_alloc_group(TkmGraph *g);
TKM_API void  tkm_parse_dsl(TkmGraph *g, const char *dsl_text, int batch_size);
TKM_API int   tkm_parse_dsl_safe(TkmGraph *g, const char *dsl_text, int batch_size,
                                 char *err_buf, size_t err_cap);
TKM_API void  tkm_graph_set_dtype(TkmGraph *g, TkmDType dtype);
TKM_API TkmDType tkm_graph_get_dtype(const TkmGraph *g);
TKM_API void  tkm_graph_set_checkpointing(TkmGraph *g, int enabled);
TKM_API int   tkm_graph_mark_checkpoint_range(TkmGraph *g, int start_nid, int end_nid);
TKM_API void  tkm_infer_shapes(TkmGraph *g);
TKM_API void  tkm_optimize_and_bind(TkmGraph *g);
TKM_API int   tkm_optimize_and_bind_safe(TkmGraph *g, char *err_buf, size_t err_cap);
TKM_API void  tkm_optimize_and_bind_ex(TkmGraph *g, int enable_peephole, int enable_vertical_fusion);
TKM_API void  tkm_plan_memory(TkmGraph *g);
TKM_API void  tkm_plan_memory_ex(TkmGraph *g, int training_enabled);
TKM_API void  tkm_dump_summary(const TkmGraph *g, FILE *out);
TKM_API char *tkm_graph_export_arena_json(const TkmGraph *g, int train_mode);
TKM_API char *tkm_codegen_cuda_string(const TkmGraph *g);
TKM_API char *tkm_codegen_cuda_string_ex(const TkmGraph *g, int include_backward);
TKM_API void  tkm_free_string(char *s);

/* =========================================================================
   Public High-Level Engine C API (For External C / C++ / Python / Rust Callers)
   ========================================================================= */
typedef struct TkmRuntime TkmRuntime;
typedef struct TkmDataset TkmDataset;

typedef int (*TkmDatasetNext)(void *user, float *h_input, uint8_t *h_labels,
                              size_t capacity, size_t *out_count);

TKM_API TkmRuntime *tkm_runtime_ignite(const TkmGraph *g, const char *cuda_src);
TKM_API TkmRuntime *tkm_runtime_ignite_inference(const TkmGraph *g, const char *cuda_src);
TKM_API TkmRuntime *tkm_load_file(const char *tkm_path, int batch_size);
TKM_API TkmRuntime *tkm_load_string(const char *dsl_text, int batch_size);
TKM_API TkmRuntime *tkm_load_buffer(const char *dsl_data, size_t dsl_size, int batch_size);
TKM_API TkmRuntime *tkm_load_file_inference(const char *tkm_path, int batch_size);
TKM_API TkmRuntime *tkm_load_string_inference(const char *dsl_text, int batch_size);
TKM_API TkmRuntime *tkm_load_buffer_inference(const char *dsl_data, size_t dsl_size, int batch_size);

/* Standard NHWC float + uint8_t classification APIs (100% v5.x compatible) */
TKM_API float       tkm_runtime_step(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, float lr);
TKM_API int         tkm_runtime_eval(TkmRuntime *rt, const float *h_input, const uint8_t *h_labels, int count);
TKM_API size_t      tkm_runtime_forward(TkmRuntime *rt, const float *h_input, float *h_output, size_t output_capacity);

/* Token-ID & Large-Vocabulary (> 256 classes, ignore_index < 0) APIs */
TKM_API float       tkm_runtime_step_i32(TkmRuntime *rt, const float *h_input, const int32_t *h_labels, float lr);
TKM_API float       tkm_runtime_step_tokens(TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels, float lr);
TKM_API int         tkm_runtime_eval_tokens(TkmRuntime *rt, const int32_t *h_tokens, const int32_t *h_labels, int count);
TKM_API size_t      tkm_runtime_forward_tokens(TkmRuntime *rt, const int32_t *h_tokens, float *h_output, size_t output_capacity);
TKM_API float       tkm_runtime_get_loss_scale(const TkmRuntime *rt);

/* Stateful KV-Cache Autoregressive Prefill & Zero-Host-Update Decode Graph APIs */
TKM_API int         tkm_runtime_enable_kv_cache(TkmRuntime *rt, int max_seq_len);
TKM_API int         tkm_runtime_enable_kv_cache_ex(TkmRuntime *rt, int max_seq_len, TkmKvQuantType kv_quant);
TKM_API void        tkm_runtime_reset_kv_cache(TkmRuntime *rt);
TKM_API int         tkm_runtime_get_kv_cache_pos(const TkmRuntime *rt);
TKM_API size_t      tkm_runtime_prefill(TkmRuntime *rt, const float *h_input, int prompt_len,
                                        float *h_last_logits, size_t output_capacity);
TKM_API size_t      tkm_runtime_prefill_tokens(TkmRuntime *rt, const int32_t *h_tokens, int prompt_len,
                                               float *h_last_logits, size_t output_capacity);
TKM_API size_t      tkm_runtime_decode_step(TkmRuntime *rt, const float *h_step_input,
                                            float *h_logits, size_t output_capacity);
TKM_API size_t      tkm_runtime_decode_step_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                                  float *h_logits, size_t output_capacity);

/* In-Graph Zero-Logits-Copy GPU Sampling (Temperature / Top-K / Top-P / Repetition Penalty) */
typedef struct {
    float    temperature;        /* <= 0.0f selects deterministic greedy argmax */
    int      top_k;              /* <= 0 disables top-k truncation */
    float    top_p;              /* (0, 1) nucleus cutoff; >= 1.0f disables top-p */
    float    repetition_penalty; /* 1.0f disables; > 1.0f penalizes recent tokens */
    int      repeat_last_n;      /* History window for repetition_penalty (default 64, max 256) */
    uint64_t seed;               /* Base RNG seed applied on set_sample_cfg */
} TkmSampleCfg;

TKM_API TkmSampleCfg tkm_sample_cfg_default(void);
TKM_API int          tkm_runtime_set_sample_cfg(TkmRuntime *rt, const TkmSampleCfg *cfg);
TKM_API int          tkm_runtime_prefill_sample_tokens(TkmRuntime *rt, const int32_t *h_tokens,
                                                       int prompt_len, int32_t *h_next_tokens);
TKM_API int          tkm_runtime_decode_sample_token(TkmRuntime *rt, const int32_t *h_step_tokens,
                                                     int32_t *h_next_tokens);

/* v7.2.0 KV-Cache Rollback, Speculative Verification, Vocab Bitmask & Hot LoRA APIs */
TKM_API int          tkm_runtime_set_kv_cache_pos(TkmRuntime *rt, int new_pos);
TKM_API int          tkm_runtime_set_vocab_bitmask(TkmRuntime *rt, const uint32_t *h_bitmask, int vocab_size);
/* v12.3.0 Per-step grammar bitmasks for speculative verification (num_steps <= TKM_MAX_SPEC_DRAFT + 1; NULL disables). */
TKM_API int          tkm_runtime_set_spec_vocab_bitmasks(TkmRuntime *rt, const uint32_t *h_bitmasks,
                                                         int num_steps, int vocab_size);
TKM_API int          tkm_runtime_set_lora_scale(TkmRuntime *rt, float scale_multiplier);
/* v12.3.0 In-place LoRA merge: folds scale*(A@B) into base weights (FP16, W4A16, or W8A16) and zeros LoRA A/B. */
TKM_API int          tkm_runtime_merge_lora(TkmRuntime *rt);
TKM_API int          tkm_runtime_verify_speculative_tokens(
    TkmRuntime    *target_rt,
    const int32_t *h_verify_tokens,
    int            num_draft,
    int32_t       *h_accepted_tokens,
    int           *out_num_emitted);
TKM_API int          tkm_speculative_ngram_propose(
    const int32_t *history, int hist_len,
    int ngram_min, int ngram_max, int max_draft,
    int32_t *out_draft);

/* v8.0.0 Universal Multimodal VLM & 3D M-RoPE APIs */
TKM_API int          tkm_runtime_set_mrope_positions(
    TkmRuntime    *rt,
    const int32_t *h_pos_thw,
    int            seq_len);
TKM_API size_t       tkm_runtime_prefill_multimodal(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    int            prompt_len,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens,
    float         *h_last_logits,
    size_t         output_capacity);
TKM_API int          tkm_runtime_prefill_multimodal_sample(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    int            prompt_len,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens,
    int32_t       *h_next_tokens);

/* v8.0.0 Single-Base Post-Training Alignment APIs (DPO / SimPO / Online GRPO) */
typedef struct {
    float beta;             /* Inverse-temperature scale (default 0.1f for DPO, 2.0f for SimPO) */
    float simpo_gamma;      /* Target reward margin gamma for SimPO (default 0.0f) */
    int   reference_free;   /* 0 = Single-Base DPO (uses lora_scale=0 ref pass); 1 = SimPO */
    float label_smoothing;  /* Conservative DPO label smoothing in [0, 0.5) (default 0.0f) */
} TkmDpoCfg;

typedef float (*TkmRewardFn)(void          *user_ctx,
                             const int32_t *prompt_tokens, int prompt_len,
                             const int32_t *completion_tokens, int completion_len,
                             int            rollout_idx);

typedef struct {
    int          group_size;      /* Number of rollouts G per prompt (default 4, max 16) */
    int          max_new_tokens;  /* Max completion tokens per rollout (default 64) */
    float        clip_eps;        /* PPO/GRPO probability ratio clip epsilon (default 0.2f) */
    float        kl_beta;         /* Per-token KL penalty vs lora_scale=0 ref (default 0.04f) */
    int          ppo_epochs;      /* Policy update epochs per rollout group (default 1) */
    int32_t      eos_token_id;    /* Primary EOS stop token (-1 disables early stop) */
    TkmSampleCfg rollout_sample;  /* Sampling config for group rollouts (default temperature=0.8) */
} TkmGrpoCfg;

TKM_API TkmDpoCfg    tkm_dpo_cfg_default(void);
TKM_API TkmGrpoCfg   tkm_grpo_cfg_default(void);

TKM_API int          tkm_runtime_eval_logprobs_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    float         *out_seq_logprobs,
    int           *out_valid_counts,
    float         *out_token_logprobs);

TKM_API int          tkm_runtime_backward_weighted_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    const float   *h_token_weights,
    int            zero_grads_first,
    int            apply_optimizer,
    float          lr);

TKM_API float        tkm_runtime_step_dpo_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_chosen_tokens,
    const int32_t   *h_chosen_labels,
    const int32_t   *h_rejected_tokens,
    const int32_t   *h_rejected_labels,
    const TkmDpoCfg *cfg,
    float            lr,
    float           *out_reward_margin);

TKM_API float        tkm_runtime_step_grpo_tokens(
    TkmRuntime       *rt,
    const int32_t    *h_prompt_tokens,
    int               prompt_len,
    const TkmGrpoCfg *cfg,
    TkmRewardFn       reward_fn,
    void             *reward_ctx,
    float             lr,
    float            *out_mean_reward);

/* v10.0.0 Multimodal VLM Fine-Tuning (QLoRA SFT / VLM-DPO / End-to-End Encoder Grad) APIs */
TKM_API int          tkm_runtime_set_multimodal_features(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens);
TKM_API void         tkm_runtime_clear_multimodal_features(TkmRuntime *rt);
TKM_API int          tkm_runtime_get_multimodal_grads(
    TkmRuntime    *rt,
    float         *h_out_vision_grads,
    size_t         grad_capacity);
TKM_API float        tkm_runtime_step_multimodal_tokens(
    TkmRuntime    *rt,
    const int32_t *h_tokens,
    const int32_t *h_labels,
    int32_t        image_token_id,
    const float   *h_vision_embeds,
    int            num_vision_tokens,
    float          lr);
TKM_API float        tkm_runtime_step_dpo_multimodal_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_chosen_tokens,
    const int32_t   *h_chosen_labels,
    const int32_t   *h_rejected_tokens,
    const int32_t   *h_rejected_labels,
    int32_t          image_token_id,
    const float     *h_vision_embeds,
    int              num_vision_tokens,
    const TkmDpoCfg *cfg,
    float            lr,
    float           *out_reward_margin);
TKM_API int          tkm_runtime_step_with_dout(
    TkmRuntime    *rt,
    const float   *h_input,
    const float   *h_ext_dout,
    float          lr);

/* v9.0.0 Multi-Slot Prefix KV-Cache Snapshot & Hidden-State Embedding APIs */
typedef struct TkmKvSnapshot TkmKvSnapshot;

typedef enum {
    TKM_EMBED_POOL_LAST = 0, /* Final non-padding token hidden state before LM-Head */
    TKM_EMBED_POOL_MEAN = 1  /* Mean-pooled hidden states across input tokens */
} TkmEmbedPoolMode;

TKM_API TkmKvSnapshot *tkm_kv_snapshot_create(const TkmRuntime *rt, int max_tokens);
TKM_API void           tkm_kv_snapshot_free(TkmKvSnapshot *snap);
TKM_API int            tkm_kv_snapshot_num_tokens(const TkmKvSnapshot *snap);
TKM_API int            tkm_runtime_save_kv_snapshot(TkmRuntime *rt, TkmKvSnapshot *snap, int num_tokens);
TKM_API int            tkm_runtime_restore_kv_snapshot(TkmRuntime *rt, const TkmKvSnapshot *snap, int num_tokens);

TKM_API int            tkm_runtime_hidden_dim(const TkmRuntime *rt);
TKM_API int            tkm_runtime_embed_tokens(
    TkmRuntime      *rt,
    const int32_t   *h_tokens,
    int              num_tokens,
    TkmEmbedPoolMode pool_mode,
    int              l2_normalize,
    float           *h_out_embedding,
    size_t           out_capacity);

TKM_API size_t      tkm_runtime_input_elements(const TkmRuntime *rt);
TKM_API size_t      tkm_runtime_output_elements(const TkmRuntime *rt);
TKM_API size_t      tkm_runtime_weight_bytes(const TkmRuntime *rt);
TKM_API int         tkm_runtime_train_dataset(TkmRuntime *rt, TkmDatasetNext next_batch,
                                               void *user, size_t max_batches, float lr,
                                               float *out_average_loss);
TKM_API TkmDataset *tkm_dataset_create(TkmRuntime *rt,
                                       const float *h_images,
                                       const uint8_t *h_labels,
                                       size_t num_samples);
TKM_API void        tkm_dataset_free(TkmDataset *ds);
TKM_API int         tkm_dataset_is_resident(const TkmDataset *ds);
TKM_API int         tkm_runtime_train_epoch(TkmRuntime *rt,
                                            TkmDataset *ds,
                                            const uint32_t *h_order,
                                            float peak_lr,
                                            float min_lr_ratio,
                                            size_t global_step_start,
                                            size_t total_steps,
                                            size_t warmup_steps,
                                            float *out_average_loss);
TKM_API int         tkm_runtime_eval_dataset(TkmRuntime *rt, TkmDatasetNext next_batch,
                                              void *user, size_t max_batches,
                                              int *out_correct, size_t *out_samples);
TKM_API int         tkm_save_weights(TkmRuntime *rt, const char *bin_path);
TKM_API int         tkm_load_weights(TkmRuntime *rt, const char *bin_path);
TKM_API int         tkm_save_weights_buffer(TkmRuntime *rt, void *buffer, size_t capacity,
                                             size_t *out_size);
TKM_API int         tkm_load_weights_buffer(TkmRuntime *rt, const void *buffer, size_t size);

/* Zero-Dependency Pure-C .safetensors Loader & Exporter */
typedef enum {
    TKM_ST_NONE                    = 0,
    TKM_ST_TRANSPOSE_2D            = (1 << 0),
    TKM_ST_PERMUTE_ROPE_SPLIT_HALF = (1 << 1),
    TKM_ST_ADD_ONE                 = (1 << 2),
    TKM_ST_TILE_HEADS              = (1 << 3),
    TKM_ST_PERMUTE_CONV_OIHW       = (1 << 4),
    TKM_ST_SUM_TEMPORAL_PAIR       = (1 << 5),
    TKM_ST_PERMUTE_CONV1D_OIK      = (1 << 6)
} TkmSafetensorFlags;

typedef struct {
    const char *file_tensor_name;   /* Key inside .safetensors (optional "[row0:row1]" 2D slice suffix for packed projections) */
    const char *target_param_name;  /* Tokamak scope key (e.g. "layer.0.attn.q.weight") */
    uint32_t    flags;              /* Bitwise OR of TkmSafetensorFlags */
} TkmSafetensorMapEntry;

TKM_API int         tkm_save_safetensors(TkmRuntime *rt, const char *path);
/* v12.3.0 Extended .safetensors exporter: optional non-destructive LoRA merge and on-the-fly W4A16/W8A16 pre-quantization. */
TKM_API int         tkm_save_safetensors_ex(TkmRuntime *rt, const char *path,
                                            TkmQuantType export_quant, int group_size, int merge_lora);
TKM_API int         tkm_load_safetensors(TkmRuntime *rt, const char *path,
                                         const TkmSafetensorMapEntry *custom_map,
                                         size_t num_map_entries);

/* v10.0.0 Pure-C Single-File .gguf Metadata Inspector & Weight Loader/Exporter APIs */
typedef struct TkmGgufFile TkmGgufFile;
typedef struct {
    const char *arch;               /* e.g. "llama", "qwen2", "qwen3" (default "llama") */
    const char *name;               /* Optional model name */
    int         vocab_size;
    int         context_length;
    int         embedding_length;
    int         block_count;
    int         head_count;
    int         head_count_kv;
    int         feed_forward_length;
    float       rms_norm_eps;
    float       rope_freq_base;
} TkmGgufExportMeta;

TKM_API TkmGgufFile *tkm_gguf_open(const char *gguf_path);
TKM_API void         tkm_gguf_close(TkmGgufFile *gf);
TKM_API int          tkm_gguf_get_str(const TkmGgufFile *gf, const char *key, char *out_buf, size_t out_cap);
TKM_API int          tkm_gguf_get_i64(const TkmGgufFile *gf, const char *key, int64_t *out_val);
TKM_API int          tkm_gguf_get_f32(const TkmGgufFile *gf, const char *key, float *out_val);
TKM_API size_t       tkm_gguf_get_arr_len(const TkmGgufFile *gf, const char *key);
TKM_API const char  *tkm_gguf_get_arr_str(const TkmGgufFile *gf, const char *key, size_t index, size_t *out_len);
TKM_API int          tkm_gguf_get_arr_i32(const TkmGgufFile *gf, const char *key, size_t index, int32_t *out_val);
TKM_API int          tkm_gguf_get_arr_f32(const TkmGgufFile *gf, const char *key, size_t index, float *out_val);
TKM_API int          tkm_gguf_has_tensor(const TkmGgufFile *gf, const char *tensor_name);
TKM_API int          tkm_gguf_tensor_info(const TkmGgufFile *gf, const char *tensor_name,
                                          int64_t out_ne[4], int *out_ndims, int *out_ggml_type);
TKM_API int          tkm_load_gguf(TkmRuntime *rt, const char *gguf_path,
                                   const TkmSafetensorMapEntry *custom_map, size_t num_map_entries);
/* v12.3.0 Pure-C GGUF v3 Exporter (F16 / Q8_0 / Q4_0) with optional LoRA merge for standard LLMs */
TKM_API int          tkm_save_gguf(TkmRuntime *rt, const char *path,
                                   TkmQuantType export_quant, int merge_lora,
                                   const TkmGgufExportMeta *meta);

/* v7.0.0 Quantization & PEFT LoRA / QLoRA APIs */
TKM_API size_t      tkm_runtime_trainable_bytes(const TkmRuntime *rt);
TKM_API int         tkm_save_lora_safetensors(TkmRuntime *rt, const char *path,
                                              const TkmSafetensorMapEntry *custom_map,
                                              size_t num_map_entries);
TKM_API int         tkm_load_lora_safetensors(TkmRuntime *rt, const char *path,
                                              const TkmSafetensorMapEntry *custom_map,
                                              size_t num_map_entries);

/* v11.0.0 Block-Table Paged KV-Cache (CoW Prefix Sharing) & Continuous Batching APIs */
typedef struct {
    int            num_blocks;            /* Physical KV pages in VRAM pool (default 256) */
    int            block_size;            /* Tokens per KV page (default 16; must be 16) */
    int            max_sequences;         /* Max concurrent active sequences (default 16, max 64) */
    int            max_seq_len;           /* Max logical context length per sequence (default 4096) */
    TkmKvQuantType kv_quant;              /* TKM_KV_FP16 or TKM_KV_INT8 */
    int            enable_prefix_caching; /* 1 = automatic block-hash CoW prefix sharing */
} TkmPagedKvCfg;

typedef struct {
    int    num_blocks_total;
    int    num_blocks_used;
    int    num_blocks_free;
    int    active_sequences;
    size_t prefix_cache_hits;             /* Cumulative cached tokens matched via CoW prefix blocks */
    size_t cow_copies;                    /* Cumulative Copy-on-Write tail block splits */
} TkmPagedKvStats;

TKM_API TkmPagedKvCfg tkm_paged_kv_cfg_default(void);
TKM_API int           tkm_runtime_enable_paged_kv(TkmRuntime *rt, const TkmPagedKvCfg *cfg);
TKM_API int           tkm_runtime_paged_alloc_seq(TkmRuntime *rt);
TKM_API int           tkm_runtime_paged_fork_seq(TkmRuntime *rt, int src_seq_id);
TKM_API void          tkm_runtime_paged_free_seq(TkmRuntime *rt, int seq_id);
TKM_API void          tkm_runtime_paged_reset_all(TkmRuntime *rt);
TKM_API int           tkm_runtime_paged_seq_len(const TkmRuntime *rt, int seq_id);
TKM_API int           tkm_runtime_paged_get_stats(const TkmRuntime *rt, TkmPagedKvStats *out_stats);
TKM_API int           tkm_runtime_paged_prefill_seq(
    TkmRuntime    *rt,
    int            seq_id,
    const int32_t *h_tokens,
    int            prompt_len,
    int           *out_cached_tokens,
    float         *h_last_logits,
    size_t         logits_capacity);
/* v12.3.0 Chunked Prefill: advances seq_id by at most max_chunk_tokens from h_full_prompt[0..total_prefill_len-1],
 * preserving full-prompt CoW prefix cache lookup on the first chunk so decode steps can interleave between chunks. */
TKM_API int           tkm_runtime_paged_prefill_chunk(
    TkmRuntime    *rt,
    int            seq_id,
    const int32_t *h_full_prompt,
    int            total_prefill_len,
    int            max_chunk_tokens,
    int           *out_cached_tokens,
    int           *out_done);
TKM_API int           tkm_runtime_paged_decode_batch(
    TkmRuntime    *rt,
    const int     *h_seq_ids,
    const int32_t *h_step_tokens,
    int            batch_count,
    float         *h_out_logits,
    size_t         logits_capacity);
TKM_API int           tkm_runtime_paged_sample_batch(
    TkmRuntime            *rt,
    const int             *h_seq_ids,
    const int32_t         *h_step_tokens,
    const TkmSampleCfg    *h_sample_cfgs,
    const uint32_t *const *h_vocab_bitmasks,
    int                    batch_count,
    int32_t               *h_out_next_tokens);

/* v11.0.0 MoE Host Pinned-Memory Offloading & Encoder-Decoder Cross-Attention Context APIs */
TKM_API int           tkm_runtime_enable_moe_host_offload(TkmRuntime *rt, int enable);
TKM_API int           tkm_runtime_is_moe_host_offloaded(const TkmRuntime *rt);
TKM_API int           tkm_runtime_set_cross_context(
    TkmRuntime  *rt,
    const float *h_encoder_hidden,
    int          enc_seq_len,
    int          enc_dim);
TKM_API void          tkm_runtime_clear_cross_context(TkmRuntime *rt);
TKM_API int           tkm_runtime_get_cross_context_grads(
    TkmRuntime  *rt,
    float       *h_out_enc_grads,
    size_t       grad_capacity);

/* v12.0.0 Generative Diffusion, Flow-Matching Conditioning, Regression & Multi-Solver APIs */
typedef enum {
    TKM_SCHED_RECTIFIED_FLOW = 0, /* Euler ODE on x_t = (1 - t) * x_0 + t * noise, t in [1 -> 0] */
    TKM_SCHED_DDIM           = 1, /* Deterministic / eta DDIM on alpha_cumprod schedule */
    TKM_SCHED_EULER_DISCRETE = 2, /* Ancestral-free Euler in continuous sigma-space */
    TKM_SCHED_DPMSOLVER_2M   = 3  /* 2nd-order multistep DPM-Solver++ (2M) */
} TkmDiffusionSchedType;

typedef enum {
    TKM_PRED_EPSILON    = 0,      /* Predict Gaussian noise eps (SD 1.5 / Tiny-SD) */
    TKM_PRED_V_PRED     = 1,      /* Predict velocity v = alpha_t * eps - sigma_t * x_0 (SD 2.1) */
    TKM_PRED_FLOW_MATCH = 2       /* Predict flow velocity v = noise - x_0 (Rectified Flow / DiT / SD3 / Flux) */
} TkmDiffusionPredType;

typedef struct {
    TkmDiffusionSchedType sched_type;
    TkmDiffusionPredType  pred_type;
    int                   num_train_timesteps; /* e.g. 1000 */
    int                   num_infer_steps;     /* e.g. 20..50 */
    float                 beta_start;          /* default 0.00085f (scaled_linear) */
    float                 beta_end;            /* default 0.0120f */
    int                   scaled_linear_betas; /* 1 = SD scaled_linear, 0 = linear */
    float                 guidance_scale;      /* CFG scale (1.0f = unguided; >1.0f = CFG on even B) */
    float                 eta;                 /* DDIM stochasticity (0.0f deterministic) */
    float                 flow_shift;          /* Timestep shift s for Rectified Flow (default 1.0f) */
    uint64_t              seed;                /* Philox / PCG latent noise seed */
} TkmDiffusionCfg;

TKM_API TkmDiffusionCfg tkm_diffusion_cfg_default(void);
TKM_API int             tkm_runtime_set_timesteps(TkmRuntime *rt, const float *h_timesteps, int count);
TKM_API int             tkm_runtime_set_cond_vector(TkmRuntime *rt, const float *h_cond, int cond_dim);
TKM_API int             tkm_runtime_get_cond_grads(TkmRuntime *rt, float *h_out_grads, size_t grad_capacity);

TKM_API float           tkm_runtime_step_regression(
    TkmRuntime  *rt,
    const float *h_input,
    const float *h_target,
    float        lr);

TKM_API float           tkm_runtime_step_diffusion(
    TkmRuntime            *rt,
    const float           *h_clean_latents,
    const TkmDiffusionCfg *cfg,
    float                  lr);

TKM_API int             tkm_runtime_sample_diffusion(
    TkmRuntime            *rt,
    const TkmDiffusionCfg *cfg,
    const float           *h_init_latents,
    float                 *h_out_latents,
    size_t                 latent_capacity);

TKM_API int             tkm_runtime_sample_diffusion_ex(
    TkmRuntime            *rt,
    const TkmDiffusionCfg *cfg,
    const float           *h_init_latents,
    const float           *h_latent_mask,
    float                  strength,
    float                 *h_out_latents,
    size_t                 latent_capacity);

TKM_API void        tkm_runtime_free(TkmRuntime *rt);

/* First-Principles Numerical Finite-Difference GradCheck API */
TKM_API float       tkm_get_grad_sample(TkmRuntime *rt, int node_id, int elem_idx);
TKM_API void        tkm_perturb_tensor(TkmRuntime *rt, int node_id, int elem_idx, float delta);
TKM_API float       tkm_eval_current_loss(TkmRuntime *rt);

/* =========================================================================
   v12.1.0 Persistent NVRTC Cache, Gradient Accumulation & LR Scheduler API
   ========================================================================= */
TKM_API void        tkm_nvrtc_cache_get_stats(size_t *out_hits, size_t *out_misses);
TKM_API void        tkm_nvrtc_cache_reset_stats(void);
TKM_API int         tkm_nvrtc_cache_clear(const char *cache_dir);

TKM_API int         tkm_runtime_set_grad_accum_steps(TkmRuntime *rt, int accum_steps);
TKM_API int         tkm_runtime_get_grad_accum_index(const TkmRuntime *rt);
TKM_API int         tkm_runtime_set_lr_schedule(
    TkmRuntime    *rt,
    TkmLrSchedType sched,
    int            warmup_steps,
    int            total_steps,
    float          min_lr_ratio);
TKM_API float       tkm_runtime_get_current_lr(TkmRuntime *rt);

/* =========================================================================
   v13.0.0 Native BF16 / FP8 Tensor Core & Single-Node Multi-GPU API
   ========================================================================= */
TKM_API TkmDType    tkm_runtime_get_dtype(const TkmRuntime *rt);
TKM_API int         tkm_runtime_has_native_fp8_tc(const TkmRuntime *rt);
TKM_API int         tkm_gpu_device_count(void);
TKM_API int         tkm_gpu_can_access_peer(int src_dev, int dst_dev);
TKM_API TkmRuntime *tkm_runtime_ignite_on_device(const TkmGraph *g, const char *cuda_src,
                                                 int device_id, int training_enabled);
TKM_API int         tkm_runtime_get_device(const TkmRuntime *rt);
TKM_API char       *tkm_runtime_export_arena_json(const TkmRuntime *rt);

/* Multi-GPU Pipeline Engine (single-batch sequential stage-to-stage handoff over P2P / pinned host;
   micro-batch 1F1B overlap is not yet implemented). */
typedef struct TkmPipelineEngine TkmPipelineEngine;
TKM_API TkmPipelineEngine *tkm_pipeline_create(TkmRuntime **stages, int num_stages);
TKM_API size_t             tkm_pipeline_forward(TkmPipelineEngine *pipe,
                                                const float *h_input,
                                                float *h_output,
                                                size_t output_capacity);
TKM_API size_t             tkm_pipeline_forward_tokens(TkmPipelineEngine *pipe,
                                                       const int32_t *h_tokens,
                                                       float *h_output,
                                                       size_t output_capacity);
TKM_API int                tkm_pipeline_uses_p2p(const TkmPipelineEngine *pipe, int link_idx);
TKM_API void               tkm_pipeline_free(TkmPipelineEngine *pipe);

/* Multi-GPU / Multi-Stream Tensor Parallelism Collectives */
TKM_API int         tkm_tp_allreduce_sum_f32(TkmRuntime **shards, int num_shards,
                                             const float *const *h_inputs,
                                             float *h_out_sum, size_t elems);
TKM_API int         tkm_tp_gather_concat_f32(TkmRuntime **shards, int num_shards,
                                             const float *h_input,
                                             float *h_out_concat, int rows,
                                             const int *shard_cols, int total_cols);

/* GPU-Accelerated Whisper Log-Mel Spectrogram Frontend (v14.3.0)
 * pcm_16k: mono 16 kHz float32 samples in [-1, 1];
 * out_mel_tm: caller-allocated row-major [n_frames_target, n_mels] float32 buffer.
 * Returns 1 on success, 0 on failure (caller may fall back to CPU tkm_audio_whisper_log_mel). */
TKM_API int         tkm_gpu_whisper_log_mel(const float *pcm_16k,
                                            size_t num_samples,
                                            int n_mels,
                                            int n_frames_target,
                                            float *out_mel_tm);

/* Single-Source Version & Environment Diagnostics (`tkm --version`, `tkm doctor`) */
typedef struct {
    int    cuda_driver_version;   /* e.g. 12060 (0 if unavailable) */
    int    cuda_runtime_version;  /* e.g. 13030 (CUDART_VERSION)   */
    int    nvrtc_major;
    int    nvrtc_minor;
    int    gpu_count;
    int    driver_ok;             /* 1 if driver >= runtime && gpu_count > 0 */
    int    sm_major;
    int    sm_minor;
    int    sm_count;
    int    has_bf16;              /* 1 if sm >= 80 */
    int    has_fp8;               /* 1 if sm >= 89 */
    double vram_free_mb;
    double vram_total_mb;
    int    cache_enabled;
    int    cache_files;
    double cache_size_mb;
    char   gpu_name[128];
    char   cache_dir[512];
    char   error_msg[256];
} TkmDoctorReport;

TKM_API const char *tkm_version(void);
TKM_API int         tkm_diagnose_env(TkmDoctorReport *out);

#ifdef __cplusplus
}
#endif

#endif /* TKM_H */
