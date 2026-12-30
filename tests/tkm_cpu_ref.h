// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_cpu_ref.h -- Independent Pure-C FP64 (double) Reference Engine for Tokamak Audit

#ifndef TKM_CPU_REF_H
#define TKM_CPU_REF_H

#include "tkm.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int       in_dim;
    int       out_dim;
    int       bias_elems;
    double   *W;          /* [in_dim, out_dim] row-major: W[k * out_dim + o] */
    double   *dW;
    double   *bias;       /* [C] */
    double   *dbias;
    double   *w_vec;      /* [C] */
    double   *dw_vec;
    double   *beta;       /* [C] */
    double   *dbeta;
    uint16_t *drop_mask;  /* [rows * (C / 2)] optional GPU-synced dropout bitmask */
    int       has_gpu_mask;

    /* v7.0.0+ LoRA Reference Buffers (per-slice for OP_FC*, OP_GATED_DELTANET, OP_MOE_FFN) */
    int       lora_r;
    double    lora_alpha;
    int       lora_slices;
    int       lora_slice_k[3];
    int       lora_slice_n[3];
    double   *lora_A[3];
    double   *lora_B[3];
    double   *lora_dA[3];
    double   *lora_dB[3];
} TkmCpuNodeParams;

typedef struct {
    TkmGraph         *graph;
    uint32_t          coord_seed; /* Per-step seed for training augmentations */
    TkmCpuNodeParams *params;
    double          **acts;    /* [B * H * W * C] per node */
    double          **grads;   /* [B * H * W * C] per node */
    int32_t          *mrope_pos; /* [B * mrope_stride * 3] optional 3D M-RoPE coordinates */
    int               mrope_stride;
    int               mrope_len;
    double           *cross_ctx;  /* [B * cross_ctx_len * cross_ctx_dim] optional encoder context */
    double           *cross_dctx; /* [B * cross_ctx_len * cross_ctx_dim] encoder context gradient */
    int               cross_ctx_len;
    int               cross_ctx_dim;
    double           *timesteps;  /* [B] optional diffusion timesteps */
    double           *cond_vec;   /* [B * cond_dim] optional external conditioning vector */
    double           *cond_dvec;  /* [B * cond_dim] external conditioning vector gradient */
    int               cond_dim;
    double           *mse_target; /* [mse_target_elems] optional continuous regression target */
    size_t            mse_target_elems;
} TkmCpuRef;

/* Lifecycle */
void   tkm_cpu_ref_init(TkmCpuRef *ref, const TkmGraph *g);
void   tkm_cpu_ref_free(TkmCpuRef *ref);
void   tkm_cpu_ref_zero_grads(TkmCpuRef *ref);
void   tkm_cpu_ref_set_mrope_positions(TkmCpuRef *ref, const int32_t *t_h_w_coords, int seq_len);
void   tkm_cpu_ref_set_cross_context(TkmCpuRef *ref, const double *ctx, int seq_len, int ctx_dim);
void   tkm_cpu_ref_set_timesteps(TkmCpuRef *ref, const double *ts, int count);
void   tkm_cpu_ref_set_cond_vector(TkmCpuRef *ref, const double *cond, int cond_dim);
void   tkm_cpu_ref_set_mse_target(TkmCpuRef *ref, const double *target, size_t elems);

/* Sync weights / masks / activations / gradients from a live GPU TkmRuntime */
int    tkm_cpu_ref_sync_params_from_gpu(TkmCpuRef *ref, TkmRuntime *rt, int quantize_w_fp16);

/* Textbook double-precision forward & analytical backward */
double tkm_cpu_ref_forward(TkmCpuRef *ref, const double *input, const uint8_t *labels, int is_eval);
void   tkm_cpu_ref_backward(TkmCpuRef *ref, const uint8_t *labels, const double *ext_dout);
double tkm_cpu_ref_forward_i32(TkmCpuRef *ref, const double *input, const int32_t *labels, int is_eval);
void   tkm_cpu_ref_backward_i32(TkmCpuRef *ref, const int32_t *labels, const double *ext_dout);

/* Single-operator double-precision forward & backward helpers (for Stage A 4th-order FD & algebraic laws) */
double tkm_cpu_scalar_op_fwd(const TkmNode *n, double x, double w, double b, double beta);
void   tkm_cpu_scalar_op_bwd(const TkmNode *n, double pre, double dy, double w,
                             double *out_dx, double *out_dw, double *out_db, double *out_dbeta);

void   tkm_cpu_rope_pair(const TkmNode *n, int pos, int lane, int head_dim,
                         double x0, double x1, int inverse, double *y0, double *y1);

/* Stage A: Verify CPU analytical backward against 4th-order central finite differences in FP64 */
int    tkm_cpu_ref_self_verify_fd64(int verbose);

/* Runtime Introspection Bridge (implemented in tests/tkm_audit_engine.cu) */
int    tkm_audit_pull_node_params(TkmRuntime *rt, int nid, TkmCpuNodeParams *dst, int quantize_w_fp16);
int    tkm_audit_pull_node_grads(TkmRuntime *rt, int nid,
                                 double *dW, double *dbias, double *dw_vec, double *dbeta);
int    tkm_audit_pull_arena_tensor(TkmRuntime *rt, int nid, int is_grad, double *dst, size_t elems);

#ifdef __cplusplus
}
#endif

#endif /* TKM_CPU_REF_H */
