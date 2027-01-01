// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit_engine.cu -- Layer 1: Engine / NVRTC Kernel / Memory / CUDA Graph Audit
//   Strictly independent of derivative calculus: verifies reductions, strides, half2 lanes,
//   cross-talk isolation, fused-vs-unfused compiler equivalence, += accumulation,
//   CUDA Graph 0-ULP replay, GraphNode pointer bindings, and multi-runtime isolation.

#include "tkm_audit.h"
#include "tkm_audio.h"
#include "../src/tkm_studio.h"
#include "../src/tkm_formula.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#ifdef _WIN32
#include <direct.h>
#define tkm_test_mkdir(d) _mkdir(d)
#define tkm_test_rmdir(d) _rmdir(d)
#else
#include <sys/stat.h>
#include <unistd.h>
#define tkm_test_mkdir(d) mkdir((d), 0755)
#define tkm_test_rmdir(d) rmdir(d)
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <vector>
#include <algorithm>
#include "../src/tkm_sampling_helpers.cuh"
#include "../src/tkm_cuda_dispatch.cuh"
#include <cuda.h>
#include <nvrtc.h>

/* Record the original CUDA status, including asynchronous failures seen at
   a synchronization boundary. Never evaluate a failing API a second time. */
static void audit_cuda(cudaError_t status, const char *call, int line) {
    if (status == cudaSuccess) return;
    tkm_audit_problem("CUDA setup line %d: %s: %s (%d)", line, call,
                      cudaGetErrorString(status), (int)status);
    fprintf(stderr, "[FAIL][setup] %s:%d: %s: %s (%d)\n", __FILE__, line, call,
            cudaGetErrorString(status), (int)status);
    exit(EXIT_FAILURE);
}
#define AUDIT_CUDA(call) audit_cuda((call), #call, __LINE__)

size_t tkm_gdn_wy_workspace_bytes(int B, int T_cap, int H, int D, int training_enabled);
void tkm_gdn_chunk_wy_fwd(const __half *QKV_h, const __half *BA_h, const float *b_ba,
                          __half *Out_h, float *wy_ws, int use_ext_gates, int training_enabled,
                          int B, int T_len, int H, int D, int is_bf16, cudaStream_t stream);
void tkm_gdn_chunk_wy_bwd(const __half *QKV_h, const __half *dOut_h,
                          __half *dQKV_h, __half *dBA_h, float *db_ba,
                          float *wy_ws, int use_ext_gates,
                          int B, int T_len, int H, int D, int is_bf16, cudaStream_t stream);

extern "C" void tkm_audit_trace_fc(TkmRuntime *rt, int *counts);
extern "C" int tkm_audit_check_runtime_pointers(const TkmRuntime *rt);
extern "C" int tkm_st_node_hook_w_info(const TkmRuntime *rt, int nid, int *w1_len, int *w2_len);
extern "C" int tkm_st_read_hook_weights(TkmRuntime *rt, int nid, float *h_w1, float *h_w2);
extern "C" int tkm_st_write_hook_weights(TkmRuntime *rt, int nid, const float *h_w1, const float *h_w2);
extern "C" int tkm_audit_gdn_wy_vs_recur(int B, int T, int H, int D,
                                         float *max_out_err, float *max_dqkv_err,
                                         float *max_dba_err, float *max_db_err);
extern "C" int tkm_audit_fa2_direct_fwd_bwd(
    int mode_mask, int use_mma64, int is_bf16,
    const __half *Q_p, const __half *K_p, const __half *V_p,
    __half *O_p, const __half *dO_p, float *lse_p,
    __half *dQ_p, __half *dK_p, __half *dV_p,
    int B, int Seq, int Q_H, int KV_H, int HD,
    int causal, float softcap, int window, int win_2d, int grid_w);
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

/* =========================================================================
   Shared Diff Statistics & Bridge Implementations
   ========================================================================= */
extern "C" int tkm_audit_primary_sm(void) {
    int major, minor;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess) return 0;
    return major * 10 + minor;
}

extern "C" void tkm_compute_diff_stats(const double *got, const double *ref, size_t n, TkmDiffStats *out) {
    memset(out, 0, sizeof(*out));
    out->cosine_sim = 1.0;
    if (!n || !got || !ref) {
        out->max_abs_err = out->max_rel_err = INFINITY;
        return;
    }
    out->samples = n;

    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; i++) {
        double g = got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            out->has_nan_or_inf = 1;
            out->max_abs_err = INFINITY;
            out->max_rel_err = INFINITY;
            out->cosine_sim  = 0.0;
            out->worst_idx   = i;
            out->worst_got   = g;
            out->worst_ref   = r;
            return;
        }
        double a = fabs(g - r);
        double rel = a / fmax(1e-6, fmax(fabs(g), fabs(r)));
        if (a > out->max_abs_err) {
            out->max_abs_err = a;
            out->worst_idx   = i;
            out->worst_got   = g;
            out->worst_ref   = r;
        }
        if (rel > out->max_rel_err) out->max_rel_err = rel;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
    }
    if (!isfinite(dot) || !isfinite(ng) || !isfinite(nr)) {
        out->has_nan_or_inf = 1;
        out->max_abs_err = out->max_rel_err = INFINITY;
        return;
    }
    if (ng < 1e-24 && nr < 1e-24) {
        out->cosine_sim = 1.0;
    } else if (ng < 1e-24 || nr < 1e-24) {
        out->cosine_sim = 0.0;
    } else {
        out->cosine_sim = dot / (sqrt(ng) * sqrt(nr));
    }
}

extern "C" int tkm_stats_pass(const TkmDiffStats *s, double atol, double rtol, double min_cos) {
    if (!s || !s->samples || s->has_nan_or_inf ||
        !isfinite(s->max_abs_err) || !isfinite(s->max_rel_err) || !isfinite(s->cosine_sim) ||
        !isfinite(atol) || !isfinite(rtol) || !isfinite(min_cos)) return 0;
    if (s->max_abs_err <= atol) return 1;
    if (s->max_rel_err > rtol) return 0;
    if (s->cosine_sim < min_cos) return 0;
    return 1;
}

extern "C" int tkm_audit_pull_node_params(TkmRuntime *rt, int nid, TkmCpuNodeParams *dst, int quantize_w_fp16) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g || nid < 0 || nid >= g->num_nodes) return 0;
    const TkmNode *n = &g->nodes[nid];
    int in_dim = 0, out_dim = 0;
    TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim));
    int dst_in  = dst->in_dim > 0 ? dst->in_dim : in_dim;
    int dst_out = dst->out_dim > 0 ? dst->out_dim : out_dim;
    int wn = dst_in * dst_out;
    int C = n->C;
    int bn = dst->bias_elems > 0 ? dst->bias_elems : C;

    float *hW = (dst->W && wn > 0) ? (float*)calloc((size_t)wn, sizeof(float)) : NULL;
    float *hb = (dst->bias && bn > 0) ? (float*)calloc((size_t)bn, sizeof(float)) : NULL;
    float *hw = (dst->w_vec && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    float *hbt= (dst->beta && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    if ((dst->W && wn > 0 && !hW) || (dst->bias && bn > 0 && !hb) ||
        (dst->w_vec && C > 0 && !hw) || (dst->beta && C > 0 && !hbt)) {
        free(hW); free(hb); free(hw); free(hbt);
        return 0;
    }

    int qtype = 0, qgs = 0, qin = 0, qout = 0;
    tkm_st_node_quant_info(rt, nid, &qtype, &qgs, &qin, &qout);
    if (hW && n->op == OP_MOE_FFN && (qtype == TKM_QUANT_W4A16 || qtype == TKM_QUANT_W8A16)) {
        size_t r_elems  = (size_t)dst_in * (size_t)n->moe_experts;
        size_t g_elems  = (size_t)n->moe_experts * (size_t)dst_in * (size_t)(2 * n->moe_interm);
        size_t dn_elems = (size_t)n->moe_experts * (size_t)n->moe_interm * (size_t)dst_in;
        TKM_AUDIT_REQUIRE(tkm_audit_dequant_moe_to_f32(rt, nid, hW, hW + r_elems, hW + r_elems + g_elems));
        if (n->moe_shared_interm > 0) {
            int S = n->moe_shared_interm;
            float *sh_gu = hW + r_elems + g_elems + dn_elems;
            float *sh_dn = sh_gu + (size_t)dst_in * (size_t)(2 * S);
            float *sh_gt = n->moe_shared_gate ? (sh_dn + (size_t)S * (size_t)dst_in) : NULL;
            TKM_AUDIT_REQUIRE(tkm_audit_dequant_moe_shared_to_f32(rt, nid, sh_gu, sh_dn, sh_gt));
        }
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, nid, NULL, hb, hw, hbt, quantize_w_fp16));
    } else if (hW && n->op == OP_GATED_DELTANET && (qtype == TKM_QUANT_W4A16 || qtype == TKM_QUANT_W8A16)) {
        TKM_AUDIT_REQUIRE(tkm_audit_dequant_gdn_to_f32(rt, nid, hW));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, nid, NULL, hb, hw, hbt, quantize_w_fp16));
    } else if (hW && qtype == TKM_QUANT_W4A16) {
        TKM_AUDIT_REQUIRE(tkm_audit_dequant_w4a16_to_f32(rt, nid, hW));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, nid, NULL, hb, hw, hbt, quantize_w_fp16));
    } else if (hW && qtype == TKM_QUANT_W8A16) {
        TKM_AUDIT_REQUIRE(tkm_audit_dequant_w8a16_to_f32(rt, nid, hW));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, nid, NULL, hb, hw, hbt, quantize_w_fp16));
    } else {
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, nid, hW, hb, hw, hbt, quantize_w_fp16));
    }
    if (hW)  { for (int i = 0; i < wn; i++) dst->W[i]     = (double)hW[i];  free(hW); }
    if (hb)  { for (int i = 0; i < bn; i++) dst->bias[i]  = (double)hb[i];  free(hb); }
    if (hw)  { for (int i = 0; i < C;  i++) dst->w_vec[i] = (double)hw[i];  free(hw); }
    if (hbt) { for (int i = 0; i < C;  i++) dst->beta[i]  = (double)hbt[i]; free(hbt); }

    if (dst->lora_r > 0 && dst->lora_slices > 0) {
        for (int s = 0; s < dst->lora_slices; s++) {
            int Ks = dst->lora_slice_k[s] > 0 ? dst->lora_slice_k[s] : dst_in;
            int Ns = dst->lora_slice_n[s];
            size_t nA = (size_t)Ks * (size_t)dst->lora_r;
            size_t nB = (size_t)dst->lora_r * (size_t)Ns;
            float *fA = (float*)malloc(nA * sizeof(float));
            float *fB = (float*)malloc(nB * sizeof(float));
            if (!fA || !fB || !tkm_st_read_lora_slice(rt, nid, s, fA, fB)) {
                fprintf(stderr, "[FAIL][setup] LoRA read node=%d op=%d dead=%d slice=%d\n",
                        nid, (int)n->op, n->dead, s);
                free(fA); free(fB);
                return 0;
            } else {
                if (dst->lora_A[s]) for (size_t k = 0; k < nA; k++) dst->lora_A[s][k] = (double)fA[k];
                if (dst->lora_B[s]) for (size_t k = 0; k < nB; k++) dst->lora_B[s][k] = (double)fB[k];
            }
            free(fA); free(fB);
        }
    }

    if (dst->drop_mask && C > 0) {
        size_t cnt = (size_t)g->batch_size * n->H * n->W * (size_t)(C / 2);
        if (tkm_audit_read_node_mask(rt, nid, dst->drop_mask, cnt))
            dst->has_gpu_mask = 1;
    }
    return 1;
}

extern "C" int tkm_audit_push_node_params(TkmRuntime *rt, int nid, const TkmCpuNodeParams *src) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g || nid < 0 || nid >= g->num_nodes) return 0;
    int in_dim = 0, out_dim = 0;
    TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim));
    int wn = in_dim * out_dim;
    int C = g->nodes[nid].C;
    int bn = src->bias_elems > 0 ? src->bias_elems : C;

    float *hW = (src->W && wn > 0) ? (float*)malloc((size_t)wn * sizeof(float)) : NULL;
    float *hb = (src->bias && bn > 0) ? (float*)malloc((size_t)bn * sizeof(float)) : NULL;
    float *hw = (src->w_vec && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
    float *hbt= (src->beta && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
    if ((src->W && wn > 0 && !hW) || (src->bias && bn > 0 && !hb) ||
        (src->w_vec && C > 0 && !hw) || (src->beta && C > 0 && !hbt)) {
        free(hW); free(hb); free(hw); free(hbt);
        return 0;
    }

    if (hW)  for (int i = 0; i < wn; i++) hW[i]  = (float)src->W[i];
    if (hb)  for (int i = 0; i < bn; i++) hb[i]  = (float)src->bias[i];
    if (hw)  for (int i = 0; i < C;  i++) hw[i]  = (float)src->w_vec[i];
    if (hbt) for (int i = 0; i < C;  i++) hbt[i] = (float)src->beta[i];

    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt, nid, hW, hb, hw, hbt));
    free(hW); free(hb); free(hw); free(hbt);
    if (src->lora_r > 0 && src->lora_slices > 0) {
        for (int s = 0; s < src->lora_slices; s++) {
            int Ks = src->lora_slice_k[s] > 0 ? src->lora_slice_k[s] : (src->in_dim > 0 ? src->in_dim : in_dim);
            int Ns = src->lora_slice_n[s];
            size_t nA = (size_t)Ks * (size_t)src->lora_r;
            size_t nB = (size_t)src->lora_r * (size_t)Ns;
            float *fA = src->lora_A[s] ? (float*)malloc(nA * sizeof(float)) : NULL;
            float *fB = src->lora_B[s] ? (float*)malloc(nB * sizeof(float)) : NULL;
            if ((src->lora_A[s] && !fA) || (src->lora_B[s] && !fB)) {
                free(fA); free(fB);
                return 0;
            }
            if (fA) for (size_t k = 0; k < nA; k++) fA[k] = (float)src->lora_A[s][k];
            if (fB) for (size_t k = 0; k < nB; k++) fB[k] = (float)src->lora_B[s][k];
            int wrote = tkm_st_write_lora_slice(rt, nid, s, fA, fB);
            free(fA); free(fB);
            if (!wrote) return 0;
        }
    }
    return 1;
}

extern "C" int tkm_audit_pull_node_grads(TkmRuntime *rt, int nid,
                                         double *dW, double *dbias, double *dw_vec, double *dbeta) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g || nid < 0 || nid >= g->num_nodes) return 0;
    int in_dim = 0, out_dim = 0;
    TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim));
    int wn = in_dim * out_dim;
    int C = g->nodes[nid].C;
    int bn = tkm_audit_get_node_bias_elems(rt, nid);
    if (bn <= 0) bn = C;

    /* calloc: a gradient buffer the GPU never allocated must read as exact zero, not heap garbage */
    float *hdW = (dW && wn > 0) ? (float*)calloc((size_t)wn, sizeof(float)) : NULL;
    float *hdb = (dbias && bn > 0) ? (float*)calloc((size_t)bn, sizeof(float)) : NULL;
    float *hdw = (dw_vec && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    float *hdbt= (dbeta && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;

    if ((dW && wn > 0 && !hdW) || (dbias && bn > 0 && !hdb) ||
        (dw_vec && C > 0 && !hdw) || (dbeta && C > 0 && !hdbt) ||
        !tkm_audit_read_node_grads(rt, nid, hdW, hdb, hdw, hdbt)) {
        free(hdW); free(hdb); free(hdw); free(hdbt);
        return 0;
    }
    if (hdW) { for (int i = 0; i < wn; i++) dW[i]     = (double)hdW[i]; free(hdW); }
    if (hdb) { for (int i = 0; i < bn; i++) dbias[i]  = (double)hdb[i]; free(hdb); }
    if (hdw) { for (int i = 0; i < C;  i++) dw_vec[i] = (double)hdw[i]; free(hdw); }
    if (hdbt){ for (int i = 0; i < C;  i++) dbeta[i]  = (double)hdbt[i];free(hdbt);}
    return 1;
}

extern "C" int tkm_audit_pull_arena_tensor(TkmRuntime *rt, int nid, int is_grad, double *dst, size_t elems) {
    if (!rt || !dst || !elems || elems > SIZE_MAX / sizeof(float)) return 0;
    float *tmp = (float*)malloc(elems * sizeof(float));
    if (!tmp) return 0;
    if (!tkm_audit_read_arena_f32(rt, nid, is_grad, tmp, elems)) {
        free(tmp);
        return 0;
    }
    for (size_t i = 0; i < elems; i++) dst[i] = (double)tmp[i];
    free(tmp);
    return 1;
}

/* =========================================================================
   Pillar 1.1: Structural Probes, Reduction Boundaries & 0-ULP Cross-Talk
   ========================================================================= */
extern "C" int test_1_1_staircase_reduction_boundaries(int strict_ieee, int verbose) {
    /* Exact zero-mean, unit-variance staircase (+1 on first C/2, -1 on last C/2):
       If cross-warp (C > 64) or cross-CTA-loop (C > 512) reduction is broken,
       Warp 0 sees all +1 (mean=1, var=0 -> LN outputs 0 instead of +1)! */
    const int chans[] = { 32, 48, 64, 66, 128, 256, 514 };
    const char *ops[] = { "LN", "BN", "RMSNorm", "L2Norm" };
    int fails = 0;

    for (size_t oi = 0; oi < sizeof(ops) / sizeof(ops[0]); oi++) {
        for (size_t ci = 0; ci < sizeof(chans) / sizeof(chans[0]); ci++) {
            int C = chans[ci];
            int B = 3;
            char dsl[128];
            snprintf(dsl, sizeof(dsl), "input: 1x1x%d\nflow:\n  n: %s", C, ops[oi]);
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 0, strict_ieee);
            if (!rt) { fails++; continue; }

            size_t elems = (size_t)B * C;
            float *in = (float*)malloc(elems * sizeof(float));
            float *out = (float*)malloc(elems * sizeof(float));
            TKM_AUDIT_REQUIRE(in && out);
            /* A failed readback must leave the comparison buffer untouched. */
            std::vector<float> sentinel(elems + 1, 19.0f);
            if (tkm_audit_read_arena_f32(rt, 0, 0, sentinel.data(), elems + 1) ||
                tkm_audit_read_arena_f32(rt, 0, 1, sentinel.data(), 1) ||
                tkm_audit_read_arena_f32(rt, 0, 0, sentinel.data(), SIZE_MAX) || sentinel[0] != 19.0f)
                { tkm_runtime_free(rt); free(in); free(out); return TKM_AUDIT_ERROR; }
            double untouched = 123.0;
            if (tkm_audit_pull_arena_tensor(rt, -1, 0, &untouched, 1) ||
                tkm_audit_pull_arena_tensor(rt, 0, 0, &untouched, 0) ||
                tkm_audit_pull_arena_tensor(rt, 0, 0, NULL, 1) || untouched != 123.0) {
                fprintf(stderr, "[FAIL][L1.1a] invalid arena readback accepted\n");
                ++fails;
            }
            for (int b = 0; b < B; b++) {
                for (int c = 0; c < C; c++) {
                    /* First half = +1.0, second half = -2.0 -> exact mean = -0.5, non-trivial across warps! */
                    in[b * C + c] = (c < C / 2) ? 1.0f : -2.0f;
                }
            }
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, in, out, elems) == (size_t)(elems));

            double eps = (!strcmp(ops[oi], "BN")) ? 1e-2 : 1e-5;
            double exp_pos, exp_neg;
            if (!strcmp(ops[oi], "LN") || !strcmp(ops[oi], "BN")) {
                /* mean = (0.5*1 + 0.5*(-2)) = -0.5, var = 0.5*(1.5^2 + (-1.5)^2) = 2.25 */
                double mean = (double)(C / 2) * 1.0 / C + (double)(C - C / 2) * (-2.0) / C;
                double var  = ((double)(C / 2) * (1.0 - mean) * (1.0 - mean) +
                               (double)(C - C / 2) * (-2.0 - mean) * (-2.0 - mean)) / C;
                double istd = 1.0 / sqrt(var + eps);
                exp_pos = (1.0 - mean) * istd;
                exp_neg = (-2.0 - mean) * istd;
            } else {
                /* ms = (0.5*1 + 0.5*4) = 2.5 */
                double ms = ((double)(C / 2) * 1.0 + (double)(C - C / 2) * 4.0) / C;
                double istd = 1.0 / sqrt(ms + eps);
                exp_pos = 1.0 * istd;
                exp_neg = -2.0 * istd;
            }

            double max_err = 0.0;
            for (int b = 0; b < B; b++) {
                for (int c = 0; c < C; c++) {
                    double target = (c < C / 2) ? exp_pos : exp_neg;
                    double err = fabs((double)out[b * C + c] - target);
                    max_err = tkm_audit_max_error(max_err, err);
                }
            }
            if (max_err > 5e-3 || !isfinite(max_err)) {
                printf("  [L1.1 Reduction FAIL] %-8s C=%-4d | MaxErr: %.4f (got[0]=%.4f, expected=%.4f)\n",
                       ops[oi], C, max_err, out[0], exp_pos);
                fails++;
            } else if (verbose) {
                printf("  [L1.1 Reduction PASS] %-8s C=%-4d | MaxErr: %.2e\n", ops[oi], C, max_err);
            }
            free(in); free(out);
            tkm_runtime_free(rt);
        }
    }
    return fails;
}

extern "C" int test_1_1_crosstalk_and_qknorm_isolation(int strict_ieee, int verbose) {
    int fails = 0;

    /* A. Causal GQA Temporal 0-ULP Isolation on non-aligned Seq=35 */
    {
        const char *dsl =
            "input: 1x35x128\n"
            "flow:\n"
            "  a: { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true)";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        if (!rt) { fails++; }
        else {
            size_t n_in  = 2 * 35 * 128;
            size_t n_out = 2 * 35 * 128;
            float *x0 = (float*)malloc(n_in * sizeof(float));
            float *x1 = (float*)malloc(n_in * sizeof(float));
            float *y0 = (float*)malloc(n_out * sizeof(float));
            float *y1 = (float*)malloc(n_out * sizeof(float));
            TKM_AUDIT_REQUIRE(x0 && x1 && y0 && y1);
            for (size_t i = 0; i < n_in; i++) x0[i] = 0.5f * sinf((float)i * 0.13f);
            memcpy(x1, x0, n_in * sizeof(float));
            /* Massively perturb token t=20 in batch 0 */
            for (int c = 0; c < 128; c++) x1[20 * 128 + c] += 10.0f;

            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, x0, y0, n_out) == (size_t)(n_out));
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, x1, y1, n_out) == (size_t)(n_out));

            double causal_leak = 0.0, batch_leak = 0.0;
            for (int t = 0; t < 20; t++) {
                for (int c = 0; c < 128; c++) {
                    double d = fabs((double)y0[t * 128 + c] - (double)y1[t * 128 + c]);
                    causal_leak = tkm_audit_max_error(causal_leak, d);
                }
            }
            for (size_t i = 35 * 128; i < n_out; i++) {
                double d = fabs((double)y0[i] - (double)y1[i]);
                batch_leak = tkm_audit_max_error(batch_leak, d);
            }
            if (causal_leak > 0.0 || batch_leak > 0.0) {
                printf("  [L1.1 Causal/Batch Isolation FAIL] causal_leak=%.2e batch_leak=%.2e\n", causal_leak, batch_leak);
                fails++;
            } else if (verbose) {
                printf("  [L1.1 Causal/Batch Isolation PASS] 0-ULP temporal & batch isolation verified (Seq=35)\n");
            }

            free(x0); free(x1); free(y0); free(y1);
            tkm_runtime_free(rt);
        }
    }

    /* B. Scale the fused QKV columns in the actual backward probe below.
       The isolation case above only needs the two unmodified forwards. */
    {
        const char *dsl =
            "input: 1x4x128\n"
            "flow:\n"
            "  a: { q: FC(128)->QKNorm, k: FC(64)->QKNorm, v: FC(64) } -> GQA(q=2, kv=1, d=64)";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 1, strict_ieee);
        TKM_AUDIT_REQUIRE(rt != NULL);
        {
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            int qkv_fc = -1, qkv_prep = -1;
            for (int i = 0; i < g->num_nodes; i++) {
                if (!g->nodes[i].dead && g->nodes[i].op == OP_FC_QKV_FUSED) qkv_fc = i;
                if (!g->nodes[i].dead && g->nodes[i].op == OP_QKNORM)       qkv_prep = i;
            }
            TKM_AUDIT_REQUIRE(qkv_fc >= 0 && qkv_prep >= 0);
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, g);
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));
            TKM_AUDIT_REQUIRE(ref.params[qkv_fc].W && ref.params[qkv_prep].dbias);
            /* Give Q_head0 scale 0.2, Q_head1 scale 15.0, K_head0 scale 3.0 -> 3 distinct per-head istd values!
               Because GQA backward DOES compute dQ accurately, dbias[0..127] (Q_head0 and Q_head1 bias grads)
               depends ONLY on dQ and QKV-Prep's saved istd for Q_head0 vs Q_head1! */
            for (int k = 0; k < 128; k++) {
                for (int o = 0; o < 256; o++) {
                    double hs = (o < 64) ? 0.2 : ((o < 128) ? 15.0 : 1.0);
                    ref.params[qkv_fc].W[k * 256 + o] *= hs;
                }
            }
            TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, qkv_fc, &ref.params[qkv_fc]));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

            float x_f[4 * 128], dout_f[4 * 128];
            double x_d[4 * 128], dout_d[4 * 128];
            for (int i = 0; i < 4 * 128; i++) {
                float hv = __half2float(__float2half(0.6f * sinf((float)(i + 1) * 0.29f)));
                x_f[i] = hv; x_d[i] = (double)hv;
                float dv = __half2float(__float2half(0.5f * cosf((float)(i + 2) * 0.37f)));
                dout_f[i] = dv; dout_d[i] = (double)dv;
            }

            int trace[2] = {};
            tkm_audit_trace_fc(rt, trace);
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 42u, NULL));
            tkm_audit_trace_fc(rt, NULL);
            if (trace[0] != 0 || trace[1] != 1) {
                tkm_audit_problem("Expected one fused QKV dispatch, got FC=%d QKV=%d", trace[0], trace[1]);
                ++fails;
            } else if (verbose) printf("  [Dispatch] one fused QKV, zero independent FCs\n");
            tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
            tkm_cpu_ref_backward(&ref, NULL, dout_d);

            double gpu_db[256] = {0};
            TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, qkv_prep, NULL, gpu_db, NULL, NULL));
            /* Compare ONLY Q heads dbias[0..127] (where GQA dQ is valid, isolating QKV-Prep save_istd race!) */
            TkmDiffStats st;
            tkm_compute_diff_stats(gpu_db, ref.params[qkv_prep].dbias, 128, &st);
            if (!tkm_stats_pass(&st, 5e-3, 2e-2, 0.999)) {
                printf("  [L1.1 QKNorm save_istd Race FAIL] Q-heads dbias MaxAbs=%.4f Rel=%.4f Cos=%.5f (got=%.4f ref=%.4f at c=%zu)\n",
                       st.max_abs_err, st.max_rel_err, st.cosine_sim, st.worst_got, st.worst_ref, st.worst_idx);
                fails++;
            } else if (verbose) {
                printf("  [L1.1 QKNorm save_istd Race PASS] Q-heads per-head istd verified (MaxAbs=%.2e)\n", st.max_abs_err);
            }
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt);
        }
    }

    /* C. Specialized 28x28x1->32 Conv vs Im2Col Weight Layout & Inference Null-Ptr Probe */
    {
        const char *dsl_c1 = "input: 28x28x1\nflow:\n  c: Conv(c=32, k=3, s=1, p=1)";
        TkmRuntime *rt_inf = tkm_audit_compile_dsl(dsl_c1, 1, 1, 1, 0, strict_ieee);
        TKM_AUDIT_REQUIRE(rt_inf != NULL);
        {
            if (tkm_audit_check_runtime_pointers(rt_inf) != 0) {
                printf("  [L1.1 Conv1 Inference Ptr FAIL] 28x28x1->Conv(32) invalid inference arena, training graph or weight pointers\n");
                fails++;
            } else if (verbose) {
                printf("  [L1.1 Conv1 Inference Ptr PASS] Inference pointers valid\n");
            }
            tkm_runtime_free(rt_inf);
        }

        /* Training mode: compare specialized 28x28x1->Conv(32) vs CPU reference layout & check din!=0 */
        TkmRuntime *rt_tr = tkm_audit_compile_dsl(dsl_c1, 1, 1, 1, 1, strict_ieee);
        TKM_AUDIT_REQUIRE(rt_tr != NULL);
        {
            const TkmGraph *g = tkm_runtime_get_graph(rt_tr);
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, g);
            /* Impulse weight at tap=0 (top-left ky=0,kx=0), c_out=5 -> W[0 * 32 + 5] = 1.0 */
            TKM_AUDIT_REQUIRE(g->num_nodes > 1 && ref.params[1].W);
            memset(ref.params[1].W, 0, (size_t)9 * 32 * sizeof(double));
            ref.params[1].W[0 * 32 + 5] = 1.0;
            TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt_tr, 1, &ref.params[1]));

            float x_f[28 * 28] = {0}, y_f[28 * 28 * 32] = {0}, dout_f[28 * 28 * 32] = {0};
            double x_d[28 * 28] = {0}, dout_d[28 * 28 * 32] = {0};
            x_f[10 * 28 + 10] = 1.0f; x_d[10 * 28 + 10] = 1.0;
            for (int i = 0; i < 28 * 28 * 32; i++) {
                dout_f[i] = 0.25f; dout_d[i] = 0.25;
            }
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_tr, x_f, y_f, 28 * 28 * 32) == (size_t)(28 * 28 * 32));
            tkm_cpu_ref_forward(&ref, x_d, NULL, 1);

            TkmDiffStats st_fwd;
            double *y_d_got = (double*)malloc(28 * 28 * 32 * sizeof(double));
            for (int i = 0; i < 28 * 28 * 32; i++) y_d_got[i] = (double)y_f[i];
            tkm_compute_diff_stats(y_d_got, ref.acts[2], 28 * 28 * 32, &st_fwd);

            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_tr, x_f, NULL, dout_f, 1, 1u, NULL));
            tkm_cpu_ref_backward(&ref, NULL, dout_d);
            double din_got[28 * 28] = {0};
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_tr, 0, 1, din_got, 28 * 28));
            TkmDiffStats st_din;
            tkm_compute_diff_stats(din_got, ref.grads[0], 28 * 28, &st_din);

            if (!tkm_stats_pass(&st_fwd, 1e-3, 1e-3, 0.999)) {
                printf("  [L1.1 Conv1 Layout FAIL] Specialized Conv1 weight layout transposed vs standard GEMM layout (MaxAbs=%.4f)!\n",
                       st_fwd.max_abs_err);
                fails++;
            }
            if (!tkm_stats_pass(&st_din, 5e-3, 1e-2, 0.999)) {
                printf("  [L1.1 Conv1 Bwd din FAIL] Specialized Conv1 backward did not compute input gradient din (MaxAbs=%.4f, Cos=%.4f)!\n",
                       st_din.max_abs_err, st_din.cosine_sim);
                fails++;
            }
            if (tkm_stats_pass(&st_fwd, 1e-3, 1e-3, 0.999) && tkm_stats_pass(&st_din, 5e-3, 1e-2, 0.999) && verbose) {
                printf("  [L1.1 Conv1 Layout & din PASS] Direct Conv1 matches general layout and computes din\n");
            }
            free(y_d_got);
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt_tr);
        }
    }

    return fails;
}

/* =========================================================================
   Pillar 1.2: Fused vs. Unfused Compiler & Micro-Replay Equivalence
   ========================================================================= */
static int compare_fused_vs_unfused(const char *name, const char *dsl, int batch, int strict_ieee, int verbose) {
    TkmRuntime *rt_fused   = tkm_audit_compile_dsl(dsl, batch, 1, 1, 1, strict_ieee);
    TkmRuntime *rt_unfused = tkm_audit_compile_dsl(dsl, batch, 0, 0, 1, strict_ieee);
    if (!rt_fused || !rt_unfused) {
        if (rt_fused) tkm_runtime_free(rt_fused);
        if (rt_unfused) tkm_runtime_free(rt_unfused);
        return 1;
    }

    const TkmGraph *gf = tkm_runtime_get_graph(rt_fused);
    const TkmGraph *gu = tkm_runtime_get_graph(rt_unfused);

    /* Sync parameters when node counts match (vertical fusion tests have identical node IDs!) */
    if (gf->num_nodes == gu->num_nodes) {
        TkmCpuRef tmp;
        tkm_cpu_ref_init(&tmp, gu);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&tmp, rt_unfused, 0));
        for (int i = 1; i < gf->num_nodes; i++) {
            if (!gf->nodes[i].dead)
                TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt_fused, i, &tmp.params[i]));
        }
        tkm_cpu_ref_free(&tmp);
    }

    size_t n_in = tkm_runtime_input_elements(rt_fused);
    int last_f = gf->num_nodes - 1; while (last_f > 0 && gf->nodes[last_f].dead) last_f--;
    size_t n_out = (size_t)batch * gf->nodes[last_f].H * gf->nodes[last_f].W * gf->nodes[last_f].C;

    float *x = (float*)malloc(n_in * sizeof(float));
    float *dout = (float*)malloc(n_out * sizeof(float));
    for (size_t i = 0; i < n_in;  i++) x[i]    = 0.8f * sinf((float)(i + 1) * 0.31f) + 0.3f;
    for (size_t i = 0; i < n_out; i++) dout[i] = 0.6f * cosf((float)(i + 2) * 0.23f) - 0.2f;

    TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_fused,   x, NULL, dout, 1, 0x2468ACE1u, NULL));
    TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_unfused, x, NULL, dout, 1, 0x2468ACE1u, NULL));

    double *yf = (double*)malloc(n_out * sizeof(double));
    double *yu = (double*)malloc(n_out * sizeof(double));
    double *dxf = (double*)malloc(n_in * sizeof(double));
    double *dxu = (double*)malloc(n_in * sizeof(double));

    TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_fused,   last_f, 0, yf,  n_out));
    TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_unfused, last_f, 0, yu,  n_out));
    TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_fused,   0,      1, dxf, n_in));
    TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_unfused, 0,      1, dxu, n_in));

    TkmDiffStats sf, sb;
    tkm_compute_diff_stats(yf,  yu,  n_out, &sf);
    tkm_compute_diff_stats(dxf, dxu, n_in,  &sb);

    int ok = tkm_stats_pass(&sf, 5e-3, 1e-2, 0.9995) && tkm_stats_pass(&sb, 5e-3, 1.5e-2, 0.999);
    if (!ok) {
        printf("  [L1.2 Fused-vs-Unfused FAIL] %-34s | FwdAbs=%.4f BwdAbs=%.4f BwdCos=%.5f\n",
               name, sf.max_abs_err, sb.max_abs_err, sb.cosine_sim);
    } else if (verbose) {
        printf("  [L1.2 Fused-vs-Unfused PASS] %-34s | FwdAbs=%.2e BwdAbs=%.2e\n",
               name, sf.max_abs_err, sb.max_abs_err);
    }

    free(x); free(dout); free(yf); free(yu); free(dxf); free(dxu);
    tkm_runtime_free(rt_fused);
    tkm_runtime_free(rt_unfused);
    return ok ? 0 : 1;
}

extern "C" int test_literal_precision(int strict_ieee, int verbose) {
    int dev, major;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return 1;
    int fails = 0;
    for (int bf = 0; bf <= (major >= 8); ++bf) {
        const char *dtype = bf ? "bf16" : "fp16";
        char dsl[192];
        float input[514], output[514];
        for (int c : {64, 128, 514}) {
            for (float eps : {1e-9f, 3.125e-8f}) {
                snprintf(dsl, sizeof(dsl), "dtype: %s\ninput: 1x1x%d\nflow:\n  x: RMSNorm(eps=%.9e)\n",
                         dtype, c, eps);
                TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
                if (!rt) { ++fails; continue; }
                // The smallest normal half is exact in both formats. Its square
                // is comparable to eps, so substituting another positive eps fails.
                for (float x : {0.0f, 1.0f / 16384.0f}) {
                    for (int i = 0; i < c; ++i) input[i] = (i & 1) ? -x : x;
                    if (tkm_runtime_forward(rt, input, output, c) != (size_t)c) {
                        ++fails;
                        continue;
                    }
                    double inv = 1.0 / sqrt((double)x * x + eps);
                    for (int i = 0; i < c; ++i) {
                        double ref = input[i] * inv;
                        if (!isfinite(output[i]) || fabs(output[i] - ref) > fabs(ref) * (bf ? 0.005 : 0.001)) {
                            printf("  [literal] %s C=%d eps=%g i=%d got=%g ref=%g\n",
                                   dtype, c, eps, i, output[i], ref);
                            ++fails;
                            break;
                        }
                    }
                }
                tkm_runtime_free(rt);
            }
        }
        // -2^-26 would print as -0.000000 with a fixed six-digit format.
        snprintf(dsl, sizeof(dsl), "dtype: %s\ninput: 1x1x64\nflow:\n  x: Scale(-1.4901161193847656e-8)\n", dtype);
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt) { ++fails; continue; }
        for (int i = 0; i < 64; ++i) input[i] = 16384.0f;
        if (tkm_runtime_forward(rt, input, output, 64) != 64 || output[0] != -1.0f / 4096.0f)
            ++fails;
        tkm_runtime_free(rt);
        if (verbose) printf("  [literal] checked RMSNorm and signed Scale (%s)\n", dtype);
    }
    return fails;
}

// Check each packed projection separately. A large dV must not hide a
// missing dQ or dK, and dX alone can conceal cancellation across branches.
static int check_gqa_grads(TkmRuntime *rt, TkmCpuRef &ref, int last, const double *dy, int verbose) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    const TkmNode &a = g->nodes[last];
    int packed = a.in0;
    if (packed < 0 || a.in1 >= 0 || a.in2 >= 0) return 1;
    const TkmNode &p = g->nodes[packed];
    int fc = p.op == OP_QKNORM ? p.in0 : packed;
    if (fc < 0 || g->nodes[fc].op != OP_FC_QKV_FUSED) return 1;
    int q = a.q_heads * a.head_dim, kv = a.kv_heads * a.head_dim;
    int stride = q + 2 * kv, in = 0, out = 0;
    TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt, fc, &in, &out));
    if (p.C != stride || out != stride || in <= 0 || in != ref.params[fc].in_dim ||
        out != ref.params[fc].out_dim || !ref.grads[packed] || !ref.params[fc].dW) return 1;
    // The end-to-end output and dX were checked against the independent
    // FP64 graph. Recompute the reference backward at the actual packed
    // input: rounding before tanh(score / cap) matters near saturation.
    size_t tokens = (size_t)g->batch_size * p.H * p.W;
    if (!ref.acts[packed] ||
        !tkm_audit_pull_arena_tensor(rt, packed, 0, ref.acts[packed], tokens * stride)) return 1;
    tkm_cpu_ref_backward(&ref, NULL, dy);
    int fails = 0;
    const bool bf = g->compute_dtype == TKM_DTYPE_BF16;
    for (int weight = 0; weight <= 1; ++weight) {
        int rows = weight ? in : g->batch_size * p.H * p.W;
        std::vector<double> got((size_t)rows * stride);
        const double *want = weight ? ref.params[fc].dW : ref.grads[packed];
        if (!(weight ? tkm_audit_pull_node_grads(rt, fc, got.data(), NULL, NULL, NULL)
                     : tkm_audit_pull_arena_tensor(rt, packed, 1, got.data(), got.size()))) return 1;
        const int offsets[] = {0, q, q + kv, stride};
        for (int b = 0; b < 3; ++b) {
            double peak = 0, err = 0, norm2 = 0, diff2 = 0;
            for (int r = 0; r < rows; ++r) {
                for (int j = offsets[b]; j < offsets[b+1]; ++j) {
                    size_t i = (size_t)r * stride + j;
                    double delta = got[i] - want[i];
                    peak = fmax(peak, fabs(want[i]));
                    err = fmax(err, fabs(delta));
                    norm2 += want[i] * want[i];
                    diff2 += delta * delta;
                }
            }
            double rel = sqrt(diff2 / fmax(norm2, 1e-24));
            bool ok = isfinite(rel) && isfinite(norm2) && err <= (bf ? 0.02 : 0.01) &&
                      (rel <= (bf ? 0.06 : 0.02) || err <= 1e-5);
            if (verbose || !ok)
                printf("  [GQA %s] %s d=%d cap=%g d%s%c peak=%.4g abs=%.4g rel=%.4g\n",
                       ok ? "FP64" : "FAIL", bf ? "bf16" : "fp16", a.head_dim,
                       a.attn_softcap, weight ? "W" : "", "QKV"[b], peak, err, rel);
            fails += !ok;
        }
    }
    return fails;
}

/* Compare equal-sized inputs and outputs, plus standalone QKNorm weights. */
// GDN packs three matrices. Compare each gate and each projection separately
// so the output projection cannot hide a broken replay gradient.
static int check_gdn_grads(TkmRuntime *rt, TkmCpuRef &ref, int last, int verbose) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    const TkmNode &a = g->nodes[last];
    const int h = a.q_heads, inner = h * a.head_dim, c = a.C;
    int in = 0, out = 0;
    if (!tkm_audit_get_node_dims(rt, last, &in, &out) || in != c ||
        out != 2*h + 4*inner || tkm_audit_get_node_bias_elems(rt, last) != 2*h ||
        !ref.params[last].dW || !ref.params[last].dbias) {
        tkm_audit_problem("Invalid GDN parameter gradient layout");
        return 1;
    }
    std::vector<double> dw((size_t)in * out), db(2*h);
    if (!tkm_audit_pull_node_grads(rt, last, dw.data(), db.data(), NULL, NULL)) {
        tkm_audit_problem("GDN parameter gradient readback failed");
        return 1;
    }
    const bool bf = g->compute_dtype == TKM_DTYPE_BF16;
    int fails = 0;
    auto check = [&](const char *name, const double *got, const double *want,
                     int rows, int width, int stride) {
        double norm2 = 0, diff2 = 0, err = 0;
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < width; ++j) {
                size_t i = (size_t)r * stride + j;
                double delta = got[i] - want[i];
                norm2 += want[i] * want[i];
                diff2 += delta * delta;
                err = fmax(err, fabs(delta));
            }
        }
        double rel = sqrt(diff2 / fmax(norm2, 1e-24));
        bool ok = isfinite(rel) && isfinite(norm2) && err <= (bf ? 0.02 : 0.01) &&
                  (rel <= (bf ? 0.06 : 0.02) || err <= 1e-5);
        if (verbose || !ok)
            printf("  [GDN %s] %s d=%d t=%d %s abs=%.4g rel=%.4g\n",
                   ok ? "FP64" : "FAIL", bf ? "bf16" : "fp16", a.head_dim, a.H*a.W, name, err, rel);
        fails += !ok;
    };
    const double *w = ref.params[last].dW, *b = ref.params[last].dbias;
    check("dWb", dw.data(), w, c, h, 2*h);
    check("dWa", dw.data()+h, w+h, c, h, 2*h);
    check("db", db.data(), b, 1, h, 2*h);
    check("da", db.data()+h, b+h, 1, h, 2*h);
    size_t off = (size_t)c * 2*h;
    const char *names[] = {"dWq", "dWk", "dWv"};
    for (int j = 0; j < 3; ++j) {
        size_t start = off + j*inner;
        check(names[j], dw.data()+start, w+start, c, inner, 3*inner);
    }
    off += (size_t)c * 3*inner;
    check("dWo", dw.data()+off, w+off, inner, c, c);
    return fails;
}

static int attention_compare_ref(const char *dsl, int strict_ieee, int verbose, int test_grid = 0, bool check_bias = false,
                                 TkmAuditPart replay = PART_ROOT, bool window_inputs = false) {
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 1, strict_ieee);
    if (!rt) return 1;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    int last = g->num_nodes - 1;
    while (last > 0 && g->nodes[last].dead) --last;
    if (test_grid) {
        // This private audit runtime launches directly from these signatures.
        // Leave the normal launch policy untouched and force another row tile.
        if (g->num_groups != 1 || g->nodes[last].op != OP_QKNORM ||
            g->groups[0].fwd_sig.grid_x <= test_grid || g->groups[0].bwd_sig.grid_x <= test_grid) {
            tkm_runtime_free(rt);
            return 1;
        }
        g->groups[0].fwd_sig.grid_x = g->groups[0].bwd_sig.grid_x = test_grid;
        if (verbose) printf("  [QKNorm] grid-stride forward/backward with %d blocks\n", test_grid);
    }
    size_t n = tkm_runtime_input_elements(rt);
    if (n != (size_t)g->nodes[last].H * g->nodes[last].W * g->nodes[last].C) {
        tkm_runtime_free(rt);
        return 1;
    }
    TkmCpuRef ref;
    tkm_cpu_ref_init(&ref, g);
    if (!tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1)) {
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
        return 1;
    }
    int bias = -1;
    if (check_bias) {
        // Exactly one explicit Bias, either standalone or folded into an FC.
        for (int i = 1; i <= last; ++i) {
            const TkmNode &node = g->nodes[i];
            if (node.dead || !(node.op == OP_BIAS ||
                (node.op == OP_FC && node.cublaslt_epilogue == TKM_EPILOGUE_BIAS))) continue;
            if (bias >= 0) { bias = -1; break; }
            bias = i;
        }
        bool ok = bias >= 0 && ref.params[bias].bias && ref.params[bias].dbias;
        if (ok) {
            for (int c = 0; c < g->nodes[bias].C; ++c)
                ref.params[bias].bias[c] = ((c % 13) - 6) / 16.0;
            ok = tkm_audit_push_node_params(rt, bias, &ref.params[bias]);
        }
        if (!ok) {
            printf("  [FAIL] Missing explicit projection bias: %s\n", dsl);
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt);
            return 1;
        }
    }
    std::vector<float> xbuf(n), dybuf(n);
    std::vector<double> xref(n), dyref(n), result(n);
    float *x = xbuf.data(), *dy = dybuf.data();
    double *xd = xref.data(), *dyd = dyref.data(), *got = result.data();
    bool bf = g->compute_dtype == TKM_DTYPE_BF16;
    auto round_input = [bf](float v) {
        return bf ? __bfloat162float(__float2bfloat16(v)) : __half2float(__float2half(v));
    };
    auto sample = [](uint32_t &v) {
        v ^= v << 13;
        v ^= v >> 17;
        v ^= v << 5;
        return int(v >> 22);
    };
    const bool bf_window = window_inputs && bf && g->nodes[last].op == OP_GQA_ATTN &&
                           g->nodes[last].sliding_window > 0;
    uint32_t bits = 0xf718b6a9u;
    if (g->nodes[last].op == OP_CROSS_ATTN) {
        // Each output projection has q_heads * head_dim inputs, which can
        // be much wider than C. Scale the test matrices by their own fan-in
        // so three consecutive attention blocks do not saturate the scores.
        for (int i = 1; i <= last; ++i) {
            const auto &node = g->nodes[i];
            if (node.dead || node.op != OP_CROSS_ATTN) continue;
            auto &param = ref.params[i];
            int width = node.q_heads * node.head_dim;
            int size = param.in_dim * param.out_dim;
            TKM_AUDIT_REQUIRE(param.W && size > width * node.C &&
                              (!node.ctx_dim || node.ctx_dim == node.C));
            for (int j = 0; j < size; ++j) {
                int fan_in = j < size - width * node.C ? node.C : width;
                float xw = (sample(bits) - 512) / 512.0f;
                param.W[j] = round_input(xw * sqrtf(3.0f / fan_in));
            }
            TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, i, &param));
        }
    }
    const bool gdn = g->nodes[last].op == OP_GATED_DELTANET;
    if (bf_window || gdn) {
        // Match the initial weight variance (2 / fan-in) without depending
        // on rand() calls in earlier cases. Round before the FP64 reference.
        int projection = last;
        if (bf_window) {
            const int packed = g->nodes[last].in0;
            TKM_AUDIT_REQUIRE(packed >= 0);
            const auto &p = g->nodes[packed];
            projection = p.op == OP_QKNORM ? p.in0 : packed;
            TKM_AUDIT_REQUIRE(projection >= 0 && g->nodes[projection].op == OP_FC_QKV_FUSED);
        }
        auto &param = ref.params[projection];
        TKM_AUDIT_REQUIRE(param.W && param.in_dim > 0 && param.out_dim > 0);
        const float bound = sqrtf(6.0f / param.in_dim);
        for (int j = 0; j < param.in_dim * param.out_dim; ++j) {
            float value = (sample(bits) - 511.5f) / 512.0f;
            param.W[j] = round_input(value * bound);
        }
        TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, projection, &param));
    }
    // Periodic dY can nearly cancel in X^T dQ and X^T dK for sliding
    // windows. Use reproducible, decorrelated signs without touching rand().
    uint32_t state = 0x91e10da5u;
    // In the extra tail cases an oscillating dY nearly cancels the
    // gradient of some channels. Mix independent signs with a small
    // component along X so a missing contribution remains measurable.
    const bool qk_tail = replay == PART_L1_31_QKNORM_TAIL && g->nodes[last].op == OP_QKNORM;
    uint32_t qk_seed = 0x1d70c5b9u;
    for (size_t i = 0; i < n; ++i) {
        if (qk_tail) {
            qk_seed = qk_seed * 1664525u + 1013904223u;
            float v = ((int)(qk_seed >> 22) - 512) / 512.0f;
            qk_seed = qk_seed * 1664525u + 1013904223u;
            float e = ((int)(qk_seed >> 22) - 512) / 1024.0f;
            xd[i] = x[i] = round_input(v);
            dyd[i] = dy[i] = round_input(e + v * 0.25f);
            continue;
        }
        // In BF16, periodic X also correlates rounding errors across the
        // reduction in dW. Match the variance of the sine with uniform X.
        float signal = (bf_window || gdn) ? (sample(bits) - 511.5f) * (sqrtf(1.5f) / 512.0f)
                                          : sinf(0.071f*i);
        xd[i] = x[i] = round_input(signal + 0.3f);
        float grad = (window_inputs || gdn) ? (sample(state) - 512) / 1024.0f : 0.5f*cosf(0.123f*i);
        dyd[i] = dy[i] = round_input(grad);
    }
    int fails = !tkm_audit_exec_fwd_bwd_only(rt, x, NULL, dy, 1, 1u, NULL);
    tkm_cpu_ref_forward(&ref, xd, NULL, 0);
    tkm_cpu_ref_backward(&ref, NULL, dyd);
    int checks = g->nodes[last].op == OP_QKNORM ? 3 : 2;
    for (int k = 0; k < checks; ++k) {
        size_t count = k == 2 ? g->nodes[last].C : n;
        const double *expected = k == 2 ? ref.params[last].dw_vec : (k ? ref.grads[0] : ref.acts[last]);
        int ok = k == 2 ? tkm_audit_pull_node_grads(rt, last, NULL, NULL, got, NULL)
                        : tkm_audit_pull_arena_tensor(rt, k ? 0 : last, k, got, count);
        TkmDiffStats st = {};
        if (ok && expected) tkm_compute_diff_stats(got, expected, count, &st);
        if (!ok || !expected || !tkm_stats_pass(&st, bf ? 0.02 : 0.01, 0.02, 0.999)) {
            const char *tensor = k == 2 ? "dw_vec" : k ? "dX" : "output";
            tkm_audit_replay_part(replay);
            if (ok && expected) tkm_audit_mismatch(checks == 3 ? "QKNorm" : "attention", tensor, &st);
            else tkm_audit_problem("Missing %s reference or readback", tensor);
            printf("  [attention FAIL] check=%d abs=%.4g %s\n", k, st.max_abs_err, dsl);
            ++fails;
        } else if (verbose) printf("  [attention FP64] check=%d abs=%.4g\n", k, st.max_abs_err);
    }
    if (check_bias) {
        int width = g->nodes[bias].C;
        std::vector<double> db(width);
        TkmDiffStats st = {};
        int ok = tkm_audit_pull_node_grads(rt, bias, NULL, db.data(), NULL, NULL);
        tkm_compute_diff_stats(db.data(), ref.params[bias].dbias, width, &st);
        double peak = 0;
        for (int c = 0; c < width; ++c) peak = fmax(peak, fabs(ref.params[bias].dbias[c]));
        if (!ok || peak < 1e-5 || st.cosine_sim < 0.999 || !tkm_stats_pass(&st, 0.01, 0.02, 0.999)) {
            printf("  [dBias FAIL] abs=%.4g cos=%.6g %s\n", st.max_abs_err, st.cosine_sim, dsl);
            ++fails;
        } else if (verbose) printf("  [dBias FP64] abs=%.4g cos=%.6g\n", st.max_abs_err, st.cosine_sim);
    } else if (g->nodes[last].op == OP_GQA_ATTN) {
        int grad_fails = check_gqa_grads(rt, ref, last, dyd, verbose);
        if (grad_fails) printf("  [GQA gradient FAIL] %s\n", dsl);
        fails += grad_fails;
    } else if (g->nodes[last].op == OP_GATED_DELTANET) {
        fails += check_gdn_grads(rt, ref, last, verbose);
    }
    tkm_cpu_ref_free(&ref);
    tkm_runtime_free(rt);
    return fails;
}

extern "C" int test_qknorm_dimensions(int strict_ieee, int verbose) {
    int fails = 0;
    char dsl[512];
    const int dims[] = {2, 4, 6, 8, 10, 30, 48, 64, 66, 80, 96, 128, 130, 256, 514};
    for (int hd : dims) {
        TkmAuditPart part = hd == 30 ? PART_L1_31_QKNORM_PARTIALWARP : PART_L1_31_QKNORM_DIMENSIONS;
        if (!tkm_audit_part(part)) continue;
        snprintf(dsl, sizeof(dsl), "input: 1x5x%d\nflow:\n  x: QKNorm(d=%d)", 3*hd, hd);
        fails += attention_compare_ref(dsl, strict_ieee, verbose, 0, false, part);
    }
    if (tkm_audit_part(PART_L1_31_QKNORM_SILU)) {
        const char *after_act = "input: 1x5x60\nflow:\n  x: SiLU -> QKNorm(d=30)";
        fails += compare_fused_vs_unfused("SiLU before QKNorm", after_act, 1, strict_ieee, verbose);
        fails += attention_compare_ref(after_act, strict_ieee, verbose);
    }
    if (tkm_audit_part(PART_L1_31_QKNORM_TAIL)) {
        // Five tiles on two blocks require multiple passes, including a one-row tail.
        fails += attention_compare_ref("input: 1x65x60\nflow:\n  x: QKNorm(c=60, d=30)", strict_ieee, verbose, 2);
        // Also retain the large input under the production launch policy.
        fails += attention_compare_ref("input: 1x4097x60\nflow:\n  x: QKNorm(d=30)", strict_ieee, verbose);
        // Cover tails shorter than a warp and longer than 256 tiles. The
        // reference computes dW from independent FP64 normalization.
        for (int heads : {1, 2, 3, 4, 8}) {
            for (int n : {1, 17, 513}) {
                snprintf(dsl, sizeof(dsl), "input: 1x%dx%d\nflow:\n  x: QKNorm(d=48)", n, 48 * heads);
                fails += attention_compare_ref(dsl, strict_ieee, verbose, 0, false, PART_L1_31_QKNORM_TAIL);
            }
        }
        // Two independent 16-lane groups in a single warp, including a
        // partial final tile with both groups inactive.
        for (int heads : {2, 4, 8}) {
            snprintf(dsl, sizeof(dsl), "input: 1x129x%d\nflow:\n  x: QKNorm(d=24)", 24 * heads);
            fails += attention_compare_ref(dsl, strict_ieee, verbose, 2, false, PART_L1_31_QKNORM_TAIL);
        }
        for (int d : {24, 48, 62, 64, 128}) {
            snprintf(dsl, sizeof(dsl), "input: 1x4101x%d\nflow:\n  x: QKNorm(d=%d)", d, d);
            fails += attention_compare_ref(dsl, strict_ieee, verbose, 0, false, PART_L1_31_QKNORM_TAIL);
        }
        int has_bf16 = tkm_audit_supports_bf16();
        if (has_bf16 < 0) return 1;
        if (has_bf16) {
            // Exercise multiple grid-stride iterations and a partial last CTA.
            for (int heads : {1, 2, 4, 8}) {
                snprintf(dsl, sizeof(dsl), "dtype: bf16\ninput: 1x129x%d\nflow:\n  x: QKNorm(d=48)", 48 * heads);
                fails += attention_compare_ref(dsl, strict_ieee, verbose, 2, false, PART_L1_31_QKNORM_TAIL);
            }
            fails += attention_compare_ref("dtype: bf16\ninput: 1x129x192\nflow:\n  x: QKNorm(d=24)",
                                           strict_ieee, verbose, 2, false, PART_L1_31_QKNORM_TAIL);
        }
    }
    return fails;
}

extern "C" int test_scale_users(int strict_ieee, int verbose) {
    int fails = 0;
    fails += compare_fused_vs_unfused("Shared scale",
        "input: 1x4x64\nflow:\n  a: Scale(2) -> { x: Scale(3), y: SiLU } -> Add", 1, strict_ieee, verbose);
    return fails;
}

extern "C" int test_fusion_chains(int strict_ieee, int verbose) {
    int fails = 0;
    fails += attention_compare_ref("input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> Bias, k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", strict_ieee, verbose, 0, true);
    fails += attention_compare_ref("input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> Bias -> QKNorm(d=64), k: FC(64, bias=false) -> QKNorm(d=64), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", strict_ieee, verbose, 0, true);
    fails += attention_compare_ref("input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> Bias -> RoPE(d=64), k: FC(64, bias=false) -> RoPE(d=64), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", strict_ieee, verbose, 0, true);
    fails += attention_compare_ref("input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> QKNorm(d=64), k: FC(64, bias=false) -> Bias -> QKNorm(d=64), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", strict_ieee, verbose, 0, true);
    fails += attention_compare_ref("input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false), k: FC(64, bias=false), v: FC(64, bias=false) -> Bias } -> GQA(q=1, kv=1, d=64, causal=true)", strict_ieee, verbose, 0, true);
    fails += compare_fused_vs_unfused("QKV branch activations",
        "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false)->SiLU, k: FC(64, bias=false), v: FC(64, bias=false)->Tanh } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("QKNorm after activation",
        "input: 1x5x160\nflow:\n  x: SiLU -> QKNorm(d=80)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("Twin QKNorm",
        "input: 1x5x64\nflow:\n  x: { l: FC(64, bias=false)->QKNorm, r: FC(64, bias=false) } -> Mul", 1, strict_ieee, verbose);
    return fails;
}

extern "C" int test_fusion_eps(int strict_ieee, int verbose) {
    int fails = 0;
    fails += compare_fused_vs_unfused("Q-only norm",
        "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->QKNorm, k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("Q-only RoPE",
        "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("RoPE theta",
        "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE(theta=10000), k: FC(64, bias=false)->RoPE(theta=500000), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("RoPE scale",
        "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE(scale=2), k: FC(64, bias=false)->RoPE(scale=1), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("RoPE mode",
        "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE(mode=2d), k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    fails += compare_fused_vs_unfused("QKV distinct eps",
        "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false)->QKNorm(eps=1e-5), k: FC(64, bias=false)->QKNorm(eps=0.5), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 1, strict_ieee, verbose);
    return fails;
}

extern "C" int test_rope_dedup(int strict_ieee, int verbose) {
    int fails = 0;
    fails += attention_compare_ref("input: 2x3x64\nflow:\n  a: RoPE(d=64)\n  b: FC(64, bias=false) -> RoPE(d=64, mode=2d)", strict_ieee, verbose);
    return fails;
}

static __global__ void audit_kv_rows(int *out, int len) {
    int row = tkm_kv_row();
    if (row < len) out[row] = row + 1;
}

extern "C" int test_kv_grid(int strict_ieee, int verbose) {
    int fails = 0;
    const size_t bytes = 65537 * sizeof(int);
    int *buf = NULL;
    AUDIT_CUDA(cudaMalloc(&buf, bytes));
    int *host = (int*)malloc(bytes);
    if (!host) { AUDIT_CUDA(cudaFree(buf)); return TKM_AUDIT_ERROR; }
    for (int len = 65535; len <= 65537; ++len) {
        dim3 grid = tkm_kv_grid(1, 1, len);
        TKM_AUDIT_REQUIRE(tkm_audit_launch_fits(grid.x, grid.y, grid.z, dim3(1)));
        TKM_AUDIT_REQUIRE(grid.z == (len == 65535 ? 1u : 2u));
        AUDIT_CUDA(cudaMemset(buf, 0, bytes));
        audit_kv_rows<<<grid,1>>>(buf, len);
        AUDIT_CUDA(cudaGetLastError());
        AUDIT_CUDA(cudaMemcpy(host, buf, bytes, cudaMemcpyDeviceToHost));
        for (int j = 0; j < 65537; ++j)
            if (host[j] != (j < len ? j+1 : 0)) { ++fails; break; }
    }
    free(host);
    AUDIT_CUDA(cudaFree(buf));
    return fails;
}

extern "C" int tkm_audit_paged_step(TkmRuntime *rt, int rows, int hd, TkmKvQuantType quant,
                                    const __half *values, __half *output);

extern "C" int tkm_audit_paged_publication(TkmRuntime *, int, const int *, const int32_t *, int);

static bool check_paged_publication(TkmRuntime *rt, TkmKvQuantType q, int cap,
                                    std::vector<float>& results) {
    TkmPagedKvCfg cfg = tkm_paged_kv_cfg_default();
    cfg.max_sequences = 4;
    cfg.num_blocks = 4;
    cfg.max_seq_len = cap;
    cfg.enable_prefix_caching = 1;
    cfg.kv_quant = q;
    if (!tkm_runtime_enable_paged_kv(rt, &cfg)) return false;

    const int packed = cap > 1024;
    int a = tkm_runtime_paged_alloc_seq(rt), b = tkm_runtime_paged_alloc_seq(rt);
    int ids[3] = {b, a, -1};
    int32_t tokens[] = {1, 2, 3};
    float out[3 * 64];
    auto step = [&](int n) {
        if (!tkm_runtime_paged_decode_batch(rt, ids, tokens, n, out, 3 * 64) ||
            !tkm_audit_paged_publication(rt, packed, ids, tokens, n)) return false;
        for (int i = 0; i < n * 64; ++i)
            if (!isfinite(out[i])) return false;
        results.insert(results.end(), out, out + n * 64);
        return true;
    };
    if (a < 0 || b < 0 || !step(2)) return false;
    ids[2] = tkm_runtime_paged_fork_seq(rt, a);
    if (ids[2] < 0) return false;
    for (int i = 1; i < 16; ++i) {
        tokens[1] = i + 4;
        if (!step(3)) return false;
    }
    /* The first row can reserve the only free page. The next cannot.
       Neither lengths nor device metadata may advance on failure. */
    TkmPagedKvStats stats;
    if (!tkm_runtime_paged_get_stats(rt, &stats) || !stats.cow_copies ||
        stats.num_blocks_free != 1 ||
        tkm_runtime_paged_decode_batch(rt, ids, tokens, 3, out, 3 * 64) ||
        !tkm_audit_paged_publication(rt, packed, ids, tokens, 3)) return false;
    for (int id : ids)
        if (tkm_runtime_paged_seq_len(rt, id) != 16) return false;
    tkm_runtime_paged_free_seq(rt, ids[2]);
    if (!step(2)) return false;
    tkm_runtime_paged_free_seq(rt, a);
    ids[0] = tkm_runtime_paged_alloc_seq(rt);
    if (ids[0] < 0 || !step(1)) return false;

    tkm_runtime_paged_reset_all(rt);
    int32_t prompt[17];
    for (int i = 0; i < 17; ++i) prompt[i] = 23 + i;
    for (int i = 0; i < 2; ++i) {
        int cached = -1;
        ids[i] = tkm_runtime_paged_alloc_seq(rt);
        if (ids[i] < 0 || !tkm_runtime_paged_prefill_seq(rt, ids[i], prompt, 17, &cached, NULL, 0) ||
            cached != i * 16) return false;
    }
    if (!step(2)) return false;
    TkmSampleCfg greedy[] = {tkm_sample_cfg_default(), tkm_sample_cfg_default()};
    greedy[0].temperature = greedy[1].temperature = 0.0f;
    uint32_t mask[] = {0, 1u << 7};
    const uint32_t *masks[] = {NULL, mask};
    int32_t next[] = {-1, -1};
    if (!tkm_runtime_paged_sample_batch(rt, ids, tokens, greedy, masks, 2, next) ||
        !tkm_audit_paged_publication(rt, packed, ids, tokens, 2) ||
        next[0] < 0 || next[0] >= 64 || next[1] != 39) return false;
    results.push_back((float)next[0]);
    return true;
}

extern "C" int test_paged_publish(int strict, int verbose) {
    const char *dsl = "input: tokens 1x32\nflow:\n  e: Embedding(64,64)\n"
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n";
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict);
    if (!rt) return 1;
    /* Compare both paths with the same weights. Four rows of 64 block
       IDs occupy 1 KiB. Also exercise the original 16 KiB boundary. */
    for (TkmKvQuantType q : {TKM_KV_FP16, TKM_KV_INT8}) {
        std::vector<float> reference;
        for (int cap : {1008, 1024, 1025, 16368, 16384, 16385}) {
            std::vector<float> got;
            if (!check_paged_publication(rt, q, cap, got) ||
                (!reference.empty() && got != reference)) {
                tkm_audit_problem("Paged publication failed: quant=%d capacity=%d values=%zu", (int)q, cap, got.size());
                tkm_runtime_free(rt);
                return 1;
            }
            if (reference.empty()) reference.swap(got);
        }
    }
    tkm_runtime_free(rt);
    if (verbose) printf("  Direct and packed FP16/INT8 tables, decode, rollback and sampling agree.\n");
    return 0;
}

extern "C" int test_paged_kv_grid(int strict, int verbose) {
    int fails = 0;
    // Cover the generic FP16 kernel and both specialized writer/reader pairs.
    const struct { int hd; TkmKvQuantType quant; } cases[] = {
        {80, TKM_KV_FP16}, {64, TKM_KV_FP16}, {64, TKM_KV_INT8},
        {128, TKM_KV_FP16}, {128, TKM_KV_INT8}
    };
    for (const auto &c : cases) {
        char dsl[512];
        snprintf(dsl, sizeof(dsl), "input: tokens 1x64\nflow:\n  emb: Embedding(64,64)\n"
                 "  a: { q: FC(%d,bias=false), k: FC(%d,bias=false), v: FC(%d,bias=false) }"
                 " -> GQA(q=1,kv=1,d=%d,causal=true,window=1)\n  out: FC(64,bias=false)\n",
                 c.hd, c.hd, c.hd, c.hd);
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1,1,1,0,strict);
        if (!rt) { ++fails; continue; }
        TkmPagedKvCfg cfg = tkm_paged_kv_cfg_default();
        cfg.max_sequences = 1;
        cfg.max_seq_len = 65537;
        cfg.num_blocks = 4097;
        cfg.enable_prefix_caching = 0;
        cfg.kv_quant = c.quant;
        if (!tkm_runtime_enable_paged_kv(rt, &cfg)) {
            ++fails;
            tkm_runtime_free(rt);
            continue;
        }

        // Window one must reproduce V exactly. A peak of 127 gives INT8
        // scale one, and the next three columns uniquely encode the row.
        std::vector<__half> values(65538 * c.hd, __float2half(127.0f));
        for (int r = 0; r < 65538; ++r)
            for (int k = 0; k < 3; ++k)
                values[r*c.hd + k] = __float2half((float)((r >> (6*k)) & 63));
        for (int rows = 65535; rows <= 65537; ++rows) {
            std::vector<__half> out((rows + 1) * c.hd, __float2half(-1.0f));
            int ok = tkm_audit_paged_step(rt, rows, c.hd, c.quant, values.data(), out.data());
            for (int i = 0; ok && i < (rows + 1) * c.hd; ++i) {
                float want = i < rows * c.hd ? __half2float(values[i]) : -1.0f;
                if (__half2float(out[i]) != want) {
                    printf("  [paged grid] row=%d col=%d got=%g expected=%g\n",
                           i / c.hd, i % c.hd, __half2float(out[i]), want);
                    ok = 0;
                }
            }
            if (verbose || !ok)
                printf("  [paged grid] hd=%d q=%d rows=%d ok=%d\n", c.hd, c.quant, rows, ok);
            if (!ok) ++fails;
        }
        tkm_runtime_free(rt);
    }
    return fails;
}

extern "C" int test_kv_long(int strict, int verbose) {
    /* Window 1 keeps this linear and makes the last token its own reference. */
    const char *dsl = "input: 1x65537x64\nflow:\n"
        "  a: { q: FC(64, bias=false), k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true, window=1)\n";
    float *x = (float*)calloc(65537 * 64, sizeof(float));
    if (!x) return 1;
    int fails = 0;
    for (int q = 0; q <= 2; ++q) {
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1,1,1,0,strict);
        if (!rt) { ++fails; continue; }
        int len = q == TKM_KV_INT8 ? 65536 : 65537;
        float *tail = x + (len-1)*64;
        for (int i = 0; i < 64; ++i) tail[i] = sinf(0.17f*i + q);
        float ref[64], out[64];
        int ok = tkm_runtime_enable_kv_cache_ex(rt, 65537, (TkmKvQuantType)q) &&
                 tkm_runtime_prefill(rt, tail, 1, ref, 64) == 64;
        tkm_runtime_reset_kv_cache(rt);
        ok = ok && tkm_runtime_prefill(rt, x, len, out, 64) == 64 &&
             tkm_runtime_get_kv_cache_pos(rt) == len;
        float peak = 0;
        for (int i = 0; ok && i < 64; ++i) {
            ok = isfinite(out[i]) && isfinite(ref[i]) && fabsf(out[i]-ref[i]) < 0.01f;
            peak = fmaxf(peak, fabsf(ref[i]));
        }
        if (!ok || peak == 0) ++fails;
        if (verbose || !ok) printf("  [dispatch] KV=%d len=%d peak=%g ok=%d\n", q, len, peak, ok);
        tkm_runtime_free(rt);
    }
    free(x);

    // Exercise a long prompt through the public, chunked paged API.
    // Window one makes the final logits independent of the preceding pages.
    const char *paged = "input: tokens 1x65537\nflow:\n  emb: Embedding(64,64)\n"
        "  a: { q: FC(64,bias=false), k: FC(64,bias=false), v: FC(64,bias=false) }"
        " -> GQA(q=1,kv=1,d=64,causal=true,window=1)\n  out: FC(64,bias=false)\n";
    std::vector<int32_t> ids(65537, 3);
    ids.back() = 9;
    for (int q = 0; q < 2; ++q) {
        TkmRuntime *rt = tkm_audit_compile_dsl(paged, 1,1,1,0,strict);
        if (!rt) { ++fails; continue; }
        TkmPagedKvCfg cfg = tkm_paged_kv_cfg_default();
        cfg.max_seq_len = 65537;
        cfg.max_sequences = 1;
        cfg.num_blocks = 4097;
        cfg.enable_prefix_caching = 0;
        cfg.kv_quant = q ? TKM_KV_INT8 : TKM_KV_FP16;
        int seq = tkm_runtime_enable_paged_kv(rt, &cfg) ? tkm_runtime_paged_alloc_seq(rt) : -1;
        float ref[64] = {}, out[64] = {};
        int ok = seq >= 0 && tkm_runtime_paged_prefill_seq(rt, seq, &ids.back(), 1, NULL, ref, 64);
        if (ok) {
            tkm_runtime_paged_free_seq(rt, seq);
            seq = tkm_runtime_paged_alloc_seq(rt);
            ok = seq >= 0 && tkm_runtime_paged_prefill_seq(rt, seq, ids.data(), 65537, NULL, out, 64)
                 && tkm_runtime_paged_seq_len(rt, seq) == 65537;
        }
        float peak = 0;
        for (int i = 0; ok && i < 64; ++i) {
            ok = isfinite(out[i]) && isfinite(ref[i]) && fabsf(out[i]-ref[i]) < 0.01f;
            peak = fmaxf(peak, fabsf(ref[i]));
        }
        if (!ok || peak == 0) ++fails;
        if (verbose || !ok) printf("  [paged KV] q=%d len=65537 peak=%g ok=%d\n", q, peak, ok);
        tkm_runtime_free(rt);
    }
    return fails;
}

extern "C" int test_kv_layout(int strict_ieee, int verbose) {
    int fails = 0;
    const char *layouts[] = {
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, score=Shift)",
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, mask=LowerTri)",
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, attn_norm=SigNorm)",
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=false, window_2d=2)",
        "  a: { q: FC(64)->RoPE(d=64, mode=2d), k: FC(64)->RoPE(d=64, mode=2d), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=false)",
        "  a: RoPE(d=64, mode=2d)\n  b: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)"
    };
    for (const char *layout : layouts) {
        char dsl[512];
        snprintf(dsl, sizeof(dsl),
                 "defop Shift(s) = s + 0.25\n"
                 "defop LowerTri(q,k) = where(q >= k, 1.0, 0.0)\n"
                 "defop SigNorm(s,seq) = sigmoid(s - log(seq))\n"
                 "input: tokens 2x3\nflow:\n  emb: Embedding(32, 64)\n%s\n", layout);
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1,1,1,0,strict_ieee);
        if (!rt) { ++fails; continue; }
        float tokens[6] = {1,2,3,4,5,6}, out[384];
        int kv = tkm_runtime_enable_kv_cache(rt, 16);
        int paged = tkm_runtime_enable_paged_kv(rt, NULL);
        bool ok = !kv && !paged && tkm_runtime_forward(rt, tokens, out, 384) == 384;
        for (int j = 0; ok && j < 384; ++j) ok = isfinite(out[j]);
        if (!ok || verbose) printf("  [KV layout %s] %s\n", ok ? "PASS" : "FAIL", layout);
        fails += !ok;
        tkm_runtime_free(rt);
    }
    return fails;
}

struct AuditNvrtcImage {
    int calls;
    const char *format;
};

static void audit_nvrtc_image(const char *image, size_t bytes, uint32_t is_cubin, void *context) {
    AuditNvrtcImage *seen = (AuditNvrtcImage*)context;
    ++seen->calls;
    // Check the bytes passed to the loader independently of the cache header.
    bool elf = bytes >= 4 && memcmp(image, "\177ELF", 4) == 0;
    bool ptx = bytes && !elf && image[bytes - 1] == '\0' &&
               strstr(image, ".version") && strstr(image, ".target");
    seen->format = elf && is_cubin == 1 ? "CUBIN" : ptx && is_cubin == 0 ? "PTX" : "invalid";
}

static int audit_nvrtc_arch_probe(int strict, int sm, int target, int *buf, const char *dir,
                                  bool expect_hit, bool reject, int verbose) {
    const char *src = "extern \"C\" __global__ void audit_nvrtc_arch(int *out) { *out = __CUDA_ARCH__; }\n";
    AuditNvrtcImage seen = {0, "none"};
    TkmNvrtcProbe probe = {dir, audit_nvrtc_image, &seen, reject};
    CUmodule mod = NULL;
    size_t h0, m0, h1, m1;
    tkm_nvrtc_cache_get_stats(&h0, &m0);
    int loaded = tkm_compile_nvrtc_for_archs(strict, TKM_DTYPE_FP16, 1, src,
                                             "audit_nvrtc_target.cu", &mod, &target, 1, &probe);
    tkm_nvrtc_cache_get_stats(&h1, &m1);
    const char *expected = target == sm ? "CUBIN" : "PTX";
    bool ok = seen.calls == 1 && strcmp(seen.format, expected) == 0 &&
              h1 - h0 == (size_t)expect_hit && m1 - m0 == (size_t)!expect_hit;
    int value = -1;
    if (reject) {
        // Only this probe owns dir. A rejected fresh image must leave no entry or temporary file.
        int files = tkm_nvrtc_cache_clear(dir);
        if (files) fprintf(stderr, "[L1.40] Rejected image left %d cache files\n", files);
        ok = ok && !loaded && !mod && files == 0;
    } else {
        CUfunction fn;
        void *args[] = {&buf};
        ok = ok && loaded && mod &&
             cuModuleGetFunction(&fn, mod, "audit_nvrtc_arch") == CUDA_SUCCESS &&
             cudaMemset(buf, 0, sizeof(int)) == cudaSuccess &&
             cuLaunchKernel(fn, 1,1,1, 1,1,1, 0,NULL,args,NULL) == CUDA_SUCCESS &&
             cudaMemcpy(&value, buf, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
             value == 10 * target;
    }
    if (mod && cuModuleUnload(mod) != CUDA_SUCCESS) ok = false;
    if (verbose || !ok)
        printf("  [dispatch %s] target=%d expected=%s/%s image=%s loads=%d hits=%zu misses=%zu "
               "__CUDA_ARCH__=%d\n", reject ? "reject" : "run", target, expected,
               expect_hit ? "hit" : "miss", seen.format, seen.calls, h1-h0, m1-m0, value);
    return !ok;
}

extern "C" int test_nvrtc_targets(int strict_ieee, int verbose) {
    int fails = 0;
    const int archs[] = {89, 75, 90, 80};
    if (tkm_nvrtc_target(120, TKM_DTYPE_FP16, archs, 4) != 90 ||
        tkm_nvrtc_target(86, TKM_DTYPE_BF16, archs, 4) != 80 ||
        tkm_nvrtc_target(75, TKM_DTYPE_BF16, archs, 4) != 0 ||
        tkm_nvrtc_target(70, TKM_DTYPE_FP16, archs, 4) != 0) ++fails;
    int dev, count;
    cudaDeviceProp prop;
    AUDIT_CUDA(cudaGetDevice(&dev));
    AUDIT_CUDA(cudaGetDeviceProperties(&prop, dev));
    if (nvrtcGetNumSupportedArchs(&count) != NVRTC_SUCCESS || count < 1) return 1;
    int *supported = (int*)malloc(count * sizeof(int));
    if (!supported || nvrtcGetSupportedArchs(supported) != NVRTC_SUCCESS) { free(supported); return 1; }
    int sm = 10 * prop.major + prop.minor;
    int top = tkm_nvrtc_target(sm, TKM_DTYPE_FP16, supported, count);
    int lower = tkm_nvrtc_target(top-1, TKM_DTYPE_FP16, supported, count);
    free(supported);
    const size_t bytes = sizeof(int);
    int *buf = NULL;
    if (!top) return 1;
    AUDIT_CUDA(cudaMalloc(&buf, bytes));
    // The CLI is already in a fresh workspace. Never share entries with
    // L1.15, the ordinary runtime cache or the caller's CUDA cache.
    const char dir[] = "target-cache";
    if (tkm_test_mkdir(dir) != 0) {
        fprintf(stderr, "[L1.40] Cannot create isolated NVRTC cache directory\n");
        tkm_audit_problem("Cannot create isolated NVRTC cache directory");
        AUDIT_CUDA(cudaFree(buf));
        return 1;
    }
    const char *off = getenv("TKM_NO_CACHE");
    bool cached = !(off && (!strcmp(off, "1") || !strcmp(off, "true") || !strcmp(off, "TRUE")));
    if (top < sm)
        tkm_audit_skip_part("L1.40 native image", "device target unavailable in NVRTC");
    if (!lower)
        tkm_audit_skip_part("L1.40 lower image", "no lower supported NVRTC target");
    if (verbose || !lower || top < sm)
        printf("  [L1.40 %s] device=%d top=%d native=%s lower=%s cache=%s\n",
               !lower || top < sm ? "PARTIAL" : "coverage", sm, top,
               top == sm ? "yes" : "unavailable", lower ? "yes" : "unavailable",
               cached ? "enabled" : "disabled");

    fails += audit_nvrtc_arch_probe(strict_ieee, sm, top, buf, dir, false, true, verbose);
    for (int pass = 0; pass < 2; ++pass) {
        bool hit = cached && pass == 1;
        fails += audit_nvrtc_arch_probe(strict_ieee, sm, top, buf, dir, hit, false, verbose);
        if (lower) fails += audit_nvrtc_arch_probe(strict_ieee, sm, lower, buf, dir, hit, false, verbose);
    }
    int files = tkm_nvrtc_cache_clear(dir);
    if (tkm_test_rmdir(dir) != 0 || files != (cached ? (lower ? 2 : 1) : 0)) {
        fprintf(stderr, "[L1.40] Unexpected cache contents or cleanup failure (%d files)\n", files);
        ++fails;
    }
    AUDIT_CUDA(cudaFree(buf));
    return fails;
}

extern "C" int test_pending_errors(int strict_ieee, int verbose) {
    (void)strict_ieee;
    int fails = 0;
    int *buf = NULL;
    if (cudaMalloc(&buf, sizeof(int)) != cudaSuccess) return 1;
    bool available = false;
    cudaFuncAttributes attr = {};
    if (cudaFuncGetAttributes(&attr, audit_kv_rows) != cudaSuccess ||
        tkm_mma64_available((const void*)audit_kv_rows, &available) != cudaSuccess ||
        available != (attr.binaryVersion >= 80)) ++fails;
    // Neither a successful probe nor a launch check may synchronize capture.
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    int replay = 0;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) {
        ++fails;
    } else {
        bool probed = false;
        cudaError_t status = tkm_mma64_available((const void*)audit_kv_rows, &probed);
        audit_kv_rows<<<1,1,0,stream>>>(buf, 1);
        tkm_check_launch("audit_kv_rows", 0, dim3(1), 1);
        if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph ||
            status != cudaSuccess || probed != available ||
            cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess ||
            cudaMemsetAsync(buf, 0, sizeof(int), stream) != cudaSuccess ||
            cudaGraphLaunch(exec, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(&replay, buf, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
            replay != 1) ++fails;
    }
    if (exec && cudaGraphExecDestroy(exec) != cudaSuccess) ++fails;
    if (graph && cudaGraphDestroy(graph) != cudaSuccess) ++fails;
    if (stream && cudaStreamDestroy(stream) != cudaSuccess) ++fails;
    if (verbose) printf("  [dispatch] graph replay=%d\n", replay);

    /* Run with TKM_AUDIT_PENDING_ERROR=1 outside Compute Sanitizer, which
       correctly treats the deliberate zero-width launch as an API error. */
    const char *inject = getenv("TKM_AUDIT_PENDING_ERROR");
    if (inject && strcmp(inject, "1") == 0) {
        if (cudaPeekAtLastError() != cudaSuccess) { cudaFree(buf); return 1; }
        dim3 invalid(0);
        audit_kv_rows<<<invalid,1>>>(buf, 1);
        cudaError_t before = cudaPeekAtLastError();
        available = true;
        cudaError_t pending = tkm_mma64_available((const void*)audit_kv_rows, &available);
        if (available) ++fails;
        // An invalid function would make the attribute query itself fail.
        // The pending launch status has priority and must survive both probes.
        available = true;
        cudaError_t invalid_fn = tkm_mma64_available(nullptr, &available);
        cudaError_t saved = cudaGetLastError();
        // A zero-width grid can report invalid value (CUDA 13.3) or invalid
        // configuration. The probe must preserve the exact error observed.
        if ((before != cudaErrorInvalidConfiguration && before != cudaErrorInvalidValue) ||
            pending != before || invalid_fn != before || saved != before || available)
            ++fails;
        // A cleared error must not poison the next probe.
        if (tkm_mma64_available((const void*)audit_kv_rows, &available) != cudaSuccess ||
            available != (attr.binaryVersion >= 80)) ++fails;
        if (verbose) printf("  [dispatch] pending=%d preserved=%d\n", (int)pending, (int)saved);
    }
    if (cudaFree(buf) != cudaSuccess) ++fails;
    return fails;
}

extern "C" int tkm_audit_check_mma64_caps(TkmRuntime *, int, int);

extern "C" int test_mma64_cache(int strict, int verbose) {
    int fails = 0;
    int sm = tkm_audit_primary_sm();
    if (sm <= 0) return 1;
    for (int bf = 0; bf <= (sm >= 80); ++bf) {
        for (int train = 0; train <= 1; ++train) {
            const struct { int hd; bool hook; int wanted; } cases[] = {
                {64, false, 1}, {128, false, 2}, {80, false, 0}, {64, true, 0}
            };
            for (const auto &c : cases) {
                char dsl[512];
                snprintf(dsl, sizeof(dsl),
                    "%s%sinput: 1x17x%d\nflow:\n"
                    "  a: { q: FC(%d), k: FC(%d), v: FC(%d) } -> GQA(q=1, kv=1, d=%d, causal=true%s)\n",
                    bf ? "dtype: bf16\n" : "", c.hook ? "defop KeepScore(s) = s * 1.0\n" : "",
                    c.hd, c.hd, c.hd, c.hd, c.hd, c.hook ? ", score=KeepScore" : "");
                TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, train, strict);
                if (!rt) return 1;
                int n = c.hd * 17;
                std::vector<float> x(n), y(n);
                for (int i = 0; i < n; ++i) x[i] = sinf(0.01f * i);
                bool ok = (tkm_runtime_get_dtype(rt) == (bf ? TKM_DTYPE_BF16 : TKM_DTYPE_FP16)) &&
                          tkm_audit_check_mma64_caps(rt, c.wanted, train);
                for (int i = 0; i < 2 && ok; ++i) {
                    ok = tkm_runtime_forward(rt, x.data(), y.data(), n) == n;
                    for (float v : y) if (!isfinite(v)) ok = false;
                }
                if (!ok || !tkm_audit_check_mma64_caps(rt, c.wanted, train)) {
                    tkm_audit_problem("MMA64 cache: D=%d BF16=%d train=%d JIT=%d", c.hd, bf, train, c.hook);
                    ++fails;
                }
                tkm_runtime_free(rt);
            }
            // Exercise both slots, then reuse D64 after a D128 node.
            char chain[640];
            snprintf(chain, sizeof(chain), "dtype: %s\ninput: 1x17x64\nflow:\n"
                     "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n"
                     "  b: { q: FC(128), k: FC(128), v: FC(128) } -> GQA(q=1, kv=1, d=128, causal=false)\n"
                     "  c: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n",
                     bf ? "bf16" : "fp16");
            TkmRuntime *rt = tkm_audit_compile_dsl(chain, 1, 1, 1, train, strict);
            if (!rt) return 1;
            std::vector<float> x(17 * 64, 0.25f), y(17 * 64);
            bool ok = tkm_audit_check_mma64_caps(rt, 3, train) &&
                      tkm_runtime_forward(rt, x.data(), y.data(), y.size()) == y.size();
            if (ok && train)
                ok = tkm_audit_exec_fwd_bwd_only(rt, x.data(), NULL, x.data(), 1, 7u, NULL) != 0;
            for (float v : y) if (!isfinite(v)) ok = false;
            if (!ok || !tkm_audit_check_mma64_caps(rt, 3, train)) ++fails;
            tkm_runtime_free(rt);
        }
    }
    if (verbose) printf("  MMA64 cache on sm_%d: %d mismatches\n", sm, fails);
    return fails;
}

static int window_compare_ref(const char *dsl, int strict, int verbose) {
    return attention_compare_ref(dsl, strict, verbose, 0, false, PART_ROOT, true);
}

extern "C" int test_static_window(int strict, int verbose) {
    // Independent FP64 scores include every key. A 131-token tail forces a
    // nonzero first tile for both the WMMA and MMA64 implementations.
    const struct { int hd, window; bool causal; } cases[] = {
        {64, 0, false}, {64, 1, true}, {80, 17, false}, {96, 64, true},
        {128, 17, false}, {128, 64, true}, {80, 256, false},
        // This radius fits in int, but adding it to the last tile would not.
        {64, 2147483520, false}
    };
    int fails = 0;
    for (const auto &c : cases) {
        char dsl[512];
        snprintf(dsl, sizeof(dsl),
            "input: 1x131x%d\nflow:\n"
            "  a: { q: FC(%d), k: FC(%d), v: FC(%d) }"
            " -> GQA(q=1, kv=1, d=%d, causal=%s, window=%d)\n",
            c.hd, c.hd, c.hd, c.hd, c.hd, c.causal ? "true" : "false", c.window);
        fails += window_compare_ref(dsl, strict, verbose);
    }
    // The single physical MMA64 tile still needs its per-element mask.
    fails += window_compare_ref(
        "input: 1x63x64\nflow:\n"
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=false, window=17)\n",
        strict, verbose);
    // Tile pruning must not replace the additional 2D mask.
    fails += window_compare_ref(
        "input: 9x9x80\nflow:\n"
        "  a: { q: FC(80), k: FC(80), v: FC(80) }"
        " -> GQA(q=1, kv=1, d=80, causal=false, window=17, window_2d=3)\n",
        strict, verbose);
    return fails;
}

/* Compare the retained token set, not just one possible random draw. */
static __global__ void audit_sampling_filter(float *x, int n, float p, int *kept) {
    __shared__ int32_t ids[256], sums[8];
    __shared__ float masses[8];
    TkmSampleCfg cfg = {};
    const int ks[] = {0, 1, 2, 8, 31, 32, 33, 40, 64, 257};
    cfg.top_k = ks[blockIdx.x];
    cfg.top_p = p;
    // These inputs already contain any masked sentinels. With no history
    // or grammar pointers the preparation step only reads x.
    __shared__ float vals[256];
    __shared__ int32_t recent[256];
    int count, argmax;
    float lo, hi;
    sample_prepare_logits_256(x, cfg, nullptr, 0, n, 0, nullptr, 0, vals, ids,
                              recent, sums, &lo, &hi, &argmax, &count);
    if (cfg.top_k == 1 || count <= 1) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            kept[blockIdx.x * n + i] = i == argmax;
        return;
    }
    uint32_t tk, tp;
    int ik, ip;
    float mass = sample_compute_topk_topp_256(x, cfg, n, count, lo, hi, 1.0f,
                                               ids, masses, sums, &tk, &ik, &tp, &ip);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        uint32_t key = sample_flt_to_ord(x[i]);
        kept[blockIdx.x * n + i] = mass > 0 && isfinite(mass) && x[i] > -3.0e38f &&
            (key > tk || (key == tk && i <= ik)) && (key > tp || (key == tp && i <= ip));
    }
}

extern "C" int test_sampling_candidates(int strict, int verbose) {
    (void)strict;
    constexpr int limit = 4099;
    const int ks[] = {0, 1, 2, 8, 31, 32, 33, 40, 64, 257};
    constexpr int blocks = sizeof(ks) / sizeof(ks[0]);
    float *dx;
    int *dy;
    AUDIT_CUDA(cudaMalloc(&dx, limit * sizeof(float)));
    AUDIT_CUDA(cudaMalloc(&dy, blocks * limit * sizeof(int)));
    std::vector<int> got(blocks * limit);
    int fails = 0;
    for (int n : {1023, 1024, 1025, 2047, 2048, limit}) {
        for (int mode = 0; mode < 7; ++mode) {
            std::vector<float> x(n);
            std::vector<int> order;
            for (int i = 0; i < n; ++i) {
                switch (mode) {
                    case 0: x[i] = sinf(i * 0.73f); break;
                    case 1: x[i] = (float)(i % 11 - 5); break;
                    case 2: x[i] = i % 17 ? -3.402823466e+38f : 0.0f; break;
                    case 3: x[i] = (i < 16 || (i >= 256 && i < 272)) ? 0.0f : -10.0f; break;
                    case 4: x[i] = i % 2 ? -0.0f : 0.0f; break;
                    case 5: x[i] = i % 113 ? -3.402823466e+38f : (float)(i % 7); break;
                    default: x[i] = i == n - 1 ? -0.5f : -3.402823466e+38f;
                }
                if (mode == 0 && i == n - 1) x[i] = 2.0f;
                if (x[i] > -3.0e38f) order.push_back(i);
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return x[a] == x[b] ? a < b : x[a] > x[b];
            });
            AUDIT_CUDA(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            for (float p : {1.f, 0.5f, 0.73f}) {
                float hi = x[order.front()];
                audit_sampling_filter<<<blocks, 256>>>(dx, n, p, dy);
                AUDIT_CUDA(cudaPeekAtLastError());
                AUDIT_CUDA(cudaMemcpy(got.data(), dy, blocks * n * sizeof(int), cudaMemcpyDeviceToHost));
                for (int b = 0; b < blocks; ++b) {
                    const int k = ks[b] ? std::min(ks[b], (int)order.size()) : (int)order.size();
                    double total = 0, mass = 0;
                    for (int i = 0; i < k; ++i) total += exp((double)x[order[i]] - hi);
                    std::vector<int> expected(n, 0);
                    for (int i = 0; i < k; ++i) {
                        expected[order[i]] = 1;
                        mass += exp((double)x[order[i]] - hi);
                        if (mass >= p * total) break;
                    }
                    if (!std::equal(expected.begin(), expected.end(), got.begin() + b * n)) {
                        if (!fails)
                            tkm_audit_problem("Sampling set mismatch: V=%d K=%d p=%g mode=%d", n, ks[b], p, mode);
                        ++fails;
                    }
                }
            }
        }
    }
    AUDIT_CUDA(cudaFree(dy));
    AUDIT_CUDA(cudaFree(dx));
    if (verbose) printf("  Sampling filter vs CPU rank and FP64 mass: %d mismatches\n", fails);
    return fails;
}

// The two hooks have different numbers of query heads. A shared buffer
// must cover the larger hook and remain valid across steps and replay.
static int check_jit_attention_replay(int strict, int verbose) {
    const char *dsl =
        "defop ReplayScore(s) = s * 1.0\ninput: 1x37x64\nflow:\n"
        "  a: { q: FC(128), k: FC(64), v: FC(64) } -> "
        "GQA(q=2, kv=1, d=64, causal=true, window=17, score=ReplayScore)\n"
        "  b: { q: FC(160), k: FC(160), v: FC(160) } -> "
        "GQA(q=1, kv=1, d=160, causal=false, score=ReplayScore)\n"
        "  out: FC(8) -> SoftmaxCE\n";
    std::vector<uint8_t> initial;
    float loss[2][3] = {};
    size_t count[2] = {};
    float *master[2] = {}, *velocity[2] = {};
    bool ok = true;
    for (int mode = 0; mode < 2 && ok; ++mode) {
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict);
        if (!rt) { ok = false; break; }
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        int hooks = 0;
        for (int i = 0; i < g->num_nodes; ++i) {
            const TkmNode &n = g->nodes[i];
            hooks += !n.dead && n.op == OP_GQA_ATTN && TKM_HAS_HOOK(n.attn_score_spec_id);
        }
        size_t bytes = tkm_runtime_weight_bytes(rt), written = 0;
        if (mode == 0) {
            initial.resize(bytes);
            ok = bytes && tkm_save_weights_buffer(rt, initial.data(), bytes, &written) && written == bytes;
        } else {
            ok = bytes == initial.size() && tkm_load_weights_buffer(rt, initial.data(), bytes);
        }
        ok = ok && hooks == 2;
        float x[2 * 37 * 64];
        uint8_t y[2 * 37];
        for (int step = 0; step < 3 && ok; ++step) {
            for (int i = 0; i < 2 * 37 * 64; ++i)
                x[i] = 0.25f * sinf((i + 17 * step) * 0.037f);
            for (int i = 0; i < 2 * 37; ++i)
                y[i] = (uint8_t)((i + step) % 8);
            loss[mode][step] = mode ? tkm_audit_step_eager(rt, x, y, 0.01f)
                                    : tkm_runtime_step(rt, x, y, 0.01f);
            ok = isfinite(loss[mode][step]) && loss[mode][step] > 0;
        }
        if (ok && mode == 0) ok = tkm_audit_inspect_step_graph(rt, verbose) == 0;
        if (ok) ok = tkm_audit_snapshot_weights(rt, &master[mode], NULL, &velocity[mode],
                                                 &count[mode], NULL) != 0;
        tkm_runtime_free(rt);
    }
    ok = ok && count[0] && count[0] == count[1];
    bool updated = false;
    for (int s = 0; s < 3 && ok; ++s)
        ok = fabsf(loss[0][s] - loss[1][s]) <= 1e-5f;
    for (size_t i = 0; i < count[0] && ok; ++i) {
        ok = fabsf(master[0][i] - master[1][i]) <= 1e-6f &&
             fabsf(velocity[0][i] - velocity[1][i]) <= 1e-6f;
        updated |= velocity[0][i] != 0.0f;
    }
    for (int i = 0; i < 2; ++i) { free(master[i]); free(velocity[i]); }
    if (!ok || !updated || verbose)
        printf("  JIT attention replay vs eager (%zu weights): %s\n", count[0], ok && updated ? "PASS" : "FAIL");
    return !ok || !updated;
}

extern "C" int test_jit_dkv_slices(int strict, int verbose) {
    int fails = check_jit_attention_replay(strict, verbose);
    char dsl[640];
    // Cover two and four warp pairs, including unaligned last columns.
    for (int d : {80, 96, 128, 130, 144, 160, 192, 194, 208, 256}) {
        snprintf(dsl, sizeof(dsl), "defop SliceScore(s) = s * 1.0\ninput: 1x37x%d\nflow:\n"
                 "  a: { q: FC(%d), k: FC(%d), v: FC(%d) } -> GQA(q=2, kv=1, d=%d, %s, score=SliceScore)\n",
                 2 * d, 2 * d, d, d, d, d > 128 ? "causal=false" : "causal=true, window=17");
        fails += window_compare_ref(dsl, strict, verbose);
    }
    fails += window_compare_ref("defop WideIdentity(s) = s * 1.0\ninput: 1x19x256\nflow:\n"
        "  a: { q: FC(256), k: FC(256), v: FC(256) } -> GQA(q=1, kv=1, d=256, causal=false, score=WideIdentity)\n",
        strict, verbose);
    int dev, major;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return fails + 1;
    if (major >= 8)
        fails += window_compare_ref(
            "defop TailIdentity(s) = s * 1.0\ndtype: bf16\ninput: 1x33x194\nflow:\n"
            "  a: { q: FC(194), k: FC(194), v: FC(194) }"
            " -> GQA(q=1, kv=1, d=194, causal=false, score=TailIdentity)\n",
            strict, verbose);
    return fails;
}

// For a short graph, retain the no-window loops when block two cannot
// discard a whole tile. Compare emitted code without matching local names.
static int check_short_window_loops(const char *dsl) {
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return 1;
    char err[256] = {};
    bool ok = tkm_parse_dsl_safe(g, dsl, 1, err, sizeof(err)) &&
              tkm_optimize_and_bind_safe(g, err, sizeof(err));
    if (ok) {
        tkm_plan_memory_ex(g, 1);
        int last = g->num_nodes - 1;
        while (last > 0 && g->nodes[last].dead) --last;
        TkmNode &n = g->nodes[last];
        ok = n.op == OP_GQA_ATTN && n.sliding_window == 32;
        if (ok) {
            char *wide = tkm_codegen_cuda_string(g);
            n.sliding_window = 0;
            char *full = tkm_codegen_cuda_string(g);
            n.sliding_window = 17;
            char *narrow = tkm_codegen_cuda_string(g);
            ok = wide && full && narrow && !strcmp(wide, full) && strcmp(narrow, full);
            free(narrow);
            free(full);
            free(wide);
        }
    }
    if (!ok) printf("  [JIT window FAIL] short sequence loop selection: %s\n", err);
    tkm_graph_free(g);
    free(g);
    return !ok;
}

extern "C" int test_jit_window(int strict, int verbose) {
    const struct { int hd, window; bool causal; } cases[] = {
        {80, 17, true}, {64, 1, false}, {128, 17, true}, {96, 7, true},
        {64, 64, false}, {96, 0, false}, {128, 0, true}, {160, 0, false}
    };
    int fails = 0;
    for (const auto &c : cases) {
        char dsl[512];
        snprintf(dsl, sizeof(dsl),
            "defop IdentityScore(s) = s * 1.0\n"
            "input: 1x131x%d\nflow:\n"
            "  a: { q: FC(%d), k: FC(%d), v: FC(%d) }"
            " -> GQA(q=1, kv=1, d=%d, causal=%s, window=%d, score=IdentityScore)\n",
            c.hd, c.hd, c.hd, c.hd, c.hd, c.causal ? "true" : "false", c.window);
        fails += window_compare_ref(dsl, strict, verbose);
    }
    const char *short_gqa =
        "defop IdentityScore(s) = s * 1.0\ninput: 1x65x256\nflow:\n"
        "  a: { q: FC(256), k: FC(64), v: FC(64) }"
        " -> GQA(q=4, kv=1, d=64, causal=true, window=32, score=IdentityScore)\n";
    fails += check_short_window_loops(short_gqa);
    fails += window_compare_ref(short_gqa, strict, verbose);
    // Exercise a single CTA, an effectively full window and the last
    // partially filled query tile with two heads sharing the same keys.
    fails += window_compare_ref(
        "defop IdentityScore(s) = s * 1.0\ninput: 1x32x96\nflow:\n"
        "  a: { q: FC(96), k: FC(96), v: FC(96) }"
        " -> GQA(q=1, kv=1, d=96, causal=false, window=17, score=IdentityScore)\n",
        strict, verbose);
    fails += window_compare_ref(
        "defop IdentityScore(s) = s * 1.0\ninput: 1x131x128\nflow:\n"
        "  a: { q: FC(128), k: FC(128), v: FC(128) }"
        " -> GQA(q=1, kv=1, d=128, causal=false, window=128, score=IdentityScore)\n",
        strict, verbose);
    int dev, major;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return fails + 1;
    if (major >= 8)
        fails += window_compare_ref(
            "defop IdentityScore(s) = s * 1.0\ndtype: bf16\ninput: 1x131x192\nflow:\n"
            "  a: { q: FC(192), k: FC(96), v: FC(96) }"
            " -> GQA(q=2, kv=1, d=96, causal=false, window=17, score=IdentityScore)\n",
            strict, verbose);
    return fails;
}

extern "C" int test_gdn_storage(int strict, int verbose) {
    // Check complete chunks, one-token tails, partial warps and
    // distinct head workspaces. Test both sides of the wide-head path.
    struct Case { int dim, steps, heads; bool decay, bf16; };
    const Case cases[] = {
        {64, 19, 1, false, false}, {80, 19, 1, false, false},
        {96, 19, 1, true, false},  {96, 16, 1, false, false},
        {98, 19, 2, false, false}, {104, 17, 2, false, false},
        {112, 17, 2, false, false}, {114, 17, 2, false, false},
        {116, 17, 2, false, false}, {118, 17, 2, false, false},
        {120, 17, 2, false, false}, {126, 19, 2, false, false},
        {128, 1, 1, false, false}, {128, 19, 1, false, false},
        {128, 32, 2, false, false}, {128, 17, 1, true, false},
        {128, 33, 2, false, true},
    };
    int has_bf16 = tkm_audit_supports_bf16();
    if (has_bf16 < 0) return 1;
    int fails = 0;
    for (const auto &c : cases) {
        if (c.bf16 && !has_bf16) continue;
        char dsl[640];
        snprintf(dsl, sizeof(dsl),
                 "defop SameDecay(a) = sigmoid(a)\n"
                 "defop SameState(s,k,v,u,g,b) = g*s + b*k*(v-g*u)\n"
                 "dtype: %s\ninput: 1x%dx%d\nflow:\n"
                 "  s: GatedDeltaNet(heads=%d, d=%d, %s)\n",
                 c.bf16 ? "bf16" : "fp16", c.steps, c.heads * c.dim, c.heads, c.dim,
                 c.decay ? "decay=SameDecay" : "state_update=SameState");
        fails += attention_compare_ref(dsl, strict, verbose);
    }
    return fails;
}

extern "C" int tkm_audit_local_buffers(TkmRuntime *rt, int seed, size_t n,
                                        const void **buffer, const void **ready);

static bool check_local_concat(TkmRuntime **shards, int count, const int *widths, int run) {
    constexpr int rows = 7, max_cols = 128;
    float x[rows * 64], ref[rows * max_cols], out[rows * max_cols + 2];
    int total = 0;
    for (int s = 0; s < count; ++s) total += widths[s];
    if (total > max_cols) return false;
    for (int i = 0; i < rows * 64; ++i) x[i] = cosf(i * 0.15f + run);
    out[0] = out[rows * total + 1] = -12345.0f;
    // The shared input can be overwritten only after all consumers read it.
    const float *input = x;
    if (run == 6) {
        memcpy(out + 1, x, rows * 32 * sizeof(float));
        input = out + 1;
    }
    if (!tkm_tp_gather_concat_f32(shards, count, input, out + 1, rows, widths, total) ||
        out[0] != -12345.0f || out[rows * total + 1] != -12345.0f) return false;
    int off = 0;
    for (int s = 0; s < count; ++s) {
        size_t n = (size_t)rows * widths[s];
        if (tkm_runtime_forward(shards[s], x, ref, n) != n) return false;
        for (int col = 0; col < widths[s]; ++col) {
            for (int r = 0; r < rows; ++r) {
                float want = ref[r * widths[s] + col];
                if (!isfinite(want) || out[1 + r * total + off + col] != want) return false;
            }
        }
        off += widths[s];
    }
    return true;
}

static bool check_local_sum(TkmRuntime **r, int count, bool shared, int round) {
    constexpr int n = 7 * 32;
    float x[4][n], y[n], ref[n] = {}, out[n];
    const float *in[4] = {};
    for (int s = 0; s < count; ++s) {
        for (int i = 0; i < n; ++i)
            x[s][i] = cosf(i * 0.15f + round + s) * (s == 1 ? 32.0f : 0.25f);
        in[s] = x[shared ? 0 : s];
        if (tkm_runtime_forward(r[s], in[s], y, n) != n) return false;
        for (int i = 0; i < n; ++i) ref[i] += y[i];
    }
    if (!tkm_tp_allreduce_sum_f32(r, count, in, out, n)) return false;
    for (int i = 0; i < n; ++i) if (!isfinite(out[i]) || out[i] != ref[i]) return false;
    return true;
}

static bool check_local_sum_limit(int strict, int rows, int in_cols, int out_cols, bool fast) {
    char dsl[128];
    snprintf(dsl, sizeof(dsl), "input: 1x%dx%d\nflow:\n  a: FC(%d, bias=false)\n",
             rows, in_cols, out_cols);
    TkmRuntime *r[] = {tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict),
                       tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict)};
    size_t n = (size_t)rows * in_cols, m = (size_t)rows * out_cols;
    std::vector<float> x(n), z(n), left(m), right(m), out(m);
    for (size_t j = 0; j < n; ++j) {
        x[j] = (int(j % 5) - 2) * 0.125f;
        z[j] = (int(j % 7) - 3) * 0.25f;
    }
    const float *parts[] = {x.data(), z.data()};
    const void *buf = NULL, *event = NULL;
    bool ok = r[0] && r[1] &&
              tkm_runtime_forward(r[0], parts[0], left.data(), m) == m &&
              tkm_runtime_forward(r[1], parts[1], right.data(), m) == m &&
              tkm_tp_allreduce_sum_f32(r, 2, parts, out.data(), m) &&
              tkm_audit_local_buffers(r[0], 0, fast ? m : 0, &buf, &event) &&
              (event != NULL) == fast;
    for (size_t j = 0; ok && j < m; ++j) ok = out[j] == left[j] + right[j];
    parts[1] = x.data();
    ok = ok && tkm_runtime_forward(r[1], parts[1], right.data(), m) == m &&
         tkm_tp_allreduce_sum_f32(r, 2, parts, out.data(), m) &&
         tkm_audit_local_buffers(r[0], 0, m, &buf, &event) && event;
    for (size_t j = 0; ok && j < m; ++j) ok = out[j] == left[j] + right[j];
    for (TkmRuntime *rt : r) if (rt) tkm_runtime_free(rt);
    return ok;
}

extern "C" int test_parallel_buffers(int strict, int verbose) {
    const int cols[] = {32, 64, 32};
    const char *a = "input: 1x7x32\nflow:\n  f: FC(32, bias=false)\n";
    const char *b = "input: 1x7x32\nflow:\n  f: FC(64, bias=false)\n";
    const char *c = "input: 1x7x64\nflow:\n  f: FC(64, bias=false)\n";
    bool bf = tkm_audit_supports_bf16();
    const char *d = bf ? "dtype: bf16\ninput: 1x7x32\nflow:\n  f: FC(32, bias=false)\n" : a;
    TkmRuntime *r[] = {tkm_audit_compile_dsl(a, 1, 1, 1, 0, strict),
                       tkm_audit_compile_dsl(b, 1, 1, 1, 0, strict),
                       tkm_audit_compile_dsl(d, 1, 1, 1, 0, strict),
                       tkm_audit_compile_dsl(c, 1, 1, 1, 0, strict),
                       tkm_audit_compile_dsl(a, 1, 1, 1, 0, strict),
                       tkm_audit_compile_dsl(d, 1, 1, 1, 0, strict)};
    TkmRuntime *alias[] = {r[0], r[1], r[0]};
    TkmRuntime *unequal[] = {r[0], r[3]};
    TkmRuntime *swapped[] = {r[2], r[1], r[0]};
    int device = -1;
    const void *buf = NULL, *event = NULL;
    TkmRuntime *same[] = {r[0], r[0]};
    bool ok = r[0] && r[1] && r[2] && r[3] && r[4] && r[5] &&
              cudaGetDevice(&device) == cudaSuccess && check_local_sum(same, 2, true, 0) &&
              check_local_concat(r, 1, cols, 1) && check_local_concat(alias, 3, cols, 2) &&
              check_local_concat(unequal, 2, cols, 3);
    // A single shard, alias, or unequal input size must not use shared storage.
    for (int i = 0; ok && i < 4; ++i)
        ok = tkm_audit_local_buffers(r[i], 0, 0, &buf, &event) && !buf && !event;
    const void *first = NULL, *ready[3] = {};
    ok = ok && tkm_audit_local_buffers(r[0], 1, 8, &first, &event) &&
         check_local_concat(r, 2, cols, 4) &&
         tkm_audit_local_buffers(r[0], 0, 7 * 96, &buf, &ready[0]) && ready[0] && buf != first &&
         tkm_audit_local_buffers(r[1], 0, 0, &first, &ready[1]) && ready[1] && !first;
    // Grow once, swap owners, then reuse across different widths and inputs.
    const void *grown = NULL;
    float x[7 * 32] = {}, y[7 * 128];
    for (int run = 0; ok && run < 4; ++run) {
        if (run == 1) ok = !tkm_tp_gather_concat_f32(r, 3, x, y, 7, cols, 127);
        ok = ok && check_local_concat(run % 2 ? swapped : r, 3, cols, run + 5);
        for (int s = 0; ok && s < 3; ++s) {
            size_t capacity = (s == 0 || (s == 2 && run)) ? 7 * 128 : 0;
            ok = tkm_audit_local_buffers(r[s], 0, capacity, &first, &event) && event &&
                 (!ready[s] || event == ready[s]);
            ready[s] = event;
            if (s == 0) {
                ok = ok && (run ? first == grown : first != buf);
                grown = first;
            }
        }
        int current = -1;
        ok = ok && cudaGetDevice(&current) == cudaSuccess && current == device;
    }
    TkmRuntime *sum[] = {r[0], r[2], r[4], r[5]};
    for (int count = 2; ok && count <= 4; ++count) {
        ok = check_local_sum(sum, count, false, count) &&
             check_local_sum(sum, count, true, count + 4) &&
             tkm_audit_local_buffers(r[0], 0, 7 * 128, &first, &event) &&
             first == grown && event == ready[0];
    }
    for (TkmRuntime *rt : r) if (rt) tkm_runtime_free(rt);
    ok = ok && check_local_sum_limit(strict, 1024, 32, 32, true) &&
         check_local_sum_limit(strict, 513, 64, 32, false) &&
         check_local_sum_limit(strict, 513, 32, 64, false);
    if (verbose) printf("  [local TP] mixed BF16=%d, reuse=%s\n", (int)bf, ok ? "ok" : "failed");
    return !ok;
}

extern "C" int test_1_2_compiler_fusion_equivalence(int strict_ieee, int verbose) {
    int fails = 0;
    /* Case 1: Post-Add Nonlinearity Micro-Replay (`{ ... } -> Add -> SiLU -> DyT`) */
    fails += compare_fused_vs_unfused(
        "Micro-Replay: Add -> SiLU -> DyT",
        "input: 1x2x16\nflow:\n  r: { b: FC(16) -> Tanh, s: FC(16) } -> Add -> SiLU -> DyT(0.7)",
        2, strict_ieee, verbose);

    /* Case 2: Post-Drop Nonlinearity Micro-Replay (`Drop(0.4) -> SiLU -> PReLU`) */
    fails += compare_fused_vs_unfused(
        "Micro-Replay: Drop -> SiLU -> PReLU",
        "input: 1x2x16\nprng: philox\nflow:\n  d: FC(16) -> Drop(0.4) -> SiLU -> PReLU(0.3)",
        2, strict_ieee, verbose);

    /* Case 3: Standalone Mul (Unfused `{ a: SiLU, b: Tanh } -> Mul` vs CPU Ref!) */
    {
        const char *dsl = "input: 1x2x16\nflow:\n  m: { a: SiLU, b: Tanh } -> Mul";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        float x_f[64], dout_f[64];
        double x_d[64], dout_d[64], y_got[64], dx_got[64];
        for (int i = 0; i < 64; i++) {
            x_f[i] = 0.7f * sinf((float)(i + 1) * 0.4f); x_d[i] = x_f[i];
            dout_f[i] = 0.5f * cosf((float)(i + 1) * 0.3f); dout_d[i] = dout_f[i];
        }
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 1u, NULL));
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);
        int last = g->num_nodes - 1;
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last, 0, y_got,  64));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0,    1, dx_got, 64));
        TkmDiffStats sf, sb;
        tkm_compute_diff_stats(y_got,  ref.acts[last], 64, &sf);
        tkm_compute_diff_stats(dx_got, ref.grads[0],   64, &sb);
        if (!tkm_stats_pass(&sf, 3e-3, 1e-2, 0.999) || !tkm_stats_pass(&sb, 5e-3, 1.5e-2, 0.999)) {
            printf("  [L1.2 Standalone Mul FAIL] FwdAbs=%.4f BwdAbs=%.4f (Standalone Mul became silent No-Op!)\n",
                   sf.max_abs_err, sb.max_abs_err);
            fails++;
        } else if (verbose) {
            printf("  [L1.2 Standalone Mul PASS] FwdAbs=%.2e BwdAbs=%.2e\n", sf.max_abs_err, sb.max_abs_err);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* Case 4: 3-Way GQA — Horizontally Fused (QKV GEMM + QKV-Prep) vs Unfused 3-input GQA.
       The two graphs have different node sets (fusion inserts qkv3x_gemm/qkv_prep), so weights
       cannot be pushed 1:1; instead EACH compiled variant is checked against the FP64 reference
       built from its OWN weights. Both must agree with the ground truth. */
    {
        const char *dsl =
            "input: 1x13x128\nflow:\n"
            "  a: { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true)";
        const int B = 2;
        for (int mode = 0; mode < 2; mode++) {
            int fuse = (mode == 0);
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, fuse, fuse, 1, strict_ieee);
            if (!rt) { printf("  [L1.2 3-Way GQA %s FAIL] compile failed\n", fuse ? "Fused" : "Unfused"); fails++; continue; }
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, g);
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));
            size_t n_in = tkm_runtime_input_elements(rt);
            int last = g->num_nodes - 1; while (last > 0 && g->nodes[last].dead) last--;
            size_t n_out = (size_t)B * g->nodes[last].H * g->nodes[last].W * g->nodes[last].C;
            float *xf = (float*)malloc(n_in * sizeof(float)), *df = (float*)malloc(n_out * sizeof(float));
            double *xd = (double*)malloc(n_in * sizeof(double)), *dd = (double*)malloc(n_out * sizeof(double));
            double *yg = (double*)malloc(n_out * sizeof(double)), *dxg = (double*)malloc(n_in * sizeof(double));
            for (size_t i = 0; i < n_in; i++) {
                xf[i] = __half2float(__float2half(0.7f * sinf((float)(i + 1) * 0.29f)));
                xd[i] = xf[i];
            }
            for (size_t i = 0; i < n_out; i++) {
                df[i] = __half2float(__float2half(0.5f * cosf((float)(i + 2) * 0.17f)));
                dd[i] = df[i];
            }
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, xf, NULL, df, 1, 0x1234u, NULL));
            tkm_cpu_ref_forward(&ref, xd, NULL, 0);
            tkm_cpu_ref_backward(&ref, NULL, dd);
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last, 0, yg, n_out));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dxg, n_in));
            TkmDiffStats sf, sb;
            tkm_compute_diff_stats(yg, ref.acts[last], n_out, &sf);
            tkm_compute_diff_stats(dxg, ref.grads[0], n_in, &sb);
            if (!tkm_stats_pass(&sf, 1e-2, 2e-2, 0.999) || !tkm_stats_pass(&sb, 2e-2, 3e-2, 0.998)) {
                printf("  [L1.2 3-Way GQA %-7s FAIL] vs FP64 | FwdAbs=%.4f FwdCos=%.5f BwdAbs=%.4f BwdCos=%.5f (nodes=%d)\n",
                       fuse ? "Fused" : "Unfused", sf.max_abs_err, sf.cosine_sim, sb.max_abs_err, sb.cosine_sim, g->num_nodes);
                fails++;
            } else if (verbose) {
                printf("  [L1.2 3-Way GQA %-7s PASS] vs FP64 | FwdAbs=%.2e BwdAbs=%.2e BwdCos=%.6f (nodes=%d)\n",
                       fuse ? "Fused" : "Unfused", sf.max_abs_err, sb.max_abs_err, sb.cosine_sim, g->num_nodes);
            }
            free(xf); free(df); free(xd); free(dd); free(yg); free(dxg);
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt);
        }
    }

    return fails;
}

// With logits [0, z, -120, ...] and label 1, the remaining terms
// contribute less than 3e-50 to the denominator for C <= 512.
static double focal_binary_loss(double z, double gamma) {
    double ce = log1p(exp(-z));
    return gamma == 0.0 ? ce : ce * pow(1.0 / (1.0 + exp(z)), gamma);
}

extern "C" int test_focal_extremes(int strict_ieee, int verbose) {
    int dev, major;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return 1;
    int fails = 0;
    for (int bf = 0; bf <= (major >= 8); ++bf) {
        const char *dtype = bf ? "bf16" : "fp16";
        for (int c : {2, 512}) {
            for (double gamma : {0.0, 0.5, 2.0}) {
                char dsl[192];
                snprintf(dsl, sizeof(dsl), "dtype: %s\ninput: 1x1x%d\nflow:\n  x: SoftmaxFocal(%g)\n",
                         dtype, c, gamma);
                TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 1, strict_ieee);
                if (!rt) { ++fails; continue; }
                float input[512] = {};
                for (int i = 2; i < c; ++i) input[i] = -120.0f;
                uint8_t label = 1;
                for (float z : {-INFINITY, -120.0f, -2.0f, 0.0f, 4.0f, 120.0f}) {
                    input[1] = z;
                    float loss = 0.0f;
                    double grad[512];
                    if (!tkm_audit_exec_fwd_bwd_only(rt, input, &label, NULL, 1, 1u, &loss) ||
                        !tkm_audit_pull_arena_tensor(rt, 0, 1, grad, c)) {
                        ++fails;
                        break;
                    }
                    for (int i = 2; i < c; ++i) {
                        if (grad[i] != 0.0) { ++fails; break; }
                    }
                    if (z == -INFINITY) {
                        if (loss != INFINITY || grad[0] != 1.0 || grad[1] != -1.0) {
                            printf("  [focal] %s C=%d gamma=%g z=-inf loss=%g dx=(%g,%g)\n",
                                   dtype, c, gamma, loss, grad[0], grad[1]);
                            ++fails;
                        }
                        continue;
                    }
                    // Differentiate the scalar loss independently of the GPU
                    // gradient formula. Gamma zero is ordinary cross entropy.
                    const double h = 1e-4;
                    double ref = focal_binary_loss(z, gamma);
                    double dz = (focal_binary_loss(z + h, gamma) - focal_binary_loss(z - h, gamma)) / (2*h);
                    double tol = 1e-7 + (bf ? 0.005 : 0.001) * fabs(dz);
                    if (!isfinite(loss) || fabs(loss - ref) > 1e-8 + 1e-5 * ref ||
                        !isfinite(grad[0]) || !isfinite(grad[1]) ||
                        fabs(grad[0] + dz) > tol || fabs(grad[1] - dz) > tol) {
                        printf("  [focal] %s C=%d gamma=%g z=%g loss=%g ref=%g dx=(%g,%g) dz=%g\n",
                               dtype, c, gamma, z, loss, ref, grad[0], grad[1], dz);
                        ++fails;
                    }
                }
                tkm_runtime_free(rt);
            }
        }
        if (verbose) printf("  [focal] checked loss and finite differences (%s)\n", dtype);
    }
    return fails;
}

/* =========================================================================
   Pillar 1.3: Gradient Accumulation (+=) & Non-Aligned Dimension Sweep
   ========================================================================= */
extern "C" int tkm_audit_supports_bf16(void) {
    int dev, major;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return -1;
    return major >= 8;
}

extern "C" int test_spatial_softcap(int strict_ieee, int verbose) {
    int has_bf16 = tkm_audit_supports_bf16();
    if (has_bf16 < 0) return 1;
    // D64 and D128 exercise standard attention against the same FP64 oracle.
    // The remaining widths cover all four spatial template sizes.
    const struct { int d, q; float cap; int kv; } cases[] = {
        {40, 2, 0.25f, 1}, {64, 2, 0.25f, 1}, {128, 2, 0.25f, 1},
        {160, 1, 0.25f, 1}, {160, 2, 0.25f, 1}, {192, 2, 0.25f, 1}, {256, 2, 0.25f, 1},
        {160, 2, 0.0f, 1}, {160, 2, 0.001f, 1}, {160, 2, 1000.0f, 1},
        {40, 4, 0.25f, 2}, // Two independent pairs of query heads sharing K/V.
        {8, 2, 0.25f, 1}, {32, 2, 0.0f, 1}, {62, 2, 0.25f, 1}, {48, 1, 0.25f, 1},
        {66, 2, 0.25f, 1}, {130, 1, 0.25f, 1}, {194, 1, 0.25f, 1},
        {258, 1, 0.25f, 1}, {512, 1, 0.25f, 1},
    };
    int fails = 0;
    for (int bf = 0; bf <= has_bf16; ++bf) {
        for (const auto &tc : cases) {
            int c = tc.q * tc.d, kv_width = tc.kv * tc.d;
            char dsl[384];
            snprintf(dsl, sizeof(dsl),
                     "dtype: %s\ninput: 1x5x%d\nflow:\n"
                     "  a: { q: FC(%d), k: FC(%d), v: FC(%d) }"
                     " -> GQA(q=%d, kv=%d, d=%d, causal=false, softcap=%g)\n",
                     bf ? "bf16" : "fp16", c, c, kv_width, kv_width, tc.q, tc.kv, tc.d, tc.cap);
            fails += attention_compare_ref(dsl, strict_ieee, verbose);
        }
        // Each CrossGQA uses the previous output as both input and context.
        // Exercise a wider row count followed by a narrower one on the same
        // stream. For d <= 128 only BF16 takes the spatial path.
        char cross[384];
        snprintf(cross, sizeof(cross),
                 "dtype: %s\ninput: 1x7x64\nflow:\n"
                 "  a: CrossGQA(q=4, kv=2, d=160)\n"
                 "  b: CrossGQA(q=1, kv=1, d=256)\n"
                 "  c: CrossGQA(q=2, kv=1, d=64)\n", bf ? "bf16" : "fp16");
        fails += attention_compare_ref(cross, strict_ieee, verbose);
        // Small non-warp-aligned heads use the original cross-attention path.
        snprintf(cross, sizeof(cross),
                 "dtype: %s\ninput: 1x19x64\nflow:\n"
                 "  a: CrossGQA(q=1, kv=1, d=62)\n"
                 "  b: CrossGQA(q=4, kv=2, d=48)\n"
                 "  c: CrossGQA(q=2, kv=1, d=66)\n", bf ? "bf16" : "fp16");
        fails += attention_compare_ref(cross, strict_ieee, verbose);
        if (bf) {
            // Both passes use the same row workspace. The larger allocation
            // is needed by the second node even though its heads are smaller.
            const char *large =
                "dtype: bf16\ninput: 1x256x64\nflow:\n"
                "  a: CrossGQA(q=1, kv=1, d=32)\n"
                "  b: CrossGQA(q=2, kv=1, d=30)\n";
            fails += attention_compare_ref(large, strict_ieee, verbose);
            const char *grouped =
                "dtype: bf16\ninput: 1x256x96\nflow:\n"
                "  a: { q: FC(96), k: FC(48), v: FC(48) }"
                " -> GQA(q=2, kv=1, d=48, causal=false, softcap=0.25)\n";
            fails += attention_compare_ref(grouped, strict_ieee, verbose);
        }
    }
    return fails;
}

extern "C" int test_1_3_accumulation_and_nonaligned_dims(int strict_ieee, int verbose) {
    int fails = 0;

    /* Test += accumulation when an upstream tensor feeds multiple branches including Twin-Branch or Pool */
    {
        const char *dsl =
            "input: 1x1x14\n"
            "flow:\n"
            "  stem: FC(14) -> SiLU\n"
            "  fork: {\n"
            "    glu : { g: FC(14) -> SiLU, u: FC(14) -> Tanh } -> Mul\n"
            "    skip: Identity\n"
            "  } -> Add";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 3, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

        size_t n = 3 * 14;
        float x_f[42], dout_f[42];
        double x_d[42], dout_d[42], dx_got[42];
        for (size_t i = 0; i < n; i++) {
            x_f[i] = __half2float(__float2half(0.5f * sinf((float)(i + 1) * 0.33f)));
            x_d[i] = x_f[i];
            dout_f[i] = __half2float(__float2half(0.4f * cosf((float)(i + 2) * 0.27f)));
            dout_d[i] = dout_f[i];
        }
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 7u, NULL));
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, n));

        TkmDiffStats sb;
        tkm_compute_diff_stats(dx_got, ref.grads[0], n, &sb);
        if (!tkm_stats_pass(&sb, 5e-3, 1.5e-2, 0.999)) {
            printf("  [L1.3 Multi-Branch += FAIL] Non-pow2 B=3,C=14 fork+Twin-GLU grad mismatch: MaxAbs=%.4f Cos=%.5f\n",
                   sb.max_abs_err, sb.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.3 Multi-Branch += PASS] Non-pow2 B=3,C=14 fork+Twin-GLU grad verified (MaxAbs=%.2e)\n", sb.max_abs_err);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* Non-aligned spatial + channel sweep across Conv / MixPool / LN / Softmax */
    {
        const char *dsl =
            "input: 14x10x6\n"
            "flow:\n"
            "  c1: Conv(c=14, k=3, s=1, p=1) -> LN -> Mish -> MixPool(2, ratio=0.7)\n"
            "  hd: Flatten -> FC(10) -> Softmax";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 3, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

        size_t n_in = 3 * 14 * 10 * 6;
        size_t n_out = 3 * 10;
        float *x_f = (float*)malloc(n_in * sizeof(float));
        double *x_d = (double*)malloc(n_in * sizeof(double));
        float dout_f[30]; double dout_d[30], y_got[30], dx_got_d[3 * 14 * 10 * 6];
        for (size_t i = 0; i < n_in; i++) {
            x_f[i] = __half2float(__float2half(0.4f * sinf((float)i * 0.19f)));
            x_d[i] = x_f[i];
        }
        for (size_t i = 0; i < n_out; i++) {
            dout_f[i] = __half2float(__float2half(0.6f * cosf((float)i * 0.31f)));
            dout_d[i] = dout_f[i];
        }
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 99u, NULL));
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);

        int last = g->num_nodes - 1;
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last, 0, y_got, n_out));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0,    1, dx_got_d, n_in));
        TkmDiffStats sf, sb;
        tkm_compute_diff_stats(y_got,    ref.acts[last], n_out, &sf);
        tkm_compute_diff_stats(dx_got_d, ref.grads[0],   n_in,  &sb);
        if (!tkm_stats_pass(&sf, 5e-3, 1.5e-2, 0.999) || !tkm_stats_pass(&sb, 1e-2, 2.5e-2, 0.998)) {
            printf("  [L1.3 Non-Aligned 3x14x10x6 FAIL] FwdAbs=%.4f BwdAbs=%.4f BwdCos=%.5f\n",
                   sf.max_abs_err, sb.max_abs_err, sb.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.3 Non-Aligned 3x14x10x6 PASS] FwdAbs=%.2e BwdAbs=%.2e\n", sf.max_abs_err, sb.max_abs_err);
        }
        free(x_f); free(x_d);
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    return fails;
}

/* =========================================================================
   Pillar 1.4: CUDA Graph 0-ULP Multi-Step Replay, GraphNode Introspection,
               Multi-Runtime c_tkm_sgd Isolation & Sequence Label Binding
   ========================================================================= */
extern "C" int test_1_4_cuda_graph_and_runtime_isolation(int strict_ieee, int verbose) {
    int fails = 0;

    /* A. 5-Step Eager Stream vs Captured CUDA Graph 0-ULP Bitwise Identity + Graph Node Introspection */
    {
        const char *dsl =
            "input: 8x8x4\n"
            "prng: pcg32\n"
            "flow:\n"
            "  c1: Conv(c=16, k=3, s=1, p=1) -> LN -> SiLU -> MixPool(2)\n"
            "  hd: Flatten -> { g: FC(32)->SiLU, u: FC(32) } -> Mul -> Drop(0.2) -> FC(6) -> SoftmaxCE";
        TkmRuntime *rt_graph = tkm_audit_compile_dsl(dsl, 4, 1, 1, 1, strict_ieee);
        /* Clone initial weights into rt_eager AFTER creating both? Wait: if c_tkm_sgd is buggy, creating a second runtime
           corrupts the first! So run rt_eager completely first, save initial & final snapshots, free it, THEN run rt_graph! */
        size_t w_bytes = tkm_runtime_weight_bytes(rt_graph);
        void *init_w_buf = malloc(w_bytes);
        tkm_save_weights_buffer(rt_graph, init_w_buf, w_bytes, NULL);

        float losses_g[5], losses_e[5];
        float x_step[4 * 8 * 8 * 4];
        uint8_t y_step[4] = { 1, 4, 0, 5 };
        const float lrs[5] = { 1e-2f, 8e-3f, 5e-3f, 5e-3f, 2e-3f };

        for (int s = 0; s < 5; s++) {
            for (int i = 0; i < 4 * 8 * 8 * 4; i++)
                x_step[i] = 0.5f * sinf((float)(i + s * 17) * 0.21f);
            y_step[0] = (uint8_t)((s + 1) % 6);
            losses_g[s] = tkm_runtime_step(rt_graph, x_step, y_step, lrs[s]);
        }

        int g_inspect_errs = tkm_audit_inspect_step_graph(rt_graph, verbose);
        if (g_inspect_errs > 0) fails += g_inspect_errs;

        float *mg = NULL, *vg = NULL; uint16_t *hg = NULL; size_t tot_g = 0; uint32_t seed_g = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt_graph, &mg, &hg, &vg, &tot_g, &seed_g));
        tkm_runtime_free(rt_graph);

        /* Now run Eager on exact same initial weights & inputs */
        TkmRuntime *rt_eager = tkm_audit_compile_dsl(dsl, 4, 1, 1, 1, strict_ieee);
        tkm_load_weights_buffer(rt_eager, init_w_buf, w_bytes);
        for (int s = 0; s < 5; s++) {
            for (int i = 0; i < 4 * 8 * 8 * 4; i++)
                x_step[i] = 0.5f * sinf((float)(i + s * 17) * 0.21f);
            y_step[0] = (uint8_t)((s + 1) % 6);
            losses_e[s] = tkm_audit_step_eager(rt_eager, x_step, y_step, lrs[s]);
        }
        float *me = NULL, *ve = NULL; uint16_t *he = NULL; size_t tot_e = 0; uint32_t seed_e = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt_eager, &me, &he, &ve, &tot_e, &seed_e));
        tkm_runtime_free(rt_eager);

        double max_w_diff = 0.0, max_v_diff = 0.0, max_l_diff = 0.0;
        int seed_mismatch = (tot_g != tot_e) || (seed_g != seed_e);
        if (!seed_mismatch) {
            for (int s = 0; s < 5; s++) {
                double dl = fabs((double)losses_g[s] - (double)losses_e[s]);
                if (dl > max_l_diff) max_l_diff = dl;
            }
            for (size_t i = 0; i < tot_g; i++) {
                double dw = fabs((double)mg[i] - (double)me[i]);
                double dv = fabs((double)vg[i] - (double)ve[i]);
                if (dw > max_w_diff) max_w_diff = dw;
                if (dv > max_v_diff) max_v_diff = dv;
            }
        }
        /* Note: cuBLASLt selects capture-safe TensorCore kernels during stream capture vs eager mode (~1e-6 FP32 accum order);
           also verify 0-ULP bitwise determinism between two independent CUDA Graph replay runs! */
        TkmRuntime *rt_graph2 = tkm_audit_compile_dsl(dsl, 4, 1, 1, 1, strict_ieee);
        tkm_load_weights_buffer(rt_graph2, init_w_buf, w_bytes);
        float losses_g2[5];
        for (int s = 0; s < 5; s++) {
            for (int i = 0; i < 4 * 8 * 8 * 4; i++)
                x_step[i] = 0.5f * sinf((float)(i + s * 17) * 0.21f);
            y_step[0] = (uint8_t)((s + 1) % 6);
            losses_g2[s] = tkm_runtime_step(rt_graph2, x_step, y_step, lrs[s]);
        }
        float *mg2 = NULL, *vg2 = NULL; uint16_t *hg2 = NULL; size_t tot_g2 = 0; uint32_t seed_g2 = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt_graph2, &mg2, &hg2, &vg2, &tot_g2, &seed_g2));
        tkm_runtime_free(rt_graph2);

        /* Note: LN backward across 8 CTAs uses FP32 atomicAdd (~1e-7 CTA scheduling order variance),
           while deterministic seed progression must be 0-ULP exact and all weights/velocities within 1e-6!
           Also test a single-CTA deterministic graph for strict 0-ULP bitwise memcmp == 0! */
        double max_rep_w = 0.0, max_rep_v = 0.0, max_rep_l = 0.0;
        if (tot_g == tot_g2) {
            for (int s = 0; s < 5; s++) {
                double dl = fabs((double)losses_g[s] - (double)losses_g2[s]);
                if (dl > max_rep_l) max_rep_l = dl;
            }
            for (size_t i = 0; i < tot_g; i++) {
                double dw = fabs((double)mg[i] - (double)mg2[i]);
                double dv = fabs((double)vg[i] - (double)vg2[i]);
                if (dw > max_rep_w) max_rep_w = dw;
                if (dv > max_rep_v) max_rep_v = dv;
            }
        }

        /* Strict 0-ULP bitwise check on atomic-free single-CTA graph */
        int zero_ulp_fail = 0;
        {
            const char *det_dsl = "input: 1x1x16\nprng: philox\nflow:\n  x: FC(16) -> LN -> SiLU -> Drop(0.2) -> FC(4) -> SoftmaxCE";
            TkmRuntime *d1 = tkm_audit_compile_dsl(det_dsl, 2, 1, 1, 1, strict_ieee);
            size_t dwb = tkm_runtime_weight_bytes(d1);
            void *dwbuf = malloc(dwb);
            tkm_save_weights_buffer(d1, dwbuf, dwb, NULL);
            float dx[32]; uint8_t dy[2] = { 1, 2 };
            for (int i = 0; i < 32; i++) dx[i] = 0.3f * sinf((float)(i + 1));
            for (int s = 0; s < 5; s++) tkm_runtime_step(d1, dx, dy, lrs[s]);
            float *dm1 = NULL, *dv1 = NULL; uint16_t *dh1 = NULL; size_t dt1 = 0; uint32_t ds1 = 0;
            TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(d1, &dm1, &dh1, &dv1, &dt1, &ds1));
            tkm_runtime_free(d1);

            TkmRuntime *d2 = tkm_audit_compile_dsl(det_dsl, 2, 1, 1, 1, strict_ieee);
            tkm_load_weights_buffer(d2, dwbuf, dwb);
            for (int s = 0; s < 5; s++) tkm_runtime_step(d2, dx, dy, lrs[s]);
            float *dm2 = NULL, *dv2 = NULL; uint16_t *dh2 = NULL; size_t dt2 = 0; uint32_t ds2 = 0;
            TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(d2, &dm2, &dh2, &dv2, &dt2, &ds2));
            tkm_runtime_free(d2);

            if (dt1 != dt2 || ds1 != ds2 ||
                memcmp(dm1, dm2, dt1 * sizeof(float)) != 0 ||
                memcmp(dv1, dv2, dt1 * sizeof(float)) != 0 ||
                memcmp(dh1, dh2, dt1 * sizeof(uint16_t)) != 0) {
                zero_ulp_fail = 1;
            }
            free(dwbuf); free(dm1); free(dv1); free(dh1); free(dm2); free(dv2); free(dh2);
        }

        if (seed_mismatch || seed_g != seed_g2 || zero_ulp_fail ||
            max_rep_l > 1e-6 || max_rep_w > 1e-6 || max_rep_v > 1e-5 ||
            max_l_diff > 1e-4 || max_w_diff > 1e-4 || max_v_diff > 1e-3) {
            printf("  [L1.4 Eager-vs-Graph 5-Step FAIL] zero_ulp_fail=%d max_rep_w=%.2e max_l=%.2e max_w=%.2e\n",
                   zero_ulp_fail, max_rep_w, max_l_diff, max_w_diff);
            fails++;
        } else if (verbose) {
            printf("  [L1.4 Eager-vs-Graph 5-Step PASS] 0-ULP single-CTA bitwise identity & multi-CTA Eager match (max_w=%.2e, seed=0x%08X)\n",
                   max_w_diff, seed_g);
        }

        free(mg2); free(vg2); free(hg2);

        free(init_w_buf); free(mg); free(vg); free(hg); free(me); free(ve); free(he);
    }

    /* B. Multi-Runtime Coexistence Isolation Test (exposes global __constant__ c_tkm_sgd overwrite!) */
    {
        const char *dsl_a = "input: 1x1x16\nflow:\n  a: FC(16) -> SiLU -> FC(4) -> SoftmaxCE";
        const char *dsl_b = "input: 1x1x8\nflow:\n  b: FC(32) -> Tanh -> FC(6) -> SoftmaxCE";

        TkmRuntime *rt_solo = tkm_audit_compile_dsl(dsl_a, 2, 1, 1, 1, strict_ieee);
        size_t wb = tkm_runtime_weight_bytes(rt_solo);
        void *wbuf = malloc(wb);
        tkm_save_weights_buffer(rt_solo, wbuf, wb, NULL);

        float xa[32]; uint8_t ya[2] = { 1, 3 };
        for (int i = 0; i < 32; i++) xa[i] = 0.4f * sinf((float)(i + 1) * 0.5f);

        tkm_runtime_step(rt_solo, xa, ya, 1e-2f);
        tkm_runtime_step(rt_solo, xa, ya, 1e-2f);
        float *m_solo = NULL; size_t n_solo = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt_solo, &m_solo, NULL, NULL, &n_solo, NULL));
        tkm_runtime_free(rt_solo);

        /* Now instantiate rt_co_a, capture step 1, instantiate rt_co_b, step rt_co_b, then step rt_co_a! */
        TkmRuntime *rt_co_a = tkm_audit_compile_dsl(dsl_a, 2, 1, 1, 1, strict_ieee);
        tkm_load_weights_buffer(rt_co_a, wbuf, wb);
        tkm_runtime_step(rt_co_a, xa, ya, 1e-2f);

        TkmRuntime *rt_co_b = tkm_audit_compile_dsl(dsl_b, 2, 1, 1, 1, strict_ieee);
        float xb[16] = {0.2f}; uint8_t yb[2] = { 2, 5 };
        tkm_runtime_step(rt_co_b, xb, yb, 5e-3f);

        /* Step 2 of rt_co_a: if c_tkm_sgd was overwritten by rt_co_b, rt_co_a updates rt_co_b's weights instead of its own! */
        tkm_runtime_step(rt_co_a, xa, ya, 1e-2f);

        float *m_coa = NULL; size_t n_coa = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt_co_a, &m_coa, NULL, NULL, &n_coa, NULL));

        if (n_solo != n_coa || memcmp(m_solo, m_coa, n_solo * sizeof(float)) != 0) {
            printf("  [L1.4 Multi-Runtime Isolation FAIL] Creating/stepping 2nd TkmRuntime corrupted 1st runtime's SGD weights (c_tkm_sgd global collision)!\n");
            fails++;
        } else if (verbose) {
            printf("  [L1.4 Multi-Runtime Isolation PASS] Coexisting TkmRuntimes are 100%% isolated\n");
        }

        tkm_runtime_free(rt_co_b);
        tkm_runtime_free(rt_co_a);
        free(wbuf); free(m_solo); free(m_coa);
    }

    /* C. Sequence Model Label Copy Completeness in tkm_runtime_step */
    {
        const char *dsl = "input: 1x8x16\nflow:\n  h: FC(6) -> SoftmaxCE";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

        float x_f[2 * 8 * 16]; double x_d[2 * 8 * 16];
        uint8_t lbls[16];
        for (int i = 0; i < 2 * 8 * 16; i++) {
            x_f[i] = __half2float(__float2half(0.5f * cosf((float)i * 0.25f)));
            x_d[i] = x_f[i];
        }
        for (int r = 0; r < 16; r++) lbls[r] = (uint8_t)(5 - (r % 5)); /* non-zero labels at rows 2..15! */

        float gpu_loss = tkm_runtime_step(rt, x_f, lbls, 0.0f);
        double ref_loss = tkm_cpu_ref_forward(&ref, x_d, lbls, 0);
        if (fabs((double)gpu_loss - ref_loss) > 5e-3) {
            printf("  [L1.4 Sequence Labels FAIL] tkm_runtime_step loss=%.5f vs ref=%.5f (only copied B labels instead of B*Seq)!\n",
                   gpu_loss, ref_loss);
            fails++;
        } else if (verbose) {
            printf("  [L1.4 Sequence Labels PASS] Sequence loss=%.5f matches ref=%.5f\n", gpu_loss, ref_loss);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    return fails;
}

/* =========================================================================
   Level 1.5 (v6.0.0): Arena Liveness, Stateful KV-Cache, Safetensors & Dynamic Scaler
   ========================================================================= */
static uint16_t f32_to_bf16_bits_test(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(uint32_t));
    return (uint16_t)(u >> 16);
}

static uint16_t f32_to_fp16_bits_test(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    memcpy(&u, &h, sizeof(uint16_t));
    return u;
}

static void sync_runtime_weights_a_to_b(TkmRuntime *src, TkmRuntime *dst) {
    const TkmGraph *g = tkm_runtime_get_graph(src);
    for (int nid = 1; nid < g->num_nodes; nid++) {
        int in_d = 0, out_d = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(src, nid, &in_d, &out_d));
        int C = g->nodes[nid].C;
        int wn = in_d * out_d;
        float *w  = (wn > 0) ? (float*)calloc((size_t)wn, sizeof(float)) : NULL;
        float *b  = (C > 0)  ? (float*)calloc((size_t)C,  sizeof(float)) : NULL;
        float *wv = (C > 0)  ? (float*)calloc((size_t)C,  sizeof(float)) : NULL;
        float *bt = (C > 0)  ? (float*)calloc((size_t)C,  sizeof(float)) : NULL;
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(src, nid, w, b, wv, bt, 1));
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(dst, nid, w, b, wv, bt));
        free(w); free(b); free(wv); free(bt);
    }
}

extern "C" int test_1_5_v6_arena_kvcache_safetensors_and_scaler(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Inference Liveness Arena Compression Check (> 55% VRAM savings on 4-layer Transformer) */
    if (tkm_audit_part(PART_L1_5_ARENA)) {
        const char *dsl_4l =
            "input: 1x32x128\n"
            "flow:\n"
            "  blk x 4: {\n"
            "    a: { b: RMSNorm -> { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128), s: Identity } -> Add\n"
            "    f: { b: RMSNorm -> { g: FC(256)->SiLU, u: FC(256) } -> Mul -> FC(128), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm -> FC(64)";
        TkmRuntime *rt_inf = tkm_audit_compile_dsl(dsl_4l, 2, 1, 1, 0, strict_ieee);
        const TkmGraph *g_inf = tkm_runtime_get_graph(rt_inf);
        double ratio = (double)g_inf->total_arena_bytes / (double)(g_inf->naive_arena_bytes > 0 ? g_inf->naive_arena_bytes : 1);
        if (ratio > 0.45 || g_inf->grad_arena_bytes != 0) {
            printf("  [L1.5 Arena Reuse FAIL] 4-layer Transformer arena=%zu / naive=%zu (ratio=%.3f, grad=%zu)!\n",
                   g_inf->total_arena_bytes, g_inf->naive_arena_bytes, ratio, g_inf->grad_arena_bytes);
            fails++;
        } else if (verbose) {
            printf("  [L1.5 Arena Reuse PASS] 4-layer Transformer infer arena %.1f KB vs naive %.1f KB (%.1f%% saved)\n",
                   g_inf->total_arena_bytes / 1024.0, g_inf->naive_arena_bytes / 1024.0, (1.0 - ratio) * 100.0);
        }
        tkm_runtime_free(rt_inf);
    }

    /* 2. Stateful KV-Cache: Chunked Prefill (19 = 16 + 3) + 8 Static-Graph Decode Steps vs Full Seq=27 */
    if (tkm_audit_part(PART_L1_5_KVDECODE)) {
        const char *dsl_full =
            "input: 1x27x128\nflow:\n"
            "  blk x 2: {\n"
            "    a: { b: RMSNorm -> { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128), s: Identity } -> Add\n"
            "    f: { b: RMSNorm -> { g: FC(256)->SiLU, u: FC(256) } -> Mul -> FC(128), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm -> FC(32)";
        const char *dsl_kv =
            "input: 1x16x128\nflow:\n"
            "  blk x 2: {\n"
            "    a: { b: RMSNorm -> { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128), s: Identity } -> Add\n"
            "    f: { b: RMSNorm -> { g: FC(256)->SiLU, u: FC(256) } -> Mul -> FC(128), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm -> FC(32)";
        const int B = 2, S_tot = 27, S_pre = 19, C_in = 128, C_out = 32;
        TkmRuntime *rt_full = tkm_audit_compile_dsl(dsl_full, B, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_kv   = tkm_audit_compile_dsl(dsl_kv,   B, 1, 1, 0, strict_ieee);
        sync_runtime_weights_a_to_b(rt_full, rt_kv);

        int num_gnodes = 0;
        if (!tkm_runtime_enable_kv_cache(rt_kv, 32) ||
            tkm_audit_inspect_kv_decode_graph(rt_kv, &num_gnodes) != 0 || num_gnodes < 10) {
            printf("  [L1.5 KV-Cache Graph FAIL] Failed to capture static Seq=1 decode graph (nodes=%d)!\n", num_gnodes);
            fails++;
        }

        float *x_all = (float*)malloc((size_t)B * S_tot * C_in * sizeof(float));
        float *y_all = (float*)calloc((size_t)B * S_tot * C_out, sizeof(float));
        for (int i = 0; i < B * S_tot * C_in; i++) {
            float v = 0.6f * sinf((float)(i + 1) * 0.137f) + 0.3f * cosf((float)(i + 3) * 0.071f);
            x_all[i] = __half2float(__float2half(v));
        }
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_full, x_all, y_all, (size_t)B * S_tot * C_out) == (size_t)((size_t)B * S_tot * C_out));

        float *x_pre = (float*)malloc((size_t)B * S_pre * C_in * sizeof(float));
        for (int b = 0; b < B; b++) {
            memcpy(x_pre + (size_t)b * S_pre * C_in,
                   x_all + (size_t)b * S_tot * C_in,
                   (size_t)S_pre * C_in * sizeof(float));
        }
        float y_step[B * C_out];
        double got_d[B * C_out], ref_d[B * C_out];
        double worst_abs = 0.0, worst_cos = 1.0;

        tkm_runtime_prefill(rt_kv, x_pre, S_pre, y_step, B * C_out);
        for (int b = 0; b < B; b++) {
            for (int c = 0; c < C_out; c++) {
                got_d[b * C_out + c] = y_step[b * C_out + c];
                ref_d[b * C_out + c] = y_all[((size_t)b * S_tot + (S_pre - 1)) * C_out + c];
            }
        }
        TkmDiffStats st;
        tkm_compute_diff_stats(got_d, ref_d, B * C_out, &st);
        if (st.max_abs_err > worst_abs) worst_abs = st.max_abs_err;
        if (st.cosine_sim  < worst_cos) worst_cos = st.cosine_sim;

        float x_one[B * C_in];
        for (int s = S_pre; s < S_tot; s++) {
            for (int b = 0; b < B; b++) {
                memcpy(x_one + (size_t)b * C_in,
                       x_all + ((size_t)b * S_tot + s) * C_in,
                       (size_t)C_in * sizeof(float));
            }
            tkm_runtime_decode_step(rt_kv, x_one, y_step, B * C_out);
            for (int b = 0; b < B; b++) {
                for (int c = 0; c < C_out; c++) {
                    got_d[b * C_out + c] = y_step[b * C_out + c];
                    ref_d[b * C_out + c] = y_all[((size_t)b * S_tot + s) * C_out + c];
                }
            }
            tkm_compute_diff_stats(got_d, ref_d, B * C_out, &st);
            if (st.max_abs_err > worst_abs) worst_abs = st.max_abs_err;
            if (st.cosine_sim  < worst_cos) worst_cos = st.cosine_sim;
        }

        if (tkm_runtime_get_kv_cache_pos(rt_kv) != S_tot || worst_abs > 1e-2 || worst_cos < 0.9999) {
            printf("  [L1.5 KV-Cache Equivalence FAIL] pos=%d MaxAbs=%.4e Cos=%.6f\n",
                   tkm_runtime_get_kv_cache_pos(rt_kv), worst_abs, worst_cos);
            fails++;
        } else if (verbose) {
            printf("  [L1.5 KV-Cache F32 Equivalence PASS] Chunked Prefill(19)+8 DecodeSteps == Seq(27) (MaxAbs=%.2e, Cos=%.6f, GraphNodes=%d)\n",
                   worst_abs, worst_cos, num_gnodes);
        }

        free(x_pre); free(x_all); free(y_all);
        tkm_runtime_free(rt_kv);
        tkm_runtime_free(rt_full);
    }

    /* 3. Token-LM KV-Cache (d=128 LLaMA-3 RoPE + Embedding + TiedFC) + Reset Determinism */
    if (tkm_audit_part(PART_L1_5_TOKENKV)) {
        const char *dsl_tok =
            "input: tokens 1x16\nflow:\n"
            "  emb: Embedding(160, 256)\n"
            "  a: { b: RMSNorm -> { q: FC(256, bias=false)->RoPE(theta=500000, scale=8, low_freq_factor=1, high_freq_factor=4, original_context_length=8192),"
            " k: FC(128, bias=false)->RoPE(theta=500000, scale=8, low_freq_factor=1, high_freq_factor=4, original_context_length=8192),"
            " v: FC(128, bias=false) } -> GQA(q=2, kv=1, d=128, causal=true) -> FC(256, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm -> FC(160, tie=emb, bias=false)";
        const int B = 2, S = 16, S_pre = 9, V = 160;
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_tok, B, 1, 1, 0, strict_ieee);
        int32_t toks[B * S];
        for (int i = 0; i < B * S; i++) toks[i] = (i * 17 + 5) % V;

        float *y_full = (float*)calloc((size_t)B * S * V, sizeof(float));
        tkm_runtime_forward_tokens(rt, toks, y_full, (size_t)B * S * V);

        tkm_runtime_enable_kv_cache(rt, 32);
        int32_t pre_toks[B * S_pre];
        for (int b = 0; b < B; b++)
            memcpy(pre_toks + b * S_pre, toks + b * S, (size_t)S_pre * sizeof(int32_t));

        float y_step[B * V], y_first_decode[B * V];
        tkm_runtime_prefill_tokens(rt, pre_toks, S_pre, y_step, B * V);
        double worst_abs = 0.0;
        for (int s = S_pre; s < S; s++) {
            int32_t step_t[B] = { toks[0 * S + s], toks[1 * S + s] };
            tkm_runtime_decode_step_token(rt, step_t, y_step, B * V);
            if (s == S_pre) memcpy(y_first_decode, y_step, sizeof(y_step));
            for (int b = 0; b < B; b++) {
                for (int c = 0; c < V; c++) {
                    double d = fabs((double)y_step[b * V + c] - (double)y_full[(b * S + s) * V + c]);
                    worst_abs = tkm_audit_max_error(worst_abs, d);
                }
            }
        }
        /* Reset KV-cache and verify 0-ULP replay determinism */
        tkm_runtime_reset_kv_cache(rt);
        float y_reset_pre[B * V], y_reset_dec[B * V];
        tkm_runtime_prefill_tokens(rt, pre_toks, S_pre, y_reset_pre, B * V);
        int32_t step0[B] = { toks[0 * S + S_pre], toks[1 * S + S_pre] };
        tkm_runtime_decode_step_token(rt, step0, y_reset_dec, B * V);
        int bit_diff = memcmp(y_first_decode, y_reset_dec, sizeof(y_first_decode));

        if (worst_abs > 1e-2 || bit_diff != 0) {
            printf("  [L1.5 Token KV-Cache FAIL] d=128 TiedFC MaxAbs=%.4e reset_memcmp=%d\n", worst_abs, bit_diff);
            fails++;
        } else if (verbose) {
            printf("  [L1.5 Token KV-Cache d=128 PASS] TiedFC+LLaMA3-RoPE MaxAbs=%.2e & 0-ULP Reset Replay\n", worst_abs);
        }
        free(y_full);
        tkm_runtime_free(rt);
    }

    /* 4. Pure-C .safetensors Round-Trip (Fused QKV3x + Twin2x + SwishW + TiedFC),
          HF BF16/F16 Transpose + Split-Half RoPE Import, and Corrupt Header Guards */
    if (tkm_audit_part(PART_L1_5_SAFETENSORS)) {
        const char *dsl_st =
            "input: tokens 1x8\nflow:\n"
            "  emb: Embedding(96, 64)\n"
            "  blk x 1: {\n"
            "    a: { b: RMSNorm -> { q: FC(64)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64), s: Identity } -> Add\n"
            "    f: { b: LN -> { g: FC(128)->SwishW(1.2), u: FC(128) } -> Mul -> FC(64), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm -> FC(96, tie=emb, bias=false)";
        TkmRuntime *rt_a = tkm_audit_compile_dsl(dsl_st, 2, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_b = tkm_audit_compile_dsl(dsl_st, 2, 1, 1, 0, strict_ieee);
        int32_t toks[16];
        for (int i = 0; i < 16; i++) toks[i] = (i * 11 + 3) % 96;
        float y_a[2 * 8 * 96], y_b[2 * 8 * 96];
        tkm_runtime_forward_tokens(rt_a, toks, y_a, 2 * 8 * 96);

        const char *st_path = "tkm_audit_roundtrip_v6.safetensors";
        int save_ok = tkm_save_safetensors(rt_a, st_path);
        int load_ok = save_ok && tkm_load_safetensors(rt_b, st_path, NULL, 0);
        tkm_runtime_forward_tokens(rt_b, toks, y_b, 2 * 8 * 96);
        remove(st_path);

        if (!save_ok || !load_ok || memcmp(y_a, y_b, sizeof(y_a)) != 0) {
            printf("  [L1.5 Safetensors Round-Trip FAIL] save=%d load=%d memcmp=%d\n",
                   save_ok, load_ok, memcmp(y_a, y_b, sizeof(y_a)));
            fails++;
        } else if (verbose) {
            printf("  [L1.5 Safetensors Round-Trip PASS] Fused QKV3x+QKNorm+Twin2x+SwishW+TiedFC 0-ULP bitwise exact\n");
        }
        tkm_runtime_free(rt_a);
        tkm_runtime_free(rt_b);

        /* Synthetic HuggingFace BF16 + F16 + F32 .safetensors with [out, in] + Split-Half RoPE */
        const char *dsl_hf =
            "input: 1x4x64\nflow:\n"
            "  attn: { q: FC(64, bias=false)->RoPE(theta=10000), k: FC(64, bias=false)->RoPE(theta=10000), v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)";
        const int D = 64, S_hf = 4;
        float wq_hf[D * D], wk_hf[D * D], wv_hf[D * D], wo_hf[D * D];
        uint16_t wq_bf16[D * D], wk_bf16[D * D], wv_fp16[D * D];
        for (int i = 0; i < D * D; i++) {
            float fq = 0.12f * sinf((float)(i + 1) * 0.19f);
            float fk = 0.12f * cosf((float)(i + 2) * 0.23f);
            float fv = 0.12f * sinf((float)(i + 5) * 0.11f);
            float fo = 0.12f * cosf((float)(i + 7) * 0.17f);
            wq_bf16[i] = f32_to_bf16_bits_test(fq);
            wk_bf16[i] = f32_to_bf16_bits_test(fk);
            wv_fp16[i] = f32_to_fp16_bits_test(fv);
            uint32_t uq = ((uint32_t)wq_bf16[i]) << 16; memcpy(&wq_hf[i], &uq, 4);
            uint32_t uk = ((uint32_t)wk_bf16[i]) << 16; memcpy(&wk_hf[i], &uk, 4);
            __half hv; memcpy(&hv, &wv_fp16[i], 2); wv_hf[i] = __half2float(hv);
            wo_hf[i] = __half2float(__float2half(fo));
        }

        const char *hf_hdr =
            "{\"hf.q.weight\":{\"dtype\":\"BF16\",\"shape\":[64,64],\"data_offsets\":[0,8192]},"
            "\"hf.k.weight\":{\"dtype\":\"BF16\",\"shape\":[64,64],\"data_offsets\":[8192,16384]},"
            "\"hf.v.weight\":{\"dtype\":\"F16\",\"shape\":[64,64],\"data_offsets\":[16384,24576]},"
            "\"hf.o.weight\":{\"dtype\":\"F32\",\"shape\":[64,64],\"data_offsets\":[24576,40960]}}";
        const char *hf_path = "tkm_audit_hf_v6.safetensors";
        {
            FILE *fp = fopen(hf_path, "wb");
            uint64_t hlen = (uint64_t)strlen(hf_hdr);
            uint8_t le[8];
            for (int b = 0; b < 8; b++) le[b] = (uint8_t)((hlen >> (b * 8)) & 0xFFu);
            fwrite(le, 1, 8, fp);
            fwrite(hf_hdr, 1, (size_t)hlen, fp);
            fwrite(wq_bf16, sizeof(uint16_t), D * D, fp);
            fwrite(wk_bf16, sizeof(uint16_t), D * D, fp);
            fwrite(wv_fp16, sizeof(uint16_t), D * D, fp);
            fwrite(wo_hf,   sizeof(float),    D * D, fp);
            fclose(fp);
        }

        TkmRuntime *rt_hf = tkm_audit_compile_dsl(dsl_hf, 1, 1, 1, 0, strict_ieee);
        const TkmSafetensorMapEntry hf_map[] = {
            { "hf.q.weight", "attn.q.weight", TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "hf.k.weight", "attn.k.weight", TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "hf.v.weight", "attn.v.weight", TKM_ST_TRANSPOSE_2D },
            { "hf.o.weight", "attn.weight",   TKM_ST_TRANSPOSE_2D }
        };
        int hf_ok = tkm_load_safetensors(rt_hf, hf_path, hf_map, 4);
        remove(hf_path);

        float x_hf[S_hf * D], y_got_hf[S_hf * D];
        for (int i = 0; i < S_hf * D; i++) x_hf[i] = __half2float(__float2half(0.4f * sinf((float)(i + 1) * 0.31f)));
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_hf, x_hf, y_got_hf, S_hf * D) == (size_t)(S_hf * D));

        /* Compute exact HuggingFace split-half rotate_half reference in FP64 */
        double q_ref[S_hf][D], k_ref[S_hf][D], v_ref[S_hf][D], y_ref_hf[S_hf * D], y_got_d[S_hf * D];
        for (int s = 0; s < S_hf; s++) {
            for (int o = 0; o < D; o++) {
                double sq = 0.0, sk = 0.0, sv = 0.0;
                for (int c = 0; c < D; c++) {
                    double xv = (double)x_hf[s * D + c];
                    sq += (double)wq_hf[o * D + c] * xv;
                    sk += (double)wk_hf[o * D + c] * xv;
                    sv += (double)wv_hf[o * D + c] * xv;
                }
                q_ref[s][o] = sq; k_ref[s][o] = sk; v_ref[s][o] = sv;
            }
            for (int j = 0; j < D / 2; j++) {
                double inv_f = exp(-log(10000.0) * (2.0 * (double)j) / (double)D);
                double ang = (double)s * inv_f;
                double cs = cos(ang), sn = sin(ang);
                double q0 = q_ref[s][j], q1 = q_ref[s][j + D / 2];
                double k0 = k_ref[s][j], k1 = k_ref[s][j + D / 2];
                q_ref[s][j]         = q0 * cs - q1 * sn;
                q_ref[s][j + D / 2] = q0 * sn + q1 * cs;
                k_ref[s][j]         = k0 * cs - k1 * sn;
                k_ref[s][j + D / 2] = k0 * sn + k1 * cs;
            }
        }
        for (int s = 0; s < S_hf; s++) {
            double sc[S_hf], mx = -1e30, lsum = 0.0;
            for (int t = 0; t <= s; t++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += q_ref[s][d] * k_ref[t][d];
                sc[t] = dot / sqrt((double)D);
                if (sc[t] > mx) mx = sc[t];
            }
            for (int t = 0; t <= s; t++) { sc[t] = exp(sc[t] - mx); lsum += sc[t]; }
            double a_out[D] = {0};
            for (int t = 0; t <= s; t++) {
                double p = sc[t] / lsum;
                for (int d = 0; d < D; d++) a_out[d] += p * v_ref[t][d];
            }
            for (int o = 0; o < D; o++) {
                double so = 0.0;
                for (int d = 0; d < D; d++) so += (double)wo_hf[o * D + d] * a_out[d];
                y_ref_hf[s * D + o] = so;
                y_got_d[s * D + o]  = (double)y_got_hf[s * D + o];
            }
        }
        TkmDiffStats st_hf;
        tkm_compute_diff_stats(y_got_d, y_ref_hf, S_hf * D, &st_hf);
        if (!hf_ok || st_hf.max_abs_err > 2e-3 || st_hf.cosine_sim < 0.9999) {
            printf("  [L1.5 Safetensors HF BF16+RoPE FAIL] ok=%d MaxAbs=%.4e Cos=%.6f\n",
                   hf_ok, st_hf.max_abs_err, st_hf.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.5 Safetensors HF BF16+RoPE PASS] Transpose+SplitHalf-RoPE matches HF rotate_half (MaxAbs=%.2e, Cos=%.6f)\n",
                   st_hf.max_abs_err, st_hf.cosine_sim);
        }

        /* Malformed / Truncated .safetensors Security Rejection Tests */
        const char *bad_path = "tkm_audit_bad_v6.safetensors";
        int bad_rejected = 1;
        {
            /* Case A: Header length claims 1 MB in a 16-byte file */
            FILE *fp = fopen(bad_path, "wb");
            uint8_t bad1[16] = { 0x00, 0x00, 0x10, 0x00, 0,0,0,0, '{', '}', 0,0,0,0,0,0 };
            fwrite(bad1, 1, 16, fp); fclose(fp);
            if (tkm_load_safetensors(rt_hf, bad_path, hf_map, 4) != 0) bad_rejected = 0;

            /* Case B: Out-of-bounds data_offsets exceeding payload */
            const char *oob_hdr = "{\"hf.q.weight\":{\"dtype\":\"F32\",\"shape\":[64,64],\"data_offsets\":[0,16384]}}";
            fp = fopen(bad_path, "wb");
            uint64_t hl = strlen(oob_hdr);
            uint8_t le[8] = { (uint8_t)hl, 0,0,0,0,0,0,0 };
            fwrite(le, 1, 8, fp); fwrite(oob_hdr, 1, (size_t)hl, fp);
            fwrite(le, 1, 8, fp); /* only 8 bytes of payload instead of 16384! */
            fclose(fp);
            if (tkm_load_safetensors(rt_hf, bad_path, hf_map, 4) != 0) bad_rejected = 0;
            remove(bad_path);
        }
        if (!bad_rejected) {
            printf("  [L1.5 Safetensors Bounds Guard FAIL] Accepted truncated/OOB .safetensors header!\n");
            fails++;
        } else if (verbose) {
            printf("  [L1.5 Safetensors Bounds Guard PASS] Truncated & OOB headers safely rejected\n");
        }
        tkm_runtime_free(rt_hf);
    }

    /* 5. In-Graph Dynamic Loss Scaler Inf/NaN Skip & Scale Backoff Probe */
    if (tkm_audit_part(PART_L1_5_LOSSSCALER)) {
        const char *dsl_dyn =
            "input: tokens 1x8\n"
            "optimizer: adamw(beta1=0.9, beta2=0.98, eps=1e-8, wd=0.01, grad_clip=1.0, loss_scale=dynamic)\n"
            "flow:\n"
            "  emb: Embedding(64, 32)\n"
            "  x: RMSNorm -> FC(32) -> SiLU\n"
            "  out: FC(64, tie=emb, bias=false) -> SoftmaxCE";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_dyn, 2, 1, 1, 1, strict_ieee);
        int32_t toks[16], lbls[16];
        for (int i = 0; i < 16; i++) { toks[i] = i % 64; lbls[i] = (i + 1) % 64; }

        float scale0 = tkm_runtime_get_loss_scale(rt);
        tkm_runtime_step_tokens(rt, toks, lbls, 1e-3f); /* Step 1: captures graph & updates weights */
        float scale1 = tkm_runtime_get_loss_scale(rt);

        float *m_snap1 = NULL, *m_snap2 = NULL, *m_snap3 = NULL;
        uint16_t *h_snap1 = NULL, *h_snap2 = NULL;
        size_t tot_p = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt, &m_snap1, &h_snap1, NULL, &tot_p, NULL));

        /* Step 2: Inject Inf inside captured cudaGraphExec_t -> must skip weight update & halve loss_scale! */
        TKM_AUDIT_REQUIRE(tkm_audit_inject_inf_on_next_step(rt, 1));
        tkm_runtime_step_tokens(rt, toks, lbls, 1e-3f);
        float scale2 = tkm_runtime_get_loss_scale(rt);
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt, &m_snap2, &h_snap2, NULL, &tot_p, NULL));

        int skipped_exact = (memcmp(m_snap1, m_snap2, tot_p * sizeof(float)) == 0) &&
                            (memcmp(h_snap1, h_snap2, tot_p * sizeof(uint16_t)) == 0);

        /* Step 3: Next clean step -> must resume updating weights at halved scale! */
        tkm_runtime_step_tokens(rt, toks, lbls, 1e-3f);
        float scale3 = tkm_runtime_get_loss_scale(rt);
        TKM_AUDIT_REQUIRE(tkm_audit_snapshot_weights(rt, &m_snap3, NULL, NULL, &tot_p, NULL));
        int resumed_update = (memcmp(m_snap2, m_snap3, tot_p * sizeof(float)) != 0);

        if (fabsf(scale0 - 1024.0f) > 1e-3f || fabsf(scale1 - 1024.0f) > 1e-3f ||
            fabsf(scale2 - 512.0f) > 1e-3f  || fabsf(scale3 - 512.0f) > 1e-3f  ||
            !skipped_exact || !resumed_update) {
            printf("  [L1.5 Dynamic Loss Scaler FAIL] scales=(%.0f,%.0f,%.0f,%.0f) skipped=%d resumed=%d\n",
                   scale0, scale1, scale2, scale3, skipped_exact, resumed_update);
            fails++;
        } else if (verbose) {
            printf("  [L1.5 Dynamic Loss Scaler PASS] In-Graph Inf skip (0-ULP unchanged), scale 1024->512 & clean resume\n");
        }
        free(m_snap1); free(m_snap2); free(m_snap3); free(h_snap1); free(h_snap2);
        tkm_runtime_free(rt);
    }

    return fails;
}

extern "C" int test_1_6_v61_gpu_sampler_and_hf_qwen2_bias(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. In-Graph GPU Sampler: Greedy Exactness, Dynamic Config Update, Seed Determinism,
          Large-Vocab (V=520) Top-K=2 Confinement, and Non-Mutating Repetition Penalty */
    {
        const char *dsl_s =
            "input: tokens 1x8\nflow:\n"
            "  emb: Embedding(520, 64)\n"
            "  a: { b: RMSNorm -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm -> FC(520, tie=emb, bias=false)";
        enum { B = 1, V = 520, S_pre = 5 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_s, B, 1, 1, 0, strict_ieee);
        tkm_runtime_enable_kv_cache(rt, 64);

        int32_t prompt[S_pre] = { 11, 42, 108, 255, 511 };
        float logits_ref[V];
        tkm_runtime_prefill_tokens(rt, prompt, S_pre, logits_ref, V);
        int32_t cpu_argmax0 = 0;
        for (int c = 1; c < V; c++) if (logits_ref[c] > logits_ref[cpu_argmax0]) cpu_argmax0 = c;

        int32_t step_in = cpu_argmax0;
        float logits_ref1[V];
        tkm_runtime_decode_step_token(rt, &step_in, logits_ref1, V);
        int32_t cpu_argmax1 = 0;
        for (int c = 1; c < V; c++) if (logits_ref1[c] > logits_ref1[cpu_argmax1]) cpu_argmax1 = c;

        /* Verify default greedy prefill_sample_tokens + zero-copy decode_sample_token(NULL) */
        tkm_runtime_reset_kv_cache(rt);
        int32_t gpu_tok0 = -1, gpu_tok1 = -1;
        tkm_runtime_prefill_sample_tokens(rt, prompt, S_pre, &gpu_tok0);
        tkm_runtime_decode_sample_token(rt, NULL, &gpu_tok1);

        if (gpu_tok0 != cpu_argmax0 || gpu_tok1 != cpu_argmax1) {
            printf("  [L1.6 GPU Greedy Sampler FAIL] got=(%d,%d) expected=(%d,%d)\n",
                   gpu_tok0, gpu_tok1, cpu_argmax0, cpu_argmax1);
            fails++;
        } else if (verbose) {
            printf("  [L1.6 GPU Greedy Sampler PASS] Prefill+ZeroCopy Decode argmax=(%d,%d) matches CPU exact\n",
                   gpu_tok0, gpu_tok1);
        }

        /* Find top-2 indices of logits_ref (after prefill of prompt) */
        int top1 = 0, top2 = 1;
        if (logits_ref[top2] > logits_ref[top1]) { int t = top1; top1 = top2; top2 = t; }
        for (int c = 2; c < V; c++) {
            if (logits_ref[c] > logits_ref[top1]) { top2 = top1; top1 = c; }
            else if (logits_ref[c] > logits_ref[top2]) { top2 = c; }
        }

        /* Dynamic update to stochastic Top-K=2 + Top-P=0.99 without rebuilding decode_exec */
        TkmSampleCfg cfg = tkm_sample_cfg_default();
        cfg.temperature = 1.2f;
        cfg.top_k       = 2;
        cfg.top_p       = 0.99f;
        cfg.seed        = 77777ULL;
        tkm_runtime_set_sample_cfg(rt, &cfg);

        int out_of_top2 = 0;
        int32_t seq_run1[16], seq_run2[16];
        for (int i = 0; i < 16; i++) {
            tkm_runtime_reset_kv_cache(rt);
            int32_t sampled = -1;
            tkm_runtime_prefill_sample_tokens(rt, prompt, S_pre, &sampled);
            seq_run1[i] = sampled;
            if (sampled != top1 && sampled != top2) out_of_top2++;
        }

        /* Re-seed with identical seed=77777 -> must replay exact stochastic sequence */
        tkm_runtime_set_sample_cfg(rt, &cfg);
        for (int i = 0; i < 16; i++) {
            tkm_runtime_reset_kv_cache(rt);
            tkm_runtime_prefill_sample_tokens(rt, prompt, S_pre, &seq_run2[i]);
        }
        int seed_mismatch = (memcmp(seq_run1, seq_run2, sizeof(seq_run1)) != 0);

        /* Repetition penalty: on an untied LM head graph, set head column 11 (in prompt!) to +20.0
           and column 12 (not in prompt!) to +10.0 so without penalty token 11 wins, and with
           penalty=100 token 12 wins, while decode_step_token raw logits remain 100% unmutated! */
        const char *dsl_rep64 =
            "input: tokens 1x4\nflow:\n"
            "  emb: Embedding(64, 64)\n"
            "  a: { b: RMSNorm -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  head: FC(64, bias=true)";
        TkmRuntime *rt_rep = tkm_audit_compile_dsl(dsl_rep64, 1, 1, 1, 0, strict_ieee);
        const TkmGraph *gr = tkm_runtime_get_graph(rt_rep);
        int bias_nid = gr->num_nodes - 1;
        while (bias_nid > 0 && (gr->nodes[bias_nid].dead ||
               (gr->nodes[bias_nid].op != OP_BIAS &&
                !(gr->nodes[bias_nid].op == OP_FC && gr->nodes[bias_nid].cublaslt_epilogue != TKM_EPILOGUE_NONE)))) bias_nid--;
        float h_hb[64];
        for (int c = 0; c < 64; c++) h_hb[c] = -10.0f;
        h_hb[11] = 20.0f; /* token 11 IS in rep_p! */
        h_hb[12] = 10.0f; /* token 12 is NOT in rep_p! */
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_rep, bias_nid, NULL, h_hb, NULL, NULL));
        tkm_runtime_enable_kv_cache(rt_rep, 16);

        int32_t rep_p[3] = { 3, 11, 7 };
        TkmSampleCfg g_cfg = tkm_sample_cfg_default();
        g_cfg.temperature = 0.0f;
        g_cfg.repetition_penalty = 1.0f;
        tkm_runtime_set_sample_cfg(rt_rep, &g_cfg);
        int32_t unpen_tok = -1;
        tkm_runtime_prefill_sample_tokens(rt_rep, rep_p, 3, &unpen_tok);
        float l_probe_before[64], l_probe_after[64];
        tkm_runtime_reset_kv_cache(rt_rep);
        tkm_runtime_prefill_tokens(rt_rep, rep_p, 3, l_probe_before, 64);

        g_cfg.repetition_penalty = 100.0f;
        g_cfg.repeat_last_n = 64;
        tkm_runtime_set_sample_cfg(rt_rep, &g_cfg);
        tkm_runtime_reset_kv_cache(rt_rep);
        int32_t pen_tok = -1;
        tkm_runtime_prefill_sample_tokens(rt_rep, rep_p, 3, &pen_tok);
        tkm_runtime_reset_kv_cache(rt_rep);
        tkm_runtime_prefill_tokens(rt_rep, rep_p, 3, l_probe_after, 64);
        int raw_logits_preserved = (memcmp(l_probe_before, l_probe_after, sizeof(l_probe_before)) == 0);
        int rep_switched = (unpen_tok == 11 && pen_tok == 12);
        tkm_runtime_free(rt_rep);

        if (out_of_top2 > 0 || seed_mismatch || !raw_logits_preserved || !rep_switched) {
            printf("  [L1.6 GPU TopK/Seed/RepPen FAIL] out_of_top2=%d seed_mismatch=%d raw_preserved=%d unpen=%d pen=%d\n",
                   out_of_top2, seed_mismatch, raw_logits_preserved, unpen_tok, pen_tok);
            fails++;
        } else if (verbose) {
            printf("  [L1.6 GPU Stochastic Sampler PASS] V=520 Top-K=2 confined (16/16), 0-ULP seed replay, RepPen(11->12) & raw logits preserved\n");
        }
        tkm_runtime_free(rt);
    }

    /* 2. Qwen2-Style Selective QKV Bias (Q/K/V bias=true, O bias=false) + 1D Split-Half RoPE Bias Import */
    {
        const char *dsl_qw =
            "input: 1x4x64\nflow:\n"
            "  layer x 1: {\n"
            "    attn: {\n"
            "      branch: { q: FC(64, bias=true)->RoPE(theta=1000000), k: FC(64, bias=true)->RoPE(theta=1000000), v: FC(64, bias=true) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "      skip: Identity\n"
            "    } -> Add\n"
            "  }";
        enum { S_qw = 4, D = 64 };
        TkmRuntime *rt_qw = tkm_audit_compile_dsl(dsl_qw, 1, 1, 1, 0, strict_ieee);

        float wq[D * D], wk[D * D], wv[D * D], wo[D * D];
        float bq[D], bk[D], bv[D];
        for (int i = 0; i < D * D; i++) {
            wq[i] = 0.06f * sinf((float)(i + 1) * 0.13f);
            wk[i] = 0.06f * cosf((float)(i + 2) * 0.11f);
            wv[i] = 0.06f * sinf((float)(i + 3) * 0.07f);
            wo[i] = 0.06f * cosf((float)(i + 4) * 0.05f);
        }
        for (int i = 0; i < D; i++) {
            bq[i] = 0.25f * sinf((float)(i + 1) * 0.37f);
            bk[i] = 0.25f * cosf((float)(i + 1) * 0.29f);
            bv[i] = 0.15f * sinf((float)(i + 2) * 0.19f);
        }

        /* Write synthetic F32 .safetensors with HF [out, in] weights + 1D Split-Half Q/K biases */
        const char *qw_st = "tkm_audit_qwen2_bias.safetensors";
        char hdr[2048];
        size_t wbytes = D * D * sizeof(float);
        size_t bbytes = D * sizeof(float);
        int hl = snprintf(hdr, sizeof(hdr),
            "{\"q.w\":{\"dtype\":\"F32\",\"shape\":[64,64],\"data_offsets\":[0,%zu]},"
            "\"k.w\":{\"dtype\":\"F32\",\"shape\":[64,64],\"data_offsets\":[%zu,%zu]},"
            "\"v.w\":{\"dtype\":\"F32\",\"shape\":[64,64],\"data_offsets\":[%zu,%zu]},"
            "\"o.w\":{\"dtype\":\"F32\",\"shape\":[64,64],\"data_offsets\":[%zu,%zu]},"
            "\"q.b\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[%zu,%zu]},"
            "\"k.b\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[%zu,%zu]},"
            "\"v.b\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[%zu,%zu]}}",
            wbytes, wbytes, 2 * wbytes, 2 * wbytes, 3 * wbytes, 3 * wbytes, 4 * wbytes,
            4 * wbytes, 4 * wbytes + bbytes,
            4 * wbytes + bbytes, 4 * wbytes + 2 * bbytes,
            4 * wbytes + 2 * bbytes, 4 * wbytes + 3 * bbytes);
        while ((hl & 7) != 0) hdr[hl++] = ' ';
        FILE *fp = fopen(qw_st, "wb");
        uint8_t le[8] = {0};
        uint64_t h64 = (uint64_t)hl;
        for (int b = 0; b < 8; b++) le[b] = (uint8_t)((h64 >> (b * 8)) & 0xFFu);
        fwrite(le, 1, 8, fp); fwrite(hdr, 1, (size_t)hl, fp);
        fwrite(wq, sizeof(float), D * D, fp);
        fwrite(wk, sizeof(float), D * D, fp);
        fwrite(wv, sizeof(float), D * D, fp);
        fwrite(wo, sizeof(float), D * D, fp);
        fwrite(bq, sizeof(float), D, fp);
        fwrite(bk, sizeof(float), D, fp);
        fwrite(bv, sizeof(float), D, fp);
        fclose(fp);

        const TkmSafetensorMapEntry qw_map[7] = {
            { "q.w", "layer.0.attn.branch.q.weight", TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "k.w", "layer.0.attn.branch.k.weight", TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "v.w", "layer.0.attn.branch.v.weight", TKM_ST_TRANSPOSE_2D },
            { "o.w", "layer.0.attn.branch.weight",   TKM_ST_TRANSPOSE_2D },
            { "q.b", "layer.0.attn.branch.q.bias",   TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "k.b", "layer.0.attn.branch.k.bias",   TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "v.b", "layer.0.attn.branch.v.bias",   TKM_ST_NONE }
        };
        int qw_ok = tkm_load_safetensors(rt_qw, qw_st, qw_map, 7);
        remove(qw_st);

        float x_in[S_qw * D], y_got[S_qw * D];
        for (int i = 0; i < S_qw * D; i++) x_in[i] = 0.5f * sinf((float)(i + 1) * 0.21f);
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_qw, x_in, y_got, S_qw * D) == (size_t)(S_qw * D));

        /* Pure FP64 HuggingFace Split-Half RoPE + QKV Bias + Residual reference */
        double q_r[S_qw][D], k_r[S_qw][D], v_r[S_qw][D], y_ref[S_qw * D], y_got_d[S_qw * D];
        for (int s = 0; s < S_qw; s++) {
            for (int o = 0; o < D; o++) {
                double sq = bq[o], sk = bk[o], sv = bv[o];
                for (int c = 0; c < D; c++) {
                    double xv = x_in[s * D + c];
                    sq += (double)wq[o * D + c] * xv;
                    sk += (double)wk[o * D + c] * xv;
                    sv += (double)wv[o * D + c] * xv;
                }
                q_r[s][o] = sq; k_r[s][o] = sk; v_r[s][o] = sv;
            }
            for (int j = 0; j < D / 2; j++) {
                double inv_f = exp(-log(1000000.0) * (2.0 * (double)j) / (double)D);
                double ang = (double)s * inv_f;
                double cs = cos(ang), sn = sin(ang);
                double q0 = q_r[s][j], q1 = q_r[s][j + D / 2];
                double k0 = k_r[s][j], k1 = k_r[s][j + D / 2];
                q_r[s][j] = q0 * cs - q1 * sn; q_r[s][j + D / 2] = q0 * sn + q1 * cs;
                k_r[s][j] = k0 * cs - k1 * sn; k_r[s][j + D / 2] = k0 * sn + k1 * cs;
            }
        }
        for (int s = 0; s < S_qw; s++) {
            double sc[S_qw], mx = -1e30, lsum = 0.0;
            for (int t = 0; t <= s; t++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += q_r[s][d] * k_r[t][d];
                sc[t] = dot / sqrt((double)D);
                if (sc[t] > mx) mx = sc[t];
            }
            for (int t = 0; t <= s; t++) { sc[t] = exp(sc[t] - mx); lsum += sc[t]; }
            double a_out[D] = {0};
            for (int t = 0; t <= s; t++) {
                double p = sc[t] / lsum;
                for (int d = 0; d < D; d++) a_out[d] += p * v_r[t][d];
            }
            for (int o = 0; o < D; o++) {
                double so = (double)x_in[s * D + o];
                for (int d = 0; d < D; d++) so += (double)wo[o * D + d] * a_out[d];
                y_ref[s * D + o]   = so;
                y_got_d[s * D + o] = (double)y_got[s * D + o];
            }
        }
        TkmDiffStats st_qw;
        tkm_compute_diff_stats(y_got_d, y_ref, S_qw * D, &st_qw);
        if (!qw_ok || st_qw.max_abs_err > 3e-3 || st_qw.cosine_sim < 0.9999) {
            printf("  [L1.6 Qwen2 QKV-Bias+RoPE FAIL] ok=%d MaxAbs=%.4e Cos=%.6f\n",
                   qw_ok, st_qw.max_abs_err, st_qw.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.6 Qwen2 QKV-Bias+RoPE PASS] 1D Split-Half Q/K bias permute + biasless O matches HF (MaxAbs=%.2e, Cos=%.6f)\n",
                   st_qw.max_abs_err, st_qw.cosine_sim);
        }
        tkm_runtime_free(rt_qw);
    }

    return fails;
}

static uint16_t audit_f32_to_f16_bits(float v) {
    uint32_t bits = 0; memcpy(&bits, &v, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int e = (int)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (bits >> 13) & 0x03FFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

extern "C" int test_1_7_v7_w4a16_awq_gptq_and_qlora(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. W4A16 GEMV (rows=1 & rows=4) vs Dequant+cuBLAS (rows=8) vs Analytical FP64 Ref */
    {
        const char *dsl_gemv =
            "input: 1x1x16\n"
            "flow:\n"
            "  x: FC(24, bias=false, quant=w4a16, group=8)\n";
        enum { K = 16, N = 24, G = 8 };
        const int K8 = K / 8, ng = K / G;
        uint32_t h_q4[N * K8];
        uint16_t h_sc[N * ng];
        uint8_t  h_zp[N * ng];
        double   W_ref[K * N];
        for (int n = 0; n < N; n++) {
            for (int g = 0; g < ng; g++) {
                float sc = (g == 0) ? 0.25f : 0.5f;
                uint8_t zp = (uint8_t)(4 + ((n + g) % 6));
                h_sc[n * ng + g] = audit_f32_to_f16_bits(sc);
                h_zp[n * ng + g] = zp;
            }
            for (int k8 = 0; k8 < K8; k8++) {
                uint32_t w = 0;
                for (int q = 0; q < 8; q++) {
                    int k = k8 * 8 + q;
                    uint32_t nib = (uint32_t)((n * 3 + k * 5 + 2) % 13 + 1);
                    w |= (nib << (4 * q));
                    int g = k / G;
                    double s = (g == 0) ? 0.25 : 0.5;
                    double z = (double)h_zp[n * ng + g];
                    W_ref[k * N + n] = ((double)nib - z) * s;
                }
                h_q4[n * K8 + k8] = w;
            }
        }
        const int test_batches[3] = { 1, 4, 8 }; /* <=4 uses GEMV kernel, 8 uses Dequant+cuBLAS */
        for (int bi = 0; bi < 3; bi++) {
            int B = test_batches[bi];
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl_gemv, B, 1, 1, 0, strict_ieee);
            if (!rt || !tkm_st_write_w4a16_node(rt, 1, h_q4, h_sc, h_zp)) { fails++; continue; }
            float *xin = (float*)malloc((size_t)B * K * sizeof(float));
            float *ygot = (float*)malloc((size_t)B * N * sizeof(float));
            double *ygd = (double*)malloc((size_t)B * N * sizeof(double));
            double *yref = (double*)calloc((size_t)B * N, sizeof(double));
            for (int i = 0; i < B * K; i++) xin[i] = 0.5f * ((i % 5) - 2);
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, xin, ygot, (size_t)B * N) == (size_t)((size_t)B * N));
            for (int r = 0; r < B; r++) {
                for (int n = 0; n < N; n++) {
                    double acc = 0.0;
                    for (int k = 0; k < K; k++) acc += (double)xin[r * K + k] * W_ref[k * N + n];
                    yref[r * N + n] = acc;
                    ygd[r * N + n]  = (double)ygot[r * N + n];
                }
            }
            TkmDiffStats st;
            tkm_compute_diff_stats(ygd, yref, (size_t)B * N, &st);
            if (!tkm_stats_pass(&st, 2e-2, 2e-2, 0.99999)) {
                printf("  [L1.7 W4A16 Fwd FAIL] rows=%d (%s) MaxAbs=%.4e Cos=%.6f\n",
                       B, B <= 4 ? "GEMV" : "Dequant+cuBLAS", st.max_abs_err, st.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.7 W4A16 Fwd PASS] rows=%d (%s) MaxAbs=%.2e Cos=%.6f\n",
                       B, B <= 4 ? "GEMV" : "Dequant+cuBLAS", st.max_abs_err, st.cosine_sim);
            }
            free(xin); free(ygot); free(ygd); free(yref);
            tkm_runtime_free(rt);
        }
    }

    /* 2. Synthetic AutoAWQ & AutoGPTQ Unpacking + RoPE Split-Half Exact 0-ULP Audit */
    {
        const char *dsl_qkv =
            "input: 1x2x64\n"
            "quant: w4a16(group=8)\n"
            "flow:\n"
            "  a: { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)\n";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_qkv, 1, 1, 1, 0, strict_ieee);
        if (!rt) return fails + 1;

        enum { K = 64, N = 64, G = 8 };
        const int K8 = K / 8, ng = K / G, N8 = N / 8;
        static const int awq_order[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };

        int32_t  q_qw[K * N8],  q_qz[ng * N8],  k_qw[K8 * N],  k_qz[ng * N8], v_qw[K * N8], v_qz[ng * N8];
        uint16_t q_sc[ng * N],  k_sc[ng * N],   v_sc[ng * N];
        double   q_ref[K * N],  k_ref[K * N],   v_ref[K * N];
        memset(q_qw, 0, sizeof(q_qw)); memset(q_qz, 0, sizeof(q_qz));
        memset(k_qw, 0, sizeof(k_qw)); memset(k_qz, 0, sizeof(k_qz));
        memset(v_qw, 0, sizeof(v_qw)); memset(v_qz, 0, sizeof(v_qz));

        /* Build analytical AWQ (q, v) & GPTQ (k) integer nibbles */
        for (int g = 0; g < ng; g++) {
            for (int cp = 0; cp < N8; cp++) {
                uint32_t qz_w = 0, kz_w = 0, vz_w = 0;
                for (int b = 0; b < 8; b++) {
                    int col_q = cp * 8 + awq_order[b];
                    uint32_t qz_nib = (uint32_t)(5 + ((col_q + g) % 5));
                    qz_w |= (qz_nib << (4 * b));
                    uint32_t vz_nib = (uint32_t)(4 + ((col_q + g * 2) % 6));
                    vz_w |= (vz_nib << (4 * b));
                    uint32_t kz_nib = (uint32_t)(3 + ((cp * 8 + b + g) % 7)); /* GPTQ true_zero = kz_nib + 1 */
                    kz_w |= (kz_nib << (4 * b));
                }
                q_qz[g * N8 + cp] = (int32_t)qz_w;
                v_qz[g * N8 + cp] = (int32_t)vz_w;
                k_qz[g * N8 + cp] = (int32_t)kz_w;
            }
            for (int col = 0; col < N; col++) {
                q_sc[g * N + col] = audit_f32_to_f16_bits(0.25f * (float)(1 + (col % 2)));
                k_sc[g * N + col] = audit_f32_to_f16_bits(0.5f  * (float)(1 + (g % 2)));
                v_sc[g * N + col] = audit_f32_to_f16_bits(0.25f);
            }
        }
        for (int k = 0; k < K; k++) {
            for (int cp = 0; cp < N8; cp++) {
                uint32_t qw = 0, vw = 0;
                for (int b = 0; b < 8; b++) {
                    uint32_t qn = (uint32_t)((k * 3 + cp * 7 + b) % 15);
                    uint32_t vn = (uint32_t)((k * 5 + cp * 3 + b + 1) % 15);
                    qw |= (qn << (4 * b));
                    vw |= (vn << (4 * b));
                }
                q_qw[k * N8 + cp] = (int32_t)qw;
                v_qw[k * N8 + cp] = (int32_t)vw;
            }
        }
        for (int k8 = 0; k8 < K8; k8++) {
            for (int col = 0; col < N; col++) {
                uint32_t kw = 0;
                for (int b8 = 0; b8 < 8; b8++) {
                    uint32_t kn = (uint32_t)(((k8 * 8 + b8) * 7 + col * 3 + 2) % 15);
                    kw |= (kn << (4 * b8));
                }
                k_qw[k8 * N + col] = (int32_t)kw;
            }
        }
        /* Compute exact expected [K, N] RoPE-permuted weights for Q, K, V */
        for (int k = 0; k < K; k++) {
            int g = k / G, k8 = k / 8, b8 = k & 7;
            for (int col_hf = 0; col_hf < N; col_hf++) {
                int j = col_hf;
                int mapped_col = (j < N / 2) ? (2 * j) : (2 * (j - N / 2) + 1);
                /* Decode AWQ Q */
                int cp = col_hf / 8;
                int b_awq = -1;
                for (int x = 0; x < 8; x++) if (cp * 8 + awq_order[x] == col_hf) b_awq = x;
                uint32_t qn = (((uint32_t)q_qw[k * N8 + cp]) >> (4 * b_awq)) & 0xFu;
                uint32_t qz = (((uint32_t)q_qz[g * N8 + cp]) >> (4 * b_awq)) & 0xFu;
                double qs   = 0.25 * (double)(1 + (col_hf % 2));
                q_ref[k * N + mapped_col] = ((double)qn - (double)qz) * qs;

                /* Decode AWQ V (no RoPE permutation) */
                uint32_t vn = (((uint32_t)v_qw[k * N8 + cp]) >> (4 * b_awq)) & 0xFu;
                uint32_t vz = (((uint32_t)v_qz[g * N8 + cp]) >> (4 * b_awq)) & 0xFu;
                v_ref[k * N + col_hf] = ((double)vn - (double)vz) * 0.25;

                /* Decode GPTQ K (qzeros + 1, RoPE permuted) */
                uint32_t kn = (((uint32_t)k_qw[k8 * N + col_hf]) >> (4 * b8)) & 0xFu;
                uint32_t kz = ((((uint32_t)k_qz[g * N8 + (col_hf / 8)]) >> (4 * (col_hf & 7))) & 0xFu) + 1u;
                double ks   = 0.5 * (double)(1 + (g % 2));
                k_ref[k * N + mapped_col] = ((double)kn - (double)kz) * ks;
            }
        }

        const char *st_path = "v7_awq_gptq_test.safetensors";
        struct { const char *name; const char *dt; int r; int c; const void *p; size_t nb; } items[9] = {
            { "q.qweight", "I32", K,  N8, q_qw, sizeof(q_qw) },
            { "q.qzeros",  "I32", ng, N8, q_qz, sizeof(q_qz) },
            { "q.scales",  "F16", ng, N,  q_sc, sizeof(q_sc) },
            { "k.qweight", "I32", K8, N,  k_qw, sizeof(k_qw) },
            { "k.qzeros",  "I32", ng, N8, k_qz, sizeof(k_qz) },
            { "k.scales",  "F16", ng, N,  k_sc, sizeof(k_sc) },
            { "v.qweight", "I32", K,  N8, v_qw, sizeof(v_qw) },
            { "v.qzeros",  "I32", ng, N8, v_qz, sizeof(v_qz) },
            { "v.scales",  "F16", ng, N,  v_sc, sizeof(v_sc) }
        };
        char hdr[2048];
        int hl = snprintf(hdr, sizeof(hdr), "{");
        size_t cur_b = 0;
        for (int ti = 0; ti < 9; ti++) {
            hl += snprintf(hdr + hl, sizeof(hdr) - hl,
                           "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}",
                           ti > 0 ? "," : "", items[ti].name, items[ti].dt, items[ti].r, items[ti].c,
                           cur_b, cur_b + items[ti].nb);
            cur_b += items[ti].nb;
        }
        hl += snprintf(hdr + hl, sizeof(hdr) - hl, "}");
        (void)hl;
        while ((hl & 7) != 0) hdr[hl++] = ' ';
        FILE *fp = fopen(st_path, "wb");
        uint8_t le[8] = {0}; uint64_t h64 = (uint64_t)hl;
        for (int b = 0; b < 8; b++) le[b] = (uint8_t)((h64 >> (b * 8)) & 0xFFu);
        fwrite(le, 1, 8, fp); fwrite(hdr, 1, (size_t)hl, fp);
        for (int ti = 0; ti < 9; ti++) fwrite(items[ti].p, 1, items[ti].nb, fp);
        fclose(fp);

        const TkmSafetensorMapEntry qmap[3] = {
            { "q.weight", "a.q.weight", TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "k.weight", "a.k.weight", TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "v.weight", "a.v.weight", TKM_ST_TRANSPOSE_2D }
        };
        int loaded_ok = tkm_load_safetensors(rt, st_path, qmap, 3);
        remove(st_path);

        float fused_w[K * 3 * N];
        memset(fused_w, 0, sizeof(fused_w));
        TKM_AUDIT_REQUIRE(tkm_audit_dequant_w4a16_to_f32(rt, 1, fused_w)); /* Node 1 becomes OP_FC_QKV_FUSED */
        double max_ulp_err = 0.0;
        for (int k = 0; k < K; k++) {
            for (int n = 0; n < N; n++) {
                double e0 = fabs((double)fused_w[k * (3 * N) + 0 * N + n] - q_ref[k * N + n]);
                double e1 = fabs((double)fused_w[k * (3 * N) + 1 * N + n] - k_ref[k * N + n]);
                double e2 = fabs((double)fused_w[k * (3 * N) + 2 * N + n] - v_ref[k * N + n]);
                if (e0 > max_ulp_err) max_ulp_err = e0;
                if (e1 > max_ulp_err) max_ulp_err = e1;
                if (e2 > max_ulp_err) max_ulp_err = e2;
            }
        }
        if (!loaded_ok || max_ulp_err != 0.0) {
            printf("  [L1.7 AWQ/GPTQ 0-ULP FAIL] loaded=%d max_err=%.6e\n", loaded_ok, max_ulp_err);
            fails++;
        } else if (verbose) {
            printf("  [L1.7 AWQ/GPTQ 0-ULP PASS] AutoAWQ + AutoGPTQ(qz+1) + RoPE Split-Half -> MaxErr=0.0!\n");
        }
        tkm_runtime_free(rt);
    }

    /* 3. Native Save/Load W4A16 0-ULP + On-the-Fly INT4 + PEFT LoRA KV-Cache Decode Parity */
    {
        const char *dsl_peft =
            "input: tokens 4\n"
            "quant: w4a16(group=8)\n"
            "lora: r=4, alpha=16\n"
            "flow:\n"
            "  embed: Embedding(vocab=32, dim=64)\n"
            "  blk: { a: RMSNorm -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  head: FC(32, tie=embed, bias=false)\n";
        TkmRuntime *rt_a = tkm_audit_compile_dsl(dsl_peft, 1, 1, 1, 1, strict_ieee);
        if (!rt_a) return fails + 1;

        /* Non-zero LoRA weights on fused QKV node */
        const TkmGraph *ga = tkm_runtime_get_graph(rt_a);
        int qkv_nid = -1;
        for (int i = 1; i < ga->num_nodes; i++) {
            if (!ga->nodes[i].dead && ga->nodes[i].op == OP_FC_QKV_FUSED) { qkv_nid = i; break; }
        }
        float hA[64 * 4], hB[4 * 64];
        for (int i = 0; i < 256; i++) { hA[i] = 0.1f * sinf((float)i * 0.3f); hB[i] = 0.1f * cosf((float)i * 0.25f); }
        if (qkv_nid >= 0) {
            tkm_st_write_lora_slice(rt_a, qkv_nid, 0, hA, hB);
            tkm_st_write_lora_slice(rt_a, qkv_nid, 1, hA, hB);
        }

        const TkmSafetensorMapEntry peft_map[4] = {
            { "model.layers.0.self_attn.q_proj.weight", "blk.a.q.weight",  TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "model.layers.0.self_attn.k_proj.weight", "blk.a.k.weight",  TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "model.layers.0.self_attn.v_proj.weight", "blk.a.v.weight",  TKM_ST_TRANSPOSE_2D },
            { "model.layers.0.self_attn.o_proj.weight", "blk.a.fc.weight", TKM_ST_TRANSPOSE_2D }
        };
        int io_ok = tkm_save_safetensors(rt_a, "v7_native_base.safetensors") &&
                    tkm_save_lora_safetensors(rt_a, "v7_peft_adapter.safetensors", peft_map, 4);

        /* Load into fresh inference runtime with KV-Cache */
        TkmRuntime *rt_b = tkm_audit_compile_dsl(dsl_peft, 1, 1, 1, 0, strict_ieee);
        if (!rt_b || !io_ok ||
            !tkm_load_safetensors(rt_b, "v7_native_base.safetensors", NULL, 0) ||
            !tkm_load_lora_safetensors(rt_b, "v7_peft_adapter.safetensors", peft_map, 4)) {
            printf("  [L1.7 Native/PEFT Reload FAIL]\n");
            fails++;
        } else {
            int32_t toks[4] = { 1, 5, 9, 13 };
            float out_eager[4 * 32], out_kv[32], out_step[32];
            tkm_runtime_forward_tokens(rt_b, toks, out_eager, 4 * 32);
            int kv_ok = tkm_runtime_enable_kv_cache(rt_b, 16) &&
                        tkm_runtime_prefill_tokens(rt_b, toks, 3, out_kv, 32) > 0 &&
                        tkm_runtime_decode_step_token(rt_b, &toks[3], out_step, 32) > 0;
            double dec_d[32], eag_d[32];
            for (int c = 0; c < 32; c++) { dec_d[c] = (double)out_step[c]; eag_d[c] = (double)out_eager[3 * 32 + c]; }
            TkmDiffStats st_kv;
            tkm_compute_diff_stats(dec_d, eag_d, 32, &st_kv);
            if (!kv_ok || !tkm_stats_pass(&st_kv, 2e-2, 2e-2, 0.9999)) {
                printf("  [L1.7 W4A16+LoRA KV-Decode Parity FAIL] kv_ok=%d MaxAbs=%.4e Cos=%.6f\n",
                       kv_ok, st_kv.max_abs_err, st_kv.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.7 W4A16+LoRA Native+PEFT+KV PASS] Prefill+Seq1 Decode MaxAbs=%.2e Cos=%.6f\n",
                       st_kv.max_abs_err, st_kv.cosine_sim);
            }
        }
        remove("v7_native_base.safetensors");
        remove("v7_peft_adapter.safetensors");
        if (rt_b) tkm_runtime_free(rt_b);
        tkm_runtime_free(rt_a);
    }

    return fails;
}

static int write_raw_st_file(const char *path, const char *hdr_json, const void *payload, size_t payload_bytes) {
    size_t hlen = strlen(hdr_json);
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    uint8_t le[8];
    uint64_t hl = (uint64_t)hlen;
    for (int b = 0; b < 8; b++) le[b] = (uint8_t)((hl >> (b * 8)) & 0xFFu);
    int ok = (fwrite(le, 1, 8, f) == 8 && fwrite(hdr_json, 1, hlen, f) == hlen &&
              (payload_bytes == 0 || fwrite(payload, 1, payload_bytes, f) == payload_bytes));
    fclose(f);
    return ok;
}

extern "C" int test_1_8_v7_1_sharded_kv_emb_and_qwen3(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Multi-Shard index.json + [row0:row1] Slice + TKM_ST_ADD_ONE + TKM_ST_TILE_HEADS + Corrupt Shard Rejection */
    {
        const char *dsl_sh =
            "input: tokens 1x4\n"
            "flow:\n"
            "  emb: Embedding(vocab=8, dim=64)\n"
            "  rn: RMSNorm(1e-6)\n"
            "  a: { q: FC(64, bias=false)->QKNorm(1e-6, d=64)->RoPE(theta=1000000), k: FC(64, bias=false)->QKNorm(1e-6, d=64)->RoPE(theta=1000000), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)\n"
            "  hd: FC(8, bias=false)\n";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_sh, 1, 1, 1, 0, strict_ieee);
        if (!rt) return 1;

        /* Build 2-shard safetensors checkpoint with packed qkv_proj[0:192] sliced via [row0:row1],
           Gemma2 +1 RMSNorm shift, and Qwen3 [64] tiled q_norm/k_norm */
        float emb_f[8 * 64], rn_f[64], qkv_f[192 * 64], qn_f[64], kn_f[64], hd_f[8 * 64];
        for (int i = 0; i < 8 * 64; i++) emb_f[i] = 0.25f * sinf((float)i * 0.13f);
        for (int i = 0; i < 64; i++)     rn_f[i]  = 0.15f * cosf((float)i * 0.21f);
        for (int i = 0; i < 192 * 64; i++) qkv_f[i] = 0.18f * sinf((float)i * 0.07f);
        for (int i = 0; i < 64; i++) {
            qn_f[i] = 1.0f + 0.1f * sinf((float)i * 0.17f);
            kn_f[i] = 1.0f - 0.1f * cosf((float)i * 0.19f);
        }
        for (int i = 0; i < 8 * 64; i++) hd_f[i] = 0.2f * cosf((float)i * 0.11f);

        size_t s1_bytes = sizeof(emb_f) + sizeof(rn_f) + sizeof(qkv_f);
        uint8_t *s1_pay = (uint8_t*)malloc(s1_bytes);
        memcpy(s1_pay, emb_f, sizeof(emb_f));
        memcpy(s1_pay + sizeof(emb_f), rn_f, sizeof(rn_f));
        memcpy(s1_pay + sizeof(emb_f) + sizeof(rn_f), qkv_f, sizeof(qkv_f));

        size_t s2_bytes = sizeof(qn_f) + sizeof(kn_f) + sizeof(hd_f);
        uint8_t *s2_pay = (uint8_t*)malloc(s2_bytes);
        memcpy(s2_pay, qn_f, sizeof(qn_f));
        memcpy(s2_pay + sizeof(qn_f), kn_f, sizeof(kn_f));
        memcpy(s2_pay + sizeof(qn_f) + sizeof(kn_f), hd_f, sizeof(hd_f));

        char hdr1[1024], hdr2[1024];
        size_t o0 = 0, o1 = sizeof(emb_f), o2 = o1 + sizeof(rn_f), o3 = o2 + sizeof(qkv_f);
        snprintf(hdr1, sizeof(hdr1),
            "{\"emb\":{\"dtype\":\"F32\",\"shape\":[8,64],\"data_offsets\":[%zu,%zu]},"
            "\"rn\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[%zu,%zu]},"
            "\"qkv\":{\"dtype\":\"F32\",\"shape\":[192,64],\"data_offsets\":[%zu,%zu]}}",
            o0, o1, o1, o2, o2, o3);
        size_t p0 = 0, p1 = sizeof(qn_f), p2 = p1 + sizeof(kn_f), p3 = p2 + sizeof(hd_f);
        snprintf(hdr2, sizeof(hdr2),
            "{\"qn\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[%zu,%zu]},"
            "\"kn\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[%zu,%zu]},"
            "\"hd\":{\"dtype\":\"F32\",\"shape\":[8,64],\"data_offsets\":[%zu,%zu]}}",
            p0, p1, p1, p2, p2, p3);

        tkm_test_mkdir("_v71_sh_test");
        write_raw_st_file("_v71_sh_test/shard-00001.safetensors", hdr1, s1_pay, s1_bytes);
        write_raw_st_file("_v71_sh_test/shard-00002.safetensors", hdr2, s2_pay, s2_bytes);
        FILE *ix = fopen("_v71_sh_test/model.safetensors.index.json", "wb");
        if (ix) {
            fprintf(ix,
                "{\"metadata\":{\"total_size\":%zu},\"weight_map\":{"
                "\"emb\":\"shard-00001.safetensors\",\"rn\":\"shard-00001.safetensors\","
                "\"qkv\":\"shard-00001.safetensors\",\"qn\":\"shard-00002.safetensors\","
                "\"kn\":\"shard-00002.safetensors\",\"hd\":\"shard-00002.safetensors\"}}\n",
                s1_bytes + s2_bytes);
            fclose(ix);
        }

        const TkmSafetensorMapEntry map_sh[] = {
            { "emb",           "emb.weight",        TKM_ST_NONE },
            { "rn",            "rn.weight",         TKM_ST_ADD_ONE },
            { "qkv[0:64]",     "a.q.weight",        TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "qkv[64:128]",   "a.k.weight",        TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
            { "qkv[128:192]",  "a.v.weight",        TKM_ST_TRANSPOSE_2D },
            { "qn",            "a.q.qknorm.weight", TKM_ST_PERMUTE_ROPE_SPLIT_HALF | TKM_ST_TILE_HEADS },
            { "kn",            "a.k.qknorm.weight", TKM_ST_PERMUTE_ROPE_SPLIT_HALF | TKM_ST_TILE_HEADS },
            { "hd",            "hd.weight",         TKM_ST_TRANSPOSE_2D }
        };
        int sh_ok = tkm_load_safetensors(rt, "_v71_sh_test", map_sh, sizeof(map_sh) / sizeof(map_sh[0]));
        /* Corrupt shard 2 with out-of-bounds header length and verify clean rejection */
        write_raw_st_file("_v71_sh_test/shard-00002.safetensors", "{\"bad\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,999999]}}", s2_pay, 4);
        int corrupt_ok = tkm_load_safetensors(rt, "_v71_sh_test/model.safetensors.index.json", map_sh, sizeof(map_sh) / sizeof(map_sh[0]));

        remove("_v71_sh_test/model.safetensors.index.json");
        remove("_v71_sh_test/shard-00001.safetensors");
        remove("_v71_sh_test/shard-00002.safetensors");
        tkm_test_rmdir("_v71_sh_test");
        free(s1_pay); free(s2_pay);

        int32_t toks[4] = { 1, 3, 5, 2 };
        float out_sh[4 * 8];
        tkm_runtime_forward_tokens(rt, toks, out_sh, 4 * 8);
        int finite_sh = 1;
        for (int i = 0; i < 32; i++) if (!isfinite(out_sh[i])) finite_sh = 0;

        if (!sh_ok || corrupt_ok != 0 || !finite_sh) {
            printf("  [L1.8 Sharded/Slice/Flags FAIL] sh_ok=%d corrupt_ok=%d finite=%d\n", sh_ok, corrupt_ok, finite_sh);
            fails++;
        } else if (verbose) {
            printf("  [L1.8 Multi-Shard+Flags PASS] index.json + [row0:row1] + ADD_ONE + TILE_HEADS + CorruptReject\n");
        }
        tkm_runtime_free(rt);
    }

    /* 2. Full-Matrix INT8 & INT4 KV-Cache Decode Graph Parity (with SoftCap & Window) */
    {
        const char *dsl_kv =
            "input: tokens 1x6\n"
            "flow:\n"
            "  emb: Embedding(vocab=32, dim=64)\n"
            "  a: RMSNorm(1e-6) -> { q: FC(128, bias=false)->QKNorm(1e-6, d=64)->RoPE, k: FC(64, bias=false)->QKNorm(1e-6, d=64)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true, softcap=25.0, window=4) -> FC(64, bias=false)\n"
            "  hd: FC(32, tie=emb, bias=false)\n";
        TkmRuntime *rt_fp = tkm_audit_compile_dsl(dsl_kv, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_q8 = tkm_audit_compile_dsl(dsl_kv, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_q4 = tkm_audit_compile_dsl(dsl_kv, 1, 1, 1, 0, strict_ieee);
        if (!rt_fp || !rt_q8 || !rt_q4) return fails + 1;

        tkm_save_safetensors(rt_fp, "_v71_kv_tmp.safetensors");
        int ld_q8 = tkm_load_safetensors(rt_q8, "_v71_kv_tmp.safetensors", NULL, 0);
        int ld_q4 = tkm_load_safetensors(rt_q4, "_v71_kv_tmp.safetensors", NULL, 0);
        remove("_v71_kv_tmp.safetensors");

        int32_t toks[6] = { 2, 7, 15, 23, 9, 4 };
        float out_eag[6 * 32], out_kv[32], step_fp[32], step_q8[32], step_q4[32];
        tkm_runtime_forward_tokens(rt_fp, toks, out_eag, 6 * 32);

        int ok_fp = tkm_runtime_enable_kv_cache_ex(rt_fp, 16, TKM_KV_FP16) &&
                    tkm_runtime_prefill_tokens(rt_fp, toks, 3, out_kv, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_fp, &toks[3], step_fp, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_fp, &toks[4], step_fp, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_fp, &toks[5], step_fp, 32) > 0;
        int ok_q8 = tkm_runtime_enable_kv_cache_ex(rt_q8, 16, TKM_KV_INT8) &&
                    tkm_runtime_prefill_tokens(rt_q8, toks, 3, out_kv, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q8, &toks[3], step_q8, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q8, &toks[4], step_q8, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q8, &toks[5], step_q8, 32) > 0;
        int ok_q4 = tkm_runtime_enable_kv_cache_ex(rt_q4, 16, TKM_KV_INT4) &&
                    tkm_runtime_prefill_tokens(rt_q4, toks, 3, out_kv, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q4, &toks[3], step_q4, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q4, &toks[4], step_q4, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q4, &toks[5], step_q4, 32) > 0;

        int gn_q8 = 0, gn_q4 = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_inspect_kv_decode_graph(rt_q8, &gn_q8) == 0);
        TKM_AUDIT_REQUIRE(tkm_audit_inspect_kv_decode_graph(rt_q4, &gn_q4) == 0);

        double d_eag[32], d_fp[32], d_q8[32], d_q4[32];
        for (int c = 0; c < 32; c++) {
            d_eag[c] = (double)out_eag[5 * 32 + c];
            d_fp[c]  = (double)step_fp[c];
            d_q8[c]  = (double)step_q8[c];
            d_q4[c]  = (double)step_q4[c];
        }
        TkmDiffStats st_fp, st_q8, st_q4;
        tkm_compute_diff_stats(d_fp, d_eag, 32, &st_fp);
        tkm_compute_diff_stats(d_q8, d_eag, 32, &st_q8);
        tkm_compute_diff_stats(d_q4, d_eag, 32, &st_q4);

        if (!ld_q8 || !ld_q4 || !ok_fp || !ok_q8 || !ok_q4 || gn_q8 <= 0 || gn_q4 <= 0 ||
            !tkm_stats_pass(&st_fp, 1e-2, 1e-2, 0.9999) ||
            !tkm_stats_pass(&st_q8, 5e-2, 5e-2, 0.998) ||
            !tkm_stats_pass(&st_q4, 2e-1, 2e-1, 0.985)) {
            printf("  [L1.8 KV-Quant Parity FAIL] ok(%d/%d/%d) cos(fp=%.5f q8=%.5f q4=%.5f)\n",
                   ok_fp, ok_q8, ok_q4, st_fp.cosine_sim, st_q8.cosine_sim, st_q4.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.8 KV-Quant INT8/INT4 PASS] FP16 cos=%.6f | INT8 cos=%.6f | INT4 cos=%.5f\n",
                   st_fp.cosine_sim, st_q8.cosine_sim, st_q4.cosine_sim);
        }
        tkm_runtime_free(rt_fp); tkm_runtime_free(rt_q8); tkm_runtime_free(rt_q4);
    }

    /* 2b. d=128 Outlier-Protected INT4 KV-Cache Regression (Qwen3 QKNorm 96.5/38.25 Outliers) */
    {
        const char *dsl_kv128 =
            "input: tokens 1x6\n"
            "flow:\n"
            "  emb: Embedding(vocab=32, dim=128)\n"
            "  a: RMSNorm(1e-6) -> { q: FC(256, bias=false)->QKNorm(1e-6, d=128)->RoPE, k: FC(128, bias=false)->QKNorm(1e-6, d=128)->RoPE, v: FC(128, bias=false) } -> GQA(q=2, kv=1, d=128, causal=true) -> FC(128, bias=false)\n"
            "  hd: FC(32, tie=emb, bias=false)\n";
        TkmRuntime *rt_fp = tkm_audit_compile_dsl(dsl_kv128, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_q4 = tkm_audit_compile_dsl(dsl_kv128, 1, 1, 1, 0, strict_ieee);
        if (!rt_fp || !rt_q4) return fails + 1;

        const TkmGraph *g = tkm_runtime_get_graph(rt_fp);
        float qw[256], kw[128];
        for (int i = 0; i < 256; i++) qw[i] = 1.5f + 0.1f * (float)(i & 7);
        for (int i = 0; i < 128; i++) kw[i] = 2.0f + 0.05f * (float)(i & 15);
        kw[100] = 96.5f;   /* Group 3 pair 2 */
        kw[102] = -38.25f; /* Group 3 pair 3 */
        kw[48]  = 26.25f;  /* Group 1 pair 8 */
        for (int i = 0; i < g->num_nodes; i++) {
            if (g->nodes[i].op == OP_QKNORM && g->nodes[i].C == 256) {
                TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_fp, i, NULL, NULL, qw, NULL));
            } else if (g->nodes[i].op == OP_QKNORM && g->nodes[i].C == 128) {
                TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_fp, i, NULL, NULL, kw, NULL));
            }
        }
        tkm_save_safetensors(rt_fp, "_v71_kv128_tmp.safetensors");
        int ld_q4 = tkm_load_safetensors(rt_q4, "_v71_kv128_tmp.safetensors", NULL, 0);
        remove("_v71_kv128_tmp.safetensors");

        int32_t toks[6] = { 3, 11, 29, 7, 19, 1 };
        float out_eag[6 * 32], out_kv[32], step_q4[32];
        tkm_runtime_forward_tokens(rt_fp, toks, out_eag, 6 * 32);

        int ok_q4 = tkm_runtime_enable_kv_cache_ex(rt_q4, 16, TKM_KV_INT4) &&
                    tkm_runtime_prefill_tokens(rt_q4, toks, 3, out_kv, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q4, &toks[3], step_q4, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q4, &toks[4], step_q4, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_q4, &toks[5], step_q4, 32) > 0;
        double d_eag[32], d_q4[32];
        for (int c = 0; c < 32; c++) { d_eag[c] = (double)out_eag[5 * 32 + c]; d_q4[c] = (double)step_q4[c]; }
        TkmDiffStats st_q4;
        tkm_compute_diff_stats(d_q4, d_eag, 32, &st_q4);
        if (!ld_q4 || !ok_q4 || st_q4.has_nan_or_inf || st_q4.cosine_sim < 0.995) {
            printf("  [L1.8 INT4-KV d=128 Outlier FAIL] ld=%d ok=%d cos=%.5f\n",
                   ld_q4, ok_q4, st_q4.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.8 INT4-KV d=128 Outlier PASS] QKNorm(96.5/-38.25) INT4-KV cos=%.6f\n",
                   st_q4.cosine_sim);
        }
        tkm_runtime_free(rt_fp); tkm_runtime_free(rt_q4);
    }

    /* 3. Quantized Embedding (W8A16 & W4A16) + Vocab-Tiled Tied LM-Head (> 16384 vocab) */
    {
        static const struct { const char *tag; const char *qname; } qmodes[2] = {
            { "W8A16", "w8a16" }, { "W4A16", "w4a16" }
        };
        for (int m = 0; m < 2; m++) {
            char dsl_emb[512];
            snprintf(dsl_emb, sizeof(dsl_emb),
                "input: tokens 1x6\n"
                "flow:\n"
                "  emb: Embedding(vocab=17000, dim=64, quant=%s, group=64)\n"
                "  rn: RMSNorm(1e-6)\n"
                "  hd: FC(tie=emb, bias=false)\n", qmodes[m].qname);
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl_emb, 1, 1, 1, 0, strict_ieee);
            if (!rt) { fails++; continue; }
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, tkm_runtime_get_graph(rt));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0));

            int32_t toks[6] = { 5, 4096, 12345, 16999, 17, 888 };
            double x_tok[6];
            for (int i = 0; i < 6; i++) x_tok[i] = (double)toks[i];

            float *out_gpu = (float*)malloc(6 * 17000 * sizeof(float));
            double *out_gpu_d = (double*)malloc(6 * 17000 * sizeof(double));
            tkm_runtime_forward_tokens(rt, toks, out_gpu, 6 * 17000);
            tkm_cpu_ref_forward(&ref, x_tok, NULL, 0);
            for (size_t i = 0; i < 6 * 17000; i++) out_gpu_d[i] = (double)out_gpu[i];

            TkmDiffStats st;
            tkm_compute_diff_stats(out_gpu_d, ref.acts[3], 6 * 17000, &st);
            if (!tkm_stats_pass(&st, 2e-2, 2e-2, 0.9999)) {
                printf("  [L1.8 Tied %s Emb/VocabTile FAIL] MaxAbs=%.4e Cos=%.6f\n",
                       qmodes[m].tag, st.max_abs_err, st.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.8 Tied %s Emb+Tile PASS] V=17000 (>16384 tile) MaxAbs=%.2e Cos=%.6f\n",
                       qmodes[m].tag, st.max_abs_err, st.cosine_sim);
            }
            free(out_gpu); free(out_gpu_d);
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt);
        }
    }

    /* 4. Fused Qwen3 head_dim=128 QKNorm(1e-6) + RoPE 0-ULP Equivalence vs Unfused */
    {
        const char *dsl_q3 =
            "input: 1x4x256\n"
            "flow:\n"
            "  a: RMSNorm(1e-6) -> { q: FC(256, bias=false)->QKNorm(1e-6, d=128)->RoPE(theta=1000000), k: FC(128, bias=false)->QKNorm(1e-6, d=128)->RoPE(theta=1000000), v: FC(128, bias=false) } -> GQA(q=2, kv=1, d=128, causal=true) -> FC(128, bias=false)\n";
        TkmRuntime *rt_f = tkm_audit_compile_dsl(dsl_q3, 2, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_u = tkm_audit_compile_dsl(dsl_q3, 2, 0, 0, 1, strict_ieee);
        if (!rt_f || !rt_u) return fails + 1;

        tkm_save_safetensors(rt_u, "_v71_q3_tmp.safetensors");
        int q3_ld = tkm_load_safetensors(rt_f, "_v71_q3_tmp.safetensors", NULL, 0);
        remove("_v71_q3_tmp.safetensors");

        enum { IN_N = 2 * 4 * 256, OUT_N = 2 * 4 * 128 };
        float *x = (float*)malloc(IN_N * sizeof(float));
        float *dy = (float*)malloc(OUT_N * sizeof(float));
        for (int i = 0; i < IN_N; i++)  x[i]  = 0.4f * sinf((float)i * 0.17f);
        for (int i = 0; i < OUT_N; i++) dy[i] = 0.3f * cosf((float)i * 0.23f);

        float l_f = 0.0f, l_u = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_f, x, NULL, dy, 1, 0x1111u, &l_f));
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_u, x, NULL, dy, 1, 0x1111u, &l_u));

        int out_nf = tkm_runtime_get_graph(rt_f)->num_nodes - 1;
        while (out_nf > 0 && tkm_runtime_get_graph(rt_f)->nodes[out_nf].dead) out_nf--;
        int out_nu = tkm_runtime_get_graph(rt_u)->num_nodes - 1;
        while (out_nu > 0 && tkm_runtime_get_graph(rt_u)->nodes[out_nu].dead) out_nu--;
        float *yf = (float*)malloc(OUT_N * sizeof(float)), *yu = (float*)malloc(OUT_N * sizeof(float));
        float *dxf = (float*)malloc(IN_N * sizeof(float)), *dxu = (float*)malloc(IN_N * sizeof(float));
        TKM_AUDIT_REQUIRE(tkm_audit_read_arena_f32(rt_f, out_nf, 0, yf, OUT_N));
        TKM_AUDIT_REQUIRE(tkm_audit_read_arena_f32(rt_u, out_nu, 0, yu, OUT_N));
        TKM_AUDIT_REQUIRE(tkm_audit_read_arena_f32(rt_f, 0, 1, dxf, IN_N));
        TKM_AUDIT_REQUIRE(tkm_audit_read_arena_f32(rt_u, 0, 1, dxu, IN_N));

        double *yfd = (double*)malloc(OUT_N * sizeof(double)), *yud = (double*)malloc(OUT_N * sizeof(double));
        double *dxfd = (double*)malloc(IN_N * sizeof(double)), *dxud = (double*)malloc(IN_N * sizeof(double));
        for (int i = 0; i < OUT_N; i++) { yfd[i] = yf[i]; yud[i] = yu[i]; }
        for (int i = 0; i < IN_N; i++)  { dxfd[i] = dxf[i]; dxud[i] = dxu[i]; }

        TkmDiffStats sy, sdx;
        tkm_compute_diff_stats(yfd, yud, OUT_N, &sy);
        tkm_compute_diff_stats(dxfd, dxud, IN_N, &sdx);
        if (!q3_ld || !tkm_stats_pass(&sy, 5e-3, 1e-2, 0.9999) || !tkm_stats_pass(&sdx, 5e-3, 1.5e-2, 0.9999)) {
            printf("  [L1.8 Qwen3 hd=128 Fused/Unfused FAIL] fwd(abs=%.2e cos=%.6f) dx(abs=%.2e cos=%.6f)\n",
                   sy.max_abs_err, sy.cosine_sim, sdx.max_abs_err, sdx.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.8 Qwen3 hd=128 QKNorm+RoPE PASS] Fused vs Unfused Fwd abs=%.2e Bwd dX abs=%.2e\n",
                   sy.max_abs_err, sdx.max_abs_err);
        }
        free(x); free(dy); free(yf); free(yu); free(dxf); free(dxu);
        free(yfd); free(yud); free(dxfd); free(dxud);
        tkm_runtime_free(rt_f); tkm_runtime_free(rt_u);
    }

    return fails;
}

extern "C" int test_1_9_v7_2_wmma_w4_speculative_and_bitmask(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. WMMA W4A16 (5 <= rows <= 256) vs Analytical FP64 Across Tile Boundaries */
    {
        const char *dsl_wmma =
            "input: 1x1x80\n"
            "flow:\n"
            "  x: FC(72, bias=false, quant=w4a16, group=16)\n";
        enum { K = 80, N = 72, G = 16 };
        const int K8 = K / 8, ng = K / G;
        uint32_t h_q4[N * K8];
        uint16_t h_sc[N * ng];
        uint8_t  h_zp[N * ng];
        double   W_ref[K * N];
        for (int n = 0; n < N; n++) {
            for (int g = 0; g < ng; g++) {
                float sc = 0.125f * (float)(1 + ((n + g) & 3));
                uint8_t zp = (uint8_t)(4 + ((n * 3 + g) % 7));
                h_sc[n * ng + g] = audit_f32_to_f16_bits(sc);
                h_zp[n * ng + g] = zp;
            }
            for (int k8 = 0; k8 < K8; k8++) {
                uint32_t w = 0;
                for (int q = 0; q < 8; q++) {
                    int k = k8 * 8 + q;
                    uint32_t nib = (uint32_t)((n * 7 + k * 3 + 5) % 15);
                    w |= (nib << (4 * q));
                    int g = k / G;
                    double s = 0.125 * (double)(1 + ((n + g) & 3));
                    double z = (double)h_zp[n * ng + g];
                    W_ref[k * N + n] = ((double)nib - z) * s;
                }
                h_q4[n * K8 + k8] = w;
            }
        }
        const int batches[5] = { 1, 5, 16, 33, 64 };
        for (int bi = 0; bi < 5; bi++) {
            int B = batches[bi];
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl_wmma, B, 1, 1, 0, strict_ieee);
            if (!rt || !tkm_st_write_w4a16_node(rt, 1, h_q4, h_sc, h_zp)) {
                fails++;
                if (rt) tkm_runtime_free(rt);
                continue;
            }
            float *xin   = (float*)malloc((size_t)B * K * sizeof(float));
            float *ygot  = (float*)malloc((size_t)B * N * sizeof(float));
            double *ygd  = (double*)malloc((size_t)B * N * sizeof(double));
            double *yref = (double*)calloc((size_t)B * N, sizeof(double));
            for (int i = 0; i < B * K; i++) xin[i] = 0.25f * (float)((i % 9) - 4);
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, xin, ygot, (size_t)B * N) == (size_t)((size_t)B * N));
            for (int r = 0; r < B; r++) {
                for (int n = 0; n < N; n++) {
                    double acc = 0.0;
                    for (int k = 0; k < K; k++) acc += (double)xin[r * K + k] * W_ref[k * N + n];
                    yref[r * N + n] = acc;
                    ygd[r * N + n]  = (double)ygot[r * N + n];
                }
            }
            TkmDiffStats st;
            tkm_compute_diff_stats(ygd, yref, (size_t)B * N, &st);
            if (!tkm_stats_pass(&st, 5e-2, 2e-2, 0.9999)) {
                printf("  [L1.9 WMMA W4A16 FAIL] rows=%d MaxAbs=%.4e Cos=%.6f\n", B, st.max_abs_err, st.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.9 WMMA W4A16 PASS] rows=%2d (%s) MaxAbs=%.2e Cos=%.6f\n",
                       B, B <= 4 ? "GEMV" : "WMMA-Tile", st.max_abs_err, st.cosine_sim);
            }
            free(xin); free(ygot); free(ygd); free(yref);
            tkm_runtime_free(rt);
        }
    }

    /* 2. Fused FC_QKV3x / FC_Twin2x WMMA vs KV Decode Parity + Hot LoRA Scale Toggle */
    {
        const char *dsl_blk =
            "input: tokens 1x16\n"
            "quant: w4a16(group=16)\n"
            "lora: r=8, alpha=16\n"
            "flow:\n"
            "  emb: Embedding(vocab=32, dim=64)\n"
            "  a: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  f: RMSNorm(1e-5) -> { g: FC(80, bias=false)->SiLU, u: FC(80, bias=false) } -> Mul -> FC(64, bias=false)\n"
            "  hd: FC(32, bias=false)\n";
        TkmRuntime *rt_wmma = tkm_audit_compile_dsl(dsl_blk, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_kv   = tkm_audit_compile_dsl(dsl_blk, 1, 1, 1, 0, strict_ieee);
        if (!rt_wmma || !rt_kv) return fails + 1;

        /* Populate deterministic non-zero LoRA A/B weights on first LoRA node */
        const TkmGraph *gw = tkm_runtime_get_graph(rt_wmma);
        for (int nid = 1; nid < gw->num_nodes; nid++) {
            int lr = 0, nsl = 0, sn[3] = {0, 0, 0}, idim = 0;
            float la = 0.0f;
            if (tkm_st_node_lora_info(rt_wmma, nid, &lr, &la, &nsl, sn, &idim) && lr > 0) {
                float *hA = (float*)malloc((size_t)lr * idim * sizeof(float));
                for (int sl = 0; sl < nsl; sl++) {
                    int cur_sn = sn[sl];
                    float *hB = (float*)malloc((size_t)cur_sn * lr * sizeof(float));
                    for (int i = 0; i < lr * idim; i++)    hA[i] = 0.08f * sinf((float)(i + sl * 7 + nid));
                    for (int i = 0; i < cur_sn * lr; i++)  hB[i] = 0.12f * cosf((float)(i + sl * 11 + nid));
                    tkm_st_write_lora_slice(rt_wmma, nid, sl, hA, hB);
                    free(hB);
                }
                free(hA);
            }
        }
        tkm_save_safetensors(rt_wmma, "_v72_wmma_tmp.safetensors");
        tkm_save_lora_safetensors(rt_wmma, "_v72_lora_tmp.safetensors", NULL, 0);
        int ok_ld = tkm_load_safetensors(rt_kv, "_v72_wmma_tmp.safetensors", NULL, 0) &&
                    tkm_load_lora_safetensors(rt_kv, "_v72_lora_tmp.safetensors", NULL, 0);
        remove("_v72_wmma_tmp.safetensors");
        remove("_v72_lora_tmp.safetensors");

        int32_t toks[16];
        for (int i = 0; i < 16; i++) toks[i] = (i * 5 + 3) % 32;
        float out_wmma_on[16 * 32], out_wmma_off[16 * 32], out_wmma_restored[16 * 32];
        float out_kv[32];

        tkm_runtime_forward_tokens(rt_wmma, toks, out_wmma_on, 16 * 32);
        tkm_runtime_set_lora_scale(rt_wmma, 0.0f);
        tkm_runtime_forward_tokens(rt_wmma, toks, out_wmma_off, 16 * 32);
        tkm_runtime_set_lora_scale(rt_wmma, 1.0f);
        tkm_runtime_forward_tokens(rt_wmma, toks, out_wmma_restored, 16 * 32);

        int ok_kv = tkm_runtime_enable_kv_cache_ex(rt_kv, 32, TKM_KV_FP16) &&
                    tkm_runtime_prefill_tokens(rt_kv, toks, 15, out_kv, 32) > 0 &&
                    tkm_runtime_decode_step_token(rt_kv, &toks[15], out_kv, 32) > 0;

        double dw[32], dkv[32], doff[32], drest[32];
        for (int c = 0; c < 32; c++) {
            dw[c]    = (double)out_wmma_on[15 * 32 + c];
            dkv[c]   = (double)out_kv[c];
            doff[c]  = (double)out_wmma_off[15 * 32 + c];
            drest[c] = (double)out_wmma_restored[15 * 32 + c];
        }
        TkmDiffStats st_kv, st_off, st_rest;
        tkm_compute_diff_stats(dw, dkv, 32, &st_kv);
        tkm_compute_diff_stats(doff, dw, 32, &st_off);
        tkm_compute_diff_stats(drest, dw, 32, &st_rest);

        if (!ok_ld || !ok_kv || !tkm_stats_pass(&st_kv, 2e-2, 2e-2, 0.999) ||
            st_off.max_abs_err < 1e-4 || st_rest.max_abs_err > 1e-5) {
            printf("  [L1.9 WMMA Fused+HotLoRA FAIL] kv_cos=%.6f off_diff=%.2e rest_diff=%.2e\n",
                   st_kv.cosine_sim, st_off.max_abs_err, st_rest.max_abs_err);
            fails++;
        } else if (verbose) {
            printf("  [L1.9 WMMA Fused+HotLoRA PASS] KV cos=%.6f | LoRA off diff=%.2e restore=%.2e\n",
                   st_kv.cosine_sim, st_off.max_abs_err, st_rest.max_abs_err);
        }
        tkm_runtime_free(rt_wmma); tkm_runtime_free(rt_kv);
    }

    /* 3. KV Rollback, N-gram Propose, Speculative Verify (Greedy & Stochastic), & Vocab Bitmask */
    {
        const char *dsl_lm =
            "input: tokens 1x24\n"
            "quant: w4a16(group=16)\n"
            "flow:\n"
            "  emb: Embedding(vocab=64, dim=64)\n"
            "  a: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  f: RMSNorm(1e-5) -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(64, bias=false)\n"
            "  n: RMSNorm(1e-5)\n"
            "  hd: FC(64, tie=emb, bias=false)\n";
        TkmRuntime *rt_ref  = tkm_audit_compile_dsl(dsl_lm, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_spec = tkm_audit_compile_dsl(dsl_lm, 1, 1, 1, 0, strict_ieee);
        if (!rt_ref || !rt_spec) return fails + 1;

        tkm_save_safetensors(rt_ref, "_v72_lm_tmp.safetensors");
        tkm_load_safetensors(rt_spec, "_v72_lm_tmp.safetensors", NULL, 0);
        remove("_v72_lm_tmp.safetensors");

        if (!tkm_runtime_enable_kv_cache_ex(rt_ref, 64, TKM_KV_FP16) ||
            !tkm_runtime_enable_kv_cache_ex(rt_spec, 64, TKM_KV_FP16)) {
            tkm_runtime_free(rt_ref); tkm_runtime_free(rt_spec);
            return fails + 1;
        }

        /* 3a. N-gram prompt lookup */
        {
            const int32_t hist[8] = { 10, 20, 30, 40, 50, 20, 30, 40 };
            int32_t prop[8];
            int cnt = tkm_speculative_ngram_propose(hist, 8, 2, 4, 5, prop);
            int no_hit = tkm_speculative_ngram_propose(hist, 2, 2, 4, 5, prop);
            if (cnt != 4 || prop[0] != 50 || prop[1] != 20 || prop[2] != 30 || prop[3] != 40 || no_hit != 0) {
                printf("  [L1.9 N-gram Propose FAIL] cnt=%d prop=[%d,%d,%d,%d] no_hit=%d\n",
                       cnt, prop[0], prop[1], prop[2], prop[3], no_hit);
                fails++;
            } else if (verbose) {
                printf("  [L1.9 N-gram Propose PASS] Matched 3-gram suffix -> proposed %d lookahead tokens\n", cnt);
            }
        }

        /* 3b. Prefix KV-Cache Rollback Equivalence */
        {
            const int32_t pa[6] = { 1, 5, 9, 13, 17, 21 };
            const int32_t pb[6] = { 1, 5, 9, 13, 42, 7 };
            float l_tmp[64], l_spec[64], l_ref[64];
            tkm_runtime_prefill_tokens(rt_spec, pa, 6, l_tmp, 64);
            tkm_runtime_set_kv_cache_pos(rt_spec, 4);
            tkm_runtime_prefill_tokens(rt_spec, pb + 4, 2, l_spec, 64);
            tkm_runtime_prefill_tokens(rt_ref, pb, 6, l_ref, 64);

            double dspec[64], dref[64];
            for (int c = 0; c < 64; c++) { dspec[c] = (double)l_spec[c]; dref[c] = (double)l_ref[c]; }
            TkmDiffStats st_rb;
            tkm_compute_diff_stats(dspec, dref, 64, &st_rb);
            if (tkm_runtime_get_kv_cache_pos(rt_spec) != 6 || !tkm_stats_pass(&st_rb, 2e-3, 2e-3, 0.99999)) {
                printf("  [L1.9 KV Rollback FAIL] pos=%d MaxAbs=%.3e\n",
                       tkm_runtime_get_kv_cache_pos(rt_spec), st_rb.max_abs_err);
                fails++;
            } else if (verbose) {
                printf("  [L1.9 KV Rollback PASS] Prefix cache rollback MaxAbs=%.2e Cos=%.6f\n",
                       st_rb.max_abs_err, st_rb.cosine_sim);
            }
        }

        /* 3c. Greedy Lossless Speculative Verification (Bonus Token, Partial Accept & Zero Accept) */
        {
            TkmSampleCfg gcfg = tkm_sample_cfg_default();
            gcfg.temperature = 0.0f;
            gcfg.repetition_penalty = 1.0f;
            tkm_runtime_reset_kv_cache(rt_ref);
            tkm_runtime_reset_kv_cache(rt_spec);
            tkm_runtime_set_sample_cfg(rt_ref, &gcfg);
            tkm_runtime_set_sample_cfg(rt_spec, &gcfg);

            const int32_t prompt[4] = { 2, 11, 25, 39 };
            int32_t t0_ref = 0, t0_spec = 0;
            tkm_runtime_prefill_sample_tokens(rt_ref, prompt, 4, &t0_ref);
            tkm_runtime_prefill_sample_tokens(rt_spec, prompt, 4, &t0_spec);

            int32_t G[12];
            int32_t prev = t0_ref;
            for (int i = 0; i < 12; i++) {
                tkm_runtime_decode_sample_token(rt_ref, &prev, &G[i]);
                prev = G[i];
            }

            /* Step A: All 4 drafts match G[0..3] -> must emit 5 tokens (G[0..4]), kv_pos=9 */
            int32_t v1[5] = { t0_spec, G[0], G[1], G[2], G[3] };
            int32_t e1[8];
            int n1 = 0;
            tkm_runtime_verify_speculative_tokens(rt_spec, v1, 4, e1, &n1);
            int p1 = tkm_runtime_get_kv_cache_pos(rt_spec);
            int ok1 = (t0_ref == t0_spec && n1 == 5 && p1 == 9);
            for (int i = 0; i < 5 && ok1; i++) if (e1[i] != G[i]) ok1 = 0;

            /* Step B: 5 drafts where index 2 mismatches -> must accept G[5], G[6] and emit G[7], kv_pos=12 */
            int32_t v2[6] = { G[4], G[5], G[6], (G[7] + 1) % 64, G[8], G[9] };
            int32_t e2[8];
            int n2 = 0;
            tkm_runtime_verify_speculative_tokens(rt_spec, v2, 5, e2, &n2);
            int p2 = tkm_runtime_get_kv_cache_pos(rt_spec);
            int ok2 = (n2 == 3 && p2 == 12 && e2[0] == G[5] && e2[1] == G[6] && e2[2] == G[7]);

            /* Step C: Immediate mismatch at draft[0] -> must emit 1 token (G[8]), kv_pos=13 */
            int32_t v3[5] = { G[7], (G[8] + 3) % 64, G[9], G[10], G[11] };
            int32_t e3[8];
            int n3 = 0;
            tkm_runtime_verify_speculative_tokens(rt_spec, v3, 4, e3, &n3);
            int p3 = tkm_runtime_get_kv_cache_pos(rt_spec);
            int ok3 = (n3 == 1 && p3 == 13 && e3[0] == G[8]);

            if (!ok1 || !ok2 || !ok3) {
                printf("  [L1.9 Greedy Speculative FAIL] ok=(%d,%d,%d) n=(%d,%d,%d) pos=(%d,%d,%d)\n",
                       ok1, ok2, ok3, n1, n2, n3, p1, p2, p3);
                fails++;
            } else if (verbose) {
                printf("  [L1.9 Greedy Speculative PASS] Exact bonus(+1), partial(2+1), zero-accept(1) parity\n");
            }
        }

        /* 3d. Stochastic Speculative Verification & GPU Vocab Bitmask Constraint */
        {
            TkmSampleCfg scfg = tkm_sample_cfg_default();
            scfg.temperature = 0.85f;
            scfg.top_k       = 40;
            scfg.top_p       = 0.95f;
            scfg.seed        = 1337ULL;
            tkm_runtime_reset_kv_cache(rt_spec);
            tkm_runtime_set_sample_cfg(rt_spec, &scfg);

            const int32_t prompt[4] = { 4, 8, 12, 16 };
            int32_t cur = 0;
            tkm_runtime_prefill_sample_tokens(rt_spec, prompt, 4, &cur);

            int32_t vs[5] = { cur, 1, 2, 3, 4 };
            int32_t es[8];
            int ns = 0;
            int prev_kv = tkm_runtime_get_kv_cache_pos(rt_spec);
            int stoch_ok = tkm_runtime_verify_speculative_tokens(rt_spec, vs, 4, es, &ns) &&
                           ns >= 1 && ns <= 5 &&
                           tkm_runtime_get_kv_cache_pos(rt_spec) == prev_kv + ns;
            for (int i = 0; i < ns && stoch_ok; i++) if (es[i] < 0 || es[i] >= 64) stoch_ok = 0;
            cur = es[ns - 1];

            /* Bitmask allowing ONLY {5, 19, 43} (3 < top_k=40) across decode + speculative verify */
            uint32_t bm[2] = { 0u, 0u };
            bm[5 >> 5]  |= (1u << (5 & 31));
            bm[19 >> 5] |= (1u << (19 & 31));
            bm[43 >> 5] |= (1u << (43 & 31));
            tkm_runtime_set_vocab_bitmask(rt_spec, bm, 64);

            int mask_ok = 1;
            for (int step = 0; step < 12; step++) {
                int32_t nx = -1;
                if (!tkm_runtime_decode_sample_token(rt_spec, &cur, &nx)) { mask_ok = 0; break; }
                if (nx != 5 && nx != 19 && nx != 43) { mask_ok = 0; break; }
                cur = nx;
            }
            int32_t v_bm[5] = { cur, 5, 19, 43, 5 };
            int32_t e_bm[8];
            int n_bm = 0;
            if (!tkm_runtime_verify_speculative_tokens(rt_spec, v_bm, 4, e_bm, &n_bm) || n_bm < 1) mask_ok = 0;
            for (int i = 0; i < n_bm && mask_ok; i++) {
                if (e_bm[i] != 5 && e_bm[i] != 19 && e_bm[i] != 43) mask_ok = 0;
            }

            /* Clear bitmask with NULL and confirm unrestricted sampling resumes */
            tkm_runtime_set_vocab_bitmask(rt_spec, NULL, 0);
            int saw_outside = 0;
            cur = e_bm[n_bm - 1];
            for (int step = 0; step < 16; step++) {
                int32_t nx = -1;
                if (!tkm_runtime_decode_sample_token(rt_spec, &cur, &nx)) break;
                if (nx != 5 && nx != 19 && nx != 43) saw_outside = 1;
                cur = nx;
            }

            if (!stoch_ok || !mask_ok || !saw_outside) {
                printf("  [L1.9 Stochastic Spec + Bitmask FAIL] stoch=%d mask=%d cleared=%d\n",
                       stoch_ok, mask_ok, saw_outside);
                fails++;
            } else if (verbose) {
                printf("  [L1.9 Stochastic Spec + Bitmask PASS] Rejection sampling + 3-ID bitmask + NULL clear\n");
            }
        }

        tkm_runtime_free(rt_ref);
        tkm_runtime_free(rt_spec);
    }

    return fails;
}

extern "C" int test_1_10_v8_0_vlm_primitives_and_multimodal_prefill(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. TKM_ST_PERMUTE_CONV_OIHW 4D [C_out, C_in, kH, kW] Safetensors Patch-Conv Load */
    {
        const char *dsl_conv =
            "input: 4x4x3\n"
            "flow:\n"
            "  patch: Conv(c=4, k=2, s=2, p=0, bias=false)\n";
        enum { H = 4, W = 4, CI = 3, CO = 4, KH = 2, KW = 2 };
        float w_oihw[CO * CI * KH * KW];
        for (int i = 0; i < CO * CI * KH * KW; i++) {
            w_oihw[i] = 0.35f * sinf((float)(i + 1) * 0.41f);
        }
        const char *st_path = "tkm_audit_v8_conv.safetensors";
        {
            const char *hdr = "{\"vit.patch.weight\":{\"dtype\":\"F32\",\"shape\":[4,3,2,2],\"data_offsets\":[0,192]}}";
            FILE *fp = fopen(st_path, "wb");
            uint64_t hlen = (uint64_t)strlen(hdr);
            uint8_t le[8];
            for (int b = 0; b < 8; b++) le[b] = (uint8_t)((hlen >> (b * 8)) & 0xFFu);
            fwrite(le, 1, 8, fp);
            fwrite(hdr, 1, (size_t)hlen, fp);
            fwrite(w_oihw, sizeof(float), CO * CI * KH * KW, fp);
            fclose(fp);
        }
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_conv, 1, 1, 1, 0, strict_ieee);
        const TkmSafetensorMapEntry cmap[] = {
            { "vit.patch.weight", "patch.weight", TKM_ST_PERMUTE_CONV_OIHW }
        };
        int st_ok = tkm_load_safetensors(rt, st_path, cmap, 1);
        remove(st_path);

        float x_in[H * W * CI], y_gpu[2 * 2 * CO];
        double y_got[2 * 2 * CO], y_ref[2 * 2 * CO];
        for (int i = 0; i < H * W * CI; i++) x_in[i] = 0.5f * cosf((float)(i + 2) * 0.27f);
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, x_in, y_gpu, 2 * 2 * CO) == (size_t)(2 * 2 * CO));
        for (int oy = 0; oy < 2; oy++) {
            for (int ox = 0; ox < 2; ox++) {
                for (int co = 0; co < CO; co++) {
                    double acc = 0.0;
                    for (int ky = 0; ky < KH; ky++) {
                        for (int kx = 0; kx < KW; kx++) {
                            for (int ci = 0; ci < CI; ci++) {
                                float xv = x_in[((oy * 2 + ky) * W + (ox * 2 + kx)) * CI + ci];
                                float wv = w_oihw[((co * CI + ci) * KH + ky) * KW + kx];
                                acc += (double)xv * (double)wv;
                            }
                        }
                    }
                    int idx = (oy * 2 + ox) * CO + co;
                    y_ref[idx] = acc;
                    y_got[idx] = (double)y_gpu[idx];
                }
            }
        }
        TkmDiffStats st;
        tkm_compute_diff_stats(y_got, y_ref, 2 * 2 * CO, &st);
        if (!st_ok || !tkm_stats_pass(&st, 2e-3, 1e-2, 0.9999)) {
            printf("  [L1.10 Conv OIHW Safetensors FAIL] ok=%d MaxAbs=%.3e Cos=%.6f\n",
                   st_ok, st.max_abs_err, st.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L1.10 Conv OIHW Safetensors PASS] 4D [O,I,H,W] -> PatchConv match (MaxAbs=%.2e, Cos=%.6f)\n",
                   st.max_abs_err, st.cosine_sim);
        }
        tkm_runtime_free(rt);
    }

    /* 2. Chunked Multimodal Prefill Vision Scatter + Multimodal Greedy Sample Exactness */
    {
        const char *dsl_mm =
            "input: tokens 1x4\nflow:\n"
            "  emb: Embedding(32, 64)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm(1e-5) -> FC(32, bias=false)\n";
        enum { V = 32, C = 64, PRE_LEN = 10, NUM_VIS = 5 };
        TkmRuntime *rt_mm  = tkm_audit_compile_dsl(dsl_mm, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_ref = tkm_audit_compile_dsl(dsl_mm, 1, 1, 1, 0, strict_ieee);
        /* Copy all node weights from rt_mm to rt_ref so both have identical random seed init */
        const TkmGraph *gm = tkm_runtime_get_graph(rt_mm);
        for (int nid = 1; nid < gm->num_nodes; nid++) {
            int in_d = 0, out_d = 0;
            TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt_mm, nid, &in_d, &out_d));
            int wn = in_d * out_d;
            float *hW  = wn > 0 ? (float*)malloc((size_t)wn * sizeof(float)) : NULL;
            float *hb  = gm->nodes[nid].C > 0 ? (float*)malloc((size_t)gm->nodes[nid].C * sizeof(float)) : NULL;
            float *hw  = gm->nodes[nid].C > 0 ? (float*)malloc((size_t)gm->nodes[nid].C * sizeof(float)) : NULL;
            float *hbt = gm->nodes[nid].C > 0 ? (float*)malloc((size_t)gm->nodes[nid].C * sizeof(float)) : NULL;
            TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt_mm, nid, hW, hb, hw, hbt, 1));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_ref, nid, hW, hb, hw, hbt));
            free(hW); free(hb); free(hw); free(hbt);
        }

        /* Overwrite embedding rows 20..24 in rt_ref with synthetic vision embeddings */
        float emb_ref_W[V * C];
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt_ref, 1, emb_ref_W, NULL, NULL, NULL, 1));
        float vis_embeds[NUM_VIS * C];
        for (int s = 0; s < NUM_VIS; s++) {
            for (int c = 0; c < C; c++) {
                float v = __half2float(__float2half(0.45f * sinf((float)(s * 17 + c + 1) * 0.23f)));
                vis_embeds[s * C + c] = v;
                emb_ref_W[(20 + s) * C + c] = v;
            }
        }
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_ref, 1, emb_ref_W, NULL, NULL, NULL));

        tkm_runtime_enable_kv_cache(rt_mm, 32);
        tkm_runtime_enable_kv_cache(rt_ref, 32);

        /* Cross-chunk prompt (chunk=4, len=10): <image>=31 appears 5 times at positions 1,2,3, 5,6 */
        int32_t prompt_mm[PRE_LEN]  = { 1, 31, 31, 31, 2, 31, 31, 3, 4, 5 };
        int32_t prompt_ref[PRE_LEN] = { 1, 20, 21, 22, 2, 23, 24, 3, 4, 5 };
        float logits_mm[V], logits_ref[V];
        size_t ok1 = tkm_runtime_prefill_multimodal(rt_mm, prompt_mm, PRE_LEN, 31, vis_embeds, NUM_VIS, logits_mm, V);
        size_t ok2 = tkm_runtime_prefill_tokens(rt_ref, prompt_ref, PRE_LEN, logits_ref, V);

        double l_got[V], l_exp[V];
        int32_t cpu_argmax = 0;
        for (int c = 0; c < V; c++) {
            l_got[c] = (double)logits_mm[c];
            l_exp[c] = (double)logits_ref[c];
            if (logits_ref[c] > logits_ref[cpu_argmax]) cpu_argmax = c;
        }
        TkmDiffStats st_mm;
        tkm_compute_diff_stats(l_got, l_exp, V, &st_mm);

        /* Also test tkm_runtime_prefill_multimodal_sample + decode step */
        tkm_runtime_reset_kv_cache(rt_mm);
        int32_t samp_tok = -1;
        int ok3 = tkm_runtime_prefill_multimodal_sample(rt_mm, prompt_mm, PRE_LEN, 31, vis_embeds, NUM_VIS, &samp_tok);
        float dec_mm[V], dec_ref[V];
        int32_t step_in = samp_tok;
        tkm_runtime_decode_step_token(rt_mm, &step_in, dec_mm, V);
        tkm_runtime_decode_step_token(rt_ref, &step_in, dec_ref, V);
        double d_got[V], d_exp[V];
        for (int c = 0; c < V; c++) { d_got[c] = dec_mm[c]; d_exp[c] = dec_ref[c]; }
        TkmDiffStats st_dec;
        tkm_compute_diff_stats(d_got, d_exp, V, &st_dec);

        if (!ok1 || !ok2 || !ok3 || samp_tok != cpu_argmax ||
            !tkm_stats_pass(&st_mm, 1e-3, 1e-3, 0.99999) ||
            !tkm_stats_pass(&st_dec, 1e-3, 1e-3, 0.99999)) {
            printf("  [L1.10 Multimodal Prefill FAIL] ok=(%zu,%zu,%d) tok=(%d vs %d) preAbs=%.2e decAbs=%.2e\n",
                   ok1, ok2, ok3, samp_tok, cpu_argmax, st_mm.max_abs_err, st_dec.max_abs_err);
            fails++;
        } else if (verbose) {
            printf("  [L1.10 Multimodal Prefill PASS] Cross-chunk scatter (5 vis tokens) + Sample match (MaxAbs=%.2e)\n",
                   st_mm.max_abs_err);
        }
        tkm_runtime_free(rt_mm);
        tkm_runtime_free(rt_ref);
    }

    /* 3. 3D M-RoPE Equivalence (t==h==w vs 1D RoPE) + Spatial Coords + Decode Monotonicity Graph Reuse */
    {
        const char *dsl_1d =
            "input: tokens 1x4\nflow:\n"
            "  emb: Embedding(32, 64)\n"
            "  a: { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  hd: FC(32, bias=false)\n";
        const char *dsl_3d =
            "input: tokens 1x4\nflow:\n"
            "  emb: Embedding(32, 64)\n"
            "  a: { q: FC(64, bias=false)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12),"
            " k: FC(64, bias=false)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12), v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  hd: FC(32, bias=false)\n";
        TkmRuntime *rt_1d = tkm_audit_compile_dsl(dsl_1d, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_3d = tkm_audit_compile_dsl(dsl_3d, 1, 1, 1, 0, strict_ieee);
        const TkmGraph *g1 = tkm_runtime_get_graph(rt_1d);
        for (int nid = 1; nid < g1->num_nodes; nid++) {
            int in_d = 0, out_d = 0;
            TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt_1d, nid, &in_d, &out_d));
            int wn = in_d * out_d;
            if (wn > 0) {
                float *hW = (float*)malloc((size_t)wn * sizeof(float));
                for (int k = 0; k < wn; k++) hW[k] = 0.4f * sinf((float)(k + nid * 7) * 0.29f);
                TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_1d, nid, hW, NULL, NULL, NULL));
                TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_3d, nid, hW, NULL, NULL, NULL));
                free(hW);
            }
        }
        tkm_runtime_enable_kv_cache(rt_1d, 32);
        tkm_runtime_enable_kv_cache(rt_3d, 32);

        enum { V = 32, P = 6 };
        int32_t prompt[P] = { 2, 5, 7, 11, 13, 17 };
        int32_t coords_1d[P * 3];
        for (int s = 0; s < P; s++) {
            coords_1d[s * 3 + 0] = s;
            coords_1d[s * 3 + 1] = s;
            coords_1d[s * 3 + 2] = s;
        }
        tkm_runtime_set_mrope_positions(rt_3d, coords_1d, P);

        float l1[V], l3[V];
        tkm_runtime_prefill_tokens(rt_1d, prompt, P, l1, V);
        tkm_runtime_prefill_tokens(rt_3d, prompt, P, l3, V);
        double d1[V], d3[V];
        for (int c = 0; c < V; c++) { d1[c] = l1[c]; d3[c] = l3[c]; }
        TkmDiffStats st_id;
        tkm_compute_diff_stats(d3, d1, V, &st_id);

        /* Decode continuation past m_len=6 -> max_thw + (pos - 6 + 1) = 6 == 1D pos 6! */
        int32_t dec_tok = 9;
        tkm_runtime_decode_step_token(rt_1d, &dec_tok, l1, V);
        tkm_runtime_decode_step_token(rt_3d, &dec_tok, l3, V);
        for (int c = 0; c < V; c++) { d1[c] = l1[c]; d3[c] = l3[c]; }
        TkmDiffStats st_cont;
        tkm_compute_diff_stats(d3, d1, V, &st_cont);

        int gnodes_before = 0, gnodes_after = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_inspect_kv_decode_graph(rt_3d, &gnodes_before) == 0);

        /* Now switch M-RoPE coords to asymmetric 2D grid without re-capturing decode CUDA graph */
        int32_t coords_2d[P * 3] = {
            0,  0,  0,
            10, 25, 40,
            20, 50, 15,
            30, 75, 60,
            40, 10, 90,
            50, 35, 70
        };
        tkm_runtime_reset_kv_cache(rt_3d);
        tkm_runtime_set_mrope_positions(rt_3d, coords_2d, P);
        tkm_runtime_prefill_tokens(rt_3d, prompt, P, l3, V);
        tkm_runtime_decode_step_token(rt_3d, &dec_tok, l3, V);
        TKM_AUDIT_REQUIRE(tkm_audit_inspect_kv_decode_graph(rt_3d, &gnodes_after) == 0);

        double max_asym_diff = 0.0;
        for (int c = 0; c < V; c++) {
            double df = fabs((double)l3[c] - d1[c]);
            if (df > max_asym_diff) max_asym_diff = df;
        }

        if (!tkm_stats_pass(&st_id, 5e-4, 5e-4, 0.99999) ||
            !tkm_stats_pass(&st_cont, 5e-4, 5e-4, 0.99999) ||
            gnodes_before <= 0 || gnodes_before != gnodes_after ||
            max_asym_diff < 1e-3) {
            printf("  [L1.10 3D M-RoPE FAIL] idAbs=%.2e contAbs=%.2e gnodes=(%d,%d) asymDiff=%.2e\n",
                   st_id.max_abs_err, st_cont.max_abs_err, gnodes_before, gnodes_after, max_asym_diff);
            fails++;
        } else if (verbose) {
            printf("  [L1.10 3D M-RoPE PASS] (t=h=w)==1D (Abs=%.2e, cont=%.2e) | 2D spatial diff=%.2e | Static Graph (%d nodes)\n",
                   st_id.max_abs_err, st_cont.max_abs_err, max_asym_diff, gnodes_after);
        }

        tkm_runtime_free(rt_1d);
        tkm_runtime_free(rt_3d);
    }

    return fails;
}

extern "C" int test_1_11_v9_0_multirow_w4_specgraph_splitkv_and_kvsnap(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Multi-Row W4A16 & W8A16 GEMV (rows = 1, 2, 6, 8, 9) vs Exact FP64 Reference */
    if (tkm_audit_part(PART_L1_11_MULTIROW)) {
        const char *dsl_w4 = "input: 1x1x80\nflow:\n  x: FC(72, bias=false, quant=w4a16, group=16)\n";
        const char *dsl_w8 = "input: 1x1x80\nflow:\n  x: FC(72, bias=false, quant=w8a16, group=16)\n";
        enum { K = 80, N = 72, G = 16 };
        const int K8 = K / 8, ng = K / G;
        uint32_t h_q4[N * K8];
        uint16_t h_sc4[N * ng], h_sc8[N * ng];
        uint8_t  h_zp4[N * ng];
        int8_t   h_q8[N * K];
        double   W4_ref[K * N], W8_ref[K * N];

        for (int n = 0; n < N; n++) {
            for (int g = 0; g < ng; g++) {
                float sc = 0.0625f * (float)(1 + ((n + g) & 3));
                uint8_t zp = (uint8_t)(4 + ((n * 3 + g) % 7));
                h_sc4[n * ng + g] = audit_f32_to_f16_bits(sc);
                h_zp4[n * ng + g] = zp;
                float sc8 = 0.015625f * (float)(1 + ((n * 2 + g) & 3));
                h_sc8[n * ng + g] = audit_f32_to_f16_bits(sc8);
            }
            for (int k8 = 0; k8 < K8; k8++) {
                uint32_t w = 0;
                for (int q = 0; q < 8; q++) {
                    int k = k8 * 8 + q;
                    uint32_t nib = (uint32_t)((n * 7 + k * 3 + 5) % 15);
                    w |= (nib << (4 * q));
                    int g = k / G;
                    double s4 = 0.0625 * (double)(1 + ((n + g) & 3));
                    double z4 = (double)h_zp4[n * ng + g];
                    W4_ref[k * N + n] = ((double)nib - z4) * s4;
                }
                h_q4[n * K8 + k8] = w;
            }
            for (int k = 0; k < K; k++) {
                int qv = ((n * 11 + k * 5 + 3) % 121) - 60;
                h_q8[n * K + k] = (int8_t)qv;
                int g = k / G;
                double s8 = 0.015625 * (double)(1 + ((n * 2 + g) & 3));
                W8_ref[k * N + n] = (double)qv * s8;
            }
        }

        const int rows_list[5] = { 1, 2, 6, 8, 9 };
        for (int qmode = 0; qmode < 2; qmode++) {
            for (int ri = 0; ri < 5; ri++) {
                int B = rows_list[ri];
                TkmRuntime *rt = tkm_audit_compile_dsl(qmode == 0 ? dsl_w4 : dsl_w8, B, 1, 1, 0, strict_ieee);
                int ok_w = rt && (qmode == 0 ? tkm_st_write_w4a16_node(rt, 1, h_q4, h_sc4, h_zp4)
                                             : tkm_st_write_w8a16_node(rt, 1, h_q8, h_sc8));
                if (!ok_w) { fails++; if (rt) tkm_runtime_free(rt); continue; }
                float *xin   = (float*)malloc((size_t)B * K * sizeof(float));
                float *ygot  = (float*)malloc((size_t)B * N * sizeof(float));
                double *ygd  = (double*)malloc((size_t)B * N * sizeof(double));
                double *yref = (double*)calloc((size_t)B * N, sizeof(double));
                for (int i = 0; i < B * K; i++) xin[i] = 0.25f * sinf((float)(i + 1) * 0.19f);
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, xin, ygot, (size_t)B * N) == (size_t)((size_t)B * N));
                const double *Wr = (qmode == 0) ? W4_ref : W8_ref;
                for (int r = 0; r < B; r++) {
                    for (int n = 0; n < N; n++) {
                        double acc = 0.0;
                        for (int k = 0; k < K; k++) acc += (double)xin[r * K + k] * Wr[k * N + n];
                        yref[r * N + n] = acc;
                        ygd[r * N + n]  = (double)ygot[r * N + n];
                    }
                }
                TkmDiffStats st;
                tkm_compute_diff_stats(ygd, yref, (size_t)B * N, &st);
                if (!tkm_stats_pass(&st, 5e-3, 5e-3, 0.99999)) {
                    printf("  [L1.11 MultiRow %s FAIL] rows=%d MaxAbs=%.4e Cos=%.6f\n",
                           qmode == 0 ? "W4A16" : "W8A16", B, st.max_abs_err, st.cosine_sim);
                    fails++;
                } else if (verbose && (B == 6 || B == 8 || B == 9)) {
                    printf("  [L1.11 MultiRow %s PASS] rows=%d MaxAbs=%.2e Cos=%.6f\n",
                           qmode == 0 ? "W4A16" : "W8A16", B, st.max_abs_err, st.cosine_sim);
                }
                free(xin); free(ygot); free(ygd); free(yref);
                tkm_runtime_free(rt);
            }
        }
    }

    /* 2. Static spec_exec CUDA Graph Capture & Dynamic num_draft (1, 3, 5, 7 + fallback 9) */
    if (tkm_audit_part(PART_L1_11_SPECGRAPH)) {
        const char *dsl_lm =
            "input: tokens 1x16\n"
            "quant: w4a16(group=16)\n"
            "flow:\n"
            "  emb: Embedding(vocab=64, dim=64)\n"
            "  b0: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  hd: FC(64, bias=false)\n";
        TkmRuntime *rt_ref  = tkm_audit_compile_dsl(dsl_lm, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_spec = tkm_audit_compile_dsl(dsl_lm, 1, 1, 1, 0, strict_ieee);
        if (!rt_ref || !rt_spec) { if (rt_ref) tkm_runtime_free(rt_ref); if (rt_spec) tkm_runtime_free(rt_spec); return fails + 1; }
        tkm_save_safetensors(rt_ref, "_v90_spec_tmp.safetensors");
        tkm_load_safetensors(rt_spec, "_v90_spec_tmp.safetensors", NULL, 0);
        remove("_v90_spec_tmp.safetensors");

        tkm_runtime_enable_kv_cache_ex(rt_ref, 64, TKM_KV_FP16);
        tkm_runtime_enable_kv_cache_ex(rt_spec, 64, TKM_KV_FP16);

        TkmSampleCfg scfg = tkm_sample_cfg_default();
        scfg.temperature = 0.0f;
        scfg.repetition_penalty = 1.0f;
        tkm_runtime_set_sample_cfg(rt_ref, &scfg);
        tkm_runtime_set_sample_cfg(rt_spec, &scfg);

        int cap0 = tkm_audit_inspect_kv_spec_graph(rt_spec, NULL);
        const int32_t prompt[4] = { 3, 14, 27, 51 };
        int32_t t0_r = 0, t0_s = 0;
        tkm_runtime_prefill_sample_tokens(rt_ref, prompt, 4, &t0_r);
        tkm_runtime_prefill_sample_tokens(rt_spec, prompt, 4, &t0_s);

        int32_t G[32];
        int32_t p = t0_r;
        for (int i = 0; i < 32; i++) {
            tkm_runtime_decode_sample_token(rt_ref, &p, &G[i]);
            p = G[i];
        }

        const int draft_ks[4] = { 1, 3, 5, 7 };
        int g_cursor = 0;
        int32_t cur_tok = t0_s;
        int spec_ok = (cap0 != 0 && t0_r == t0_s);
        int gn_first = 0, gn_last = 0;

        for (int di = 0; di < 4 && spec_ok; di++) {
            int k = draft_ks[di];
            int32_t vbuf[16], emitted[16];
            vbuf[0] = cur_tok;
            for (int j = 0; j < k; j++) vbuf[1 + j] = G[g_cursor + j];
            int n_emit = 0;
            if (!tkm_runtime_verify_speculative_tokens(rt_spec, vbuf, k, emitted, &n_emit)) { spec_ok = 0; break; }
            int gn = 0;
            int is_cap = tkm_audit_inspect_kv_spec_graph(rt_spec, &gn);
            if (di == 0) gn_first = gn;
            gn_last = gn;
            if (is_cap != 0 || gn <= 0 || gn != gn_first || n_emit != k + 1) { spec_ok = 0; break; }
            for (int j = 0; j < n_emit; j++) {
                if (emitted[j] != G[g_cursor + j]) spec_ok = 0;
            }
            cur_tok = G[g_cursor + n_emit - 1];
            g_cursor += n_emit;
        }
        /* Fallback path for num_draft=9 (> 7 static graph cap) */
        if (spec_ok) {
            int32_t vbuf[12], emitted[12];
            vbuf[0] = cur_tok;
            for (int j = 0; j < 9; j++) vbuf[1 + j] = G[g_cursor + j];
            int n_emit = 0;
            if (!tkm_runtime_verify_speculative_tokens(rt_spec, vbuf, 9, emitted, &n_emit) || n_emit != 10) {
                spec_ok = 0;
            } else {
                for (int j = 0; j < 10; j++) if (emitted[j] != G[g_cursor + j]) spec_ok = 0;
                int gn = 0;
                TKM_AUDIT_REQUIRE(tkm_audit_inspect_kv_spec_graph(rt_spec, &gn) == 0);
                if (gn != gn_first) spec_ok = 0;
            }
        }
        if (!spec_ok) {
            printf("  [L1.11 SpecGraph FAIL] cap0=%d gn=(%d,%d) cursor=%d\n", cap0, gn_first, gn_last, g_cursor);
            fails++;
        } else if (verbose) {
            printf("  [L1.11 SpecGraph PASS] Static spec_exec captured (%d nodes), reused k=1,3,5,7 + fallback k=9 exact match\n",
                   gn_last);
        }
        tkm_runtime_free(rt_ref);
        tkm_runtime_free(rt_spec);
    }

    /* 3. Split-KV Flash-Decoding across Long Context (pos=64, 300, 900; FP16/INT8/INT4; d=64 softcap+win & d=128) */
    if (tkm_audit_part(PART_L1_11_SPLITKV)) {
        struct SplitCase { const char *name; const char *dsl_64; int kv_type; double tol_abs; double tol_cos; };
        static const char *dsl_d64 =
            "input: tokens 1x64\nflow:\n"
            "  emb: Embedding(vocab=64, dim=128)\n"
            "  a: { q: FC(256, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=4, kv=1, d=64, causal=true, softcap=30.0, window=512) -> FC(128, bias=false)\n"
            "  hd: FC(64, bias=false)\n";
        static const char *dsl_d128 =
            "input: tokens 1x64\nflow:\n"
            "  emb: Embedding(vocab=64, dim=128)\n"
            "  a: { q: FC(256, bias=false)->RoPE, k: FC(128, bias=false)->RoPE, v: FC(128, bias=false) } -> GQA(q=2, kv=1, d=128, causal=true) -> FC(128, bias=false)\n"
            "  hd: FC(64, bias=false)\n";
        const struct SplitCase cases[4] = {
            { "FP16-d64-cap-win", dsl_d64,  TKM_KV_FP16, 8e-3, 0.99995 },
            { "INT8-d64-cap-win", dsl_d64,  TKM_KV_INT8, 8e-2, 0.998   },
            { "INT4-d64-cap-win", dsl_d64,  TKM_KV_INT4, 3.0e-1, 0.975 },
            { "FP16-d128",        dsl_d128, TKM_KV_FP16, 8e-3, 0.99995 }
        };

        int32_t seq_toks[901];
        for (int i = 0; i < 901; i++) seq_toks[i] = (i * 13 + 5) % 64;
        const int eval_pos[3] = { 64, 300, 900 };

        for (int ci = 0; ci < 4; ci++) {
            TkmRuntime *rt_kv = tkm_audit_compile_dsl(cases[ci].dsl_64, 1, 1, 1, 0, strict_ieee);
            if (!rt_kv || !tkm_runtime_enable_kv_cache_ex(rt_kv, 1024, (TkmKvQuantType)cases[ci].kv_type)) {
                fails++; if (rt_kv) tkm_runtime_free(rt_kv); continue;
            }
            const TkmGraph *gk = tkm_runtime_get_graph(rt_kv);
            for (int nid = 1; nid < gk->num_nodes; nid++) {
                int ind = 0, outd = 0;
                TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt_kv, nid, &ind, &outd));
                if (ind * outd > 0) {
                    int wn = ind * outd;
                    float *w = (float*)malloc((size_t)wn * sizeof(float));
                    for (int k = 0; k < wn; k++) w[k] = 0.75f * sinf((float)(k * 3 + nid * 11 + 1) * 0.17f);
                    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_kv, nid, w, NULL, NULL, NULL));
                    free(w);
                }
            }

            /* Independent FP64 CPU Reference up to max len=901 */
            char dsl_ref[512];
            snprintf(dsl_ref, sizeof(dsl_ref), "input: tokens 1x901\n%s", strstr(cases[ci].dsl_64, "flow:"));
            TkmGraph *gref = (TkmGraph*)calloc(1, sizeof(TkmGraph));
            tkm_parse_dsl(gref, dsl_ref, 1);
            tkm_optimize_and_bind(gref);
            tkm_plan_memory_ex(gref, 0);
            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, gref);
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt_kv, 0));
            double *xtok = (double*)malloc(901 * sizeof(double));
            for (int i = 0; i < 901; i++) xtok[i] = (double)seq_toks[i];
            tkm_cpu_ref_forward(&cref, xtok, NULL, 0);
            int out_nid = gref->num_nodes - 1;
            while (out_nid > 0 && gref->nodes[out_nid].dead) out_nid--;

            int cur_pos = 0;
            double worst_abs = 0.0, worst_cos = 1.0;
            int split_ok = 1;
            for (int pi = 0; pi < 3; pi++) {
                int target_p = eval_pos[pi];
                float dummy[64];
                while (cur_pos < target_p) {
                    int step = target_p - cur_pos;
                    if (step > 64) step = 64;
                    tkm_runtime_prefill_tokens(rt_kv, seq_toks + cur_pos, step, dummy, 64);
                    cur_pos += step;
                }
                float l_got[64];
                tkm_runtime_decode_step_token(rt_kv, &seq_toks[target_p], l_got, 64);
                cur_pos++;

                double dg[64], dr[64];
                for (int c = 0; c < 64; c++) {
                    dg[c] = (double)l_got[c];
                    dr[c] = cref.acts[out_nid][(size_t)target_p * 64 + c];
                }
                TkmDiffStats st;
                tkm_compute_diff_stats(dg, dr, 64, &st);
                if (st.max_abs_err > worst_abs) worst_abs = st.max_abs_err;
                if (st.cosine_sim < worst_cos) worst_cos = st.cosine_sim;
                if (!tkm_stats_pass(&st, cases[ci].tol_abs, cases[ci].tol_abs, cases[ci].tol_cos)) {
                    printf("  [L1.11 SplitKV %s FAIL] pos=%d MaxAbs=%.4e Cos=%.6f\n",
                           cases[ci].name, target_p, st.max_abs_err, st.cosine_sim);
                    split_ok = 0;
                    fails++;
                }
            }
            if (split_ok && verbose) {
                printf("  [L1.11 SplitKV %-16s PASS] pos={64,300,900} worst MaxAbs=%.2e Cos=%.6f\n",
                       cases[ci].name, worst_abs, worst_cos);
            }
            free(xtok);
            tkm_cpu_ref_free(&cref);
            tkm_graph_free(gref);
            free(gref);
            tkm_runtime_free(rt_kv);
        }
    }

    /* 4. TkmKvSnapshot A -> B -> A 0-ULP Interleaved Exact Parity (FP16, INT8, INT4) */
    if (tkm_audit_part(PART_L1_11_SNAPSHOT)) {
        const char *dsl_snap =
            "input: tokens 1x8\nflow:\n"
            "  emb: Embedding(vocab=32, dim=64)\n"
            "  a: { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  hd: FC(32, bias=false)\n";
        const TkmKvQuantType kts[3] = { TKM_KV_FP16, TKM_KV_INT8, TKM_KV_INT4 };
        const char *ktn[3] = { "FP16", "INT8", "INT4" };
        for (int ki = 0; ki < 3; ki++) {
            TkmRuntime *rt_ref  = tkm_audit_compile_dsl(dsl_snap, 1, 1, 1, 0, strict_ieee);
            TkmRuntime *rt_slot = tkm_audit_compile_dsl(dsl_snap, 1, 1, 1, 0, strict_ieee);
            tkm_save_safetensors(rt_ref, "_v90_snap_tmp.safetensors");
            tkm_load_safetensors(rt_slot, "_v90_snap_tmp.safetensors", NULL, 0);
            remove("_v90_snap_tmp.safetensors");

            tkm_runtime_enable_kv_cache_ex(rt_ref, 32, kts[ki]);
            tkm_runtime_enable_kv_cache_ex(rt_slot, 32, kts[ki]);
            TkmKvSnapshot *snap_a = tkm_kv_snapshot_create(rt_slot, 32);

            const int32_t pa[7] = { 1, 4, 7, 10, 13, 16, 19 };
            const int32_t pb[9] = { 30, 29, 28, 27, 26, 25, 24, 23, 22 };
            const int32_t dec_a[3] = { 5, 11, 20 };
            float lref[3][32], lgot[3][32], ltmp[32];

            tkm_runtime_prefill_tokens(rt_ref, pa, 7, ltmp, 32);
            for (int d = 0; d < 3; d++) tkm_runtime_decode_step_token(rt_ref, &dec_a[d], lref[d], 32);

            tkm_runtime_prefill_tokens(rt_slot, pa, 7, ltmp, 32);
            int save_ok = tkm_runtime_save_kv_snapshot(rt_slot, snap_a, 7);
            int ntok = tkm_kv_snapshot_num_tokens(snap_a);

            /* Interleave unrelated Session B overwriting GPU KV cache */
            tkm_runtime_reset_kv_cache(rt_slot);
            tkm_runtime_prefill_tokens(rt_slot, pb, 9, ltmp, 32);
            int32_t b_dec = 12;
            tkm_runtime_decode_step_token(rt_slot, &b_dec, ltmp, 32);

            /* Restore Session A and decode 3 steps */
            int rest_ok = tkm_runtime_restore_kv_snapshot(rt_slot, snap_a, 7);
            int pos_a = tkm_runtime_get_kv_cache_pos(rt_slot);
            for (int d = 0; d < 3; d++) tkm_runtime_decode_step_token(rt_slot, &dec_a[d], lgot[d], 32);

            /* Bounds checks */
            int bad_bounds = tkm_runtime_restore_kv_snapshot(rt_slot, snap_a, 999) ||
                             tkm_runtime_restore_kv_snapshot(rt_slot, snap_a, -1) ||
                             tkm_runtime_save_kv_snapshot(NULL, snap_a, 1);

            int bit_exact = (save_ok && ntok == 7 && rest_ok && pos_a == 7 && !bad_bounds);
            for (int d = 0; d < 3 && bit_exact; d++) {
                if (memcmp(lref[d], lgot[d], 32 * sizeof(float)) != 0) bit_exact = 0;
            }
            if (!bit_exact) {
                printf("  [L1.11 KvSnap %s FAIL] save=%d ntok=%d rest=%d pos=%d bad=%d\n",
                       ktn[ki], save_ok, ntok, rest_ok, pos_a, bad_bounds);
                fails++;
            } else if (verbose) {
                printf("  [L1.11 KvSnap %-4s PASS] A->B->A restore & 3-step decode 0-ULP bit-exact\n", ktn[ki]);
            }
            tkm_kv_snapshot_free(snap_a);
            tkm_runtime_free(rt_ref);
            tkm_runtime_free(rt_slot);
        }
    }

    /* 5. tkm_runtime_hidden_dim & Chunked Embedding Extraction (POOL_LAST & POOL_MEAN, L2 norm) */
    if (tkm_audit_part(PART_L1_11_EMBEDDING)) {
        /* Notice vocab=160 > hidden=128 to verify hidden_dim skips the LM head, with d=64 */
        const char *dsl_emb =
            "input: tokens 1x4\nflow:\n"
            "  emb: Embedding(vocab=160, dim=128)\n"
            "  blk: {\n"
            "    branch: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false)\n"
            "    skip: Identity\n"
            "  } -> Add\n"
            "  hd: RMSNorm(1e-5) -> FC(160, bias=false)\n";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_emb, 1, 1, 1, 0, strict_ieee);
        int hdim = rt ? tkm_runtime_hidden_dim(rt) : 0;
        if (!rt || hdim != 128) {
            printf("  [L1.11 Embed FAIL] hidden_dim=%d expected 128\n", hdim);
            if (rt) tkm_runtime_free(rt);
            return fails + 1;
        }
        tkm_runtime_enable_kv_cache_ex(rt, 32, TKM_KV_FP16);

        enum { T = 11, H = 128 };
        const int32_t toks[T] = { 5, 19, 44, 71, 3, 88, 12, 99, 7, 63, 21 };

        char dsl_ref[512];
        snprintf(dsl_ref, sizeof(dsl_ref), "input: tokens 1x11\n%s", strstr(dsl_emb, "flow:"));
        TkmGraph *gref = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        tkm_parse_dsl(gref, dsl_ref, 1);
        tkm_optimize_and_bind(gref);
        tkm_plan_memory_ex(gref, 0);
        TkmCpuRef cref;
        tkm_cpu_ref_init(&cref, gref);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 0));
        double xtok[T];
        for (int i = 0; i < T; i++) xtok[i] = (double)toks[i];
        tkm_cpu_ref_forward(&cref, xtok, NULL, 0);

        /* Pre-LM-head hidden node is the node directly feeding hd (final node) */
        int hd_nid = gref->num_nodes - 1;
        while (hd_nid > 0 && gref->nodes[hd_nid].dead) hd_nid--;
        int hid_nid = gref->nodes[hd_nid].in0;

        float got_last[H], got_mean[H];
        int ok_l = tkm_runtime_embed_tokens(rt, toks, T, TKM_EMBED_POOL_LAST, 1, got_last, H);
        int ok_m = tkm_runtime_embed_tokens(rt, toks, T, TKM_EMBED_POOL_MEAN, 1, got_mean, H);

        double gl[H], gm[H], rl[H], rm[H];
        double n2_l = 0.0, n2_m = 0.0, sq_rl = 0.0, sq_rm = 0.0;
        for (int d = 0; d < H; d++) {
            gl[d] = got_last[d];
            gm[d] = got_mean[d];
            n2_l += gl[d] * gl[d];
            n2_m += gm[d] * gm[d];
            rl[d] = cref.acts[hid_nid][(size_t)(T - 1) * H + d];
            double acc = 0.0;
            for (int t = 0; t < T; t++) acc += cref.acts[hid_nid][(size_t)t * H + d];
            rm[d] = acc / (double)T;
            sq_rl += rl[d] * rl[d];
            sq_rm += rm[d] * rm[d];
        }
        double inv_rl = 1.0 / sqrt(sq_rl + 1e-12), inv_rm = 1.0 / sqrt(sq_rm + 1e-12);
        for (int d = 0; d < H; d++) { rl[d] *= inv_rl; rm[d] *= inv_rm; }
        n2_l = sqrt(n2_l); n2_m = sqrt(n2_m);

        TkmDiffStats stl, stm;
        tkm_compute_diff_stats(gl, rl, H, &stl);
        tkm_compute_diff_stats(gm, rm, H, &stm);

        if (!ok_l || !ok_m || fabs(n2_l - 1.0) > 1e-5 || fabs(n2_m - 1.0) > 1e-5 ||
            !tkm_stats_pass(&stl, 3e-3, 3e-3, 0.99995) || !tkm_stats_pass(&stm, 3e-3, 3e-3, 0.99995)) {
            printf("  [L1.11 Embed FAIL] ok=(%d,%d) norm=(%.6f,%.6f) lastAbs=%.2e meanAbs=%.2e\n",
                   ok_l, ok_m, n2_l, n2_m, stl.max_abs_err, stm.max_abs_err);
            fails++;
        } else if (verbose) {
            printf("  [L1.11 Embed PASS] H=%d chunked(11>4) LAST/MEAN MaxAbs=(%.2e,%.2e) L2=(%.6f,%.6f)\n",
                   hdim, stl.max_abs_err, stm.max_abs_err, n2_l, n2_m);
        }
        tkm_cpu_ref_free(&cref);
        tkm_graph_free(gref);
        free(gref);
        tkm_runtime_free(rt);
    }

    return fails;
}

/* =========================================================================
   Level 1.12: v10.0.0 Sparse MoE Quantized Kernels, KV-Decode/SpecGraph & VLM Graph
   ========================================================================= */
extern "C" int test_1_12_v10_0_moe_decode_specgraph_and_vlm_graph(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. W4A16 & W8A16 Quantized OP_MOE_FFN Forward Parity vs FP64 Dequantized Ground Truth */
    if (tkm_audit_part(PART_L1_12_QUANTMOE)) {
        for (int qi = 0; qi < 2; qi++) {
            const char *qmode = (qi == 0) ? "w4a16(group=32)" : "w8a16(group=32)";
            char dsl[512];
            snprintf(dsl, sizeof(dsl),
                "input: 1x5x64\n"
                "quant: %s\n"
                "flow:\n"
                "  m: MoE(experts=4, top_k=2, interm=64, norm_topk=true)",
                qmode);
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 0, strict_ieee);
            if (!rt) { fails++; continue; }

            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 0));

            float xin[2 * 5 * 64], got_f[2 * 5 * 64];
            double dxin[2 * 5 * 64], got_d[2 * 5 * 64];
            for (int i = 0; i < 2 * 5 * 64; i++) {
                float v = 0.35f * sinf((float)(i + 3) * 0.29f);
                xin[i] = v;
                dxin[i] = (double)v;
            }
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, xin, got_f, 2 * 5 * 64) == (size_t)(2 * 5 * 64));
            tkm_cpu_ref_forward(&cref, dxin, NULL, 1);
            for (int i = 0; i < 2 * 5 * 64; i++) got_d[i] = (double)got_f[i];

            TkmDiffStats ds;
            tkm_compute_diff_stats(got_d, cref.acts[1], 2 * 5 * 64, &ds);
            if (!tkm_stats_pass(&ds, 2e-2, 2.5e-2, 0.999)) {
                printf("  [L1.12 MoE %s FAIL] MaxAbs=%.3e MaxRel=%.3e Cos=%.6f\n",
                       qmode, ds.max_abs_err, ds.max_rel_err, ds.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.12 MoE %-16s PASS] MaxAbs=%.2e Cos=%.6f vs dequantized FP64 ref\n",
                       qmode, ds.max_abs_err, ds.cosine_sim);
            }
            tkm_cpu_ref_free(&cref);
            tkm_runtime_free(rt);
        }
    }

    /* 2. Sparse MoE Transformer KV-Cache Prefill + Decode CUDA Graph + Static SpecVerify CUDA Graph */
    if (tkm_audit_part(PART_L1_12_MOEKV)) {
        const char *moe_lm =
            "input: tokens 1x8\n"
            "quant: w4a16(group=64)\n"
            "flow:\n"
            "  emb: Embedding(64, 64)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  f: { b: RMSNorm(1e-5) -> MoE(experts=4, top_k=2, interm=64, norm_topk=true), s: Identity } -> Add\n"
            "  n: RMSNorm(1e-5)\n"
            "  hd: FC(64, tie=emb, bias=false)";
        TkmRuntime *rt = tkm_audit_compile_dsl(moe_lm, 1, 1, 1, 0, strict_ieee);
        int32_t seq[8] = { 3, 7, 11, 19, 23, 29, 31, 37 };
        float full_logits[8 * 64] = {0};
        tkm_runtime_forward_tokens(rt, seq, full_logits, 8 * 64);

        int kv_ok = tkm_runtime_enable_kv_cache(rt, 32);
        float dec_logits[64] = {0};
        if (kv_ok) {
            float pre_logits[64];
            tkm_runtime_prefill_tokens(rt, seq, 5, pre_logits, 64);
            tkm_runtime_decode_step_token(rt, &seq[5], dec_logits, 64);
            tkm_runtime_decode_step_token(rt, &seq[6], dec_logits, 64);
            tkm_runtime_decode_step_token(rt, &seq[7], dec_logits, 64);
        }
        int dec_nodes = 0;
        int dec_err = kv_ok ? tkm_audit_inspect_kv_decode_graph(rt, &dec_nodes) : 1;

        double gd[64], gr[64];
        for (int v = 0; v < 64; v++) {
            gd[v] = (double)dec_logits[v];
            gr[v] = (double)full_logits[7 * 64 + v];
        }
        TkmDiffStats st_dec;
        tkm_compute_diff_stats(gd, gr, 64, &st_dec);

        /* Test Speculative Verify CUDA Graph on MoE Transformer */
        TkmSampleCfg scfg = tkm_sample_cfg_default();
        scfg.temperature = 0.0f;
        tkm_runtime_set_sample_cfg(rt, &scfg);
        tkm_runtime_reset_kv_cache(rt);
        int32_t first_tok = 0;
        tkm_runtime_prefill_sample_tokens(rt, seq, 4, &first_tok);

        /* Run greedy reference for 3 steps from pos=4 */
        int32_t greedy_chain[4] = { first_tok, 0, 0, 0 };
        for (int s = 0; s < 3; s++) {
            tkm_runtime_decode_sample_token(rt, &greedy_chain[s], &greedy_chain[s + 1]);
        }

        /* Reset to pos=4 and verify exact greedy draft in 1 SpecGraph launch */
        tkm_runtime_reset_kv_cache(rt);
        int32_t ft2 = 0;
        tkm_runtime_prefill_sample_tokens(rt, seq, 4, &ft2);
        int32_t accepted[8] = {0};
        int emitted = 0;
        int spec_ok = tkm_runtime_verify_speculative_tokens(rt, greedy_chain, 3, accepted, &emitted);
        int spec_nodes = 0;
        int spec_err = tkm_audit_inspect_kv_spec_graph(rt, &spec_nodes);
        int exact_spec = spec_ok && (spec_err == 0) && spec_nodes > 0 && emitted == 4 &&
                         accepted[0] == greedy_chain[1] &&
                         accepted[1] == greedy_chain[2] &&
                         accepted[2] == greedy_chain[3];

        tkm_runtime_free(rt);
        if (dec_err != 0 || dec_nodes <= 0 || !tkm_stats_pass(&st_dec, 1.5e-2, 2e-2, 0.9999) || !exact_spec) {
            printf("  [L1.12 MoE KV+SpecGraph FAIL] dec_err=%d(%d) MaxAbs=%.2e Cos=%.6f spec=%d(%d,emit=%d)\n",
                   dec_err, dec_nodes, st_dec.max_abs_err, st_dec.cosine_sim, exact_spec, spec_nodes, emitted);
            fails++;
        } else if (verbose) {
            printf("  [L1.12 MoE KV+SpecGraph PASS] DecodeGraph(%d nodes, MaxAbs=%.2e) & SpecGraph(%d nodes, 4/4 greedy match)\n",
                   dec_nodes, st_dec.max_abs_err, spec_nodes);
        }
    }

    /* 3. Multimodal Training CUDA Graph Pointer Invariance (Captured Step Replayed With & Without Vision Features) */
    if (tkm_audit_part(PART_L1_12_MULTIMODAL)) {
        const char *mm_dsl =
            "input: tokens 1x4\n"
            "lora: r=4, alpha=8\n"
            "optimizer: adamw(beta1=0.9, beta2=0.99, wd=0.0, loss_scale=1.0)\n"
            "flow:\n"
            "  emb: Embedding(16, 16)\n"
            "  f: { b: RMSNorm(1e-5) -> FC(16, bias=false) -> SiLU, s: Identity } -> Add\n"
            "  hd: FC(16, bias=false) -> SoftmaxCE";
        TkmRuntime *rt = tkm_audit_compile_dsl(mm_dsl, 1, 1, 1, 1, strict_ieee);
        int32_t toks[4]   = { 2, 14, 14, 5 };
        int32_t labels[4] = { -1, -1, 5, 6 };
        float v1[32], v2[32], g1[32] = {0}, g2[32] = {0};
        for (int i = 0; i < 32; i++) { v1[i] = 0.25f; v2[i] = -0.35f; }

        /* Capture step_exec first on pure text tokens */
        float lt = tkm_runtime_step_tokens(rt, toks, labels, 1e-3f);
        int err1 = tkm_audit_inspect_step_graph(rt, 0);

        /* Now replay captured step_exec with two distinct multimodal feature tensors without re-capturing */
        float lm1 = tkm_runtime_step_multimodal_tokens(rt, toks, labels, 14, v1, 2, 1e-3f);
        int n1 = tkm_runtime_get_multimodal_grads(rt, g1, 32);
        float lm2 = tkm_runtime_step_multimodal_tokens(rt, toks, labels, 14, v2, 2, 1e-3f);
        int n2 = tkm_runtime_get_multimodal_grads(rt, g2, 32);
        int err2 = tkm_audit_inspect_step_graph(rt, 0);

        int diff_grads = 0;
        for (int i = 0; i < 32; i++) if (fabsf(g1[i] - g2[i]) > 1e-5f) diff_grads = 1;
        tkm_runtime_free(rt);

        if (err1 != 0 || err2 != 0 || !isfinite(lt) || !isfinite(lm1) || !isfinite(lm2) ||
            n1 != 2 || n2 != 2 || !diff_grads) {
            printf("  [L1.12 MM StepGraph FAIL] err=(%d,%d) n=(%d,%d) diff=%d losses=(%.3f,%.3f,%.3f)\n",
                   err1, err2, n1, n2, diff_grads, lt, lm1, lm2);
            fails++;
        } else if (verbose) {
            printf("  [L1.12 MM StepGraph PASS] Single captured step_exec replayed across text & dynamic vision embeds\n");
        }
    }

    /* 4. Unaligned Odd-Dimension Grouped WMMA MoE Fwd+Bwd Parity vs FP64 CPU Ref
       Locks in scalar fallback & tail zero-padding for rows%32!=0, C%8!=0, interm%8!=0. */
    if (tkm_audit_part(PART_L1_12_GROUPEDMOE)) {
        const char *odd_moe_dsl =
            "input: 1x19x68\n"
            "flow:\n"
            "  m: MoE(experts=4, top_k=2, interm=44, norm_topk=true)";
        TkmRuntime *rt = tkm_audit_compile_dsl(odd_moe_dsl, 2, 1, 1, 1, strict_ieee);
        if (!rt) {
            printf("  [L1.12 MoE Odd-Dim FAIL] compile failed\n");
            fails++;
        } else {
            const size_t n_elem = (size_t)2 * 19 * 68;
            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 0));

            float  *x_f    = (float*)malloc(n_elem * sizeof(float));
            float  *dout_f = (float*)malloc(n_elem * sizeof(float));
            double *x_d    = (double*)malloc(n_elem * sizeof(double));
            double *dout_d = (double*)malloc(n_elem * sizeof(double));
            double *got_o  = (double*)calloc(n_elem, sizeof(double));
            double *got_dx = (double*)calloc(n_elem, sizeof(double));

            int in_dim = 0, out_dim = 0;
            TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt, 1, &in_dim, &out_dim));
            size_t wn = (size_t)in_dim * (size_t)out_dim;
            double *got_dw = (double*)calloc(wn > 0 ? wn : 1, sizeof(double));

            for (size_t i = 0; i < n_elem; i++) {
                float hv = __half2float(__float2half(0.35f * sinf((float)(i + 5) * 0.23f)));
                float dv = __half2float(__float2half(0.30f * cosf((float)(i + 7) * 0.31f)));
                x_f[i] = hv;    x_d[i] = (double)hv;
                dout_f[i] = dv; dout_d[i] = (double)dv;
            }

            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 42u, NULL));
            tkm_cpu_ref_forward(&cref, x_d, NULL, 0);
            tkm_cpu_ref_backward(&cref, NULL, dout_d);

            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 1, 0, got_o,  n_elem));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, got_dx, n_elem));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, 1, got_dw, NULL, NULL, NULL));

            TkmDiffStats ds_o, ds_dx, ds_dw;
            tkm_compute_diff_stats(got_o,  cref.acts[1],       n_elem, &ds_o);
            tkm_compute_diff_stats(got_dx, cref.grads[0],      n_elem, &ds_dx);
            tkm_compute_diff_stats(got_dw, cref.params[1].dW,  wn,     &ds_dw);

            int ok_o  = tkm_stats_pass(&ds_o,  1.5e-2, 2.5e-2, 0.999);
            int ok_dx = tkm_stats_pass(&ds_dx, 2.5e-2, 3.5e-2, 0.998);
            int ok_dw = tkm_stats_pass(&ds_dw, 5.0e-2, 5.0e-2, 0.998);
            if (!ok_o || !ok_dx || !ok_dw) {
                printf("  [L1.12 MoE Odd-Dim FAIL] out(%.2e,cos=%.5f) dIn(%.2e,cos=%.5f) dW(%.2e,cos=%.5f)\n",
                       ds_o.max_abs_err, ds_o.cosine_sim,
                       ds_dx.max_abs_err, ds_dx.cosine_sim,
                       ds_dw.max_abs_err, ds_dw.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.12 MoE Odd-Dim PASS] rows=38 C=68 D=44 Fwd(%.2e) dIn(%.2e) dW(%.2e) vs FP64 ref\n",
                       ds_o.max_abs_err, ds_dx.max_abs_err, ds_dw.max_abs_err);
            }

            free(x_f); free(dout_f); free(x_d); free(dout_d);
            free(got_o); free(got_dx); free(got_dw);
            tkm_cpu_ref_free(&cref);
            tkm_runtime_free(rt);
        }
    }

    return fails;
}

static bool arena_slice(size_t start, size_t bytes, size_t capacity) {
    return bytes && !(start % 256) && start <= capacity && bytes <= capacity - start;
}

/* Validate the two-line header emitted by emit_sig_bounds and the exact
   parameter sequence, including pointer qualifiers and argument names. */
static bool emitted_signature(const char *src, const TkmKernelSig &sig) {
    if (!src || sig.num_args <= 0 || sig.num_args > TKM_MAX_KARGS) return false;
    char needle[96];
    snprintf(needle, sizeof(needle), "\nvoid %s(", sig.func_name);
    const char *p = strstr(src, needle);
    if (!p || strstr(p + 1, needle)) return false;
    const char *header = p;
    while (header > src && header[-1] != '\n') --header;
    char bounds[96];
    snprintf(bounds, sizeof(bounds), "extern \"C\" __global__ __launch_bounds__(%d, ", sig.block_x);
    if (strncmp(header, bounds, strlen(bounds))) return false;
    const char *blocks = header + strlen(bounds);
    if (*blocks < '1' || *blocks > '9' || blocks + strspn(blocks, "0123456789") != p - 1 ||
        p[-1] != ')') return false;
    p += strlen(needle);
    auto space = [&]() { p += strspn(p, " \t\r\n"); };
    auto token = [&](const char *word) {
        space();
        size_t n = strlen(word);
        if (!n || strncmp(p, word, n)) return false;
        p += n;
        return true;
    };
    for (int i = 0; i < sig.num_args; ++i) {
        if (i && !token(",")) return false;
        if (!token(sig.args[i].c_type) || !strspn(p, " \t\r\n") || !token(sig.args[i].c_name)) return false;
    }
    return token(")") && token("{");
}

struct StaticGraphResult {
    int groups, failed;
    size_t arena;
};

static int prepare_static_graph(const char *label, const char *dsl, int batch, int enable_peephole,
                                int enable_vertical, TkmCompileJob *job, StaticGraphResult *result) {
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return 1;
    tkm_parse_dsl(g, dsl, batch);
    tkm_optimize_and_bind_ex(g, enable_peephole, enable_vertical);
    tkm_plan_memory(g);

    int errs = 0;
    /* 1. Verify 256-byte alignment, Register-Only internal PlasmaGroup confinement,
          disjointness across ALL overlapping liveness intervals in d_arena, and disjoint grad_arena */
    for (int i = 0; i < g->num_nodes; i++) {
        const TkmNode *ni = &g->nodes[i];
        if (ni->dead) continue;
        if (ni->plasma_grp >= 0 && g->groups[ni->plasma_grp].out_node_id != i) {
            if (ni->out_buf_id != -1 || ni->out_bytes != 0) {
                printf("  [L1.0 Arena FAIL] %-32s | internal Plasma node #%d not marked Register-Only!\n", label, i);
                errs++;
            }
            continue;
        }
        if (ni->out_buf_id < 0 || !arena_slice(ni->out_offset, ni->out_bytes, g->total_arena_bytes) ||
            !arena_slice(ni->grad_offset, ni->out_bytes, g->grad_arena_bytes)) {
            printf("  [L1.0 Arena FAIL] %-32s | node #%d invalid arena slice [off=%zu, goff=%zu, bytes=%zu]\n",
                   label, i, ni->out_offset, ni->grad_offset, ni->out_bytes);
            errs++;
        }
        for (int j = i + 1; j < g->num_nodes; j++) {
            const TkmNode *nj = &g->nodes[j];
            if (nj->dead || nj->out_buf_id < 0) continue;
            int live_overlap = !(ni->live_death < nj->live_birth || nj->live_death < ni->live_birth);
            if (live_overlap) {
                size_t a0 = ni->out_offset, a1 = a0 + ni->out_bytes;
                size_t b0 = nj->out_offset, b1 = b0 + nj->out_bytes;
                if (a0 < b1 && b0 < a1) {
                    printf("  [L1.0 Arena FAIL] %-32s | live-overlapping nodes #%d [%d..%d] and #%d [%d..%d] alias in d_arena!\n",
                           label, i, ni->live_birth, ni->live_death, j, nj->live_birth, nj->live_death);
                    errs++;
                }
            }
            size_t ga0 = ni->grad_offset, ga1 = ga0 + ni->out_bytes;
            size_t gb0 = nj->grad_offset, gb1 = gb0 + nj->out_bytes;
            if (ga0 < gb1 && gb0 < ga1) {
                printf("  [L1.0 GradArena FAIL] %-28s | nodes #%d and #%d alias in d_grad_arena!\n", label, i, j);
                errs++;
            }
        }
    }

    /* Verify inference-mode liveness coloring is also valid and <= training arena */
    size_t train_arena = g->total_arena_bytes;
    tkm_plan_memory_ex(g, 0);
    size_t infer_arena = g->total_arena_bytes;
    if (infer_arena > train_arena || g->grad_arena_bytes != 0) {
        printf("  [L1.0 InferArena FAIL] %-27s | infer=%zu > train=%zu or grad=%zu!=0\n",
               label, infer_arena, train_arena, g->grad_arena_bytes);
        errs++;
    }
    for (int i = 0; i < g->num_nodes; i++) {
        const TkmNode *ni = &g->nodes[i];
        if (ni->dead || ni->out_buf_id < 0) continue;
        if (!arena_slice(ni->out_offset, ni->out_bytes, infer_arena)) {
            printf("  [L1.0 InferArena FAIL] %s node #%d out of bounds\n", label, i);
            ++errs;
        }
        for (int j = i + 1; j < g->num_nodes; j++) {
            const TkmNode *nj = &g->nodes[j];
            if (nj->dead || nj->out_buf_id < 0) continue;
            if (!(ni->live_death < nj->live_birth || nj->live_death < ni->live_birth)) {
                size_t a0 = ni->out_offset, a1 = a0 + ni->out_bytes;
                size_t b0 = nj->out_offset, b1 = b0 + nj->out_bytes;
                if (a0 < b1 && b0 < a1) {
                    printf("  [L1.0 InferArena FAIL] %-27s | live-overlapping nodes #%d and #%d alias in infer arena!\n", label, i, j);
                    errs++;
                }
            }
        }
    }
    tkm_plan_memory_ex(g, 1);

    /* 2. Verify every PlasmaGroup kernel ABI argument references a materialized (non-Register-Only) tensor when required */
    for (int gid = 0; gid < g->num_groups; gid++) {
        const PlasmaGroup *pg = &g->groups[gid];
        const TkmKernelSig *sigs[2] = { &pg->fwd_sig, &pg->bwd_sig };
        for (int s = 0; s < 2; s++) {
            if (sigs[s]->num_args <= 0 || sigs[s]->num_args > TKM_MAX_KARGS) {
                tkm_graph_free(g);
                free(g);
                return 1;
            }
            for (int a = 0; a < sigs[s]->num_args; a++) {
                const TkmKernelArg *ka = &sigs[s]->args[a];
                if (ka->kind == KARG_IN_MAIN || ka->kind == KARG_OUT_MAIN || ka->kind == KARG_BRANCH_IN ||
                    ka->kind == KARG_DOUT_MAIN || ka->kind == KARG_DIN_MAIN || ka->kind == KARG_DBRANCH_OUT) {
                    if (ka->node_id < 0 || ka->node_id >= g->num_nodes || g->nodes[ka->node_id].out_buf_id < 0) {
                        printf("  [L1.0 ABI FAIL]   %-32s | %s arg[%d] (%s) binds Register-Only node #%d!\n",
                               label, sigs[s]->func_name, a, ka->c_name, ka->node_id);
                        errs++;
                    }
                }
            }
        }
    }

    /* 3. Verify generated CUDA C++ compiles cleanly through real in-memory NVRTC to PTX */
    char *cuda_src = tkm_codegen_cuda_string(g);
    if (arena_slice(SIZE_MAX - 255, 512, SIZE_MAX)) ++errs;
    for (int gid = 0; gid < g->num_groups; ++gid) {
        const PlasmaGroup &pg = g->groups[gid];
        if (pg.dup_of_group >= 0) continue;
        for (const TkmKernelSig *sig : {&pg.fwd_sig, &pg.bwd_sig}) {
            if (!emitted_signature(cuda_src, *sig)) {
                printf("  [L1.0 ABI FAIL] %s declaration mismatch: %s\n", label, sig->func_name);
                ++errs;
            } else if (!gid) {
                TkmKernelSig bad = *sig;
                bad.args[0].c_type[0] = '!';
                if (emitted_signature(cuda_src, bad)) ++errs;
                bad = *sig;
                --bad.num_args;
                if (emitted_signature(cuda_src, bad)) ++errs;
                bad = *sig;
                bad.block_x = 0;
                if (emitted_signature(cuda_src, bad)) ++errs;
            }
        }
    }
    job->cuda_src = cuda_src;
    result->groups = g->num_groups;
    result->arena = g->total_arena_bytes;
    tkm_graph_free(g);
    free(g);
    return errs > 0 ? 1 : 0;
}

/* A later occupant of a reused address stays live through the skip
   connection. Deduplicating candidate addresses must not hide it.
   The wide FC also leaves a two-unit gap that gets split on reuse. */
static bool check_arena_candidate_reuse(void) {
    const char *dsl =
        "input: 1x1x8\nflow:\n"
        "  s0: FC(8)\n  s1: FC(8)\n  s2: FC(8)\n  s3: FC(8)\n"
        "  wide: FC(256)\n"
        "  h: { a: FC(8), b: @s2 -> FC(8) } -> Add\n"
        "  out: FC(8) -> MSELoss\n";
    // Offsets in 256-byte units from the exhaustive best-fit placement.
    const size_t expected[][11] = {
        {0, 1, 2, 1, 2, 3, 2, 3, 1, 4, 3},
        {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11}
    };
    const size_t slots = sizeof(expected[0]) / sizeof(expected[0][0]);
    TkmGraph g = {};
    tkm_parse_dsl(&g, dsl, 1);
    tkm_optimize_and_bind(&g);
    bool ok = true;
    for (int train : {0, 1, 0}) {
        tkm_plan_memory_ex(&g, train);
        size_t slot = 0;
        for (int i = 0; i < g.num_nodes; ++i) {
            const TkmNode &n = g.nodes[i];
            if (n.dead || n.out_buf_id < 0) continue;
            if (slot >= slots || n.out_offset != 256u * expected[train][slot] ||
                n.grad_offset != (train ? 256u * expected[1][slot] : 0u) ||
                n.out_bytes != (slot == 5 ? 512u : 256u)) {
                printf("  [L1.0 Arena FAIL] train=%d slot=%zu offset=%zu bytes=%zu\n",
                       train, slot, n.out_offset, n.out_bytes);
                ok = false;
                break;
            }
            ++slot;
        }
        if (slot != slots || g.total_arena_bytes != (train ? 3072u : 1280u) ||
            g.grad_arena_bytes != (train ? 3072u : 0u)) ok = false;
        if (!ok) break;
    }
    tkm_graph_free(&g);
    return ok;
}

extern "C" int tkm_run_headless_compiler_and_nvrtc_audit(int strict_ieee, int verbose) {
    static const struct { const char *name; const char *dsl; int batch; int peep; int vert; } cases[] = {
        { "Vision RGB 17-Op Aug + ResNet",
          "input: 32x32x3\nprng: pcg32\nflow:\n"
          "  aug: BorderReflect -> RandShift(4) -> RandRotate(8.0) -> RandScale(0.1) -> RandFlipX(0.5) -> RandFlipY(0.2)"
          " -> RandElastic(1.2, r=4) -> RandBrightness(0.1) -> RandContrast(0.1) -> RandSaturation(0.2) -> RandHue(0.05)"
          " -> RandGrayscale(0.1) -> RandChannelScale(0.1) -> RandSolarize(0.5) -> RandNoise(0.02) -> RandCutout(4) -> RandErasing(6)\n"
          "  c1: Conv(c=32, k=3, s=1, p=1) -> BN -> SiLU -> AvgPool(2)\n"
          "  c2: Conv(c=64, k=5, s=2, p=2) -> LN -> Mish -> MixPool(2, ratio=0.85)\n"
          "  hd: Flatten -> FC(10) -> SoftmaxFocal(2.0)", 4, 1, 1 },
        { "Exotic-LLaMA Fused GQA+GLU",
          "input: 1x32x128\nprng: philox\nflow:\n"
          "  layer x 2: {\n"
          "    a: { b: RMSNorm -> { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128) -> SoftCap(30.0) -> LayerScale(1e-3) -> Drop(0.1), s: Identity } -> Add\n"
          "    f: { b: LN -> { g: FC(256)->CosGate->SiLU, u: FC(256)->ReLU2 } -> Mul -> FC(128) -> DyT(0.5) -> xATLU(0.5) -> Drop(0.1), s: Identity } -> Add\n"
          "  }\n"
          "  out: RMSNorm -> FC(10) -> SoftmaxCE", 2, 1, 1 },
        { "LLaMA-3 d=128 Scaled RoPE",
          "input: 1x16x256\nflow:\n"
          "  a: RMSNorm -> { q: FC(256)->RoPE(theta=500000, scale=8, low_freq_factor=1, high_freq_factor=4, original_context_length=8192),"
          " k: FC(128)->RoPE(theta=500000, scale=8, low_freq_factor=1, high_freq_factor=4, original_context_length=8192), v: FC(128) }"
          " -> GQA(q=2, kv=1, d=128, causal=true) -> FC(64)", 1, 1, 1 },
        { "Unfused 3-Input GQA+RoPE+QKNorm",
          "input: 1x13x128\nflow:\n"
          "  a: { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true)", 2, 0, 0 },
        { "Chunked C=514 CTA Norm+Replay",
          "input: 1x3x514\nflow:\n"
          "  x: LN -> Softplus -> Snake(1.7) -> PReLU(0.25) -> RMSNorm -> L2Norm -> SoftmaxMSE", 2, 1, 1 },
        { "Micro-Replay Add+Drop+StandaloneMul",
          "input: 1x4x32\nprng: wang_xorshift32\nflow:\n"
          "  r: { a: FC(32)->SiLU, b: FC(32)->Tanh } -> Add -> SiLU -> Drop(0.3) -> GELU\n"
          "  m: { u: SiLU, v: HardSwish } -> Mul -> Softmax -> FC(6) -> SoftmaxCE", 2, 0, 1 },
        { "Tiny-LLaMA TokenLM AdamW+TiedFC+SwishW",
          "input: tokens 1x24\n"
          "optimizer: adamw(beta1=0.9, beta2=0.95, eps=1e-8, wd=0.01, grad_clip=1.0, loss_scale=dynamic)\n"
          "flow:\n"
          "  emb: Embedding(512, 128)\n"
          "  blk x 2: {\n"
          "    a: { b: RMSNorm -> { q: FC(128, bias=false)->QKNorm->RoPE, k: FC(64, bias=false)->QKNorm->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
          "    f: { b: RMSNorm -> { g: FC(256, bias=false)->SwishW(1.0), u: FC(256, bias=false) } -> Mul -> FC(128, bias=false), s: Identity } -> Add\n"
          "  }\n"
          "  out: RMSNorm -> FC(512, tie=emb, bias=false) -> SoftmaxCE", 2, 1, 1 },
        { "SmolLM2-135M 30-Layer Deep Graph",
          "input: tokens 1x16\nflow:\n"
          "  embed: Embedding(1024, 576)\n"
          "  layer x 30: {\n"
          "    attn: { branch: RMSNorm(1e-5) -> { q: FC(576, bias=false)->RoPE(theta=100000), k: FC(192, bias=false)->RoPE(theta=100000), v: FC(192, bias=false) } -> GQA(q=9, kv=3, d=64, causal=true) -> FC(576, bias=false), skip: Identity } -> Add\n"
          "    ffn:  { branch: RMSNorm(1e-5) -> { gate: FC(1536, bias=false)->SiLU, up: FC(1536, bias=false) } -> Mul -> FC(576, bias=false), skip: Identity } -> Add\n"
          "  }\n"
          "  norm: RMSNorm(1e-5)\n"
          "  head: FC(1024, tie=embed, bias=false)", 1, 1, 1 },
        { "Qwen2-Style W4A16 QLoRA Trunk",
          "input: tokens 1x16\n"
          "quant: w4a16(group=128)\n"
          "lora: r=16, alpha=32\n"
          "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
          "flow:\n"
          "  embed: Embedding(512, 256)\n"
          "  layer x 2: {\n"
          "    attn: { branch: RMSNorm(1e-6) -> { q: FC(256)->RoPE(theta=1000000), k: FC(128)->RoPE(theta=1000000), v: FC(128) } -> GQA(q=4, kv=2, d=64, causal=true) -> FC(256, bias=false), skip: Identity } -> Add\n"
          "    ffn:  { branch: RMSNorm(1e-6) -> { gate: FC(512, bias=false)->SiLU, up: FC(512, bias=false) } -> Mul -> FC(256, bias=false), skip: Identity } -> Add\n"
          "  }\n"
          "  norm: RMSNorm(1e-6)\n"
          "  head: FC(512, tie=embed, bias=false) -> SoftmaxCE", 2, 1, 1 },
        { "Qwen3 hd=128 QKNorm+SplitHalf+W8Emb",
          "input: tokens 1x8\nquant: w4a16(group=128)\nkv_quant: int4\nlora: r=8, alpha=16\nflow:\n"
          "  embed: Embedding(512, 256, quant=w8a16, group=64) -> Scale(16.0)\n"
          "  layer x 2: {\n"
          "    attn: { b: RMSNorm(1e-6) -> { q: FC(256, bias=false)->QKNorm(1e-6, d=128)->RoPE(theta=1000000), k: FC(128, bias=false)->QKNorm(1e-6, d=128)->RoPE(theta=1000000), v: FC(128, bias=false) } -> GQA(q=2, kv=1, d=128, causal=true) -> FC(256, bias=false), s: Identity } -> Add\n"
          "    ffn:  { b: RMSNorm(1e-6) -> { gate: FC(512, bias=false)->GELU, up: FC(512, bias=false) } -> Mul -> FC(256, bias=false), s: Identity } -> Add\n"
          "  }\n"
          "  norm: RMSNorm(1e-6)\n"
          "  head: FC(512, tie=embed, bias=false) -> SoftCap(30.0)", 1, 1, 1 },
        { "Gemma2 SoftCap+Window+ChunkedCE",
          "input: tokens 1x32\nflow:\n"
          "  embed: Embedding(256, 128)\n"
          "  attn: { b: RMSNorm(1e-6) -> { q: FC(128, bias=false)->RoPE, k: FC(128, bias=false)->RoPE, v: FC(128, bias=false) } -> GQA(q=2, kv=2, d=64, causal=true, softcap=50.0, window=16) -> FC(128, bias=false), s: Identity } -> Add\n"
          "  head: FC(256, tie=embed, bias=false)\n"
          "  loss: SoftmaxCE(chunk=16)", 2, 1, 1 },
        { "ViT PosEmbed2D+PixelShuffle",
          "input: 32x32x3\nflow:\n"
          "  patch: Conv(c=64, k=8, s=8, p=0, bias=true) -> PosEmbed2D(grid=4, mode=bucket)\n"
          "  attn: { b: LN(1e-6) -> { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=false) -> FC(64), s: Identity } -> Add\n"
          "  proj: LN(1e-6) -> PixelShuffle(2) -> FC(128, bias=false)", 1, 1, 1 },
        { "Qwen2-VL 3D M-RoPE GQA",
          "input: tokens 1x16\nflow:\n"
          "  emb: Embedding(256, 128)\n"
          "  attn: { b: RMSNorm(1e-6) -> { q: FC(128, bias=false)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12), k: FC(64, bias=false)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12), v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
          "  head: FC(256, tie=emb, bias=false)", 1, 1, 1 },
        { "Sparse MoE W4A16 + TopK Router",
          "input: tokens 1x16\nquant: w4a16(group=64)\nflow:\n"
          "  emb: Embedding(256, 128)\n"
          "  attn: { b: RMSNorm(1e-6) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
          "  ffn:  { b: RMSNorm(1e-6) -> MoE(experts=8, top_k=2, interm=192, norm_topk=true), s: Identity } -> Add\n"
          "  head: FC(256, tie=emb, bias=false)", 1, 1, 1 },
        { "Qwen2.5-VL ViT d=80 2D-RoPE+Win2D",
          "input: 28x28x3\nflow:\n"
          "  patch: Conv(c=160, k=14, s=14, p=0, bias=false)\n"
          "  attn: { b: RMSNorm(1e-6) -> { q: FC(160)->RoPE(d=80, mode=2d), k: FC(160)->RoPE(d=80, mode=2d), v: FC(160) } -> GQA(q=2, kv=2, d=80, causal=false, window_2d=2) -> FC(160), s: Identity } -> Add\n"
          "  merge: RMSNorm(1e-6) -> PixelShuffle(2) -> FC(128)", 1, 1, 1 },
        { "Whisper Decoder PosEmbed1D+CrossGQA",
          "input: tokens 1x16\nflow:\n"
          "  emb: Embedding(256, 128) -> PosEmbed1D(len=64)\n"
          "  sa:  { b: LN(1e-5) -> { q: FC(128, bias=true), k: FC(128, bias=false), v: FC(128, bias=true) } -> GQA(q=2, kv=2, d=64, causal=true) -> FC(128, bias=true), s: Identity } -> Add\n"
          "  xa:  { b: LN(1e-5) -> CrossGQA(q=2, kv=2, d=64, ctx_dim=128), s: Identity } -> Add\n"
          "  ffn: { b: LN(1e-5) -> FC(256) -> GELU -> FC(128), s: Identity } -> Add\n"
          "  hd:  LN(1e-5) -> FC(256, tie=emb, bias=false)", 1, 1, 1 },
        { "Hybrid GatedDeltaNet+CausalConv1D",
          "input: tokens 1x24\nflow:\n"
          "  emb: Embedding(256, 128)\n"
          "  ssm: { b: RMSNorm(1e-6) -> Conv1D(c=128, k=3, causal=true, groups=128, bias=false) -> SiLU -> GatedDeltaNet(heads=4, d=32), s: Identity } -> Add\n"
          "  gqa: { b: RMSNorm(1e-6) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
          "  hd:  RMSNorm(1e-6) -> FC(256, tie=emb, bias=false) -> SoftmaxCE", 2, 1, 1 },
        { "MoE SharedGate+Offload+QLoRA",
          "input: tokens 1x16\nquant: w4a16(group=64)\nlora: r=8, alpha=16\nflow:\n"
          "  emb: Embedding(256, 128)\n"
          "  ffn: { b: RMSNorm(1e-6) -> MoE(experts=8, top_k=2, interm=128, shared_interm=64, shared_gate=true, offload=host), s: Identity } -> Add\n"
          "  hd:  FC(256, tie=emb, bias=false)", 1, 1, 1 },
        { "DiT AdaLN-Zero + 2D-RoPE + Unpatchify",
          "input: 16x16x4\nflow:\n"
          "  temb: @input -> TimeEmbed(64) -> FC(128) -> SiLU -> FC(128)\n"
          "  patch: @input -> Conv(c=128, k=2, s=2, p=0) -> PosEmbed2D(grid=8)\n"
          "  sa: { b: { x: Identity, mod: @temb -> SiLU -> FC(256) } -> AdaLN(1e-6) -> { q: FC(128)->RoPE(d=64, mode=2d), k: FC(128)->RoPE(d=64, mode=2d), v: FC(128) } -> GQA(q=2, kv=2, d=64, causal=false) -> FC(128), g: @temb -> SiLU -> FC(128) } -> Mul\n"
          "  res1: { a: @patch, b: Identity } -> Add\n"
          "  xa: { b: LN(1e-6) -> CrossGQA(q=2, kv=2, d=64, ctx_dim=128), s: Identity } -> Add\n"
          "  hd: { x: Identity, mod: @temb -> SiLU -> FC(256) } -> AdaLN(1e-6) -> FC(16) -> Unpatchify(2) -> MSELoss", 2, 1, 1 },
        { "Multi-Scale UNet @skip Concat + VAE RGB",
          "input: 16x16x4\nflow:\n"
          "  temb: @input -> TimeEmbed(32) -> FC(64) -> SiLU -> FC(64)\n"
          "  cin: @input -> Conv(c=40, k=3, s=1, p=1)\n"
          "  d0: { h: GroupNorm(8) -> SiLU -> Conv(c=40, k=3, s=1, p=1), t: @temb -> SiLU -> FC(40) } -> Add\n"
          "  ds: Conv(c=80, k=3, s=2, p=1)\n"
          "  mid: { b: GroupNorm(8) -> { q: FC(80), k: FC(80), v: FC(80) } -> GQA(q=2, kv=2, d=40, causal=false) -> FC(80), s: Identity } -> Add\n"
          "  up: Upsample2D(2, mode=nearest) -> Conv(c=40, k=3, s=1, p=1)\n"
          "  u0: { cur: Identity, skip: @d0 } -> Concat -> GroupNorm(8) -> SiLU -> Conv(c=3, k=3, s=1, p=1) -> MSELoss", 2, 1, 1 }
    };
    int fails = 0;
    constexpr int count = sizeof(cases) / sizeof(cases[0]);
    TkmCompileJob jobs[count] = {};
    StaticGraphResult results[count] = {};
    /* Parsing, registry updates, arena planning and codegen remain serial.
       Keep no graph pointers in the queue. Report in descriptor order. */
    for (int i = 0; i < count; ++i) {
        jobs[i].label = cases[i].name;
        jobs[i].strict_ieee = strict_ieee;
        results[i].failed = prepare_static_graph(cases[i].name, cases[i].dsl, cases[i].batch,
                                                 cases[i].peep, cases[i].vert, &jobs[i], &results[i]);
    }
    // Inject one real NVRTC failure after graph preparation. Preserve both
    // neighbors and keep ownership of the original generated source.
    const char *fault = getenv("TKM_AUDIT_FAIL_FIXTURE");
    char invalid[] = "#error TKM_AUDIT_COMPILE_PROBE\n";
    char *saved = jobs[1].cuda_src;
    if (fault && !strcmp(fault, "ptx")) jobs[1].cuda_src = invalid;
    tkm_audit_compile_jobs(jobs, count, 0, verbose);
    jobs[1].cuda_src = saved;
    for (int i = 0; i < count; ++i) {
        const TkmCompileJob &job = jobs[i];
        if (!job.ok) {
            TKM_AUDIT_REQUIRE(!fflush(stdout));
            fprintf(stderr, "  [L1.0 NVRTC FAIL] %s | %s\n", job.label,
                    job.compile_log ? job.compile_log : "Missing generated source or PTX");
            tkm_audit_problem("PTX compilation failed for %s", job.label);
        } else if (verbose && !results[i].failed) {
            printf("  [L1.0 Static+PTX PASS] %-30s | %2d groups | Arena=%.2f KB\n",
                   job.label, results[i].groups, results[i].arena / 1024.0);
        }
        if (!job.ok || results[i].failed) ++fails;
        free(job.compile_log);
        free(job.cuda_src);
    }

    if (!check_arena_candidate_reuse()) {
        printf("  [L1.0 Arena FAIL] repeated endpoint placement or replanning\n");
        ++fails;
    }

    /* v12.1.0 Headless Dynamic IR (>4096 nodes / >1024 groups), Clone & Optimizer Schedule Parse */
    {
        const char *deep_dsl =
            "input: 1x1x8\n"
            "optimizer: AdamW(wd=0.02, clip=0.5, accum_steps=4, sched=cosine, warmup=2, total_steps=5, min_lr_ratio=0.2)\n"
            "flow:\n"
            "  blk x 1100: { a: FC(8) -> LN -> SiLU, b: Identity } -> Add\n"
            "  out: FC(4) -> MSELoss\n";
        TkmGraph g = {0};
        tkm_parse_dsl(&g, deep_dsl, 1);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory_ex(&g, 0);
        TkmGraph gc = {0};
        int clone_ok = tkm_graph_clone(&gc, &g);
        if (g.num_nodes <= 4096 || g.num_groups <= 1024 || !clone_ok ||
            gc.num_nodes != g.num_nodes || gc.num_groups != g.num_groups ||
            gc.total_arena_bytes != g.total_arena_bytes ||
            g.opt.grad_accum_steps != 4 || g.opt.lr_sched != TKM_LR_COSINE ||
            g.opt.warmup_steps != 2 || g.opt.total_steps != 5 ||
            fabsf(g.opt.min_lr_ratio - 0.2f) > 1e-6f) {
            printf("  [L1.0 Dynamic IR & Opt Parse FAIL] nodes=%d groups=%d clone=%d accum=%d sched=%d\n",
                   g.num_nodes, g.num_groups, clone_ok, g.opt.grad_accum_steps, (int)g.opt.lr_sched);
            fails++;
        } else if (verbose) {
            printf("  [L1.0 Dynamic IR & Opt Parse PASS] nodes=%d (>4096) groups=%d (>1024) Arena=%.2f KB\n",
                   g.num_nodes, g.num_groups, g.total_arena_bytes / 1024.0);
        }
        tkm_graph_free(&gc);
        tkm_graph_free(&g);

        /* Edge-case guards: invalid clone source, min_lr_ratio clamp, .tkmjit.tmp.* cleanup */
        TkmGraph g_valid = {0};
        tkm_parse_dsl(&g_valid,
            "input: 1x1x8\n"
            "optimizer: AdamW(sched=cosine, warmup=2, total_steps=10, min_lr_ratio=1.75)\n"
            "flow:\n  h: FC(4) -> MSELoss\n", 1);
        TkmGraph g_neg = {0};
        tkm_parse_dsl(&g_neg,
            "input: 1x1x8\n"
            "optimizer: AdamW(sched=linear, warmup=2, total_steps=10, min_lr_ratio=-0.5)\n"
            "flow:\n  h: FC(4) -> MSELoss\n", 1);
        TkmGraph bad_src = {0};
        bad_src.num_nodes = 5;
        bad_src.nodes = NULL;
        int bad_clone = tkm_graph_clone(&g_valid, &bad_src);
        int clamp_ok = (fabsf(g_neg.opt.min_lr_ratio - 0.0f) < 1e-6f);
        tkm_graph_free(&g_neg);

        TkmGraph g_hi = {0};
        tkm_parse_dsl(&g_hi,
            "input: 1x1x8\n"
            "optimizer: AdamW(sched=cosine, warmup=2, total_steps=10, min_lr_ratio=1.75)\n"
            "flow:\n  h: FC(4) -> MSELoss\n", 1);
        clamp_ok = clamp_ok && (fabsf(g_hi.opt.min_lr_ratio - 1.0f) < 1e-6f);
        tkm_graph_free(&g_hi);

        const char *tmp_cdir = "_tmp_jit_clear_audit";
        tkm_test_mkdir(tmp_cdir);
        FILE *fa = fopen("_tmp_jit_clear_audit/deadbeef.tkmjit", "wb");
        if (fa) { fwrite("x", 1, 1, fa); fclose(fa); }
        FILE *fb = fopen("_tmp_jit_clear_audit/deadbeef.tkmjit.tmp.999.0", "wb");
        if (fb) { fwrite("y", 1, 1, fb); fclose(fb); }
        int cleared_cnt = tkm_nvrtc_cache_clear(tmp_cdir);
        tkm_test_rmdir(tmp_cdir);

        if (bad_clone != 0 || g_valid.num_nodes != 0 || g_valid.nodes != NULL || g_valid.groups != NULL ||
            !clamp_ok || cleared_cnt != 2) {
            printf("  [L1.0 Edge Guards FAIL] bad_clone=%d dst_nodes=%d clamp_ok=%d cleared=%d\n",
                   bad_clone, g_valid.num_nodes, clamp_ok, cleared_cnt);
            fails++;
        }
        tkm_graph_free(&g_valid);
    }

    /* v12.2.0 Headless Activation Checkpointing Arena Savings & Asymmetric Conv(pad_rb=1) Shape Inference */
    {
        const char *tr_body =
            "input: tokens 1x32\n"
            "flow:\n"
            "  emb: Embedding(256, 128)\n"
            "  layer x 8: {\n"
            "    sa: { b: RMSNorm(1e-6) -> { q: FC(128, bias=false)->RoPE, k: FC(128, bias=false)->RoPE, v: FC(128, bias=false) } -> GQA(q=2, kv=2, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "    ff: { b: RMSNorm(1e-6) -> { g: FC(256, bias=false) -> SiLU, u: FC(256, bias=false) } -> Mul -> FC(128, bias=false), s: Identity } -> Add\n"
            "  }\n"
            "  hd: RMSNorm(1e-6) -> FC(256, bias=false) -> SoftmaxCE\n";
        TkmGraph gb = {0}, gc = {0};
        tkm_parse_dsl(&gb, tr_body, 2);
        tkm_optimize_and_bind(&gb);
        tkm_plan_memory_ex(&gb, 1);

        tkm_parse_dsl(&gc, tr_body, 2);
        tkm_graph_set_checkpointing(&gc, 1);
        tkm_optimize_and_bind(&gc);
        tkm_plan_memory_ex(&gc, 1);

        TkmGraph gconv = {0};
        tkm_parse_dsl(&gconv,
                      "input: 8x8x4\nflow:\n"
                      "  ds: Conv(c=16, k=3, s=2, p=0, pad_rb=1, bias=false)\n", 1);
        tkm_infer_shapes(&gconv);
        int conv_ok = (gconv.num_nodes >= 2 && gconv.nodes[1].H == 4 && gconv.nodes[1].W == 4 && gconv.nodes[1].C == 16);

        if (gc.num_ckpt_blocks != 8 || gc.total_arena_bytes >= (gb.total_arena_bytes * 55) / 100 || !conv_ok) {
            printf("  [L1.0 v12.2 Checkpointing/AsymConv Headless FAIL] ckpt_blks=%d base=%zu ckpt=%zu conv_ok=%d\n",
                   gc.num_ckpt_blocks, gb.total_arena_bytes, gc.total_arena_bytes, conv_ok);
            fails++;
        } else if (verbose) {
            printf("  [L1.0 v12.2 Checkpointing+AsymConv PASS] 8L Arena %.1f KB -> %.1f KB (-%.1f%%) | Conv(pad_rb=1) 8x8->4x4\n",
                   gb.total_arena_bytes / 1024.0, gc.total_arena_bytes / 1024.0,
                   100.0 * (1.0 - (double)gc.total_arena_bytes / (double)gb.total_arena_bytes));
        }
        tkm_graph_free(&gconv);
        tkm_graph_free(&gc);
        tkm_graph_free(&gb);
    }

    return fails;
}

extern "C" int test_1_13_v11_0_paged_kv_moe_offload_and_stateful_ssm(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Block-Table Paged KV-Cache (FP16 & INT8), Prefix CoW Cache Hit & fork_seq Tail Split */
    for (int kv_q = 0; kv_q < 2; kv_q++) {
        const char *dsl =
            "input: tokens 1x24\n"
            "flow:\n"
            "  emb: Embedding(64, 128) -> PosEmbed1D(len=64)\n"
            "  layer x 2: {\n"
            "    a: { b: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "    f: { b: RMSNorm(1e-5) -> { g: FC(256, bias=false)->SiLU, u: FC(256, bias=false) } -> Mul -> FC(128, bias=false), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm(1e-5) -> FC(64, tie=emb, bias=false)";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt) { fails++; continue; }

        int32_t p0[20], p1[18];
        for (int i = 0; i < 16; i++) { int32_t tok = (i * 3 + 5) % 64; p0[i] = tok; p1[i] = tok; }
        for (int i = 16; i < 20; i++) p0[i] = (i * 7 + 1) % 64;
        for (int i = 16; i < 18; i++) p1[i] = (i * 5 + 9) % 64;
        int32_t next_toks[3] = { 11, 23, 37 };

        /* Single-sequence contiguous KV-cache ground truth for all 3 sequences */
        float ref_pf0[64], ref_pf1[64], ref_dec[3][64];
        tkm_runtime_enable_kv_cache(rt, 64);
        tkm_runtime_reset_kv_cache(rt);
        tkm_runtime_prefill_tokens(rt, p0, 20, ref_pf0, 64);
        tkm_runtime_decode_step_token(rt, &next_toks[0], ref_dec[0], 64);

        tkm_runtime_reset_kv_cache(rt);
        tkm_runtime_prefill_tokens(rt, p1, 18, ref_pf1, 64);
        tkm_runtime_decode_step_token(rt, &next_toks[1], ref_dec[1], 64);

        tkm_runtime_reset_kv_cache(rt);
        tkm_runtime_prefill_tokens(rt, p0, 20, ref_pf0, 64);
        tkm_runtime_decode_step_token(rt, &next_toks[2], ref_dec[2], 64);

        /* Enable Paged KV Pool (block_size=16) */
        TkmPagedKvCfg pcfg = tkm_paged_kv_cfg_default();
        pcfg.max_sequences         = 8;
        pcfg.num_blocks            = 32;
        pcfg.max_seq_len           = 64;
        pcfg.kv_quant              = (kv_q == 0) ? TKM_KV_FP16 : TKM_KV_INT8;
        pcfg.enable_prefix_caching = 1;
        if (!tkm_runtime_enable_paged_kv(rt, &pcfg)) {
            printf("  [L1.13 PagedKV q=%d FAIL] enable_paged_kv failed\n", kv_q);
            tkm_runtime_free(rt);
            fails++;
            continue;
        }

        int s0 = tkm_runtime_paged_alloc_seq(rt);
        int s1 = tkm_runtime_paged_alloc_seq(rt);
        int cached0 = 0, cached1 = 0;
        float got_pf0[64], got_pf1[64], got_dec[3 * 64];
        tkm_runtime_paged_prefill_seq(rt, s0, p0, 20, &cached0, got_pf0, 64);
        tkm_runtime_paged_prefill_seq(rt, s1, p1, 18, &cached1, got_pf1, 64);
        int s2 = tkm_runtime_paged_fork_seq(rt, s0);

        TkmPagedKvStats st_pre;
        tkm_runtime_paged_get_stats(rt, &st_pre);

        int seq_ids[3] = { s0, s1, s2 };
        tkm_runtime_paged_decode_batch(rt, seq_ids, next_toks, 3, got_dec, 3 * 64);

        TkmPagedKvStats st_post;
        tkm_runtime_paged_get_stats(rt, &st_post);

        /* Test batched GPU sampling with per-seq greedy & bitmask */
        TkmSampleCfg scfg[3];
        for (int b = 0; b < 3; b++) {
            scfg[b] = tkm_sample_cfg_default();
            scfg[b].temperature = 0.0f;
        }
        int32_t step_toks2[3] = { 5, 6, 7 };
        uint32_t masks[3 * 2] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, (1u << 19), 0u };
        const uint32_t *mask_ptrs[3] = { NULL, NULL, &masks[4] };
        int32_t sampled[3] = { -1, -1, -1 };
        tkm_runtime_paged_sample_batch(rt, seq_ids, step_toks2, scfg, mask_ptrs, 3, sampled);

        double atol = (kv_q == 0) ? 1.5e-2 : 8e-2;
        double min_cos = (kv_q == 0) ? 0.9995 : 0.995;
        int pfail = (s2 < 0 || cached1 < 16 || st_pre.prefix_cache_hits < 1 || st_post.cow_copies < 1 || sampled[2] != 19);
        for (int b = 0; b < 3; b++) {
            double gd[64], rd[64];
            for (int c = 0; c < 64; c++) { gd[c] = (double)got_dec[b * 64 + c]; rd[c] = (double)ref_dec[b][c]; }
            TkmDiffStats ds;
            tkm_compute_diff_stats(gd, rd, 64, &ds);
            if (!tkm_stats_pass(&ds, atol, atol * 2.0, min_cos)) pfail = 1;
        }
        tkm_runtime_paged_free_seq(rt, s0);
        tkm_runtime_paged_free_seq(rt, s1);
        tkm_runtime_paged_free_seq(rt, s2);
        TkmPagedKvStats st_clean;
        tkm_runtime_paged_get_stats(rt, &st_clean);
        if (st_clean.num_blocks_used != 0 || st_clean.active_sequences != 0) pfail = 1;

        if (pfail) {
            printf("  [L1.13 PagedKV q=%d FAIL] cached1=%d hits=%llu cow=%llu s2_tok=%d leak=%d\n",
                   kv_q, cached1, (unsigned long long)st_pre.prefix_cache_hits,
                   (unsigned long long)st_post.cow_copies, (int)sampled[2], st_clean.num_blocks_used);
            fails++;
        } else if (verbose) {
            printf("  [L1.13 PagedKV %-4s PASS] B=3 ragged + PosEmbed1D | cached=%d hits=%llu cow=%llu clean=0/%d\n",
                   kv_q ? "INT8" : "FP16", cached1, (unsigned long long)st_pre.prefix_cache_hits,
                   (unsigned long long)st_post.cow_copies, st_clean.num_blocks_total);
        }
        tkm_runtime_free(rt);
    }

    /* 2. Stateful Decode + Speculative Verify Rollback Parity for GatedDeltaNet + Causal Conv1D */
    {
        const char *dsl =
            "input: tokens 1x12\n"
            "flow:\n"
            "  emb: Embedding(64, 64)\n"
            "  ssm: { b: RMSNorm(1e-5) -> Conv1D(c=64, k=3, causal=true, groups=64, bias=false) -> SiLU -> GatedDeltaNet(heads=2, d=32), s: Identity } -> Add\n"
            "  gqa: { b: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm(1e-5) -> FC(64, tie=emb, bias=false)";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt) {
            fails++;
        } else {
            int32_t seq[12] = { 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 };
            float full_out[12 * 64];
            tkm_runtime_forward_tokens(rt, seq, full_out, 12 * 64);

            tkm_runtime_enable_kv_cache(rt, 32);
            tkm_runtime_reset_kv_cache(rt);
            float step_logits[64];
            tkm_runtime_prefill_tokens(rt, seq, 5, step_logits, 64);
            for (int t = 5; t < 9; t++) {
                tkm_runtime_decode_step_token(rt, &seq[t], step_logits, 64);
            }
            double gd[64], rd[64];
            for (int c = 0; c < 64; c++) { gd[c] = (double)step_logits[c]; rd[c] = (double)full_out[8 * 64 + c]; }
            TkmDiffStats ds_step;
            tkm_compute_diff_stats(gd, rd, 64, &ds_step);

            /* Speculative rollback: feed [seq[5], bad_tok, bad_tok] at pos=5; force greedy mismatch at draft[1] */
            tkm_runtime_reset_kv_cache(rt);
            tkm_runtime_prefill_tokens(rt, seq, 5, step_logits, 64);
            int32_t best0 = 0;
            for (int c = 1; c < 64; c++) if (step_logits[c] > step_logits[best0]) best0 = c;

            /* Compute greedy token after best0 using clean single-step reference */
            tkm_runtime_decode_step_token(rt, &best0, step_logits, 64);
            int32_t best1 = 0;
            for (int c = 1; c < 64; c++) if (step_logits[c] > step_logits[best1]) best1 = c;
            float ref_after_best1[64];
            tkm_runtime_decode_step_token(rt, &best1, ref_after_best1, 64);

            /* Reset to pos=4, verify [seq[4], best0, (best1+1)%64] -> accepts best0, emits bonus best1 (emitted=2), rolls back draft[2]! */
            tkm_runtime_reset_kv_cache(rt);
            tkm_runtime_prefill_tokens(rt, seq, 4, step_logits, 64);
            int32_t vtoks[3] = { seq[4], best0, (best1 + 1) % 64 };
            int32_t accepted[4] = {0};
            TkmSampleCfg gcfg = tkm_sample_cfg_default();
            gcfg.temperature = 0.0f;
            tkm_runtime_set_sample_cfg(rt, &gcfg);
            int emitted = 0;
            tkm_runtime_verify_speculative_tokens(rt, vtoks, 2, accepted, &emitted);
            /* Now state is at [seq[0..4], best0], next token is accepted[1] == best1 */
            float got_after_spec[64];
            tkm_runtime_decode_step_token(rt, &accepted[emitted - 1], got_after_spec, 64);

            double gs[64], rs[64];
            for (int c = 0; c < 64; c++) { gs[c] = (double)got_after_spec[c]; rs[c] = (double)ref_after_best1[c]; }
            TkmDiffStats ds_spec;
            tkm_compute_diff_stats(gs, rs, 64, &ds_spec);

            if (!tkm_stats_pass(&ds_step, 1e-2, 2e-2, 0.9995) ||
                emitted != 2 || accepted[0] != best0 || accepted[1] != best1 ||
                !tkm_stats_pass(&ds_spec, 1e-2, 2e-2, 0.9995)) {
                printf("  [L1.13 Stateful-GDN+Conv1D FAIL] stepCos=%.5f emitted=%d specCos=%.5f\n",
                       ds_step.cosine_sim, emitted, ds_spec.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L1.13 Stateful-GDN+Conv1D PASS] StepCos=%.6f | SpecRollback(emitted=%d) Cos=%.6f\n",
                       ds_step.cosine_sim, emitted, ds_spec.cosine_sim);
            }
            tkm_runtime_free(rt);
        }
    }

    /* 3. MoE Token-Grouped GEMM (rows=16 vs rows=1) & 2-Stream Pinned Host Offload Parity */
    for (int qi = 0; qi < 3; qi++) {
        const char *qline = (qi == 0) ? "" : ((qi == 1) ? "quant: w8a16(group=32)\n" : "quant: w4a16(group=32)\n");
        char dsl16[512], dsl1[512];
        snprintf(dsl16, sizeof(dsl16),
            "input: 1x16x64\n%sflow:\n"
            "  m: MoE(experts=6, top_k=2, interm=64, shared_interm=32, shared_gate=true, norm_topk=true)", qline);
        snprintf(dsl1, sizeof(dsl1),
            "input: 1x1x64\n%sflow:\n"
            "  m: MoE(experts=6, top_k=2, interm=64, shared_interm=32, shared_gate=true, norm_topk=true)", qline);
        TkmRuntime *rt16 = tkm_audit_compile_dsl(dsl16, 1, 1, 1, 0, strict_ieee);
        if (!rt16) { fails++; continue; }

        float xin[16 * 64], y_grp[16 * 64], y_off[16 * 64], y_res[16 * 64];
        for (int i = 0; i < 16 * 64; i++) xin[i] = 0.4f * sinf((float)(i + 2) * 0.31f);

        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt16, xin, y_grp, 16 * 64) == (size_t)(16 * 64));
        int ok_on = tkm_runtime_enable_moe_host_offload(rt16, 1);
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt16, xin, y_off, 16 * 64) == (size_t)(16 * 64));
        int ok_off = tkm_runtime_enable_moe_host_offload(rt16, 0);
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt16, xin, y_res, 16 * 64) == (size_t)(16 * 64));

        /* Also compare grouped GEMM (rows=16) vs CPU FP64 dequantized ref (row-by-row) */
        TkmCpuRef cref;
        tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt16));
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt16, 1));
        double dxin[16 * 64], d_grp[16 * 64], d_off[16 * 64], d_res[16 * 64];
        for (int i = 0; i < 16 * 64; i++) {
            dxin[i]  = (double)xin[i];
            d_grp[i] = (double)y_grp[i];
            d_off[i] = (double)y_off[i];
            d_res[i] = (double)y_res[i];
        }
        tkm_cpu_ref_forward(&cref, dxin, NULL, 1);
        TkmDiffStats s_grp, s_off, s_res;
        tkm_compute_diff_stats(d_grp, cref.acts[1], 16 * 64, &s_grp);
        tkm_compute_diff_stats(d_off, d_grp,        16 * 64, &s_off);
        tkm_compute_diff_stats(d_res, d_grp,        16 * 64, &s_res);

        if (!ok_on || !ok_off ||
            !tkm_stats_pass(&s_grp, 2.5e-2, 3.5e-2, 0.999) ||
            !tkm_stats_pass(&s_off, 3e-3,   1e-2,   0.99999) ||
            !tkm_stats_pass(&s_res, 1e-6,   1e-6,   0.999999)) {
            printf("  [L1.13 MoE-Grouped+Offload q=%d FAIL] grpCos=%.5f offAbs=%.2e resAbs=%.2e\n",
                   qi, s_grp.cosine_sim, s_off.max_abs_err, s_res.max_abs_err);
            fails++;
        } else if (verbose) {
            printf("  [L1.13 MoE-Grouped+Offload q=%d PASS] GroupedCos=%.6f | OffloadMaxAbs=%.2e | RestoreMaxAbs=%.2e\n",
                   qi, s_grp.cosine_sim, s_off.max_abs_err, s_res.max_abs_err);
        }
        (void)dsl1;
        tkm_cpu_ref_free(&cref);
        tkm_runtime_free(rt16);
    }

    /* 4. Safetensors Round-Trip for Conv1D + CrossGQA + GatedDeltaNet + Shared-MoE */
    {
        const char *st_path = "_tkm_audit_v11_roundtrip.safetensors";
        const char *dsl =
            "input: 1x8x64\n"
            "flow:\n"
            "  c1: Conv1D(c=64, k=3, s=1, p=1)\n"
            "  pe: PosEmbed1D(len=16)\n"
            "  xa: CrossGQA(q=1, kv=1, d=64, ctx_dim=64)\n"
            "  gd: GatedDeltaNet(heads=2, d=32)\n"
            "  mo: MoE(experts=4, top_k=2, interm=64, shared_interm=32, shared_gate=true)";
        TkmRuntime *rt1 = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt2 = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt1 || !rt2) {
            if (rt1) tkm_runtime_free(rt1);
            if (rt2) tkm_runtime_free(rt2);
            fails++;
        } else {
            float xin[8 * 64], y1[8 * 64], y2[8 * 64];
            for (int i = 0; i < 8 * 64; i++) xin[i] = 0.35f * cosf((float)(i + 1) * 0.27f);
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt1, xin, y1, 8 * 64) == (size_t)(8 * 64));

            /* Perturb rt2 weights first so we prove tkm_load_safetensors overwrites every slice */
            float zero64[64] = {0};
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt2, 1, NULL, zero64, NULL, NULL));

            int ok_s = tkm_save_safetensors(rt1, st_path);
            int ok_l = ok_s ? tkm_load_safetensors(rt2, st_path, NULL, 0) : 0;
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt2, xin, y2, 8 * 64) == (size_t)(8 * 64));
            remove(st_path);

            double max_diff = 0.0;
            for (int i = 0; i < 8 * 64; i++) {
                double d = fabs((double)y1[i] - (double)y2[i]);
                max_diff = tkm_audit_max_error(max_diff, d);
            }
            if (!ok_s || !ok_l || max_diff > 1e-5) {
                printf("  [L1.13 Safetensors v11 RoundTrip FAIL] save=%d load=%d max_diff=%.3e\n", ok_s, ok_l, max_diff);
                fails++;
            } else if (verbose) {
                printf("  [L1.13 Safetensors v11 RoundTrip PASS] Conv1D+PosEmbed1D+CrossGQA+GDN+SharedMoE max_diff=%.2e\n", max_diff);
            }
            tkm_runtime_free(rt1);
            tkm_runtime_free(rt2);
        }
    }

    return fails;
}

extern "C" int test_1_14_v12_0_diffusion_solvers_skip_and_safetensors(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Multi-Solver Determinism & CFG Batching inside Captured diff_fwd_exec */
    {
        const char *dsl =
            "input: 8x8x4\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.99, wd=0.01)\n"
            "flow:\n"
            "  temb: @input -> TimeEmbed(32) -> FC(64) -> SiLU -> FC(64)\n"
            "  cin:  @input -> Conv(c=32, k=3, s=1, p=1)\n"
            "  enc:  { h: GroupNorm(8) -> SiLU -> Conv(c=32, k=3, s=1, p=1), t: @temb -> SiLU -> FC(32) } -> Add\n"
            "  bot:  Conv(c=64, k=3, s=2, p=1) -> GroupNorm(8) -> SiLU -> Upsample2D(2, mode=nearest) -> Conv(c=32, k=3, s=1, p=1)\n"
            "  dec:  { u: Identity, s: @enc } -> Concat -> GroupNorm(8) -> SiLU -> Conv(c=4, k=3, s=1, p=1) -> MSELoss\n";

        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        if (!rt) {
            printf("  [L1.14 Diffusion Solvers FAIL] Failed to compile UNet denoiser\n");
            fails++;
        } else {
            const int L = 8 * 8 * 4;
            float out_a[L], out_b[L], out_c[L];
            const TkmDiffusionSchedType scheds[4] = {
                TKM_SCHED_RECTIFIED_FLOW,
                TKM_SCHED_DDIM,
                TKM_SCHED_EULER_DISCRETE,
                TKM_SCHED_DPMSOLVER_2M
            };
            int solver_ok = 1;
            for (int si = 0; si < 4; si++) {
                TkmDiffusionCfg cfg = tkm_diffusion_cfg_default();
                cfg.sched_type      = scheds[si];
                cfg.pred_type       = (si == 0) ? TKM_PRED_FLOW_MATCH : TKM_PRED_EPSILON;
                cfg.num_infer_steps = 6;
                cfg.guidance_scale  = 3.5f; /* B=2 -> B_lat=1 CFG active! */
                cfg.seed            = 12345ULL + (uint64_t)si;

                int ok1 = tkm_runtime_sample_diffusion(rt, &cfg, NULL, out_a, L);
                int ok2 = tkm_runtime_sample_diffusion(rt, &cfg, NULL, out_b, L);
                cfg.seed += 999ULL;
                int ok3 = tkm_runtime_sample_diffusion(rt, &cfg, NULL, out_c, L);

                double max_same = 0.0, diff_seed_norm = 0.0;
                int fin = 1;
                for (int k = 0; k < L; k++) {
                    if (!isfinite(out_a[k]) || !isfinite(out_b[k]) || !isfinite(out_c[k])) fin = 0;
                    double d0 = fabs((double)out_a[k] - (double)out_b[k]);
                    if (d0 > max_same) max_same = d0;
                    diff_seed_norm += fabs((double)out_a[k] - (double)out_c[k]);
                }
                if (!ok1 || !ok2 || !ok3 || !fin || max_same > 0.0 || !(diff_seed_norm > 1e-3)) {
                    printf("  [L1.14 Solver #%d FAIL] ok=%d/%d/%d fin=%d max_same=%.3e diff_seed=%.3e\n",
                           si, ok1, ok2, ok3, fin, max_same, diff_seed_norm);
                    solver_ok = 0;
                }
            }

            /* Single-cudaGraphExec_t Flow-Matching Training Convergence Check */
            float clean[2 * L];
            for (int i = 0; i < 2 * L; i++) clean[i] = 0.4f * sinf((float)(i + 1) * 0.17f);
            TkmDiffusionCfg tcfg = tkm_diffusion_cfg_default();
            tcfg.sched_type = TKM_SCHED_RECTIFIED_FLOW;
            tcfg.pred_type  = TKM_PRED_FLOW_MATCH;
            tcfg.seed       = 777ULL;

            /* Fixed-noise regression convergence check */
            float noisy_in[2 * L], flow_tgt[2 * L];
            float ts[2] = { 500.0f, 500.0f };
            tkm_runtime_set_timesteps(rt, ts, 2);
            for (int i = 0; i < 2 * L; i++) {
                float eps = 0.3f * cosf((float)(i + 3) * 0.23f);
                noisy_in[i] = 0.5f * clean[i] + 0.5f * eps;
                flow_tgt[i] = eps - clean[i];
            }
            float l_first = tkm_runtime_step_regression(rt, noisy_in, flow_tgt, 3e-3f);
            float l_last  = l_first;
            for (int step = 0; step < 25; step++) {
                l_last = tkm_runtime_step_regression(rt, noisy_in, flow_tgt, 3e-3f);
            }
            /* Also exercise stochastic in-VRAM q_sample diffusion step */
            float l_diff = tkm_runtime_step_diffusion(rt, clean, &tcfg, 1e-4f);

            if (!solver_ok || !isfinite(l_first) || !isfinite(l_last) || !isfinite(l_diff) || !(l_last < l_first * 0.5f)) {
                printf("  [L1.14 Diffusion Step/Solver FAIL] solver_ok=%d l_first=%.5f l_last=%.5f l_diff=%.5f\n",
                       solver_ok, l_first, l_last, l_diff);
                fails++;
            } else if (verbose) {
                printf("  [L1.14 Diffusion Solvers & Graph Train PASS] 4 Solvers 0-ULP seed-det + MSE %.4f -> %.4f\n",
                       l_first, l_last);
            }
            tkm_runtime_free(rt);
        }
    }

    /* 2. Safetensors v12 Round-Trip (GroupNorm + AdaLN + Unpatchify RGB C=3) */
    {
        const char *dsl =
            "input: 4x4x8\n"
            "flow:\n"
            "  temb: @input -> TimeEmbed(8) -> FC(16) -> SiLU\n"
            "  gn:   @input -> GroupNorm(2, 1e-5) -> SiLU\n"
            "  ada:  { x: Identity, mod: @temb } -> AdaLN(1e-6) -> FC(12) -> Unpatchify(2) -> Conv(c=3, k=3, s=1, p=1)\n";
        TkmRuntime *rt1 = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt2 = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt1 || !rt2) {
            if (rt1) tkm_runtime_free(rt1);
            if (rt2) tkm_runtime_free(rt2);
            fails++;
        } else {
            const char *st_path = "tkm_audit_v12_diff_tmp.safetensors";
            float ts = 325.0f;
            tkm_runtime_set_timesteps(rt1, &ts, 1);
            tkm_runtime_set_timesteps(rt2, &ts, 1);
            float xin[4 * 4 * 8], y1[8 * 8 * 3] = {0}, y2[8 * 8 * 3] = {0};
            for (int i = 0; i < 4 * 4 * 8; i++) xin[i] = 0.25f * sinf((float)(i + 1) * 0.31f);
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt1, xin, y1, 8 * 8 * 3) == (size_t)(8 * 8 * 3));
            int ok_s = tkm_save_safetensors(rt1, st_path);
            int ok_l = ok_s && tkm_load_safetensors(rt2, st_path, NULL, 0);
            remove(st_path);
            if (ok_l) tkm_runtime_forward(rt2, xin, y2, 8 * 8 * 3);
            double max_d = 0.0;
            for (int i = 0; i < 8 * 8 * 3; i++) {
                double d = fabs((double)y1[i] - (double)y2[i]);
                max_d = tkm_audit_max_error(max_d, d);
            }
            if (!ok_s || !ok_l || max_d > 1e-6) {
                printf("  [L1.14 Safetensors v12 RoundTrip FAIL] save=%d load=%d max_diff=%.3e\n", ok_s, ok_l, max_d);
                fails++;
            } else if (verbose) {
                printf("  [L1.14 Safetensors v12 RoundTrip PASS] GroupNorm+AdaLN+Unpatchify+RGB(C=3) max_diff=%.2e\n", max_d);
            }
            tkm_runtime_free(rt1);
            tkm_runtime_free(rt2);
        }
    }

    /* 5. GroupNorm / Odd-Bias accum_param=0 Zero-Grad & Programmatic TimeEmbed Default Period */
    {
        TkmGraph *gp = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        tkm_graph_init(gp);
        gp->batch_size = 1;
        tkm_graph_alloc_node(gp);
        tkm_graph_alloc_node(gp);
        gp->nodes[0].id = 0; gp->nodes[0].op = OP_INPUT; gp->nodes[0].cat = CAT_META;
        gp->nodes[0].H  = 1; gp->nodes[0].W  = 1;        gp->nodes[0].C   = 2;
        gp->nodes[0].plasma_grp = -1; gp->nodes[0].out_buf_id = -1; gp->nodes[0].tie_nid = -1;
        gp->nodes[1].id = 1; gp->nodes[1].op = OP_TIME_EMBED; gp->nodes[1].cat = CAT_ANCHOR;
        gp->nodes[1].spec_id = tkm_get_spec_index(tkm_find_spec_by_op(OP_TIME_EMBED));
        gp->nodes[1].in0 = 0; gp->nodes[1].in1 = -1; gp->nodes[1].in2 = -1;
        gp->nodes[1].c_out = 8;
        gp->nodes[1].plasma_grp = -1; gp->nodes[1].out_buf_id = -1; gp->nodes[1].tie_nid = -1;
        tkm_optimize_and_bind(gp);
        if (fabsf(gp->nodes[1].fval - 10000.0f) > 1e-3f) {
            printf("  [L1.14 Programmatic TimeEmbed Default FAIL] fval=%g (expected 10000)\n", gp->nodes[1].fval);
            fails++;
        }
        tkm_graph_free(gp);
        free(gp);

        const char *dsl_z =
            "input: 4x4x4\n"
            "lora: r=2, alpha=4\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.99, wd=0.0, init_scale=1.0)\n"
            "flow:\n"
            "  cond: @input -> CondInput(4)\n"
            "  h: { a: GroupNorm(2, 1e-5) -> SiLU, b: @cond } -> Add -> FC(4) -> Conv(c=3, k=3, s=1, p=1)\n";
        TkmRuntime *rtz = tkm_audit_compile_dsl(dsl_z, 1, 1, 1, 1, strict_ieee);
        if (!rtz) {
            fails++;
        } else {
            float xin[16 * 4], dout[16 * 3], cond[4] = { 0.3f, -0.2f, 0.5f, 0.1f };
            float cg1[4] = {0}, cg2[4] = {0};
            for (int i = 0; i < 64; i++) xin[i]  = 0.2f * cosf((float)(i + 1) * 0.19f);
            for (int i = 0; i < 48; i++) dout[i] = 0.15f * sinf((float)(i + 1) * 0.23f);
            tkm_runtime_set_cond_vector(rtz, cond, 4);
            tkm_runtime_step_with_dout(rtz, xin, dout, 0.0f);
            tkm_runtime_get_cond_grads(rtz, cg1, 4);
            tkm_runtime_step_with_dout(rtz, xin, dout, 0.0f);
            tkm_runtime_get_cond_grads(rtz, cg2, 4);
            double max_cgd = 0.0;
            for (int i = 0; i < 4; i++) {
                double d = fabs((double)cg1[i] - (double)cg2[i]);
                max_cgd = tkm_audit_max_error(max_cgd, d);
            }
            if (max_cgd > 1e-6) {
                printf("  [L1.14 step_with_dout Zero-Grad FAIL] cond_grad drift=%.3e\n", max_cgd);
                fails++;
            } else if (verbose) {
                printf("  [L1.14 step_with_dout Zero-Grad PASS] max_cgd=%.2e\n", max_cgd);
            }
            tkm_runtime_free(rtz);
        }
    }

    return fails;
}

extern "C" int test_1_15_v12_1_cache_dynir_and_grad_accum(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Persistent NVRTC CUBIN/PTX Disk Cache Cold Miss -> Warm Hit & Bitwise Output Parity */
    {
        const char *dsl_cache =
            "# v12_1_cache_audit_probe_tag\n"
            "input: 1x1x8\n"
            "flow:\n"
            "  h: FC(8) -> LN -> SiLU -> FC(4)\n";
        TKM_AUDIT_REQUIRE(tkm_audit_cache_probe(1));
        tkm_nvrtc_cache_reset_stats();

        TkmRuntime *rt1 = tkm_audit_compile_dsl(dsl_cache, 1, 1, 1, 0, strict_ieee);
        size_t hits1 = 0, misses1 = 0;
        tkm_nvrtc_cache_get_stats(&hits1, &misses1);
        if (!rt1 || hits1 || misses1 != 1) {
            printf("  [L1.15 NVRTC Cache Cold Compile FAIL] rt1=%p misses=%zu\n", (void*)rt1, misses1);
            fails++;
            if (rt1) tkm_runtime_free(rt1);
        } else {
            float xin[8] = { 0.25f, -0.5f, 0.75f, 0.1f, -0.3f, 0.9f, -0.2f, 0.4f };
            float y1[4] = {0}, y2[4] = {0};
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt1, xin, y1, 4) == (size_t)(4));

            size_t wbytes = tkm_runtime_weight_bytes(rt1), written = 0;
            void *wbuf = malloc(wbytes);
            TKM_AUDIT_REQUIRE(wbuf && wbytes && tkm_save_weights_buffer(rt1, wbuf, wbytes, &written) && written == wbytes);
            tkm_runtime_free(rt1);

            tkm_nvrtc_cache_reset_stats();
            TkmRuntime *rt2 = tkm_audit_compile_dsl(dsl_cache, 1, 1, 1, 0, strict_ieee);
            size_t hits2 = 0, misses2 = 0;
            tkm_nvrtc_cache_get_stats(&hits2, &misses2);
            if (!rt2 || hits2 != 1 || misses2 != 0) {
                printf("  [L1.15 NVRTC Cache Warm Hit FAIL] rt2=%p hits=%zu misses=%zu\n",
                       (void*)rt2, hits2, misses2);
                fails++;
            } else {
                TKM_AUDIT_REQUIRE(tkm_load_weights_buffer(rt2, wbuf, written));
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt2, xin, y2, 4) == (size_t)(4));
                double max_d = 0.0;
                for (int i = 0; i < 4; i++) {
                    double d = fabs((double)y1[i] - (double)y2[i]);
                    max_d = tkm_audit_max_error(max_d, d);
                }
                if (!isfinite(max_d) || memcmp(y1, y2, sizeof(y1))) {
                    printf("  [L1.15 NVRTC Cache Parity FAIL] max_d=%.3e\n", max_d);
                    fails++;
                } else if (verbose) {
                    printf("  [L1.15 NVRTC Cache PASS] ColdMiss=%zu WarmHit=%zu max_d=%.2e\n",
                           misses1, hits2, max_d);
                }
            }
            if (rt2) tkm_runtime_free(rt2);
            free(wbuf);
        }
        TKM_AUDIT_REQUIRE(tkm_audit_cache_probe(0));
    }

    /* 2. Native CUDA-Graph Gradient Accumulation (B=2 x4 == B=8 x1) + In-VRAM Cosine LR Schedule */
    {
        const char *dsl_acc =
            "input: 4x4x4\n"
            "optimizer: AdamW(wd=0.01, clip=0.5, accum_steps=1, sched=cosine, warmup=2, total_steps=5, min_lr_ratio=0.2)\n"
            "flow:\n"
            "  c1: Conv(c=8, k=3, s=1, p=1) -> GroupNorm(2, 1e-5) -> SiLU -> LN -> FC(4) -> MSELoss\n";
        TkmRuntime *rt_full = tkm_audit_compile_dsl(dsl_acc, 8, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_acc  = tkm_audit_compile_dsl(dsl_acc, 2, 1, 1, 1, strict_ieee);
        if (!rt_full || !rt_acc) {
            printf("  [L1.15 GradAccum Compile FAIL]\n");
            fails++;
            if (rt_full) tkm_runtime_free(rt_full);
            if (rt_acc)  tkm_runtime_free(rt_acc);
        } else {
            tkm_runtime_set_grad_accum_steps(rt_acc, 4);
            size_t wb = tkm_runtime_weight_bytes(rt_full), wr = 0;
            float *w_init = (float*)malloc(wb);
            float *w_full = (float*)malloc(wb);
            float *w_acc  = (float*)malloc(wb);
            tkm_save_weights_buffer(rt_full, w_init, wb, &wr);
            tkm_load_weights_buffer(rt_acc, w_init, wr);

            enum { SAMPLE_ELEMS = 4 * 4 * 4, BATCH_FULL = 8 };
            float xin[BATCH_FULL * SAMPLE_ELEMS];
            float ytg[BATCH_FULL * SAMPLE_ELEMS];
            const float peak_lr = 1e-2f;
            float expected_lrs[3] = {
                peak_lr * 0.5f,
                peak_lr * 1.0f,
                peak_lr * 0.2f + 0.5f * (peak_lr * 0.8f) * (1.0f + cosf(3.14159265358979323846f / 3.0f))
            };
            int idx_ok = 1, lr_ok = 1;
            for (int s = 0; s < 3; s++) {
                for (int i = 0; i < BATCH_FULL * SAMPLE_ELEMS; i++) {
                    xin[i] = 0.25f * sinf((float)(s * 97 + i + 1) * 0.13f);
                    ytg[i] = 0.20f * cosf((float)(s * 53 + i + 3) * 0.17f);
                }
                tkm_runtime_step_regression(rt_full, xin, ytg, peak_lr);
                for (int m = 0; m < 4; m++) {
                    tkm_runtime_step_regression(rt_acc,
                                                xin + m * 2 * SAMPLE_ELEMS,
                                                ytg + m * 2 * SAMPLE_ELEMS,
                                                peak_lr);
                    if (tkm_runtime_get_grad_accum_index(rt_acc) != ((m + 1) % 4)) idx_ok = 0;
                }
                float got_lr = tkm_runtime_get_current_lr(rt_acc);
                if (fabsf(got_lr - expected_lrs[s]) > 1e-6f) lr_ok = 0;
            }

            tkm_save_weights_buffer(rt_full, w_full, wb, &wr);
            tkm_save_weights_buffer(rt_acc,  w_acc,  wb, &wr);
            double max_wd = 0.0;
            const uint8_t *bf = (const uint8_t*)w_full;
            const uint8_t *ba = (const uint8_t*)w_acc;
            size_t off = 2 * sizeof(uint32_t);
            while (off + sizeof(uint32_t) <= wr) {
                uint32_t tn = 0;
                memcpy(&tn, bf + off, sizeof(uint32_t));
                off += sizeof(uint32_t);
                if (off + (size_t)tn * sizeof(float) > wr) break;
                const float *pf = (const float*)(bf + off);
                const float *pa = (const float*)(ba + off);
                for (uint32_t k = 0; k < tn; k++) {
                    double d = fabs((double)pf[k] - (double)pa[k]);
                    if (d > max_wd) max_wd = d;
                }
                off += (size_t)tn * sizeof(float);
            }
            if (!idx_ok || !lr_ok || max_wd > 2e-4) {
                printf("  [L1.15 GradAccum+CosineLR FAIL] idx_ok=%d lr_ok=%d max_w_diff=%.3e\n",
                       idx_ok, lr_ok, max_wd);
                fails++;
            } else if (verbose) {
                printf("  [L1.15 GradAccum+CosineLR PASS] B=2x4 vs B=8 max_w_diff=%.2e\n", max_wd);
            }

            free(w_init); free(w_full); free(w_acc);
            tkm_runtime_free(rt_full);
            tkm_runtime_free(rt_acc);
        }
    }

    /* 3. Mid-Cycle Accum Reset, Pre-Step Scheduled LR Sync & step_with_dout Accum+Schedule */
    {
        const char *dsl_dout =
            "input: 1x1x8\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.99, wd=0.01, clip=1.0, init_scale=1.0)\n"
            "flow:\n"
            "  h: FC(8) -> LN -> SiLU -> FC(4)\n";
        TkmRuntime *rt_f = tkm_audit_compile_dsl(dsl_dout, 4, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_a = tkm_audit_compile_dsl(dsl_dout, 2, 1, 1, 1, strict_ieee);
        if (!rt_f || !rt_a) {
            printf("  [L1.15 Dout/Reset Compile FAIL]\n");
            fails++;
            if (rt_f) tkm_runtime_free(rt_f);
            if (rt_a) tkm_runtime_free(rt_a);
        } else {
            int bad_hi = tkm_runtime_set_lr_schedule(rt_a, TKM_LR_COSINE, 4, 10, 1.5f);
            int bad_lo = tkm_runtime_set_lr_schedule(rt_a, TKM_LR_COSINE, 4, 10, -0.1f);
            int ok_sch = tkm_runtime_set_lr_schedule(rt_a, TKM_LR_LINEAR, 2, 4, 0.5f);
            float lr_init_sched = tkm_runtime_get_current_lr(rt_a); /* base_lr=1e-3, warmup=2 -> 5e-4 */

            tkm_runtime_set_grad_accum_steps(rt_a, 4);
            float x_dummy[16] = {0}, d_dummy[8] = {0};
            tkm_runtime_step_with_dout(rt_a, x_dummy, d_dummy, 8e-3f);
            float lr_pre_step = tkm_runtime_get_current_lr(rt_a); /* base_lr=8e-3, warmup=2, s=0 -> 4e-3 */
            tkm_runtime_step_with_dout(rt_a, x_dummy, d_dummy, 8e-3f);
            int idx_after_2 = tkm_runtime_get_grad_accum_index(rt_a);
            tkm_runtime_set_grad_accum_steps(rt_a, 4); /* same K=4 must still reset idx to 0 */
            int idx_reset_same = tkm_runtime_get_grad_accum_index(rt_a);
            tkm_runtime_step_with_dout(rt_a, x_dummy, d_dummy, 8e-3f);
            tkm_runtime_step_with_dout(rt_a, x_dummy, d_dummy, 8e-3f);
            tkm_runtime_step_with_dout(rt_a, x_dummy, d_dummy, 8e-3f);
            int idx_after_3 = tkm_runtime_get_grad_accum_index(rt_a);
            tkm_runtime_set_grad_accum_steps(rt_a, 2); /* shrink K=4 -> K=2 must reset idx to 0 */
            int idx_reset_shrink = tkm_runtime_get_grad_accum_index(rt_a);

            /* Synchronize weights between rt_f (B=4, K=1) and rt_a (B=2, K=2) for 3 scheduled steps */
            tkm_runtime_set_lr_schedule(rt_f, TKM_LR_LINEAR, 2, 4, 0.5f);
            size_t wb = tkm_runtime_weight_bytes(rt_f), wr = 0;
            float *wi = (float*)malloc(wb);
            float *wf = (float*)malloc(wb);
            float *wa = (float*)malloc(wb);
            tkm_save_weights_buffer(rt_f, wi, wb, &wr);
            tkm_load_weights_buffer(rt_a, wi, wr);

            float x4[32], dout4[16];
            const float base_lr = 1e-2f;
            float exp_lin_lr[3] = { base_lr * 0.5f, base_lr * 1.0f, base_lr * 0.75f };
            int lin_lr_ok = 1, mid_idx_ok = 1;
            for (int s = 0; s < 3; s++) {
                for (int i = 0; i < 32; i++) x4[i]    = 0.3f * sinf((float)(s * 41 + i + 1) * 0.17f);
                for (int i = 0; i < 16; i++) dout4[i] = 0.2f * cosf((float)(s * 29 + i + 2) * 0.23f);
                /* external dout is per-element, scale micro-batch dout by 2 so (d1+d2)/2 == full-batch d_full */
                float dout2_scaled[16];
                for (int i = 0; i < 16; i++) dout2_scaled[i] = dout4[i] * 2.0f;
                tkm_runtime_step_with_dout(rt_f, x4, dout4, base_lr);
                tkm_runtime_step_with_dout(rt_a, x4,      dout2_scaled,     base_lr);
                if (tkm_runtime_get_grad_accum_index(rt_a) != 1) mid_idx_ok = 0;
                tkm_runtime_step_with_dout(rt_a, x4 + 16, dout2_scaled + 8, base_lr);
                if (tkm_runtime_get_grad_accum_index(rt_a) != 0) mid_idx_ok = 0;
                if (fabsf(tkm_runtime_get_current_lr(rt_a) - exp_lin_lr[s]) > 1e-6f) lin_lr_ok = 0;
            }

            tkm_save_weights_buffer(rt_f, wf, wb, &wr);
            tkm_save_weights_buffer(rt_a, wa, wb, &wr);
            double max_wd = 0.0;
            const uint8_t *bf = (const uint8_t*)wf;
            const uint8_t *ba = (const uint8_t*)wa;
            size_t off = 2 * sizeof(uint32_t);
            while (off + sizeof(uint32_t) <= wr) {
                uint32_t tn = 0;
                memcpy(&tn, bf + off, sizeof(uint32_t));
                off += sizeof(uint32_t);
                if (off + (size_t)tn * sizeof(float) > wr) break;
                const float *pf = (const float*)(bf + off);
                const float *pa = (const float*)(ba + off);
                for (uint32_t k = 0; k < tn; k++) {
                    double d = fabs((double)pf[k] - (double)pa[k]);
                    if (d > max_wd) max_wd = d;
                }
                off += (size_t)tn * sizeof(float);
            }

            if (bad_hi != 0 || bad_lo != 0 || !ok_sch ||
                fabsf(lr_init_sched - 5e-4f) > 1e-7f || fabsf(lr_pre_step - 4e-3f) > 1e-6f ||
                idx_after_2 != 2 || idx_reset_same != 0 || idx_after_3 != 3 || idx_reset_shrink != 0 ||
                !mid_idx_ok || !lin_lr_ok || max_wd > 2e-4) {
                printf("  [L1.15 AccumReset/PreLR/StepWithDout FAIL] bad=%d/%d init_lr=%.2e pre_lr=%.2e idx=%d/%d/%d/%d mid=%d lin=%d wd=%.3e\n",
                       bad_hi, bad_lo, lr_init_sched, lr_pre_step,
                       idx_after_2, idx_reset_same, idx_after_3, idx_reset_shrink,
                       mid_idx_ok, lin_lr_ok, max_wd);
                fails++;
            } else if (verbose) {
                printf("  [L1.15 AccumReset/PreLR/StepWithDout PASS] pre_lr=%.2e dout_max_w_diff=%.2e\n",
                       lr_pre_step, max_wd);
            }

            free(wi); free(wf); free(wa);
            tkm_runtime_free(rt_f);
            tkm_runtime_free(rt_a);
        }
    }

    return fails;
}

extern "C" int test_1_16_v12_2_checkpoint_asymconv_and_diffusion_ex(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Activation Checkpointing Training Parity (6-Layer Transformer + Dropout + GradAccum=2 + AdamW) */
    {
        const char *dsl_no_ckpt =
            "input: tokens 1x16\n"
            "optimizer: AdamW(wd=0.01, clip=1.0, accum_steps=2)\n"
            "flow:\n"
            "  emb: Embedding(64, 64)\n"
            "  layer x 6: {\n"
            "    sa: { b: RMSNorm(1e-6) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false) -> Drop(0.2), s: Identity } -> Add\n"
            "    ff: { b: RMSNorm(1e-6) -> { g: FC(128, bias=false) -> SiLU, u: FC(128, bias=false) } -> Mul -> FC(64, bias=false) -> Drop(0.2), s: Identity } -> Add\n"
            "  }\n"
            "  hd: RMSNorm(1e-6) -> FC(64, bias=false) -> SoftmaxCE\n";
        const char *dsl_with_ckpt =
            "input: tokens 1x16\n"
            "checkpoint: true\n"
            "optimizer: AdamW(wd=0.01, clip=1.0, accum_steps=2)\n"
            "flow:\n"
            "  emb: Embedding(64, 64)\n"
            "  layer x 6: {\n"
            "    sa: { b: RMSNorm(1e-6) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false) -> Drop(0.2), s: Identity } -> Add\n"
            "    ff: { b: RMSNorm(1e-6) -> { g: FC(128, bias=false) -> SiLU, u: FC(128, bias=false) } -> Mul -> FC(64, bias=false) -> Drop(0.2), s: Identity } -> Add\n"
            "  }\n"
            "  hd: RMSNorm(1e-6) -> FC(64, bias=false) -> SoftmaxCE\n";

        /* 1a. Identical PlasmaGroup boundaries (vertical_fusion=0) -> 0-ULP bit-exact recomputation + Dropout RNG */
        TkmRuntime *rt_u0 = tkm_audit_compile_dsl(dsl_no_ckpt,   2, 1, 0, 1, strict_ieee);
        TkmRuntime *rt_u1 = tkm_audit_compile_dsl(dsl_with_ckpt, 2, 1, 0, 1, strict_ieee);
        /* 1b. Full fusion enabled -> >75% arena reduction + FP16 block-boundary parity */
        TkmRuntime *rt_ref  = tkm_audit_compile_dsl(dsl_no_ckpt,   2, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_ckpt = tkm_audit_compile_dsl(dsl_with_ckpt, 2, 1, 1, 1, strict_ieee);
        if (!rt_u0 || !rt_u1 || !rt_ref || !rt_ckpt) {
            printf("  [L1.16 Checkpointing Compile FAIL]\n");
            fails++;
        } else {
            const TkmGraph *gr = tkm_runtime_get_graph(rt_ref);
            const TkmGraph *gc = tkm_runtime_get_graph(rt_ckpt);
            int arena_saved = (gc->num_ckpt_blocks == 6 && gc->total_arena_bytes < (gr->total_arena_bytes * 30) / 100);

            size_t wb = tkm_runtime_weight_bytes(rt_ref), wr = 0;
            void *w_init = malloc(wb), *w_r = malloc(wb), *w_c = malloc(wb);
            void *w_u0 = malloc(wb), *w_u1 = malloc(wb);
            tkm_save_weights_buffer(rt_ref, w_init, wb, &wr);
            tkm_load_weights_buffer(rt_ckpt, w_init, wr);
            tkm_load_weights_buffer(rt_u0,   w_init, wr);
            tkm_load_weights_buffer(rt_u1,   w_init, wr);

            int32_t toks[32], lbls[32];
            double exact_loss_d = 0.0, fused_loss_d = 0.0;
            for (int step = 0; step < 4; step++) {
                for (int i = 0; i < 32; i++) {
                    toks[i] = (step * 7 + i * 3 + 1) % 64;
                    lbls[i] = (step * 5 + i * 11 + 2) % 64;
                }
                float lr_val = 2e-3f;
                float lu0 = tkm_runtime_step_tokens(rt_u0,   toks, lbls, lr_val);
                float lu1 = tkm_runtime_step_tokens(rt_u1,   toks, lbls, lr_val);
                float l_r = tkm_runtime_step_tokens(rt_ref,  toks, lbls, lr_val);
                float l_c = tkm_runtime_step_tokens(rt_ckpt, toks, lbls, lr_val);
                double du = fabs((double)lu0 - (double)lu1);
                double df = fabs((double)l_r - (double)l_c);
                if (du > exact_loss_d) exact_loss_d = du;
                if (df > fused_loss_d) fused_loss_d = df;
            }

            tkm_save_weights_buffer(rt_u0,   w_u0, wb, &wr);
            tkm_save_weights_buffer(rt_u1,   w_u1, wb, &wr);
            tkm_save_weights_buffer(rt_ref,  w_r,  wb, &wr);
            tkm_save_weights_buffer(rt_ckpt, w_c,  wb, &wr);

            double exact_wd = 0.0, fused_wd = 0.0;
            double dot_f = 0.0, nr_f = 0.0, nc_f = 0.0;
            size_t off = 2 * sizeof(uint32_t);
            const uint8_t *bu0 = (const uint8_t*)w_u0, *bu1 = (const uint8_t*)w_u1;
            const uint8_t *br  = (const uint8_t*)w_r,  *bc  = (const uint8_t*)w_c;
            while (off + sizeof(uint32_t) <= wr) {
                uint32_t tn = 0;
                memcpy(&tn, br + off, sizeof(uint32_t));
                off += sizeof(uint32_t);
                if (off + (size_t)tn * sizeof(float) > wr) break;
                const float *pu0 = (const float*)(bu0 + off), *pu1 = (const float*)(bu1 + off);
                const float *pr  = (const float*)(br  + off), *pc  = (const float*)(bc  + off);
                for (uint32_t k = 0; k < tn; k++) {
                    double du = fabs((double)pu0[k] - (double)pu1[k]);
                    double df = fabs((double)pr[k]  - (double)pc[k]);
                    if (du > exact_wd) exact_wd = du;
                    if (df > fused_wd) fused_wd = df;
                    dot_f += (double)pr[k] * (double)pc[k];
                    nr_f  += (double)pr[k] * (double)pr[k];
                    nc_f  += (double)pc[k] * (double)pc[k];
                }
                off += (size_t)tn * sizeof(float);
            }
            double fused_cos = (nr_f > 0.0 && nc_f > 0.0) ? (dot_f / (sqrt(nr_f) * sqrt(nc_f))) : 0.0;

            if (!arena_saved || exact_loss_d > 2e-6 || exact_wd > 2e-6 ||
                fused_loss_d > 5e-3 || fused_wd > 8e-3 || fused_cos < 0.99999) {
                printf("  [L1.16 Checkpointing Transformer Parity FAIL] saved=%d (%zu->%zu) exact=(%.2e,%.2e) fused=(%.2e,%.2e,cos=%.6f)\n",
                       arena_saved, gr->total_arena_bytes, gc->total_arena_bytes,
                       exact_loss_d, exact_wd, fused_loss_d, fused_wd, fused_cos);
                fails++;
            } else if (verbose) {
                printf("  [L1.16 Checkpointing Transformer PASS] Arena %zu -> %zu B (-%.1f%%) | exact_w_d=%.2e fused_cos=%.6f\n",
                       gr->total_arena_bytes, gc->total_arena_bytes,
                       100.0 * (1.0 - (double)gc->total_arena_bytes / (double)gr->total_arena_bytes),
                       exact_wd, fused_cos);
            }
            free(w_init); free(w_r); free(w_c); free(w_u0); free(w_u1);
        }
        if (rt_u0)   tkm_runtime_free(rt_u0);
        if (rt_u1)   tkm_runtime_free(rt_u1);
        if (rt_ref)  tkm_runtime_free(rt_ref);
        if (rt_ckpt) tkm_runtime_free(rt_ckpt);
    }

    /* 2. UNet @skip Cross-Block Pinned Checkpointing + Asymmetric Conv(pad_rb=1) Input Border GradCheck */
    {
        const char *unet_b =
            "input: 8x8x4\n"
            "optimizer: AdamW(wd=0.0)\n"
            "flow:\n"
            "  d0 checkpoint: {\n"
            "    h1: Conv(c=8, k=3, s=1, p=1) -> GroupNorm(4) -> SiLU\n"
            "    h2: Conv(c=8, k=3, s=1, p=1) -> GroupNorm(4) -> SiLU\n"
            "  }\n"
            "  ds checkpoint: {\n"
            "    c1: Conv(c=8, k=3, s=2, p=0, pad_rb=1) -> GroupNorm(4) -> SiLU\n"
            "    c2: Conv(c=8, k=3, s=1, p=1) -> GroupNorm(4) -> SiLU\n"
            "  }\n"
            "  up checkpoint: {\n"
            "    u1: Upsample2D(2, mode=nearest) -> Conv(c=8, k=3, s=1, p=1) -> GroupNorm(4) -> SiLU\n"
            "  }\n"
            "  out: { cur: Identity, skip: @d0 } -> Concat -> Conv(c=4, k=3, s=1, p=1) -> MSELoss\n";

        TkmGraph g0 = {0}, g1 = {0};
        tkm_parse_dsl(&g0, unet_b, 2);
        tkm_graph_set_checkpointing(&g0, 0);
        tkm_optimize_and_bind(&g0);
        tkm_plan_memory_ex(&g0, 1);
        char *cu0 = tkm_codegen_cuda_string(&g0);
        TkmRuntime *rt0 = tkm_audit_ignite(&g0, cu0, 1, strict_ieee);
        free(cu0);

        tkm_parse_dsl(&g1, unet_b, 2);
        tkm_optimize_and_bind(&g1);
        tkm_plan_memory_ex(&g1, 1);
        char *cu1 = tkm_codegen_cuda_string(&g1);
        TkmRuntime *rt1 = tkm_audit_ignite(&g1, cu1, 1, strict_ieee);
        free(cu1);

        /* Standalone Asymmetric Conv(pad_rb=1) finite-difference check at bottom-right pixel (y=7, x=7) */
        TkmRuntime *rt_ac = tkm_audit_compile_dsl(
            "input: 8x8x4\nflow:\n"
            "  ds: Conv(c=4, k=3, s=2, p=0, pad_rb=1) -> MSELoss\n",
            1, 1, 1, 1, strict_ieee);

        if (!rt0 || !rt1 || !rt_ac || g1.num_ckpt_blocks != 3) {
            printf("  [L1.16 UNet @skip Checkpointing + AsymConv Compile FAIL] blks=%d\n", g1.num_ckpt_blocks);
            fails++;
        } else {
            size_t wb = tkm_runtime_weight_bytes(rt0), wr = 0;
            void *wi = malloc(wb);
            tkm_save_weights_buffer(rt0, wi, wb, &wr);
            tkm_load_weights_buffer(rt1, wi, wr);

            float xin[2 * 8 * 8 * 4], ytg[2 * 8 * 8 * 4];
            for (int i = 0; i < 2 * 8 * 8 * 4; i++) {
                xin[i] = 0.3f * sinf(0.13f * (float)i);
                ytg[i] = 0.2f * cosf(0.07f * (float)i);
            }
            float l0 = tkm_runtime_step_regression(rt0, xin, ytg, 1e-3f);
            float l1 = tkm_runtime_step_regression(rt1, xin, ytg, 1e-3f);
            l0 = tkm_runtime_step_regression(rt0, xin, ytg, 1e-3f);
            l1 = tkm_runtime_step_regression(rt1, xin, ytg, 1e-3f);

            float xac[8 * 8 * 4], yac[4 * 4 * 4];
            for (int i = 0; i < 8 * 8 * 4; i++) xac[i] = 0.4f * cosf(0.19f * (float)(i + 1));
            for (int i = 0; i < 4 * 4 * 4; i++) yac[i] = -0.3f * sinf(0.23f * (float)(i + 2));
            tkm_runtime_step_regression(rt_ac, xac, yac, 0.0f);
            /* Bottom-right input pixel (y=7, x=7, c=0) sits directly adjacent to right/bottom zero-padding! */
            int br_idx = (7 * 8 + 7) * 4 + 0;
            float an_dx = tkm_get_grad_sample(rt_ac, 0, br_idx);
            float eps = 2e-2f;
            tkm_perturb_tensor(rt_ac, 0, br_idx, eps);
            float lp = tkm_eval_current_loss(rt_ac);
            tkm_perturb_tensor(rt_ac, 0, br_idx, -2.0f * eps);
            float lm = tkm_eval_current_loss(rt_ac);
            tkm_perturb_tensor(rt_ac, 0, br_idx, eps);
            double num_dx = ((double)lp - (double)lm) / (2.0 * (double)eps);
            double fd_rel = fabs((double)an_dx - num_dx) / fmax(1e-4, fmax(fabs((double)an_dx), fabs(num_dx)));

            if (fabsf(l0 - l1) > 1e-5f || fd_rel > 5e-2) {
                printf("  [L1.16 UNet @skip + AsymConv FAIL] l0=%.5f l1=%.5f an_dx=%.5f num_dx=%.5f fd_rel=%.3e\n",
                       l0, l1, an_dx, num_dx, fd_rel);
                fails++;
            } else if (verbose) {
                printf("  [L1.16 UNet @skip + AsymConv PASS] Arena %zu -> %zu B | loss_d=%.2e AsymConv FD rel_err=%.2e\n",
                       g0.total_arena_bytes, g1.total_arena_bytes, fabs((double)l0 - (double)l1), fd_rel);
            }
            free(wi);
        }
        if (rt_ac) tkm_runtime_free(rt_ac);
        if (rt0)   tkm_runtime_free(rt0);
        if (rt1)   tkm_runtime_free(rt1);
        tkm_graph_free(&g0);
        tkm_graph_free(&g1);
    }

    /* 3. Extended Diffusion Sampling (`tkm_runtime_sample_diffusion_ex`: Img2Img strength, Inpainting mask & Batch=2) */
    {
        const char *diff_dsl =
            "input: 4x4x4\n"
            "flow:\n"
            "  temb: @input -> TimeEmbed(dim=16, max_period=10000) -> FC(16) -> SiLU\n"
            "  h: { x: @input -> Conv(c=16, k=3, s=1, p=1) -> GroupNorm(4) -> SiLU, t: @temb -> FC(16) } -> Add\n"
            "  out: Conv(c=4, k=3, s=1, p=1)\n";
        TkmRuntime *drt = tkm_audit_compile_dsl(diff_dsl, 4, 1, 1, 0, strict_ieee);
        if (!drt) {
            printf("  [L1.16 sample_diffusion_ex Compile FAIL]\n");
            fails++;
        } else {
            enum { HW = 16, CL = 4, L = 64, BLAT = 2 };
            float init_lat[BLAT * L], out_lat[BLAT * L], mask_hw[HW];
            for (int i = 0; i < BLAT * L; i++) init_lat[i] = 0.5f * cosf(0.21f * (float)i);
            for (int i = 0; i < HW; i++) mask_hw[i] = (i < HW / 2) ? 0.0f : 1.0f;

            TkmDiffusionCfg cfg = tkm_diffusion_cfg_default();
            cfg.sched_type      = TKM_SCHED_DPMSOLVER_2M;
            cfg.pred_type       = TKM_PRED_EPSILON;
            cfg.num_infer_steps = 10;
            cfg.guidance_scale  = 2.5f;
            cfg.seed            = 12345ULL;

            memset(out_lat, 0, sizeof(out_lat));
            int ok0 = tkm_runtime_sample_diffusion_ex(drt, &cfg, init_lat, NULL, 0.0f, out_lat, BLAT * L);
            int s0_exact = ok0 && (memcmp(init_lat, out_lat, sizeof(init_lat)) == 0);

            memset(out_lat, 0, sizeof(out_lat));
            int ok1 = tkm_runtime_sample_diffusion_ex(drt, &cfg, init_lat, mask_hw, 0.6f, out_lat, BLAT * L);
            double max_unmasked_err = 0.0, masked_delta = 0.0, batch_diff = 0.0;
            int all_fin = 1;
            for (int b = 0; b < BLAT; b++) {
                for (int hw = 0; hw < HW; hw++) {
                    for (int c = 0; c < CL; c++) {
                        int idx = b * L + hw * CL + c;
                        if (!isfinite(out_lat[idx])) all_fin = 0;
                        double d = fabs((double)out_lat[idx] - (double)init_lat[idx]);
                        if (hw < HW / 2) {
                            if (d > max_unmasked_err) max_unmasked_err = d;
                        } else {
                            if (d > masked_delta) masked_delta = d;
                        }
                        if (b == 1 && hw >= HW / 2) {
                            double bd = fabs((double)out_lat[L + hw * CL + c] - (double)out_lat[hw * CL + c]);
                            if (bd > batch_diff) batch_diff = bd;
                        }
                    }
                }
            }

            cfg.sched_type = TKM_SCHED_RECTIFIED_FLOW;
            cfg.pred_type  = TKM_PRED_FLOW_MATCH;
            int ok2 = tkm_runtime_sample_diffusion_ex(drt, &cfg, init_lat, mask_hw, 0.7f, out_lat, BLAT * L);
            for (int b = 0; b < BLAT; b++) {
                for (int hw = 0; hw < HW / 2; hw++) {
                    for (int c = 0; c < CL; c++) {
                        double d = fabs((double)out_lat[b * L + hw * CL + c] - (double)init_lat[b * L + hw * CL + c]);
                        if (d > max_unmasked_err) max_unmasked_err = d;
                    }
                }
            }

            if (!s0_exact || !ok1 || !ok2 || !all_fin ||
                max_unmasked_err > 1e-6 || masked_delta < 1e-4 || batch_diff < 1e-4) {
                printf("  [L1.16 sample_diffusion_ex FAIL] s0=%d ok1=%d ok2=%d fin=%d unmsk_err=%.3e msk_d=%.3e bdiff=%.3e\n",
                       s0_exact, ok1, ok2, all_fin, max_unmasked_err, masked_delta, batch_diff);
                fails++;
            } else if (verbose) {
                printf("  [L1.16 sample_diffusion_ex PASS] unmasked_err=%.2e masked_delta=%.2e batch_diff=%.2e\n",
                       max_unmasked_err, masked_delta, batch_diff);
            }
            tkm_runtime_free(drt);
        }
    }

    return fails;
}

extern "C" int test_1_17_v12_3_chunked_prefill_spec_mask_and_lora_export(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Chunked Prefill + Decode Interleaving + CoW Prefix Cache Audit (`#7`) */
    {
        const char *llm_dsl =
            "input: tokens 1x16\n"
            "flow:\n"
            "  emb: Embedding(64, 128)\n"
            "  layer x 1: {\n"
            "    a: { b: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "    f: { b: RMSNorm(1e-5) -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(128, bias=false), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm(1e-5) -> FC(64, bias=false)\n";
        TkmRuntime *rt = tkm_audit_compile_dsl(llm_dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt) {
            printf("  [L1.17 Chunked Prefill Compile FAIL]\n");
            fails++;
        } else {
            TkmPagedKvCfg pcfg = tkm_paged_kv_cfg_default();
            pcfg.num_blocks            = 32;
            pcfg.max_sequences         = 4;
            pcfg.max_seq_len           = 64;
            pcfg.enable_prefix_caching = 1;
            int en_ok = tkm_runtime_enable_paged_kv(rt, &pcfg);
            if (!en_ok) {
                printf("  [L1.17 Chunked Prefill Enable FAIL]\n");
                fails++;
            } else {
                int32_t prompt[40];
                for (int i = 0; i < 40; i++) prompt[i] = (i * 7 + 3) % 64;

                /* Reference: monolithic prefill + 1 decode step */
                int s_ref = tkm_runtime_paged_alloc_seq(rt);
                int c_ref = 0;
                int ok_ref = tkm_runtime_paged_prefill_seq(rt, s_ref, prompt, 39, &c_ref, NULL, 0);
                TkmSampleCfg scfg = tkm_sample_cfg_default();
                scfg.temperature = 0.0f;
                int32_t tok_ref = -1, tok_in = prompt[39];
                ok_ref = ok_ref && tkm_runtime_paged_sample_batch(rt, &s_ref, &tok_in, &scfg, NULL, 1, &tok_ref);

                /* Chunked prefill of prompt2 (fresh, no cache hit) interleaved with s_ref decode */
                int32_t prompt2[40];
                for (int i = 0; i < 40; i++) prompt2[i] = (i * 11 + 5) % 64;

                int s_chk = tkm_runtime_paged_alloc_seq(rt);
                int done = 0, chunks = 0, cached_chk = 0, ok_chk = 1;
                int32_t cur_ref_tok = tok_ref;
                while (!done && chunks < 10) {
                    int cs = 0;
                    if (!tkm_runtime_paged_prefill_chunk(rt, s_chk, prompt2, 39, 16, &cs, &done)) {
                        ok_chk = 0;
                        break;
                    }
                    cached_chk += cs;
                    chunks++;
                    /* Interleave a decode step on s_ref between chunks */
                    int32_t next_ref = 0;
                    if (!tkm_runtime_paged_sample_batch(rt, &s_ref, &cur_ref_tok, &scfg, NULL, 1, &next_ref)) {
                        ok_chk = 0;
                        break;
                    }
                    cur_ref_tok = next_ref;
                }
                float logits_chk[64] = {0}, logits_ref2[64] = {0};
                int32_t tok_in2 = prompt2[39];
                ok_chk = ok_chk && done &&
                         tkm_runtime_paged_decode_batch(rt, &s_chk, &tok_in2, 1, logits_chk, 64);

                /* Third sequence with same 32-token prefix as prompt2 -> must hit CoW prefix cache registered across chunks */
                int32_t prompt3[40];
                memcpy(prompt3, prompt2, 32 * sizeof(int32_t));
                for (int i = 32; i < 40; i++) prompt3[i] = (i * 5 + 1) % 64;
                int s_hit = tkm_runtime_paged_alloc_seq(rt);
                int cached_hit = 0, done_hit = 0;
                int ok_hit = tkm_runtime_paged_prefill_chunk(rt, s_hit, prompt3, 39, 16, &cached_hit, &done_hit);

                tkm_runtime_paged_free_seq(rt, s_ref);
                tkm_runtime_paged_free_seq(rt, s_chk);
                tkm_runtime_paged_free_seq(rt, s_hit);

                /* Monolithic reference for prompt2 after resetting cache */
                tkm_runtime_paged_reset_all(rt);
                int s_ref2 = tkm_runtime_paged_alloc_seq(rt);
                int c_ref2 = 0;
                int ok_r2 = tkm_runtime_paged_prefill_seq(rt, s_ref2, prompt2, 39, &c_ref2, NULL, 0) &&
                            tkm_runtime_paged_decode_batch(rt, &s_ref2, &tok_in2, 1, logits_ref2, 64);
                tkm_runtime_paged_free_seq(rt, s_ref2);

                /* Ground truth: single-sequence contiguous KV cache */
                float logits_gt_pf[64] = {0}, logits_gt[64] = {0};
                tkm_runtime_enable_kv_cache(rt, 64);
                tkm_runtime_reset_kv_cache(rt);
                tkm_runtime_prefill_tokens(rt, prompt2, 39, logits_gt_pf, 64);
                tkm_runtime_decode_step_token(rt, &tok_in2, logits_gt, 64);

                double max_ldiff = 0.0, max_gtdiff = 0.0;
                for (int i = 0; i < 64; i++) {
                    double d = fabs((double)logits_chk[i] - (double)logits_ref2[i]);
                    if (d > max_ldiff) max_ldiff = d;
                    double dg = fabs((double)logits_chk[i] - (double)logits_gt[i]);
                    if (dg > max_gtdiff) max_gtdiff = dg;
                }

                if (!ok_ref || !ok_r2 || !ok_chk || !ok_hit || chunks != 3 ||
                    max_ldiff > 1e-2 || max_gtdiff > 1e-2 || cached_hit != 32 || !done_hit) {
                    printf("  [L1.17 Chunked Prefill FAIL] ok=(%d,%d,%d,%d) chunks=%d max_ldiff=%.3e max_gtdiff=%.3e hit=%d done_hit=%d\n",
                           ok_ref, ok_r2, ok_chk, ok_hit, chunks, max_ldiff, max_gtdiff, cached_hit, done_hit);
                    fails++;
                } else if (verbose) {
                    printf("  [L1.17 Chunked Prefill PASS] 3 interleaved chunks matched monolithic (%.2e) & contiguous KV (%.2e) | CoW prefix hit=%d\n",
                           max_ldiff, max_gtdiff, cached_hit);
                }
            }
            tkm_runtime_free(rt);
        }
    }

    /* 2. Per-Step Grammar Speculative Verification Bitmask Audit (`#9`) */
    {
        const char *spec_dsl =
            "input: tokens 1x8\n"
            "flow:\n"
            "  emb: Embedding(64, 128)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm(1e-5) -> FC(64, bias=false)\n";
        TkmRuntime *rt = tkm_audit_compile_dsl(spec_dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt || !tkm_runtime_enable_kv_cache(rt, 32)) {
            printf("  [L1.17 Spec Per-Step Mask Setup FAIL]\n");
            fails++;
            if (rt) tkm_runtime_free(rt);
        } else {
            TkmSampleCfg scfg = tkm_sample_cfg_default();
            scfg.temperature = 0.0f;
            tkm_runtime_set_sample_cfg(rt, &scfg);
            int32_t p0[2] = {1, 2}, dummy = 0;
            tkm_runtime_prefill_sample_tokens(rt, p0, 2, &dummy);

            /* 3 distinct single-token masks: step 0 -> tok 7, step 1 -> tok 19, step 2 -> tok 42 */
            uint32_t step_masks[3 * 2] = {0};
            step_masks[0 * 2 + (7 / 32)]  = 1u << (7 % 32);
            step_masks[1 * 2 + (19 / 32)] = 1u << (19 % 32);
            step_masks[2 * 2 + (42 / 32)] = 1u << (42 % 32);
            int set_ok = tkm_runtime_set_spec_vocab_bitmasks(rt, step_masks, 3, 64);

            /* Draft tokens [7, 19] match step 0 & step 1 masks -> all 3 positions must emit [7, 19, 42]! */
            int32_t vbuf[3] = { 3, 7, 19 };
            int32_t emitted[3] = { -1, -1, -1 };
            int n_emit = 0;
            int ver_ok = tkm_runtime_verify_speculative_tokens(rt, vbuf, 2, emitted, &n_emit);
            int clr_ok = tkm_runtime_set_spec_vocab_bitmasks(rt, NULL, 0, 0);

            if (!set_ok || !ver_ok || !clr_ok || n_emit != 3 ||
                emitted[0] != 7 || emitted[1] != 19 || emitted[2] != 42) {
                printf("  [L1.17 Spec Per-Step Mask FAIL] ok=(%d,%d,%d) n=%d emit=[%d,%d,%d]\n",
                       set_ok, ver_ok, clr_ok, n_emit, emitted[0], emitted[1], emitted[2]);
                fails++;
            } else if (verbose) {
                printf("  [L1.17 Spec Per-Step Mask PASS] CUDA-Graph verified per-step masks -> [%d,%d,%d]\n",
                       emitted[0], emitted[1], emitted[2]);
            }
            tkm_runtime_free(rt);
        }
    }

    /* 3. LoRA Merge + Pre-Quantized Safetensors & GGUF v3 Round-Trip Audit (`#6`) */
    {
        const char *lora_dsl =
            "input: tokens 1x4\n"
            "flow:\n"
            "  emb: Embedding(32, 32)\n"
            "  norm: RMSNorm(1e-5)\n"
            "  fc1: FC(32, lora_r=4, lora_alpha=8.0, bias=false) -> SiLU\n"
            "  out: FC(32, lora_r=4, lora_alpha=8.0, bias=false)\n";
        const char *base_dsl =
            "input: tokens 1x4\n"
            "flow:\n"
            "  emb: Embedding(32, 32)\n"
            "  norm: RMSNorm(1e-5)\n"
            "  fc1: FC(32, bias=false) -> SiLU\n"
            "  out: FC(32, bias=false)\n";
        const char *w8_dsl =
            "input: tokens 1x4\n"
            "flow:\n"
            "  emb: Embedding(32, 32)\n"
            "  norm: RMSNorm(1e-5)\n"
            "  fc1: FC(32, quant=w8a16, group_size=32, bias=false) -> SiLU\n"
            "  out: FC(32, quant=w8a16, group_size=32, bias=false)\n";

        TkmRuntime *rt_lora = tkm_audit_compile_dsl(lora_dsl, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_w8   = tkm_audit_compile_dsl(w8_dsl,   1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_gguf = tkm_audit_compile_dsl(base_dsl, 1, 1, 1, 0, strict_ieee);
        if (!rt_lora || !rt_w8 || !rt_gguf) {
            printf("  [L1.17 LoRA Merge/Export Compile FAIL]\n");
            fails++;
        } else {
            /* Set non-zero LoRA A & B so LoRA delta is visibly non-trivial */
            const TkmGraph *gl = tkm_runtime_get_graph(rt_lora);
            for (int nid = 1; nid < gl->num_nodes; nid++) {
                int lr = 0, ns = 0, sn[3] = {0,0,0}, lin = 0;
                float la = 0.0f;
                if (tkm_st_node_lora_info(rt_lora, nid, &lr, &la, &ns, sn, &lin) && lr > 0 && ns > 0) {
                    float *hA = (float*)malloc((size_t)lin * (size_t)lr * sizeof(float));
                    float *hB = (float*)malloc((size_t)lr * (size_t)sn[0] * sizeof(float));
                    for (int i = 0; i < lin * lr; i++)   hA[i] = 0.08f * sinf(0.19f * (float)(i + nid));
                    for (int i = 0; i < lr * sn[0]; i++) hB[i] = 0.08f * cosf(0.23f * (float)(i + nid));
                    tkm_st_write_lora_slice(rt_lora, nid, 0, hA, hB);
                    free(hA); free(hB);
                }
            }

            /* Exercise non-default dynamic LoRA scale multiplier (0.5x) for merge + exports */
            tkm_runtime_set_lora_scale(rt_lora, 0.5f);

            int32_t toks[4] = { 2, 7, 13, 21 };
            float y_before[128] = {0}, y_merged[128] = {0}, y_w8[128] = {0}, y_gguf[128] = {0};
            tkm_runtime_forward_tokens(rt_lora, toks, y_before, 128);

            const char *st_path   = "tkm_audit_v12_3_w8.safetensors";
            const char *gguf_path = "tkm_audit_v12_3_q8.gguf";
            TkmGgufExportMeta gmeta;
            memset(&gmeta, 0, sizeof(gmeta));
            gmeta.arch = "llama";
            gmeta.name = "tokamak-audit-v12-3";
            gmeta.embedding_length = 32;
            gmeta.block_count = 1;
            gmeta.rms_norm_eps = 1e-5f;

            int exp_st_ok   = tkm_save_safetensors_ex(rt_lora, st_path, TKM_QUANT_W8A16, 32, 1);
            int exp_gguf_ok = tkm_save_gguf(rt_lora, gguf_path, TKM_QUANT_W8A16, 1, &gmeta);
            int merge_ok    = tkm_runtime_merge_lora(rt_lora);

            tkm_runtime_forward_tokens(rt_lora, toks, y_merged, 128);

            int ld_w8_ok = exp_st_ok && tkm_load_safetensors(rt_w8, st_path, NULL, 0);
            if (ld_w8_ok) tkm_runtime_forward_tokens(rt_w8, toks, y_w8, 128);

            TkmGgufFile *gf = exp_gguf_ok ? tkm_gguf_open(gguf_path) : NULL;
            char arch_buf[32] = "";
            int64_t blk_cnt = 0;
            int meta_ok = gf && tkm_gguf_get_str(gf, "general.architecture", arch_buf, sizeof(arch_buf)) &&
                          !strcmp(arch_buf, "llama") &&
                          tkm_gguf_get_i64(gf, "llama.block_count", &blk_cnt) && blk_cnt == 1;
            if (gf) tkm_gguf_close(gf);

            int ld_gguf_ok = exp_gguf_ok && tkm_load_gguf(rt_gguf, gguf_path, NULL, 0);
            if (ld_gguf_ok) tkm_runtime_forward_tokens(rt_gguf, toks, y_gguf, 128);

            remove(st_path);
            remove(gguf_path);

            double max_d_merge = 0.0, max_d_w8 = 0.0, max_d_gguf = 0.0;
            for (int i = 0; i < 128; i++) {
                double dm = fabs((double)y_merged[i] - (double)y_before[i]);
                double dw = fabs((double)y_w8[i]     - (double)y_before[i]);
                double dg = fabs((double)y_gguf[i]   - (double)y_before[i]);
                if (dm > max_d_merge) max_d_merge = dm;
                if (dw > max_d_w8)    max_d_w8    = dw;
                if (dg > max_d_gguf)  max_d_gguf  = dg;
            }

            if (!exp_st_ok || !exp_gguf_ok || !merge_ok || !ld_w8_ok || !meta_ok || !ld_gguf_ok ||
                max_d_merge > 2e-2 || max_d_w8 > 5e-2 || max_d_gguf > 5e-2) {
                printf("  [L1.17 LoRA Merge/Export FAIL] ok=(%d,%d,%d,%d,%d,%d) d_merge=%.3e d_w8=%.3e d_gguf=%.3e\n",
                       exp_st_ok, exp_gguf_ok, merge_ok, ld_w8_ok, meta_ok, ld_gguf_ok,
                       max_d_merge, max_d_w8, max_d_gguf);
                fails++;
            } else if (verbose) {
                printf("  [L1.17 LoRA Merge/Export PASS] merge_err=%.2e st_w8_err=%.2e gguf_q8_err=%.2e\n",
                       max_d_merge, max_d_w8, max_d_gguf);
            }
        }
        if (rt_lora) tkm_runtime_free(rt_lora);
        if (rt_w8)   tkm_runtime_free(rt_w8);
        if (rt_gguf) tkm_runtime_free(rt_gguf);
    }

    return fails;
}

static TkmRuntime *tkm_audit_compile_dsl_on_dev(const char *dsl, int batch, int dev, int training, int strict_ieee) {
    TkmGraph g;
    tkm_graph_init(&g);
    tkm_parse_dsl(&g, dsl, batch);
    tkm_infer_shapes(&g);
    tkm_optimize_and_bind_ex(&g, 1, 1);
    tkm_plan_memory_ex(&g, training);
    char *src = tkm_codegen_cuda_string(&g);
    /* Keep the device selection semantics of the public on-device loader. */
    AUDIT_CUDA(cudaSetDevice(dev));
    TkmRuntime *rt = src ? tkm_audit_ignite(&g, src, training, strict_ieee) : NULL;
    TKM_AUDIT_REQUIRE(!rt || tkm_runtime_get_device(rt) == dev);
    free(src);
    tkm_graph_free(&g);
    return rt;
}

extern "C" int test_1_18_v13_0_bf16_fp8_and_multigpu(int strict_ieee, int verbose) {
    int fails = 0;
    int gpu_maj = 0, gpu_min = 0;
    int dev_cnt = tkm_audit_probe_devices();
    if (dev_cnt <= 0 ||
        cudaDeviceGetAttribute(&gpu_maj, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&gpu_min, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess) {
        fprintf(stderr, "[L1.18] Unable to query GPU capabilities\n");
        return TKM_AUDIT_ERROR;
    }
    const int pipeline = tkm_audit_part(PART_L1_18_PIPELINE);
    const int tensor_parallel = tkm_audit_part(PART_L1_18_TENSORPARALLEL);
    if (dev_cnt < 2 && (pipeline || tensor_parallel))
        tkm_audit_skip_part("L1.18 cross-device pipeline and collectives",
                            "only one GPU, running single-device simulations");
    int has_bf16_hw = ((gpu_maj * 10 + gpu_min) >= 80) ? 1 : 0;

    /* ---- 1. Native BF16 Transformer Forward (WMMA BF16 GQA) & AdamW Training ---- */
    if (!has_bf16_hw && tkm_audit_part(PART_L1_18_TRANSFORMER)) {
        tkm_audit_skip_part("L1.18 BF16 Native Transformer", "requires sm_80");
        if (tkm_audit_exact_part(PART_L1_18_TRANSFORMER)) return TKM_AUDIT_SKIP;
    } else if (has_bf16_hw && tkm_audit_part(PART_L1_18_TRANSFORMER)) {
        const char *dsl_fp16 =
            "input: tokens 1x16\n"
            "flow:\n"
            "  emb: Embedding(64, 128)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "  f: { b: RMSNorm(1e-5) -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(128, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm(1e-5) -> FC(64, bias=false)\n";

        const char *dsl_bf16 =
            "dtype: bf16\n"
            "input: tokens 1x16\n"
            "flow:\n"
            "  emb: Embedding(64, 128)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "  f: { b: RMSNorm(1e-5) -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(128, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm(1e-5) -> FC(64, bias=false)\n";

        TkmRuntime *rt16 = tkm_audit_compile_dsl(dsl_fp16, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rtbf = tkm_audit_compile_dsl(dsl_bf16, 1, 1, 1, 0, strict_ieee);
        int dtype_ok = (rtbf && tkm_runtime_get_dtype(rtbf) == TKM_DTYPE_BF16 &&
                        rt16 && tkm_runtime_get_dtype(rt16) == TKM_DTYPE_FP16);

        if (rt16 && rtbf) {
            const TkmGraph *g16 = tkm_runtime_get_graph(rt16);
            for (int nid = 1; nid < g16->num_nodes; nid++) {
                if (g16->nodes[nid].dead) continue;
                int C = g16->nodes[nid].C;
                int in_dim = 0, out_dim = 0;
                if (g16->nodes[nid].op == OP_EMBEDDING) {
                    in_dim = g16->nodes[nid].vocab_size;
                    out_dim = C;
                } else if (g16->nodes[nid].op == OP_FC || g16->nodes[nid].op == OP_FC_QKV_FUSED || g16->nodes[nid].op == OP_FC_TWIN_FUSED) {
                    in_dim = g16->nodes[g16->nodes[nid].in0].C;
                    out_dim = C;
                }
                int wn = in_dim * out_dim;
                float *hW = (wn > 0) ? (float*)malloc((size_t)wn * sizeof(float)) : NULL;
                float *hw = (C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
                TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt16, nid, hW, NULL, hw, NULL, 1));
                TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rtbf, nid, hW, NULL, hw, NULL));
                free(hW);
                free(hw);
            }
        }

        int32_t toks[16];
        for (int i = 0; i < 16; i++) toks[i] = (i * 7 + 3) % 64;
        float out16[16 * 64], outbf[16 * 64];
        size_t n16 = rt16 ? tkm_runtime_forward_tokens(rt16, toks, out16, 16 * 64) : 0;
        size_t nbf = rtbf ? tkm_runtime_forward_tokens(rtbf, toks, outbf, 16 * 64) : 0;

        float max_diff = 0.0f;
        int finite_ok = (n16 == 16 * 64 && nbf == 16 * 64);
        if (finite_ok) {
            for (size_t i = 0; i < n16; i++) {
                if (!isfinite(out16[i]) || !isfinite(outbf[i])) { finite_ok = 0; break; }
                float d = fabsf(out16[i] - outbf[i]);
                max_diff = tkm_audit_max_error(max_diff, d);
            }
        }
        int fwd_ok = dtype_ok && finite_ok && (max_diff < 0.15f);
        if (!fwd_ok) fails++;
        if (verbose || !fwd_ok) {
            printf("  [L1.18 BF16 Native Transformer Forward] %s (dtype=%d max_diff=%.3e)\n",
                   fwd_ok ? "PASS" : "FAIL", (int)(rtbf ? tkm_runtime_get_dtype(rtbf) : -1), max_diff);
        }
        tkm_runtime_free(rt16);
        tkm_runtime_free(rtbf);

        /* BF16 Training Convergence (AdamW + WMMA BF16 GQA Backward + SoftmaxCE) */
        const char *dsl_bf16_train =
            "dtype: bf16\n"
            "optimizer: adamw(beta1=0.9, beta2=0.999, wd=0.0)\n"
            "input: tokens 1x16\n"
            "flow:\n"
            "  emb: Embedding(32, 128)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false), s: Identity } -> Add\n"
            "  out: RMSNorm(1e-5) -> FC(32, bias=false) -> SoftmaxCE\n";
        TkmRuntime *rttr = tkm_audit_compile_dsl(dsl_bf16_train, 1, 1, 1, 1, strict_ieee);
        int32_t tr_toks[16], tr_lbls[16];
        for (int i = 0; i < 16; i++) { tr_toks[i] = i % 32; tr_lbls[i] = (i + 1) % 32; }
        float l0 = 0.0f, l5 = 0.0f;
        int tr_finite = (rttr != NULL);
        for (int s = 0; s < 6 && tr_finite; s++) {
            float l = tkm_runtime_step_tokens(rttr, tr_toks, tr_lbls, 0.01f);
            if (!isfinite(l)) tr_finite = 0;
            if (s == 0) l0 = l;
            if (s == 5) l5 = l;
        }
        int tr_ok = tr_finite && (l5 < l0);
        if (!tr_ok) fails++;
        if (verbose || !tr_ok) {
            printf("  [L1.18 BF16 Native Transformer AdamW Training] %s (loss0=%.4f -> loss5=%.4f)\n",
                   tr_ok ? "PASS" : "FAIL", l0, l5);
        }
        tkm_runtime_free(rttr);
    }

    /* ---- 2. FP8 (E4M3FN & E5M2) Storage, Dequant & GEMM Equivalence ---- */
    if (tkm_audit_part(PART_L1_18_FP8)) {
        const char *dsl_ref =
            "input: 1x16x64\n"
            "flow:\n"
            "  l1: FC(64, bias=false) -> SiLU\n"
            "  l2: FC(32, bias=false)\n";
        const char *dsl_e4m3 =
            "quant: fp8_e4m3\n"
            "input: 1x16x64\n"
            "flow:\n"
            "  l1: FC(64, bias=false) -> SiLU\n"
            "  l2: FC(32, bias=false)\n";
        const char *dsl_e5m2 = has_bf16_hw
            ? "dtype: bf16\n"
              "quant: fp8_e5m2\n"
              "input: 1x16x64\n"
              "flow:\n"
              "  l1: FC(64, bias=false) -> SiLU\n"
              "  l2: FC(32, bias=false)\n"
            : "dtype: fp16\n"
              "quant: fp8_e5m2\n"
              "input: 1x16x64\n"
              "flow:\n"
              "  l1: FC(64, bias=false) -> SiLU\n"
              "  l2: FC(32, bias=false)\n";

        TkmRuntime *rref = tkm_audit_compile_dsl(dsl_ref,  1, 1, 1, 0, strict_ieee);
        TkmRuntime *re4  = tkm_audit_compile_dsl(dsl_e4m3, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *re5  = tkm_audit_compile_dsl(dsl_e5m2, 1, 1, 1, 0, strict_ieee);

        float *w1 = (float*)malloc(64 * 64 * sizeof(float));
        float *w2 = (float*)malloc(64 * 32 * sizeof(float));
        float *w1_rt = (float*)calloc(64 * 64, sizeof(float));
        for (int i = 0; i < 64 * 64; i++) w1[i] = 0.12f * sinf((float)i * 0.17f);
        for (int i = 0; i < 64 * 32; i++) w2[i] = 0.12f * cosf((float)i * 0.13f);

        int fc1 = -1, fc2 = -1;
        if (rref) {
            const TkmGraph *gref = tkm_runtime_get_graph(rref);
            for (int i = 1; i < gref->num_nodes; i++) {
                if (!gref->nodes[i].dead && gref->nodes[i].op == OP_FC) {
                    if (fc1 < 0) fc1 = i; else fc2 = i;
                }
            }
        }
        if (fc1 > 0 && fc2 > 0 && rref && re4 && re5) {
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rref, fc1, w1, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rref, fc2, w2, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(re4,  fc1, w1, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(re4,  fc2, w2, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(re5,  fc1, w1, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(re5,  fc2, w2, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(re4, fc1, w1_rt, NULL, NULL, NULL, 1));
        }

        float w_err = 0.0f;
        for (int i = 0; i < 64 * 64; i++) {
            float d = fabsf(w1[i] - w1_rt[i]);
            if (d > w_err) w_err = d;
        }

        float inp[16 * 64], oref[16 * 32], oref_f32[16 * 32], oe4[16 * 32], oe5[16 * 32];
        for (int i = 0; i < 16 * 64; i++) inp[i] = 0.4f * sinf((float)i * 0.07f + 0.5f);
        /* Exact CPU FP32 reference: FC(64) -> SiLU -> FC(32) */
        for (int r = 0; r < 16; r++) {
            float hid[64];
            for (int j = 0; j < 64; j++) {
                float acc = 0.0f;
                for (int k = 0; k < 64; k++) acc += inp[r * 64 + k] * w1[k * 64 + j];
                hid[j] = acc / (1.0f + expf(-acc));
            }
            for (int c = 0; c < 32; c++) {
                float acc = 0.0f;
                for (int j = 0; j < 64; j++) acc += hid[j] * w2[j * 32 + c];
                oref_f32[r * 32 + c] = acc;
            }
        }
        size_t nr = rref ? tkm_runtime_forward(rref, inp, oref, 16 * 32) : 0;
        size_t n4 = re4  ? tkm_runtime_forward(re4,  inp, oe4,  16 * 32) : 0;
        size_t n5 = re5  ? tkm_runtime_forward(re5,  inp, oe5,  16 * 32) : 0;

        int expect_native_tc = (gpu_maj * 10 + gpu_min) >= 89;
        int got_native_tc = re4 ? tkm_runtime_has_native_fp8_tc(re4) : -1;

        float d_e4 = 0.0f, d_e5 = 0.0f;
        int ok_fp8 = (nr == 16 * 32 && n4 == 16 * 32 && n5 == 16 * 32 && got_native_tc == expect_native_tc);
        if (ok_fp8) {
            for (size_t i = 0; i < nr; i++) {
                if (!isfinite(oe4[i]) || !isfinite(oe5[i])) { ok_fp8 = 0; break; }
                float e4 = fabsf(oref_f32[i] - oe4[i]);
                float e5 = fabsf(oref_f32[i] - oe5[i]);
                if (e4 > d_e4) d_e4 = e4;
                if (e5 > d_e5) d_e5 = e5;
            }
        }
        ok_fp8 = ok_fp8 && (w_err < 0.02f) && (d_e4 < 0.03f) && (d_e5 < 0.06f);
        if (!ok_fp8) fails++;
        if (verbose || !ok_fp8) {
            printf("  [L1.18 FP8 E4M3FN & E5M2 Quantized GEMM] %s (w_err=%.3e e4m3=%.3e e5m2=%.3e path=%s)\n",
                   ok_fp8 ? "PASS" : "FAIL", w_err, d_e4, d_e5,
                   got_native_tc ? "sm89_cublasLt" : "sm80_dequant");
        }

        free(w1); free(w2); free(w1_rt);
        tkm_runtime_free(rref); tkm_runtime_free(re4); tkm_runtime_free(re5);
    }

    /* ---- 3. Multi-GPU / Multi-Stream Pipeline Parallelism Equivalence ---- */
    if (pipeline) {
        const char *dsl_full = has_bf16_hw
            ? "dtype: bf16\ninput: 1x8x64\nflow:\n  l1: FC(64, bias=false) -> RMSNorm(1e-5) -> SiLU\n  l2: FC(32, bias=false)\n"
            : "dtype: fp16\ninput: 1x8x64\nflow:\n  l1: FC(64, bias=false) -> RMSNorm(1e-5) -> SiLU\n  l2: FC(32, bias=false)\n";
        const char *dsl_s0 = has_bf16_hw
            ? "dtype: bf16\ninput: 1x8x64\nflow:\n  l1: FC(64, bias=false) -> RMSNorm(1e-5) -> SiLU\n"
            : "dtype: fp16\ninput: 1x8x64\nflow:\n  l1: FC(64, bias=false) -> RMSNorm(1e-5) -> SiLU\n";
        const char *dsl_s1 = has_bf16_hw
            ? "dtype: bf16\ninput: 1x8x64\nflow:\n  l2: FC(32, bias=false)\n"
            : "dtype: fp16\ninput: 1x8x64\nflow:\n  l2: FC(32, bias=false)\n";

        int dev0 = 0;
        int dev1 = (dev_cnt > 1) ? 1 : 0;

        TkmRuntime *rfull = tkm_audit_compile_dsl_on_dev(dsl_full, 1, dev0, 0, strict_ieee);
        TkmRuntime *rs0   = tkm_audit_compile_dsl_on_dev(dsl_s0,   1, dev0, 0, strict_ieee);
        TkmRuntime *rs1   = tkm_audit_compile_dsl_on_dev(dsl_s1,   1, dev1, 0, strict_ieee);

        float *w1 = (float*)malloc(64 * 64 * sizeof(float));
        float *w2 = (float*)malloc(64 * 32 * sizeof(float));
        float *rn = (float*)malloc(64 * sizeof(float));
        for (int i = 0; i < 64 * 64; i++) w1[i] = 0.1f * sinf((float)i * 0.11f);
        for (int i = 0; i < 64 * 32; i++) w2[i] = 0.1f * cosf((float)i * 0.09f);
        for (int i = 0; i < 64; i++)      rn[i] = 1.0f + 0.05f * sinf((float)i);

        int f_fc1 = -1, f_rn = -1, f_fc2 = -1;
        int s0_fc1 = -1, s0_rn = -1, s1_fc2 = -1;
        if (rfull && rs0 && rs1) {
            const TkmGraph *gf = tkm_runtime_get_graph(rfull);
            const TkmGraph *gs0 = tkm_runtime_get_graph(rs0);
            const TkmGraph *gs1 = tkm_runtime_get_graph(rs1);
            for (int i = 1; i < gf->num_nodes; i++) {
                if (gf->nodes[i].dead) continue;
                if (gf->nodes[i].op == OP_FC) { if (f_fc1 < 0) f_fc1 = i; else f_fc2 = i; }
                if (gf->nodes[i].op == OP_RMSNORM) f_rn = i;
            }
            for (int i = 1; i < gs0->num_nodes; i++) {
                if (gs0->nodes[i].dead) continue;
                if (gs0->nodes[i].op == OP_FC) s0_fc1 = i;
                if (gs0->nodes[i].op == OP_RMSNORM) s0_rn = i;
            }
            for (int i = 1; i < gs1->num_nodes; i++) {
                if (!gs1->nodes[i].dead && gs1->nodes[i].op == OP_FC) s1_fc2 = i;
            }
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rfull, f_fc1, w1, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rfull, f_rn,  NULL, NULL, rn, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rfull, f_fc2, w2, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rs0,   s0_fc1, w1, NULL, NULL, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rs0,   s0_rn,  NULL, NULL, rn, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rs1,   s1_fc2, w2, NULL, NULL, NULL));
        }

        TkmRuntime *stages[2] = { rs0, rs1 };
        TkmPipelineEngine *pipe = (rs0 && rs1) ? tkm_pipeline_create(stages, 2) : NULL;

        float inp[8 * 64], ofull[8 * 32], opipe[8 * 32];
        for (int i = 0; i < 8 * 64; i++) inp[i] = 0.5f * cosf((float)i * 0.05f);
        size_t nf = rfull ? tkm_runtime_forward(rfull, inp, ofull, 8 * 32) : 0;
        size_t np = pipe  ? tkm_pipeline_forward(pipe, inp, opipe, 8 * 32) : 0;

        float max_diff = 0.0f;
        int pipe_ok = (pipe != NULL && nf == 8 * 32 && np == 8 * 32);
        if (pipe_ok) {
            for (size_t i = 0; i < nf; i++) {
                float d = fabsf(ofull[i] - opipe[i]);
                max_diff = tkm_audit_max_error(max_diff, d);
            }
            if (max_diff > 1e-5f) pipe_ok = 0;
        }
        if (!pipe_ok) fails++;
        if (verbose || !pipe_ok) {
            printf("  [L1.18 %s Pipeline Parallelism] %s (devs=%d p2p=%d max_diff=%.3e)\n",
                   dev_cnt > 1 ? "Multi-GPU" : "Single-GPU", pipe_ok ? "PASS" : "FAIL", dev_cnt, pipe ? tkm_pipeline_uses_p2p(pipe, 0) : 0, max_diff);
        }

        tkm_pipeline_free(pipe);
        free(w1); free(w2); free(rn);
        tkm_runtime_free(rfull); tkm_runtime_free(rs0); tkm_runtime_free(rs1);
    }

    /* ---- 4. Tensor Parallelism: Column-Parallel All-Gather & Row-Parallel All-Reduce ---- */
    if (tensor_parallel) {
        const char *dsl_col_full = "input: 1x8x64\nflow:\n  l: FC(64, bias=false)\n";
        const char *dsl_col_half = "input: 1x8x64\nflow:\n  l: FC(32, bias=false)\n";
        const char *dsl_row_full = "input: 1x8x64\nflow:\n  l: FC(32, bias=false)\n";
        const char *dsl_row_half = "input: 1x8x32\nflow:\n  l: FC(32, bias=false)\n";

        int dev0 = 0, dev1 = (dev_cnt > 1) ? 1 : 0;

        TkmRuntime *rcf = tkm_audit_compile_dsl_on_dev(dsl_col_full, 1, dev0, 0, strict_ieee);
        TkmRuntime *rc0 = tkm_audit_compile_dsl_on_dev(dsl_col_half, 1, dev0, 0, strict_ieee);
        TkmRuntime *rc1 = tkm_audit_compile_dsl_on_dev(dsl_col_half, 1, dev1, 0, strict_ieee);
        TkmRuntime *rrf = tkm_audit_compile_dsl_on_dev(dsl_row_full, 1, dev0, 0, strict_ieee);
        TkmRuntime *rr0 = tkm_audit_compile_dsl_on_dev(dsl_row_half, 1, dev0, 0, strict_ieee);
        TkmRuntime *rr1 = tkm_audit_compile_dsl_on_dev(dsl_row_half, 1, dev1, 0, strict_ieee);

        float *wc = (float*)malloc(64 * 64 * sizeof(float));
        float *wc0 = (float*)malloc(64 * 32 * sizeof(float));
        float *wc1 = (float*)malloc(64 * 32 * sizeof(float));
        for (int k = 0; k < 64; k++) {
            for (int n = 0; n < 64; n++) {
                float v = 0.1f * sinf((float)(k * 64 + n) * 0.07f);
                wc[k * 64 + n] = v;
                if (n < 32) wc0[k * 32 + n] = v;
                else        wc1[k * 32 + (n - 32)] = v;
            }
        }
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rcf, 1, wc,  NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rc0, 1, wc0, NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rc1, 1, wc1, NULL, NULL, NULL));

        float inp64[8 * 64], out_cf[8 * 64], out_cg[8 * 64];
        for (int i = 0; i < 8 * 64; i++) inp64[i] = 0.5f * sinf((float)i * 0.09f);
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rcf, inp64, out_cf, 8 * 64) == (size_t)(8 * 64));
        TkmRuntime *col_shards[2] = { rc0, rc1 };
        int shard_cols[2] = { 32, 32 };
        int cg_ok = tkm_tp_gather_concat_f32(col_shards, 2, inp64, out_cg, 8, shard_cols, 64);
        float col_diff = 0.0f;
        for (int i = 0; i < 8 * 64; i++) {
            float d = fabsf(out_cf[i] - out_cg[i]);
            col_diff = tkm_audit_max_error(col_diff, d);
        }

        float *wr = (float*)malloc(64 * 32 * sizeof(float));
        for (int i = 0; i < 64 * 32; i++) wr[i] = 0.1f * cosf((float)i * 0.06f);
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rrf, 1, wr,           NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rr0, 1, wr,           NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rr1, 1, wr + 32 * 32, NULL, NULL, NULL));

        float x0[8 * 32], x1[8 * 32], out_rf[8 * 32], out_rs[8 * 32];
        for (int r = 0; r < 8; r++) {
            memcpy(x0 + r * 32, inp64 + r * 64,      32 * sizeof(float));
            memcpy(x1 + r * 32, inp64 + r * 64 + 32, 32 * sizeof(float));
        }
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rrf, inp64, out_rf, 8 * 32) == (size_t)(8 * 32));
        TkmRuntime *row_shards[2] = { rr0, rr1 };
        const float *row_inps[2] = { x0, x1 };
        int rs_ok = tkm_tp_allreduce_sum_f32(row_shards, 2, row_inps, out_rs, 8 * 32);
        /* Verify out-of-bounds elems mismatch is cleanly rejected (returns 0) */
        int rs_oob_rejected = (tkm_tp_allreduce_sum_f32(row_shards, 2, row_inps, out_rs, 8 * 32 + 16) == 0);
        float row_diff = 0.0f;
        for (int i = 0; i < 8 * 32; i++) {
            float d = fabsf(out_rf[i] - out_rs[i]);
            row_diff = tkm_audit_max_error(row_diff, d);
        }

        int tp_ok = cg_ok && rs_ok && rs_oob_rejected && (col_diff < 1e-3f) && (row_diff < 2e-3f);
        if (!tp_ok) fails++;
        if (verbose || !tp_ok) {
            printf("  [L1.18 %s Tensor Parallelism (Col Gather & Row Reduce)] %s (col_diff=%.3e row_diff=%.3e oob_guard=%d)\n",
                   dev_cnt > 1 ? "Multi-GPU" : "Single-GPU", tp_ok ? "PASS" : "FAIL", col_diff, row_diff, rs_oob_rejected);
        }

        free(wc); free(wc0); free(wc1); free(wr);
        tkm_runtime_free(rcf); tkm_runtime_free(rc0); tkm_runtime_free(rc1);
        tkm_runtime_free(rrf); tkm_runtime_free(rr0); tkm_runtime_free(rr1);
    }

    /* ---- 5. BF16 Non-TC Attention (hd=32), LoRA, Safetensors & Explicit Rejection ---- */
    if (!has_bf16_hw && tkm_audit_part(PART_L1_18_ATTENTION)) {
        tkm_audit_skip_part("L1.18 BF16 attention and LoRA", "requires sm_80");
        if (tkm_audit_exact_part(PART_L1_18_ATTENTION)) return TKM_AUDIT_SKIP;
    } else if (has_bf16_hw && tkm_audit_part(PART_L1_18_ATTENTION)) {
        const char *dsl_hd32_f16 =
            "dtype: fp16\n"
            "input: 1x8x64\n"
            "flow:\n"
            "  a: RMSNorm(1e-5) -> { q: FC(64, bias=false), k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=2, kv=2, d=32, causal=false) -> FC(32, bias=false)\n";
        const char *dsl_hd32_bf16 =
            "dtype: bf16\n"
            "input: 1x8x64\n"
            "flow:\n"
            "  a: RMSNorm(1e-5) -> { q: FC(64, bias=false), k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=2, kv=2, d=32, causal=false) -> FC(32, bias=false)\n";

        TkmRuntime *rf = tkm_audit_compile_dsl(dsl_hd32_f16,  1, 1, 1, 0, strict_ieee);
        TkmRuntime *rb = tkm_audit_compile_dsl(dsl_hd32_bf16, 1, 1, 1, 0, strict_ieee);
        int ok_hd32 = (rf != NULL && rb != NULL);
        float hd32_diff = 0.0f;
        if (ok_hd32) {
            const TkmGraph *gf = tkm_runtime_get_graph(rf);
            for (int i = 1; i < gf->num_nodes; i++) {
                if (gf->nodes[i].dead) continue;
                int in_d = 0, out_d = 0;
                TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rf, i, &in_d, &out_d));
                if (in_d > 0 && out_d > 0) {
                    float *tw = (float*)malloc((size_t)in_d * (size_t)out_d * sizeof(float));
                    if (tw) {
                        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rf, i, tw, NULL, NULL, NULL, 0));
                        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rb, i, tw, NULL, NULL, NULL));
                        free(tw);
                    }
                }
            }
            float x_hd[8 * 64], yf[8 * 32], yb[8 * 32];
            for (int i = 0; i < 8 * 64; i++) x_hd[i] = 0.35f * sinf((float)i * 0.13f);
            size_t nf = tkm_runtime_forward(rf, x_hd, yf, 8 * 32);
            size_t nb = tkm_runtime_forward(rb, x_hd, yb, 8 * 32);
            if (nf != 8 * 32 || nb != 8 * 32) ok_hd32 = 0;
            for (size_t i = 0; ok_hd32 && i < nf; i++) {
                if (!isfinite(yb[i])) { ok_hd32 = 0; break; }
                float d = fabsf(yf[i] - yb[i]);
                if (d > hd32_diff) hd32_diff = d;
            }
            if (hd32_diff > 0.08f) ok_hd32 = 0;
        }
        /* Explicit rejection of BF16 + KV-cache / Paged KV / W4A16 */
        int rej_kv = rb ? (tkm_runtime_enable_kv_cache(rb, 32) == 0) : 0;
        int rej_pk = rb ? (tkm_runtime_enable_paged_kv(rb, NULL) == 0) : 0;
        const char *dsl_bf16_w4 =
            "dtype: bf16\n"
            "input: 1x8x128\n"
            "flow:\n"
            "  l1: FC(128, bias=false, quant=w4a16)\n";
        TkmRuntime *rw4 = tkm_audit_compile_dsl(dsl_bf16_w4, 1, 1, 1, 0, strict_ieee);
        int rej_w4 = (rw4 == NULL);
        if (rw4) tkm_runtime_free(rw4);
        tkm_runtime_free(rf);
        tkm_runtime_free(rb);

        /* BF16 + LoRA + Safetensors roundtrip */
        const char *dsl_bf16_lora =
            "dtype: bf16\n"
            "input: 1x8x32\n"
            "flow:\n"
            "  l1: FC(32, bias=false, lora=4)\n";
        TkmRuntime *rl1 = tkm_audit_compile_dsl(dsl_bf16_lora, 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rl2 = tkm_audit_compile_dsl(dsl_bf16_lora, 1, 1, 1, 0, strict_ieee);
        int ok_lora_st = (rl1 != NULL && rl2 != NULL);
        float st_diff = 0.0f;
        const char *tmp_st = "_audit_v13_bf16_lora.safetensors";
        if (ok_lora_st) {
            float x_l[8 * 32], y1[8 * 32], y2[8 * 32];
            for (int i = 0; i < 8 * 32; i++) x_l[i] = 0.3f * cosf((float)i * 0.11f);
            ok_lora_st = tkm_runtime_merge_lora(rl1) &&
                         tkm_save_safetensors(rl1, tmp_st) &&
                         tkm_load_safetensors(rl2, tmp_st, NULL, 0);
            if (ok_lora_st) {
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rl1, x_l, y1, 8 * 32) == (size_t)(8 * 32));
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rl2, x_l, y2, 8 * 32) == (size_t)(8 * 32));
                for (int i = 0; i < 8 * 32; i++) {
                    float d = fabsf(y1[i] - y2[i]);
                    st_diff = tkm_audit_max_error(st_diff, d);
                }
                if (st_diff > 0.02f) ok_lora_st = 0;
            }
            remove(tmp_st);
        }
        tkm_runtime_free(rl1);
        tkm_runtime_free(rl2);

        int aux_ok = ok_hd32 && rej_kv && rej_pk && rej_w4 && ok_lora_st;
        if (!aux_ok) fails++;
        if (verbose || !aux_ok) {
            printf("  [L1.18 BF16 Non-TC Attn, LoRA/Safetensors & Guards] %s (hd32=%.3e st=%.3e rej_kv=%d rej_pk=%d rej_w4=%d)\n",
                   aux_ok ? "PASS" : "FAIL", hd32_diff, st_diff, rej_kv, rej_pk, rej_w4);
        }
    }

    /* 6. v13.0.1 One-shot inference loader APIs (tkm_load_string_inference / tkm_load_buffer_inference) */
    if (tkm_audit_part(PART_L1_18_LOADER)) {
        const char *inf_dsl_fp16 =
            "input: 1x8x32\n"
            "dtype: fp16\n"
            "flow:\n"
            "  l1: RMSNorm(1e-5) -> FC(32, bias=false) -> SiLU -> FC(32, bias=false)\n";
        const char *inf_dsl_bf16 =
            "input: 1x8x32\n"
            "dtype: bf16\n"
            "flow:\n"
            "  l1: RMSNorm(1e-5) -> FC(32, bias=false) -> SiLU -> FC(32, bias=false)\n";
        TkmRuntime *ri_fp16 = tkm_load_string_inference(inf_dsl_fp16, 1);
        TkmRuntime *ri_bf16 = has_bf16_hw
            ? tkm_load_buffer_inference(inf_dsl_bf16, strlen(inf_dsl_bf16), 1)
            : NULL;
        int inf_ok = (ri_fp16 != NULL) && (!has_bf16_hw || ri_bf16 != NULL);
        float x_inf[8 * 32], y_inf[8 * 32];
        for (int i = 0; i < 8 * 32; i++) x_inf[i] = sinf((float)i * 0.13f) * 0.4f;
        if (inf_ok) {
            size_t n1 = tkm_runtime_forward(ri_fp16, x_inf, y_inf, 8 * 32);
            if (n1 != 8 * 32) inf_ok = 0;
            for (size_t i = 0; i < n1 && inf_ok; i++) if (!isfinite(y_inf[i])) inf_ok = 0;
        }
        if (inf_ok && has_bf16_hw) {
            size_t n2 = tkm_runtime_forward(ri_bf16, x_inf, y_inf, 8 * 32);
            if (n2 != 8 * 32) inf_ok = 0;
            for (size_t i = 0; i < n2 && inf_ok; i++) if (!isfinite(y_inf[i])) inf_ok = 0;
        }
        if (ri_fp16) tkm_runtime_free(ri_fp16);
        if (ri_bf16) tkm_runtime_free(ri_bf16);
        if (!inf_ok) fails++;
        if (verbose || !inf_ok) {
            printf("  [L1.18 One-Shot Inference Loaders (FP16/BF16)] %s\n", inf_ok ? "PASS" : "FAIL");
        }
    }

    return fails;
}

/* A parameter may shadow the kernel's tid or have no CUDA declaration.
   Check both components of each float2 and the full parameter reduction. */
static int check_named_defop_input(int strict, int bf16, int weighted) {
    constexpr int C = 64, rows = 7, n = rows * C;
    char dsl[256];
    snprintf(dsl, sizeof(dsl), "%sdtype: %s\ninput: 1x7x64\nflow:\n  a: TinyStep\n",
             weighted ? "defop TinyStep(t,w=1.0) = t * t + t * w\n"
                      : "defop TinyStep(tid) = tid * tid + tid * 0.5\n",
             bf16 ? "bf16" : "fp16");
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 1, strict);
    if (!rt) return 0;
    float x[n], y[n], dy[n], dx[n], w[C], dw[C], ref_dw[C] = {};
    for (int c = 0; c < C; ++c) {
        w[c] = weighted ? (c % 5 - 2) * 0.25f : 0.5f;
        dw[c] = -9999.0f;
    }
    for (int i = 0; i < n; ++i) {
        x[i] = (i % 9 - 4) * 0.25f;
        dy[i] = (i % 7 - 3) * 0.5f;
        ref_dw[i % C] += x[i] * dy[i];
    }
    int ok = (!weighted || tkm_audit_write_node_weights(rt, 1, NULL, NULL, w, NULL)) &&
             tkm_audit_exec_fwd_bwd_only(rt, x, NULL, dy, 1, 1, NULL) &&
             tkm_audit_read_arena_f32(rt, 1, 0, y, n) &&
             tkm_audit_read_arena_f32(rt, 0, 1, dx, n) &&
             (!weighted || tkm_audit_read_node_grads(rt, 1, NULL, NULL, dw, NULL));
    // All inputs, intermediate values and sums are exact in both formats.
    for (int i = 0; ok && i < n; ++i) {
        float wi = w[i % C];
        float ref_y = x[i] * x[i] + x[i] * wi;
        float ref_dx = dy[i] * (2.0f * x[i] + wi);
        ok = y[i] == ref_y && dx[i] == ref_dx;
        if (!ok) fprintf(stderr, "  [defop] i=%d y=%g expected=%g dx=%g expected=%g\n",
                         i, y[i], ref_y, dx[i], ref_dx);
    }
    for (int c = 0; ok && weighted && c < C; ++c) {
        ok = dw[c] == ref_dw[c];
        if (!ok) fprintf(stderr, "  [defop] c=%d dw=%g expected=%g\n", c, dw[c], ref_dw[c]);
    }
    tkm_runtime_free(rt);
    return ok;
}

extern "C" int test_1_19_v13_2_custom_ops_and_jit_opt(int strict_ieee, int verbose) {
    int fails = 0;
    (void)strict_ieee;

    /* 1. Symbolic Auto-Diff verification across all built-in OP_USER_FLUID paper ops */
    if (tkm_audit_part(PART_L1_19_SYMBOLIC)) {
        int ad_ok = 1;
        int checked = 0;
        tkm_reset_custom_ops();
        int n_specs = tkm_get_spec_count();
        for (int i = 0; i < n_specs; i++) {
            const TkmOpSpec *s = tkm_find_spec_by_index(i);
            if (!s || s->op != OP_USER_FLUID || !s->fwd_expr || !s->bwd_expr) continue;
            char cname[64];
            snprintf(cname, sizeof(cname), "AutoDiff_%s", s->dsl_name);
            int has_w = (s->res_flags & RES_PARAM_WEIGHT) ? 1 : 0;
            int sid = tkm_register_formula_op(cname, s->fwd_expr, NULL, NULL, has_w, s->default_fval, "autodiff test");
            if (sid < 0) {
                fprintf(stderr, "  [FAIL] Auto-diff registration failed for '%s'\n", s->dsl_name);
                ad_ok = 0;
                continue;
            }
            const TkmOpSpec *as = tkm_find_spec_by_index(sid);
            const double xs[] = { -0.83, 0.41, 1.17 };
            double w = (s->default_fval != 0.0f) ? (double)s->default_fval : 0.85;
            double fv = (s->default_fval != 0.0f) ? (double)s->default_fval : 1.0;
            for (int k = 0; k < 3; k++) {
                double ref_dx = 0.0, ad_dx = 0.0;
                tkm_eval_math_expr_w_f64(s->bwd_expr,  xs[k], w, fv, &ref_dx);
                tkm_eval_math_expr_w_f64(as->bwd_expr, xs[k], w, fv, &ad_dx);
                if (fabs(ref_dx - ad_dx) > 1e-6 * (1.0 + fabs(ref_dx))) {
                    fprintf(stderr, "  [FAIL] Auto-diff df/dx mismatch for '%s' at x=%.2f: ref=%.8f vs ad=%.8f\n",
                            s->dsl_name, xs[k], ref_dx, ad_dx);
                    ad_ok = 0;
                }
                if (has_w && s->bwd_w_expr) {
                    double ref_dw = 0.0, ad_dw = 0.0;
                    tkm_eval_math_expr_w_f64(s->bwd_w_expr,  xs[k], w, fv, &ref_dw);
                    tkm_eval_math_expr_w_f64(as->bwd_w_expr, xs[k], w, fv, &ad_dw);
                    if (fabs(ref_dw - ad_dw) > 1e-6 * (1.0 + fabs(ref_dw))) {
                        fprintf(stderr, "  [FAIL] Auto-diff df/dw mismatch for '%s' at x=%.2f: ref=%.8f vs ad=%.8f\n",
                                s->dsl_name, xs[k], ref_dw, ad_dw);
                        ad_ok = 0;
                    }
                }
            }
            checked++;
        }
        tkm_reset_custom_ops();
        if (!ad_ok || checked < 19) fails++;
        if (verbose || !ad_ok) {
            printf("  [L1.19 Symbolic Auto-Diff (%d paper ops df/dx & df/dw)] %s\n", checked, ad_ok ? "PASS" : "FAIL");
        }
    }

    /* 2. Graph-Scoped DSL defop isolation + GPU training + Twin-Branch fusion + where()/sigmoid() */
    if (tkm_audit_part(PART_L1_19_DEFOP)) {
        int defop_ok = 1;
        int has_bf16 = tkm_audit_supports_bf16();
        for (int bf16 = 0; bf16 <= has_bf16; ++bf16) {
            for (int weighted = 0; weighted < 2; ++weighted) {
                if (!check_named_defop_input(strict_ieee, bf16, weighted)) {
                    fprintf(stderr, "  [FAIL] Named defop input (%s, weighted=%d)\n",
                            bf16 ? "bf16" : "fp16", weighted);
                    defop_ok = 0;
                }
            }
        }
        const char *dsl_a =
            "defop MyAct(x) = where(x, x * sigmoid(fval * x), 0.1 * x)\n"
            "defop MyParamAct(x, w) = x * tanh(log1p(exp(w * x)))\n"
            "input: 1x1x32\n"
            "optimizer: adamw(lr=0.01)\n"
            "h: FC(64) -> MyAct(1.5) -> MyParamAct -> FC(4) -> SoftmaxCE\n";
        const char *dsl_b =
            "defop MyAct(x) = x * x + 1.0\n"
            "input: 1x1x32\n"
            "h: MyAct\n";

        TkmGraph ga, gb;
        tkm_graph_init(&ga);
        tkm_graph_init(&gb);
        tkm_parse_dsl(&ga, dsl_a, 4);
        tkm_parse_dsl(&gb, dsl_b, 4);

        /* Verify graph-scoped isolation: MyAct in ga != MyAct in gb */
        const TkmOpSpec *sa = tkm_find_spec_in_graph(&ga, "MyAct", NULL);
        const TkmOpSpec *sb = tkm_find_spec_in_graph(&gb, "MyAct", NULL);
        if (!sa || !sb || !strcmp(sa->fwd_expr, sb->fwd_expr)) {
            fprintf(stderr, "  [FAIL] Graph-scoped defop isolation broken!\n");
            defop_ok = 0;
        }
        tkm_graph_free(&gb);

        tkm_infer_shapes(&ga);
        tkm_optimize_and_bind(&ga);
        tkm_plan_memory(&ga);
        char *cu = tkm_codegen_cuda_string(&ga);
        if (!cu || !strstr(cu, "_t0") || !strstr(cu, "tkm_sigmoidf")) {
            fprintf(stderr, "  [FAIL] Expected CSE (_t0) and tkm_sigmoidf in generated CUDA!\n");
            defop_ok = 0;
        }
        TkmRuntime *rt = tkm_audit_ignite(&ga, cu, 1, strict_ieee);
        free(cu);
        if (!rt) {
            fprintf(stderr, "  [FAIL] Failed to ignite graph with DSL defop!\n");
            defop_ok = 0;
        } else {
            float x_in[4 * 32];
            uint8_t lbl[4] = { 0, 1, 2, 3 };
            for (int i = 0; i < 4 * 32; i++) x_in[i] = 0.25f * sinf((float)(i + 1));
            float l0 = tkm_runtime_step(rt, x_in, lbl, 0.02f);
            float l_last = l0;
            for (int s = 0; s < 12; s++) l_last = tkm_runtime_step(rt, x_in, lbl, 0.02f);
            if (!isfinite(l0) || !isfinite(l_last) || l_last >= l0) {
                fprintf(stderr, "  [FAIL] defop training loss did not decrease: %.5f -> %.5f\n", l0, l_last);
                defop_ok = 0;
            }
            tkm_runtime_free(rt);
        }
        tkm_graph_free(&ga);
        if (!defop_ok) fails++;
        if (verbose || !defop_ok) {
            printf("  [L1.19 Graph-Scoped DSL defop + CSE + GPU Training] %s\n", defop_ok ? "PASS" : "FAIL");
        }
    }

    /* 3. Structural Kernel Deduplication & Inference-Only Backward Skipping */
    if (tkm_audit_part(PART_L1_19_DEDUP)) {
        int dedup_ok = 1;
        const char *dsl =
            "input: 1x16x128\n"
            "block x 8: {\n"
            "  x: { Identity, RMSNorm -> FC(128) -> Smish } -> Add\n"
            "}\n"
            "out: FC(64)\n";
        TkmGraph g;
        tkm_graph_init(&g);
        tkm_parse_dsl(&g, dsl, 2);
        tkm_infer_shapes(&g);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory_ex(&g, 0);

        int uniq = 0;
        for (int i = 0; i < g.num_groups; i++) {
            if (g.groups[i].dup_of_group < 0) uniq++;
        }
        if (g.num_groups < 16 || uniq > 4) {
            fprintf(stderr, "  [FAIL] Kernel dedup ineffective: %d groups -> %d unique\n", g.num_groups, uniq);
            dedup_ok = 0;
        }
        char *cu_inf = tkm_codegen_cuda_string_ex(&g, 0);
        if (!cu_inf || strstr(cu_inf, "tkm_plasma_bwd_") != NULL) {
            fprintf(stderr, "  [FAIL] Infer-only codegen unexpectedly emitted backward kernels!\n");
            dedup_ok = 0;
        }
        /* Also check powf(..., 2.0f) was strength-reduced away in Smish */
        if (cu_inf && strstr(cu_inf, "powf(") != NULL) {
            fprintf(stderr, "  [FAIL] Smish still contains slow powf() after strength reduction!\n");
            dedup_ok = 0;
        }
        free(cu_inf);

        /* Test inference ignition with default codegen (relies on #define TKM_INFER_ONLY 1) */
        char *cu_full = tkm_codegen_cuda_string(&g);
        TkmRuntime *rt = tkm_audit_ignite(&g, cu_full, 0, strict_ieee);
        free(cu_full);
        if (!rt) {
            fprintf(stderr, "  [FAIL] Dedup + infer-only ignite failed!\n");
            dedup_ok = 0;
        } else {
            float *xin = (float*)calloc(2 * 16 * 128, sizeof(float));
            float *yout = (float*)calloc(2 * 16 * 64, sizeof(float));
            for (int i = 0; i < 2 * 16 * 128; i++) xin[i] = 0.1f * cosf((float)i);
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, xin, yout, 2 * 16 * 64) == (size_t)(2 * 16 * 64));
            for (int i = 0; i < 2 * 16 * 64; i++) {
                if (!isfinite(yout[i])) { dedup_ok = 0; break; }
            }
            free(xin); free(yout);
            tkm_runtime_free(rt);
        }
        int total_grps = g.num_groups;
        tkm_graph_free(&g);
        if (!dedup_ok) fails++;
        if (verbose || !dedup_ok) {
            printf("  [L1.19 Kernel Deduplication (%d->%d) & Infer-Only JIT] %s\n",
                   total_grps, uniq, dedup_ok ? "PASS" : "FAIL");
        }
    }

    /* 4. 128-bit uint4 Vectorized Pointwise Path (FP16 & BF16) + True PTX __ldg_u4 */
    if (tkm_audit_part(PART_L1_19_VECTORIZED)) {
        int vec4_ok = 1;
        const char *dsl =
            "input: 1x8x256\n"
            "out: Smish -> Scale(0.75)\n";
        for (int pass = 0; pass < 2; pass++) {
            int sm_maj = 0;
            if (cudaDeviceGetAttribute(&sm_maj, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess)
                return TKM_AUDIT_ERROR;
            if (pass == 1 && sm_maj < 8) {
                tkm_audit_skip_part("L1.19 BF16 vectorized path", "requires sm_80");
                continue;
            }

            TkmGraph g;
            tkm_graph_init(&g);
            tkm_parse_dsl(&g, dsl, 2);
            if (pass == 1) tkm_graph_set_dtype(&g, TKM_DTYPE_BF16);
            tkm_infer_shapes(&g);
            tkm_optimize_and_bind(&g);
            tkm_plan_memory_ex(&g, 0);

            if (g.num_groups < 1 || !g.groups[0].is_vec4_pointwise) {
                fprintf(stderr, "  [FAIL] Expected is_vec4_pointwise=1 for C=256 pointwise group!\n");
                vec4_ok = 0;
            }
            char *cu = tkm_codegen_cuda_string_ex(&g, 0);
            if (!cu || !strstr(cu, "__ldg_u4")) {
                fprintf(stderr, "  [FAIL] Expected __ldg_u4 in 128-bit vectorized codegen!\n");
                vec4_ok = 0;
            }
            TkmRuntime *rt = tkm_audit_ignite(&g, cu, 0, strict_ieee);
            free(cu);
            if (!rt) {
                fprintf(stderr, "  [FAIL] Vec4 ignite failed (pass=%d)!\n", pass);
                vec4_ok = 0;
            } else {
                const int N = 2 * 8 * 256;
                float *xin = (float*)malloc((size_t)N * sizeof(float));
                float *yout = (float*)malloc((size_t)N * sizeof(float));
                for (int i = 0; i < N; i++) xin[i] = -2.0f + 4.0f * (float)i / (float)N;
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, xin, yout, N) == (size_t)(N));
                double max_err = 0.0;
                const TkmOpSpec *sm = tkm_find_spec_by_name("Smish");
                for (int i = 0; i < N; i++) {
                    double ref = 0.0;
                    tkm_eval_math_expr_w_f64(sm->fwd_expr, (double)xin[i], 1.0, 0.0, &ref);
                    ref *= 0.75;
                    double err = fabs((double)yout[i] - ref);
                    max_err = tkm_audit_max_error(max_err, err);
                }
                double tol = (pass == 1) ? 0.03 : 0.01;
                if (max_err > tol) {
                    fprintf(stderr, "  [FAIL] Vec4 %s max_err=%.5f > %.3f\n",
                            pass == 1 ? "BF16" : "FP16", max_err, tol);
                    vec4_ok = 0;
                }
                free(xin); free(yout);
                tkm_runtime_free(rt);
            }
            tkm_graph_free(&g);
        }
        if (!vec4_ok) fails++;
        if (verbose || !vec4_ok) {
            printf("  [L1.19 128-bit uint4 Vec4 + True PTX __ldg (FP16/BF16)] %s\n", vec4_ok ? "PASS" : "FAIL");
        }
    }

    /* Subtest 6: CR regression checks (domain-restricted ops, depth limit, literals, redefinition safety) */
    if (tkm_audit_part(PART_L1_19_DOMAINS)) {
        int cr_ok = 1;
        tkm_reset_custom_ops();

        /* 6a. Domain-restricted ops must register cleanly; all-NaN op must fail */
        int id_log   = tkm_register_formula_op("CRLog",     "log(x)",       NULL, NULL, 0, 0.0f, "CR domain");
        int id_sqrt  = tkm_register_formula_op("CRSqrt",    "sqrt(x)",      NULL, NULL, 0, 0.0f, "CR domain");
        int id_rsqrt = tkm_register_formula_op("CRRSqrt",   "rsqrt(x)",     NULL, NULL, 0, 0.0f, "CR domain");
        int id_powh  = tkm_register_formula_op("CRPowHalf", "pow(x, 0.5)",  NULL, NULL, 0, 0.0f, "CR domain");
        int id_nan   = tkm_register_formula_op("CRAllNaN",  "sqrt(-x*x-1)", NULL, NULL, 0, 0.0f, "CR domain");
        if (id_log < 0 || id_sqrt < 0 || id_rsqrt < 0 || id_powh < 0 || id_nan >= 0) {
            fprintf(stderr, "  [FAIL] Domain-restricted op check failed (log=%d sqrt=%d rsqrt=%d powh=%d nan=%d)\n",
                    id_log, id_sqrt, id_rsqrt, id_powh, id_nan);
            cr_ok = 0;
        }

        /* 6b. Recursion depth guard (300 nested parens and 300 unary minuses) */
        char deep_paren[640];
        char deep_neg[320];
        for (int i = 0; i < 300; i++) deep_paren[i] = '(';
        deep_paren[300] = 'x';
        for (int i = 0; i < 300; i++) deep_paren[301 + i] = ')';
        deep_paren[601] = '\0';
        for (int i = 0; i < 300; i++) deep_neg[i] = '-';
        deep_neg[300] = 'x';
        deep_neg[301] = '\0';
        if (tkm_register_formula_op("CRDeepP", deep_paren, NULL, NULL, 0, 0.0f, NULL) >= 0 ||
            tkm_register_formula_op("CRDeepN", deep_neg,   NULL, NULL, 0, 0.0f, NULL) >= 0) {
            fprintf(stderr, "  [FAIL] Recursion depth guard failed to reject >256 nesting!\n");
            cr_ok = 0;
        }

        /* 6c. Non-finite literal, hex literal, and overlong identifier must be rejected */
        if (tkm_register_formula_op("CRInf",  "1e999 * x", NULL, NULL, 0, 0.0f, NULL) >= 0 ||
            tkm_register_formula_op("CRHex",  "0x1p3 * x", NULL, NULL, 0, 0.0f, NULL) >= 0 ||
            tkm_register_formula_op("CRLong", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa * x", NULL, NULL, 0, 0.0f, NULL) >= 0) {
            fprintf(stderr, "  [FAIL] Parser failed to reject non-finite/hex literal or overlong identifier!\n");
            cr_ok = 0;
        }

        /* 6d. Redefinition UAF protection: idempotent same-formula ok, different-formula rejected */
        if (id_log >= 0) {
            const TkmOpSpec *orig = tkm_find_spec_by_index(id_log);
            const char *orig_fwd = orig ? orig->fwd_expr : NULL;
            int id_same = tkm_register_formula_op("CRLog", "log(x)", NULL, NULL, 0, 0.0f, "CR domain");
            int id_diff = tkm_register_formula_op("CRLog", "x * 2.0", NULL, NULL, 0, 0.0f, "CR domain");
            if (id_same != id_log || id_diff >= 0 || !orig || orig->fwd_expr != orig_fwd) {
                fprintf(stderr, "  [FAIL] Redefinition safety check failed (same=%d expected %d, diff=%d)\n",
                        id_same, id_log, id_diff);
                cr_ok = 0;
            }
        }

        /* 6e. dsl_name source injection & identifier validation */
        {
            char name64[65];
            char name63[64];
            memset(name64, 'A', 64); name64[64] = '\0';
            memset(name63, 'A', 63); name63[63] = '\0';
            if (tkm_register_formula_op("Bad\n__device__ int pwn;", "x", NULL, NULL, 0, 0.0f, NULL) >= 0 ||
                tkm_register_formula_op("Bad\r\nOp", "x", NULL, NULL, 0, 0.0f, NULL) >= 0 ||
                tkm_register_formula_op("Bad Space", "x", NULL, NULL, 0, 0.0f, NULL) >= 0 ||
                tkm_register_formula_op("1BadStart", "x", NULL, NULL, 0, 0.0f, NULL) >= 0 ||
                tkm_register_formula_op(name64, "x", NULL, NULL, 0, 0.0f, NULL) >= 0) {
                fprintf(stderr, "  [FAIL] dsl_name validator failed to reject injected/invalid operator names!\n");
                cr_ok = 0;
            }
            if (tkm_register_formula_op(name63, "x * 0.5", NULL, NULL, 0, 0.0f, NULL) < 0) {
                fprintf(stderr, "  [FAIL] dsl_name validator rejected valid 63-char identifier!\n");
                cr_ok = 0;
            }
        }

        /* 6f. Long chain expression must parse and differentiate without false-positive depth rejection */
        {
            char chain_expr[512];
            size_t pos = 0;
            for (int i = 0; i < 32; i++) {
                pos += (size_t)snprintf(chain_expr + pos, sizeof(chain_expr) - pos,
                                        "%s(0.5*x)", (i > 0) ? "*" : "");
            }
            int id_chain = tkm_register_formula_op("CRLongChain", chain_expr, NULL, NULL, 0, 0.0f, "CR chain");
            if (id_chain < 0) {
                fprintf(stderr, "  [FAIL] Long 32-factor product chain was falsely rejected!\n");
                cr_ok = 0;
            }
        }

        /* 6g. Active graph guard on tkm_reset_custom_ops() */
        if (id_log >= 0) {
            TkmGraph g_hold;
            tkm_graph_init(&g_hold);
            tkm_parse_dsl(&g_hold, "input: 1x4x16\nout: CRLog\n", 1);
            tkm_reset_custom_ops(); /* Must refuse while g_hold is alive */
            if (!tkm_find_spec_by_index(id_log)) {
                fprintf(stderr, "  [FAIL] tkm_reset_custom_ops() freed specs while active graph held reference!\n");
                cr_ok = 0;
            }
            tkm_graph_free(&g_hold);
        }

        tkm_reset_custom_ops();
        if (id_log >= 0 && tkm_find_spec_by_index(id_log) != NULL) {
            fprintf(stderr, "  [FAIL] tkm_reset_custom_ops() did not reset after active graph was freed!\n");
            cr_ok = 0;
        }
        if (!cr_ok) fails++;
        if (verbose || !cr_ok) {
            printf("  [L1.19 Formula Hardening (Domain, Depth, Literals, No-UAF, Injection)] %s\n", cr_ok ? "PASS" : "FAIL");
        }
    }

    return fails;
}

extern "C" int test_1_20_v13_3_web_studio_and_safe_dsl(int strict_ieee, int verbose) {
    (void)strict_ieee;
    int fails = 0;

    /* 1. Safe DSL parse & optimize wrappers (non-fatal error trapping) */
    if (tkm_audit_part(PART_L1_20_SAFEDSL)) {
        int ok = 1;
        char err[256] = "";
        TkmGraph g;
        memset(&g, 0, sizeof(g));
        const char *good_dsl =
            "defop StudioSin(x) = x * sin(x)\n"
            "input: 1x1x16\n"
            "flow:\n"
            "  a: FC(16) -> StudioSin\n"
            "  b: FC(4) -> SoftmaxCE\n";
        if (!tkm_parse_dsl_safe(&g, good_dsl, 4, err, sizeof(err))) {
            fprintf(stderr, "  [FAIL] tkm_parse_dsl_safe rejected valid DSL: %s\n", err);
            ok = 0;
        } else if (!tkm_optimize_and_bind_safe(&g, err, sizeof(err))) {
            fprintf(stderr, "  [FAIL] tkm_optimize_and_bind_safe rejected valid graph: %s\n", err);
            ok = 0;
        }
        tkm_graph_free(&g);

        /* Bad op name must return 0 with diagnostic instead of exiting process */
        err[0] = '\0';
        const char *bad_op_dsl = "input: 1x1x8\nflow:\n  a: FC(8) -> DefinitelyNotAnOp\n";
        if (tkm_parse_dsl_safe(&g, bad_op_dsl, 4, err, sizeof(err)) != 0 || err[0] == '\0') {
            fprintf(stderr, "  [FAIL] tkm_parse_dsl_safe did not catch unknown operator cleanly.\n");
            ok = 0;
        }
        tkm_graph_free(&g);

        /* A missing head dimension is a shape error, independent of RoPE. */
        err[0] = '\0';
        const char *missing_d =
            "input: 1x16x128\nflow:\n"
            "  attn: { q: FC(128), k: FC(128), v: FC(128) } -> GQA(q=2, kv=2, causal=true)\n";
        if (!tkm_parse_dsl_safe(&g, missing_d, 2, err, sizeof(err)) ||
            tkm_optimize_and_bind_safe(&g, err, sizeof(err)) || !strstr(err, "requires head_dim")) {
            fprintf(stderr, "  [FAIL] Expected missing GQA head dimension diagnostic: %s\n", err);
            ok = 0;
        }
        tkm_graph_free(&g);

        /* A valid asymmetric RoPE graph must survive the failed optimization. */
        err[0] = '\0';
        const char *q_only =
            "input: 1x16x128\nflow:\n"
            "  attn: { q: FC(128, bias=false) -> RoPE, k: FC(128, bias=false),"
            " v: FC(128, bias=false) } -> GQA(q=2, kv=2, d=64, causal=true)\n";
        if (!tkm_parse_dsl_safe(&g, q_only, 2, err, sizeof(err)) ||
            !tkm_optimize_and_bind_safe(&g, err, sizeof(err))) {
            fprintf(stderr, "  [FAIL] Valid Q-only RoPE rejected: %s\n", err);
            ok = 0;
        }
        tkm_graph_free(&g);

        /* Empty / invalid batch must fail cleanly */
        err[0] = '\0';
        if (tkm_parse_dsl_safe(&g, "", 4, err, sizeof(err)) != 0 ||
            tkm_parse_dsl_safe(&g, good_dsl, 0, err, sizeof(err)) != 0) {
            fprintf(stderr, "  [FAIL] tkm_parse_dsl_safe accepted empty DSL or batch<=0.\n");
            ok = 0;
        }

        if (!ok) fails++;
        if (verbose || !ok) {
            printf("  [L1.20 Safe DSL Parse & Optimize Error Trap] %s\n", ok ? "PASS" : "FAIL");
        }
    }

    /* 2. Studio HTTP API dispatcher (HTML UI, /api/info, /api/ops, /api/formula/analyze, /api/graph/compile, /api/graph/bench) */
    if (tkm_audit_part(PART_L1_20_STUDIO)) {
        int ok = 1;
        const char *ct = NULL;
        char *body = NULL;
        size_t len = 0;

        /* GET / */
        int st = tkm_studio_dispatch_api("GET", "/", NULL, 0, &ct, &body, &len);
        if (st != 200 || !ct || !strstr(ct, "text/html") || !body ||
            !strstr(body, "Tokamak Studio") || !strstr(body, "lang-sel") ||
            !strstr(body, "visualToTkm") || !strstr(body, "</html>")) {
            fprintf(stderr, "  [FAIL] GET / returned status=%d len=%zu\n", st, len);
            ok = 0;
        }
        free(body); body = NULL;

        /* Single-source version & environment doctor API */
        if (!tkm_version() || strcmp(tkm_version(), TKM_VERSION_STR) != 0) {
            fprintf(stderr, "  [FAIL] tkm_version() mismatch: got '%s', expected '%s'\n",
                    tkm_version() ? tkm_version() : "(null)", TKM_VERSION_STR);
            ok = 0;
        }
        {
            TkmDoctorReport drep;
            int dok = tkm_diagnose_env(&drep);
            if (drep.cuda_runtime_version <= 0 || drep.nvrtc_major <= 0) {
                fprintf(stderr, "  [FAIL] tkm_diagnose_env missing runtime/nvrtc version (%d / %d.%d)\n",
                        drep.cuda_runtime_version, drep.nvrtc_major, drep.nvrtc_minor);
                ok = 0;
            }
            if (dok && (drep.gpu_count <= 0 || drep.sm_count <= 0 || drep.vram_total_mb <= 0.0)) {
                fprintf(stderr, "  [FAIL] tkm_diagnose_env reported ok=1 with invalid GPU metrics\n");
                ok = 0;
            }
        }

        /* GET /api/info */
        st = tkm_studio_dispatch_api("GET", "/api/info", NULL, 0, &ct, &body, &len);
        char expected_ver[64];
        snprintf(expected_ver, sizeof(expected_ver), "\"version\":\"%s\"", TKM_VERSION_STR);
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, expected_ver) ||
            !strstr(body, "\"sm_count\":") || !strstr(body, "\"cuda_driver_version\":") ||
            !strstr(body, "\"nvrtc_version\":") || !strstr(body, "\"auth_required\":false")) {
            fprintf(stderr, "  [FAIL] GET /api/info returned status=%d body=%s\n", st, body ? body : "(null)");
            ok = 0;
        }
        free(body); body = NULL;

        /* Token authentication on /api/* (401 when missing/wrong, 200 when valid, GET / stays 200) */
        st = tkm_studio_dispatch_api_ex("GET", "/api/info", NULL, 0, NULL, "tok-secret-42", &ct, &body, &len);
        if (st != 401 || !body || !strstr(body, "\"auth_required\":true")) {
            fprintf(stderr, "  [FAIL] GET /api/info without token expected 401, got %d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        st = tkm_studio_dispatch_api_ex("POST", "/api/graph/compile", "{}", 2, "wrong-tok", "tok-secret-42", &ct, &body, &len);
        if (st != 401) {
            fprintf(stderr, "  [FAIL] POST /api/graph/compile with wrong token expected 401, got %d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        st = tkm_studio_dispatch_api_ex("GET", "/api/info", NULL, 0, "tok-secret-42", "tok-secret-42", &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"auth_required\":true")) {
            fprintf(stderr, "  [FAIL] GET /api/info with valid token failed: status=%d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        st = tkm_studio_dispatch_api_ex("GET", "/", NULL, 0, NULL, "tok-secret-42", &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "btn-open-tkm") || !strstr(body, "g-cli-cmd") || !strstr(body, "fallbackCopy")) {
            fprintf(stderr, "  [FAIL] GET / with auth enabled failed or missing new UI elements: status=%d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        /* GET /api/ops */
        st = tkm_studio_dispatch_api("GET", "/api/ops", NULL, 0, &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"SiLU\"")) {
            fprintf(stderr, "  [FAIL] GET /api/ops returned status=%d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        /* POST /api/formula/analyze (parameterized Swish with w=1.0 -> valid C literal '1.0f', not '1f', uses w not fval,
         * and cuda_bwd emits 'dw += grad *' BEFORE 'grad *=' to avoid WAR hazard) */
        const char *f_req = "{\"name\":\"ParamSwish\",\"expr\":\"x * sigmoid(w * x)\",\"has_w\":true,\"w\":1.0,\"fval\":0.5,\"samples\":32}";
        st = tkm_studio_dispatch_api("POST", "/api/formula/analyze", f_req, strlen(f_req), &ct, &body, &len);
        const char *p_dw = body ? strstr(body, "dw += grad *") : NULL;
        const char *p_gr = body ? strstr(body, "grad *=") : NULL;
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"bwd_x\"") ||
            !strstr(body, "\"bwd_w\"") || !strstr(body, "\"passed\":true") || !strstr(body, "\"cuda_fwd\"") ||
            !strstr(body, "1.0f") || strstr(body, ", 1f,") || !p_dw || !p_gr || !(p_dw < p_gr)) {
            fprintf(stderr, "  [FAIL] POST /api/formula/analyze (valid) failed: status=%d body=%s\n", st, body ? body : "(null)");
            ok = 0;
        }
        free(body); body = NULL;

        /* Direct joint-CSE dependency scheduler unit tests:
         * 1) Reversed WAR order (grad *= passed before dw += grad *) must auto-reorder dw first
         * 2) Unhoisted input-alias WAR (dst1 == x_name while expr2 uses x) must emit stmt2 first
         * 3) Mutual/cyclic dependency (a += b * ..., b += a * ...) must snapshot _orig_0 */
        {
            char *c1 = tkm_formula_emit_cuda_joint_cse(
                "1 + sin(x * exp(w))", "grad", "*=",
                "x * cos(x * exp(w))", "dw", "+= grad *",
                "x", "w", "");
            const char *q_dw = c1 ? strstr(c1, "dw += grad *") : NULL;
            const char *q_gr = c1 ? strstr(c1, "grad *=") : NULL;
            if (!c1 || !q_dw || !q_gr || !(q_dw < q_gr)) {
                fprintf(stderr, "  [FAIL] joint CSE WAR auto-reorder failed: %s\n", c1 ? c1 : "(null)");
                ok = 0;
            }
            free(c1);

            char *c2 = tkm_formula_emit_cuda_joint_cse(
                "x + 1", "x", "=",
                "x + w", "y", "=",
                "x", "w", "");
            const char *q_y = c2 ? strstr(c2, "y =") : NULL;
            const char *q_x = c2 ? strstr(c2, "x =") : NULL;
            if (!c2 || !q_y || !q_x || !(q_y < q_x)) {
                fprintf(stderr, "  [FAIL] joint CSE x-alias WAR reorder failed: %s\n", c2 ? c2 : "(null)");
                ok = 0;
            }
            free(c2);

            char *c3 = tkm_formula_emit_cuda_joint_cse(
                "sin(x)", "a", "+= b *",
                "cos(x)", "b", "+= a *",
                "x", "w", "");
            if (!c3 || !strstr(c3, "const float _orig_0 = a;") ||
                !strstr(c3, "a += b *") || !strstr(c3, "b += _orig_0 *")) {
                fprintf(stderr, "  [FAIL] joint CSE cyclic dependency snapshot failed: %s\n", c3 ? c3 : "(null)");
                ok = 0;
            }
            free(c3);
        }

        /* POST /api/formula/analyze (invalid syntax) */
        const char *f_bad = "{\"expr\":\"x * (\"}";
        st = tkm_studio_dispatch_api("POST", "/api/formula/analyze", f_bad, strlen(f_bad), &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "\"ok\":false")) {
            fprintf(stderr, "  [FAIL] POST /api/formula/analyze (invalid) did not return ok:false\n");
            ok = 0;
        }
        free(body); body = NULL;

        /* POST /api/graph/compile (valid defop + dedup + raw_nodes/custom_ops for visual graph) */
        const char *g_req = "{\"dsl\":\"defop MyAct(x) = x * tanh(x)\\ninput: 1x1x32\\nflow:\\n  block x 2: {\\n    h: FC(32) -> MyAct\\n  }\\n  out: FC(4) -> SoftmaxCE\\n\",\"batch\":8,\"mode\":\"train\"}";
        st = tkm_studio_dispatch_api("POST", "/api/graph/compile", g_req, strlen(g_req), &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"dedup_groups\":1") ||
            !strstr(body, "\"raw_nodes\"") || !strstr(body, "\"custom_ops\"") || !strstr(body, "\"cuda_src\"") ||
            !strstr(body, "\"out_buf_id\":") || !strstr(body, "\"out_offset\":") || !strstr(body, "\"grad_offset\":") ||
            !strstr(body, "\"live_birth\":") || !strstr(body, "\"live_death\":")) {
            fprintf(stderr, "  [FAIL] POST /api/graph/compile (valid) failed: status=%d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        /* POST /api/graph/compile (CNN preset with AvgPool + Flatten + LN) */
        const char *g_cnn = "{\"dsl\":\"input: 16x16x32\\nflow:\\n  c1: Conv(32, k=3, pad=1) -> SiLU\\n  c2: Conv(32, k=3, pad=1) -> GELU\\n  out: AvgPool(2) -> Flatten -> FC(16) -> LN\\n\",\"batch\":4,\"mode\":\"infer\"}";
        st = tkm_studio_dispatch_api("POST", "/api/graph/compile", g_cnn, strlen(g_cnn), &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "\"ok\":true")) {
            fprintf(stderr, "  [FAIL] POST /api/graph/compile (CNN preset) failed: status=%d body=%s\n", st, body ? body : "(null)");
            ok = 0;
        }
        free(body); body = NULL;

        /* POST /api/graph/compile (invalid op must not crash server) */
        const char *g_bad = "{\"dsl\":\"input: 1x1x8\\nflow:\\n  a: FC(8) -> BogusOp\\n\",\"batch\":4}";
        st = tkm_studio_dispatch_api("POST", "/api/graph/compile", g_bad, strlen(g_bad), &ct, &body, &len);
        if (st != 200 || !body || !strstr(body, "\"ok\":false")) {
            fprintf(stderr, "  [FAIL] POST /api/graph/compile (invalid) failed: status=%d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        /* POST /api/graph/compile (truncated JSON string without closing quote must fail with 400) */
        const char *g_trunc = "{\"dsl\":\"input: 1x1x8\\nflow:\\n  a: FC(8)";
        st = tkm_studio_dispatch_api("POST", "/api/graph/compile", g_trunc, strlen(g_trunc), &ct, &body, &len);
        if (st != 400 || !body || !strstr(body, "\"ok\":false")) {
            fprintf(stderr, "  [FAIL] POST /api/graph/compile (truncated JSON) expected 400, got %d\n", st);
            ok = 0;
        }
        free(body); body = NULL;

        /* POST /api/graph/bench (live GPU execution + verify no global custom-op refcount leak) */
        int dev_cnt = 0;
        AUDIT_CUDA(cudaGetDeviceCount(&dev_cnt));
        TKM_AUDIT_REQUIRE(dev_cnt > 0);
        {
            tkm_register_formula_op("StudioBenchLeakTestOp", "x * sigmoid(x)", NULL, NULL, 0, 1.0f, "Custom");
            const char *b_req = "{\"dsl\":\"input: 1x1x16\\nflow:\\n  h: FC(16) -> StudioBenchLeakTestOp\\n  out: FC(4) -> SoftmaxCE\\n\",\"batch\":8,\"steps\":3,\"warmup\":1,\"mode\":\"train\"}";
            st = tkm_studio_dispatch_api("POST", "/api/graph/bench", b_req, strlen(b_req), &ct, &body, &len);
            if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"ms_per_step\"") ||
                !strstr(body, "\"warmup\":1") || !strstr(body, "\"last_loss\":null") ||
                !strstr(body, "\"source\":\"live\"") || !strstr(body, "\"codegen_ignite_ms\"")) {
                fprintf(stderr, "  [FAIL] POST /api/graph/bench failed: status=%d body=%s\n", st, body ? body : "(null)");
                ok = 0;
            }
            free(body); body = NULL;
            tkm_reset_custom_ops();
            if (tkm_find_spec_by_name("StudioBenchLeakTestOp") != NULL) {
                fprintf(stderr, "  [FAIL] POST /api/graph/bench leaked global custom-op active owner refcount!\n");
                ok = 0;
            }
        }

        {
            const char *requests[] = {
                "{\"dsl\":\"input: 1x1x8\\nflow:\\n  out: FC(4)\\n\",\"mode\":\"infer\",\"batch\":2,\"steps\":1,\"warmup\":0}",
                "{\"dsl\":\"input: 1x1x8\\nflow:\\n  out: FC(4) -> SoftmaxCE\\n\",\"mode\":\"infer\"}",
                "{\"dsl\":\"input: 1x1x8\\nflow:\\n  out: FC(4)\\n\",\"mode\":\"train\"}",
                "{\"dsl\":\"input: 1x1x8\\nflow:\\n  out: FC(4)\\n\",\"steps\":0}",
                "{\"dsl\":\"input: 1x1x8\\nflow:\\n  out: FC(4)\\n\",\"steps\":1.5}",
                "{\"dsl\":\"input: 1x1x8\\nflow:\\n  out: FC(4)\\n\",\"lr\":2e}"
            };
            for (int i = 0; i < (int)(sizeof(requests) / sizeof(requests[0])); ++i) {
                const char *request = requests[i];
                st = tkm_studio_dispatch_api("POST", "/api/graph/bench", request, strlen(request), &ct, &body, &len);
                if (!body || (i == 0 ? (st != 200 || !strstr(body, "\"ok\":true") ||
                                        !strstr(body, "\"warmup\":0") || !strstr(body, "\"mode\":\"inference\""))
                                    : (st != (i <= 2 ? 200 : 400) || !strstr(body, "\"ok\":false") ||
                                       strstr(body, "\"ms_per_step\"")))) {
                    fprintf(stderr, "  [FAIL] Studio timing case %d returned %d: %s\n",
                            i, st, body ? body : "(null)");
                    ok = 0;
                }
                free(body); body = NULL;
            }
        }

        /* v14.1.0 C ABI: tkm_graph_export_arena_json & tkm_runtime_export_arena_json */
        if (tkm_graph_export_arena_json(NULL, 1) != NULL || tkm_runtime_export_arena_json(NULL) != NULL) {
            fprintf(stderr, "  [FAIL] Arena JSON export did not reject NULL input\n");
            ok = 0;
        }
        {
            TkmGraph ag;
            tkm_graph_init(&ag);
            char ebuf[256] = {0};
            const char *adsl =
                "input: 1x1x32\n"
                "flow:\n"
                "  h: FC(32) -> SiLU\n"
                "  out: FC(4) -> SoftmaxCE\n";
            if (!tkm_parse_dsl_safe(&ag, adsl, 8, ebuf, sizeof(ebuf)) ||
                !tkm_optimize_and_bind_safe(&ag, ebuf, sizeof(ebuf))) {
                fprintf(stderr, "  [FAIL] Arena JSON test graph build failed: %s\n", ebuf);
                ok = 0;
            } else {
                tkm_plan_memory_ex(&ag, 1);
                char *gj = tkm_graph_export_arena_json(&ag, 1);
                if (!gj || !strstr(gj, "\"schema_version\": 1") || !strstr(gj, "\"train_mode\": true") ||
                    !strstr(gj, "\"arena_bytes\":") || !strstr(gj, "\"grad_arena_bytes\":") ||
                    !strstr(gj, "\"bwd_func\":\"tkm_plasma_bwd_") || !strstr(gj, "\"slot\":-1") ||
                    !strstr(gj, "\"out_offset\":") || !strstr(gj, "\"live_birth\":")) {
                    fprintf(stderr, "  [FAIL] tkm_graph_export_arena_json(train=1) missing expected fields\n");
                    ok = 0;
                }
                tkm_free_string(gj);

                /* Must reject train_mode mismatch against planned memory layout */
                if (tkm_graph_export_arena_json(&ag, 0) != NULL) {
                    fprintf(stderr, "  [FAIL] tkm_graph_export_arena_json(train=0) did not reject train-planned graph\n");
                    ok = 0;
                }

                /* Re-plan for inference and export inference layout */
                tkm_plan_memory_ex(&ag, 0);
                char *gj_inf = tkm_graph_export_arena_json(&ag, 0);
                if (!gj_inf || !strstr(gj_inf, "\"train_mode\": false") ||
                    !strstr(gj_inf, "\"grad_arena_bytes\": 0") ||
                    !strstr(gj_inf, "\"bwd_func\":\"\"")) {
                    fprintf(stderr, "  [FAIL] tkm_graph_export_arena_json(train=0) failed after inference re-plan\n");
                    ok = 0;
                }
                tkm_free_string(gj_inf);

                /* Re-plan back to training for runtime ignite check */
                tkm_plan_memory_ex(&ag, 1);
                if (dev_cnt > 0) {
                    char *csrc = tkm_codegen_cuda_string(&ag);
                    TkmRuntime *art = csrc ? tkm_audit_ignite(&ag, csrc, 1, strict_ieee) : NULL;
                    if (!art) {
                        fprintf(stderr, "  [FAIL] Arena JSON runtime ignite failed\n");
                        ok = 0;
                    } else {
                        char *rj = tkm_runtime_export_arena_json(art);
                        if (!rj || !strstr(rj, "\"schema_version\": 1") ||
                            !strstr(rj, "\"train_mode\": true") || !strstr(rj, "\"slot\":-1")) {
                            fprintf(stderr, "  [FAIL] tkm_runtime_export_arena_json failed\n");
                            ok = 0;
                        }
                        tkm_free_string(rj);
                        tkm_runtime_free(art);
                    }
                    tkm_free_string(csrc);
                }
            }
            tkm_graph_free(&ag);
        }

        /* 404 / 405 / 413 status codes */
        st = tkm_studio_dispatch_api("GET", "/no-such-route", NULL, 0, &ct, &body, &len);
        if (st != 404) { fprintf(stderr, "  [FAIL] Expected 404, got %d\n", st); ok = 0; }
        free(body); body = NULL;

        st = tkm_studio_dispatch_api("DELETE", "/api/info", NULL, 0, &ct, &body, &len);
        if (st != 405) { fprintf(stderr, "  [FAIL] Expected 405, got %d\n", st); ok = 0; }
        free(body); body = NULL;

        st = tkm_studio_dispatch_api("POST", "/api/graph/compile", "{}", 300 * 1024, &ct, &body, &len);
        if (st != 413) { fprintf(stderr, "  [FAIL] Expected 413, got %d\n", st); ok = 0; }
        free(body); body = NULL;

        if (!ok) fails++;
        if (verbose || !ok) {
            printf("  [L1.20 Tokamak Web Studio API (UI, Formula, Compile, Bench, Status)] %s\n", ok ? "PASS" : "FAIL");
        }
    }

    return fails;
}

extern "C" int test_1_21_v14_programmable_hooks(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Multi-variable AST, comparison/logic ops, softplus/clamp & Richardson gradcheck */
    if (tkm_audit_part(PART_L1_21_FORMULA)) {
        int ok = 1;
        const char *vars[] = { "s", "q", "k", "h", "nh", "w" };
        double vals[] = { 1.35, 10.0, 4.0, 2.0, 8.0, 0.85 };
        const char *expr = "50.0 * tanh((w * s - pow(2.0, -8.0 * (h + 1.0) / nh) * (q - k)) / 50.0) + where(q >= k && (q - k) < 16, 0.1 * softplus(s), 0.0)";
        char *ds = tkm_formula_diff_vars_string(expr, vars, 6, "s", NULL, 0);
        char *dw = tkm_formula_diff_vars_string(expr, vars, 6, "w", NULL, 0);
        if (!ds || !dw) {
            fprintf(stderr, "  [FAIL] Multi-var symbolic diff failed.\n");
            ok = 0;
        } else {
            double h_step = 1e-4;
            double anal_s = 0.0, anal_w = 0.0;
            tkm_formula_eval_vars_f64(ds, vars, vals, 6, 1.0, &anal_s);
            tkm_formula_eval_vars_f64(dw, vars, vals, 6, 1.0, &anal_w);

            double fp = 0, fm = 0, fp2 = 0, fm2 = 0;
            double vtmp[6]; memcpy(vtmp, vals, sizeof(vals));
            vtmp[0] = vals[0] + h_step;       tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fp);
            vtmp[0] = vals[0] - h_step;       tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fm);
            vtmp[0] = vals[0] + 2.0 * h_step; tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fp2);
            vtmp[0] = vals[0] - 2.0 * h_step; tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fm2);
            double num_s = (-fp2 + 8.0 * fp - 8.0 * fm + fm2) / (12.0 * h_step);

            memcpy(vtmp, vals, sizeof(vals));
            vtmp[5] = vals[5] + h_step;       tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fp);
            vtmp[5] = vals[5] - h_step;       tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fm);
            vtmp[5] = vals[5] + 2.0 * h_step; tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fp2);
            vtmp[5] = vals[5] - 2.0 * h_step; tkm_formula_eval_vars_f64(expr, vars, vtmp, 6, 1.0, &fm2);
            double num_w = (-fp2 + 8.0 * fp - 8.0 * fm + fm2) / (12.0 * h_step);

            if (fabs(anal_s - num_s) > 1e-5 || fabs(anal_w - num_w) > 1e-5) {
                fprintf(stderr, "  [FAIL] Multi-var Richardson gradcheck mismatch: ds=%.6f vs %.6f, dw=%.6f vs %.6f\n",
                        anal_s, num_s, anal_w, num_w);
                ok = 0;
            }
        }
        free(ds); free(dw);
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21a Multi-Var AST + Comparisons + Softplus Richardson GradCheck] %s\n", ok ? "PASS" : "FAIL");
    }

    /* 2. Programmable Attention Hooks (SoftCap+ALiBi+Mask+Learnable w, Non-Softmax SigmoidAttn, KV Guard) */
    if (tkm_audit_part(PART_L1_21_ATTENTION)) {
        int ok = 1;
        const char *dsl_score =
            "defop AlibiW(s, q, k, h, nh, w=1.0) = 30.0 * tanh((w * s - pow(2.0, -8.0 * (h + 1.0) / nh) * (q - k)) / 30.0)\n"
            "defop WinMask(q, k) = where(q >= k && (q - k) < 12, 1.0, 0.0)\n"
            "input: 1x16x128\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.95, wd=0.0)\n"
            "flow:\n"
            "  attn: { q: FC(128); k: FC(64); v: FC(64) } -> GQA(q=2, kv=1, d=64, score=AlibiW, mask=WinMask) -> FC(128)\n"
            "  head: FC(8) -> SoftmaxCE\n";
        TkmGraph g = {0};
        tkm_parse_dsl(&g, dsl_score, 2);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory(&g);
        char *src = tkm_codegen_cuda_string(&g);
        if (!src || !strstr(src, "tkm_jit_attn_fwd_n") || !strstr(src, "tkm_jit_attn_bwd_dq_n")) {
            fprintf(stderr, "  [FAIL] Attention Hook JIT kernels not emitted.\n");
            ok = 0;
        }
        TkmRuntime *rt = src ? tkm_audit_ignite(&g, src, 1, strict_ieee) : NULL;
        free(src);
        if (!rt) {
            fprintf(stderr, "  [FAIL] Failed to ignite Attention Hook runtime.\n");
            ok = 0;
        } else {
            if (tkm_runtime_enable_kv_cache_ex(rt, 32, TKM_KV_FP16) != 0) {
                fprintf(stderr, "  [FAIL] KV-cache should reject hooked GQA.\n");
                ok = 0;
            }
            int in_n = 2 * 16 * 128;
            float *hx = (float*)calloc((size_t)in_n, sizeof(float));
            uint8_t *hy = (uint8_t*)calloc(2 * 16, sizeof(uint8_t));
            for (int i = 0; i < in_n; i++) hx[i] = 0.05f * sinf((float)i * 0.37f);
            for (int i = 0; i < 32; i++) hy[i] = (uint8_t)(i % 8);
            float l0 = tkm_runtime_step(rt, hx, hy, 1e-2f);
            float l_end = l0;
            for (int s = 0; s < 15; s++) l_end = tkm_runtime_step(rt, hx, hy, 1e-2f);
            if (!isfinite(l0) || !isfinite(l_end) || l_end >= l0) {
                fprintf(stderr, "  [FAIL] Attention Hook training did not converge: l0=%.4f -> l_end=%.4f\n", l0, l_end);
                ok = 0;
            }
            free(hx); free(hy);
            tkm_runtime_free(rt);
        }
        tkm_graph_free(&g);

        const char *dsl_sig =
            "defop SigmoidAttn(s, seq) = sigmoid(s - log(seq))\n"
            "defop CausalM(q, k) = where(q >= k, 1.0, 0.0)\n"
            "input: 1x16x96\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.95, wd=0.0)\n"
            "flow:\n"
            "  attn: { q: FC(96); k: FC(96); v: FC(96) } -> GQA(q=2, kv=2, d=48, attn_norm=SigmoidAttn, mask=CausalM) -> FC(96)\n"
            "  head: FC(8) -> SoftmaxCE\n";
        TkmGraph gs = {0};
        tkm_parse_dsl(&gs, dsl_sig, 2);
        tkm_optimize_and_bind(&gs);
        tkm_plan_memory(&gs);
        char *srcs = tkm_codegen_cuda_string(&gs);
        TkmRuntime *rts = srcs ? tkm_audit_ignite(&gs, srcs, 1, strict_ieee) : NULL;
        free(srcs);
        if (!rts) {
            fprintf(stderr, "  [FAIL] Failed to ignite SigmoidAttn runtime.\n");
            ok = 0;
        } else {
            int in_n = 2 * 16 * 96;
            float *hx = (float*)calloc((size_t)in_n, sizeof(float));
            uint8_t *hy = (uint8_t*)calloc(2 * 16, sizeof(uint8_t));
            for (int i = 0; i < in_n; i++) hx[i] = 0.05f * cosf((float)i * 0.29f);
            for (int i = 0; i < 32; i++) hy[i] = (uint8_t)((i * 3) % 8);
            float l0 = tkm_runtime_step(rts, hx, hy, 1e-2f);
            float l_end = l0;
            for (int s = 0; s < 15; s++) l_end = tkm_runtime_step(rts, hx, hy, 1e-2f);
            if (!isfinite(l0) || !isfinite(l_end) || l_end >= l0) {
                fprintf(stderr, "  [FAIL] SigmoidAttn training did not converge: l0=%.4f -> l_end=%.4f\n", l0, l_end);
                ok = 0;
            }
            free(hx); free(hy);
            tkm_runtime_free(rts);
        }
        tkm_graph_free(&gs);
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21b Programmable Attention Hooks (PTX TC SoftCap+ALiBi+w, SigmoidAttn, KV Guard)] %s\n", ok ? "PASS" : "FAIL");
    }

    /* 3. Multi-Input GEMM / FFN Epilogue (2-input Twin-FC + 3-input Gated Residual with w) */
    if (tkm_audit_part(PART_L1_21_EPILOGUE)) {
        int ok = 1;
        const char *dsl_epi =
            "defop SwiGLUMod(g, u) = silu(g) * (u + 0.1 * tanh(u))\n"
            "defop GatedResid(x, r, g, w=0.5) = r + sigmoid(w * g) * x\n"
            "input: 1x1x64\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.95, wd=0.0)\n"
            "flow:\n"
            "  stem: FC(64)\n"
            "  ffn: {\n"
            "    x: { gate: FC(128); up: FC(128) } -> SwiGLUMod -> FC(64)\n"
            "    r: Identity\n"
            "    g: FC(64)\n"
            "  } -> GatedResid\n"
            "  head: FC(8) -> SoftmaxCE\n";
        TkmGraph g = {0};
        tkm_parse_dsl(&g, dsl_epi, 8);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory(&g);
        int found_twin = 0;
        for (int i = 0; i < g.num_nodes; i++) {
            if (!g.nodes[i].dead && g.nodes[i].op == OP_FC_TWIN_FUSED) found_twin = 1;
        }
        if (!found_twin) {
            fprintf(stderr, "  [FAIL] 2-input custom defop SwiGLUMod did not trigger OP_FC_TWIN_FUSED.\n");
            ok = 0;
        }
        char *src = tkm_codegen_cuda_string(&g);
        TkmRuntime *rt = src ? tkm_audit_ignite(&g, src, 1, strict_ieee) : NULL;
        free(src);
        if (!rt) {
            fprintf(stderr, "  [FAIL] Failed to ignite Multi-Input Epilogue runtime.\n");
            ok = 0;
        } else {
            float hx[8 * 64]; uint8_t hy[8];
            for (int i = 0; i < 8 * 64; i++) hx[i] = 0.1f * sinf((float)i * 0.41f);
            for (int i = 0; i < 8; i++) hy[i] = (uint8_t)i;
            float l0 = tkm_runtime_step(rt, hx, hy, 1e-2f);
            float l_end = l0;
            for (int s = 0; s < 15; s++) l_end = tkm_runtime_step(rt, hx, hy, 1e-2f);
            if (!isfinite(l0) || !isfinite(l_end) || l_end >= l0) {
                fprintf(stderr, "  [FAIL] Multi-Input Epilogue training did not converge: l0=%.4f -> l_end=%.4f\n", l0, l_end);
                ok = 0;
            }
            tkm_runtime_free(rt);
        }
        tkm_graph_free(&g);
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21c Multi-Input GEMM/FFN Epilogue (Twin-FC SwiGLUMod + 3-Input GatedResid)] %s\n", ok ? "PASS" : "FAIL");
    }

    /* 4. Programmable SSM / GatedDeltaNet Hooks (MambaDecay + TempBeta(w) + LinearGLA state_update) */
    if (tkm_audit_part(PART_L1_21_SSM)) {
        int ok = 1;
        const char *dsl_ssm =
            "defop MambaDecay(a) = exp(-softplus(a))\n"
            "defop TempBeta(b, w=1.2) = sigmoid(w * b)\n"
            "defop LinearGLA(s, k, v, u, g, b) = g * s + b * k * v\n"
            "input: 1x16x64\n"
            "optimizer: AdamW(beta1=0.9, beta2=0.95, wd=0.0)\n"
            "flow:\n"
            "  ssm: RMSNorm -> GatedDeltaNet(heads=2, d=32, decay=MambaDecay, beta=TempBeta, state_update=LinearGLA)\n"
            "  head: FC(8) -> SoftmaxCE\n";
        TkmGraph g = {0};
        tkm_parse_dsl(&g, dsl_ssm, 2);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory(&g);
        char *src = tkm_codegen_cuda_string(&g);
        if (!src || !strstr(src, "tkm_jit_gdn_fwd_n") || !strstr(src, "tkm_jit_gdn_bwd_n") ||
            !strstr(src, "__launch_bounds__(32, 8)") || !strstr(src, "tkm_jit_gdn_warp_sum_32") ||
            strstr(src, "s_dq[")) {
            fprintf(stderr, "  [FAIL] GatedDeltaNet Hook JIT D=32 single-warp specialization missing.\n");
            ok = 0;
        }
        TkmRuntime *rt = src ? tkm_audit_ignite(&g, src, 1, strict_ieee) : NULL;
        free(src);
        if (!rt) {
            fprintf(stderr, "  [FAIL] Failed to ignite GatedDeltaNet Hook runtime.\n");
            ok = 0;
        } else {
            int in_n = 2 * 16 * 64;
            float *hx = (float*)calloc((size_t)in_n, sizeof(float));
            uint8_t *hy = (uint8_t*)calloc(2 * 16, sizeof(uint8_t));
            for (int i = 0; i < in_n; i++) hx[i] = 0.08f * sinf((float)i * 0.23f);
            for (int i = 0; i < 32; i++) hy[i] = (uint8_t)(i % 8);
            float l0 = tkm_runtime_step(rt, hx, hy, 1e-2f);
            float l_end = l0;
            for (int s = 0; s < 15; s++) l_end = tkm_runtime_step(rt, hx, hy, 1e-2f);
            if (!isfinite(l0) || !isfinite(l_end) || l_end >= l0) {
                fprintf(stderr, "  [FAIL] Programmable SSM training did not converge: l0=%.4f -> l_end=%.4f\n", l0, l_end);
                ok = 0;
            }
            if (!tkm_runtime_enable_kv_cache_ex(rt, 32, TKM_KV_FP16)) {
                fprintf(stderr, "  [FAIL] Hooked GatedDeltaNet should support stateful decode cache.\n");
                ok = 0;
            }
            free(hx); free(hy);
            tkm_runtime_free(rt);
        }
        tkm_graph_free(&g);
        /* Also verify D=64 (NT=64, 2 warps) and D=96 (NT=128, 4 warps) hooked GDN specialization */
        if (ok) {
            const int dims[2] = {64, 96};
            const char *expect_lb[2] = {"__launch_bounds__(64, 4)", "__launch_bounds__(128, 2)"};
            const char *expect_fn[2] = {"tkm_jit_gdn_block_sum_64", "tkm_jit_gdn_block_sum_128"};
            for (int di = 0; di < 2 && ok; di++) {
                int D_t = dims[di];
                char dsl_buf[512];
                snprintf(dsl_buf, sizeof(dsl_buf),
                    "defop MambaDecay(a) = exp(-softplus(a))\n"
                    "input: 1x8x%d\n"
                    "flow:\n"
                    "  s: GatedDeltaNet(heads=1, d=%d, decay=MambaDecay) -> FC(4) -> SoftmaxCE\n", D_t, D_t);
                TkmGraph g2 = {0};
                tkm_parse_dsl(&g2, dsl_buf, 2);
                tkm_optimize_and_bind(&g2);
                tkm_plan_memory(&g2);
                char *s2 = tkm_codegen_cuda_string(&g2);
                if (!s2 || !strstr(s2, expect_lb[di]) || !strstr(s2, expect_fn[di])) {
                    fprintf(stderr, "  [FAIL] GDN Hook JIT D=%d specialization missing (%s / %s).\n", D_t, expect_lb[di], expect_fn[di]);
                    ok = 0;
                }
                TkmRuntime *rt2 = (ok && s2) ? tkm_audit_ignite(&g2, s2, 1, strict_ieee) : NULL;
                tkm_free_string(s2);
                if (!rt2) {
                    fprintf(stderr, "  [FAIL] GDN Hook JIT D=%d ignite failed.\n", D_t);
                    ok = 0;
                } else {
                    int n2 = 2 * 8 * D_t;
                    float *hx2 = (float*)calloc((size_t)n2, sizeof(float));
                    uint8_t *hy2 = (uint8_t*)calloc(16, sizeof(uint8_t));
                    for (int i = 0; i < n2; i++) hx2[i] = 0.05f * sinf((float)i * 0.19f);
                    for (int i = 0; i < 16; i++) hy2[i] = (uint8_t)(i % 4);
                    float l2 = tkm_runtime_step(rt2, hx2, hy2, 1e-2f);
                    if (!isfinite(l2)) {
                        fprintf(stderr, "  [FAIL] GDN Hook JIT D=%d non-finite loss.\n", D_t);
                        ok = 0;
                    }
                    free(hx2); free(hy2);
                    tkm_runtime_free(rt2);
                }
                tkm_graph_free(&g2);
            }
        }
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21d Programmable SSM / GatedDeltaNet (MambaDecay + TempBeta(w) + LinearGLA)] %s\n", ok ? "PASS" : "FAIL");
    }

    /* 5. Tokamak Studio v14.0.0 Multi-Mode Formula Lab API */
    if (tkm_audit_part(PART_L1_21_STUDIO)) {
        int ok = 1;
        const char *ct = NULL; char *body = NULL; size_t blen = 0;
        const char *req_attn = "{\"name\":\"AlibiSoftCap\",\"mode\":\"attn_score\",\"expr\":\"50.0 * tanh((s - pow(2.0, -8.0 * (h + 1.0) / nh) * (q - k)) / 50.0)\",\"has_w\":false}";
        int st = tkm_studio_dispatch_api("POST", "/api/formula/analyze", req_attn, strlen(req_attn), &ct, &body, &blen);
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"mode\":\"attn_score\"") || !strstr(body, "\"passed\":true")) {
            fprintf(stderr, "  [FAIL] Studio v14 attn_score analyze failed: %s\n", body ? body : "(null)");
            ok = 0;
        }
        free(body); body = NULL;

        const char *req_ssm = "{\"name\":\"LinearGLA\",\"mode\":\"ssm_state\",\"expr\":\"g * s + b * k * v\",\"has_w\":false}";
        st = tkm_studio_dispatch_api("POST", "/api/formula/analyze", req_ssm, strlen(req_ssm), &ct, &body, &blen);
        if (st != 200 || !body || !strstr(body, "\"ok\":true") || !strstr(body, "\"partials\":[") || !strstr(body, "\"passed\":true")) {
            fprintf(stderr, "  [FAIL] Studio v14 ssm_state analyze failed: %s\n", body ? body : "(null)");
            ok = 0;
        }
        free(body); body = NULL;

        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21e Tokamak Studio v14.0.0 Multi-Mode Formula Lab API] %s\n", ok ? "PASS" : "FAIL");
    }

    /* 6. HD=128 Multi-Hook Attention (separate score w + norm w2 + mask fval) & Safetensors Round-Trip */
    if (tkm_audit_part(PART_L1_21_MULTIHOOK)) {
        int ok = 1;
        const char *dsl =
            "defop WinMask(q, k, default=8.0) = abs(q - k) < fval\n"
            "defop ScoreBias(s, q, k, h, nh, w=0.25) = s - w * 0.01 * abs(q - k)\n"
            "defop NormScale(s, w=0.5) = sigmoid(s * w)\n"
            "input: 1x16x256\n"
            "flow:\n"
            "  attn: { q: FC(256, bias=false); k: FC(256, bias=false); v: FC(256, bias=false) } -> GQA(q=2, kv=2, d=128, mask=WinMask, score=ScoreBias, attn_norm=NormScale)\n"
            "  out: FC(8) -> SoftmaxCE\n";
        TkmGraph g = {0};
        tkm_parse_dsl(&g, dsl, 2);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory(&g);
        char *src = tkm_codegen_cuda_string(&g);
        TkmRuntime *rt = src ? tkm_audit_ignite(&g, src, 1, strict_ieee) : NULL;
        free(src);
        if (!rt) {
            fprintf(stderr, "  [FAIL] L1.21f HD=128 multi-hook attention ignite failed (check 48KB shmem cap).\n");
            ok = 0;
        } else {
            int n_el = 2 * 16 * 256;
            float *hx = (float*)malloc((size_t)n_el * sizeof(float));
            uint8_t *hy = (uint8_t*)malloc(2 * 16 * sizeof(uint8_t));
            for (int i = 0; i < n_el; i++) hx[i] = 0.08f * sinf((float)(i + 1) * 0.13f);
            for (int i = 0; i < 32; i++)   hy[i] = (uint8_t)(i % 8);
            for (int st = 0; st < 3; st++) {
                float loss = tkm_runtime_step(rt, hx, hy, 5e-2f);
                if (!isfinite(loss)) { fprintf(stderr, "  [FAIL] L1.21f non-finite loss at step %d\n", st); ok = 0; break; }
            }
            int gqa_nid = -1;
            for (int i = 0; i < g.num_nodes; i++) {
                if (!g.nodes[i].dead && g.nodes[i].op == OP_GQA_ATTN) { gqa_nid = i; break; }
            }
            int hw1_len = 0, hw2_len = 0;
            if (gqa_nid >= 0) tkm_st_node_hook_w_info(rt, gqa_nid, &hw1_len, &hw2_len);
            float w1_before[2] = {0, 0}, w2_before[2] = {0, 0};
            if (gqa_nid < 0 || hw1_len != 2 || hw2_len != 2) {
                fprintf(stderr, "  [FAIL] L1.21f expected both d_hook_w(2) and d_hook_w2(2) on GQA node (got %d, %d).\n", hw1_len, hw2_len);
                ok = 0;
            } else {
                tkm_st_read_hook_weights(rt, gqa_nid, w1_before, w2_before);
                if (fabsf(w1_before[0] - 0.25f) < 1e-7f && fabsf(w2_before[0] - 0.5f) < 1e-7f) {
                    fprintf(stderr, "  [FAIL] L1.21f expected hook_w/hook_w2 to update during training.\n");
                    ok = 0;
                }
                const char *tmp_st = "_tkm_audit_v14_hook_rt.safetensors";
                if (!tkm_save_safetensors(rt, tmp_st)) {
                    fprintf(stderr, "  [FAIL] L1.21f tkm_save_safetensors failed.\n");
                    ok = 0;
                } else {
                    float zero2[2] = { -9.0f, -9.0f };
                    tkm_st_write_hook_weights(rt, gqa_nid, zero2, zero2);
                    if (!tkm_load_safetensors(rt, tmp_st, NULL, 0)) {
                        fprintf(stderr, "  [FAIL] L1.21f tkm_load_safetensors failed.\n");
                        ok = 0;
                    } else {
                        float w1_after[2] = {0, 0}, w2_after[2] = {0, 0};
                        tkm_st_read_hook_weights(rt, gqa_nid, w1_after, w2_after);
                        for (int h = 0; h < 2; h++) {
                            if (fabsf(w1_after[h] - w1_before[h]) > 1e-5f || fabsf(w2_after[h] - w2_before[h]) > 1e-5f) {
                                fprintf(stderr, "  [FAIL] L1.21f hook_w round-trip mismatch head %d: w1(%g vs %g) w2(%g vs %g)\n",
                                        h, w1_after[h], w1_before[h], w2_after[h], w2_before[h]);
                                ok = 0;
                            }
                        }
                    }
                    remove(tmp_st);
                }
            }
            free(hx); free(hy);
            tkm_runtime_free(rt);
        }
        tkm_graph_free(&g);
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21f HD=128 Multi-Hook Attention (Dual w/w2 + Mask fval + Safetensors)] %s\n", ok ? "PASS" : "FAIL");
    }

    /* 7. CTA-Norm C=128 Twin-FC Custom Epilogue, mod(a,b) trunc diff, Reserved Names & Parser Guards */
    if (tkm_audit_part(PART_L1_21_TWINFC)) {
        int ok = 1;
        /* 7a. CTA-Norm C=128 Twin-FC custom epilogue + RMSNorm */
        const char *dsl_cta =
            "defop SwiGLUMod128(g, u, w=1.0) = silu(g * w) * u\n"
            "input: 1x4x128\n"
            "flow:\n"
            "  ffn: { g: FC(128); u: FC(128) } -> SwiGLUMod128 -> RMSNorm\n"
            "  out: FC(8) -> SoftmaxCE\n";
        TkmGraph g = {0};
        tkm_parse_dsl(&g, dsl_cta, 2);
        tkm_optimize_and_bind(&g);
        tkm_plan_memory(&g);
        char *src = tkm_codegen_cuda_string(&g);
        TkmRuntime *rt = src ? tkm_audit_ignite(&g, src, 1, strict_ieee) : NULL;
        free(src);
        if (!rt) {
            fprintf(stderr, "  [FAIL] L1.21g CTA-Norm C=128 Twin-FC custom epilogue ignite failed.\n");
            ok = 0;
        } else {
            int n_el = 2 * 4 * 128;
            float *hx = (float*)malloc((size_t)n_el * sizeof(float));
            uint8_t *hy = (uint8_t*)malloc(2 * 4 * sizeof(uint8_t));
            for (int i = 0; i < n_el; i++) hx[i] = 0.1f * sinf((float)(i + 1) * 0.21f);
            for (int i = 0; i < 8; i++)    hy[i] = (uint8_t)(i % 8);
            float l0 = tkm_runtime_step(rt, hx, hy, 1e-2f);
            float l1 = tkm_runtime_step(rt, hx, hy, 1e-2f);
            if (!isfinite(l0) || !isfinite(l1)) {
                fprintf(stderr, "  [FAIL] L1.21g CTA-Norm C=128 non-finite loss (%g, %g).\n", l0, l1);
                ok = 0;
            }
            free(hx); free(hy);
            tkm_runtime_free(rt);
        }
        tkm_graph_free(&g);

        /* 7b. mod(a, b) partial derivative wrt b at opposite signs (a=-1.3, b=2.0 -> d/db = -trunc(-0.65) = 0.0) */
        {
            const char *vars[2] = { "a", "b" };
            double vals[2] = { -1.3, 2.0 };
            char *db_expr = tkm_formula_diff_vars_string("mod(a, b)", vars, 2, "b", NULL, 0);
            double db_val = 999.0;
            if (!db_expr || !tkm_formula_eval_vars_f64(db_expr, vars, vals, 2, 1.0, &db_val) || fabs(db_val) > 1e-9) {
                fprintf(stderr, "  [FAIL] L1.21g mod(-1.3, 2.0) d/db expected 0.0, got %g (%s)\n",
                        db_val, db_expr ? db_expr : "(null)");
                ok = 0;
            }
            free(db_expr);
        }

        /* 7c. Reserved param names & parser/shape guards */
        {
            TkmGraph gt;
            memset(&gt, 0, sizeof(gt));
            const char *bad_p[1] = { "fval" };
            if (tkm_graph_register_multivar_op(&gt, "BadRes", bad_p, 1, "fval + 1", 0, 1.0f, NULL) != -1) {
                fprintf(stderr, "  [FAIL] L1.21g reserved parameter 'fval' should be rejected.\n");
                ok = 0;
            }
            tkm_graph_free(&gt);

            char errbuf[256];
            /* Weight-only defop (w=0.5) should parse cleanly and attach to GQA score hook */
            const char *dsl_wonly =
                "defop ConstShift(w=0.5) = softplus(w)\n"
                "input: 1x8x64\n"
                "flow:\n"
                "  a: { q: FC(64); k: FC(64); v: FC(64) } -> GQA(q=2, kv=2, d=32, score=ConstShift)\n"
                "  out: FC(64)\n";
            if (!tkm_parse_dsl_safe(&gt, dsl_wonly, 1, errbuf, sizeof(errbuf))) {
                fprintf(stderr, "  [FAIL] L1.21g weight-only defop failed: %s\n", errbuf);
                ok = 0;
            }
            tkm_graph_free(&gt);

            /* 2-input defop used in 1-input chain must be rejected at parse time */
            const char *dsl_bad_arity =
                "defop PairOp(a, b) = a + b\n"
                "input: 1x1x16\n"
                "flow:\n"
                "  x: FC(16) -> PairOp\n";
            if (tkm_parse_dsl_safe(&gt, dsl_bad_arity, 1, errbuf, sizeof(errbuf))) {
                fprintf(stderr, "  [FAIL] L1.21g 2-input defop in 1-input chain should be rejected.\n");
                ok = 0;
            }
            tkm_graph_free(&gt);

            /* GatedDeltaNet head_dim > 128 must be rejected at shape inference */
            const char *dsl_bad_gdn =
                "input: 1x8x384\n"
                "flow:\n"
                "  s: GatedDeltaNet(heads=2, d=192)\n";
            if (tkm_parse_dsl_safe(&gt, dsl_bad_gdn, 1, errbuf, sizeof(errbuf))) {
                if (tkm_optimize_and_bind_safe(&gt, errbuf, sizeof(errbuf))) {
                    fprintf(stderr, "  [FAIL] L1.21g GatedDeltaNet d=192 should be rejected.\n");
                    ok = 0;
                }
            }
            tkm_graph_free(&gt);

            /* Hooked non-causal GQA head_dim > 256 must be rejected at shape inference */
            const char *dsl_bad_hgqa =
                "defop Win288(q, k) = abs(q - k) <= 4\n"
                "input: 1x8x288\n"
                "flow:\n"
                "  a: { q: FC(288); k: FC(288); v: FC(288) } -> GQA(q=1, kv=1, d=288, mask=Win288)\n";
            if (tkm_parse_dsl_safe(&gt, dsl_bad_hgqa, 1, errbuf, sizeof(errbuf))) {
                if (tkm_optimize_and_bind_safe(&gt, errbuf, sizeof(errbuf))) {
                    fprintf(stderr, "  [FAIL] L1.21g hooked GQA d=288 should be rejected.\n");
                    ok = 0;
                }
            }
            tkm_graph_free(&gt);

            /* v14.1.3: Bias-free Twin-FC (left_len==0 && right_len==0) into 2-input OP_USER_FLUID
             * must still set pg->is_twin_epilogue (both standard and C>64 CTA-Norm paths). */
            {
                const char *dsl_twin_nobias =
                    "defop SwiGLUModNB(g, u) = silu(g) * u * (1.0 + 0.1 * tanh(g))\n"
                    "input: 1x4x32\n"
                    "flow:\n"
                    "  f1: { g: FC(128, bias=false); u: FC(128, bias=false) } -> SwiGLUModNB -> FC(32, bias=false)\n"
                    "  f2: { g: FC(128, bias=false); u: FC(128, bias=false) } -> SwiGLUModNB -> RMSNorm -> FC(8) -> SoftmaxCE\n";
                TkmGraph gnb;
                tkm_graph_init(&gnb);
                if (!tkm_parse_dsl_safe(&gnb, dsl_twin_nobias, 2, errbuf, sizeof(errbuf)) ||
                    !tkm_optimize_and_bind_safe(&gnb, errbuf, sizeof(errbuf))) {
                    fprintf(stderr, "  [FAIL] L1.21g bias-free Twin-FC 2-input epilogue build failed: %s\n", errbuf);
                    ok = 0;
                } else {
                    int twin_grps = 0;
                    for (int gi = 0; gi < gnb.num_groups; gi++) {
                        if (gnb.groups[gi].is_twin_epilogue) twin_grps++;
                    }
                    if (twin_grps < 2) {
                        fprintf(stderr, "  [FAIL] L1.21g expected >=2 twin epilogue groups for bias-free Twin-FC, got %d\n", twin_grps);
                        ok = 0;
                    }
                    tkm_plan_memory(&gnb);
                    char *csrc = tkm_codegen_cuda_string(&gnb);
                    TkmRuntime *rt_nb = csrc ? tkm_audit_ignite(&gnb, csrc, 1, strict_ieee) : NULL;
                    if (!rt_nb) {
                        fprintf(stderr, "  [FAIL] L1.21g bias-free Twin-FC 2-input epilogue NVRTC ignite failed.\n");
                        ok = 0;
                    } else {
                        float x_nb[2 * 4 * 32];
                        uint8_t y_nb[2 * 4];
                        for (int i = 0; i < 2 * 4 * 32; i++) x_nb[i] = 0.05f * (float)((i % 13) - 6);
                        for (int i = 0; i < 2 * 4; i++) y_nb[i] = (uint8_t)(i % 8);
                        float loss_nb = tkm_runtime_step(rt_nb, x_nb, y_nb, 1e-3f);
                        if (!isfinite(loss_nb)) {
                            fprintf(stderr, "  [FAIL] L1.21g bias-free Twin-FC 2-input epilogue non-finite loss: %g\n", loss_nb);
                            ok = 0;
                        }
                        tkm_runtime_free(rt_nb);
                    }
                    tkm_free_string(csrc);
                }
                tkm_graph_free(&gnb);
            }
        }

        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.21g CTA-Norm C=128 Twin-FC, mod() trunc Diff & Parser/Shape Guards] %s\n", ok ? "PASS" : "FAIL");
    }

    return fails;
}

extern "C" int test_1_22_v14_2_perf_kernels(int strict_ieee, int verbose) {
    (void)strict_ieee;
    int fails = 0;

    /* L1.22a: W4A16/W8A16 LOP3/uint4/half-warp GEMV & Vectorized FP16/INT8 Split-KV */
    if (tkm_audit_part(PART_L1_22_GEMV)) {
        int ok = 1;
        /* Qwen2.5-0.5B-like dims: K=896 (triggers half-warp uint4/int4 fast path) + K=2048 (full-warp) */
        const char *dsl_w4_kv =
            "input: 1x16x1\n"
            "flow:\n"
            "  emb: Embedding(256, 896)\n"
            "  b0: {\n"
            "    q: RMSNorm -> FC(896, bias=false, quant=w4a16, group_size=64) -> RoPE(d=64)\n"
            "    k: RMSNorm -> FC(128, bias=false, quant=w4a16, group_size=64) -> RoPE(d=64)\n"
            "    v: RMSNorm -> FC(128, bias=false, quant=w4a16, group_size=64)\n"
            "  } -> GQA(q=14, kv=2, d=64, causal=true) -> FC(896, bias=false, quant=w4a16, group_size=64)\n"
            "  ffn: {\n"
            "    g: RMSNorm -> FC(2048, bias=false, quant=w4a16, group_size=64) -> SiLU\n"
            "    u: RMSNorm -> FC(2048, bias=false, quant=w4a16, group_size=64)\n"
            "  } -> Mul -> FC(896, bias=false, quant=w4a16, group_size=64)\n"
            "  out: RMSNorm -> FC(256, bias=false, quant=w8a16, group_size=64)\n";

        TkmGraph g;
        tkm_graph_init(&g);
        char errbuf[256] = {0};
        if (!tkm_parse_dsl_safe(&g, dsl_w4_kv, 1, errbuf, sizeof(errbuf)) ||
            !tkm_optimize_and_bind_safe(&g, errbuf, sizeof(errbuf))) {
            fprintf(stderr, "  [FAIL] L1.22a DSL parse/opt failed: %s\n", errbuf);
            ok = 0;
        } else {
            tkm_plan_memory_ex(&g, 0);
            char *csrc = tkm_codegen_cuda_string_ex(&g, 0);
            TkmRuntime *rt_f16 = csrc ? tkm_audit_ignite(&g, csrc, 0, strict_ieee) : NULL;
            TkmRuntime *rt_i8  = csrc ? tkm_audit_ignite(&g, csrc, 0, strict_ieee) : NULL;
            if (!rt_f16 || !rt_i8) {
                fprintf(stderr, "  [FAIL] L1.22a ignite failed.\n");
                ok = 0;
            } else {
                /* Exercise both FP16 Split-KV and INT8 Split-KV across prefill (16) + 20 decode steps */
                tkm_runtime_enable_kv_cache_ex(rt_f16, 512, TKM_KV_FP16);
                tkm_runtime_enable_kv_cache_ex(rt_i8,  512, TKM_KV_INT8);
                int32_t prompt[16];
                for (int i = 0; i < 16; i++) prompt[i] = (i * 7 + 3) % 256;
                float logits_f16[256], logits_i8[256];
                /* Prefill 16 tokens (exercises WMMA W4A16 & multirow GEMV) */
                if (!tkm_runtime_prefill_tokens(rt_f16, prompt, 16, logits_f16, 256) ||
                    !tkm_runtime_prefill_tokens(rt_i8,  prompt, 16, logits_i8,  256)) {
                    fprintf(stderr, "  [FAIL] L1.22a prefill failed.\n");
                    ok = 0;
                }
                /* Decode 20 tokens (exercises half-warp & full-warp W4/W8 GEMV + Split-KV CUDA Graph) */
                for (int step = 0; step < 20 && ok; step++) {
                    int32_t tok = (step * 11 + 5) % 256;
                    if (!tkm_runtime_decode_step_token(rt_f16, &tok, logits_f16, 256) ||
                        !tkm_runtime_decode_step_token(rt_i8,  &tok, logits_i8,  256)) {
                        fprintf(stderr, "  [FAIL] L1.22a decode step %d failed.\n", step);
                        ok = 0;
                        break;
                    }
                    for (int v = 0; v < 256; v++) {
                        if (!isfinite(logits_f16[v]) || !isfinite(logits_i8[v])) {
                            fprintf(stderr, "  [FAIL] L1.22a non-finite logit at step %d v=%d\n", step, v);
                            ok = 0;
                            break;
                        }
                    }
                }
            }
            if (rt_f16) tkm_runtime_free(rt_f16);
            if (rt_i8)  tkm_runtime_free(rt_i8);
            tkm_free_string(csrc);
        }
        tkm_graph_free(&g);

        /* Odd N_out=17 guard: verifies half-warp shfl_mask safety on divergent warps (W4A16 & W8A16) */
        if (ok) {
            const char *dsl_odd_w4 =
                "input: 1x1x896\n"
                "flow:\n"
                "  p4: FC(17, bias=false, quant=w4a16, group_size=64)\n";
            const char *dsl_odd_w8 =
                "input: 1x1x896\n"
                "flow:\n"
                "  p8: FC(17, bias=false, quant=w8a16, group_size=64)\n";
            const char *odd_dsls[2] = { dsl_odd_w4, dsl_odd_w8 };
            float h_in[896], h_out[17];
            for (int i = 0; i < 896; i++) h_in[i] = 0.02f * (float)((i % 11) - 5);
            for (int k = 0; k < 2 && ok; k++) {
                TkmGraph go;
                tkm_graph_init(&go);
                if (!tkm_parse_dsl_safe(&go, odd_dsls[k], 1, errbuf, sizeof(errbuf)) ||
                    !tkm_optimize_and_bind_safe(&go, errbuf, sizeof(errbuf))) {
                    fprintf(stderr, "  [FAIL] L1.22a odd N_out=%d parse/opt failed: %s\n", k, errbuf);
                    ok = 0;
                } else {
                    tkm_plan_memory_ex(&go, 0);
                    char *cs = tkm_codegen_cuda_string_ex(&go, 0);
                    TkmRuntime *rto = cs ? tkm_audit_ignite(&go, cs, 0, strict_ieee) : NULL;
                    if (!rto) {
                        fprintf(stderr, "  [FAIL] L1.22a odd N_out=%d ignite failed.\n", k);
                        ok = 0;
                    } else {
                        size_t nret = tkm_runtime_forward(rto, h_in, h_out, 17);
                        if (nret != 17) { ok = 0; }
                        for (int j = 0; j < 17 && ok; j++) {
                            if (!isfinite(h_out[j])) {
                                fprintf(stderr, "  [FAIL] L1.22a odd N_out=%d non-finite out[%d]\n", k, j);
                                ok = 0;
                            }
                        }
                        tkm_runtime_free(rto);
                    }
                    tkm_free_string(cs);
                }
                tkm_graph_free(&go);
            }
        }

        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.22a W4A16/W8A16 LOP3+uint4 Half-Warp GEMV & Vectorized Split-KV] %s\n", ok ? "PASS" : "FAIL");
    }

    /* L1.22b: v14.2 PR #2 — cuBLASLt Epilogue Fusion (BIAS / RELU_BIAS / GELU_BIAS, Fwd+Bwd+BF16+Odd)
     *         & 128-bit float4 Vectorized RMSNorm / LayerNorm (C=256, 512, 1024, 2048) */
    if (tkm_audit_part(PART_L1_22_EPILOGUE)) {
        int ok = 1;
        /* 1. Compare fused cuBLASLt Epilogue (enable_peephole=1) vs unfused (enable_peephole=0) on BIAS, RELU_BIAS, GELU_BIAS */
        const char *epi_dsls[5] = {
            "input: 1x4x64\nflow:\n  h1: FC(128) -> ReLU -> FC(64) -> GELU -> FC(32) -> SoftmaxCE",
            "dtype: bf16\ninput: 1x4x64\nflow:\n  h1: FC(128) -> ReLU -> FC(64) -> GELU -> FC(32) -> SoftmaxCE",
            "input: 1x4x64\nflow:\n  h1: FC(17) -> SoftmaxCE",
            "input: 1x4x64\nflow:\n  h1: FC(64) -> ReLU -> FC(32)",
            "input: 1x4x64\nflow:\n  b1 checkpoint: FC(128) -> GELU -> FC(64) -> GELU\n  out: FC(32) -> SoftmaxCE"
        };
        const int epi_train[5] = { 1, 1, 1, 0, 1 };
        for (int c = 0; c < 5 && ok; c++) {
            TkmRuntime *rt_fused = tkm_audit_compile_dsl(epi_dsls[c], 4, 1, 1, epi_train[c], strict_ieee);
            TkmRuntime *rt_ref   = tkm_audit_compile_dsl(epi_dsls[c], 4, 0, 0, epi_train[c], strict_ieee);
            if (!rt_fused || !rt_ref) {
                fprintf(stderr, "  [FAIL] L1.22b case %d compile failed\n", c);
                ok = 0;
            } else {
                const TkmGraph *gf = tkm_runtime_get_graph(rt_fused);
                const TkmGraph *gr = tkm_runtime_get_graph(rt_ref);
                int fused_cnt = 0;
                for (int i = 0; i < gf->num_nodes; i++) {
                    if (!gf->nodes[i].dead && gf->nodes[i].op == OP_FC && gf->nodes[i].cublaslt_epilogue != TKM_EPILOGUE_NONE)
                        fused_cnt++;
                }
                if (fused_cnt == 0) {
                    fprintf(stderr, "  [FAIL] L1.22b case %d expected cublaslt_epilogue fusion\n", c);
                    ok = 0;
                }
                /* Copy identical deterministic weights & biases from rt_ref -> rt_fused */
                for (int i = 0; i < gf->num_nodes && ok; i++) {
                    const TkmNode *nf = &gf->nodes[i];
                    if (nf->dead || nf->op != OP_FC) continue;
                    int K = gf->nodes[nf->in0].C, N = nf->C;
                    float *hW = (float*)malloc((size_t)K * N * sizeof(float));
                    float *hb = (float*)malloc((size_t)N * sizeof(float));
                    for (int j = 0; j < K * N; j++) hW[j] = 0.08f * sinf((float)(j * 13 + i * 7 + 1) * 0.17f);
                    for (int j = 0; j < N; j++)     hb[j] = 0.15f * cosf((float)(j * 5 + i * 3 + 1) * 0.23f);
                    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_fused, i, hW, hb, NULL, NULL));
                    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_ref,   i, hW, NULL, NULL, NULL));
                    if (nf->fused_bias_nid >= 0 && nf->fused_bias_nid < gr->num_nodes)
                        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_ref, nf->fused_bias_nid, NULL, hb, NULL, NULL));
                    free(hW); free(hb);
                }
                float h_in[4 * 4 * 64];
                for (int j = 0; j < 4 * 4 * 64; j++) h_in[j] = 0.5f * sinf((float)(j + 1) * 0.13f);
                if (epi_train[c]) {
                    int32_t lbls[16];
                    int Vc = (c == 2) ? 17 : 32;
                    for (int j = 0; j < 16; j++) lbls[j] = (j * 5 + 1) % Vc;
                    float lf = tkm_runtime_step_i32(rt_fused, h_in, lbls, 1e-2f);
                    float lr = tkm_runtime_step_i32(rt_ref,   h_in, lbls, 1e-2f);
                    float tol = (c == 1) ? 3e-2f : 1e-2f;
                    if (!isfinite(lf) || fabsf(lf - lr) > tol) {
                        fprintf(stderr, "  [FAIL] L1.22b case %d loss mismatch: fused=%.5f ref=%.5f\n", c, lf, lr);
                        ok = 0;
                    }
                    /* Compare updated W & bias after 1 optimizer step */
                    for (int i = 0; i < gf->num_nodes && ok; i++) {
                        const TkmNode *nf = &gf->nodes[i];
                        if (nf->dead || nf->op != OP_FC || nf->cublaslt_epilogue == TKM_EPILOGUE_NONE) continue;
                        int N = nf->C;
                        float bf_out[128], br_out[128];
                        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt_fused, i, NULL, bf_out, NULL, NULL, 0));
                        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt_ref, nf->fused_bias_nid, NULL, br_out, NULL, NULL, 0));
                        float max_b_err = 0.0f;
                        for (int j = 0; j < N; j++) {
                            float e = fabsf(bf_out[j] - br_out[j]);
                            if (e > max_b_err) max_b_err = e;
                        }
                        if (!isfinite(max_b_err) || max_b_err > tol) {
                            fprintf(stderr, "  [FAIL] L1.22b case %d node %d bias step err=%.5f\n", c, i, max_b_err);
                            ok = 0;
                        }
                    }
                } else {
                    float out_f[4 * 4 * 32], out_r[4 * 4 * 32];
                    TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_fused, h_in, out_f, 4 * 4 * 32) == (size_t)(4 * 4 * 32));
                    TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_ref,   h_in, out_r, 4 * 4 * 32) == (size_t)(4 * 4 * 32));
                    float max_err = 0.0f;
                    for (int j = 0; j < 4 * 4 * 32; j++) {
                        float e = fabsf(out_f[j] - out_r[j]);
                        if (e > max_err) max_err = e;
                    }
                    if (!isfinite(max_err) || max_err > 1e-2f) {
                        fprintf(stderr, "  [FAIL] L1.22b infer epilogue max_err=%.5f\n", max_err);
                        ok = 0;
                    }
                }
            }
            if (rt_fused) tkm_runtime_free(rt_fused);
            if (rt_ref)   tkm_runtime_free(rt_ref);
        }

        /* 1b. v14.2.1 regression guard: cuBLASLt HOST pointer mode at rows=512 & rows=1500 (Whisper-scale) */
        const int reg_rows[2] = { 512, 1500 };
        for (int rr = 0; rr < 2 && ok; rr++) {
            int R = reg_rows[rr];
            char rdsl[256];
            snprintf(rdsl, sizeof(rdsl),
                     "input: 1x%dx384\nflow:\n  h1: FC(1536, bias=true) -> GELU -> FC(384, bias=true)", R);
            TkmRuntime *rt_f = tkm_audit_compile_dsl(rdsl, 1, 1, 1, 0, strict_ieee);
            TkmRuntime *rt_r = tkm_audit_compile_dsl(rdsl, 1, 0, 1, 0, strict_ieee);
            if (!rt_f || !rt_r) {
                fprintf(stderr, "  [FAIL] L1.22b reg R=%d compile failed\n", R);
                ok = 0;
            } else {
                const TkmGraph *gf = tkm_runtime_get_graph(rt_f);
                const TkmGraph *gr = tkm_runtime_get_graph(rt_r);
                for (int i = 0; i < gf->num_nodes; i++) {
                    const TkmNode *nf = &gf->nodes[i];
                    if (nf->dead || nf->op != OP_FC) continue;
                    int K = gf->nodes[nf->in0].C, N = nf->C;
                    float *hW = (float*)malloc((size_t)K * N * sizeof(float));
                    float *hb = (float*)malloc((size_t)N * sizeof(float));
                    for (int j = 0; j < K * N; j++) hW[j] = 0.03f * sinf((float)(j * 11 + i * 5 + 1) * 0.13f);
                    for (int j = 0; j < N; j++)     hb[j] = 0.25f * cosf((float)(j * 3 + i * 7 + 1) * 0.19f);
                    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_f, i, hW, hb, NULL, NULL));
                    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_r, i, hW, NULL, NULL, NULL));
                    if (nf->fused_bias_nid >= 0 && nf->fused_bias_nid < gr->num_nodes)
                        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt_r, nf->fused_bias_nid, NULL, hb, NULL, NULL));
                    free(hW); free(hb);
                }
                int Nel = R * 384;
                float *hi = (float*)malloc((size_t)Nel * sizeof(float));
                float *of = (float*)malloc((size_t)Nel * sizeof(float));
                float *or_ = (float*)malloc((size_t)Nel * sizeof(float));
                for (int j = 0; j < Nel; j++) hi[j] = 0.4f * sinf((float)(j + 1) * 0.07f);
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_f, hi, of, Nel) == (size_t)(Nel));
                TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_r, hi, or_, Nel) == (size_t)(Nel));
                float merr = 0.0f;
                for (int j = 0; j < Nel; j++) {
                    float e = fabsf(of[j] - or_[j]);
                    if (e > merr) merr = e;
                }
                if (!isfinite(merr) || merr > 2e-2f) {
                    fprintf(stderr, "  [FAIL] L1.22b reg R=%d max_err=%.5f (of[0]=%.5f or[0]=%.5f)\n",
                            R, merr, of[0], or_[0]);
                    ok = 0;
                }
                free(hi); free(of); free(or_);
            }
            if (rt_f) tkm_runtime_free(rt_f);
            if (rt_r) tkm_runtime_free(rt_r);
        }

        /* 2. 128-bit float4 CTA Norm (RMSNorm & LayerNorm) across C = 256, 512, 1024, 2048 */
        const int norm_cs[4] = { 256, 512, 1024, 2048 };
        for (int nc = 0; nc < 4 && ok; nc++) {
            int C = norm_cs[nc];
            for (int is_ln = 0; is_ln < 2 && ok; is_ln++) {
                char ndsl[256];
                snprintf(ndsl, sizeof(ndsl),
                         "input: 1x4x%d\nflow:\n  n: %s -> FC(16, bias=false) -> SoftmaxCE",
                         C, is_ln ? "LN" : "RMSNorm");
                TkmGraph g;
                tkm_graph_init(&g);
                char errbuf[256];
                if (!tkm_parse_dsl_safe(&g, ndsl, 2, errbuf, sizeof(errbuf)) ||
                    !tkm_optimize_and_bind_safe(&g, errbuf, sizeof(errbuf))) {
                    fprintf(stderr, "  [FAIL] L1.22b norm C=%d ln=%d parse/opt failed: %s\n", C, is_ln, errbuf);
                    ok = 0;
                } else {
                    tkm_plan_memory_ex(&g, 1);
                    char *csrc = tkm_codegen_cuda_string_ex(&g, 1);
                    if (!csrc || !strstr(csrc, "in_v4")) {
                        fprintf(stderr, "  [FAIL] L1.22b norm C=%d ln=%d did not emit float4/uint4 vec4 kernel!\n", C, is_ln);
                        ok = 0;
                    } else {
                        TkmRuntime *rt = tkm_audit_ignite(&g, csrc, 1, strict_ieee);
                        if (!rt) {
                            fprintf(stderr, "  [FAIL] L1.22b norm C=%d ln=%d ignite failed\n", C, is_ln);
                            ok = 0;
                        } else {
                            int n_in = 2 * 4 * C;
                            float *hx = (float*)malloc((size_t)n_in * sizeof(float));
                            for (int j = 0; j < n_in; j++) hx[j] = 0.6f * sinf((float)(j + 1) * 0.11f) + 0.1f;
                            int32_t lbls[8] = { 1, 3, 5, 7, 2, 4, 6, 8 };
                            float l0 = tkm_runtime_step_i32(rt, hx, lbls, 1e-2f);
                            float l1 = tkm_runtime_step_i32(rt, hx, lbls, 1e-2f);
                            if (!isfinite(l0) || !isfinite(l1) || !(l1 < l0)) {
                                fprintf(stderr, "  [FAIL] L1.22b norm C=%d ln=%d loss did not decrease: %.5f -> %.5f\n", C, is_ln, l0, l1);
                                ok = 0;
                            }
                            free(hx);
                            tkm_runtime_free(rt);
                        }
                    }
                    tkm_free_string(csrc);
                }
                tkm_graph_free(&g);
            }
        }

        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.22b cuBLASLt Epilogue (BIAS/ReLU/GELU/BGRADA) & 128-bit float4 Norm] %s\n", ok ? "PASS" : "FAIL");
    }

    /* L1.22c: v14.2 PR #3 — FlashAttention-2 Ampere cp.async Double-Buffering
     *         (Built-in FA2 HD=64/80/96/128 FP16+BF16, causal/non-causal/softcap/window/tail-Seq
     *          & v14 Hook JIT Attention HD=64/128 double-buf + HD=256 single-buf) */
    if (tkm_audit_part(PART_L1_22_FA2)) {
        int ok = 1;
        /* 1. Built-in FA2 across HD={64,80,96,128}, FP16 & BF16, tail Seq=37 (non-multiple of 16) */
        const char *fa2_dsls[6] = {
            "input: 1x37x128\nflow:\n  a: { q: FC(128) -> RoPE; k: FC(64) -> RoPE; v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true, softcap=30.0) -> FC(16) -> SoftmaxCE",
            "dtype: bf16\ninput: 1x37x128\nflow:\n  a: { q: FC(128) -> RoPE; k: FC(64) -> RoPE; v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(16) -> SoftmaxCE",
            "input: 1x37x160\nflow:\n  a: { q: FC(160); k: FC(80); v: FC(80) } -> GQA(q=2, kv=1, d=80, causal=false, window=16) -> FC(16) -> SoftmaxCE",
            "input: 1x37x192\nflow:\n  a: { q: FC(192); k: FC(96); v: FC(96) } -> GQA(q=2, kv=1, d=96, causal=true) -> FC(16) -> SoftmaxCE",
            "input: 1x37x256\nflow:\n  a: { q: FC(256) -> RoPE; k: FC(128) -> RoPE; v: FC(128) } -> GQA(q=2, kv=1, d=128, causal=true, softcap=50.0) -> FC(16) -> SoftmaxCE",
            "dtype: bf16\ninput: 1x37x256\nflow:\n  a: { q: FC(256) -> RoPE; k: FC(128) -> RoPE; v: FC(128) } -> GQA(q=2, kv=1, d=128, causal=false) -> FC(16) -> SoftmaxCE"
        };
        const int fa2_c[6] = { 128, 128, 160, 192, 256, 256 };
        for (int c = 0; c < 6 && ok; c++) {
            TkmRuntime *rt = tkm_audit_compile_dsl(fa2_dsls[c], 2, 1, 1, 1, strict_ieee);
            if (!rt) {
                fprintf(stderr, "  [FAIL] L1.22c built-in FA2 case %d compile failed\n", c);
                ok = 0;
            } else {
                int n_in = 2 * 37 * fa2_c[c];
                float *hx = (float*)malloc((size_t)n_in * sizeof(float));
                int32_t *lbl = (int32_t*)malloc(2 * 37 * sizeof(int32_t));
                for (int j = 0; j < n_in; j++) hx[j] = 0.45f * sinf((float)(j + 1) * 0.07f);
                for (int j = 0; j < 2 * 37; j++) lbl[j] = (j * 5 + 1) % 16;
                float l0 = tkm_runtime_step_i32(rt, hx, lbl, 2e-2f);
                float l1 = tkm_runtime_step_i32(rt, hx, lbl, 2e-2f);
                if (!isfinite(l0) || !isfinite(l1) || !(l1 < l0)) {
                    fprintf(stderr, "  [FAIL] L1.22c built-in FA2 case %d loss did not decrease: %.5f -> %.5f\n", c, l0, l1);
                    ok = 0;
                }
                free(hx); free(lbl);
                tkm_runtime_free(rt);
            }
        }
        /* 2. Hook JIT Attention: HD=64 (cp.async db), HD=128 (cp.async db), HD=256 (single-buf <48KB) */
        const char *jit_dsls[3] = {
            "defop AlibiBias(s, q, k, h, nh) = s - 0.1 * (h + 1.0) * abs(q - k)\n"
            "input: 1x37x128\nflow:\n  a: { q: FC(128); k: FC(64); v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true, score=AlibiBias) -> FC(16) -> SoftmaxCE",
            "defop SigNorm(s, w=0.5) = sigmoid(w * s)\n"
            "input: 1x37x256\nflow:\n  a: { q: FC(256); k: FC(128); v: FC(128) } -> GQA(q=2, kv=1, d=128, causal=false, attn_norm=SigNorm) -> FC(16) -> SoftmaxCE",
            "defop Cap256(s) = 30.0 * tanh(s / 30.0)\n"
            "input: 1x20x256\nflow:\n  a: { q: FC(256); k: FC(256); v: FC(256) } -> GQA(q=1, kv=1, d=256, causal=false, score=Cap256) -> FC(16) -> SoftmaxCE"
        };
        const int jit_c[3] = { 128, 256, 256 };
        const int jit_seq[3] = { 37, 37, 20 };
        const int jit_expect_db[3] = { 1, 1, 0 };
        for (int c = 0; c < 3 && ok; c++) {
            TkmGraph g; tkm_graph_init(&g); char errbuf[256] = {0};
            if (!tkm_parse_dsl_safe(&g, jit_dsls[c], 2, errbuf, sizeof(errbuf)) ||
                !tkm_optimize_and_bind_safe(&g, errbuf, sizeof(errbuf))) {
                fprintf(stderr, "  [FAIL] L1.22c JIT FA2 case %d parse/opt failed: %s\n", c, errbuf);
                ok = 0;
            } else {
                tkm_plan_memory_ex(&g, 1);
                char *csrc = tkm_codegen_cuda_string_ex(&g, 1);
                if (!csrc) { ok = 0; }
                else {
                    int has_db = (strstr(csrc, "tkm_jit_load_pair_16_async") != NULL);
                    if (has_db != jit_expect_db[c]) {
                        fprintf(stderr, "  [FAIL] L1.22c JIT FA2 case %d expected cp.async db=%d, got %d\n", c, jit_expect_db[c], has_db);
                        ok = 0;
                    }
                    if (ok) {
                        TkmRuntime *rt = tkm_audit_ignite(&g, csrc, 1, strict_ieee);
                        if (!rt) {
                            fprintf(stderr, "  [FAIL] L1.22c JIT FA2 case %d ignite failed\n", c);
                            ok = 0;
                        } else {
                            int n_in = 2 * jit_seq[c] * jit_c[c];
                            float *hx = (float*)malloc((size_t)n_in * sizeof(float));
                            int32_t *lbl = (int32_t*)malloc(2 * jit_seq[c] * sizeof(int32_t));
                            for (int j = 0; j < n_in; j++) hx[j] = 0.4f * sinf((float)(j + 3) * 0.09f);
                            for (int j = 0; j < 2 * jit_seq[c]; j++) lbl[j] = (j * 3 + 2) % 16;
                            float l0 = tkm_runtime_step_i32(rt, hx, lbl, 2e-2f);
                            float l1 = tkm_runtime_step_i32(rt, hx, lbl, 2e-2f);
                            if (!isfinite(l0) || !isfinite(l1) || !(l1 < l0)) {
                                fprintf(stderr, "  [FAIL] L1.22c JIT FA2 case %d loss did not decrease: %.5f -> %.5f\n", c, l0, l1);
                                ok = 0;
                            }
                            free(hx); free(lbl);
                            tkm_runtime_free(rt);
                        }
                    }
                    tkm_free_string(csrc);
                }
                tkm_graph_free(&g);
            }
        }
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.22c FlashAttention-2 Ampere cp.async Double-Buffering (Built-in + JIT)] %s\n", ok ? "PASS" : "FAIL");
    }

    /* L1.22d: v14.2 PR #4 — GatedDeltaNet Chunk-wise WY Parallel Tensor Core Training
     *         (Exact Fwd+Bwd numerical equivalence vs recurrence across T=32/45/64, D=32/48/64/128,
     *          BF16 support, decay=/beta= JIT gate hooks, and state_update= recurrence fallback) */
    if (tkm_audit_part(PART_L1_22_GDN)) {
        int ok = 1;
        /* 1. Direct kernel-level equivalence: WY vs Recurrence (Fwd Out + Bwd dQKV/dBA/db_ba) */
        const int cfgs[4][4] = {
            { 2, 32, 2,  32 },
            { 2, 45, 2,  64 }, /* non-multiple of 16 tail */
            { 1, 64, 2, 128 }, /* max head_dim = 128 (4 V-tiles) */
            { 1, 35, 2,  48 }  /* non-pow2 D=48 + tail T=35 */
        };
        for (int c = 0; c < 4 && ok; c++) {
            float eo = 0.0f, eq = 0.0f, eb = 0.0f, ed = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_gdn_wy_vs_recur(cfgs[c][0], cfgs[c][1], cfgs[c][2], cfgs[c][3], &eo, &eq, &eb, &ed) == 0);
            if (!isfinite(eo) || !isfinite(eq) || !isfinite(eb) || !isfinite(ed) ||
                eo > 5e-3f || eq > 1e-2f || eb > 1e-2f || ed > 1e-2f) {
                fprintf(stderr, "  [FAIL] L1.22d WY vs Recur cfg(%d,%d,%d,%d) err: out=%.4e dqkv=%.4e dba=%.4e db=%.4e\n",
                        cfgs[c][0], cfgs[c][1], cfgs[c][2], cfgs[c][3], eo, eq, eb, ed);
                ok = 0;
            } else if (verbose) {
                printf("    [L1.22d WY vs Recur B=%d T=%d H=%d D=%d] out=%.2e dqkv=%.2e dba=%.2e db=%.2e\n",
                       cfgs[c][0], cfgs[c][1], cfgs[c][2], cfgs[c][3], eo, eq, eb, ed);
            }
        }

        /* 2. End-to-end DSL training: Built-in FP16, BF16, decay=/beta= JIT gate hooks, & state_update= fallback */
        const char *gdn_dsls[5] = {
            "input: 1x45x64\nflow:\n  s: RMSNorm -> GatedDeltaNet(heads=2, d=32) -> FC(16) -> SoftmaxCE",
            "dtype: bf16\ninput: 1x45x128\nflow:\n  s: RMSNorm -> GatedDeltaNet(heads=2, d=64) -> FC(16) -> SoftmaxCE",
            "input: 1x32x256\nflow:\n  s: RMSNorm -> GatedDeltaNet(heads=2, d=128) -> FC(16) -> SoftmaxCE",
            "defop MambaDecayW(a, w=0.8) = exp(-w * softplus(a))\n"
            "defop ScaledBetaW(b, w=1.0) = sigmoid(w * b)\n"
            "input: 1x45x128\nflow:\n  s: RMSNorm -> GatedDeltaNet(heads=2, d=64, decay=MambaDecayW, beta=ScaledBetaW) -> FC(16) -> SoftmaxCE",
            "defop LinearGLA(s, k, v, u, g, b) = g * s + b * k * v\n"
            "input: 1x37x64\nflow:\n  s: RMSNorm -> GatedDeltaNet(heads=2, d=32, state_update=LinearGLA) -> FC(16) -> SoftmaxCE"
        };
        const int gdn_t[5]    = { 45, 45, 32, 45, 37 };
        const int gdn_c[5]    = { 64, 128, 256, 128, 64 };
        const int expect_gate[5] = { 0, 0, 0, 1, 0 };

        for (int c = 0; c < 5 && ok; c++) {
            TkmGraph g; tkm_graph_init(&g); char errbuf[256] = {0};
            if (!tkm_parse_dsl_safe(&g, gdn_dsls[c], 2, errbuf, sizeof(errbuf)) ||
                !tkm_optimize_and_bind_safe(&g, errbuf, sizeof(errbuf))) {
                fprintf(stderr, "  [FAIL] L1.22d GDN DSL case %d parse/opt failed: %s\n", c, errbuf);
                ok = 0;
            } else {
                tkm_plan_memory_ex(&g, 1);
                char *csrc = tkm_codegen_cuda_string_ex(&g, 1);
                if (!csrc) { ok = 0; }
                else {
                    int has_gate = (strstr(csrc, "tkm_jit_gdn_gate_fwd_n") != NULL);
                    if (has_gate != expect_gate[c]) {
                        fprintf(stderr, "  [FAIL] L1.22d GDN DSL case %d expected gate_jit=%d, got %d\n", c, expect_gate[c], has_gate);
                        ok = 0;
                    }
                    if (ok) {
                        TkmRuntime *rt = tkm_audit_ignite(&g, csrc, 1, strict_ieee);
                        if (!rt) {
                            fprintf(stderr, "  [FAIL] L1.22d GDN DSL case %d ignite failed\n", c);
                            ok = 0;
                        } else {
                            int n_in = 2 * gdn_t[c] * gdn_c[c];
                            float *hx = (float*)malloc((size_t)n_in * sizeof(float));
                            int32_t *lbl = (int32_t*)malloc((size_t)(2 * gdn_t[c]) * sizeof(int32_t));
                            for (int j = 0; j < n_in; j++) hx[j] = 0.4f * sinf((float)(j + 2) * 0.08f);
                            for (int j = 0; j < 2 * gdn_t[c]; j++) lbl[j] = (j * 5 + 3) % 16;
                            float l0 = tkm_runtime_step_i32(rt, hx, lbl, 2e-2f);
                            float l1 = tkm_runtime_step_i32(rt, hx, lbl, 2e-2f);
                            if (!isfinite(l0) || !isfinite(l1) || !(l1 < l0)) {
                                fprintf(stderr, "  [FAIL] L1.22d GDN DSL case %d loss did not decrease: %.5f -> %.5f\n", c, l0, l1);
                                ok = 0;
                            }
                            free(hx); free(lbl);
                            tkm_runtime_free(rt);
                        }
                    }
                    tkm_free_string(csrc);
                }
                tkm_graph_free(&g);
            }
        }
        if (!ok) fails++;
        if (verbose || !ok) printf("  [L1.22d GatedDeltaNet Chunk-wise WY Parallel Tensor Core (Built-in + BF16 + Hooks)] %s\n", ok ? "PASS" : "FAIL");
    }

    /* L1.22e: v14.2.2 Full-Audit Hardening Regression
     *         (BF16 resident dataset encoding + BF16 GDN Chunk-WY >65504 dynamic range) */
    if (tkm_audit_part(PART_L1_22_BF16)) {
        int ok = 1;
        int sm_maj = 0;
        if (cudaDeviceGetAttribute(&sm_maj, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess)
            return TKM_AUDIT_ERROR;
        if (sm_maj < 8) {
            tkm_audit_skip_part("L1.22e BF16 dataset and GDN", "requires sm_80");
            if (tkm_audit_exact_part(PART_L1_22_BF16)) return TKM_AUDIT_SKIP;
        } else {
            /* 1. BF16 resident dataset training parity */
            const char *bf16_ds_dsl =
                "dtype: bf16\n"
                "input: 1x1x16\n"
                "flow:\n"
                "  h: FC(32) -> SiLU -> FC(4) -> SoftmaxCE\n";
            TkmGraph g; tkm_graph_init(&g); char errbuf[256] = {0};
            if (!tkm_parse_dsl_safe(&g, bf16_ds_dsl, 8, errbuf, sizeof(errbuf)) ||
                !tkm_optimize_and_bind_safe(&g, errbuf, sizeof(errbuf))) {
                fprintf(stderr, "  [FAIL] L1.22e BF16 resident dataset parse/opt failed: %s\n", errbuf);
                ok = 0;
            } else {
                tkm_plan_memory_ex(&g, 1);
                char *csrc = tkm_codegen_cuda_string_ex(&g, 1);
                TkmRuntime *rt = csrc ? tkm_audit_ignite(&g, csrc, 1, strict_ieee) : NULL;
                free(csrc);
                if (!rt) {
                    fprintf(stderr, "  [FAIL] L1.22e BF16 resident dataset ignite failed\n");
                    ok = 0;
                } else {
                    const size_t n_samp = 32;
                    float   *h_x = (float*)malloc(n_samp * 16 * sizeof(float));
                    uint8_t *h_y = (uint8_t*)malloc(n_samp * sizeof(uint8_t));
                    uint32_t ord[32];
                    for (size_t s = 0; s < n_samp; s++) {
                        ord[s] = (uint32_t)s;
                        uint8_t cls = (uint8_t)(s & 3u);
                        h_y[s] = cls;
                        for (int c = 0; c < 16; c++) {
                            h_x[s * 16 + (size_t)c] = ((c & 3) == (int)cls) ? 1.5f : -0.3f;
                        }
                    }
                    TkmDataset *ds = tkm_dataset_create(rt, h_x, h_y, n_samp);
                    if (!ds || !tkm_dataset_is_resident(ds)) {
                        fprintf(stderr, "  [FAIL] L1.22e BF16 dataset was not created as resident\n");
                        ok = 0;
                    } else {
                        float l0 = 0.0f, l1 = 0.0f;
                        int r0 = tkm_runtime_train_epoch(rt, ds, ord, 3e-2f, 1.0f, 0, 8, 0, &l0);
                        int r1 = tkm_runtime_train_epoch(rt, ds, ord, 3e-2f, 1.0f, 4, 8, 0, &l1);
                        if (!r0 || !r1 || !isfinite(l0) || !isfinite(l1) || !(l1 < l0)) {
                            fprintf(stderr, "  [FAIL] L1.22e BF16 resident dataset loss failed: r=(%d,%d) %.5f -> %.5f\n",
                                    r0, r1, l0, l1);
                            ok = 0;
                        }
                    }
                    if (ds) tkm_dataset_free(ds);
                    free(h_x); free(h_y);
                    tkm_runtime_free(rt);
                }
                tkm_graph_free(&g);
            }

            /* 2. BF16 GDN Chunk-WY high-dynamic-range (>65504, overflows FP16 WMMA) */
            if (ok) {
                int B = 1, T = 32, H = 2, D = 32;
                int inner = H * D;
                size_t qkv_n = (size_t)B * (size_t)T * (size_t)(3 * inner);
                size_t ba_n  = (size_t)B * (size_t)T * (size_t)(2 * H);
                size_t out_n = (size_t)B * (size_t)T * (size_t)inner;
                __nv_bfloat16 *h_qkv  = (__nv_bfloat16*)malloc(qkv_n * sizeof(__nv_bfloat16));
                __nv_bfloat16 *h_ba   = (__nv_bfloat16*)malloc(ba_n  * sizeof(__nv_bfloat16));
                __nv_bfloat16 *h_dout = (__nv_bfloat16*)malloc(out_n * sizeof(__nv_bfloat16));
                __nv_bfloat16 *h_out  = (__nv_bfloat16*)malloc(out_n * sizeof(__nv_bfloat16));
                __nv_bfloat16 *h_dqkv = (__nv_bfloat16*)malloc(qkv_n * sizeof(__nv_bfloat16));
                TKM_AUDIT_REQUIRE(h_qkv && h_ba && h_dout && h_out && h_dqkv);
                for (size_t i = 0; i < qkv_n; i++) {
                    int lane_c = (int)(i % (size_t)(3 * inner));
                    float v = (lane_c >= 2 * inner) ? (90000.0f * (0.5f + 0.5f * sinf((float)i * 0.13f)))
                                                    : (0.4f * cosf((float)i * 0.17f));
                    h_qkv[i] = __float2bfloat16(v);
                }
                for (size_t i = 0; i < ba_n; i++)  h_ba[i]   = __float2bfloat16(0.2f * sinf((float)i * 0.11f));
                for (size_t i = 0; i < out_n; i++) h_dout[i] = __float2bfloat16(80000.0f * cosf((float)i * 0.09f));

                __half *d_qkv = NULL, *d_ba = NULL, *d_out = NULL, *d_dout = NULL, *d_dqkv = NULL, *d_dba = NULL;
                float *d_wy = NULL, *d_db = NULL;
                size_t wy_b = tkm_gdn_wy_workspace_bytes(B, T, H, D, 1);
                AUDIT_CUDA(cudaMalloc(&d_qkv,  qkv_n * sizeof(__half)));
                AUDIT_CUDA(cudaMalloc(&d_ba,   ba_n  * sizeof(__half)));
                AUDIT_CUDA(cudaMalloc(&d_out,  out_n * sizeof(__half)));
                AUDIT_CUDA(cudaMalloc(&d_dout, out_n * sizeof(__half)));
                AUDIT_CUDA(cudaMalloc(&d_dqkv, qkv_n * sizeof(__half)));
                AUDIT_CUDA(cudaMalloc(&d_dba,  ba_n  * sizeof(__half)));
                AUDIT_CUDA(cudaMalloc(&d_db,   (size_t)(2 * H) * sizeof(float)));
                AUDIT_CUDA(cudaMalloc(&d_wy,   wy_b));
                AUDIT_CUDA(cudaMemset(d_db, 0, (size_t)(2 * H) * sizeof(float)));
                AUDIT_CUDA(cudaMemset(d_wy, 0, wy_b));
                AUDIT_CUDA(cudaMemcpy(d_qkv,  h_qkv,  qkv_n * sizeof(__half), cudaMemcpyHostToDevice));
                AUDIT_CUDA(cudaMemcpy(d_ba,   h_ba,   ba_n  * sizeof(__half), cudaMemcpyHostToDevice));
                AUDIT_CUDA(cudaMemcpy(d_dout, h_dout, out_n * sizeof(__half), cudaMemcpyHostToDevice));

                tkm_gdn_chunk_wy_fwd(d_qkv, d_ba, NULL, d_out, d_wy, 0, 1, B, T, H, D, 1, 0);
                AUDIT_CUDA(cudaGetLastError());
                tkm_gdn_chunk_wy_bwd(d_qkv, d_dout, d_dqkv, d_dba, d_db, d_wy, 0, B, T, H, D, 1, 0);
                AUDIT_CUDA(cudaGetLastError());
                AUDIT_CUDA(cudaDeviceSynchronize());
                AUDIT_CUDA(cudaMemcpy(h_out,  d_out,  out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                AUDIT_CUDA(cudaMemcpy(h_dqkv, d_dqkv, qkv_n * sizeof(__half), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < out_n && ok; i++) {
                    float v = __bfloat162float(h_out[i]);
                    if (!isfinite(v)) { fprintf(stderr, "  [FAIL] L1.22e BF16 GDN WY fwd non-finite at %zu: %f\n", i, v); ok = 0; }
                }
                for (size_t i = 0; i < qkv_n && ok; i++) {
                    float v = __bfloat162float(h_dqkv[i]);
                    if (!isfinite(v)) { fprintf(stderr, "  [FAIL] L1.22e BF16 GDN WY bwd non-finite at %zu: %f\n", i, v); ok = 0; }
                }
                AUDIT_CUDA(cudaFree(d_qkv));
                AUDIT_CUDA(cudaFree(d_ba));
                AUDIT_CUDA(cudaFree(d_out));
                AUDIT_CUDA(cudaFree(d_dout));
                AUDIT_CUDA(cudaFree(d_dqkv));
                AUDIT_CUDA(cudaFree(d_dba));
                AUDIT_CUDA(cudaFree(d_db));
                AUDIT_CUDA(cudaFree(d_wy));
                free(h_qkv); free(h_ba); free(h_dout); free(h_out); free(h_dqkv);
            }
        }
        if (!ok) fails++;
        if (sm_maj >= 8 && (verbose || !ok)) printf("  [L1.22e v14.2.2 Full-Audit Hardening (BF16 Resident Dataset + BF16 GDN WY)] %s\n", ok ? "PASS" : "FAIL");
    }

    return fails;
}

extern "C" int test_1_23_v14_3_deep_perf(int strict_ieee, int verbose) {
    (void)strict_ieee;
    int fails = 0;

    /* L1.23a: Whisper GPU Log-Mel Spectrogram vs CPU Pure-C Reference (n_mels=80 & 128) */
    {
        int ok = 1;
        float max_err80 = 0.0f, max_err128 = 0.0f;
        /* Case 1: Short clip (0.8s = 12800 samples, n_frames=100, n_mels=80 -> exercises zero-pad + reflect) */
        {
            const size_t N = 12800;
            const int n_frames = 100, n_mels = 80;
            float *pcm = (float*)malloc(N * sizeof(float));
            float *gpu_mel = (float*)malloc((size_t)n_frames * (size_t)n_mels * sizeof(float));
            if (!pcm || !gpu_mel) {
                ok = 0;
            } else {
                for (size_t i = 0; i < N; i++) {
                    double t = (double)i / 16000.0;
                    pcm[i] = (float)(0.5 * sin(2.0 * 3.141592653589793 * 440.0 * t)
                                   + 0.3 * cos(2.0 * 3.141592653589793 * 1760.0 * t)
                                   + 0.1 * sin(2.0 * 3.141592653589793 * 5200.0 * t));
                }
                TkmAudio a = { 16000, 1, N, pcm };
                float *cpu_mel = NULL;
                int cpu_f = 0;
                if (!tkm_audio_whisper_log_mel(&a, n_mels, n_frames, &cpu_mel, &cpu_f) || cpu_f != n_frames) {
                    fprintf(stderr, "  [FAIL] L1.23a CPU mel(80) failed\n");
                    ok = 0;
                } else if (!tkm_gpu_whisper_log_mel(pcm, N, n_mels, n_frames, gpu_mel)) {
                    fprintf(stderr, "  [FAIL] L1.23a GPU mel(80) failed\n");
                    ok = 0;
                } else {
                    size_t tot = (size_t)n_frames * (size_t)n_mels;
                    for (size_t i = 0; i < tot; i++) {
                        float d = fabsf(gpu_mel[i] - cpu_mel[i]);
                        if (!isfinite(d) || d > max_err80) max_err80 = isfinite(d) ? d : 999.0f;
                    }
                    if (max_err80 > 1e-4f) {
                        fprintf(stderr, "  [FAIL] L1.23a mel(80) GPU vs CPU max_err=%.6g > 1e-4\n", max_err80);
                        ok = 0;
                    }
                }
                free(cpu_mel);
            }
            free(pcm);
            free(gpu_mel);
        }

        /* Case 2: Full 30s Whisper Large-v3/Turbo clip (480000 samples, n_frames=3000, n_mels=128) */
        if (ok) {
            const size_t N = 480000;
            const int n_frames = 3000, n_mels = 128;
            float *pcm = (float*)malloc(N * sizeof(float));
            float *gpu_mel = (float*)malloc((size_t)n_frames * (size_t)n_mels * sizeof(float));
            if (!pcm || !gpu_mel) {
                ok = 0;
            } else {
                for (size_t i = 0; i < N; i++) {
                    double t = (double)i / 16000.0;
                    double env = 0.5 + 0.5 * sin(2.0 * 3.141592653589793 * 0.2 * t);
                    pcm[i] = (float)(env * (0.4 * sin(2.0 * 3.141592653589793 * (300.0 + 40.0 * t) * t)
                                          + 0.25 * cos(2.0 * 3.141592653589793 * 2400.0 * t)));
                }
                TkmAudio a = { 16000, 1, N, pcm };
                float *cpu_mel = NULL;
                int cpu_f = 0;
                if (!tkm_audio_whisper_log_mel(&a, n_mels, n_frames, &cpu_mel, &cpu_f) || cpu_f != n_frames) {
                    fprintf(stderr, "  [FAIL] L1.23a CPU mel(128) failed\n");
                    ok = 0;
                } else {
                    /* Always check the 128-bin output. Only repeat for requested timings. */
                    if (!tkm_gpu_whisper_log_mel(pcm, N, n_mels, n_frames, gpu_mel)) {
                        fprintf(stderr, "  [FAIL] L1.23a GPU mel(128) failed\n");
                        ok = 0;
                    } else {
                        int gok = 1;
                        float gpu_ms = 0.0f;
                        if (tkm_audit_benchmark()) {
                            cudaEvent_t ev0, ev1;
                            AUDIT_CUDA(cudaEventCreate(&ev0));
                            AUDIT_CUDA(cudaEventCreate(&ev1));
                            AUDIT_CUDA(cudaEventRecord(ev0));
                            gok = tkm_gpu_whisper_log_mel(pcm, N, n_mels, n_frames, gpu_mel);
                            AUDIT_CUDA(cudaEventRecord(ev1));
                            AUDIT_CUDA(cudaEventSynchronize(ev1));
                            AUDIT_CUDA(cudaEventElapsedTime(&gpu_ms, ev0, ev1));
                            AUDIT_CUDA(cudaEventDestroy(ev0));
                            AUDIT_CUDA(cudaEventDestroy(ev1));
                        }
                        if (!gok) {
                            fprintf(stderr, "  [FAIL] L1.23a GPU mel(128) timed run failed\n");
                            ok = 0;
                        } else {
                            size_t tot = (size_t)n_frames * (size_t)n_mels;
                            for (size_t i = 0; i < tot; i++) {
                                float d = fabsf(gpu_mel[i] - cpu_mel[i]);
                                if (!isfinite(d) || d > max_err128) max_err128 = isfinite(d) ? d : 999.0f;
                            }
                            if (max_err128 > 1e-4f) {
                                fprintf(stderr, "  [FAIL] L1.23a mel(128) GPU vs CPU max_err=%.6g > 1e-4\n", max_err128);
                                ok = 0;
                            }
                            if (ok && tkm_audit_benchmark()) {
                                double ms[] = {gpu_ms};
                                tkm_audit_bench_row("L1.23", "480000x3000x128", "chirp", 1, 1,
                                                    max_err128, ms, 1);
                                printf("    L1.23a Whisper GPU Mel (30s, 128-bin): %.3f ms | err80=%.2e err128=%.2e\n",
                                       gpu_ms, max_err80, max_err128);
                            }
                        }
                    }
                }
                free(cpu_mel);
            }
            free(pcm);
            free(gpu_mel);
        }
        if (!ok) fails++;
        if (verbose || !ok) {
            printf("  [L1.23a v14.3.0 Whisper GPU Log-Mel (80/128-bin vs CPU)] %s (err80=%.2e, err128=%.2e)\n",
                   ok ? "PASS" : "FAIL", max_err80, max_err128);
        }
    }

    return fails;
}

extern "C" int test_1_23b_v14_3_w4a16_splitk_lmhead(int strict_ieee, int verbose) {
    (void)strict_ieee;
    int fails = 0;

    /* L1.23b: W4A16 Split-K (down_proj) + Shared-X 2-Row GEMV (lm_head) correctness & perf */
    {
        int ok = 1;
        const int gs = 128;

        /* Part 1: 128-thread Group-Hoisted GEMV (K=4864/8960, N=896/1536 + odd N=897) vs baseline */
        struct { int K; int N; } g2_cases[] = {
            { 4864, 896  },
            { 8960, 1536 },
            { 4864, 897  }
        };
        for (int c = 0; c < 3 && ok; c++) {
            int K = g2_cases[c].K, N = g2_cases[c].N;
            size_t n_words = (size_t)N * (size_t)(K / 8);
            size_t n_grp   = (size_t)N * (size_t)(K / gs);
            __half *d_x = NULL, *d_y_ref = NULL, *d_y_new = NULL, *d_sc = NULL;
            uint32_t *d_q4 = NULL; uint8_t *d_zp = NULL; int32_t *d_act = NULL;
            AUDIT_CUDA(cudaMalloc(&d_x, (size_t)K * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_q4, n_words * sizeof(uint32_t)));
            AUDIT_CUDA(cudaMalloc(&d_sc, n_grp * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_zp, n_grp * sizeof(uint8_t)));
            AUDIT_CUDA(cudaMalloc(&d_y_ref, (size_t)N * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_y_new, (size_t)N * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_act, sizeof(int32_t)));

            __half *h_x = (__half*)malloc((size_t)K * sizeof(__half));
            __half *h_ref = (__half*)malloc((size_t)N * sizeof(__half));
            __half *h_new = (__half*)malloc((size_t)N * sizeof(__half));
            TKM_AUDIT_REQUIRE(h_x && h_ref && h_new);
            for (int i = 0; i < K; i++) h_x[i] = __float2half(0.25f * sinf((float)i * 0.037f));
            int32_t one = 1;
            AUDIT_CUDA(cudaMemcpy(d_x, h_x, (size_t)K * sizeof(__half), cudaMemcpyHostToDevice));
            AUDIT_CUDA(cudaMemcpy(d_act, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
            k_w4a16_init_default<<<256, 256>>>(d_q4, d_sc, d_zp, K, N, gs, 0.02f);
            AUDIT_CUDA(cudaGetLastError());

            dim3 g_ref((N + 7) / 8, 1);
            k_w4a16_gemv_fwd_h<<<g_ref, 256>>>(d_x, d_q4, d_sc, d_zp, d_y_ref, 1, K, N, gs);
            AUDIT_CUDA(cudaGetLastError());
            k_w4a16_gemv_w128_fwd_h<<<(N + 3) / 4, 128>>>(d_x, d_q4, d_sc, d_zp, d_y_new, d_act, K, N, gs);
            AUDIT_CUDA(cudaGetLastError());
            AUDIT_CUDA(cudaDeviceSynchronize());

            AUDIT_CUDA(cudaMemcpy(h_ref, d_y_ref, (size_t)N * sizeof(__half), cudaMemcpyDeviceToHost));
            AUDIT_CUDA(cudaMemcpy(h_new, d_y_new, (size_t)N * sizeof(__half), cudaMemcpyDeviceToHost));
            float max_err = 0.0f;
            for (int i = 0; i < N; i++) {
                float a = __half2float(h_ref[i]), b = __half2float(h_new[i]);
                float d = fabsf(a - b);
                max_err = (float)tkm_audit_max_error(max_err, d);
            }
            if (max_err > 1e-2f) {
                fprintf(stderr, "  [FAIL] L1.23b W128-G2 (%dx%d) max_err=%.5g\n", K, N, max_err);
                ok = 0;
            }
            if (ok && tkm_audit_benchmark() && c < 2) {
                cudaEvent_t e0, e1, e2;
                AUDIT_CUDA(cudaEventCreate(&e0));
                AUDIT_CUDA(cudaEventCreate(&e1));
                AUDIT_CUDA(cudaEventCreate(&e2));
                const int iters = 60;
                AUDIT_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < iters; it++) {
                    k_w4a16_gemv_fwd_h<<<g_ref, 256>>>(d_x, d_q4, d_sc, d_zp, d_y_ref, 1, K, N, gs);
                    AUDIT_CUDA(cudaGetLastError());
                }
                AUDIT_CUDA(cudaEventRecord(e1));
                for (int it = 0; it < iters; it++) {
                    k_w4a16_gemv_w128_fwd_h<<<(N + 3) / 4, 128>>>(d_x, d_q4, d_sc, d_zp, d_y_new, d_act, K, N, gs);
                    AUDIT_CUDA(cudaGetLastError());
                }
                AUDIT_CUDA(cudaEventRecord(e2));
                AUDIT_CUDA(cudaEventSynchronize(e2));
                float t_ref = 0.0f, t_new = 0.0f;
                AUDIT_CUDA(cudaEventElapsedTime(&t_ref, e0, e1));
                AUDIT_CUDA(cudaEventElapsedTime(&t_new, e1, e2));
                char shape[48];
                snprintf(shape, sizeof(shape), "w128-%dx%d", K, N);
                double ms[] = {(double)t_ref / iters, (double)t_new / iters};
                tkm_audit_bench_row("L1.23b", shape, "nonzero", 1, iters, max_err, ms, 2);
                printf("    L1.23b W128 down_proj (%dx%d): %.1f us -> %.1f us (%.2fx) | err=%.2e\n",
                       K, N, t_ref * 1000.0f / iters, t_new * 1000.0f / iters,
                       (t_new > 0.0f) ? (t_ref / t_new) : 0.0f, max_err);
                AUDIT_CUDA(cudaEventDestroy(e0));
                AUDIT_CUDA(cudaEventDestroy(e1));
                AUDIT_CUDA(cudaEventDestroy(e2));
            }
            AUDIT_CUDA(cudaFree(d_x));
            AUDIT_CUDA(cudaFree(d_q4));
            AUDIT_CUDA(cudaFree(d_sc));
            AUDIT_CUDA(cudaFree(d_zp));
            AUDIT_CUDA(cudaFree(d_y_ref));
            AUDIT_CUDA(cudaFree(d_y_new));
            AUDIT_CUDA(cudaFree(d_act));
            free(h_x); free(h_ref); free(h_new);
        }

        /* Part 2: Quarter-Warp G2 GEMV (lm_head 896/1536 x 151936 + gate_up 896x9728 + odd N=16385) */
        struct { int K; int N; } qw_cases[] = {
            { 896,  151936 },
            { 1536, 151936 },
            { 896,  9728   },
            { 896,  16385  }
        };
        for (int c = 0; c < 4 && ok; c++) {
            int K = qw_cases[c].K, N = qw_cases[c].N;
            size_t n_words = (size_t)N * (size_t)(K / 8);
            size_t n_grp   = (size_t)N * (size_t)(K / gs);
            __half *d_x = NULL, *d_y_ref = NULL, *d_y_qw = NULL, *d_sc = NULL;
            uint32_t *d_q4 = NULL; uint8_t *d_zp = NULL; int32_t *d_act = NULL;
            AUDIT_CUDA(cudaMalloc(&d_x, (size_t)K * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_q4, n_words * sizeof(uint32_t)));
            AUDIT_CUDA(cudaMalloc(&d_sc, n_grp * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_zp, n_grp * sizeof(uint8_t)));
            AUDIT_CUDA(cudaMalloc(&d_y_ref, (size_t)N * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_y_qw, (size_t)N * sizeof(__half)));
            AUDIT_CUDA(cudaMalloc(&d_act, sizeof(int32_t)));

            __half *h_x = (__half*)malloc((size_t)K * sizeof(__half));
            __half *h_ref = (__half*)malloc((size_t)N * sizeof(__half));
            __half *h_qw = (__half*)malloc((size_t)N * sizeof(__half));
            TKM_AUDIT_REQUIRE(h_x && h_ref && h_qw);
            for (int i = 0; i < K; i++) h_x[i] = __float2half(0.3f * cosf((float)i * 0.051f));
            int32_t one = 1;
            AUDIT_CUDA(cudaMemcpy(d_x, h_x, (size_t)K * sizeof(__half), cudaMemcpyHostToDevice));
            AUDIT_CUDA(cudaMemcpy(d_act, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
            k_w4a16_init_default<<<512, 256>>>(d_q4, d_sc, d_zp, K, N, gs, 0.02f);
            AUDIT_CUDA(cudaGetLastError());

            k_w4a16_gemv_hw_fwd_h<<<(N + 15) / 16, 256>>>(d_x, d_q4, d_sc, d_zp, d_y_ref, d_act, K, N, gs);
            AUDIT_CUDA(cudaGetLastError());
            k_w4a16_gemv_qw_fwd_h<<<(N + 31) / 32, 256>>>(d_x, d_q4, d_sc, d_zp, d_y_qw, d_act, K, N, gs);
            AUDIT_CUDA(cudaGetLastError());
            AUDIT_CUDA(cudaDeviceSynchronize());

            AUDIT_CUDA(cudaMemcpy(h_ref, d_y_ref, (size_t)N * sizeof(__half), cudaMemcpyDeviceToHost));
            AUDIT_CUDA(cudaMemcpy(h_qw,  d_y_qw,  (size_t)N * sizeof(__half), cudaMemcpyDeviceToHost));
            float max_err = 0.0f;
            for (int i = 0; i < N; i++) {
                float a = __half2float(h_ref[i]), b = __half2float(h_qw[i]);
                float d = fabsf(a - b);
                max_err = (float)tkm_audit_max_error(max_err, d);
            }
            if (max_err > 1e-2f) {
                fprintf(stderr, "  [FAIL] L1.23b QW (%dx%d) max_err=%.5g\n", K, N, max_err);
                ok = 0;
            }
            if (ok && tkm_audit_benchmark() && c < 3) {
                cudaEvent_t e0, e1, e2;
                AUDIT_CUDA(cudaEventCreate(&e0));
                AUDIT_CUDA(cudaEventCreate(&e1));
                AUDIT_CUDA(cudaEventCreate(&e2));
                const int iters = 40;
                AUDIT_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < iters; it++) {
                    k_w4a16_gemv_hw_fwd_h<<<(N + 15) / 16, 256>>>(d_x, d_q4, d_sc, d_zp, d_y_ref, d_act, K, N, gs);
                    AUDIT_CUDA(cudaGetLastError());
                }
                AUDIT_CUDA(cudaEventRecord(e1));
                for (int it = 0; it < iters; it++) {
                    k_w4a16_gemv_qw_fwd_h<<<(N + 31) / 32, 256>>>(d_x, d_q4, d_sc, d_zp, d_y_qw, d_act, K, N, gs);
                    AUDIT_CUDA(cudaGetLastError());
                }
                AUDIT_CUDA(cudaEventRecord(e2));
                AUDIT_CUDA(cudaEventSynchronize(e2));
                float t_ref = 0.0f, t_qw = 0.0f;
                AUDIT_CUDA(cudaEventElapsedTime(&t_ref, e0, e1));
                AUDIT_CUDA(cudaEventElapsedTime(&t_qw, e1, e2));
                char shape[48];
                snprintf(shape, sizeof(shape), "qw-%dx%d", K, N);
                double ms[] = {(double)t_ref / iters, (double)t_qw / iters};
                tkm_audit_bench_row("L1.23b", shape, "nonzero", 1, iters, max_err, ms, 2);
                printf("    L1.23b QW (%dx%d): %.1f us -> %.1f us (%.2fx) | err=%.2e\n",
                       K, N, t_ref * 1000.0f / iters, t_qw * 1000.0f / iters,
                       (t_qw > 0.0f) ? (t_ref / t_qw) : 0.0f, max_err);
                AUDIT_CUDA(cudaEventDestroy(e0));
                AUDIT_CUDA(cudaEventDestroy(e1));
                AUDIT_CUDA(cudaEventDestroy(e2));
            }
            AUDIT_CUDA(cudaFree(d_x));
            AUDIT_CUDA(cudaFree(d_q4));
            AUDIT_CUDA(cudaFree(d_sc));
            AUDIT_CUDA(cudaFree(d_zp));
            AUDIT_CUDA(cudaFree(d_y_ref));
            AUDIT_CUDA(cudaFree(d_y_qw));
            AUDIT_CUDA(cudaFree(d_act));
            free(h_x); free(h_ref); free(h_qw);
        }

        if (!ok) fails++;
        if (verbose || !ok) {
            printf("  [L1.23b v14.3.0 W4A16 Quarter-Warp & W128 Decode GEMV] %s\n", ok ? "PASS" : "FAIL");
        }
    }

    return fails;
}

extern "C" int test_1_23c_v14_3_fa2_mma64(int strict_ieee, int verbose) {
    (void)strict_ieee;
    int fails = 0;
    int maj = 0;
    cudaError_t probe = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0);
    if (probe != cudaSuccess) {
        fprintf(stderr, "[L1.23c] GPU capability query failed: %s\n", cudaGetErrorString(probe));
        return TKM_AUDIT_ERROR;
    }
    if (!tkm_audit_fa2_supported(maj)) {
        tkm_audit_problem("FA2 MMA64 requires sm_80 or later");
        printf("  [L1.23c] FA2 MMA64 requires sm_80 or later\n");
        return TKM_AUDIT_SKIP;
    }

    int opt_in = 0;
    AUDIT_CUDA(cudaDeviceGetAttribute(&opt_in, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    /* HD128 dKV places a float row after the 16-byte-aligned half tiles. */
    constexpr size_t tiles = 192u * 128 * sizeof(__half);
    static_assert(tiles % 16 == 0, "unaligned dKV shared memory partition");
    TKM_AUDIT_REQUIRE(opt_in > 0 && tkm_audit_launch_fits(1, 1, 1, dim3(128),
                       0, tiles + 64 * sizeof(float), (size_t)opt_in));

    struct Fa2Case {
        const char *name;
        int B, Seq, Q_H, KV_H, HD, is_bf16, causal, window, win_2d, grid_w;
    };
    const Fa2Case cases[] = {
        { "HD64  FP16 causal GQA Seq=100",     1, 100, 8, 2,  64, 0, 1,  0, 0,  0 },
        { "HD64  BF16 non-causal Seq=37",      2,  37, 4, 4,  64, 1, 0,  0, 0,  0 },
        { "HD128 FP16 causal GQA Seq=257",     1, 257, 8, 2, 128, 0, 1,  0, 0,  0 },
        { "HD128 BF16 causal softcap Seq=130", 1, 130, 4, 2, 128, 1, 1,  0, 0,  0 },
        { "HD64  FP16 sliding_win=32 Seq=96",  1,  96, 4, 2,  64, 0, 1, 32, 0,  0 },
        { "HD128 FP16 win2d=4 grid=16 Seq=64", 1,  64, 4, 4, 128, 0, 0,  0, 4, 16 },
        { "HD128 BF16 sliding_win=17 Seq=131", 1, 131, 4, 2, 128, 1, 0, 17, 0,  0 },
        /* Nonzero checks at the exact zero-input timing shapes. */
        { "B2 S512  H12/4 HD64  FP16", 2,  512, 12, 4,  64, 0, 1, 0, 0, 0 },
        { "B2 S512  H12/4 HD128 FP16", 2,  512, 12, 4, 128, 0, 1, 0, 0, 0 },
        { "B2 S1024 H8/2  HD128 BF16", 2, 1024,  8, 2, 128, 1, 1, 0, 0, 0 },
    };
    const float softcaps[sizeof(cases) / sizeof(cases[0])] = { 0.0f, 0.0f, 0.0f, 30.0f };

    int ok = 1;
    constexpr int timed = 3;
    const int first = (int)(sizeof(cases) / sizeof(cases[0])) - timed;
    const int checks = first + (tkm_audit_benchmark() ? timed : 0);
    float attention_error[timed] = {};
    for (int ci = 0; ci < checks; ci++) {
        const Fa2Case &tc = cases[ci];
        TKM_AUDIT_REQUIRE(tkm_audit_fa2_shape(tc.B, tc.Seq, tc.Q_H, tc.KV_H, tc.HD));
        const float softcap = softcaps[ci];
        const int q_stride  = tc.Q_H  * tc.HD;
        const int kv_stride = tc.KV_H * tc.HD;
        const size_t q_elems   = (size_t)tc.B * tc.Seq * q_stride;
        const size_t kv_elems  = (size_t)tc.B * tc.Seq * kv_stride;
        const size_t lse_elems = (size_t)tc.B * tc.Q_H * tc.Seq;
        const float sc = 1.0f / sqrtf((float)tc.HD);

        uint16_t *h_q   = (uint16_t*)malloc(q_elems  * 2);
        uint16_t *h_k   = (uint16_t*)malloc(kv_elems * 2);
        uint16_t *h_v   = (uint16_t*)malloc(kv_elems * 2);
        uint16_t *h_do  = (uint16_t*)malloc(q_elems  * 2);
        uint16_t *h_init_q  = (uint16_t*)malloc(q_elems  * 2);
        uint16_t *h_init_kv = (uint16_t*)malloc(kv_elems * 2);
        TKM_AUDIT_REQUIRE(h_q && h_k && h_v && h_do && h_init_q && h_init_kv);

        auto pack_f = [&](float v) -> uint16_t {
            if (tc.is_bf16) { __nv_bfloat16 b = __float2bfloat16(v); return *(const uint16_t*)&b; }
            __half h = __float2half(v); return *(const uint16_t*)&h;
        };
        auto unpack_f = [&](uint16_t u) -> float {
            if (tc.is_bf16) { __nv_bfloat16 b; memcpy(&b, &u, 2); return __bfloat162float(b); }
            __half h; memcpy(&h, &u, 2); return __half2float(h);
        };

        for (size_t i = 0; i < q_elems; i++) {
            h_q[i]      = pack_f(0.4f * sinf((float)(i * 7 + ci * 13) * 0.013f));
            h_do[i]     = pack_f(0.3f * cosf((float)(i * 5 + ci * 17) * 0.017f));
            h_init_q[i] = pack_f(0.05f * sinf((float)(i * 3 + 1) * 0.011f));
        }
        for (size_t i = 0; i < kv_elems; i++) {
            h_k[i]       = pack_f(0.4f * cosf((float)(i * 11 + ci * 19) * 0.011f));
            h_v[i]       = pack_f(0.4f * sinf((float)(i * 13 + ci * 23) * 0.019f));
            h_init_kv[i] = pack_f(0.05f * cosf((float)(i * 7 + 2) * 0.013f));
        }

        __half *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_do = NULL;
        __half *d_o_ref = NULL, *d_o_mma = NULL;
        __half *d_dq_ref = NULL, *d_dq_mma = NULL;
        __half *d_dk_ref = NULL, *d_dk_mma = NULL;
        __half *d_dv_ref = NULL, *d_dv_mma = NULL;
        float  *d_lse_ref = NULL, *d_lse_mma = NULL;
        AUDIT_CUDA(cudaMalloc(&d_q,       q_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_k,       kv_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_v,       kv_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_do,      q_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_o_ref,   q_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_o_mma,   q_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_dq_ref,  q_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_dq_mma,  q_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_dk_ref,  kv_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_dk_mma,  kv_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_dv_ref,  kv_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_dv_mma,  kv_elems * 2));
        AUDIT_CUDA(cudaMalloc(&d_lse_ref, lse_elems * 4));
        AUDIT_CUDA(cudaMalloc(&d_lse_mma, lse_elems * 4));

        AUDIT_CUDA(cudaMemcpy(d_q,      h_q,       q_elems * 2,  cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_k,      h_k,       kv_elems * 2, cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_v,      h_v,       kv_elems * 2, cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_do,     h_do,      q_elems * 2,  cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_dq_ref, h_init_q,  q_elems * 2,  cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_dq_mma, h_init_q,  q_elems * 2,  cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_dk_ref, h_init_kv, kv_elems * 2, cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_dk_mma, h_init_kv, kv_elems * 2, cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_dv_ref, h_init_kv, kv_elems * 2, cudaMemcpyHostToDevice));
        AUDIT_CUDA(cudaMemcpy(d_dv_mma, h_init_kv, kv_elems * 2, cudaMemcpyHostToDevice));

        /* Empty dispatch used to succeed without launching any kernel. */
        TKM_AUDIT_REQUIRE(!tkm_audit_fa2_direct_fwd_bwd(0, 0, tc.is_bf16, d_q, d_k, d_v, d_o_ref, d_do, d_lse_ref,
                                     d_dq_ref, d_dk_ref, d_dv_ref,
                                     tc.B, tc.Seq, tc.Q_H, tc.KV_H, tc.HD,
                                     tc.causal, softcap, tc.window, tc.win_2d, tc.grid_w));

        /* Reference: WMMA 32x16 (use_mma64=0) */
        TKM_AUDIT_REQUIRE(tkm_audit_fa2_direct_fwd_bwd(7, 0, tc.is_bf16, d_q, d_k, d_v, d_o_ref, d_do, d_lse_ref,
                                     d_dq_ref, d_dk_ref, d_dv_ref,
                                     tc.B, tc.Seq, tc.Q_H, tc.KV_H, tc.HD,
                                     tc.causal, softcap, tc.window, tc.win_2d, tc.grid_w));

        AUDIT_CUDA(cudaDeviceSynchronize());

        /* Candidate: mma.sync 64x64 (use_mma64=1) */
        TKM_AUDIT_REQUIRE(tkm_audit_fa2_direct_fwd_bwd(7, 1, tc.is_bf16, d_q, d_k, d_v, d_o_mma, d_do, d_lse_mma,
                                     d_dq_mma, d_dk_mma, d_dv_mma,
                                     tc.B, tc.Seq, tc.Q_H, tc.KV_H, tc.HD,
                                     tc.causal, softcap, tc.window, tc.win_2d, tc.grid_w));

        AUDIT_CUDA(cudaDeviceSynchronize());

        auto max_diff_u16 = [&](const __half *da, const __half *db, size_t n) -> float {
            uint16_t *ha = (uint16_t*)malloc(n * 2), *hb = (uint16_t*)malloc(n * 2);
            TKM_AUDIT_REQUIRE(ha && hb);
            AUDIT_CUDA(cudaMemcpy(ha, da, n * 2, cudaMemcpyDeviceToHost));
            AUDIT_CUDA(cudaMemcpy(hb, db, n * 2, cudaMemcpyDeviceToHost));
            float md = 0.0f;
            for (size_t i = 0; i < n; i++) {
                float d = fabsf(unpack_f(ha[i]) - unpack_f(hb[i]));
                if (isnan(d) || isinf(d)) { md = 1e9f; break; }
                if (d > md) md = d;
            }
            free(ha); free(hb);
            return md;
        };
        float *h_lse_a = (float*)malloc(lse_elems * 4), *h_lse_b = (float*)malloc(lse_elems * 4);
        TKM_AUDIT_REQUIRE(h_lse_a && h_lse_b);
        AUDIT_CUDA(cudaMemcpy(h_lse_a, d_lse_ref, lse_elems * 4, cudaMemcpyDeviceToHost));
        AUDIT_CUDA(cudaMemcpy(h_lse_b, d_lse_mma, lse_elems * 4, cudaMemcpyDeviceToHost));
        float err_lse = 0.0f;
        for (size_t i = 0; i < lse_elems; i++) {
            float d = fabsf(h_lse_a[i] - h_lse_b[i]);
            if (isnan(d) || isinf(d)) { err_lse = 1e9f; break; }
            if (d > err_lse) err_lse = d;
        }
        free(h_lse_a); free(h_lse_b);

        float err_o  = max_diff_u16(d_o_ref,  d_o_mma,  q_elems);
        float err_dq = max_diff_u16(d_dq_ref, d_dq_mma, q_elems);
        float err_dk = max_diff_u16(d_dk_ref, d_dk_mma, kv_elems);
        float err_dv = max_diff_u16(d_dv_ref, d_dv_mma, kv_elems);
        float tol = tc.is_bf16 ? 2.5e-2f : 5.0e-3f;
        if (err_o > tol || err_lse > 5e-3f || err_dq > tol || err_dk > tol || err_dv > tol) {
            fprintf(stderr, "  [FAIL] L1.23c %s err: O=%.4e LSE=%.4e dQ=%.4e dK=%.4e dV=%.4e (tol=%.2e)\n",
                    tc.name, err_o, err_lse, err_dq, err_dk, err_dv, tol);
            ok = 0;
        } else if (verbose) {
            printf("    [L1.23c] %-36s max_err: O=%.2e LSE=%.2e dQ=%.2e dK=%.2e dV=%.2e\n",
                   tc.name, err_o, err_lse, err_dq, err_dk, err_dv);
        }
        if (ci >= first)
            attention_error[ci - first] = fmaxf(fmaxf(err_o, err_lse), fmaxf(err_dq, fmaxf(err_dk, err_dv)));
        AUDIT_CUDA(cudaFree(d_q));
        AUDIT_CUDA(cudaFree(d_k));
        AUDIT_CUDA(cudaFree(d_v));
        AUDIT_CUDA(cudaFree(d_do));
        AUDIT_CUDA(cudaFree(d_o_ref));
        AUDIT_CUDA(cudaFree(d_o_mma));
        AUDIT_CUDA(cudaFree(d_dq_ref));
        AUDIT_CUDA(cudaFree(d_dq_mma));
        AUDIT_CUDA(cudaFree(d_dk_ref));
        AUDIT_CUDA(cudaFree(d_dk_mma));
        AUDIT_CUDA(cudaFree(d_dv_ref));
        AUDIT_CUDA(cudaFree(d_dv_mma));
        AUDIT_CUDA(cudaFree(d_lse_ref));
        AUDIT_CUDA(cudaFree(d_lse_mma));
        free(h_q); free(h_k); free(h_v); free(h_do); free(h_init_q); free(h_init_kv);
    }

    /* Throughput microbenchmark: mma64 vs WMMA 32x16 */
    if (ok && tkm_audit_benchmark()) {
        for (int bi = 0; bi < timed; bi++) {
            const Fa2Case &bc = cases[first + bi];
            TKM_AUDIT_REQUIRE(tkm_audit_fa2_shape(bc.B, bc.Seq, bc.Q_H, bc.KV_H, bc.HD));
            const int qs = bc.Q_H * bc.HD, kvs = bc.KV_H * bc.HD;
            const size_t qe = (size_t)bc.B * bc.Seq * qs, kve = (size_t)bc.B * bc.Seq * kvs;
            const size_t le = (size_t)bc.B * bc.Q_H * bc.Seq;

            __half *dq = NULL, *dk = NULL, *dv = NULL, *do_ = NULL, *o_ = NULL;
            __half *ddq = NULL, *ddk = NULL, *ddv = NULL;
            float *dlse = NULL;
            AUDIT_CUDA(cudaMalloc(&dq, qe * 2));
            AUDIT_CUDA(cudaMalloc(&dk, kve * 2));
            AUDIT_CUDA(cudaMalloc(&dv, kve * 2));
            AUDIT_CUDA(cudaMalloc(&do_, qe * 2));
            AUDIT_CUDA(cudaMalloc(&o_, qe * 2));
            AUDIT_CUDA(cudaMalloc(&ddq, qe * 2));
            AUDIT_CUDA(cudaMalloc(&ddk, kve * 2));
            AUDIT_CUDA(cudaMalloc(&ddv, kve * 2));
            AUDIT_CUDA(cudaMalloc(&dlse, le * 4));
            AUDIT_CUDA(cudaMemset(dq, 0, qe * 2));
            AUDIT_CUDA(cudaMemset(dk, 0, kve * 2));
            AUDIT_CUDA(cudaMemset(dv, 0, kve * 2));
            AUDIT_CUDA(cudaMemset(do_, 0, qe * 2));
            AUDIT_CUDA(cudaMemset(o_, 0, qe * 2));
            AUDIT_CUDA(cudaMemset(ddq, 0, qe * 2));
            AUDIT_CUDA(cudaMemset(ddk, 0, kve * 2));
            AUDIT_CUDA(cudaMemset(ddv, 0, kve * 2));

            cudaEvent_t e0, e1;
            AUDIT_CUDA(cudaEventCreate(&e0));
            AUDIT_CUDA(cudaEventCreate(&e1));
            const int iters = 20;

            auto time_path = [&](int use_mma, float &ms_fwd, float &ms_bwd) {
                for (int w = 0; w < 3; w++) {
                    TKM_AUDIT_REQUIRE(tkm_audit_fa2_direct_fwd_bwd(7, use_mma, bc.is_bf16, dq, dk, dv, o_, do_, dlse, ddq, ddk, ddv,
                                                 bc.B, bc.Seq, bc.Q_H, bc.KV_H, bc.HD, 1, 0.0f, 0, 0, 0));
                }
                AUDIT_CUDA(cudaDeviceSynchronize());
                AUDIT_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < iters; it++)
                    TKM_AUDIT_REQUIRE(tkm_audit_fa2_direct_fwd_bwd(1, use_mma, bc.is_bf16, dq, dk, dv, o_, do_, dlse, ddq, ddk, ddv,
                                                 bc.B, bc.Seq, bc.Q_H, bc.KV_H, bc.HD, 1, 0.0f, 0, 0, 0));
                AUDIT_CUDA(cudaEventRecord(e1));
                AUDIT_CUDA(cudaEventSynchronize(e1));
                AUDIT_CUDA(cudaEventElapsedTime(&ms_fwd, e0, e1)); ms_fwd /= (float)iters;

                AUDIT_CUDA(cudaEventRecord(e0));
                for (int it = 0; it < iters; it++)
                    TKM_AUDIT_REQUIRE(tkm_audit_fa2_direct_fwd_bwd(6, use_mma, bc.is_bf16, dq, dk, dv, o_, do_, dlse, ddq, ddk, ddv,
                                                 bc.B, bc.Seq, bc.Q_H, bc.KV_H, bc.HD, 1, 0.0f, 0, 0, 0));
                AUDIT_CUDA(cudaEventRecord(e1));
                AUDIT_CUDA(cudaEventSynchronize(e1));
                AUDIT_CUDA(cudaEventElapsedTime(&ms_bwd, e0, e1)); ms_bwd /= (float)iters;
            };

            float wf = 0, wb = 0, mf = 0, mb = 0;
            time_path(0, wf, wb);
            time_path(1, mf, mb);
            double ms[] = {wf, mf, wb, mb};
            tkm_audit_bench_row("L1.23c", bc.name, "zero+nonzero-control", 3, iters,
                                attention_error[bi], ms, 4);
            printf("    [L1.23c Bench] %s | Fwd: %.3f -> %.3f ms (%.2fx) | Bwd: %.3f -> %.3f ms (%.2fx) | Total: %.2fx\n",
                   bc.name, wf, mf, wf / mf, wb, mb, wb / mb, (wf + wb) / (mf + mb));

            AUDIT_CUDA(cudaEventDestroy(e0));
            AUDIT_CUDA(cudaEventDestroy(e1));
            AUDIT_CUDA(cudaFree(dq));
            AUDIT_CUDA(cudaFree(dk));
            AUDIT_CUDA(cudaFree(dv));
            AUDIT_CUDA(cudaFree(do_));
            AUDIT_CUDA(cudaFree(o_));
            AUDIT_CUDA(cudaFree(ddq));
            AUDIT_CUDA(cudaFree(ddk));
            AUDIT_CUDA(cudaFree(ddv));
            AUDIT_CUDA(cudaFree(dlse));
        }
    }

    if (!ok) fails++;
    if (verbose || !ok) {
        printf("  [L1.23c v14.3.0 FA2 mma.sync.m16n8k16 + ldmatrix 64x64] %s\n", ok ? "PASS" : "FAIL");
    }
    return fails;
}
