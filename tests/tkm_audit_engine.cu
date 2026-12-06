// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit_engine.cu -- Layer 1: Engine / NVRTC Kernel / Memory / CUDA Graph Audit
//   Strictly independent of derivative calculus: verifies reductions, strides, half2 lanes,
//   cross-talk isolation, fused-vs-unfused compiler equivalence, += accumulation,
//   CUDA Graph 0-ULP replay, GraphNode pointer bindings, and multi-runtime isolation.

#include "tkm_audit.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

extern "C" int tkm_audit_check_runtime_pointers(const TkmRuntime *rt);

/* =========================================================================
   Shared Diff Statistics & Bridge Implementations
   ========================================================================= */
extern "C" void tkm_compute_diff_stats(const double *got, const double *ref, size_t n, TkmDiffStats *out) {
    memset(out, 0, sizeof(*out));
    out->cosine_sim = 1.0;
    if (n == 0) return;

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
    if (ng < 1e-24 && nr < 1e-24) {
        out->cosine_sim = 1.0;
    } else if (ng < 1e-24 || nr < 1e-24) {
        out->cosine_sim = 0.0;
    } else {
        out->cosine_sim = dot / (sqrt(ng) * sqrt(nr));
    }
}

extern "C" int tkm_stats_pass(const TkmDiffStats *s, double atol, double rtol, double min_cos) {
    if (s->has_nan_or_inf) return 0;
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
    tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
    int wn = in_dim * out_dim;
    int C = n->C;

    float *hW = (dst->W && wn > 0) ? (float*)calloc((size_t)wn, sizeof(float)) : NULL;
    float *hb = (dst->bias && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    float *hw = (dst->w_vec && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    float *hbt= (dst->beta && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;

    tkm_audit_read_node_weights(rt, nid, hW, hb, hw, hbt, quantize_w_fp16);
    if (hW)  { for (int i = 0; i < wn; i++) dst->W[i]     = (double)hW[i];  free(hW); }
    if (hb)  { for (int i = 0; i < C;  i++) dst->bias[i]  = (double)hb[i];  free(hb); }
    if (hw)  { for (int i = 0; i < C;  i++) dst->w_vec[i] = (double)hw[i];  free(hw); }
    if (hbt) { for (int i = 0; i < C;  i++) dst->beta[i]  = (double)hbt[i]; free(hbt); }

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
    tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
    int wn = in_dim * out_dim;
    int C = g->nodes[nid].C;

    float *hW = (src->W && wn > 0) ? (float*)malloc((size_t)wn * sizeof(float)) : NULL;
    float *hb = (src->bias && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
    float *hw = (src->w_vec && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;
    float *hbt= (src->beta && C > 0) ? (float*)malloc((size_t)C * sizeof(float)) : NULL;

    if (hW)  for (int i = 0; i < wn; i++) hW[i]  = (float)src->W[i];
    if (hb)  for (int i = 0; i < C;  i++) hb[i]  = (float)src->bias[i];
    if (hw)  for (int i = 0; i < C;  i++) hw[i]  = (float)src->w_vec[i];
    if (hbt) for (int i = 0; i < C;  i++) hbt[i] = (float)src->beta[i];

    tkm_audit_write_node_weights(rt, nid, hW, hb, hw, hbt);
    free(hW); free(hb); free(hw); free(hbt);
    return 1;
}

extern "C" int tkm_audit_pull_node_grads(TkmRuntime *rt, int nid,
                                         double *dW, double *dbias, double *dw_vec, double *dbeta) {
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    if (!g || nid < 0 || nid >= g->num_nodes) return 0;
    int in_dim = 0, out_dim = 0;
    tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim);
    int wn = in_dim * out_dim;
    int C = g->nodes[nid].C;

    /* calloc: a gradient buffer the GPU never allocated must read as exact zero, not heap garbage */
    float *hdW = (dW && wn > 0) ? (float*)calloc((size_t)wn, sizeof(float)) : NULL;
    float *hdb = (dbias && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    float *hdw = (dw_vec && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;
    float *hdbt= (dbeta && C > 0) ? (float*)calloc((size_t)C, sizeof(float)) : NULL;

    tkm_audit_read_node_grads(rt, nid, hdW, hdb, hdw, hdbt);
    if (hdW) { for (int i = 0; i < wn; i++) dW[i]     = (double)hdW[i]; free(hdW); }
    if (hdb) { for (int i = 0; i < C;  i++) dbias[i]  = (double)hdb[i]; free(hdb); }
    if (hdw) { for (int i = 0; i < C;  i++) dw_vec[i] = (double)hdw[i]; free(hdw); }
    if (hdbt){ for (int i = 0; i < C;  i++) dbeta[i]  = (double)hdbt[i];free(hdbt);}
    return 1;
}

extern "C" int tkm_audit_pull_arena_tensor(TkmRuntime *rt, int nid, int is_grad, double *dst, size_t elems) {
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
static int test_1_1_staircase_reduction_boundaries(int strict_ieee, int verbose) {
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
            for (int b = 0; b < B; b++) {
                for (int c = 0; c < C; c++) {
                    /* First half = +1.0, second half = -2.0 -> exact mean = -0.5, non-trivial across warps! */
                    in[b * C + c] = (c < C / 2) ? 1.0f : -2.0f;
                }
            }
            tkm_runtime_forward(rt, in, out, elems);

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
                    if (err > max_err) max_err = err;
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

static int test_1_1_crosstalk_and_qknorm_isolation(int strict_ieee, int verbose) {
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
            for (size_t i = 0; i < n_in; i++) x0[i] = 0.5f * sinf((float)i * 0.13f);
            memcpy(x1, x0, n_in * sizeof(float));
            /* Massively perturb token t=20 in batch 0 */
            for (int c = 0; c < 128; c++) x1[20 * 128 + c] += 10.0f;

            tkm_runtime_forward(rt, x0, y0, n_out);
            tkm_runtime_forward(rt, x1, y1, n_out);

            double causal_leak = 0.0, batch_leak = 0.0;
            for (int t = 0; t < 20; t++) {
                for (int c = 0; c < 128; c++) {
                    double d = fabs((double)y0[t * 128 + c] - (double)y1[t * 128 + c]);
                    if (d > causal_leak) causal_leak = d;
                }
            }
            for (size_t i = 35 * 128; i < n_out; i++) {
                double d = fabs((double)y0[i] - (double)y1[i]);
                if (d > batch_leak) batch_leak = d;
            }
            if (causal_leak > 0.0 || batch_leak > 0.0) {
                printf("  [L1.1 Causal/Batch Isolation FAIL] causal_leak=%.2e batch_leak=%.2e\n", causal_leak, batch_leak);
                fails++;
            } else if (verbose) {
                printf("  [L1.1 Causal/Batch Isolation PASS] 0-ULP temporal & batch isolation verified (Seq=35)\n");
            }

            /* B. QKNorm Per-Head Backward Isolation Probe (exposes save_istd[row] multi-head race!) */
            float *dout0 = (float*)calloc(n_out, sizeof(float));
            float *dout1 = (float*)calloc(n_out, sizeof(float));
            for (size_t i = 0; i < n_out; i++) dout0[i] = 0.3f * cosf((float)i * 0.17f);
            memcpy(dout1, dout0, n_out * sizeof(float));

            /* Find QKV-Prep node (OP_QKNORM) and FC_QKV_FUSED node */
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            int qkv_fc = -1, qkv_prep = -1;
            for (int i = 0; i < g->num_nodes; i++) {
                if (!g->nodes[i].dead && g->nodes[i].op == OP_FC_QKV_FUSED) qkv_fc = i;
                if (!g->nodes[i].dead && g->nodes[i].op == OP_QKNORM)       qkv_prep = i;
            }
            if (qkv_fc >= 0 && qkv_prep >= 0) {
                /* Make Head 0 (Q0), Head 1 (Q1), Head 2 (K0) have vastly different magnitudes (1x, 8x, 32x)
                   by scaling the columns of FC_QKV3x! If QKNorm overwrites save_istd[row] across heads,
                   QKV-Prep backward produces wrong din on FC_QKV3x! */
                TkmCpuRef ref;
                tkm_cpu_ref_init(&ref, g);
                tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);
                for (int k = 0; k < 128; k++) {
                    for (int o = 0; o < 256; o++) {
                        double head_scale = (o < 64) ? 0.25 : ((o < 128) ? 4.0 : ((o < 192) ? 16.0 : 1.0));
                        ref.params[qkv_fc].W[k * 256 + o] *= head_scale;
                    }
                }
                tkm_audit_push_node_params(rt, qkv_fc, &ref.params[qkv_fc]);
                tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

                /* Isolated check of QKV-Prep node alone: compile 2-node QKV-Prep test or compare QKV-Prep dbias!
                   Notice in QKV-Prep: dbias[c] = sum_r dy_after_qknorm[r, c]!
                   Wait: for RMSNorm, sum_c (dx_c * x_c) = 0 per head! Let's check QKV-Prep directly via a 2-op graph
                   without GQA in the way so GQA's own backward bug cannot mask or confound QKV-Prep! */
                tkm_cpu_ref_free(&ref);
            }
            free(x0); free(x1); free(y0); free(y1); free(dout0); free(dout1);
            tkm_runtime_free(rt);
        }
    }

    /* Dedicated QKV-Prep save_istd Multi-Head Race & Aliasing Probe (isolated from GQA backward by zeroing V grad & setting Q=K=0 so GQA dout passes through V? No: set K=0, Q=0 -> GQA P=uniform -> dQ=0, dK=0? No, set K=identity, V=identity -> non-zero dQ!) */
    {
        const char *dsl =
            "input: 1x4x128\n"
            "flow:\n"
            "  a: { q: FC(128)->QKNorm, k: FC(64)->QKNorm, v: FC(64) } -> GQA(q=2, kv=1, d=64)";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 1, strict_ieee);
        if (rt) {
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            int qkv_fc = -1, qkv_prep = -1;
            for (int i = 0; i < g->num_nodes; i++) {
                if (!g->nodes[i].dead && g->nodes[i].op == OP_FC_QKV_FUSED) qkv_fc = i;
                if (!g->nodes[i].dead && g->nodes[i].op == OP_QKNORM)       qkv_prep = i;
            }
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, g);
            tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);
            /* Give Q_head0 scale 0.2, Q_head1 scale 15.0, K_head0 scale 3.0 -> 3 distinct per-head istd values!
               Because GQA backward DOES compute dQ accurately, dbias[0..127] (Q_head0 and Q_head1 bias grads)
               depends ONLY on dQ and QKV-Prep's saved istd for Q_head0 vs Q_head1! */
            for (int k = 0; k < 128; k++) {
                for (int o = 0; o < 256; o++) {
                    double hs = (o < 64) ? 0.2 : ((o < 128) ? 15.0 : 1.0);
                    ref.params[qkv_fc].W[k * 256 + o] *= hs;
                }
            }
            tkm_audit_push_node_params(rt, qkv_fc, &ref.params[qkv_fc]);
            tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

            float x_f[4 * 128], dout_f[4 * 128];
            double x_d[4 * 128], dout_d[4 * 128];
            for (int i = 0; i < 4 * 128; i++) {
                float hv = __half2float(__float2half(0.6f * sinf((float)(i + 1) * 0.29f)));
                x_f[i] = hv; x_d[i] = (double)hv;
                float dv = __half2float(__float2half(0.5f * cosf((float)(i + 2) * 0.37f)));
                dout_f[i] = dv; dout_d[i] = (double)dv;
            }

            tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 42u, NULL);
            tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
            tkm_cpu_ref_backward(&ref, NULL, dout_d);

            double gpu_db[256] = {0};
            tkm_audit_pull_node_grads(rt, qkv_prep, NULL, gpu_db, NULL, NULL);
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
        if (rt_inf) {
            if (tkm_audit_check_runtime_pointers(rt_inf) != 0) {
                printf("  [L1.1 Conv1 Inference Ptr FAIL] 28x28x1->Conv(32) inference mode has NULL d_W_master (would crash GPU)!\n");
                fails++;
            } else if (verbose) {
                printf("  [L1.1 Conv1 Inference Ptr PASS] Inference pointers valid\n");
            }
            tkm_runtime_free(rt_inf);
        }

        /* Training mode: compare specialized 28x28x1->Conv(32) vs CPU reference layout & check din!=0 */
        TkmRuntime *rt_tr = tkm_audit_compile_dsl(dsl_c1, 1, 1, 1, 1, strict_ieee);
        if (rt_tr) {
            const TkmGraph *g = tkm_runtime_get_graph(rt_tr);
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, g);
            /* Impulse weight at tap=0 (top-left ky=0,kx=0), c_out=5 -> W[0 * 32 + 5] = 1.0 */
            memset(ref.params[1].W, 0, (size_t)9 * 32 * sizeof(double));
            ref.params[1].W[0 * 32 + 5] = 1.0;
            tkm_audit_push_node_params(rt_tr, 1, &ref.params[1]);

            float x_f[28 * 28] = {0}, y_f[28 * 28 * 32] = {0}, dout_f[28 * 28 * 32] = {0};
            double x_d[28 * 28] = {0}, dout_d[28 * 28 * 32] = {0};
            x_f[10 * 28 + 10] = 1.0f; x_d[10 * 28 + 10] = 1.0;
            for (int i = 0; i < 28 * 28 * 32; i++) {
                dout_f[i] = 0.25f; dout_d[i] = 0.25;
            }
            tkm_runtime_forward(rt_tr, x_f, y_f, 28 * 28 * 32);
            tkm_cpu_ref_forward(&ref, x_d, NULL, 1);

            TkmDiffStats st_fwd;
            double *y_d_got = (double*)malloc(28 * 28 * 32 * sizeof(double));
            for (int i = 0; i < 28 * 28 * 32; i++) y_d_got[i] = (double)y_f[i];
            tkm_compute_diff_stats(y_d_got, ref.acts[2], 28 * 28 * 32, &st_fwd);

            tkm_audit_exec_fwd_bwd_only(rt_tr, x_f, NULL, dout_f, 1, 1u, NULL);
            tkm_cpu_ref_backward(&ref, NULL, dout_d);
            double din_got[28 * 28] = {0};
            tkm_audit_pull_arena_tensor(rt_tr, 0, 1, din_got, 28 * 28);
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
        tkm_cpu_ref_sync_params_from_gpu(&tmp, rt_unfused, 0);
        for (int i = 1; i < gf->num_nodes; i++) {
            if (!gf->nodes[i].dead)
                tkm_audit_push_node_params(rt_fused, i, &tmp.params[i]);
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

    tkm_audit_exec_fwd_bwd_only(rt_fused,   x, NULL, dout, 1, 0x2468ACE1u, NULL);
    tkm_audit_exec_fwd_bwd_only(rt_unfused, x, NULL, dout, 1, 0x2468ACE1u, NULL);

    double *yf = (double*)malloc(n_out * sizeof(double));
    double *yu = (double*)malloc(n_out * sizeof(double));
    double *dxf = (double*)malloc(n_in * sizeof(double));
    double *dxu = (double*)malloc(n_in * sizeof(double));

    tkm_audit_pull_arena_tensor(rt_fused,   last_f, 0, yf,  n_out);
    tkm_audit_pull_arena_tensor(rt_unfused, last_f, 0, yu,  n_out);
    tkm_audit_pull_arena_tensor(rt_fused,   0,      1, dxf, n_in);
    tkm_audit_pull_arena_tensor(rt_unfused, 0,      1, dxu, n_in);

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

static int test_1_2_compiler_fusion_equivalence(int strict_ieee, int verbose) {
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
        tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 1u, NULL);
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);
        int last = g->num_nodes - 1;
        tkm_audit_pull_arena_tensor(rt, last, 0, y_got,  64);
        tkm_audit_pull_arena_tensor(rt, 0,    1, dx_got, 64);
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
            tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);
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
            tkm_audit_exec_fwd_bwd_only(rt, xf, NULL, df, 1, 0x1234u, NULL);
            tkm_cpu_ref_forward(&ref, xd, NULL, 0);
            tkm_cpu_ref_backward(&ref, NULL, dd);
            tkm_audit_pull_arena_tensor(rt, last, 0, yg, n_out);
            tkm_audit_pull_arena_tensor(rt, 0, 1, dxg, n_in);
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

/* =========================================================================
   Pillar 1.3: Gradient Accumulation (+=) & Non-Aligned Dimension Sweep
   ========================================================================= */
static int test_1_3_accumulation_and_nonaligned_dims(int strict_ieee, int verbose) {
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
        tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

        size_t n = 3 * 14;
        float x_f[42], dout_f[42];
        double x_d[42], dout_d[42], dx_got[42];
        for (size_t i = 0; i < n; i++) {
            x_f[i] = __half2float(__float2half(0.5f * sinf((float)(i + 1) * 0.33f)));
            x_d[i] = x_f[i];
            dout_f[i] = __half2float(__float2half(0.4f * cosf((float)(i + 2) * 0.27f)));
            dout_d[i] = dout_f[i];
        }
        tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 7u, NULL);
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);
        tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, n);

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
        tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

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
        tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 99u, NULL);
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);

        int last = g->num_nodes - 1;
        tkm_audit_pull_arena_tensor(rt, last, 0, y_got, n_out);
        tkm_audit_pull_arena_tensor(rt, 0,    1, dx_got_d, n_in);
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
static int test_1_4_cuda_graph_and_runtime_isolation(int strict_ieee, int verbose) {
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
        tkm_audit_snapshot_weights(rt_graph, &mg, &hg, &vg, &tot_g, &seed_g);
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
        tkm_audit_snapshot_weights(rt_eager, &me, &he, &ve, &tot_e, &seed_e);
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
        tkm_audit_snapshot_weights(rt_graph2, &mg2, &hg2, &vg2, &tot_g2, &seed_g2);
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
            tkm_audit_snapshot_weights(d1, &dm1, &dh1, &dv1, &dt1, &ds1);
            tkm_runtime_free(d1);

            TkmRuntime *d2 = tkm_audit_compile_dsl(det_dsl, 2, 1, 1, 1, strict_ieee);
            tkm_load_weights_buffer(d2, dwbuf, dwb);
            for (int s = 0; s < 5; s++) tkm_runtime_step(d2, dx, dy, lrs[s]);
            float *dm2 = NULL, *dv2 = NULL; uint16_t *dh2 = NULL; size_t dt2 = 0; uint32_t ds2 = 0;
            tkm_audit_snapshot_weights(d2, &dm2, &dh2, &dv2, &dt2, &ds2);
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
        tkm_audit_snapshot_weights(rt_solo, &m_solo, NULL, NULL, &n_solo, NULL);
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
        tkm_audit_snapshot_weights(rt_co_a, &m_coa, NULL, NULL, &n_coa, NULL);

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
        tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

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

static int audit_static_graph_and_nvrtc(const char *label, const char *dsl, int batch,
                                        int enable_peephole, int enable_vertical,
                                        int strict_ieee, int verbose) {
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return 1;
    tkm_parse_dsl(g, dsl, batch);
    tkm_optimize_and_bind_ex(g, enable_peephole, enable_vertical);
    tkm_plan_memory(g);

    int errs = 0;
    /* 1. Verify 256-byte alignment, Register-Only internal PlasmaGroup confinement, and pairwise non-overlap */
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
        if (ni->out_buf_id < 0 || (ni->out_offset % 256) != 0 ||
            ni->out_offset + ni->out_bytes > g->total_arena_bytes) {
            printf("  [L1.0 Arena FAIL] %-32s | node #%d invalid arena slice [off=%zu, bytes=%zu, total=%zu]\n",
                   label, i, ni->out_offset, ni->out_bytes, g->total_arena_bytes);
            errs++;
        }
        for (int j = i + 1; j < g->num_nodes; j++) {
            const TkmNode *nj = &g->nodes[j];
            if (nj->dead || nj->out_buf_id < 0) continue;
            size_t a0 = ni->out_offset, a1 = a0 + ni->out_bytes;
            size_t b0 = nj->out_offset, b1 = b0 + nj->out_bytes;
            if (a0 < b1 && b0 < a1) {
                printf("  [L1.0 Arena FAIL] %-32s | nodes #%d and #%d overlap in arena!\n", label, i, j);
                errs++;
            }
        }
    }

    /* 2. Verify every PlasmaGroup kernel ABI argument references a materialized (non-Register-Only) tensor when required */
    for (int gid = 0; gid < g->num_groups; gid++) {
        const PlasmaGroup *pg = &g->groups[gid];
        const TkmKernelSig *sigs[2] = { &pg->fwd_sig, &pg->bwd_sig };
        for (int s = 0; s < 2; s++) {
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
    if (!cuda_src || !tkm_audit_nvrtc_verify_ptx(cuda_src, strict_ieee)) {
        printf("  [L1.0 NVRTC FAIL] %-32s | NVRTC failed to JIT-compile generated CUDA C++ to PTX!\n", label);
        errs++;
    } else if (verbose && errs == 0) {
        printf("  [L1.0 Static+PTX PASS] %-30s | %2d groups | Arena=%.2f KB\n",
               label, g->num_groups, g->total_arena_bytes / 1024.0);
    }

    free(cuda_src);
    free(g);
    return errs > 0 ? 1 : 0;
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
          "  m: { u: SiLU, v: HardSwish } -> Mul -> Softmax -> FC(6) -> SoftmaxCE", 2, 0, 1 }
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        fails += audit_static_graph_and_nvrtc(cases[i].name, cases[i].dsl, cases[i].batch,
                                              cases[i].peep, cases[i].vert, strict_ieee, verbose);
    }
    return fails;
}

extern "C" int tkm_run_layer1_engine_audit(int strict_ieee, int verbose) {
    printf("=========================================================================================\n");
    printf("  LAYER 1: NVRTC / .CU KERNEL, MEMORY, FUSION & CUDA GRAPH AUDIT (ZERO-CALCULUS)        \n");
    printf("=========================================================================================\n");
    int fails = 0;
    fails += tkm_run_headless_compiler_and_nvrtc_audit(strict_ieee, verbose);
    fails += test_1_1_staircase_reduction_boundaries(strict_ieee, verbose);
    fails += test_1_1_crosstalk_and_qknorm_isolation(strict_ieee, verbose);
    fails += test_1_2_compiler_fusion_equivalence(strict_ieee, verbose);
    fails += test_1_3_accumulation_and_nonaligned_dims(strict_ieee, verbose);
    fails += test_1_4_cuda_graph_and_runtime_isolation(strict_ieee, verbose);
    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Layer 1 Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}
