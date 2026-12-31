// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit_math.c -- Layer 2: Multi-Tier Mathematical, Analytical Ground-Truth,
//   Algebraic Invariant, Directional Derivative, and Pathological Boundary Stress Suite

#include "tkm_audit.h"
#include "tkm_tokenizer.h"
#include "../examples/hf_vlm_common.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

static float round_to_fp16_as_f32(float f) {
    /* Exact IEEE-754 binary16 round-to-nearest-even in pure C for host input alignment */
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    uint16_t h;
    if (exp <= 0) {
        if (exp < -10) h = (uint16_t)sign;
        else {
            mant |= 0x00800000u;
            uint32_t shift = (uint32_t)(14 - exp);
            uint32_t half_bit = 1u << (shift - 1);
            uint32_t rem = mant & ((1u << shift) - 1u);
            uint32_t m16 = mant >> shift;
            if (rem > half_bit || (rem == half_bit && (m16 & 1u))) m16++;
            h = (uint16_t)(sign | m16);
        }
    } else if (exp >= 31) {
        h = (uint16_t)(sign | 0x7C00u);
    } else {
        uint32_t rem = mant & 0x1FFFu;
        uint32_t m16 = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (m16 & 1u))) {
            m16++;
            if (m16 == 0x400u) { m16 = 0; exp++; }
        }
        h = (uint16_t)(sign | ((uint32_t)exp << 10) | m16);
    }
    /* Convert back to float32 */
    uint32_t hs = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t he = (h >> 10) & 0x1Fu;
    uint32_t hm = h & 0x03FFu;
    if (he == 0) {
        if (hm == 0) v.u = hs;
        else {
            int e = -14;
            while ((hm & 0x0400u) == 0) { hm <<= 1; e--; }
            hm &= 0x03FFu;
            v.u = hs | ((uint32_t)(e + 127) << 23) | (hm << 13);
        }
    } else if (he == 31) {
        v.u = hs | 0x7F800000u | (hm << 13);
    } else {
        v.u = hs | ((he - 15 + 127) << 23) | (hm << 13);
    }
    return v.f;
}

/* =========================================================================
   Level 2.1: GPU vs Verified CPU FP64 Reference (All Ops & All Parameters)
   ========================================================================= */
static int verify_dsl_against_cpu_ref(const char *label, const char *dsl, int batch,
                                      double atol, double rtol, double min_cos,
                                      int strict_ieee, int verbose) {
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, batch, 1, 1, 1, strict_ieee);
    if (!rt) {
        printf("  [L2.1 GPU-vs-FP64 FAIL] %-32s | Could not compile/ignite runtime!\n", label);
        return 1;
    }
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    TkmCpuRef ref;
    tkm_cpu_ref_init(&ref, g);

    /* Perturb bias/beta slightly away from 0 so w_vec/bias/beta paths are all exercised */
    for (int nid = 1; nid < g->num_nodes; nid++) {
        if (g->nodes[nid].dead && g->nodes[nid].plasma_grp < 0) continue;
        TkmCpuNodeParams *p = &ref.params[nid];
        int C = g->nodes[nid].C;
        int bn = p->bias_elems > 0 ? p->bias_elems : C;
        /* First sync initialized weights from GPU (catches LayerScale/xATLU init bugs separately below) */
        TKM_AUDIT_REQUIRE(tkm_audit_pull_node_params(rt, nid, p, 0));
        if (p->bias)  for (int c = 0; c < bn; c++) p->bias[c] = 0.1f * sin((double)(c + 1) * 0.43);
        if (p->w_vec) for (int c = 0; c < C; c++) p->w_vec[c] = 0.7f + 0.3f * cos((double)(c + 2) * 0.31);
        if (p->beta)  for (int c = 0; c < C; c++) p->beta[c]  = -0.05f * cos((double)(c + 3) * 0.29);
        TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, nid, p));
    }
    /* Sync exact quantized FP16 weights back for fair mixed-precision comparison */
    TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

    size_t n_in = (size_t)batch * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    int last_id = g->num_nodes - 1; while (last_id > 0 && g->nodes[last_id].dead) last_id--;
    int is_loss = (g->nodes[last_id].op == OP_SOFTMAX_CE ||
                   g->nodes[last_id].op == OP_SOFTMAX_FOCAL ||
                   g->nodes[last_id].op == OP_SOFTMAX_MSE);
    size_t n_out = (size_t)batch * g->nodes[last_id].H * g->nodes[last_id].W * g->nodes[last_id].C;

    float *x_f = (float*)malloc(n_in * sizeof(float));
    double *x_d = (double*)malloc(n_in * sizeof(double));
    float *dout_f = is_loss ? NULL : (float*)malloc(n_out * sizeof(float));
    double *dout_d = is_loss ? NULL : (double*)malloc(n_out * sizeof(double));
    size_t lbl_cnt = (size_t)batch * g->nodes[0].H * g->nodes[0].W;
    if (lbl_cnt < (size_t)batch) lbl_cnt = (size_t)batch;
    uint8_t *labels = (uint8_t*)malloc(lbl_cnt);
    TKM_AUDIT_REQUIRE(x_f && x_d && labels && (is_loss || (dout_f && dout_d)));
    int n_cls = is_loss ? g->nodes[g->nodes[last_id].in0].C : 4;
    for (size_t r = 0; r < lbl_cnt; r++) labels[r] = (uint8_t)((r * 3 + 1) % (n_cls > 0 ? n_cls : 2));

    for (size_t i = 0; i < n_in; i++) {
        float v = 0.75f * sinf((float)(i + 1) * 0.37f) + 0.35f * cosf((float)(i + 2) * 0.21f);
        if (fabsf(v) < 0.12f) v = (v >= 0.0f) ? 0.2f : -0.2f;
        if (fabsf(fabsf(v) - 3.0f) < 0.12f) v += 0.25f;
        v = round_to_fp16_as_f32(v);
        x_f[i] = v; x_d[i] = (double)v;
    }
    if (!is_loss) {
        for (size_t i = 0; i < n_out; i++) {
            float v = round_to_fp16_as_f32(0.6f * cosf((float)(i + 3) * 0.29f) - 0.25f * sinf((float)(i + 1) * 0.17f));
            dout_f[i] = v; dout_d[i] = (double)v;
        }
    }

    float gpu_loss = 0.0f;
    TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, labels, dout_f, 1, 0x13579BDFu, &gpu_loss));

    /* Pull any Dropout masks generated during GPU forward so CPU ref matches exact Bernoulli realization */
    TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

    double ref_loss = tkm_cpu_ref_forward(&ref, x_d, labels, 0);
    tkm_cpu_ref_backward(&ref, labels, dout_d);

    int fail = 0;
    if (is_loss) {
        double lerr = fabs((double)gpu_loss - ref_loss);
        if (!tkm_audit_close(gpu_loss, ref_loss, atol)) {
            tkm_audit_problem("%s loss expected=%.17g actual=%.17g", label, ref_loss, (double)gpu_loss);
            printf("  [L2.1 Loss FAIL] %-32s | GPU loss=%.6f vs FP64 ref=%.6f (err=%.2e)\n",
                   label, gpu_loss, ref_loss, lerr);
            fail = 1;
        }
    } else {
        double *y_got = (double*)malloc(n_out * sizeof(double));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last_id, 0, y_got, n_out));
        TkmDiffStats sf;
        tkm_compute_diff_stats(y_got, ref.acts[last_id], n_out, &sf);
        if (!tkm_stats_pass(&sf, atol, rtol, min_cos)) {
            tkm_audit_mismatch(label, "output", &sf);
            printf("  [L2.1 Fwd FAIL]  %-32s | MaxAbs=%.4f Rel=%.4f Cos=%.5f (got=%.4f ref=%.4f at %zu)\n",
                   label, sf.max_abs_err, sf.max_rel_err, sf.cosine_sim, sf.worst_got, sf.worst_ref, sf.worst_idx);
            fail = 1;
        }
        free(y_got);
    }

    /* Check input gradient dx */
    double *dx_got = (double*)malloc(n_in * sizeof(double));
    TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, n_in));
    TkmDiffStats sdx;
    tkm_compute_diff_stats(dx_got, ref.grads[0], n_in, &sdx);
    if (!tkm_stats_pass(&sdx, atol * 1.5, rtol * 1.5, min_cos)) {
        tkm_audit_mismatch(label, "dX", &sdx);
        printf("  [L2.1 dX FAIL]   %-32s | MaxAbs=%.4f Rel=%.4f Cos=%.5f (got=%.4f ref=%.4f at %zu)\n",
               label, sdx.max_abs_err, sdx.max_rel_err, sdx.cosine_sim, sdx.worst_got, sdx.worst_ref, sdx.worst_idx);
        fail = 1;
    }
    free(dx_got);

    /* Check ALL parameter gradients (dW, dbias, dw_vec, dbeta) across ALL live & twin-chain nodes! */
    for (int nid = 1; nid < g->num_nodes; nid++) {
        const TkmCpuNodeParams *rp = &ref.params[nid];
        int C = g->nodes[nid].C;
        int bn = rp->bias_elems > 0 ? rp->bias_elems : C;
        size_t wn = (size_t)rp->in_dim * rp->out_dim;
        double *gdW  = (rp->dW && wn > 0) ? (double*)calloc(wn, sizeof(double)) : NULL;
        double *gdb  = (rp->dbias && bn > 0) ? (double*)calloc((size_t)bn, sizeof(double)) : NULL;
        double *gdw  = (rp->dw_vec && C > 0) ? (double*)calloc((size_t)C, sizeof(double)) : NULL;
        double *gdbt = (rp->dbeta && C > 0) ? (double*)calloc((size_t)C, sizeof(double)) : NULL;
        TKM_AUDIT_REQUIRE((!rp->dW || !wn || gdW) && (!rp->dbias || bn <= 0 || gdb) &&
                          (!rp->dw_vec || C <= 0 || gdw) && (!rp->dbeta || C <= 0 || gdbt));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, nid, gdW, gdb, gdw, gdbt));

        struct { const char *pname; const double *got; const double *exp; size_t len; } pchecks[4] = {
            { "dW",     gdW,  rp->dW,     wn },
            { "dbias",  gdb,  rp->dbias,  (size_t)bn },
            { "dw_vec", gdw,  rp->dw_vec, (size_t)C },
            { "dbeta",  gdbt, rp->dbeta,  (size_t)C }
        };
        for (int k = 0; k < 4; k++) {
            /* Skip V-section of QKV-Prep dw_vec (only first q_c+k_c channels are QK-normed) */
            size_t len = pchecks[k].len;
            if (k == 2 && g->nodes[nid].op == OP_QKNORM && g->nodes[nid].q_c > 0)
                len = (size_t)(g->nodes[nid].q_c + g->nodes[nid].k_c);
            if (!pchecks[k].got || !pchecks[k].exp || len == 0) continue;
            /* Check if node is dead and NOT part of a twin chain */
            if (g->nodes[nid].dead) {
                double ref_norm = 0.0;
                for (size_t j = 0; j < len; j++) ref_norm += fabs(pchecks[k].exp[j]);
                if (ref_norm == 0.0) continue;
            }
            TkmDiffStats sp;
            tkm_compute_diff_stats(pchecks[k].got, pchecks[k].exp, len, &sp);
            if (!tkm_stats_pass(&sp, atol * 2.0, rtol * 2.0, min_cos)) {
                tkm_audit_mismatch(label, pchecks[k].pname, &sp);
                printf("  [L2.1 %s FAIL] %-32s (node #%d %s) | MaxAbs=%.4f Rel=%.4f Cos=%.5f (got=%.4f ref=%.4f at %zu)\n",
                       pchecks[k].pname, label, nid, g->nodes[nid].tag,
                       sp.max_abs_err, sp.max_rel_err, sp.cosine_sim, sp.worst_got, sp.worst_ref, sp.worst_idx);
                fail = 1;
            }
        }
        free(gdW); free(gdb); free(gdw); free(gdbt);
    }

    if (!fail && verbose) {
        printf("  [L2.1 GPU-vs-FP64 PASS] %-32s | dX MaxAbs=%.2e Cos=%.6f\n",
               label, sdx.max_abs_err, sdx.cosine_sim);
    }

    free(x_f); free(x_d); free(dout_f); free(dout_d); free(labels);
    tkm_cpu_ref_free(&ref);
    tkm_runtime_free(rt);
    return fail;
}

static int test_2_1_gpu_vs_cpu_fp64_suite(int strict_ieee, int verbose) {
    int fails = 0;

    /* Step 1: Self-verify CPU FP64 Reference against 4th-order Richardson FD (< 1e-9)! */
    printf("  --- [Stage A] Self-Verifying CPU FP64 Reference Engine via 4th-Order FD ---\n");
    int stage_a_fails = tkm_cpu_ref_self_verify_fd64(verbose);
    if (stage_a_fails > 0) {
        printf("  [Stage A CRITICAL] %d CPU reference formulas failed 4th-order FD check!\n", stage_a_fails);
        return stage_a_fails;
    }
    printf("  [Stage A PASS] Sampled CPU reference checks passed.\n\n");

    /* Step 2: Parameter Initialization Contract Check (LayerScale & xATLU fval init!) */
    {
        TkmRuntime *rt_ls = tkm_audit_compile_dsl("input: 1x1x16\nflow:\n  x: LayerScale(1e-3)", 1, 1, 1, 1, strict_ieee);
        float w_ls[16] = {0};
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt_ls, 1, NULL, NULL, w_ls, NULL, 0));
        if (!tkm_audit_close(w_ls[0], 1e-3f, 1e-6f)) {
            printf("  [L2.1 Init Spec FAIL] LayerScale(1e-3) initialized w_vec[0]=%.4f instead of 0.0010!\n", w_ls[0]);
            fails++;
        }
        tkm_runtime_free(rt_ls);

        TkmRuntime *rt_xa = tkm_audit_compile_dsl("input: 1x1x16\nflow:\n  x: xATLU(0.35)", 1, 1, 1, 1, strict_ieee);
        float w_xa[16] = {0};
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt_xa, 1, NULL, NULL, w_xa, NULL, 0));
        if (!tkm_audit_close(w_xa[0], 0.35f, 1e-6f)) {
            printf("  [L2.1 Init Spec FAIL] xATLU(0.35) initialized w_vec[0]=%.4f instead of 0.3500!\n", w_xa[0]);
            fails++;
        }
        tkm_runtime_free(rt_xa);
    }

    /* Step 3: Every Fluid & Norm Operator at C=128 (multi-warp!) against Verified CPU FP64 */
    printf("  --- [Stage B] Comparing GPU Kernels vs Verified CPU FP64 Ground Truth ---\n");
    for (int sid = 0; sid < tkm_get_spec_count(); sid++) {
        const TkmOpSpec *spec = tkm_find_spec_by_index(sid);
        if (!spec || (spec->cat != CAT_FLUID && spec->cat != CAT_NORM)) continue;
        if (spec->op == OP_ADD || spec->op == OP_MUL) continue;

        char dsl[256], label[64];
        if (!strcmp(spec->dsl_name, "Scale")) {
            snprintf(dsl, sizeof(dsl), "input: 1x1x128\nflow:\n  x: Scale(1.75)");
        } else if (!strcmp(spec->dsl_name, "RoPE")) {
            snprintf(dsl, sizeof(dsl), "input: 1x4x128\nflow:\n  x: RoPE(theta=500000, scale=8, low_freq_factor=1, high_freq_factor=4, original_context_length=8192)");
        } else if (!strcmp(spec->dsl_name, "QKNorm")) {
            snprintf(dsl, sizeof(dsl), "input: 1x4x128\nflow:\n  x: QKNorm");
        } else {
            snprintf(dsl, sizeof(dsl), "input: 1x1x128\nflow:\n  x: %s", spec->dsl_name);
        }
        snprintf(label, sizeof(label), "Op[C=128]: %s", spec->dsl_name);
        fails += verify_dsl_against_cpu_ref(label, dsl, 3, 5e-3, 1.5e-2, 0.999, strict_ieee, verbose);
    }

    /* Step 4: Anchors, Spatial, Twin-GLU, 3-Way GQA (d=64 & d=128, causal & non-causal), Losses */
    const struct { const char *name; const char *dsl; int b; double atol; double rtol; } arch_cases[] = {
        { "Anchor: FC(256) + Bias",         "input: 1x3x96\nflow:\n  f: FC(256)", 2, 1e-2, 2e-2 },
        { "Anchor: Conv Direct 28x28x1->32","input: 28x28x1\nflow:\n  c: Conv(c=32, k=3, s=1, p=1)", 2, 1e-2, 2e-2 },
        { "Anchor: Conv Im2Col 12x12x4->16","input: 12x12x4\nflow:\n  c: Conv(c=16, k=3, s=1, p=1)", 2, 1e-2, 2e-2 },
        { "Anchor: Conv k=5,s=2,p=2",       "input: 12x12x4\nflow:\n  c: Conv(c=16, k=5, s=2, p=2)", 2, 1e-2, 2e-2 },
        { "Spatial: MixPool(2, 0.85)",      "input: 8x8x16\nflow:\n  p: MixPool(2, ratio=0.85)", 2, 5e-3, 1.5e-2 },
        { "Spatial: AvgPool(2)",            "input: 8x8x16\nflow:\n  p: AvgPool(2)", 2, 5e-3, 1.5e-2 },
        { "Fused: Twin-FC SwiGLU+DyT",      "input: 1x4x64\nflow:\n  m: { g: FC(128)->SiLU->LayerScale(0.5), u: FC(128)->DyT(0.6) } -> Mul", 2, 1.5e-2, 2.5e-2 },
        { "GQA(q=4,kv=2,d=64) NonCausal",   "input: 1x19x128\nflow:\n  a: { q: FC(256)->QKNorm->RoPE, k: FC(128)->QKNorm->RoPE, v: FC(128) } -> GQA(q=4, kv=2, d=64)", 2, 2e-2, 3e-2 },
        { "GQA(q=4,kv=1,d=64) Causal",      "input: 1x35x128\nflow:\n  a: { q: FC(256)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=4, kv=1, d=64, causal=true)", 2, 2e-2, 3e-2 },
        { "GQA(q=2,kv=1,d=128) LLaMA3-RoPE","input: 1x20x128\nflow:\n  a: { q: FC(256)->RoPE(theta=500000,scale=8), k: FC(128)->RoPE(theta=500000,scale=8), v: FC(128) } -> GQA(q=2, kv=1, d=128, causal=true)", 2, 2e-2, 3e-2 },
        { "Chain: LN->GQA->RMSNorm->FC",    "input: 1x8x64\nflow:\n  a: LN -> { q: FC(64)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n  b: RMSNorm -> FC(32)", 2, 2e-2, 3e-2 },
        { "Chain: GQA->Norm->Act->CE",      "input: 1x8x64\nflow:\n  a: LN -> { q: FC(64)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n  b: RMSNorm -> L2Norm -> SiLU -> Mish -> GELU -> FC(6) -> SoftmaxCE", 2, 2e-2, 3e-2 },
        { "Prob: Standalone Softmax",       "input: 1x3x18\nflow:\n  s: Softmax", 2, 5e-3, 1.5e-2 },
        { "Loss: SoftmaxCE",                "input: 1x4x14\nflow:\n  s: SoftmaxCE", 3, 5e-3, 1.5e-2 },
        { "Loss: SoftmaxFocal(2.0)",        "input: 1x4x14\nflow:\n  s: SoftmaxFocal(2.0)", 3, 5e-3, 1.5e-2 },
        { "Loss: SoftmaxMSE",               "input: 1x4x14\nflow:\n  s: SoftmaxMSE", 3, 5e-3, 1.5e-2 },
        { "MoE(E=4,k=2,norm=true) SwiGLU",  "input: 1x5x64\nflow:\n  m: MoE(experts=4, top_k=2, interm=96, norm_topk=true)", 2, 2.5e-2, 3.5e-2 },
        { "MoE(E=4,k=2,norm=false) SwiGLU", "input: 1x5x64\nflow:\n  m: MoE(experts=4, top_k=2, interm=96, norm_topk=false)", 2, 2.5e-2, 3.5e-2 },
        { "ViT GQA(d=80,win2d=2)+RoPE2D",   "input: 4x4x160\nflow:\n  a: { q: FC(160)->RoPE(d=80, mode=2d), k: FC(160)->RoPE(d=80, mode=2d), v: FC(160) } -> GQA(q=2, kv=2, d=80, causal=false, window_2d=2)", 2, 2.5e-2, 3.5e-2 },
        { "PosEmbed1D(len=12)",             "input: 1x8x64\nflow:\n  p: PosEmbed1D(len=12) -> FC(32)", 2, 1.5e-2, 2.5e-2 },
        { "Conv1D(k=3,s=1,p=1) Im2Col",     "input: 1x16x32\nflow:\n  c: Conv1D(c=48, k=3, s=1, p=1)", 2, 1.5e-2, 2.5e-2 },
        { "Conv1D(k=3,s=2,groups=4)",       "input: 1x18x32\nflow:\n  c: Conv1D(c=64, k=3, s=2, p=1, groups=4)", 2, 1.5e-2, 2.5e-2 },
        { "Conv1D(k=5,causal,dw)",          "input: 1x15x32\nflow:\n  c: Conv1D(c=32, k=5, causal=true, groups=32)", 2, 1.5e-2, 2.5e-2 },
        { "CrossGQA(q=4,kv=2,d=64)",        "input: 1x11x128\nflow:\n  x: CrossGQA(q=4, kv=2, d=64, ctx_dim=128)", 2, 2.5e-2, 3.5e-2 },
        { "GatedDeltaNet(h=4,d=32,T=21)",   "input: 1x21x128\nflow:\n  g: GatedDeltaNet(heads=4, d=32)", 2, 2.5e-2, 3.5e-2 },
        { "MoE Shared(gate=false)",         "input: 1x6x64\nflow:\n  m: MoE(experts=4, top_k=2, interm=64, shared_interm=32, norm_topk=true)", 2, 2.5e-2, 3.5e-2 },
        { "MoE Shared(gate=true)",          "input: 1x6x64\nflow:\n  m: MoE(experts=4, top_k=2, interm=64, shared_interm=32, shared_gate=true, norm_topk=true)", 2, 2.5e-2, 3.5e-2 }
    };

    for (size_t i = 0; i < sizeof(arch_cases) / sizeof(arch_cases[0]); i++) {
        fails += verify_dsl_against_cpu_ref(arch_cases[i].name, arch_cases[i].dsl,
                                            arch_cases[i].b, arch_cases[i].atol, arch_cases[i].rtol,
                                            0.998, strict_ieee, verbose);
    }

    return fails;
}

/* =========================================================================
   Level 2.2: Closed-Form Analytical Ground Truth & Algebraic Invariants
   ========================================================================= */
static int test_2_2_analytical_identities_and_adjoints(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Adjoint Dot-Product Identity <A(v), u> == <v, A*(u)> on Linear Operators */
    if (tkm_audit_part(PART_L2_2_ADJOINT)) {
        const struct { const char *name; const char *dsl; } linear_ops[] = {
            { "Adjoint: FC(48)",          "input: 1x2x32\nflow:\n  f: FC(48)" },
            { "Adjoint: Conv(3x3,p=1)",   "input: 8x8x4\nflow:\n  c: Conv(c=8, k=3, s=1, p=1)" },
            { "Adjoint: AvgPool(2)",      "input: 8x8x6\nflow:\n  p: AvgPool(2)" }
        };
        for (size_t i = 0; i < sizeof(linear_ops) / sizeof(linear_ops[0]); i++) {
            TkmRuntime *rt = tkm_audit_compile_dsl(linear_ops[i].dsl, 2, 1, 1, 1, strict_ieee);
            TKM_AUDIT_REQUIRE(rt);
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TKM_AUDIT_REQUIRE(g && g->num_nodes > 1);
            /* Zero bias if present so operator is strictly homogeneous linear */
            for (int nid = 1; nid < g->num_nodes; nid++) {
                int C = g->nodes[nid].C;
                if (C > 0) {
                    float *zb = (float*)calloc((size_t)C, sizeof(float));
                    TKM_AUDIT_REQUIRE(zb);
                    TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt, nid, NULL, zb, NULL, NULL));
                    free(zb);
                }
            }
            size_t n_v = tkm_runtime_input_elements(rt);
            int last = g->num_nodes - 1; while (last > 0 && g->nodes[last].dead) last--;
            size_t n_u = (size_t)2 * g->nodes[last].H * g->nodes[last].W * g->nodes[last].C;

            float *v = (float*)malloc(n_v * sizeof(float));
            float *u = (float*)malloc(n_u * sizeof(float));
            TKM_AUDIT_REQUIRE(v && u && n_v && n_u);
            for (size_t k = 0; k < n_v; k++) v[k] = round_to_fp16_as_f32(0.5f * sinf((float)(k + 1) * 0.37f));
            for (size_t k = 0; k < n_u; k++) u[k] = round_to_fp16_as_f32(0.5f * cosf((float)(k + 2) * 0.41f));

            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, v, NULL, u, 1, 1u, NULL));
            double *Av = (double*)malloc(n_u * sizeof(double));
            double *Atu = (double*)malloc(n_v * sizeof(double));
            TKM_AUDIT_REQUIRE(Av && Atu);
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last, 0, Av,  n_u));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0,    1, Atu, n_v));

            double lhs = 0.0, rhs = 0.0;
            for (size_t k = 0; k < n_u; k++) lhs += Av[k] * (double)u[k];
            for (size_t k = 0; k < n_v; k++) rhs += (double)v[k] * Atu[k];
            double rel = fabs(lhs - rhs) / fmax(1.0, fabs(lhs));
            if (rel > 5e-3 || !isfinite(rel)) {
                printf("  [L2.2 %s FAIL] <Av,u>=%.6f vs <v,A*u>=%.6f (RelErr=%.2e)\n",
                       linear_ops[i].name, lhs, rhs, rel);
                fails++;
            } else if (verbose) {
                printf("  [L2.2 %s PASS] <Av,u>=%.5f == <v,A*u>=%.5f (RelErr=%.2e)\n",
                       linear_ops[i].name, lhs, rhs, rel);
            }
            free(v); free(u); free(Av); free(Atu);
            tkm_runtime_free(rt);
        }
    }

    /* 2. LN Null-Space Laws (sum(dx) == 0 and sum(dx * xhat) == 0 for C=128)
          & RMSNorm Euler Homogeneity Orthogonality (<x, dx> == 0 for C=128) */
    {
        float x[256], dy[256];
        for (int i = 0; i < 256; i++) {
            x[i]  = round_to_fp16_as_f32(1.2f * sinf((float)(i + 1) * 0.29f) + 0.5f);
            dy[i] = round_to_fp16_as_f32(0.8f * cosf((float)(i + 3) * 0.43f) - 0.3f);
        }
        double dx[256];
        if (tkm_audit_part(PART_L2_2_LN)) {
            double y[256];
            TkmRuntime *rt_ln = tkm_audit_compile_dsl("input: 1x1x128\nflow:\n  n: LN", 2, 1, 1, 1, strict_ieee);
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_ln, x, NULL, dy, 1, 1u, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_ln, 1, 0, y,  256));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_ln, 0, 1, dx, 256));
            double sum_dx = 0.0, dot_dx_xh = 0.0;
            for (int c = 0; c < 128; c++) {
                sum_dx    += dx[c];
                dot_dx_xh += dx[c] * y[c]; /* w=1, beta=0 -> y == xhat */
            }
            if (!tkm_audit_close(sum_dx, 0.0, 5e-2) || !tkm_audit_close(dot_dx_xh, 0.0, 5e-2)) {
                printf("  [L2.2 LN Null-Space Law FAIL] C=128 sum(dx)=%+.4f, <dx,xhat>=%+.4f (expected 0.0)!\n",
                       sum_dx, dot_dx_xh);
                fails++;
            } else if (verbose) {
                printf("  [L2.2 LN Null-Space Law PASS] C=128 sum(dx)=%+.2e, <dx,xhat>=%+.2e\n", sum_dx, dot_dx_xh);
            }
            tkm_runtime_free(rt_ln);
        }

        if (tkm_audit_part(PART_L2_2_RMSNORM)) {
            TkmRuntime *rt_rms = tkm_audit_compile_dsl("input: 1x1x128\nflow:\n  n: RMSNorm", 2, 1, 1, 1, strict_ieee);
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_rms, x, NULL, dy, 1, 1u, NULL));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_rms, 0, 1, dx, 256));
            double dot_x_dx = 0.0;
            for (int c = 0; c < 128; c++) dot_x_dx += (double)x[c] * dx[c];
            if (!tkm_audit_close(dot_x_dx, 0.0, 5e-2)) {
                tkm_audit_replay_part(PART_L2_2_RMSNORM);
                tkm_audit_problem("RMSNorm C=128 <x,dx> expected=0 actual=%.17g", dot_x_dx);
                printf("  [L2.2 RMSNorm Euler Orthogonality FAIL] C=128 <x,dx>=%+.4f (expected ~0.0)!\n", dot_x_dx);
                fails++;
            } else if (verbose) {
                printf("  [L2.2 RMSNorm Euler Orthogonality PASS] C=128 <x,dx>=%+.2e\n", dot_x_dx);
            }
            tkm_runtime_free(rt_rms);
        }
    }

    /* 3. Closed-Form Softmax & Loss Sinks at Uniform Zero Logits z = 0 */
    if (tkm_audit_part(PART_L2_2_LOSS)) {
        const int C = 10, B = 2;
        float z0[20] = {0};
        uint8_t lbl[2] = { 3, 7 };

        /* SoftmaxCE: exact loss = ln(10) = 2.30258509, exact dz_c = (0.1 - delta_{c,y}) / 2 */
        TkmRuntime *rt_ce = tkm_audit_compile_dsl("input: 1x1x10\nflow:\n  l: SoftmaxCE", B, 1, 1, 1, strict_ieee);
        float l_ce = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_ce, z0, lbl, NULL, 1, 1u, &l_ce));
        double dz_ce[20];
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt_ce, 0, 1, dz_ce, 20));
        double row_sum_ce = 0.0;
        for (int c = 0; c < C; c++) row_sum_ce += dz_ce[c];
        if (!tkm_audit_close((double)l_ce, log(10.0), 2e-3) || !tkm_audit_close(row_sum_ce, 0.0, 2e-3) ||
            !tkm_audit_close(dz_ce[3], (-0.45), 2e-3) || !tkm_audit_close(dz_ce[0], 0.05, 2e-3)) {
            printf("  [L2.2 SoftmaxCE Closed-Form FAIL] loss=%.5f (exp %.5f), dz[3]=%.4f (exp -0.4500), sum=%.2e\n",
                   l_ce, log(10.0), dz_ce[3], row_sum_ce);
            fails++;
        } else if (verbose) {
            printf("  [L2.2 SoftmaxCE Closed-Form PASS] z=0 loss=%.5f == ln(10), sum(dz)=%+.2e\n", l_ce, row_sum_ce);
        }
        tkm_runtime_free(rt_ce);

        /* SoftmaxFocal(2.0): exact loss = (1 - 0.1)^2 * ln(10) = 0.81 * ln(10) */
        TkmRuntime *rt_fl = tkm_audit_compile_dsl("input: 1x1x10\nflow:\n  l: SoftmaxFocal(2.0)", B, 1, 1, 1, strict_ieee);
        float l_fl = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_fl, z0, lbl, NULL, 1, 1u, &l_fl));
        if (!tkm_audit_close((double)l_fl, 0.81 * log(10.0), 2e-3)) {
            printf("  [L2.2 SoftmaxFocal Closed-Form FAIL] loss=%.5f vs exact 0.81*ln(10)=%.5f\n", l_fl, 0.81 * log(10.0));
            fails++;
        }
        tkm_runtime_free(rt_fl);

        /* SoftmaxMSE: exact loss = (C - 1) / C^2 = 9 / 100 = 0.09 */
        TkmRuntime *rt_mse = tkm_audit_compile_dsl("input: 1x1x10\nflow:\n  l: SoftmaxMSE", B, 1, 1, 1, strict_ieee);
        float l_mse = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt_mse, z0, lbl, NULL, 1, 1u, &l_mse));
        if (!tkm_audit_close((double)l_mse, 0.09, 1e-3)) {
            printf("  [L2.2 SoftmaxMSE Closed-Form FAIL] loss=%.5f vs exact 0.09000\n", l_mse);
            fails++;
        }
        tkm_runtime_free(rt_mse);
    }

    return fails;
}

/* =========================================================================
   Level 2.3: Frozen-Seed Master-Weight Random Unit-Direction Derivative Check
   ========================================================================= */
static int test_2_3_directional_master_weight_fd(int strict_ieee, int verbose) {
    const char *dsl =
        "input: 1x8x64\n"
        "prng: philox\n"
        "flow:\n"
        "  attn: {\n"
        "    b: RMSNorm -> { q: FC(128)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(64) -> Drop(0.2)\n"
        "    s: Identity\n"
        "  } -> Add\n"
        "  ffn: {\n"
        "    b: LN -> { g: FC(128)->SiLU, u: FC(128)->DyT(0.5) } -> Mul -> FC(64)\n"
        "    s: Identity\n"
        "  } -> Add -> FC(8) -> SoftmaxCE";

    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
    if (!rt) return 1;
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    TkmCpuRef ref;
    tkm_cpu_ref_init(&ref, g);
    TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0));

    size_t n_in = 2 * 8 * 64;
    float *x = (float*)malloc(n_in * sizeof(float));
    uint8_t lbl[16];
    for (size_t i = 0; i < n_in; i++) x[i] = 0.6f * sinf((float)(i + 1) * 0.23f);
    for (int r = 0; r < 16; r++) lbl[r] = (uint8_t)((r * 3 + 2) % 8);

    /* Compute analytical parameter gradients with frozen seed */
    float base_loss = 0.0f;
    TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &base_loss));

    /* Perturb QKV FC weight matrix along a smooth deterministic direction d, large enough for exact FP16 steps! */
    int qkv_nid = -1;
    for (int i = 1; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].op == OP_FC_QKV_FUSED) { qkv_nid = i; break; }
    }
    int fail = 0;
    if (qkv_nid >= 0) {
        int in_d = ref.params[qkv_nid].in_dim, out_d = ref.params[qkv_nid].out_dim;
        size_t wn = (size_t)in_d * out_d;
        double *dW = (double*)calloc(wn, sizeof(double));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, qkv_nid, dW, NULL, NULL, NULL));

        float *w_orig = (float*)malloc(wn * sizeof(float));
        float *w_plus = (float*)malloc(wn * sizeof(float));
        float *w_minus = (float*)malloc(wn * sizeof(float));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, qkv_nid, w_orig, NULL, NULL, NULL, 1));

        /* Focus direction EXCLUSIVELY on K and V columns (o >= 128) so fake dK/dV is caught by directional FD too! */
        double ana_dir = 0.0;
        const float eps = 0.015625f; /* 2^-6: exact power-of-2 step in FP16! */
        for (int k = 0; k < in_d; k++) {
            for (int o = 0; o < out_d; o++) {
                size_t idx = (size_t)k * out_d + o;
                float dir = (o >= 128) ? (0.05f * cosf((float)(idx + 1) * 0.37f)) : 0.0f;
                float wp = round_to_fp16_as_f32(w_orig[idx] + eps * dir);
                float wm = round_to_fp16_as_f32(w_orig[idx] - eps * dir);
                w_plus[idx]  = wp;
                w_minus[idx] = wm;
                double actual_step = 0.5 * ((double)wp - (double)wm);
                ana_dir += dW[idx] * (actual_step / (double)eps);
            }
        }

        float loss_p = 0.0f, loss_m = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt, qkv_nid, w_plus, NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &loss_p));

        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt, qkv_nid, w_minus, NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &loss_m));
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt, qkv_nid, w_orig, NULL, NULL, NULL));

        /* NOTE: the GPU-side FD (FP16 activations, loss delta ~1e-4 vs FP16 noise ~1e-3) is
           noise-dominated and is reported for information only. The authoritative numerical
           derivative is taken on the self-verified FP64 reference with the IDENTICAL quantized
           weights and the IDENTICAL Philox dropout mask realised on the GPU. */
        double gpu_fd_dir = ((double)loss_p - (double)loss_m) / (2.0 * (double)eps);

        /* Re-run the frozen-seed base step so the pulled dropout masks match the base weights */
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &base_loss));
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));
        double *xd = (double*)malloc(n_in * sizeof(double));
        for (size_t i = 0; i < n_in; i++) xd[i] = (double)x[i];
        double *Wref = ref.params[qkv_nid].W;
        double *W0 = (double*)malloc(wn * sizeof(double));
        memcpy(W0, Wref, wn * sizeof(double));
        const double h = 1e-5;
        for (size_t idx = 0; idx < wn; idx++) {
            int o = (int)(idx % (size_t)out_d);
            double dir = (o >= 128) ? (0.05 * cos((double)(idx + 1) * 0.37)) : 0.0;
            Wref[idx] = W0[idx] + h * dir;
        }
        double lp = tkm_cpu_ref_forward(&ref, xd, lbl, 0);
        for (size_t idx = 0; idx < wn; idx++) {
            int o = (int)(idx % (size_t)out_d);
            double dir = (o >= 128) ? (0.05 * cos((double)(idx + 1) * 0.37)) : 0.0;
            Wref[idx] = W0[idx] - h * dir;
        }
        double lm = tkm_cpu_ref_forward(&ref, xd, lbl, 0);
        memcpy(Wref, W0, wn * sizeof(double));
        double num_dir = (lp - lm) / (2.0 * h);

        /* GPU analytical directional derivative along the same (unquantized) direction */
        ana_dir = 0.0;
        for (size_t idx = 0; idx < wn; idx++) {
            int o = (int)(idx % (size_t)out_d);
            double dir = (o >= 128) ? (0.05 * cos((double)(idx + 1) * 0.37)) : 0.0;
            ana_dir += dW[idx] * dir;
        }
        free(xd); free(W0);

        double rel = fabs(ana_dir - num_dir) / fmax(1e-3, fmax(fabs(ana_dir), fabs(num_dir)));
        if (rel > 5e-2 || !isfinite(rel)) {
            printf("  [L2.3 Directional KV-Weight FD FAIL] GPU Analytical=%.6f vs FP64 Numerical=%.6f (RelErr=%.2f%%) [GPU-FD=%.6f info]\n",
                   ana_dir, num_dir, rel * 100.0, gpu_fd_dir);
            fail = 1;
        } else if (verbose) {
            printf("  [L2.3 Directional KV-Weight FD PASS] GPU Analytical=%.6f vs FP64 Numerical=%.6f (RelErr=%.2e) [GPU-FD=%.6f info]\n",
                   ana_dir, num_dir, rel, gpu_fd_dir);
        }

        free(dW); free(w_orig); free(w_plus); free(w_minus);
    }

    free(x);
    tkm_cpu_ref_free(&ref);
    tkm_runtime_free(rt);
    return fail;
}

/* =========================================================================
   Level 2.4: Extreme Values, Catastrophic Cancellation & Boundary Stress
   ========================================================================= */
static int test_2_4_extreme_values_and_cancellation_stress(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Large-Mean Small-Variance Catastrophic Cancellation Stress on LN/BN
          x_c = 1024.0 +/- 0.25 (Both 1024.25 and 1023.75 are EXACT in IEEE-754 FP16!!
          Because at 1024 = 2^10, 1 ULP in FP16 is 2^(10-10) = 1.0; wait: at [512, 1024), 1 ULP = 0.5!
          So 512.5 and 511.5 are 100% BIT-EXACT in FP16: mean = 512.0, var = 0.25!
          Yet in single-pass E[x^2] - m^2: 512.5^2 = 262656.25, 511.5^2 = 261632.25, sum across 128 chans = 3.355e7 -> loses precision,
          and at x = 2048 +/- 1 (exact in FP16! mean=2048, var=1), 2049^2 = 4198401, sum*128 = 5.37e8 (> 2^29, FP32 mantissa is only 24 bits -> E[x^2] rounds to multiples of 32, destroying var=1 completely!!)) */
    {
        TkmRuntime *rt = tkm_audit_compile_dsl("input: 1x1x128\nflow:\n  n: LN", 2, 1, 1, 0, strict_ieee);
        float x[256], y[256];
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 128; c++) {
                /* 2050.0 and 2046.0 are 100% exact in FP16 (at [2048,4096), 1 ULP = 2.0)!
                   Exact mean = 2048.0, exact diff = +/- 2.0, exact var = 4.0, exact xhat = +/- 1.0!
                   In naive E[x^2] - m^2: sum(x^2) = 128 * 4.194e6 = 5.3687e8 -> FP32 ULP at 5.37e8 is 64.0!! */
                x[r * 128 + c] = (c & 1) ? 2050.0f : 2046.0f;
            }
        }
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, x, y, 256) == (size_t)(256));
        double max_err = 0.0;
        for (int c = 0; c < 128; c++) {
            double expected = (c & 1) ? 1.0 : -1.0;
            double err = fabs((double)y[c] - expected);
            max_err = tkm_audit_max_error(max_err, err);
        }
        if (max_err > 1e-2 || !isfinite(max_err)) {
            printf("  [L2.4 LN Cancellation Stress FAIL] x=2048+/-2 MaxErr=%.4f (got[0]=%.4f, got[1]=%.4f; expected -1,+1)!\n",
                   max_err, y[0], y[1]);
            fails++;
        } else if (verbose) {
            printf("  [L2.4 LN Cancellation Stress PASS] x=2048+/-2 centered variance stable (MaxErr=%.2e)\n", max_err);
        }
        tkm_runtime_free(rt);
    }

    /* 2. Softplus & Activations Extreme Saturation (+/- 120 in registers after Scale(10) on +/- 12 FP16 input!) */
    {
        const char *dsl = "input: 1x1x16\nflow:\n  s: Scale(10.0) -> Softplus";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 1, strict_ieee);
        float x[16], dout[16];
        for (int i = 0; i < 16; i++) {
            x[i] = (i < 8) ? 12.0f : -12.0f; /* After Scale(10): +120.0f (expf overflows FP32!) and -120.0f */
            dout[i] = 1.0f;
        }
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, NULL, dout, 1, 1u, NULL));
        double y[16], dx[16];
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 2, 0, y,  16));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx, 16));
        int bad = 0;
        for (int i = 0; i < 16; i++) {
            if (!isfinite(y[i]) || !isfinite(dx[i])) bad = 1;
        }
        if (bad || fabs(y[0] - 120.0) > 0.5 || fabs(dx[0] - 10.0) > 0.1) {
            printf("  [L2.4 Softplus Overflow Stress FAIL] x=+120 produced y=%.4f, dx=%.4f (expected ~120.0, 10.0, finite)!\n",
                   y[0], dx[0]);
            fails++;
        } else if (verbose) {
            printf("  [L2.4 Softplus Overflow Stress PASS] x=+/-120 finite & accurate (y[0]=%.2f, dx[0]=%.2f)\n", y[0], dx[0]);
        }
        tkm_runtime_free(rt);
    }

    /* 3. SoftmaxFocal(gamma=0.5) Saturated Logits (target_prob == 1.0f -> 0^(-0.5) * log(1) = Inf * 0 = NaN!) */
    {
        TkmRuntime *rt = tkm_audit_compile_dsl("input: 1x1x8\nflow:\n  l: SoftmaxFocal(0.5)", 2, 1, 1, 1, strict_ieee);
        float z[16];
        uint8_t lbl[2] = { 0, 4 };
        for (int i = 0; i < 16; i++) z[i] = -30.0f;
        z[0] = 30.0f; z[8 + 4] = 30.0f; /* target_prob == 1.0f in FP32! */
        float loss = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, z, lbl, NULL, 1, 1u, &loss));
        double dz[16];
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dz, 16));
        int has_nan = !isfinite(loss);
        for (int i = 0; i < 16; i++) if (!isfinite(dz[i])) has_nan = 1;
        if (has_nan) {
            printf("  [L2.4 SoftmaxFocal(0.5) Saturation FAIL] Produced NaN/Inf when target_prob==1.0 (loss=%f, dz[0]=%f)!\n",
                   loss, dz[0]);
            fails++;
        } else if (verbose) {
            printf("  [L2.4 SoftmaxFocal(0.5) Saturation PASS] Zero NaN at target_prob==1.0\n");
        }
        tkm_runtime_free(rt);
    }

    /* 4. All-Zero & Subnormal Sweeps: composite graph + isolated sub-graphs (localizes the faulty op) */
    static const struct { const char *name; const char *dsl; } regime_graphs[] = {
        { "Composite",
          "input: 1x8x64\nflow:\n"
          "  a: LN -> { q: FC(64)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n"
          "  b: RMSNorm -> L2Norm -> SiLU -> Mish -> GELU -> FC(6) -> SoftmaxCE" },
        { "LN->GQA",
          "input: 1x8x64\nflow:\n"
          "  a: LN -> { q: FC(64)->QKNorm->RoPE, k: FC(64)->QKNorm->RoPE, v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n"
          "  b: FC(6) -> SoftmaxCE" },
        { "NormChain",
          "input: 1x8x64\nflow:\n"
          "  b: RMSNorm -> L2Norm -> SiLU -> Mish -> GELU -> FC(6) -> SoftmaxCE" },
        { "LN",       "input: 1x8x64\nflow:\n  b: LN -> FC(6) -> SoftmaxCE" },
        { "RMSNorm",  "input: 1x8x64\nflow:\n  b: RMSNorm -> FC(6) -> SoftmaxCE" },
        { "L2Norm",   "input: 1x8x64\nflow:\n  b: L2Norm -> FC(6) -> SoftmaxCE" },
    };
    for (int gi = 0; gi < (int)(sizeof(regime_graphs) / sizeof(regime_graphs[0])); gi++) {
        const char *dsl = regime_graphs[gi].dsl;
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        size_t n_in = 2 * 8 * 64;
        float *x = (float*)calloc(n_in, sizeof(float));
        uint8_t lbl[16] = {0};

        const float regimes[3] = { 0.0f, 1e-7f, 500.0f };
        int nan_regimes = 0;
        for (int rg = 0; rg < 3; rg++) {
            for (size_t i = 0; i < n_in; i++)
                x[i] = (i & 1) ? regimes[rg] : -regimes[rg];
            float loss = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 1u, &loss));
            double *dx = (double*)malloc(n_in * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx, n_in));
            int bad_dx = 0;
            for (size_t i = 0; i < n_in; i++) if (!isfinite(dx[i])) bad_dx++;
            if (!isfinite(loss) || bad_dx > 0) {
                /* FP64 ground truth on the identical input: is the TRUE gradient even representable
                   in the FP16 gradient arena? (LN/RMSNorm on an all-zero row has istd = 1/sqrt(eps) = 316,
                   so stacked norms legitimately amplify gradients beyond FP16_MAX = 65504.) */
                const TkmGraph *gr = tkm_runtime_get_graph(rt);
                TkmCpuRef cref;
                tkm_cpu_ref_init(&cref, gr);
                TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1));
                double *xd = (double*)malloc(n_in * sizeof(double));
                for (size_t i = 0; i < n_in; i++) xd[i] = (double)x[i];
                double rl = tkm_cpu_ref_forward(&cref, xd, lbl, 0);
                tkm_cpu_ref_backward(&cref, lbl, NULL);
                double ref_max_grad = 0.0;
                for (int nid = 0; nid < gr->num_nodes; nid++) {
                    const TkmNode *nn = &gr->nodes[nid];
                    if (nn->C <= 0 || !cref.grads[nid]) continue;
                    size_t ne = (size_t)2 * nn->H * nn->W * nn->C;
                    for (size_t j = 0; j < ne; j++)
                        if (fabs(cref.grads[nid][j]) > ref_max_grad) ref_max_grad = fabs(cref.grads[nid][j]);
                }
                const double FP16_MAX = 65504.0;
                int expected_overflow = isfinite(rl) && (ref_max_grad > FP16_MAX) && isfinite(loss);
                if (expected_overflow) {
                    if (verbose)
                        printf("  [L2.4 Regime NOTE] %-10s x=+/-%g: FP64 true max|grad|=%.3e > FP16_MAX -> "
                               "non-finite dx (%d/%zu) is the correct FP16 overflow signal (loss=%f, ref=%f)\n",
                               regime_graphs[gi].name, (double)regimes[rg], ref_max_grad, bad_dx, n_in, loss, rl);
                } else {
                    nan_regimes++;
                    printf("    [L2.4 Regime %-10s x=+/-%g] loss=%f (ref %f) | non-finite dx: %d/%zu | FP64 max|grad|=%.3e\n",
                           regime_graphs[gi].name, (double)regimes[rg], loss, rl, bad_dx, n_in, ref_max_grad);
                    for (int nid = 0; verbose && nid < gr->num_nodes; nid++) {
                        const TkmNode *nn = &gr->nodes[nid];
                        if (nn->dead || nn->C <= 0) continue;
                        size_t ne = (size_t)2 * nn->H * nn->W * nn->C;
                        double *buf = (double*)malloc(ne * sizeof(double));
                        int nf_a = 0, nf_g = 0;
                        if (tkm_audit_pull_arena_tensor(rt, nid, 0, buf, ne))
                            for (size_t j = 0; j < ne; j++) if (!isfinite(buf[j])) nf_a++;
                        if (tkm_audit_pull_arena_tensor(rt, nid, 1, buf, ne))
                            for (size_t j = 0; j < ne; j++) if (!isfinite(buf[j])) nf_g++;
                        if (nf_a || nf_g)
                            printf("      node #%d %-10s op=%d : non-finite act=%d grad=%d\n",
                                   nid, nn->tag, (int)nn->op, nf_a, nf_g);
                        free(buf);
                    }
                }
                free(xd);
                tkm_cpu_ref_free(&cref);
            }
            free(dx);
        }
        if (nan_regimes > 0) {
            printf("  [L2.4 Zero/Subnormal/Large Regime FAIL] %-10s produced NaN/Inf in %d regime(s)!\n",
                   regime_graphs[gi].name, nan_regimes);
            fails++;
        } else if (verbose) {
            printf("  [L2.4 Zero/Subnormal/Large Regime PASS] %-10s: no unexpected NaN/Inf in 3 extreme regimes\n",
                   regime_graphs[gi].name);
        }
        free(x);
        tkm_runtime_free(rt);
    }

    return fails;
}

/* =========================================================================
   Level 2.5 (v6.0.0): Embedding+TiedFC, Large-Vocab IgnoreIndex, AdamW+Clip & LM Convergence
   ========================================================================= */
static int test_2_5_v6_llm_tiedfc_large_vocab_and_adamw(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. Embedding + Zero-Copy Weight-Tied FC + SwishW + ignore_index=-1 vs CPU FP64 */
    {
        const char *dsl =
            "input: tokens 1x8\nflow:\n"
            "  emb: Embedding(64, 32)\n"
            "  h: RMSNorm -> FC(32, bias=false) -> SwishW(1.2)\n"
            "  out: FC(64, tie=emb, bias=false) -> SoftmaxCE";
        enum { B = 2, S = 8, V = 64, C = 32 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);

        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

        /* Include duplicate token IDs (0, 3, 7 repeated) AND masked ignore_index = -1 positions */
        int32_t toks[B * S] = { 0, 3, 7, 3, 12, 0, 19, 7,   5, 3, 0, 21, 7, 12, 3, 8 };
        int32_t lbls[B * S] = { 3, 7, -1, 12, 0, 19, -1, 2,  3, 0, 21, -1, 12, 3, 8, -1 };

        float gpu_loss = 0.0f;
        double toks_d[B * S];
        for (int i = 0; i < B * S; i++) toks_d[i] = (double)toks[i];
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt, NULL, toks, lbls, &gpu_loss));
        double ref_loss = tkm_cpu_ref_forward_i32(&ref, toks_d, lbls, 0);
        tkm_cpu_ref_backward_i32(&ref, lbls, NULL);

        double *gdW_emb = (double*)calloc((size_t)V * C, sizeof(double));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, 1, gdW_emb, NULL, NULL, NULL));
        TkmDiffStats st_emb;
        tkm_compute_diff_stats(gdW_emb, ref.params[1].dW, (size_t)V * C, &st_emb);
        double loss_err = fabs((double)gpu_loss - ref_loss);

        if (!isfinite(loss_err) || loss_err > 3e-3 || !tkm_stats_pass(&st_emb, 1.5e-2, 2.5e-2, 0.9995)) {
            printf("  [L2.5 TiedFC+Embedding FAIL] loss_err=%.2e dE MaxAbs=%.4e Cos=%.6f\n",
                   loss_err, st_emb.max_abs_err, st_emb.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.5 TiedFC+Embedding PASS] Combined dE=dE_emb+dW_head^T + ignore_index (loss_err=%.2e, Cos=%.6f)\n",
                   loss_err, st_emb.cosine_sim);
        }
        free(gdW_emb);
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* 2. Large-Vocabulary (C = 520 > 256) Warp-Cooperative SoftmaxCE + ignore_index = -1 */
    {
        const char *dsl_lv = "input: 1x5x520\nflow:\n  s: SoftmaxCE";
        enum { B = 2, S = 5, V = 520, R = 10 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_lv, B, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);

        float *x_f = (float*)malloc((size_t)R * V * sizeof(float));
        double *x_d = (double*)malloc((size_t)R * V * sizeof(double));
        for (int i = 0; i < R * V; i++) {
            x_f[i] = round_to_fp16_as_f32(1.5f * sinf((float)(i + 1) * 0.173f));
            x_d[i] = (double)x_f[i];
        }
        int32_t lbls[R] = { 311, -1, 519, 0, 402,  -1, 277, 518, -1, 389 };

        float gpu_loss = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt, x_f, NULL, lbls, &gpu_loss));
        double ref_loss = tkm_cpu_ref_forward_i32(&ref, x_d, lbls, 0);
        tkm_cpu_ref_backward_i32(&ref, lbls, NULL);

        double *dx_got = (double*)malloc((size_t)R * V * sizeof(double));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, (size_t)R * V));
        double masked_max = 0.0;
        for (int r = 0; r < R; r++) {
            if (lbls[r] < 0) {
                for (int c = 0; c < V; c++) {
                    double a = fabs(dx_got[r * V + c]);
                    if (a > masked_max) masked_max = a;
                }
            }
        }
        TkmDiffStats st_dx;
        tkm_compute_diff_stats(dx_got, ref.grads[0], (size_t)R * V, &st_dx);
        if (fabs((double)gpu_loss - ref_loss) > 3e-3 || masked_max != 0.0 ||
            !tkm_stats_pass(&st_dx, 2e-3, 1e-2, 0.9999)) {
            printf("  [L2.5 LargeVocab(520) FAIL] loss=%.5f(ref=%.5f) masked_max=%.2e Cos=%.6f\n",
                   gpu_loss, ref_loss, masked_max, st_dx.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.5 LargeVocab(520) PASS] i32 labels >256 + ignore_index=-1 exact zeroing (Cos=%.6f)\n",
                   st_dx.cosine_sim);
        }
        free(x_f); free(x_d); free(dx_got);
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* 3. Multi-Step Bias-Corrected AdamW + Global L2 grad_clip Trajectory vs Pure FP64 Reference */
    {
        const double lr = 2e-2, b1 = 0.9, b2 = 0.98, eps = 1e-8, wd = 0.05, gclip = 0.20;
        const char *dsl_aw =
            "input: 1x2x16\n"
            "optimizer: adamw(beta1=0.9, beta2=0.98, eps=1e-8, wd=0.05, grad_clip=0.20, loss_scale=128.0)\n"
            "flow:\n"
            "  f: FC(12) -> SoftmaxCE";
        enum { B = 2, S = 2, Cin = 16, Cout = 12, Wn = 192 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_aw, B, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);

        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        /* Read exact FP32 master weights & bias from GPU */
        int b_nid = (g->nodes[1].cublaslt_epilogue != TKM_EPILOGUE_NONE) ? 1 : 2;
        float w0_f[Wn], b0_f[Cout];
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, 1, w0_f, NULL, NULL, NULL, 0));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, b_nid, NULL, b0_f, NULL, NULL, 0));
        double w_m[Wn], w_v[Wn], b_m[Cout], b_v[Cout], w_ref[Wn], b_ref[Cout];
        memset(w_m, 0, sizeof(w_m)); memset(w_v, 0, sizeof(w_v));
        memset(b_m, 0, sizeof(b_m)); memset(b_v, 0, sizeof(b_v));
        for (int i = 0; i < Wn; i++)   w_ref[i] = w0_f[i];
        for (int i = 0; i < Cout; i++) b_ref[i] = b0_f[i];

        float x_f[B * S * Cin];
        double x_d[B * S * Cin];
        for (int i = 0; i < B * S * Cin; i++) {
            x_f[i] = round_to_fp16_as_f32(1.4f * sinf((float)(i + 1) * 0.27f));
            x_d[i] = (double)x_f[i];
        }
        int32_t lbls[B * S] = { 2, 7, 11, 0 };

        int clipped_steps = 0;
        for (int step = 1; step <= 5; step++) {
            tkm_runtime_step_i32(rt, x_f, lbls, (float)lr);

            /* Simulate FP16 quantized forward weights just like GPU's master -> fp16_w mirror */
            for (int i = 0; i < Wn; i++)   ref.params[1].W[i]    = (double)round_to_fp16_as_f32((float)w_ref[i]);
            for (int i = 0; i < Cout; i++) ref.params[b_nid].bias[i] = (b_nid == 1) ? (double)round_to_fp16_as_f32((float)b_ref[i]) : b_ref[i];
            tkm_cpu_ref_forward_i32(&ref, x_d, lbls, 0);
            tkm_cpu_ref_backward_i32(&ref, lbls, NULL);

            double sq = 0.0;
            for (int i = 0; i < Wn; i++)   sq += ref.params[1].dW[i]    * ref.params[1].dW[i];
            for (int i = 0; i < Cout; i++) sq += ref.params[b_nid].dbias[i] * ref.params[b_nid].dbias[i];
            double gnorm = sqrt(sq);
            double coef = 1.0;
            if (gnorm > gclip) { coef = gclip / (gnorm + 1e-12); clipped_steps++; }

            double bc1 = 1.0 - pow(b1, (double)step);
            double bc2 = 1.0 - pow(b2, (double)step);
            for (int i = 0; i < Wn; i++) {
                double gr = ref.params[1].dW[i] * coef;
                w_ref[i] -= lr * wd * w_ref[i]; /* apply_wd = 1 on FC matrix W */
                w_m[i] = b1 * w_m[i] + (1.0 - b1) * gr;
                w_v[i] = b2 * w_v[i] + (1.0 - b2) * gr * gr;
                w_ref[i] -= lr * (w_m[i] / bc1) / (sqrt(w_v[i] / bc2) + eps);
            }
            for (int i = 0; i < Cout; i++) {
                double gr = ref.params[b_nid].dbias[i] * coef; /* apply_wd = 0 on 1D bias! */
                b_m[i] = b1 * b_m[i] + (1.0 - b1) * gr;
                b_v[i] = b2 * b_v[i] + (1.0 - b2) * gr * gr;
                b_ref[i] -= lr * (b_m[i] / bc1) / (sqrt(b_v[i] / bc2) + eps);
            }
        }

        float w5_f[Wn], b5_f[Cout];
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, 1, w5_f, NULL, NULL, NULL, 0));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, b_nid, NULL, b5_f, NULL, NULL, 0));
        double w5_d[Wn + Cout], ref5_d[Wn + Cout];
        for (int i = 0; i < Wn; i++)   { w5_d[i] = w5_f[i];        ref5_d[i] = w_ref[i]; }
        for (int i = 0; i < Cout; i++) { w5_d[Wn + i] = b5_f[i];   ref5_d[Wn + i] = b_ref[i]; }

        TkmDiffStats st_aw;
        tkm_compute_diff_stats(w5_d, ref5_d, Wn + Cout, &st_aw);
        if (clipped_steps == 0 || !tkm_stats_pass(&st_aw, 2e-3, 1e-2, 0.9999)) {
            printf("  [L2.5 AdamW+Clip 5-Step FAIL] clipped=%d MaxAbs=%.4e Cos=%.6f\n",
                   clipped_steps, st_aw.max_abs_err, st_aw.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.5 AdamW+Clip 5-Step PASS] Decoupled WD + bias-corr + L2 clip (%d/5 clipped, MaxAbs=%.2e, Cos=%.6f)\n",
                   clipped_steps, st_aw.max_abs_err, st_aw.cosine_sim);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* 4. End-to-End Tiny-LLaMA Token LM Convergence Check (< 40 steps) */
    {
        const char *dsl_lm =
            "input: tokens 1x16\n"
            "optimizer: adamw(beta1=0.9, beta2=0.95, eps=1e-8, wd=0.01, grad_clip=1.0, loss_scale=dynamic)\n"
            "flow:\n"
            "  emb: Embedding(128, 64)\n"
            "  blk x 1: {\n"
            "    a: { b: RMSNorm -> { q: FC(64, bias=false)->QKNorm->RoPE, k: FC(64, bias=false)->QKNorm->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "    f: { b: RMSNorm -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(64, bias=false), s: Identity } -> Add\n"
            "  }\n"
            "  out: RMSNorm -> FC(128, tie=emb, bias=false) -> SoftmaxCE";
        enum { B = 4, S = 16 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_lm, B, 1, 1, 1, strict_ieee);
        int32_t toks[B * S], lbls[B * S];
        for (int b = 0; b < B; b++) {
            for (int s = 0; s < S; s++) {
                toks[b * S + s] = (b * 16 + s) % 64;
                lbls[b * S + s] = (s >= S - 2) ? -1 : ((b * 16 + s + 1) % 64);
            }
        }
        float loss0 = tkm_runtime_step_tokens(rt, toks, lbls, 8e-3f);
        float loss_last = loss0;
        for (int st = 1; st < 35; st++) {
            loss_last = tkm_runtime_step_tokens(rt, toks, lbls, 8e-3f);
        }
        int corr = tkm_runtime_eval_tokens(rt, toks, lbls, B);
        int total_valid = B * (S - 2);
        if (!isfinite(loss0) || !isfinite(loss_last) || loss_last > loss0 * 0.25f || corr < (total_valid * 9) / 10) {
            printf("  [L2.5 Tiny-LLaMA Convergence FAIL] loss %.4f -> %.4f, acc %d/%d\n",
                   loss0, loss_last, corr, total_valid);
            fails++;
        } else if (verbose) {
            printf("  [L2.5 Tiny-LLaMA Convergence PASS] 35-step in-graph AdamW loss %.4f -> %.4f, acc %d/%d\n",
                   loss0, loss_last, corr, total_valid);
        }
        tkm_runtime_free(rt);
    }

    return fails;
}

static int test_2_6_v7_qlora_gradients_and_convergence(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. GPU QLoRA (W4A16 + LoRA across QKV_FUSED, TWIN_FUSED, FC) Gradients vs FP64 CPU Ref */
    {
        const char *dsl_qlora =
            "input: 1x4x64\n"
            "quant: w4a16(group=16)\n"
            "lora: r=4, alpha=16\n"
            "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  a: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)\n"
            "  f: RMSNorm(1e-5) -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(64, bias=false)\n"
            "  h: FC(8, bias=false) -> SoftmaxCE\n";
        enum { B = 2, S = 4, D = 64, H_OUT = 8 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_qlora, B, 1, 1, 1, strict_ieee);
        if (!rt) return fails + 1;
        const TkmGraph *g = tkm_runtime_get_graph(rt);

        /* Set non-zero deterministic LoRA weights so BOTH dA and dB are non-zero on step 0 */
        for (int nid = 1; nid < g->num_nodes; nid++) {
            const TkmNode *n = &g->nodes[nid];
            if (n->dead || n->lora_r <= 0) continue;
            int r = 0, ns = 0, sn[3] = {0, 0, 0}, in_d = 0;
            float alpha = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_st_node_lora_info(rt, nid, &r, &alpha, &ns, sn, &in_d));
            for (int s = 0; s < ns; s++) {
                size_t nA = (size_t)in_d * (size_t)r;
                size_t nB = (size_t)r * (size_t)sn[s];
                float *fA = (float*)malloc(nA * sizeof(float));
                float *fB = (float*)malloc(nB * sizeof(float));
                TKM_AUDIT_REQUIRE(fA && fB);
                for (size_t k = 0; k < nA; k++) fA[k] = 0.25f * sinf((float)(k + nid * 3 + s) * 0.37f);
                for (size_t k = 0; k < nB; k++) fB[k] = 0.20f * cosf((float)(k + nid * 5 + s) * 0.43f);
                TKM_AUDIT_REQUIRE(tkm_st_write_lora_slice(rt, nid, s, fA, fB));
                free(fA); free(fB);
            }
        }

        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0));

        float x_in[B * S * D];
        double x_in_d[B * S * D];
        uint8_t labels[B * S];
        for (int i = 0; i < B * S * D; i++) {
            x_in[i] = 0.6f * sinf((float)(i + 1) * 0.29f) - 0.15f;
            x_in_d[i] = (double)x_in[i];
        }
        for (int i = 0; i < B * S; i++) labels[i] = (uint8_t)((i * 3 + 1) % H_OUT);

        float loss_gpu = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_in, labels, NULL, 1, 0x12345u, &loss_gpu));
        double loss_cpu = tkm_cpu_ref_forward(&ref, x_in_d, labels, 0);
        tkm_cpu_ref_backward(&ref, labels, NULL);

        double din_gpu[B * S * D];
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, din_gpu, (size_t)B * S * D));
        TkmDiffStats st_dx;
        tkm_compute_diff_stats(din_gpu, ref.grads[0], (size_t)B * S * D, &st_dx);
        if (!tkm_stats_pass(&st_dx, 3e-2, 3e-2, 0.998)) {
            printf("  [L2.6 QLoRA dIn FAIL] MaxRel=%.3e Cos=%.5f\n", st_dx.max_rel_err, st_dx.cosine_sim);
            fails++;
        }

        double loss_rel = fabs((double)loss_gpu - loss_cpu) / fmax(1.0, fabs(loss_cpu));
        if (!isfinite(loss_rel) || loss_rel > 2e-2) {
            printf("  [L2.6 QLoRA Loss FAIL] GPU=%.6f vs CPU=%.6f (rel=%.3e)\n", loss_gpu, loss_cpu, loss_rel);
            fails++;
        }

        double max_grad_rel = 0.0, min_grad_cos = 1.0;
        for (int nid = 1; nid < g->num_nodes; nid++) {
            const TkmNode *n = &g->nodes[nid];
            if (n->dead || n->lora_r <= 0) continue;
            int r = 0, ns = 0, sn[3] = {0, 0, 0}, in_d = 0;
            float alpha = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_st_node_lora_info(rt, nid, &r, &alpha, &ns, sn, &in_d));
            const TkmCpuNodeParams *cp = &ref.params[nid];
            for (int s = 0; s < ns; s++) {
                size_t nA = (size_t)in_d * (size_t)r;
                size_t nB = (size_t)r * (size_t)sn[s];
                float *gdA = (float*)malloc(nA * sizeof(float));
                float *gdB = (float*)malloc(nB * sizeof(float));
                double *gdAd = (double*)malloc(nA * sizeof(double));
                double *gdBd = (double*)malloc(nB * sizeof(double));
                TKM_AUDIT_REQUIRE(gdA && gdB && gdAd && gdBd);
                TKM_AUDIT_REQUIRE(tkm_audit_read_lora_grads(rt, nid, s, gdA, gdB));
                for (size_t k = 0; k < nA; k++) gdAd[k] = (double)gdA[k];
                for (size_t k = 0; k < nB; k++) gdBd[k] = (double)gdB[k];

                TkmDiffStats stA, stB;
                tkm_compute_diff_stats(gdAd, cp->lora_dA[s], nA, &stA);
                tkm_compute_diff_stats(gdBd, cp->lora_dB[s], nB, &stB);
                if (stA.max_rel_err > max_grad_rel) max_grad_rel = stA.max_rel_err;
                if (stB.max_rel_err > max_grad_rel) max_grad_rel = stB.max_rel_err;
                if (stA.cosine_sim < min_grad_cos)  min_grad_cos = stA.cosine_sim;
                if (stB.cosine_sim < min_grad_cos)  min_grad_cos = stB.cosine_sim;
                if (!tkm_stats_pass(&stA, 3e-2, 3e-2, 0.998) || !tkm_stats_pass(&stB, 3e-2, 3e-2, 0.998)) {
                    printf("  [L2.6 QLoRA Grad FAIL] node #%d slice %d: dA(rel=%.2e cos=%.5f) dB(rel=%.2e cos=%.5f)\n",
                           nid, s, stA.max_rel_err, stA.cosine_sim, stB.max_rel_err, stB.cosine_sim);
                    fails++;
                }
                free(gdA); free(gdB); free(gdAd); free(gdBd);
            }
        }
        if (verbose && fails == 0) {
            printf("  [L2.6 QLoRA Grad PASS]   LossRel=%.2e | All LoRA dA/dB MaxRel=%.2e MinCos=%.6f\n",
                   loss_rel, max_grad_rel, min_grad_cos);
        }

        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* 2. QLoRA Base-Weight Immutability & 25-Step Convergence Audit */
    {
        const char *dsl_conv =
            "input: tokens 1x16\n"
            "quant: w4a16(group=16)\n"
            "lora: r=8, alpha=32\n"
            "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  embed: Embedding(32, 64)\n"
            "  blk x 1: {\n"
            "    a: { b: RMSNorm -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "    f: { b: RMSNorm -> { g: FC(128, bias=false)->SiLU, u: FC(128, bias=false) } -> Mul -> FC(64, bias=false), s: Identity } -> Add\n"
            "  }\n"
            "  norm: RMSNorm\n"
            "  head: FC(32, tie=embed, bias=false) -> SoftmaxCE\n";
        enum { B = 2, S = 16 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_conv, B, 1, 1, 1, strict_ieee);
        if (!rt) return fails + 1;
        const TkmGraph *g = tkm_runtime_get_graph(rt);

        /* Snapshot frozen Embedding weight (nid=1), RMSNorm (first norm), & one W4A16 node */
        int emb_nid = 1, w4_nid = -1;
        for (int i = 1; i < g->num_nodes; i++) {
            int qt = 0, gs = 0, id = 0, od = 0;
            if (!g->nodes[i].dead && tkm_st_node_quant_info(rt, i, &qt, &gs, &id, &od) && qt == TKM_QUANT_W4A16) {
                w4_nid = i;
                break;
            }
        }
        float *emb_before = (float*)malloc(32 * 64 * sizeof(float));
        float *emb_after  = (float*)malloc(32 * 64 * sizeof(float));
        for (int v = 0; v < 32; v++) {
            for (int c = 0; c < 64; c++) {
                emb_before[v * 64 + c] = 0.5f * cosf((float)((v + 1) * (c + 1)) * 0.37f);
            }
        }
        TKM_AUDIT_REQUIRE(tkm_audit_write_node_weights(rt, emb_nid, emb_before, NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, emb_nid, emb_before, NULL, NULL, NULL, 1));

        int qin = 0, qout = 0, qt = 0, gs = 0;
        tkm_st_node_quant_info(rt, w4_nid, &qt, &gs, &qin, &qout);
        size_t nw = (size_t)qout * (size_t)(qin / 8);
        size_t ng = (size_t)qout * (size_t)(qin / gs);
        uint32_t *q4_b = (uint32_t*)malloc(nw * sizeof(uint32_t));
        uint32_t *q4_a = (uint32_t*)malloc(nw * sizeof(uint32_t));
        uint16_t *sc_b = (uint16_t*)malloc(ng * sizeof(uint16_t));
        uint16_t *sc_a = (uint16_t*)malloc(ng * sizeof(uint16_t));
        uint8_t  *zp_b = (uint8_t*)malloc(ng);
        uint8_t  *zp_a = (uint8_t*)malloc(ng);
        tkm_st_read_w4a16_node(rt, w4_nid, q4_b, sc_b, zp_b);

        int32_t toks[B * S], lbls[B * S];
        for (int b = 0; b < B; b++) {
            for (int s = 0; s < S; s++) {
                toks[b * S + s] = (b * 5 + s) % 16;
                lbls[b * S + s] = (b * 5 + s + 1) % 16;
            }
        }
        float loss0 = tkm_runtime_step_tokens(rt, toks, lbls, 1.5e-2f);
        float loss_last = loss0;
        for (int st = 1; st < 40; st++) {
            loss_last = tkm_runtime_step_tokens(rt, toks, lbls, 1.5e-2f);
        }

        TKM_AUDIT_REQUIRE(tkm_audit_read_node_weights(rt, emb_nid, emb_after, NULL, NULL, NULL, 1));
        tkm_st_read_w4a16_node(rt, w4_nid, q4_a, sc_a, zp_a);
        int frozen_diff = (memcmp(emb_before, emb_after, 32 * 64 * sizeof(float)) != 0) ||
                          (memcmp(q4_b, q4_a, nw * sizeof(uint32_t)) != 0) ||
                          (memcmp(sc_b, sc_a, ng * sizeof(uint16_t)) != 0) ||
                          (memcmp(zp_b, zp_a, ng) != 0);

        if (frozen_diff || !isfinite(loss0) || !isfinite(loss_last) || loss_last >= loss0 * 0.45f) {
            printf("  [L2.6 QLoRA Freeze/Conv FAIL] frozen_diff=%d loss %.4f -> %.4f\n",
                   frozen_diff, loss0, loss_last);
            fails++;
        } else if (verbose) {
            printf("  [L2.6 QLoRA Freeze+Conv PASS] 40-step loss %.4f -> %.4f | Base/Embedding 0-bit mutated\n",
                   loss0, loss_last);
        }

        free(emb_before); free(emb_after);
        free(q4_b); free(q4_a); free(sc_b); free(sc_a); free(zp_b); free(zp_a);
        tkm_runtime_free(rt);
    }

    return fails;
}

static int test_2_7_v7_1_softcap_window_and_chunked_ce(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. GQA Attention SoftCap + Sliding Window (hd=64 & hd=128) GPU vs FP64 Reference (Fwd + Bwd) */
    {
        static const struct { const char *tag; const char *dsl; int d_in; int d_out; } gqa_cases[2] = {
            { "hd=64 SoftCap+Window",
              "input: 1x8x128\nflow:\n"
              "  a: RMSNorm(1e-6) -> { q: FC(128, bias=false)->QKNorm(1e-6, d=64)->RoPE, k: FC(64, bias=false)->QKNorm(1e-6, d=64)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true, softcap=30.0, window=4) -> FC(128, bias=false)",
              128, 128 },
            { "hd=128 SoftCap+Window",
              "input: 1x8x256\nflow:\n"
              "  a: RMSNorm(1e-6) -> { q: FC(256, bias=false)->QKNorm(1e-6, d=128)->RoPE, k: FC(128, bias=false)->QKNorm(1e-6, d=128)->RoPE, v: FC(128, bias=false) } -> GQA(q=2, kv=1, d=128, causal=true, softcap=25.0, window=5) -> FC(128, bias=false)",
              256, 128 }
        };
        for (int c = 0; c < 2; c++) {
            enum { B = 2, S = 8 };
            TkmRuntime *rt = tkm_audit_compile_dsl(gqa_cases[c].dsl, B, 1, 1, 1, strict_ieee);
            if (!rt) return fails + 1;
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TkmCpuRef ref;
            tkm_cpu_ref_init(&ref, g);
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0));

            int in_n  = B * S * gqa_cases[c].d_in;
            int out_n = B * S * gqa_cases[c].d_out;
            float *x_f = (float*)malloc((size_t)in_n * sizeof(float));
            float *dy_f = (float*)malloc((size_t)out_n * sizeof(float));
            double *x_d = (double*)malloc((size_t)in_n * sizeof(double));
            double *dy_d = (double*)malloc((size_t)out_n * sizeof(double));
            for (int i = 0; i < in_n; i++)  { x_f[i]  = 0.5f * sinf((float)(i + 1) * 0.27f); x_d[i] = x_f[i]; }
            for (int i = 0; i < out_n; i++) { dy_f[i] = 0.4f * cosf((float)(i + 1) * 0.19f); dy_d[i] = dy_f[i]; }

            float loss_dummy = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dy_f, 1, 0x5555u, &loss_dummy));
            tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
            tkm_cpu_ref_backward(&ref, NULL, dy_d);

            int out_nid = g->num_nodes - 1;
            while (out_nid > 0 && g->nodes[out_nid].dead) out_nid--;
            double *y_g = (double*)malloc((size_t)out_n * sizeof(double));
            double *dx_g = (double*)malloc((size_t)in_n * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, out_nid, 0, y_g, (size_t)out_n));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx_g, (size_t)in_n));

            TkmDiffStats sy, sdx;
            tkm_compute_diff_stats(y_g, ref.acts[out_nid], (size_t)out_n, &sy);
            tkm_compute_diff_stats(dx_g, ref.grads[0], (size_t)in_n, &sdx);
            if (!tkm_stats_pass(&sy, 2e-2, 2e-2, 0.999) || !tkm_stats_pass(&sdx, 2e-2, 2e-2, 0.999)) {
                printf("  [L2.7 %s FAIL] fwd(abs=%.2e cos=%.5f) dx(abs=%.2e cos=%.5f)\n",
                       gqa_cases[c].tag, sy.max_abs_err, sy.cosine_sim, sdx.max_abs_err, sdx.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L2.7 %-22s PASS] Fwd cos=%.6f | Bwd dX cos=%.6f (max_rel=%.2e)\n",
                       gqa_cases[c].tag, sy.cosine_sim, sdx.cosine_sim, sdx.max_rel_err);
            }
            free(x_f); free(dy_f); free(x_d); free(dy_d); free(y_g); free(dx_g);
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt);
        }
    }

    /* 2. Fused Chunked LM-Head + SoftmaxCE Parity (Dense FP16 & QLoRA W4A16+LoRA vs Unchunked & FP64 Ref) */
    {
        static const char *dsl_unchunk_fp16 =
            "input: tokens 1x12\nflow:\n  e: Embedding(64, 32)\n  h: FC(64, tie=e, bias=false)\n  l: SoftmaxCE(chunk=999)\n";
        static const char *dsl_chunk_fp16 =
            "input: tokens 1x12\nflow:\n  e: Embedding(64, 32)\n  h: FC(64, tie=e, bias=false)\n  l: SoftmaxCE(chunk=4)\n";
        enum { B = 2, S = 12, ROWS = 24 };
        TkmRuntime *rt_u = tkm_audit_compile_dsl(dsl_unchunk_fp16, B, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_c = tkm_audit_compile_dsl(dsl_chunk_fp16, B, 1, 1, 1, strict_ieee);
        if (!rt_u || !rt_c) return fails + 1;

        tkm_save_safetensors(rt_u, "_v71_chk_fp16.safetensors");
        tkm_load_safetensors(rt_c, "_v71_chk_fp16.safetensors", NULL, 0);
        remove("_v71_chk_fp16.safetensors");

        int arena_reduced = (tkm_runtime_get_graph(rt_c)->nodes[2].out_bytes < tkm_runtime_get_graph(rt_u)->nodes[2].out_bytes);
        int32_t toks[ROWS], lbls[ROWS];
        for (int i = 0; i < ROWS; i++) {
            toks[i] = (i * 5 + 1) % 64;
            lbls[i] = (i % 7 == 6) ? -100 : ((i * 3 + 7) % 64);
        }

        float lu = 0.0f, lc = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt_u, NULL, toks, lbls, &lu));
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt_c, NULL, toks, lbls, &lc));

        float *dEu = (float*)calloc(64 * 32, sizeof(float));
        float *dEc = (float*)calloc(64 * 32, sizeof(float));
        double *dEud = (double*)calloc(64 * 32, sizeof(double));
        double *dEcd = (double*)calloc(64 * 32, sizeof(double));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_grads(rt_u, 1, dEu, NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_read_node_grads(rt_c, 1, dEc, NULL, NULL, NULL));
        for (int i = 0; i < 64 * 32; i++) { dEud[i] = dEu[i]; dEcd[i] = dEc[i]; }

        TkmDiffStats st_de;
        tkm_compute_diff_stats(dEcd, dEud, 64 * 32, &st_de);
        double l_diff = fabs((double)lc - (double)lu);
        if (!arena_reduced || l_diff > 1e-3 || !tkm_stats_pass(&st_de, 5e-3, 5e-3, 0.9999)) {
            printf("  [L2.7 ChunkCE TiedFP16 FAIL] red=%d loss(u=%.5f c=%.5f) dE(abs=%.2e cos=%.6f)\n",
                   arena_reduced, lu, lc, st_de.max_abs_err, st_de.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.7 ChunkCE TiedFP16 PASS] loss=%.5f (diff=%.1e) | dE cos=%.6f | logits %zuB->%zuB\n",
                   lc, l_diff, st_de.cosine_sim,
                   tkm_runtime_get_graph(rt_u)->nodes[2].out_bytes,
                   tkm_runtime_get_graph(rt_c)->nodes[2].out_bytes);
        }
        free(dEu); free(dEc); free(dEud); free(dEcd);
        tkm_runtime_free(rt_u); tkm_runtime_free(rt_c);
    }

    /* 3. Chunked W4A16+LoRA Untied LM-Head + SoftmaxCE Gradient Parity (dX, dA, dB vs FP64) */
    {
        const char *dsl_ql_chk =
            "input: tokens 1x8\nquant: w4a16(group=32)\nlora: r=4, alpha=16\n"
            "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  e: Embedding(64, 32) -> RMSNorm(1e-6)\n"
            "  h: FC(64, quant=w4a16, group=32, lora_r=4, lora_alpha=16, bias=false)\n"
            "  l: SoftmaxCE(chunk=4)\n";
        enum { B = 2, S = 8, ROWS = 16 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_ql_chk, B, 1, 1, 1, strict_ieee);
        if (!rt) return fails + 1;
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        int head_nid = 3;
        float *fA = (float*)malloc(32 * 4 * sizeof(float));
        float *fB = (float*)malloc(4 * 64 * sizeof(float));
        for (int i = 0; i < 32 * 4; i++) fA[i] = 0.25f * sinf((float)i * 0.31f);
        for (int i = 0; i < 4 * 64; i++) fB[i] = 0.20f * cosf((float)i * 0.41f);
        TKM_AUDIT_REQUIRE(tkm_st_write_lora_slice(rt, head_nid, 0, fA, fB));
        free(fA); free(fB);

        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0));

        int32_t toks[ROWS], lbls[ROWS];
        double tok_d[ROWS];
        for (int i = 0; i < ROWS; i++) {
            toks[i] = (i * 3 + 2) % 64;
            tok_d[i] = (double)toks[i];
            lbls[i] = (i == 5 || i == 13) ? -100 : ((i * 7 + 1) % 64);
        }
        float loss_gpu = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt, NULL, toks, lbls, &loss_gpu));
        double loss_cpu = tkm_cpu_ref_forward_i32(&ref, tok_d, lbls, 0);
        tkm_cpu_ref_backward_i32(&ref, lbls, NULL);

        float gdA[32 * 4], gdB[4 * 64];
        double gdAd[32 * 4], gdBd[4 * 64];
        TKM_AUDIT_REQUIRE(tkm_audit_read_lora_grads(rt, head_nid, 0, gdA, gdB));
        for (int i = 0; i < 32 * 4; i++) gdAd[i] = gdA[i];
        for (int i = 0; i < 4 * 64; i++) gdBd[i] = gdB[i];

        TkmDiffStats stA, stB;
        tkm_compute_diff_stats(gdAd, ref.params[head_nid].lora_dA[0], 32 * 4, &stA);
        tkm_compute_diff_stats(gdBd, ref.params[head_nid].lora_dB[0], 4 * 64, &stB);
        double l_err = fabs((double)loss_gpu - loss_cpu);
        if (l_err > 2e-2 || !tkm_stats_pass(&stA, 2e-2, 2e-2, 0.999) || !tkm_stats_pass(&stB, 2e-2, 2e-2, 0.999)) {
            printf("  [L2.7 ChunkCE QLoRA vs FP64 FAIL] loss(gpu=%.5f cpu=%.5f) dA(cos=%.5f) dB(cos=%.5f)\n",
                   loss_gpu, loss_cpu, stA.cosine_sim, stB.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.7 ChunkCE QLoRA+Pad PASS] loss=%.5f (vs FP64 %.5f) | dA cos=%.6f | dB cos=%.6f\n",
                   loss_gpu, loss_cpu, stA.cosine_sim, stB.cosine_sim);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    return fails;
}

typedef struct {
    int32_t target_tok;
} AuditGrpoRewardCtx;

static float audit_grpo_target_reward(void *ctx,
                                      const int32_t *prompt_ids, int prompt_len,
                                      const int32_t *comp_ids, int comp_len,
                                      int rollout_idx) {
    (void)prompt_ids; (void)prompt_len; (void)rollout_idx;
    const AuditGrpoRewardCtx *rc = (const AuditGrpoRewardCtx*)ctx;
    if (!comp_ids || comp_len <= 0) return -1.0f;
    int hits = 0;
    for (int i = 0; i < comp_len; i++) {
        if (comp_ids[i] == rc->target_tok) hits++;
    }
    return ((float)hits / (float)comp_len) * 2.0f - 0.5f;
}

/* LoRA gradients span zero and large magnitudes. The worst absolute and
   relative errors can occur on different elements. Require each element
   to meet a bound at its own scale, plus directional agreement. */
static int weighted_lora_grad_pass(const double *got, const double *ref,
                                   size_t n, const TkmDiffStats *st) {
    if (!n || !got || !ref || st->samples != n || st->has_nan_or_inf ||
        !isfinite(st->cosine_sim) || st->cosine_sim < 0.999) return 0;
    int nonzero = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!tkm_audit_close(got[i], ref[i], fmax(2e-2, 2e-2 * fabs(ref[i])))) return 0;
        if (ref[i] != 0.0) nonzero = 1;
    }
    return nonzero;
}

static int test_2_8_v8_0_dpo_simpo_grpo_and_vlm_calculus(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. VLM Primitives GPU vs FP64 (PosEmbed2D bilinear & bucket, PixelShuffle) */
    if (tkm_audit_part(PART_L2_8_VISION)) {
        fails += verify_dsl_against_cpu_ref(
            "PosEmbed2D(bilinear)->FC",
            "input: 6x6x8\nflow:\n  p: PosEmbed2D(grid=3, mode=bilinear) -> FC(8)",
            2, 1.5e-2, 2.5e-2, 0.999, strict_ieee, verbose);
        fails += verify_dsl_against_cpu_ref(
            "PosEmbed2D(bucket)->FC",
            "input: 6x6x8\nflow:\n  p: PosEmbed2D(grid=3, mode=bucket) -> FC(8)",
            2, 1.5e-2, 2.5e-2, 0.999, strict_ieee, verbose);
        fails += verify_dsl_against_cpu_ref(
            "PixelShuffle(2)->FC",
            "input: 4x4x8\nflow:\n  p: PixelShuffle(2) -> FC(16)",
            2, 1.5e-2, 2.5e-2, 0.999, strict_ieee, verbose);
    }

    /* 2. 3D M-RoPE Explicit Spatial (t,h,w) GPU Fwd+Bwd vs FP64 CPU Reference */
    if (tkm_audit_part(PART_L2_8_MROPE)) {
        const char *dsl_mrope =
            "input: 1x4x64\n"
            "flow:\n"
            "  a: { q: FC(64, bias=false)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12),"
            " k: FC(64, bias=false)->RoPE(mrope_t=8, mrope_h=12, mrope_w=12), v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false)\n";
        enum { B = 2, S = 4, C = 64 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_mrope, B, 1, 1, 1, strict_ieee);
        if (!rt) return fails + 1;
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));

        int32_t coords[B * S * 3] = {
            0,0,0,  1,0,2,  1,1,0,  2,3,1,
            0,1,1,  1,2,0,  2,0,3,  3,1,2
        };
        tkm_runtime_set_mrope_positions(rt, coords, S);
        tkm_cpu_ref_set_mrope_positions(&ref, coords, S);

        float x_f[B * S * C], dout_f[B * S * C];
        double x_d[B * S * C], dout_d[B * S * C];
        for (int i = 0; i < B * S * C; i++) {
            float xv = round_to_fp16_as_f32(0.55f * sinf((float)(i + 1) * 0.31f));
            float dv = round_to_fp16_as_f32(0.45f * cosf((float)(i + 3) * 0.27f));
            x_f[i] = xv; x_d[i] = (double)xv;
            dout_f[i] = dv; dout_d[i] = (double)dv;
        }
        float gl = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 0x2026u, &gl));
        tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dout_d);

        int last_id = g->num_nodes - 1;
        while (last_id > 0 && g->nodes[last_id].dead) last_id--;
        double y_got[B * S * C], dx_got[B * S * C];
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last_id, 0, y_got, (size_t)B * S * C));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, (size_t)B * S * C));
        TkmDiffStats sy, sdx;
        tkm_compute_diff_stats(y_got, ref.acts[last_id], (size_t)B * S * C, &sy);
        tkm_compute_diff_stats(dx_got, ref.grads[0], (size_t)B * S * C, &sdx);
        if (!tkm_stats_pass(&sy, 2e-2, 2e-2, 0.999) || !tkm_stats_pass(&sdx, 2e-2, 2e-2, 0.999)) {
            printf("  [L2.8 3D M-RoPE GPU vs FP64 FAIL] y(abs=%.3e cos=%.5f) dx(abs=%.3e cos=%.5f)\n",
                   sy.max_abs_err, sy.cosine_sim, sdx.max_abs_err, sdx.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.8 3D M-RoPE GPU vs FP64 PASS] yCos=%.6f dxCos=%.6f (MaxAbs=%.2e)\n",
                   sy.cosine_sim, sdx.cosine_sim, sy.max_abs_err > sdx.max_abs_err ? sy.max_abs_err : sdx.max_abs_err);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* 3. Per-Token LogProbs & Weighted LoRA Backward vs FP64 Reference */
    if (tkm_audit_part(PART_L2_8_WEIGHTEDBWD)) {
        const char *dsl_lp =
            "input: tokens 1x8\n"
            "quant: w4a16(group=16)\n"
            "lora: r=4, alpha=16\n"
            "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  emb: Embedding(32, 64)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            /* Global LoRA defaults exclude terminal projections. */
            "  hd: FC(32, bias=false, lora_r=4, lora_alpha=16)\n";
        enum { B = 2, S = 8, V = 32 };
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_lp, B, 1, 1, 1, strict_ieee);
        if (!rt) return fails + 1;
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        int head_nid = g->num_nodes - 1;
        while (head_nid > 0 && g->nodes[head_nid].dead) head_nid--;

        for (int nid = 1; nid < g->num_nodes; nid++) {
            const TkmNode *n = &g->nodes[nid];
            if (n->dead || n->lora_r <= 0) continue;
            int r = 0, ns = 0, sn[3] = {0, 0, 0}, in_d = 0;
            float alpha = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_st_node_lora_info(rt, nid, &r, &alpha, &ns, sn, &in_d));
            for (int s = 0; s < ns; s++) {
                size_t nA = (size_t)in_d * (size_t)r;
                size_t nB = (size_t)r * (size_t)sn[s];
                float *fA = (float*)malloc(nA * sizeof(float));
                float *fB = (float*)malloc(nB * sizeof(float));
                TKM_AUDIT_REQUIRE(fA && fB);
                for (size_t k = 0; k < nA; k++) fA[k] = 0.22f * sinf((float)(k + nid * 5 + s) * 0.37f);
                for (size_t k = 0; k < nB; k++) fB[k] = 0.18f * cosf((float)(k + nid * 3 + s) * 0.41f);
                TKM_AUDIT_REQUIRE(tkm_st_write_lora_slice(rt, nid, s, fA, fB));
                free(fA); free(fB);
            }
        }

        int32_t toks[B * S], lbls[B * S];
        float tok_w[B * S];
        double toks_d[B * S];
        for (int b = 0; b < B; b++) {
            float w = (b == 0) ? 0.7f : -0.4f;
            for (int s = 0; s < S; s++) {
                int idx = b * S + s;
                toks[idx] = (b * 7 + s * 3 + 1) % V;
                toks_d[idx] = (double)toks[idx];
                lbls[idx] = (s < 3) ? -1 : ((toks[idx] + 5) % V);
                tok_w[idx] = (s < 3) ? 0.0f : w;
            }
        }

        float gpu_seq_lp[B], gpu_tok_lp[B * S];
        int gpu_cnt[B];
        int lp_ok = tkm_runtime_eval_logprobs_tokens(rt, toks, lbls, gpu_seq_lp, gpu_cnt, gpu_tok_lp);

        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0));
        tkm_cpu_ref_forward_i32(&ref, toks_d, NULL, 1);

        double cpu_tok_lp[B * S], got_tok_lp[B * S];
        double cpu_seq_lp[B] = {0.0, 0.0}, got_seq_lp[B];
        double dlogits_cpu[B * S * V];
        memset(dlogits_cpu, 0, sizeof(dlogits_cpu));

        for (int r = 0; r < B * S; r++) {
            got_tok_lp[r] = (double)gpu_tok_lp[r];
            if (lbls[r] < 0) {
                cpu_tok_lp[r] = 0.0;
                continue;
            }
            const double *zr = ref.acts[head_nid] + (size_t)r * V;
            double mx = zr[0];
            for (int c = 1; c < V; c++) if (zr[c] > mx) mx = zr[c];
            double sum = 0.0;
            for (int c = 0; c < V; c++) sum += exp(zr[c] - mx);
            double lp = (zr[lbls[r]] - mx) - log(sum);
            cpu_tok_lp[r] = lp;
            cpu_seq_lp[r / S] += lp;
            for (int c = 0; c < V; c++) {
                double p_c = exp(zr[c] - mx) / sum;
                dlogits_cpu[r * V + c] = (p_c - (c == lbls[r] ? 1.0 : 0.0)) * (double)tok_w[r];
            }
        }
        for (int b = 0; b < B; b++) got_seq_lp[b] = (double)gpu_seq_lp[b];

        TkmDiffStats st_tlp, st_slp;
        tkm_compute_diff_stats(got_tok_lp, cpu_tok_lp, B * S, &st_tlp);
        tkm_compute_diff_stats(got_seq_lp, cpu_seq_lp, B, &st_slp);

        tkm_cpu_ref_backward_i32(&ref, NULL, dlogits_cpu);
        int bw_ok = tkm_runtime_backward_weighted_tokens(rt, toks, lbls, tok_w, 1, 0, 0.0f);

        int head_r = 0, head_ns = 0, head_sn[3] = {0}, head_in = 0;
        float head_alpha = 0.0f;
        if (!tkm_st_node_lora_info(rt, head_nid, &head_r, &head_alpha, &head_ns, head_sn, &head_in) ||
            head_r != 4 || head_ns != 1 || head_in != 64 || head_sn[0] != V ||
            !ref.params[head_nid].lora_dA[0] || !ref.params[head_nid].lora_dB[0]) {
            fprintf(stderr, "  [L2.8 WeightedBwd FAIL] expected a 64x4 and 4x32 LoRA head\n");
            tkm_cpu_ref_free(&ref);
            tkm_runtime_free(rt);
            return fails + 1;
        }
        size_t nA = (size_t)head_in * (size_t)head_r;
        size_t nB = (size_t)head_r * (size_t)head_sn[0];
        float *gdA = (float*)malloc(nA * sizeof(float));
        float *gdB = (float*)malloc(nB * sizeof(float));
        double *gdAd = (double*)malloc(nA * sizeof(double));
        double *gdBd = (double*)malloc(nB * sizeof(double));
        TKM_AUDIT_REQUIRE(gdA && gdB && gdAd && gdBd);
        TKM_AUDIT_REQUIRE(tkm_audit_read_lora_grads(rt, head_nid, 0, gdA, gdB));
        for (size_t i = 0; i < nA; i++) gdAd[i] = gdA[i];
        for (size_t i = 0; i < nB; i++) gdBd[i] = gdB[i];
        TkmDiffStats stA, stB;
        tkm_compute_diff_stats(gdAd, ref.params[head_nid].lora_dA[0], nA, &stA);
        tkm_compute_diff_stats(gdBd, ref.params[head_nid].lora_dB[0], nB, &stB);
        int grad_a_ok = weighted_lora_grad_pass(gdAd, ref.params[head_nid].lora_dA[0], nA, &stA);
        int grad_b_ok = weighted_lora_grad_pass(gdBd, ref.params[head_nid].lora_dB[0], nB, &stB);
        free(gdA); free(gdB); free(gdAd); free(gdBd);

        if (!lp_ok || !bw_ok || gpu_cnt[0] != 5 || gpu_cnt[1] != 5 ||
            !tkm_stats_pass(&st_tlp, 3e-2, 2e-2, 0.9999) ||
            !tkm_stats_pass(&st_slp, 1e-1, 2e-2, 0.9999) || !grad_a_ok || !grad_b_ok) {
            printf("  [L2.8 LogProb/WeightedBwd FAIL] lp=(%d,%d) count=(%d,%d) tlpAbs=%.2e slpAbs=%.2e\n",
                   lp_ok, bw_ok, gpu_cnt[0], gpu_cnt[1], st_tlp.max_abs_err, st_slp.max_abs_err);
            printf("    dA[%zu] maxAbs=%.4g maxRel=%.4g cos=%.8f got=%.6g ref=%.6g\n",
                   stA.samples, stA.max_abs_err, stA.max_rel_err, stA.cosine_sim, stA.worst_got, stA.worst_ref);
            printf("    dB[%zu] maxAbs=%.4g maxRel=%.4g cos=%.8f got=%.6g ref=%.6g\n",
                   stB.samples, stB.max_abs_err, stB.max_rel_err, stB.cosine_sim, stB.worst_got, stB.worst_ref);
            fails++;
        } else if (verbose) {
            printf("  [L2.8 LogProb+WeightedBwd PASS] LogP MaxAbs=%.2e | Signed (+/-) LoRA dA[%zu]=%.6f dB[%zu]=%.6f\n",
                   st_tlp.max_abs_err, nA, stA.cosine_sim, nB, stB.cosine_sim);
        }
        tkm_cpu_ref_free(&ref);
        tkm_runtime_free(rt);
    }

    /* 4. Single-Base DPO (log2 step0 + margin growth + 0-bit W4A16 Freeze) & SimPO Convergence */
    if (tkm_audit_part(PART_L2_8_DPO)) {
        const char *dsl_align =
            "input: tokens 1x10\n"
            "quant: w4a16(group=16)\n"
            "lora: r=4, alpha=16\n"
            "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  emb: Embedding(32, 64)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  norm: RMSNorm(1e-5)\n"
            "  hd: FC(32, tie=emb, bias=false)\n";
        enum { B = 2, S = 10 };
        int32_t c_toks[B * S] = {
            1, 2, 3, 4,  5,  6,  7,  8,  9,  0,
            2, 3, 4, 5, 10, 11, 12, 13, 14,  0
        };
        int32_t c_lbls[B * S] = {
           -1,-1,-1, 5,  6,  7,  8,  9, -1, -1,
           -1,-1,-1,10, 11, 12, 13, 14, -1, -1
        };
        int32_t r_toks[B * S] = {
            1, 2, 3, 4, 20, 21, 22, 23, 24,  0,
            2, 3, 4, 5, 25, 26, 27, 28, 29,  0
        };
        int32_t r_lbls[B * S] = {
           -1,-1,-1,20, 21, 22, 23, 24, -1, -1,
           -1,-1,-1,25, 26, 27, 28, 29, -1, -1
        };

        /* DPO test */
        TkmRuntime *rt_dpo = tkm_audit_compile_dsl(dsl_align, B, 1, 1, 1, strict_ieee);
        const TkmGraph *gd = tkm_runtime_get_graph(rt_dpo);
        int w4_nid = -1;
        for (int i = 1; i < gd->num_nodes; i++) {
            int qt = 0, gs = 0, id = 0, od = 0;
            if (!gd->nodes[i].dead && tkm_st_node_quant_info(rt_dpo, i, &qt, &gs, &id, &od) && qt == TKM_QUANT_W4A16) {
                w4_nid = i; break;
            }
        }
        int qt = 0, gs = 0, qin = 0, qout = 0;
        tkm_st_node_quant_info(rt_dpo, w4_nid, &qt, &gs, &qin, &qout);
        size_t nw = (size_t)qout * (size_t)(qin / 8), ng = (size_t)qout * (size_t)(qin / gs);
        uint32_t *q4_b = (uint32_t*)malloc(nw * sizeof(uint32_t)), *q4_a = (uint32_t*)malloc(nw * sizeof(uint32_t));
        uint16_t *sc_b = (uint16_t*)malloc(ng * sizeof(uint16_t)), *sc_a = (uint16_t*)malloc(ng * sizeof(uint16_t));
        uint8_t  *zp_b = (uint8_t*)malloc(ng), *zp_a = (uint8_t*)malloc(ng);
        tkm_st_read_w4a16_node(rt_dpo, w4_nid, q4_b, sc_b, zp_b);

        TkmDpoCfg dcfg = tkm_dpo_cfg_default();
        dcfg.beta = 0.2f;
        float m0 = 0.0f, m_last = 0.0f;
        float l0 = tkm_runtime_step_dpo_tokens(rt_dpo, c_toks, c_lbls, r_toks, r_lbls, &dcfg, 8e-3f, &m0);
        float l_last = l0;
        for (int st = 1; st < 20; st++) {
            l_last = tkm_runtime_step_dpo_tokens(rt_dpo, c_toks, c_lbls, r_toks, r_lbls, &dcfg, 8e-3f, &m_last);
        }
        tkm_st_read_w4a16_node(rt_dpo, w4_nid, q4_a, sc_a, zp_a);
        int base_frozen = (memcmp(q4_b, q4_a, nw * sizeof(uint32_t)) == 0) &&
                          (memcmp(sc_b, sc_a, ng * sizeof(uint16_t)) == 0) &&
                          (memcmp(zp_b, zp_a, ng) == 0);
        double log2_err = fabs((double)l0 - log(2.0));
        if (!base_frozen || log2_err > 2e-2 || fabs((double)m0) > 2e-2 ||
            !isfinite(l_last) || l_last >= l0 * 0.5f || m_last <= m0 + 0.5f) {
            printf("  [L2.8 Single-Base DPO FAIL] l0=%.5f(err=%.2e) m0=%.4f -> l=%.5f m=%.4f frozen=%d\n",
                   l0, log2_err, m0, l_last, m_last, base_frozen);
            fails++;
        } else if (verbose) {
            printf("  [L2.8 Single-Base DPO PASS] Step0=log(2) (%.5f, err=%.1e) | 20-step loss->%.4f margin->+%.3f | W4A16 0-bit frozen\n",
                   l0, log2_err, l_last, m_last);
        }
        free(q4_b); free(q4_a); free(sc_b); free(sc_a); free(zp_b); free(zp_a);
        tkm_runtime_free(rt_dpo);

        /* SimPO test (reference_free=1) */
        TkmRuntime *rt_simpo = tkm_audit_compile_dsl(dsl_align, B, 1, 1, 1, strict_ieee);
        TkmDpoCfg scfg = tkm_dpo_cfg_default();
        scfg.reference_free = 1;
        scfg.beta = 2.0f;
        scfg.simpo_gamma = 0.5f;
        float sm0 = 0.0f, sm_last = 0.0f;
        float sl0 = tkm_runtime_step_dpo_tokens(rt_simpo, c_toks, c_lbls, r_toks, r_lbls, &scfg, 5e-3f, &sm0);
        float sl_last = sl0;
        for (int st = 1; st < 20; st++) {
            sl_last = tkm_runtime_step_dpo_tokens(rt_simpo, c_toks, c_lbls, r_toks, r_lbls, &scfg, 5e-3f, &sm_last);
        }
        if (!isfinite(sl0) || !isfinite(sl_last) || sl_last >= sl0 * 0.6f || sm_last <= sm0 + 0.3f) {
            printf("  [L2.8 SimPO Convergence FAIL] loss %.4f -> %.4f | margin %.4f -> %.4f\n",
                   sl0, sl_last, sm0, sm_last);
            fails++;
        } else if (verbose) {
            printf("  [L2.8 SimPO Ref-Free PASS] 20-step loss %.4f -> %.4f | margin %.3f -> +%.3f\n",
                   sl0, sl_last, sm0, sm_last);
        }
        tkm_runtime_free(rt_simpo);
    }

    /* 5. Online GRPO Group Rollout + Reward Callback + LogProb Shift + W4A16 Immutability */
    if (tkm_audit_part(PART_L2_8_GRPO)) {
        const char *dsl_grpo =
            "input: tokens 1x8\n"
            "quant: w4a16(group=16)\n"
            "lora: r=4, alpha=16\n"
            "optimizer: adamw(grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  emb: Embedding(8, 64)\n"
            "  a: { b: RMSNorm(1e-5) -> { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) }"
            " -> GQA(q=1, kv=1, d=64, causal=true) -> FC(64, bias=false), s: Identity } -> Add\n"
            "  norm: RMSNorm(1e-5)\n"
            "  hd: FC(8, tie=emb, bias=false)\n";
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl_grpo, 1, 1, 1, 1, strict_ieee);
        const TkmGraph *gg = tkm_runtime_get_graph(rt);
        int w4_nid = -1;
        for (int i = 1; i < gg->num_nodes; i++) {
            int qt = 0, gs = 0, id = 0, od = 0;
            if (!gg->nodes[i].dead && tkm_st_node_quant_info(rt, i, &qt, &gs, &id, &od) && qt == TKM_QUANT_W4A16) {
                w4_nid = i; break;
            }
        }
        int qt = 0, gs = 0, qin = 0, qout = 0;
        tkm_st_node_quant_info(rt, w4_nid, &qt, &gs, &qin, &qout);
        size_t nw = (size_t)qout * (size_t)(qin / 8);
        uint32_t *q4_b = (uint32_t*)malloc(nw * sizeof(uint32_t)), *q4_a = (uint32_t*)malloc(nw * sizeof(uint32_t));
        tkm_st_read_w4a16_node(rt, w4_nid, q4_b, NULL, NULL);

        int32_t prompt[4] = { 1, 2, 3, 4 };
        int32_t target_probe_toks[8] = { 1, 2, 3, 4, 7, 7, 0, 0 };
        int32_t target_probe_lbls[8] = { -1, -1, -1, 7, 7, -1, -1, -1 };
        float lp_before = 0.0f, lp_after = 0.0f;
        tkm_runtime_eval_logprobs_tokens(rt, target_probe_toks, target_probe_lbls, &lp_before, NULL, NULL);

        TkmGrpoCfg gcfg = tkm_grpo_cfg_default();
        gcfg.group_size = 8;
        gcfg.max_new_tokens = 2;
        gcfg.ppo_epochs = 2;
        gcfg.kl_beta = 0.01f;
        gcfg.rollout_sample.temperature = 1.1f;
        gcfg.rollout_sample.top_k = 8;
        gcfg.rollout_sample.top_p = 1.0f;
        gcfg.rollout_sample.seed = 2026ULL;
        AuditGrpoRewardCtx rctx = { 7 };

        float r0 = 0.0f, r_max = -1e9f, obj_last = 0.0f;
        for (int st = 0; st < 24; st++) {
            float mr = 0.0f;
            obj_last = tkm_runtime_step_grpo_tokens(rt, prompt, 4, &gcfg, audit_grpo_target_reward, &rctx, 1.0e-2f, &mr);
            if (st == 0) r0 = mr;
            if (mr > r_max) r_max = mr;
        }
        tkm_runtime_eval_logprobs_tokens(rt, target_probe_toks, target_probe_lbls, &lp_after, NULL, NULL);
        tkm_st_read_w4a16_node(rt, w4_nid, q4_a, NULL, NULL);
        int frozen_ok = (memcmp(q4_b, q4_a, nw * sizeof(uint32_t)) == 0);

        if (!frozen_ok || !isfinite(obj_last) || !isfinite(lp_after) || lp_after <= lp_before) {
            printf("  [L2.8 Online GRPO FAIL] frozen=%d obj=%.4f r0=%.3f rmax=%.3f target_lp %.3f->%.3f\n",
                   frozen_ok, obj_last, r0, r_max, lp_before, lp_after);
            fails++;
        } else if (verbose) {
            printf("  [L2.8 Online GRPO PASS] G=8 PPO+KL rollout reward %.3f->peak %.3f | target logP %.2f->%.2f | W4A16 frozen\n",
                   r0, r_max, lp_before, lp_after);
        }
        free(q4_b); free(q4_a);
        tkm_runtime_free(rt);
    }

    return fails;
}

static int test_2_9_v9_0_embedding_pooling_invariants(int strict_ieee, int verbose) {
    int fails = 0;
    const char *dsl =
        "input: tokens 1x4\nflow:\n"
        "  emb: Embedding(vocab=64, dim=128)\n"
        "  blk: {\n"
        "    branch: RMSNorm(1e-5) -> { q: FC(128, bias=false)->RoPE, k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=2, kv=1, d=64, causal=true) -> FC(128, bias=false)\n"
        "    skip: Identity\n"
        "  } -> Add\n"
        "  hd: RMSNorm(1e-5) -> FC(64, bias=false)\n";
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, strict_ieee);
    if (!rt) return 1;
    tkm_runtime_enable_kv_cache_ex(rt, 32, TKM_KV_FP16);

    int H = tkm_runtime_hidden_dim(rt);
    const int32_t seq[9] = { 4, 15, 22, 31, 8, 45, 19, 60, 12 };
    const int32_t single[1] = { 27 };
    float raw_mean[128], norm_mean[128], one_mean[128], one_last[128];

    int ok = (H == 128) &&
             tkm_runtime_embed_tokens(rt, seq, 9, TKM_EMBED_POOL_MEAN, 0, raw_mean, 128) &&
             tkm_runtime_embed_tokens(rt, seq, 9, TKM_EMBED_POOL_MEAN, 1, norm_mean, 128) &&
             tkm_runtime_embed_tokens(rt, single, 1, TKM_EMBED_POOL_MEAN, 1, one_mean, 128) &&
             tkm_runtime_embed_tokens(rt, single, 1, TKM_EMBED_POOL_LAST, 1, one_last, 128);

    double sq_raw = 0.0, sq_norm = 0.0;
    for (int d = 0; d < 128; d++) {
        sq_raw  += (double)raw_mean[d] * (double)raw_mean[d];
        sq_norm += (double)norm_mean[d] * (double)norm_mean[d];
    }
    double l2_raw = sqrt(sq_raw), l2_norm = sqrt(sq_norm);
    double max_scale_err = 0.0, max_single_err = 0.0;
    for (int d = 0; d < 128; d++) {
        double exp_n = (double)raw_mean[d] / sqrt(sq_raw + 1e-12);
        double es = fabs((double)norm_mean[d] - exp_n);
        double e1 = fabs((double)one_mean[d] - (double)one_last[d]);
        max_scale_err = tkm_audit_max_error(max_scale_err, es);
        max_single_err = tkm_audit_max_error(max_single_err, e1);
    }

    int bad_cap = tkm_runtime_embed_tokens(rt, seq, 9, TKM_EMBED_POOL_LAST, 1, raw_mean, 32) ||
                  tkm_runtime_embed_tokens(rt, seq, 0, TKM_EMBED_POOL_LAST, 1, raw_mean, 128) ||
                  (tkm_kv_snapshot_num_tokens(NULL) != 0);

    if (!ok || bad_cap || fabs(l2_norm - 1.0) > 1e-5 || max_scale_err > 1e-5 || max_single_err > 1e-5) {
        printf("  [L2.9 Embed Invariants FAIL] ok=%d bad=%d l2=(%.6f->%.6f) scaleErr=%.2e singleErr=%.2e\n",
               ok, bad_cap, l2_raw, l2_norm, max_scale_err, max_single_err);
        fails++;
    } else if (verbose) {
        printf("  [L2.9 Embed Invariants PASS] ||mean||=%.6f -> ||L2||=%.6f | 1-tok MEAN==LAST (diff=%.2e)\n",
               l2_raw, l2_norm, max_single_err);
    }

    tkm_runtime_free(rt);
    return fails;
}

/* The reference and candidate must both be useful before applying a tolerance. */
static int audit_numeric_controls(void) {
    const double clean[] = {0.0, 1.0}, bad[] = {0.0, NAN}, inf[] = {INFINITY, 1.0};
    const double *pairs[][2] = {{clean, bad}, {bad, clean}, {clean, inf}, {inf, clean}};
    TkmDiffStats st;
    int fails = 0;
    tkm_compute_diff_stats(clean, clean, 2, &st);
    if (!tkm_stats_pass(&st, 0, 0, 1) || !tkm_audit_close(0.0, 0.0, 0.0)) ++fails;
    if (tkm_stats_pass(&st, INFINITY, 0, 1) || tkm_stats_pass(&st, 0, NAN, 1) ||
        tkm_stats_pass(&st, 0, 0, NAN)) ++fails;
    /* Even identical finite inputs can overflow the squared norm. */
    const double huge[] = {1.0e200};
    tkm_compute_diff_stats(huge, huge, 1, &st);
    if (tkm_stats_pass(&st, 0, 0, 1)) ++fails;
    tkm_compute_diff_stats(clean, NULL, 2, &st);
    if (tkm_stats_pass(&st, 0, 0, 1)) ++fails;
    tkm_compute_diff_stats(NULL, clean, 2, &st);
    if (tkm_stats_pass(&st, 0, 0, 1)) ++fails;
    tkm_compute_diff_stats(clean, clean, 0, &st);
    if (tkm_stats_pass(&st, 0, 0, 1)) ++fails;
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i) {
        tkm_compute_diff_stats(pairs[i][0], pairs[i][1], 2, &st);
        if (tkm_stats_pass(&st, 1, 1, 0)) ++fails;
    }
    const double expected[] = {0, 10}, mixed[] = {0.015, 10.05}, outlier[] = {0.03, 10.05};
    const double zero[] = {0, 0};
    tkm_compute_diff_stats(mixed, expected, 2, &st);
    if (!weighted_lora_grad_pass(mixed, expected, 2, &st)) ++fails;
    tkm_compute_diff_stats(outlier, expected, 2, &st);
    if (weighted_lora_grad_pass(outlier, expected, 2, &st)) ++fails;
    tkm_compute_diff_stats(zero, zero, 2, &st);
    if (weighted_lora_grad_pass(zero, zero, 2, &st)) ++fails;
    if (tkm_audit_close(0, NAN, 1) || tkm_audit_close(INFINITY, INFINITY, 1) ||
        isfinite(tkm_audit_max_error(tkm_audit_max_error(0, NAN), 0))) ++fails;
    if (fails) fprintf(stderr, "[FAIL] Invalid numerical controls: %d\n", fails);
    return fails;
}

int tkm_run_headless_math_audit(int strict_ieee, int verbose) {
    (void)strict_ieee;
    printf("=========================================================================================\n");
    printf("  LAYER 2 (HEADLESS CI): 4TH-ORDER FP64 CALCULUS & ALGEBRAIC INVARIANT VERIFICATION     \n");
    printf("=========================================================================================\n");
    int fails = 0;
    if (tkm_audit_part(PART_L2_CONTROLS)) fails += audit_numeric_controls();
    if (tkm_audit_part(PART_L2_HOST_FD64)) {
        int stage_a = tkm_cpu_ref_self_verify_fd64(verbose);
        if (stage_a > 0) {
            printf("  [Stage A FAIL] %d CPU FP64 reference formula(s) failed 4th-order Richardson FD!\n", stage_a);
            fails += stage_a;
        } else {
            printf("  [Stage A PASS] Sampled CPU reference checks passed.\n");
        }
    }

    /* Headless FP64 3D M-RoPE Equivalence (t==h==w vs 1D RoPE) + Spatial Coords Richardson FD */
    if (tkm_audit_part(PART_L2_HOST_MROPE)) {
        TkmGraph *g1 = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        TkmGraph *g3 = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        tkm_parse_dsl(g1, "input: 1x4x64\nflow:\n  r: RoPE", 1);
        tkm_parse_dsl(g3, "input: 1x4x64\nflow:\n  r: RoPE(mrope_t=8, mrope_h=12, mrope_w=12)", 1);
        tkm_infer_shapes(g1);
        tkm_infer_shapes(g3);
        TkmCpuRef r1, r3;
        tkm_cpu_ref_init(&r1, g1);
        tkm_cpu_ref_init(&r3, g3);
        int32_t eq_c[12] = { 0,0,0, 1,1,1, 2,2,2, 3,3,3 };
        tkm_cpu_ref_set_mrope_positions(&r3, eq_c, 4);
        double xin[256], cot[256];
        for (int i = 0; i < 256; i++) {
            xin[i] = 0.6 * sin((double)(i + 1) * 0.37);
            cot[i] = 0.5 * cos((double)(i + 2) * 0.29);
        }
        tkm_cpu_ref_forward(&r1, xin, NULL, 0);
        tkm_cpu_ref_forward(&r3, xin, NULL, 0);
        tkm_cpu_ref_backward(&r1, NULL, cot);
        tkm_cpu_ref_backward(&r3, NULL, cot);
        TkmDiffStats smf, smb;
        tkm_compute_diff_stats(r3.acts[1], r1.acts[1], 256, &smf);
        tkm_compute_diff_stats(r3.grads[0], r1.grads[0], 256, &smb);

        /* Distinct (t, h, w) coordinates 4th-order Richardson FD on FP64 CPU ref */
        int32_t sp_c[12] = { 0,0,0, 1,0,2, 1,1,1, 2,3,2 };
        tkm_cpu_ref_set_mrope_positions(&r3, sp_c, 4);
        tkm_cpu_ref_forward(&r3, xin, NULL, 0);
        tkm_cpu_ref_backward(&r3, NULL, cot);
        double max_fd = 0.0, h = 1e-5;
        for (int idx = 0; idx < 256; idx += 13) {
            double orig = xin[idx], ana = r3.grads[0][idx], vals[4];
            double shifts[4] = { 2.0 * h, h, -h, -2.0 * h };
            for (int k = 0; k < 4; k++) {
                xin[idx] = orig + shifts[k];
                tkm_cpu_ref_forward(&r3, xin, NULL, 0);
                double dot = 0.0;
                for (int j = 0; j < 256; j++) dot += r3.acts[1][j] * cot[j];
                vals[k] = dot;
            }
            xin[idx] = orig;
            double num = (-vals[0] + 8.0 * vals[1] - 8.0 * vals[2] + vals[3]) / (12.0 * h);
            double rel = fabs(ana - num) / fmax(1.0, fmax(fabs(ana), fabs(num)));
            max_fd = tkm_audit_max_error(max_fd, rel);
        }
        if (smf.max_abs_err > 1e-12 || smb.max_abs_err > 1e-12 || max_fd >= 1e-9) {
            printf("  [Headless M-RoPE FAIL] eq_fwd=%.2e eq_bwd=%.2e fd=%.2e\n",
                   smf.max_abs_err, smb.max_abs_err, max_fd);
            fails++;
        } else if (verbose) {
            printf("  [Headless M-RoPE PASS] (t=h=w)==1D (%.1e) | Spatial 3D FD64 RelErr=%.2e\n",
                   smf.max_abs_err, max_fd);
        }
        tkm_cpu_ref_free(&r1); tkm_cpu_ref_free(&r3);
        tkm_graph_free(g1); tkm_graph_free(g3);
        free(g1); free(g3);
    }

    /* Verify LN null-space, RMSNorm Euler homogeneity, and SoftmaxFocal saturation on pure CPU reference */
    if (tkm_audit_part(PART_L2_HOST_NORM)) {
        TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        TKM_AUDIT_REQUIRE(g != NULL);
        tkm_parse_dsl(g, "input: 1x1x128\nflow:\n  a: LN", 2);
        tkm_optimize_and_bind(g);
        tkm_plan_memory(g);
        TkmCpuRef ref;
        tkm_cpu_ref_init(&ref, g);
        double x[256], dy[256];
        for (int i = 0; i < 256; i++) {
            x[i]  = 2048.0 + ((i & 1) ? 2.0 : -2.0); /* catastrophic-cancellation regime */
            dy[i] = 0.7 * cos((double)(i + 1) * 0.31) - 0.2;
        }
        tkm_cpu_ref_forward(&ref, x, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, dy);
        double sum_dx = 0.0, sum_dx_xh = 0.0, max_err = 0.0;
        for (int c = 0; c < 128; c++) {
            double exp_y = (c & 1) ? (2.0 / sqrt(4.0 + 1e-5)) : (-2.0 / sqrt(4.0 + 1e-5));
            double e = fabs(ref.acts[1][c] - exp_y);
            max_err = tkm_audit_max_error(max_err, e);
            sum_dx    += ref.grads[0][c];
            sum_dx_xh += ref.grads[0][c] * ref.acts[1][c];
        }
        if (max_err > 1e-11 || !tkm_audit_close(sum_dx, 0.0, 1e-11) || !tkm_audit_close(sum_dx_xh, 0.0, 1e-5)) {
            printf("  [Headless Invariant FAIL] LN cancellation/null-space error: y_err=%.2e sum_dx=%.2e sum_dx_xh=%.2e\n",
                   max_err, fabs(sum_dx), fabs(sum_dx_xh));
            fails++;
        } else if (verbose) {
            printf("  [Headless Invariant PASS] LN cancellation (2048+/-2, err=%.2e) & null-space (sum_dx=%.2e, <dx,xh>=%.2e)\n",
                   max_err, fabs(sum_dx), fabs(sum_dx_xh));
        }
        tkm_cpu_ref_free(&ref);
        tkm_graph_free(g);
        free(g);
    }

    /* Verify L2-normalized CPU mean-pool scale invariance */
    if (tkm_audit_part(PART_L2_HOST_POOL)) {
        double a[8] = { 1.25, -0.5, 2.0, 0.75, -1.5, 0.25, 3.0, -2.5 };
        double sq1 = 0.0, sq2 = 0.0;
        for (int i = 0; i < 8; i++) {
            sq1 += a[i] * a[i];
            sq2 += (7.5 * a[i]) * (7.5 * a[i]);
        }
        double n1 = sqrt(sq1), n2 = sqrt(sq2), diff = 0.0;
        for (int i = 0; i < 8; i++) {
            double e = fabs((a[i] / n1) - ((7.5 * a[i]) / n2));
            diff = tkm_audit_max_error(diff, e);
        }
        if (diff > 1e-14) {
            printf("  [Headless Embed L2 FAIL] scale invariance diff=%.2e\n", diff);
            fails++;
        } else if (verbose) {
            printf("  [Headless Embed L2 PASS] Positive-homogeneous L2 normalization verified (diff=%.2e)\n", diff);
        }
    }

    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Layer 2 (Headless) Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}

/* =========================================================================
   Level 2.10: v10.0.0 GGUF 0-ULP Loader, 3D MoE & Multimodal VLM Calculus
   ========================================================================= */
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufTestBuf;

static void gtb_push(GgufTestBuf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 4096;
        while (ncap < b->len + n) ncap *= 2;
        b->buf = (uint8_t*)realloc(b->buf, ncap);
        b->cap = ncap;
    }
    if (n > 0 && src) memcpy(b->buf + b->len, src, n);
    else if (n > 0)   memset(b->buf + b->len, 0, n);
    b->len += n;
}
static void gtb_u32(GgufTestBuf *b, uint32_t v) { gtb_push(b, &v, 4); }
static void gtb_i32(GgufTestBuf *b, int32_t v)  { gtb_push(b, &v, 4); }
static void gtb_u64(GgufTestBuf *b, uint64_t v) { gtb_push(b, &v, 8); }
static void gtb_i64(GgufTestBuf *b, int64_t v)  { gtb_push(b, &v, 8); }
static void gtb_f32(GgufTestBuf *b, float v)    { gtb_push(b, &v, 4); }
static void gtb_str(GgufTestBuf *b, const char *s) {
    size_t n = strlen(s);
    gtb_u64(b, (uint64_t)n);
    gtb_push(b, s, n);
}
static void gtb_kv_str(GgufTestBuf *b, const char *k, const char *v) {
    gtb_str(b, k); gtb_u32(b, 8u); gtb_str(b, v);
}
static void gtb_kv_i64(GgufTestBuf *b, const char *k, int64_t v) {
    gtb_str(b, k); gtb_u32(b, 11u); gtb_i64(b, v);
}
static void gtb_kv_f32(GgufTestBuf *b, const char *k, float v) {
    gtb_str(b, k); gtb_u32(b, 6u); gtb_f32(b, v);
}

static int test_2_10_v10_0_moe_gguf_and_multimodal_grad_calculus(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. GGUF v3 Metadata, Q4_0->W4A16(32) 0-ULP, Q8_0->W8A16(32) 0-ULP, Q4_K & 3D MoE Loader */
    {
        const char *gguf_path = "_tkm_audit_v10_tmp.gguf";
        GgufTestBuf gb = {NULL, 0, 0};
        gtb_push(&gb, "GGUF", 4);
        gtb_u32(&gb, 3u);  /* version 3 */
        gtb_u64(&gb, 7u);  /* 7 tensors */
        gtb_u64(&gb, 6u);  /* 6 metadata entries */

        gtb_kv_str(&gb, "general.architecture", "qwen3moe");
        gtb_kv_i64(&gb, "qwen3moe.embedding_length", 32);
        gtb_kv_f32(&gb, "qwen3moe.rope.freq_base", 1000000.0f);
        gtb_str(&gb, "test.arr_str"); gtb_u32(&gb, 9u); gtb_u32(&gb, 8u); gtb_u64(&gb, 2u);
        gtb_str(&gb, "alpha"); gtb_str(&gb, "beta");
        gtb_str(&gb, "test.arr_i32"); gtb_u32(&gb, 9u); gtb_u32(&gb, 5u); gtb_u64(&gb, 3u);
        gtb_i32(&gb, 7); gtb_i32(&gb, -3); gtb_i32(&gb, 42);
        gtb_str(&gb, "test.arr_f32"); gtb_u32(&gb, 9u); gtb_u32(&gb, 6u); gtb_u64(&gb, 2u);
        gtb_f32(&gb, 1.25f); gtb_f32(&gb, -2.5f);

        uint8_t q4_raw[32 * 18];
        double  q4_ref_kn[32 * 32];
        for (int n = 0; n < 32; n++) {
            uint8_t *blk = q4_raw + n * 18;
            uint16_t dh = 0x3400u; /* 0.25 */
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 16; j++) {
                uint8_t q0 = (uint8_t)((n * 3 + j) & 15);
                uint8_t q1 = (uint8_t)((n * 5 + j + 7) & 15);
                blk[2 + j] = (uint8_t)(q0 | (q1 << 4));
                q4_ref_kn[(size_t)j * 32 + n]        = ((double)q0 - 8.0) * 0.25;
                q4_ref_kn[(size_t)(j + 16) * 32 + n] = ((double)q1 - 8.0) * 0.25;
            }
        }

        uint8_t q8_raw[32 * 34];
        double  q8_ref_kn[32 * 32];
        for (int n = 0; n < 32; n++) {
            uint8_t *blk = q8_raw + n * 34;
            uint16_t dh = 0x3000u; /* 0.125 */
            memcpy(blk, &dh, 2);
            int8_t *qs = (int8_t*)(blk + 2);
            for (int k = 0; k < 32; k++) {
                int8_t qv = (int8_t)(((n * 7 + k * 5) % 121) - 60);
                qs[k] = qv;
                q8_ref_kn[(size_t)k * 32 + n] = (double)qv * 0.125;
            }
        }

        uint8_t q4k_raw[16 * 144];
        double  q4k_ref_kn[256 * 16];
        memset(q4k_raw, 0, sizeof(q4k_raw));
        for (int n = 0; n < 16; n++) {
            uint8_t *blk = q4k_raw + n * 144;
            uint16_t dh = 0x3800u, dmh = 0x3400u; /* d=0.5, dmin=0.25 */
            memcpy(blk, &dh, 2);
            memcpy(blk + 2, &dmh, 2);
            for (int j = 0; j < 4; j++) { blk[4 + j] = 2u; blk[8 + j] = 1u; }
            for (int j = 4; j < 8; j++) { blk[12 + (j - 4)] = 0x12u; }
            for (int i = 0; i < 128; i++) {
                uint8_t lo = (uint8_t)((n + i) & 15);
                uint8_t hi = (uint8_t)((n * 3 + i + 5) & 15);
                blk[16 + i] = (uint8_t)(lo | (hi << 4));
            }
            for (int sub = 0; sub < 4; sub++) {
                const uint8_t *qs = blk + 16 + sub * 32;
                for (int l = 0; l < 32; l++) {
                    q4k_ref_kn[(size_t)(sub * 64 + l) * 16 + n]      = (0.5 * 2.0) * (double)(qs[l] & 15u) - (0.25 * 1.0);
                    q4k_ref_kn[(size_t)(sub * 64 + 32 + l) * 16 + n] = (0.5 * 2.0) * (double)(qs[l] >> 4)  - (0.25 * 1.0);
                }
            }
        }

        float moe_r[2 * 16], moe_g[2 * 16 * 16], moe_u[2 * 16 * 16], moe_d[2 * 16 * 16];
        for (int i = 0; i < 32; i++) moe_r[i] = 0.125f * (float)((i % 7) - 3);
        for (int i = 0; i < 512; i++) {
            moe_g[i] = 0.0625f * (float)(((i * 3) % 9) - 4);
            moe_u[i] = 0.0625f * (float)(((i * 5 + 1) % 9) - 4);
            moe_d[i] = 0.0625f * (float)(((i * 7 + 2) % 9) - 4);
        }

        struct {
            const char *name; int nd; int64_t ne[3]; uint32_t gt; const void *ptr; size_t sz; uint64_t off;
        } ts[7] = {
            { "fc_q4.weight",           2, { 32, 32, 1 },   2u,  q4_raw,  sizeof(q4_raw),  0 },
            { "fc_q8.weight",           2, { 32, 32, 1 },   8u,  q8_raw,  sizeof(q8_raw),  0 },
            { "fc_q4k.weight",          2, { 256, 16, 1 },  12u, q4k_raw, sizeof(q4k_raw), 0 },
            { "m.router.weight",        2, { 16, 2, 1 },    0u,  moe_r,   sizeof(moe_r),   0 },
            { "m.gate_exps.weight",     3, { 16, 16, 2 },   0u,  moe_g,   sizeof(moe_g),   0 },
            { "m.up_exps.weight",       3, { 16, 16, 2 },   0u,  moe_u,   sizeof(moe_u),   0 },
            { "m.down_exps.weight",     3, { 16, 16, 2 },   0u,  moe_d,   sizeof(moe_d),   0 }
        };
        uint64_t cur_off = 0;
        for (int i = 0; i < 7; i++) {
            cur_off = (cur_off + 31ULL) & ~31ULL;
            ts[i].off = cur_off;
            cur_off += (uint64_t)ts[i].sz;
            gtb_str(&gb, ts[i].name);
            gtb_u32(&gb, (uint32_t)ts[i].nd);
            for (int d = 0; d < ts[i].nd; d++) gtb_u64(&gb, (uint64_t)ts[i].ne[d]);
            gtb_u32(&gb, ts[i].gt);
            gtb_u64(&gb, ts[i].off);
        }
        size_t data_base = (gb.len + 31u) & ~(size_t)31u;
        gtb_push(&gb, NULL, data_base - gb.len);
        for (int i = 0; i < 7; i++) {
            size_t want = data_base + (size_t)ts[i].off;
            if (want > gb.len) gtb_push(&gb, NULL, want - gb.len);
            gtb_push(&gb, ts[i].ptr, ts[i].sz);
        }

        FILE *wf = fopen(gguf_path, "wb");
        if (wf) { fwrite(gb.buf, 1, gb.len, wf); fclose(wf); }

        TkmGgufFile *gf = tkm_gguf_open(gguf_path);
        char arch[32] = ""; int64_t emb_l = 0; float rtheta = 0.0f;
        int32_t ai1 = 0; float af1 = 0.0f; size_t sl1 = 0;
        int64_t ne_chk[4] = {0}; int nd_chk = 0, gt_chk = -1;
        int meta_ok = gf &&
            tkm_gguf_get_str(gf, "general.architecture", arch, sizeof(arch)) && !strcmp(arch, "qwen3moe") &&
            tkm_gguf_get_i64(gf, "qwen3moe.embedding_length", &emb_l) && emb_l == 32 &&
            tkm_gguf_get_f32(gf, "qwen3moe.rope.freq_base", &rtheta) && fabsf(rtheta - 1000000.0f) < 1.0f &&
            tkm_gguf_get_arr_len(gf, "test.arr_str") == 2 &&
            !strncmp(tkm_gguf_get_arr_str(gf, "test.arr_str", 1, &sl1), "beta", 4) && sl1 == 4 &&
            tkm_gguf_get_arr_i32(gf, "test.arr_i32", 1, &ai1) && ai1 == -3 &&
            tkm_gguf_get_arr_f32(gf, "test.arr_f32", 1, &af1) && fabsf(af1 + 2.5f) < 1e-6f &&
            tkm_gguf_has_tensor(gf, "m.gate_exps.weight") &&
            tkm_gguf_tensor_info(gf, "m.gate_exps.weight", ne_chk, &nd_chk, &gt_chk) &&
            nd_chk == 3 && ne_chk[0] == 16 && ne_chk[1] == 16 && ne_chk[2] == 2 && gt_chk == 0;
        tkm_gguf_close(gf);

        const char *bad_gguf = "_tkm_audit_bad.gguf";
        FILE *bf = fopen(bad_gguf, "wb");
        if (bf) { fwrite(gb.buf, 1, 40, bf); fclose(bf); }
        TkmGgufFile *bgf = tkm_gguf_open(bad_gguf);
        int guard_ok = (bgf == NULL);
        if (bgf) tkm_gguf_close(bgf);
        remove(bad_gguf);
        free(gb.buf);

        TkmRuntime *rt_q4 = tkm_audit_compile_dsl(
            "input: 1x1x32\nquant: w4a16(group=32)\nflow:\n  fc_q4: FC(32, bias=false)", 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_q8 = tkm_audit_compile_dsl(
            "input: 1x1x32\nquant: w8a16(group=32)\nflow:\n  fc_q8: FC(32, bias=false)", 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_qk = tkm_audit_compile_dsl(
            "input: 1x1x256\nflow:\n  fc_q4k: FC(16, bias=false)", 1, 1, 1, 0, strict_ieee);
        TkmRuntime *rt_moe = tkm_audit_compile_dsl(
            "input: 1x2x16\nflow:\n  m: MoE(experts=2, top_k=2, interm=16, norm_topk=true)", 1, 1, 1, 0, strict_ieee);

        int l_q4  = rt_q4  && tkm_load_gguf(rt_q4,  gguf_path, NULL, 0);
        int l_q8  = rt_q8  && tkm_load_gguf(rt_q8,  gguf_path, NULL, 0);
        int l_qk  = rt_qk  && tkm_load_gguf(rt_qk,  gguf_path, NULL, 0);
        int l_moe = rt_moe && tkm_load_gguf(rt_moe, gguf_path, NULL, 0);

        double max_q4_err = 1.0, max_q8_err = 1.0, max_qk_err = 1.0, max_moe_err = 1.0;
        if (l_q4) {
            TkmCpuRef cref; tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt_q4));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt_q4, 0));
            TkmDiffStats ds; tkm_compute_diff_stats(cref.params[1].W, q4_ref_kn, 32 * 32, &ds);
            max_q4_err = ds.max_abs_err;
            tkm_cpu_ref_free(&cref);
        }
        if (l_q8) {
            TkmCpuRef cref; tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt_q8));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt_q8, 0));
            TkmDiffStats ds; tkm_compute_diff_stats(cref.params[1].W, q8_ref_kn, 32 * 32, &ds);
            max_q8_err = ds.max_abs_err;
            tkm_cpu_ref_free(&cref);
        }
        if (l_qk) {
            TkmCpuRef cref; tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt_qk));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt_qk, 0));
            TkmDiffStats ds; tkm_compute_diff_stats(cref.params[1].W, q4k_ref_kn, 256 * 16, &ds);
            max_qk_err = ds.max_abs_err;
            tkm_cpu_ref_free(&cref);
        }
        if (l_moe) {
            TkmCpuRef cref; tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt_moe));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt_moe, 1));
            float xin[32], got_out[32];
            double dxin[32], got_dout[32];
            for (int i = 0; i < 32; i++) {
                float v = 0.25f * (float)((i % 9) - 4);
                xin[i] = v; dxin[i] = (double)v;
            }
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt_moe, xin, got_out, 32) == (size_t)(32));
            tkm_cpu_ref_forward(&cref, dxin, NULL, 1);
            for (int i = 0; i < 32; i++) got_dout[i] = (double)got_out[i];
            TkmDiffStats ds; tkm_compute_diff_stats(got_dout, cref.acts[1], 32, &ds);
            max_moe_err = ds.max_abs_err;
            tkm_cpu_ref_free(&cref);
        }

        tkm_runtime_free(rt_q4);
        tkm_runtime_free(rt_q8);
        tkm_runtime_free(rt_qk);
        tkm_runtime_free(rt_moe);
        remove(gguf_path);

        /* Also verify 0-ULP Q4_0 -> W4A16(32) with TKM_ST_PERMUTE_ROPE_SPLIT_HALF + 1D TKM_ST_TILE_HEADS */
        int perm_ok = 0;
        {
            const char *p_gguf = "_tkm_audit_v10_perm.gguf";
            GgufTestBuf pb = {NULL, 0, 0};
            float qnorm_src[8] = { 1.f, 2.f, 3.f, 4.f, 10.f, 20.f, 30.f, 40.f }; /* hd=8 split-half */
            gtb_push(&pb, "GGUF", 4); gtb_u32(&pb, 3u); gtb_u64(&pb, 2u); gtb_u64(&pb, 0u);
            gtb_str(&pb, "gq"); gtb_u32(&pb, 2u); gtb_u64(&pb, 32u); gtb_u64(&pb, 32u); gtb_u32(&pb, 2u); gtb_u64(&pb, 0u);
            gtb_str(&pb, "gn"); gtb_u32(&pb, 1u); gtb_u64(&pb, 8u);  gtb_u32(&pb, 0u);  gtb_u64(&pb, 576u);
            size_t db = (pb.len + 31u) & ~(size_t)31u;
            gtb_push(&pb, NULL, db - pb.len);
            gtb_push(&pb, q4_raw, sizeof(q4_raw));
            gtb_push(&pb, qnorm_src, sizeof(qnorm_src));
            FILE *pf = fopen(p_gguf, "wb");
            if (pf) { fwrite(pb.buf, 1, pb.len, pf); fclose(pf); }
            free(pb.buf);

            TkmRuntime *rt_p = tkm_audit_compile_dsl(
                "input: 1x1x32\nquant: w4a16(group=32)\nflow:\n"
                "  q: FC(32, bias=false) -> QKNorm(1e-6, d=8) -> RoPE(d=8)",
                1, 1, 1, 0, strict_ieee);
            TkmSafetensorMapEntry pmap[2] = {
                { "gq", "q.weight",        TKM_ST_TRANSPOSE_2D | TKM_ST_PERMUTE_ROPE_SPLIT_HALF },
                { "gn", "q.qknorm.weight", TKM_ST_TILE_HEADS   | TKM_ST_PERMUTE_ROPE_SPLIT_HALF }
            };
            if (rt_p && tkm_load_gguf(rt_p, p_gguf, pmap, 2)) {
                TkmCpuRef cref; tkm_cpu_ref_init(&cref, tkm_runtime_get_graph(rt_p));
                TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt_p, 0));
                double err_w = 0.0, err_n = 0.0;
                const double exp_n[8] = { 1, 10, 2, 20, 3, 30, 4, 40 };
                for (int h = 0; h < 4; h++) {
                    for (int i = 0; i < 4; i++) {
                        int d0 = h * 8 + 2 * i, d1 = d0 + 1;
                        int s0 = h * 8 + i,     s1 = h * 8 + 4 + i;
                        for (int k = 0; k < 32; k++) {
                            double e0 = fabs(cref.params[1].W[k * 32 + d0] - q4_ref_kn[k * 32 + s0]);
                            double e1 = fabs(cref.params[1].W[k * 32 + d1] - q4_ref_kn[k * 32 + s1]);
                            if (e0 > err_w) err_w = e0;
                            if (e1 > err_w) err_w = e1;
                        }
                    }
                    for (int d = 0; d < 8; d++) {
                        double en = fabs(cref.params[2].w_vec[h * 8 + d] - exp_n[d]);
                        if (en > err_n) err_n = en;
                    }
                }
                perm_ok = (err_w == 0.0 && err_n == 0.0);
                tkm_cpu_ref_free(&cref);
            }
            tkm_runtime_free(rt_p);
            remove(p_gguf);
        }

        if (!meta_ok || !guard_ok || !perm_ok || !l_q4 || !l_q8 || !l_qk || !l_moe ||
            max_q4_err != 0.0 || max_q8_err != 0.0 || max_qk_err > 1e-4 || max_moe_err > 1e-2) {
            printf("  [L2.10 GGUF/MoE FAIL] meta=%d guard=%d perm=%d q4=%.2e q8=%.2e q4k=%.2e moe=%.2e\n",
                   meta_ok, guard_ok, perm_ok, max_q4_err, max_q8_err, max_qk_err, max_moe_err);
            fails++;
        } else if (verbose) {
            printf("  [L2.10 GGUF+3D-MoE PASS] Q4_0->W4A16(32) err=%.1e (0-ULP) | Q8_0->W8A16(32) err=%.1e (0-ULP) | Q4_K=%.1e | 3D-MoE=%.2e\n",
                   max_q4_err, max_q8_err, max_qk_err, max_moe_err);
        }
    }

    /* 2. Multimodal VLM Feature Gradients vs Central FD, Placeholder Isolation & 2-Graph SFT/DPO */
    {
        const char *llm_dsl =
            "input: tokens 1x6\n"
            "lora: r=4, alpha=8\n"
            "optimizer: adamw(beta1=0.9, beta2=0.99, wd=0.0, grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  emb: Embedding(16, 16)\n"
            "  f: { b: RMSNorm(1e-5) -> FC(16, bias=false) -> SiLU, s: Identity } -> Add\n"
            "  hd: FC(16, bias=false) -> SoftmaxCE";
        TkmRuntime *rt = tkm_audit_compile_dsl(llm_dsl, 1, 1, 1, 1, strict_ieee);
        int32_t toks[6]   = { 1, 15, 15, 2, 3, 4 };
        int32_t labels[6] = { -1, -1, 2, 3, 4, 5 };
        float vis[2 * 16];
        for (int i = 0; i < 32; i++) vis[i] = 0.2f * sinf((float)(i + 1) * 0.43f);

        int sok = rt && tkm_runtime_set_multimodal_features(rt, toks, 15, vis, 2);
        float loss0 = 0.0f;
        if (sok) sok = tkm_audit_exec_fwd_bwd_i32(rt, NULL, toks, labels, &loss0);

        float ana_vgrad[32] = {0};
        int gcnt = sok ? tkm_runtime_get_multimodal_grads(rt, ana_vgrad, 32) : 0;

        /* Verify placeholder token ID 15 receives ZERO embedding weight gradient on an unfrozen Embedding graph */
        float max_img_dw = 1.0f, max_txt_dw = 0.0f;
        {
            TkmRuntime *rt_emb = tkm_audit_compile_dsl(
                "input: tokens 1x6\noptimizer: adamw(loss_scale=1.0)\nflow:\n"
                "  emb: Embedding(16, 16) -> FC(16, bias=false) -> SoftmaxCE",
                1, 1, 1, 1, strict_ieee);
            if (rt_emb && tkm_runtime_set_multimodal_features(rt_emb, toks, 15, vis, 2)) {
                float le = 0.0f;
                TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt_emb, NULL, toks, labels, &le));
                float emb_dw[16 * 16] = {0};
                TKM_AUDIT_REQUIRE(tkm_audit_read_node_grads(rt_emb, 1, emb_dw, NULL, NULL, NULL));
                max_img_dw = 0.0f;
                for (int c = 0; c < 16; c++) {
                    float gi = fabsf(emb_dw[15 * 16 + c]);
                    float gt = fabsf(emb_dw[2  * 16 + c]);
                    if (gi > max_img_dw) max_img_dw = gi;
                    if (gt > max_txt_dw) max_txt_dw = gt;
                }
            }
            tkm_runtime_free(rt_emb);
        }

        const float eps_fd = 2e-2f;
        double dot = 0.0, na = 0.0, nn = 0.0;
        for (int i = 0; i < 32 && gcnt == 2; i++) {
            float orig = vis[i], lp = 0.0f, lm = 0.0f;
            vis[i] = orig + eps_fd;
            tkm_runtime_set_multimodal_features(rt, toks, 15, vis, 2);
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt, NULL, toks, labels, &lp));
            vis[i] = orig - eps_fd;
            tkm_runtime_set_multimodal_features(rt, toks, 15, vis, 2);
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_i32(rt, NULL, toks, labels, &lm));
            vis[i] = orig;
            double num = ((double)lp - (double)lm) / (2.0 * (double)eps_fd);
            double ana = (double)ana_vgrad[i];
            dot += ana * num; na += ana * ana; nn += num * num;
        }
        double vcos = (na > 1e-20 && nn > 1e-20) ? (dot / (sqrt(na) * sqrt(nn))) : 0.0;
        tkm_runtime_clear_multimodal_features(rt);

        TkmRuntime *vis_rt = tkm_audit_compile_dsl(
            "input: 1x2x8\noptimizer: adamw(beta1=0.9, beta2=0.99, wd=0.0, loss_scale=1.0)\nflow:\n  p: FC(16)",
            1, 1, 1, 1, strict_ieee);
        float raw_patch[16], vproj[32], vgrad[32];
        for (int i = 0; i < 16; i++) raw_patch[i] = 0.3f * cosf((float)(i + 2) * 0.37f);

        float sft_l0 = 0.0f, sft_lN = 0.0f;
        for (int st = 0; st < 12; st++) {
            TKM_AUDIT_REQUIRE(tkm_runtime_forward(vis_rt, raw_patch, vproj, 32) == (size_t)(32));
            float l = tkm_runtime_step_multimodal_tokens(rt, toks, labels, 15, vproj, 2, 1.5e-2f);
            if (st == 0) sft_l0 = l;
            sft_lN = l;
            if (tkm_runtime_get_multimodal_grads(rt, vgrad, 32) == 2) {
                tkm_runtime_step_with_dout(vis_rt, raw_patch, vgrad, 1e-2f);
            }
        }

        int32_t rej_toks[6]   = { 1, 15, 15, 7, 8, 9 };
        int32_t rej_labels[6] = { -1, -1, 7, 8, 9, 10 };
        TkmDpoCfg dcfg = { 0.2f, 0.0f, 0, 0.0f };
        float m0 = 0.0f, mN = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_runtime_forward(vis_rt, raw_patch, vproj, 32) == (size_t)(32));
        for (int st = 0; st < 8; st++) {
            float m = 0.0f;
            tkm_runtime_step_dpo_multimodal_tokens(rt, toks, labels, rej_toks, rej_labels,
                                                   15, vproj, 2, &dcfg, 1.5e-2f, &m);
            if (st == 0) m0 = m;
            mN = m;
        }

        tkm_runtime_free(vis_rt);
        tkm_runtime_free(rt);

        if (gcnt != 2 || max_img_dw != 0.0f || max_txt_dw <= 0.0f || vcos < 0.995 ||
            !(sft_lN < sft_l0) || !(mN > m0)) {
            printf("  [L2.10 VLM-Grad FAIL] gcnt=%d img_dw=%.2e txt_dw=%.2e cos=%.5f sft=(%.3f->%.3f) dpo_m=(%.3f->%.3f)\n",
                   gcnt, max_img_dw, max_txt_dw, vcos, sft_l0, sft_lN, m0, mN);
            fails++;
        } else if (verbose) {
            printf("  [L2.10 VLM-Grad+SFT+DPO PASS] VisGrad FD cos=%.6f | ImgEmb dW=0.0 | 2-Graph SFT %.3f->%.3f | VLM-DPO margin %.3f->%.3f\n",
                   vcos, sft_l0, sft_lN, m0, mN);
        }
    }

    return fails;
}

static float cross_bf16_input(uint32_t *seed) {
    *seed = 1664525u * *seed + 1013904223u;
    return ((int)(*seed >> 24) - 128) / 256.0f;
}

static int test_2_11_v11_0_crossattn_gdn_moe_qlora_and_mmproj(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. External CrossGQA Encoder-Decoder Forward + Backward + Encoder Context Gradients */
    int has_bf16 = tkm_audit_supports_bf16();
    if (has_bf16 < 0) return 1;
    static const struct {
        int d, q, kv, bf16;
    } cases[] = {
        {64, 7, 13, 0}, {160, 7, 13, 0}, {256, 7, 13, 0},
        // Check both length cutoffs, including the widest eligible head.
        {32, 256, 255, 1}, {32, 256, 257, 1},
        {64, 255, 256, 1}, {64, 256, 256, 1}
    };
    for (size_t wi = 0; wi < sizeof(cases) / sizeof(cases[0]); ++wi) {
        int B = 2, S_q = cases[wi].q, C_q = 64, S_kv = cases[wi].kv, C_ctx = 96;
        int bf16 = cases[wi].bf16 && has_bf16;
        char dsl[192];
        snprintf(dsl, sizeof(dsl), "dtype: %s\ninput: 1x%dx64\nflow:\n"
                 "  x: CrossGQA(q=2, kv=1, d=%d, ctx_dim=96)",
                 bf16 ? "bf16" : "fp16", S_q, cases[wi].d);
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 1, strict_ieee);
        if (!rt) {
            fails++;
        } else {
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, g);
            TkmCpuNodeParams *p = &cref.params[1];
            TKM_AUDIT_REQUIRE(tkm_audit_pull_node_params(rt, 1, p, 0));
            for (int c = 0; c < p->bias_elems; c++) p->bias[c] = 0.08 * sin((double)(c + 1) * 0.37);
            TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, 1, p));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1));

            size_t x_len = (size_t)B * S_q * C_q;
            size_t c_len = (size_t)B * S_kv * C_ctx;
            float  *xf = (float*)malloc(x_len * sizeof(float));
            double *xd = (double*)malloc(x_len * sizeof(double));
            float  *cf = (float*)malloc(c_len * sizeof(float));
            double *cd = (double*)malloc(c_len * sizeof(double));
            float  *df = (float*)malloc(x_len * sizeof(float));
            double *dd = (double*)malloc(x_len * sizeof(double));
            // A fixed grid keeps the new BF16 inputs exactly representable
            // in both references, with independent values on adjacent rows.
            uint32_t seed = 0x29b30241u;
            for (size_t i = 0; i < x_len; i++) {
                float v = bf16 ? cross_bf16_input(&seed) :
                           round_to_fp16_as_f32(0.45f * sinf((float)(i + 1) * 0.31f));
                xf[i] = v; xd[i] = (double)v;
                float dv = bf16 ? cross_bf16_input(&seed) :
                           round_to_fp16_as_f32(0.35f * cosf((float)(i + 3) * 0.27f));
                df[i] = dv; dd[i] = (double)dv;
            }
            for (size_t i = 0; i < c_len; i++) {
                float v = bf16 ? cross_bf16_input(&seed) :
                           round_to_fp16_as_f32(0.40f * cosf((float)(i + 2) * 0.23f));
                cf[i] = v; cd[i] = (double)v;
            }

            TKM_AUDIT_REQUIRE(tkm_runtime_set_cross_context(rt, cf, S_kv, C_ctx));
            tkm_cpu_ref_set_cross_context(&cref, cd, S_kv, C_ctx);

            float gloss = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, xf, NULL, df, 1, 7u, &gloss));
            tkm_cpu_ref_forward(&cref, xd, NULL, 0);
            tkm_cpu_ref_backward(&cref, NULL, dd);

            double *yg  = (double*)malloc(x_len * sizeof(double));
            double *dxg = (double*)malloc(x_len * sizeof(double));
            float  *dcf = (float*)calloc(c_len, sizeof(float));
            double *dcd = (double*)malloc(c_len * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 1, 0, yg, x_len));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dxg, x_len));
            TKM_AUDIT_REQUIRE(tkm_runtime_get_cross_context_grads(rt, dcf, c_len));
            for (size_t i = 0; i < c_len; i++) dcd[i] = (double)dcf[i];

            TkmDiffStats sy, sdx, sdc;
            tkm_compute_diff_stats(yg,  cref.acts[1],    x_len, &sy);
            tkm_compute_diff_stats(dxg, cref.grads[0],   x_len, &sdx);
            tkm_compute_diff_stats(dcd, cref.cross_dctx, c_len, &sdc);
            if (!tkm_stats_pass(&sy, 2e-2, 3e-2, 0.999) ||
                !tkm_stats_pass(&sdx, 3e-2, 4e-2, 0.998) ||
                !tkm_stats_pass(&sdc, 3e-2, 4e-2, 0.998)) {
                printf("  [L2.11 CrossGQA ExtCtx FAIL] %s d=%d q=%d kv=%d FwdCos=%.5f dXCos=%.5f dCtxCos=%.5f\n",
                       bf16 ? "bf16" : "fp16", cases[wi].d, S_q, S_kv,
                       sy.cosine_sim, sdx.cosine_sim, sdc.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L2.11 CrossGQA ExtCtx PASS] %s d=%d q=%d kv=%d FwdCos=%.6f dXCos=%.6f dCtxCos=%.6f\n",
                       bf16 ? "bf16" : "fp16", cases[wi].d, S_q, S_kv,
                       sy.cosine_sim, sdx.cosine_sim, sdc.cosine_sim);
            }
            free(xf); free(xd); free(cf); free(cd); free(df); free(dd);
            free(yg); free(dxg); free(dcf); free(dcd);
            tkm_cpu_ref_free(&cref);
            tkm_runtime_free(rt);
        }
    }

    /* 2. GatedDeltaNet QLoRA (W4A16 + W8A16 + Multi-Chunk T=19) Forward & Backward Parity */
    for (int qi = 0; qi < 2; qi++) {
        const char *qm = (qi == 0) ? "w4a16(group=32)" : "w8a16(group=32)";
        char dsl[256];
        snprintf(dsl, sizeof(dsl),
            "input: 1x19x64\n"
            "quant: %s\n"
            "lora: r=4, alpha=8\n"
            "flow:\n"
            "  g: GatedDeltaNet(heads=2, d=32)", qm);
        int B = 2, T = 19, C = 64;
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 1, strict_ieee);
        if (!rt) { fails++; continue; }
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        TkmCpuRef cref;
        tkm_cpu_ref_init(&cref, g);
        TkmCpuNodeParams *p = &cref.params[1];
        TKM_AUDIT_REQUIRE(tkm_audit_pull_node_params(rt, 1, p, 0));
        for (int s = 0; s < p->lora_slices; s++) {
            size_t nA = (size_t)p->lora_slice_k[s] * p->lora_r;
            size_t nB = (size_t)p->lora_r * p->lora_slice_n[s];
            for (size_t k = 0; k < nA; k++) p->lora_A[s][k] = 0.18 * cos((double)(k + s * 5 + 1) * 0.37);
            for (size_t k = 0; k < nB; k++) p->lora_B[s][k] = 0.14 * sin((double)(k + s * 7 + 3) * 0.29);
        }
        TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, 1, p));
        TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1));

        size_t tot = (size_t)B * T * C;
        float  *xf = (float*)malloc(tot * sizeof(float));
        double *xd = (double*)malloc(tot * sizeof(double));
        float  *df = (float*)malloc(tot * sizeof(float));
        double *dd = (double*)malloc(tot * sizeof(double));
        for (size_t i = 0; i < tot; i++) {
            float v = round_to_fp16_as_f32(0.4f * sinf((float)(i + 1) * 0.23f));
            xf[i] = v; xd[i] = (double)v;
            float dv = round_to_fp16_as_f32(0.3f * cosf((float)(i + 2) * 0.19f));
            df[i] = dv; dd[i] = (double)dv;
        }
        float gloss = 0.0f;
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, xf, NULL, df, 1, 11u, &gloss));
        tkm_cpu_ref_forward(&cref, xd, NULL, 0);
        tkm_cpu_ref_backward(&cref, NULL, dd);

        double *yg  = (double*)malloc(tot * sizeof(double));
        double *dxg = (double*)malloc(tot * sizeof(double));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 1, 0, yg, tot));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dxg, tot));
        TkmDiffStats sy, sdx;
        tkm_compute_diff_stats(yg,  cref.acts[1],  tot, &sy);
        tkm_compute_diff_stats(dxg, cref.grads[0], tot, &sdx);

        int lfail = (!tkm_stats_pass(&sy, 2.5e-2, 3.5e-2, 0.998) ||
                     !tkm_stats_pass(&sdx, 3.5e-2, 4.5e-2, 0.997));
        for (int s = 0; s < 2; s++) {
            size_t nA = (size_t)p->lora_slice_k[s] * p->lora_r;
            size_t nB = (size_t)p->lora_r * p->lora_slice_n[s];
            float  *fdA = (float*)calloc(nA, sizeof(float));
            float  *fdB = (float*)calloc(nB, sizeof(float));
            double *gdA = (double*)malloc(nA * sizeof(double));
            double *gdB = (double*)malloc(nB * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_read_lora_grads(rt, 1, s, fdA, fdB));
            for (size_t k = 0; k < nA; k++) gdA[k] = (double)fdA[k];
            for (size_t k = 0; k < nB; k++) gdB[k] = (double)fdB[k];
            TkmDiffStats sa, sb;
            tkm_compute_diff_stats(gdA, p->lora_dA[s], nA, &sa);
            tkm_compute_diff_stats(gdB, p->lora_dB[s], nB, &sb);
            if (!tkm_stats_pass(&sa, 4e-2, 5e-2, 0.997) || !tkm_stats_pass(&sb, 4e-2, 5e-2, 0.997)) lfail = 1;
            free(fdA); free(fdB); free(gdA); free(gdB);
        }
        if (lfail) {
            printf("  [L2.11 GDN-QLoRA %s FAIL] FwdCos=%.5f dXCos=%.5f\n", qm, sy.cosine_sim, sdx.cosine_sim);
            fails++;
        } else if (verbose) {
            printf("  [L2.11 GDN-QLoRA %-16s PASS] FwdCos=%.6f dXCos=%.6f\n", qm, sy.cosine_sim, sdx.cosine_sim);
        }
        free(xf); free(xd); free(df); free(dd); free(yg); free(dxg);
        tkm_cpu_ref_free(&cref);
        tkm_runtime_free(rt);
    }

    /* 3. MoE QLoRA + Shared Expert (W4A16 + SharedGate + Exact Router dX) Parity */
    {
        const char *dsl =
            "input: 1x5x64\n"
            "quant: w4a16(group=32)\n"
            "lora: r=4, alpha=8\n"
            "flow:\n"
            "  m: MoE(experts=4, top_k=2, interm=64, shared_interm=32, shared_gate=true, norm_topk=true)";
        int B = 2, S_len = 5, C = 64;
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 1, strict_ieee);
        if (!rt) {
            fails++;
        } else {
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, g);
            TkmCpuNodeParams *p = &cref.params[1];
            TKM_AUDIT_REQUIRE(tkm_audit_pull_node_params(rt, 1, p, 0));
            for (int s = 0; s < p->lora_slices; s++) {
                size_t nA = (size_t)p->lora_slice_k[s] * p->lora_r;
                size_t nB = (size_t)p->lora_r * p->lora_slice_n[s];
                for (size_t k = 0; k < nA; k++) p->lora_A[s][k] = 0.16 * cos((double)(k + s * 3 + 1) * 0.41);
                for (size_t k = 0; k < nB; k++) p->lora_B[s][k] = 0.13 * sin((double)(k + s * 9 + 2) * 0.33);
            }
            TKM_AUDIT_REQUIRE(tkm_audit_push_node_params(rt, 1, p));
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1));

            size_t tot = (size_t)B * S_len * C;
            float  *xf = (float*)malloc(tot * sizeof(float));
            double *xd = (double*)malloc(tot * sizeof(double));
            float  *df = (float*)malloc(tot * sizeof(float));
            double *dd = (double*)malloc(tot * sizeof(double));
            for (size_t i = 0; i < tot; i++) {
                float v = round_to_fp16_as_f32(0.45f * sinf((float)(i + 3) * 0.29f));
                xf[i] = v; xd[i] = (double)v;
                float dv = round_to_fp16_as_f32(0.35f * cosf((float)(i + 1) * 0.21f));
                df[i] = dv; dd[i] = (double)dv;
            }
            float gloss = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, xf, NULL, df, 1, 13u, &gloss));
            tkm_cpu_ref_forward(&cref, xd, NULL, 0);
            tkm_cpu_ref_backward(&cref, NULL, dd);

            double *yg  = (double*)malloc(tot * sizeof(double));
            double *dxg = (double*)malloc(tot * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 1, 0, yg, tot));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dxg, tot));
            TkmDiffStats sy, sdx;
            tkm_compute_diff_stats(yg,  cref.acts[1],  tot, &sy);
            tkm_compute_diff_stats(dxg, cref.grads[0], tot, &sdx);
            int mfail = (!tkm_stats_pass(&sy, 3e-2, 4e-2, 0.998) ||
                         !tkm_stats_pass(&sdx, 4e-2, 5e-2, 0.997));
            for (int s = 0; s < 2; s++) {
                size_t nA = (size_t)p->lora_slice_k[s] * p->lora_r;
                size_t nB = (size_t)p->lora_r * p->lora_slice_n[s];
                float  *fdA = (float*)calloc(nA, sizeof(float));
                float  *fdB = (float*)calloc(nB, sizeof(float));
                double *gdA = (double*)malloc(nA * sizeof(double));
                double *gdB = (double*)malloc(nB * sizeof(double));
                TKM_AUDIT_REQUIRE(tkm_audit_read_lora_grads(rt, 1, s, fdA, fdB));
                for (size_t k = 0; k < nA; k++) gdA[k] = (double)fdA[k];
                for (size_t k = 0; k < nB; k++) gdB[k] = (double)fdB[k];
                TkmDiffStats sa, sb;
                tkm_compute_diff_stats(gdA, p->lora_dA[s], nA, &sa);
                tkm_compute_diff_stats(gdB, p->lora_dB[s], nB, &sb);
                if (!tkm_stats_pass(&sa, 4e-2, 5e-2, 0.997) || !tkm_stats_pass(&sb, 4e-2, 5e-2, 0.997)) mfail = 1;
                free(fdA); free(fdB); free(gdA); free(gdB);
            }
            if (mfail) {
                printf("  [L2.11 MoE-QLoRA+Shared FAIL] FwdCos=%.5f dXCos=%.5f\n", sy.cosine_sim, sdx.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L2.11 MoE-QLoRA+Shared PASS] FwdCos=%.6f dXCos=%.6f\n", sy.cosine_sim, sdx.cosine_sim);
            }
            free(xf); free(xd); free(df); free(dd); free(yg); free(dxg);
            tkm_cpu_ref_free(&cref);
            tkm_runtime_free(rt);
        }
    }

    /* 4. Synthetic mmproj.gguf End-to-End Config Parse + ViT Synthesis + GGUF Load + Encode */
    {
        const char *mm_path = "_tkm_audit_v11_mmproj.gguf";
        GgufTestBuf gb = {NULL, 0, 0};
        gtb_push(&gb, "GGUF", 4);
        gtb_u32(&gb, 3u);
        gtb_u64(&gb, 23u); /* 23 tensors */
        gtb_u64(&gb, 9u);  /* 9 metadata KVs */

        gtb_kv_str(&gb, "general.architecture", "clip");
        gtb_kv_str(&gb, "clip.projector_type", "mlp");
        gtb_kv_i64(&gb, "clip.vision.image_size", 16);
        gtb_kv_i64(&gb, "clip.vision.patch_size", 8);
        gtb_kv_i64(&gb, "clip.vision.embedding_length", 64);
        gtb_kv_i64(&gb, "clip.vision.feed_forward_length", 128);
        gtb_kv_i64(&gb, "clip.vision.block_count", 1);
        gtb_kv_i64(&gb, "clip.vision.attention.head_count", 1);
        gtb_kv_i64(&gb, "clip.vision.projection_dim", 32);

        float patch_w[64 * 3 * 8 * 8], patch_b[64], pos_w[4 * 64], post_w[64], post_b[64];
        float mm0_w[32 * 64], mm0_b[32], mm2_w[32 * 32], mm2_b[32];
        float ln_w[64], ln_b[64], qkv_w[64 * 64], qkv_b[64], ffn_u_w[128 * 64], ffn_u_b[128], ffn_d_w[64 * 128];
        for (size_t i = 0; i < sizeof(patch_w) / 4; i++) patch_w[i] = 0.02f * sinf((float)(i + 1) * 0.13f);
        for (int i = 0; i < 64; i++) { patch_b[i] = 0.01f; post_w[i] = 1.0f; post_b[i] = 0.0f; ln_w[i] = 1.0f; ln_b[i] = 0.0f; qkv_b[i] = 0.0f; }
        for (int i = 0; i < 4 * 64; i++) pos_w[i] = 0.01f * cosf((float)i * 0.17f);
        for (int i = 0; i < 32 * 64; i++) mm0_w[i] = 0.05f * sinf((float)(i + 2) * 0.11f);
        for (int i = 0; i < 32; i++) { mm0_b[i] = 0.02f; mm2_b[i] = -0.01f; }
        for (int i = 0; i < 32 * 32; i++) mm2_w[i] = 0.05f * cosf((float)(i + 3) * 0.19f);
        for (int i = 0; i < 64 * 64; i++) qkv_w[i] = 0.04f * sinf((float)(i + 1) * 0.07f);
        for (int i = 0; i < 128 * 64; i++) { ffn_u_w[i] = 0.03f * cosf((float)(i + 1) * 0.09f); ffn_d_w[i] = 0.03f * sinf((float)(i + 2) * 0.05f); }
        for (int i = 0; i < 128; i++) ffn_u_b[i] = 0.0f;

        struct { const char *name; int nd; int64_t ne[4]; const void *ptr; size_t sz; uint64_t off; } ts[23] = {
            { "v.patch_embd.weight",     4, { 8, 8, 3, 64 }, patch_w, sizeof(patch_w), 0 },
            { "v.patch_embd.bias",       1, { 64, 1, 1, 1 }, patch_b, sizeof(patch_b), 0 },
            { "v.position_embd.weight",  2, { 64, 4, 1, 1 }, pos_w,   sizeof(pos_w),   0 },
            { "v.post_ln.weight",        1, { 64, 1, 1, 1 }, post_w,  sizeof(post_w),  0 },
            { "v.post_ln.bias",          1, { 64, 1, 1, 1 }, post_b,  sizeof(post_b),  0 },
            { "mm.0.weight",             2, { 64, 32, 1, 1 }, mm0_w,  sizeof(mm0_w),   0 },
            { "mm.0.bias",               1, { 32, 1, 1, 1 }, mm0_b,   sizeof(mm0_b),   0 },
            { "mm.2.weight",             2, { 32, 32, 1, 1 }, mm2_w,  sizeof(mm2_w),   0 },
            { "mm.2.bias",               1, { 32, 1, 1, 1 }, mm2_b,   sizeof(mm2_b),   0 },
            { "v.blk.0.ln1.weight",      1, { 64, 1, 1, 1 }, ln_w,    sizeof(ln_w),    0 },
            { "v.blk.0.ln1.bias",        1, { 64, 1, 1, 1 }, ln_b,    sizeof(ln_b),    0 },
            { "v.blk.0.attn_q.weight",   2, { 64, 64, 1, 1 }, qkv_w,  sizeof(qkv_w),   0 },
            { "v.blk.0.attn_q.bias",     1, { 64, 1, 1, 1 }, qkv_b,   sizeof(qkv_b),   0 },
            { "v.blk.0.attn_k.weight",   2, { 64, 64, 1, 1 }, qkv_w,  sizeof(qkv_w),   0 },
            { "v.blk.0.attn_k.bias",     1, { 64, 1, 1, 1 }, qkv_b,   sizeof(qkv_b),   0 },
            { "v.blk.0.attn_v.weight",   2, { 64, 64, 1, 1 }, qkv_w,  sizeof(qkv_w),   0 },
            { "v.blk.0.attn_v.bias",     1, { 64, 1, 1, 1 }, qkv_b,   sizeof(qkv_b),   0 },
            { "v.blk.0.attn_out.weight", 2, { 64, 64, 1, 1 }, qkv_w,  sizeof(qkv_w),   0 },
            { "v.blk.0.attn_out.bias",   1, { 64, 1, 1, 1 }, qkv_b,   sizeof(qkv_b),   0 },
            { "v.blk.0.ln2.weight",      1, { 64, 1, 1, 1 }, ln_w,    sizeof(ln_w),    0 },
            { "v.blk.0.ln2.bias",        1, { 64, 1, 1, 1 }, ln_b,    sizeof(ln_b),    0 },
            { "v.blk.0.ffn_up.weight",   2, { 64, 128, 1, 1 }, ffn_u_w, sizeof(ffn_u_w), 0 },
            { "v.blk.0.ffn_down.weight", 2, { 128, 64, 1, 1 }, ffn_d_w, sizeof(ffn_d_w), 0 }
        };
        uint64_t cur_off = 0;
        for (int i = 0; i < 23; i++) {
            cur_off = (cur_off + 31ULL) & ~31ULL;
            ts[i].off = cur_off;
            cur_off += (uint64_t)ts[i].sz;
            gtb_str(&gb, ts[i].name);
            gtb_u32(&gb, (uint32_t)ts[i].nd);
            for (int d = 0; d < ts[i].nd; d++) gtb_u64(&gb, (uint64_t)ts[i].ne[d]);
            gtb_u32(&gb, 0u); /* F32 */
            gtb_u64(&gb, ts[i].off);
        }
        size_t data_base = (gb.len + 31u) & ~(size_t)31u;
        while (gb.len < data_base) { uint8_t z = 0; gtb_push(&gb, &z, 1); }
        for (int i = 0; i < 23; i++) {
            size_t target = data_base + (size_t)ts[i].off;
            while (gb.len < target) { uint8_t z = 0; gtb_push(&gb, &z, 1); }
            gtb_push(&gb, ts[i].ptr, ts[i].sz);
        }
        FILE *fp = fopen(mm_path, "wb");
        if (fp) { fwrite(gb.buf, 1, gb.len, fp); fclose(fp); }
        free(gb.buf);

        HfVisionConfig vcfg;
        int ok = hf_parse_mmproj_gguf_config(mm_path, NULL, &vcfg);
        TkmRuntime *vrt = ok ? hf_compile_and_load_vision_runtime(mm_path, &vcfg, NULL) : NULL;
        float img[16 * 16 * 3], vout[4 * 32];
        for (int i = 0; i < 16 * 16 * 3; i++) img[i] = 0.5f * sinf((float)i * 0.1f);
        size_t got = vrt ? tkm_runtime_forward(vrt, img, vout, 4 * 32) : 0;
        double vnorm = 0.0;
        if (got == 4 * 32) {
            for (int i = 0; i < 4 * 32; i++) {
                if (!isfinite(vout[i])) vnorm = -1e9;
                else vnorm += fabs((double)vout[i]);
            }
        }
        if (vrt) tkm_runtime_free(vrt);
        remove(mm_path);

        if (!ok || got != 4 * 32 || !(vnorm > 0.0) || !vcfg.has_mm_2layer || vcfg.image_seq_len != 4) {
            printf("  [L2.11 mmproj.gguf FAIL] ok=%d got=%zu vnorm=%.3f 2layer=%d seq=%d\n",
                   ok, got, vnorm, vcfg.has_mm_2layer, vcfg.image_seq_len);
            fails++;
        } else if (verbose) {
            printf("  [L2.11 mmproj.gguf PASS] Parsed 2-layer MLP CLIP ViT (seq=%d -> dim=%d, |out|=%.3f)\n",
                   vcfg.image_seq_len, vcfg.text_hidden, vnorm);
        }
    }

    return fails;
}

static int test_2_12_v12_0_diffusion_dit_unet_vae_and_mse_calculus(int strict_ieee, int verbose) {
    int fails = 0;

    /* 1. DiT AdaLN-Zero + CondInput + 2D Spatial CrossGQA(hd=40) + Unpatchify(C=3) + MSELoss vs FP64 */
    {
        const char *dsl =
            "input: 2x2x40\n"
            "optimizer: AdamW(init_scale=1.0)\n"
            "flow:\n"
            "  temb: @input -> TimeEmbed(16) -> FC(40) -> SiLU\n"
            "  cemb: @input -> CondInput(16) -> FC(40)\n"
            "  cond: { a: @temb, b: @cemb } -> Add\n"
            "  ada:  { x: @input, mod: @cond -> SiLU -> FC(80) } -> AdaLN(1e-5)\n"
            "  xa:   CrossGQA(q=1, kv=1, d=40, ctx_dim=32)\n"
            "  gate: { x: Identity, g: @cond -> FC(40) } -> Mul\n"
            "  res:  { a: @input, b: Identity } -> Add\n"
            "  hd:   FC(12) -> Unpatchify(2) -> Conv(c=3, k=3, s=1, p=1) -> MSELoss\n";

        const int B = 2;
        TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 1, strict_ieee);
        if (!rt) {
            printf("  [L2.12 DiT Calculus FAIL] Compile failed\n");
            fails++;
        } else {
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, g);
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1));

            const int in_el  = B * 2 * 2 * 40;
            const int out_el = B * 4 * 4 * 3;
            const int ctx_el = B * 5 * 32;
            const int cnd_el = B * 16;

            float  ts_f[2]  = { 215.0f, 740.0f };
            double ts_d[2]  = { 215.0,  740.0  };
            float  *xin_f = (float*)malloc((size_t)in_el  * sizeof(float));
            double *xin_d = (double*)malloc((size_t)in_el * sizeof(double));
            float  *tgt_f = (float*)malloc((size_t)out_el * sizeof(float));
            double *tgt_d = (double*)malloc((size_t)out_el * sizeof(double));
            float  *ctx_f = (float*)malloc((size_t)ctx_el * sizeof(float));
            double *ctx_d = (double*)malloc((size_t)ctx_el * sizeof(double));
            float  *cnd_f = (float*)malloc((size_t)cnd_el * sizeof(float));
            double *cnd_d = (double*)malloc((size_t)cnd_el * sizeof(double));

            for (int i = 0; i < in_el;  i++) { xin_f[i] = 0.35f * sinf((float)(i + 1) * 0.29f); xin_d[i] = (double)xin_f[i]; }
            for (int i = 0; i < out_el; i++) { tgt_f[i] = 0.25f * cosf((float)(i + 2) * 0.37f); tgt_d[i] = (double)tgt_f[i]; }
            for (int i = 0; i < ctx_el; i++) { ctx_f[i] = 0.30f * sinf((float)(i + 4) * 0.19f); ctx_d[i] = (double)ctx_f[i]; }
            for (int i = 0; i < cnd_el; i++) { cnd_f[i] = 0.40f * cosf((float)(i + 3) * 0.43f); cnd_d[i] = (double)cnd_f[i]; }

            tkm_runtime_set_timesteps(rt, ts_f, B);
            tkm_runtime_set_cond_vector(rt, cnd_f, 16);
            tkm_runtime_set_cross_context(rt, ctx_f, 5, 32);

            tkm_cpu_ref_set_timesteps(&cref, ts_d, B);
            tkm_cpu_ref_set_cond_vector(&cref, cnd_d, 16);
            tkm_cpu_ref_set_cross_context(&cref, ctx_d, 5, 32);
            tkm_cpu_ref_set_mse_target(&cref, tgt_d, (size_t)out_el);

            float  gpu_loss = tkm_runtime_step_regression(rt, xin_f, tgt_f, 0.0f);
            double cpu_loss = tkm_cpu_ref_forward(&cref, xin_d, NULL, 0);
            tkm_cpu_ref_backward(&cref, NULL, NULL);

            double *gpu_dx = (double*)malloc((size_t)in_el * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, gpu_dx, (size_t)in_el));
            TkmDiffStats st_dx;
            tkm_compute_diff_stats(gpu_dx, cref.grads[0], (size_t)in_el, &st_dx);

            float *gpu_dc_f = (float*)malloc((size_t)cnd_el * sizeof(float));
            double *gpu_dc_d = (double*)malloc((size_t)cnd_el * sizeof(double));
            int ok_dc = tkm_runtime_get_cond_grads(rt, gpu_dc_f, (size_t)cnd_el);
            for (int i = 0; i < cnd_el; i++) gpu_dc_d[i] = ok_dc ? (double)gpu_dc_f[i] : 0.0;
            TkmDiffStats st_dc;
            tkm_compute_diff_stats(gpu_dc_d, cref.cond_dvec, (size_t)cnd_el, &st_dc);

            float *gpu_dctx_f = (float*)malloc((size_t)ctx_el * sizeof(float));
            double *gpu_dctx_d = (double*)malloc((size_t)ctx_el * sizeof(double));
            int ok_dctx = tkm_runtime_get_cross_context_grads(rt, gpu_dctx_f, (size_t)ctx_el);
            for (int i = 0; i < ctx_el; i++) gpu_dctx_d[i] = ok_dctx ? (double)gpu_dctx_f[i] : 0.0;
            TkmDiffStats st_dctx;
            tkm_compute_diff_stats(gpu_dctx_d, cref.cross_dctx, (size_t)ctx_el, &st_dctx);

            double loss_err = fabs((double)gpu_loss - cpu_loss);
            int pass = (loss_err < 3e-3) &&
                       tkm_stats_pass(&st_dx,   6e-3, 5e-2, 0.998) &&
                       tkm_stats_pass(&st_dc,   6e-3, 5e-2, 0.998) &&
                       tkm_stats_pass(&st_dctx, 6e-3, 5e-2, 0.998);
            if (!pass) {
                printf("  [L2.12 DiT Calculus FAIL] loss_err=%.3e dx_abs=%.3e(cos=%.5f) dc_abs=%.3e dctx_abs=%.3e\n",
                       loss_err, st_dx.max_abs_err, st_dx.cosine_sim, st_dc.max_abs_err, st_dctx.max_abs_err);
                fails++;
            } else if (verbose) {
                printf("  [L2.12 DiT+2DCrossGQA(hd=40)+Unpatchify+MSE PASS] loss_err=%.2e dx_cos=%.6f dCond_cos=%.6f dCtx_cos=%.6f\n",
                       loss_err, st_dx.cosine_sim, st_dc.cosine_sim, st_dctx.cosine_sim);
            }

            free(xin_f); free(xin_d); free(tgt_f); free(tgt_d);
            free(ctx_f); free(ctx_d); free(cnd_f); free(cnd_d);
            free(gpu_dx); free(gpu_dc_f); free(gpu_dc_d); free(gpu_dctx_f); free(gpu_dctx_d);
            tkm_cpu_ref_free(&cref);
            tkm_runtime_free(rt);
        }
    }

    /* 2. UNet/VAE Primitives: GroupNorm + @skip Concat + Upsample2D(bilinear) + Spatial GQA(hd=160 & hd=512) vs FP64 */
    {
        const int hds[2] = { 160, 512 };
        for (int hi = 0; hi < 2; hi++) {
            int hd = hds[hi];
            char dsl[1024];
            snprintf(dsl, sizeof(dsl),
                "input: 2x2x%d\n"
                "optimizer: AdamW(init_scale=1.0)\n"
                "flow:\n"
                "  enc: GroupNorm(8, 1e-5) -> SiLU\n"
                "  bot: { b: { q: FC(%d), k: FC(%d), v: FC(%d) } -> GQA(q=1, kv=1, d=%d, causal=false) -> FC(%d), s: Identity } -> Add\n"
                "  cat: { u: Identity, s: @enc } -> Concat -> Conv(c=%d, k=1, s=1, p=0)\n"
                "  up:  Upsample2D(2, mode=bilinear) -> GroupNorm(8, 1e-5) -> MSELoss\n",
                hd, hd, hd, hd, hd, hd, hd);

            TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
            if (!rt) {
                printf("  [L2.12 UNet/VAE hd=%d FAIL] Compile failed\n", hd);
                fails++;
                continue;
            }
            const TkmGraph *g = tkm_runtime_get_graph(rt);
            TkmCpuRef cref;
            tkm_cpu_ref_init(&cref, g);
            TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1));

            int in_el  = 2 * 2 * 2 * hd;
            int out_el = 2 * 4 * 4 * hd;
            float  *xin_f = (float*)malloc((size_t)in_el  * sizeof(float));
            double *xin_d = (double*)malloc((size_t)in_el * sizeof(double));
            float  *tgt_f = (float*)malloc((size_t)out_el * sizeof(float));
            double *tgt_d = (double*)malloc((size_t)out_el * sizeof(double));
            for (int i = 0; i < in_el;  i++) { xin_f[i] = 0.30f * sinf((float)(i + 1) * 0.23f); xin_d[i] = (double)xin_f[i]; }
            for (int i = 0; i < out_el; i++) { tgt_f[i] = 0.20f * cosf((float)(i + 3) * 0.31f); tgt_d[i] = (double)tgt_f[i]; }
            tkm_cpu_ref_set_mse_target(&cref, tgt_d, (size_t)out_el);

            float  gpu_loss = tkm_runtime_step_regression(rt, xin_f, tgt_f, 0.0f);
            double cpu_loss = tkm_cpu_ref_forward(&cref, xin_d, NULL, 0);
            tkm_cpu_ref_backward(&cref, NULL, NULL);

            double *gpu_dx = (double*)malloc((size_t)in_el * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, gpu_dx, (size_t)in_el));
            TkmDiffStats st_dx;
            tkm_compute_diff_stats(gpu_dx, cref.grads[0], (size_t)in_el, &st_dx);

            /* Also verify GroupNorm dgamma & dbeta on node #1 */
            double *g_dw = (double*)malloc((size_t)hd * sizeof(double));
            double *g_db = (double*)malloc((size_t)hd * sizeof(double));
            TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, 1, NULL, NULL, g_dw, g_db));
            TkmDiffStats st_gn_w, st_gn_b;
            tkm_compute_diff_stats(g_dw, cref.params[1].dw_vec, (size_t)hd, &st_gn_w);
            tkm_compute_diff_stats(g_db, cref.params[1].dbeta,  (size_t)hd, &st_gn_b);

            double loss_err = fabs((double)gpu_loss - cpu_loss);
            int pass = (loss_err < 3e-3) &&
                       tkm_stats_pass(&st_dx,   6e-3, 5e-2, 0.998) &&
                       tkm_stats_pass(&st_gn_w, 8e-3, 5e-2, 0.998) &&
                       tkm_stats_pass(&st_gn_b, 8e-3, 5e-2, 0.998);
            if (!pass) {
                printf("  [L2.12 UNet/VAE hd=%d FAIL] loss_err=%.3e dx_cos=%.5f dgamma_cos=%.5f dbeta_cos=%.5f\n",
                       hd, loss_err, st_dx.cosine_sim, st_gn_w.cosine_sim, st_gn_b.cosine_sim);
                fails++;
            } else if (verbose) {
                printf("  [L2.12 UNet/VAE GroupNorm+Concat+Bilinear+GQA(hd=%d) PASS] loss_err=%.2e dx_cos=%.6f gn_cos=%.6f\n",
                       hd, loss_err, st_dx.cosine_sim, st_gn_w.cosine_sim);
            }

            free(xin_f); free(xin_d); free(tgt_f); free(tgt_d);
            free(gpu_dx); free(g_dw); free(g_db);
            tkm_cpu_ref_free(&cref);
            tkm_runtime_free(rt);
        }
    }

    return fails;
}

/* The input and upstream gradient are exactly representable in FP16.
   Check both sides of a group boundary and the input stop-gradient rule. */
static int audit_coord_fixture(const char *name, const char *ops, const char *rng,
                               int channels, int groups, int strict_ieee, int verbose) {
    enum { B = 8, H = 5, W = 7, MAX_N = B * H * W * 3 };
    static const uint32_t seeds[] = {0x13579bdfu, 0x6042ab19u};
    TKM_AUDIT_REQUIRE((channels == 1 || channels == 3) && groups > 0);
    char dsl[512];
    snprintf(dsl, sizeof(dsl), "input: %dx%dx%d\nprng: %s\nflow:\n  a: %s", H, W, channels, rng, ops);
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, B, 1, 1, 1, strict_ieee);
    TKM_AUDIT_REQUIRE(rt);
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    TKM_AUDIT_REQUIRE(g && g->num_nodes > 1);
    int last = g->num_nodes - 1, count = B * H * W * channels;
    TKM_AUDIT_REQUIRE(g->num_groups == groups && g->groups[groups-1].out_node_id == last);
    TkmCpuRef ref;
    tkm_cpu_ref_init(&ref, g);
    float x[MAX_N], dy[MAX_N], eval[MAX_N];
    double input[MAX_N], grad[MAX_N], got[MAX_N], first[MAX_N], worst = 0;
    for (int i = 0; i < count; ++i) {
        input[i] = x[i] = (1 + (i * 37 + i / 7) % 127) / 128.0f;
        grad[i] = dy[i] = (1 + i % 13) / 16.0f;
    }
    int failed = 0, changed = 0, varied = 0;
    for (int trial = 0; trial < 3 && !failed; ++trial) {
        ref.coord_seed = seeds[trial % 2];
        tkm_cpu_ref_forward(&ref, input, NULL, 0);
        tkm_cpu_ref_backward(&ref, NULL, grad);
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, NULL, dy, 1, ref.coord_seed, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, last, 0, got, count));
        for (int i = 0; i < count; ++i) {
            double want = ref.acts[last][i], err = fabs(got[i] - want);
            /* One half rounding per group plus fast single-precision transcendentals. */
            if (!isfinite(err) || err > 3e-4 * groups || (trial == 2 && first[i] != got[i])) {
                tkm_audit_replay_part(PART_L2_COORD);
                tkm_audit_problem("%s trial=%d output[%d] expected=%.9g actual=%.9g replay=%d",
                                  name, trial, i, want, got[i], trial == 2 && first[i] != got[i]);
                printf("  [L2.Coord FAIL] %s seed=%08x i=%d got=%.9g expected=%.9g\n",
                       name, ref.coord_seed, i, got[i], want);
                failed = 1;
                break;
            }
            if (trial == 0) first[i] = got[i];
            if (trial == 1 && first[i] != got[i]) varied = 1;
            if (fabs(want - input[i]) > .001) changed = 1;
            if (err > worst) worst = err;
        }
        for (int j = 0; j < groups && !failed; ++j) {
            int anchor = g->groups[j].anchor_id;
            TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, anchor, 1, got, count));
            for (int i = 0; i < count; ++i) {
                double want = anchor == 0 ? 0 : grad[i];
                if (got[i] != want || ref.grads[anchor][i] != want) {
                    tkm_audit_replay_part(PART_L2_COORD);
                    tkm_audit_problem("%s trial=%d dX[%d,%d] expected=%g gpu=%g cpu=%g",
                                      name, trial, anchor, i, want, got[i], ref.grads[anchor][i]);
                    printf("  [L2.Coord FAIL] %s dX[%d,%d] expected=%g gpu=%g cpu=%g\n",
                           name, anchor, i, want, got[i], ref.grads[anchor][i]);
                    failed = 1;
                    break;
                }
            }
        }
    }
    tkm_cpu_ref_forward(&ref, input, NULL, 1);
    TKM_AUDIT_REQUIRE(tkm_runtime_forward(rt, x, eval, count) == (size_t)count);
    for (int i = 0; i < count && !failed; ++i) {
        if (eval[i] != x[i] || ref.acts[last][i] != input[i]) {
            tkm_audit_replay_part(PART_L2_COORD);
            tkm_audit_problem("%s eval[%d] should bypass augmentation", name, i);
            printf("  [L2.Coord FAIL] %s eval[%d] should bypass augmentation\n", name, i);
            failed = 1;
        }
    }
    if (!failed && (!changed || !varied)) {
        tkm_audit_replay_part(PART_L2_COORD);
        tkm_audit_problem("%s changed=%d seed_variation=%d", name, changed, varied);
        printf("  [L2.Coord FAIL] %s changed=%d seed_variation=%d\n", name, changed, varied);
        failed = 1;
    }
    if (verbose && !failed) {
        printf("  [L2.Coord PASS] %s rng=%s groups=%d max_abs=%.3g\n", name, rng, groups, worst);
        TKM_AUDIT_REQUIRE(fflush(stdout) == 0);
    }
    tkm_cpu_ref_free(&ref);
    tkm_runtime_free(rt);
    return failed;
}

static int audit_coord_semantics(int strict_ieee, int verbose) {
    static const struct { const char *name, *ops; } fixtures[] = {
        {"BorderReflect", "BorderReflect -> RandShift(3)"},
        {"RandShift", "RandShift(3)"}, {"RandRotate", "RandRotate(23)"},
        {"RandScale", "RandScale(0.25)"}, {"RandFlipX", "RandFlipX(0.5)"},
        {"RandFlipY", "RandFlipY(0.5)"}, {"RandElastic", "RandElastic(1.2, r=3)"},
        {"RandNoise", "RandNoise(0.13)"}, {"RandCutout", "RandCutout(2)"},
        {"RandBrightness", "RandBrightness(0.3)"}, {"RandContrast", "RandContrast(0.4)"},
        {"RandSaturation", "RandSaturation(0.35)"}, {"RandHue", "RandHue(0.12)"},
        {"RandGrayscale", "RandGrayscale(0.5)"}, {"RandChannelScale", "RandChannelScale(0.25)"},
        {"RandSolarize", "RandSolarize(0.42)"}, {"RandErasing", "RandErasing(2)"}
    };
    int failures = 0;
    for (size_t i = 0; i < sizeof(fixtures)/sizeof(fixtures[0]); ++i)
        failures += audit_coord_fixture(fixtures[i].name, fixtures[i].ops, "wang", 3, 1, strict_ieee, verbose);
    failures += audit_coord_fixture("RGB", "BorderReflect -> RandRotate(19) -> RandShift(2)"
                                    " -> RandBrightness(0.1) -> RandHue(0.08) -> RandNoise(0.03)",
                                    "philox", 3, 1, strict_ieee, verbose);
    failures += audit_coord_fixture("Mono", "RandShift(2) -> RandErasing(2)",
                                    "pcg32", 1, 1, strict_ieee, verbose);
    failures += audit_coord_fixture("Split", "RandBrightness(0.2) -> RandShift(2)",
                                    "xorshift32", 3, 2, strict_ieee, verbose);
    return failures;
}

int tkm_run_layer2_math_audit(int strict_ieee, int verbose) {
    srand(1u);
    printf("=========================================================================================\n");
    printf("  LAYER 2: MULTI-TIER MATHEMATICAL, ANALYTICAL & BOUNDARY STRESS VERIFICATION SUITE      \n");
    printf("=========================================================================================\n");
    int fails = 0;
    if (tkm_audit_part(PART_L2_CONTROLS)) fails += audit_numeric_controls();
    if (tkm_audit_part(PART_L2_COORD)) fails += audit_coord_semantics(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_1))
        fails += test_2_1_gpu_vs_cpu_fp64_suite(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_2))
        fails += test_2_2_analytical_identities_and_adjoints(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_3))
        fails += test_2_3_directional_master_weight_fd(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_4))
        fails += test_2_4_extreme_values_and_cancellation_stress(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_5))
        fails += test_2_5_v6_llm_tiedfc_large_vocab_and_adamw(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_6))
        fails += test_2_6_v7_qlora_gradients_and_convergence(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_7))
        fails += test_2_7_v7_1_softcap_window_and_chunked_ce(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_8))
        fails += test_2_8_v8_0_dpo_simpo_grpo_and_vlm_calculus(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_9))
        fails += test_2_9_v9_0_embedding_pooling_invariants(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_10))
        fails += test_2_10_v10_0_moe_gguf_and_multimodal_grad_calculus(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_11))
        fails += test_2_11_v11_0_crossattn_gdn_moe_qlora_and_mmproj(strict_ieee, verbose);
    if (tkm_audit_part(PART_L2_12))
        fails += test_2_12_v12_0_diffusion_dit_unet_vae_and_mse_calculus(strict_ieee, verbose);
    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Layer 2 Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}

static size_t helper_utf8_cp(uint32_t cp, char *out) {
    if (cp <= 0x7Fu) { out[0] = (char)cp; return 1; }
    out[0] = (char)(0xC0u | (cp >> 6));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2;
}

static size_t helper_json_escape(const char *src, size_t len, char *dst) {
    size_t w = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)src[i];
        if (b == '"' || b == '\\') { dst[w++] = '\\'; dst[w++] = (char)b; }
        else if (b < 32) { w += (size_t)snprintf(dst + w, 8, "\\u%04x", (unsigned)b); }
        else dst[w++] = (char)b;
    }
    dst[w] = '\0';
    return w;
}

int tkm_run_tokenizer_audit(int verbose) {
    printf("=========================================================================================\n");
    printf("  PURE-C BYTELEVEL BPE TOKENIZER AUDIT (UTF-8 CJK, MERGES, STREAMING & CHAT TEMPLATES)   \n");
    printf("=========================================================================================\n");
    int fails = 0;

    /* Construct a complete 256-byte GPT-2 ByteLevel vocabulary + merges + special tokens in memory */
    uint16_t b2cp[256];
    uint16_t extra = 0;
    for (int b = 0; b < 256; b++) {
        int dir = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255));
        b2cp[b] = dir ? (uint16_t)b : (uint16_t)(256u + extra++);
    }

    size_t jcap = 65536;
    char *json = (char*)malloc(jcap);
    size_t jlen = 0;
    jlen += (size_t)snprintf(json + jlen, jcap - jlen,
        "{\"added_tokens\":["
        "{\"id\":262,\"content\":\"<|im_start|>\",\"special\":true},"
        "{\"id\":263,\"content\":\"<|im_end|>\",\"special\":true}"
        "],\"pre_tokenizer\":{\"type\":\"Split\",\"individual_digits\":true},"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{");

    for (int b = 0; b < 256; b++) {
        char raw_u8[8], esc[32];
        size_t ulen = helper_utf8_cp(b2cp[b], raw_u8);
        helper_json_escape(raw_u8, ulen, esc);
        jlen += (size_t)snprintf(json + jlen, jcap - jlen, "%s\"%s\":%d", b > 0 ? "," : "", esc, b);
    }

    /* Merged tokens:
       256: "Hi" ('H'+'i')
       257: "ĠT" (' '+'T')
       258: "ĠTo" ("ĠT"+'o')
       259: [0xE4, 0xBD] (first 2 UTF-8 bytes of Traditional Chinese '你' = E4 BD A0!)
       260: "你" ([0xE4, 0xBD] + [0xA0])
       261: "'s" ('\'' + 's') */
    char s_sp[8], s_e4[8], s_bd[8], s_a0[8], esc_sp[16], esc_e4[16], esc_bd[16], esc_a0[16];
    size_t lsp = helper_utf8_cp(b2cp[0x20], s_sp); helper_json_escape(s_sp, lsp, esc_sp);
    size_t le4 = helper_utf8_cp(b2cp[0xE4], s_e4); helper_json_escape(s_e4, le4, esc_e4);
    size_t lbd = helper_utf8_cp(b2cp[0xBD], s_bd); helper_json_escape(s_bd, lbd, esc_bd);
    size_t la0 = helper_utf8_cp(b2cp[0xA0], s_a0); helper_json_escape(s_a0, la0, esc_a0);

    jlen += (size_t)snprintf(json + jlen, jcap - jlen,
        ",\"Hi\":256,\"%sT\":257,\"%sTo\":258,\"%s%s\":259,\"%s%s%s\":260,\"'s\":261},"
        "\"merges\":["
        "\"H i\","
        "[\"%s\",\"T\"],"
        "\"%sT o\","
        "[\"%s\",\"%s\"],"
        "\"%s%s %s\","
        "\"' s\""
        "]}}",
        esc_sp, esc_sp, esc_e4, esc_bd, esc_e4, esc_bd, esc_a0,
        esc_sp, esc_sp, esc_e4, esc_bd, esc_e4, esc_bd, esc_a0);

    TkmTokenizer *tok = tkm_tokenizer_load_buffer(json, jlen);
    free(json);
    if (!tok || tkm_tokenizer_vocab_size(tok) != 264) {
        printf("  [Tokenizer FAIL] Failed to parse synthetic ByteLevel tokenizer.json!\n");
        tkm_tokenizer_free(tok);
        return 1;
    }

    /* 1. Verify BPE merge priority, contractions, individual_digits, special tokens & CJK UTF-8 */
    const char *sample = "<|im_start|>Hi To's 42 你好!\n<|im_end|>";
    int32_t ids[128];
    size_t n_ids = tkm_tokenizer_encode(tok, sample, 0, 1, ids, 128);

    int saw_im_start = (n_ids > 0 && ids[0] == 262);
    int saw_hi       = (n_ids > 1 && ids[1] == 256);
    int saw_sp_to    = (n_ids > 2 && ids[2] == 258);
    int saw_apos_s   = (n_ids > 3 && ids[3] == 261);
    int saw_im_end   = (n_ids > 4 && ids[n_ids - 1] == 263);
    int saw_ni       = 0;
    for (size_t i = 0; i < n_ids; i++) if (ids[i] == 260) saw_ni = 1;

    char dec_keep[256], dec_skip[256];
    tkm_tokenizer_decode(tok, ids, n_ids, 0, dec_keep, sizeof(dec_keep));
    tkm_tokenizer_decode(tok, ids, n_ids, 1, dec_skip, sizeof(dec_skip));

    if (!saw_im_start || !saw_hi || !saw_sp_to || !saw_apos_s || !saw_im_end || !saw_ni ||
        strcmp(dec_keep, sample) != 0 || strcmp(dec_skip, "Hi To's 42 你好!\n") != 0) {
        printf("  [Tokenizer Round-Trip FAIL] keep='%s' skip='%s' flags=(%d,%d,%d,%d,%d,%d)\n",
               dec_keep, dec_skip, saw_im_start, saw_hi, saw_sp_to, saw_apos_s, saw_im_end, saw_ni);
        fails++;
    } else if (verbose) {
        printf("  [Tokenizer BPE+UTF8 PASS] Merged 'Hi'(#256), ' To'(#258), \"'s\"(#261), '你'(#260) & lossless round-trip\n");
    }

    /* 2. Verify Stateful Streaming UTF-8 Decoder across split 3-byte CJK token boundary ([E4 BD] + [A0] -> "你") */
    {
        TkmUtf8Stream st;
        tkm_utf8_stream_init(&st);
        char p1[32], p2[32];
        size_t l1 = tkm_tokenizer_decode_stream(tok, &st, 259, 1, p1, sizeof(p1)); /* partial [E4, BD] */
        size_t l2 = tkm_tokenizer_decode_stream(tok, &st, (int32_t)0xA0, 1, p2, sizeof(p2)); /* trailing [A0] */
        if (l1 != 0 || p1[0] != '\0' || l2 != 3 || strcmp(p2, "你") != 0) {
            printf("  [Tokenizer Stream UTF-8 FAIL] l1=%zu p1='%s' l2=%zu p2='%s'\n", l1, p1, l2, p2);
            fails++;
        } else if (verbose) {
            printf("  [Tokenizer Stream UTF-8 PASS] Split 3-byte CJK [E4,BD]+[A0] buffered cleanly -> '你'\n");
        }
    }

    /* 3. Verify ChatML auto-detection & prompt formatting */
    {
        TkmChatTemplate tmpl = tkm_tokenizer_detect_chat_template(tok);
        char chat_buf[512];
        tkm_chat_format_turn(tok, TKM_CHAT_AUTO, "Sys", "Hello", 1, chat_buf, sizeof(chat_buf));
        const char *exp_chat = "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
        if (tmpl != TKM_CHAT_CHATML || strcmp(chat_buf, exp_chat) != 0) {
            printf("  [Tokenizer ChatML FAIL] tmpl=%d got='%s'\n", (int)tmpl, chat_buf);
            fails++;
        } else if (verbose) {
            printf("  [Tokenizer ChatML PASS] Auto-detected ChatML & formatted system+user+assistant turn\n");
        }
    }

    /* 4. Verify Idefics3 / SmolVLM Auto-Detection & Multimodal Prompt Formatting */
    {
        const char *ij =
            "{\"added_tokens\":["
            "{\"id\":0,\"content\":\"<|im_start|>\",\"special\":true},"
            "{\"id\":1,\"content\":\"<end_of_utterance>\",\"special\":true},"
            "{\"id\":2,\"content\":\"<fake_token_around_image>\",\"special\":true},"
            "{\"id\":3,\"content\":\"<image>\",\"special\":true}"
            "],\"pre_tokenizer\":{\"type\":\"Split\"},"
            "\"model\":{\"type\":\"BPE\",\"vocab\":{\"S\":4,\"y\":5,\"s\":6,\"L\":7,\"o\":8,\"k\":9},\"merges\":[]}}";
        TkmTokenizer *itok = tkm_tokenizer_load_buffer(ij, strlen(ij));
        TkmChatTemplate itmpl = itok ? tkm_tokenizer_detect_chat_template(itok) : TKM_CHAT_RAW;
        char ibuf[512] = "";
        if (itok) tkm_chat_format_turn(itok, TKM_CHAT_AUTO, "Sys", "Look", 1, ibuf, sizeof(ibuf));
        const char *exp_i = "<|im_start|>System: Sys<end_of_utterance>\nUser: Look<end_of_utterance>\nAssistant:";
        if (!itok || itmpl != TKM_CHAT_IDEFICS3 || strcmp(ibuf, exp_i) != 0) {
            printf("  [Tokenizer Idefics3 FAIL] tmpl=%d got='%s'\n", (int)itmpl, ibuf);
            fails++;
        } else if (verbose) {
            printf("  [Tokenizer Idefics3 PASS] Auto-detected Idefics3/SmolVLM & formatted <end_of_utterance> turn\n");
        }
        tkm_tokenizer_free(itok);
    }

    /* 5. Verify v10.0.0 SentencePiece BPE ("llama": U+2581 + <0xHH> byte fallback + scores) & tkm_tokenizer_load_gguf */
    {
        const char *sp_toks[12] = {
            "<s>", "</s>",
            "\xE2\x96\x81",
            "H", "i",
            "\xE2\x96\x81H",
            "\xE2\x96\x81Hi",
            "<0xE4>", "<0xBD>", "<0xA0>",
            "!",
            "\xE2\x96\x81!"
        };
        const int32_t sp_types[12]  = { 3, 3, 1, 1, 1, 1, 1, 6, 6, 6, 1, 1 };
        const float   sp_scores[12] = { 0, 0, -10.f, -10.f, -10.f, -2.f, -1.f, -20.f, -20.f, -20.f, -10.f, -3.f };

        const char *gtok_path = "_tkm_audit_sp_tok.gguf";
        GgufTestBuf gb = {NULL, 0, 0};
        gtb_push(&gb, "GGUF", 4);
        gtb_u32(&gb, 3u);
        gtb_u64(&gb, 0u);
        gtb_u64(&gb, 6u);
        gtb_kv_str(&gb, "tokenizer.ggml.model", "llama");
        gtb_str(&gb, "tokenizer.ggml.tokens"); gtb_u32(&gb, 9u); gtb_u32(&gb, 8u); gtb_u64(&gb, 12u);
        for (int i = 0; i < 12; i++) gtb_str(&gb, sp_toks[i]);
        gtb_str(&gb, "tokenizer.ggml.token_type"); gtb_u32(&gb, 9u); gtb_u32(&gb, 5u); gtb_u64(&gb, 12u);
        for (int i = 0; i < 12; i++) gtb_i32(&gb, sp_types[i]);
        gtb_str(&gb, "tokenizer.ggml.scores"); gtb_u32(&gb, 9u); gtb_u32(&gb, 6u); gtb_u64(&gb, 12u);
        for (int i = 0; i < 12; i++) gtb_f32(&gb, sp_scores[i]);
        gtb_str(&gb, "tokenizer.ggml.bos_token_id"); gtb_u32(&gb, 4u); gtb_u32(&gb, 0u);
        gtb_str(&gb, "tokenizer.ggml.eos_token_id"); gtb_u32(&gb, 4u); gtb_u32(&gb, 1u);

        FILE *gf = fopen(gtok_path, "wb");
        if (gf) { fwrite(gb.buf, 1, gb.len, gf); fclose(gf); }
        free(gb.buf);

        TkmTokenizer *stok = tkm_tokenizer_load_gguf(gtok_path);
        remove(gtok_path);

        int32_t sids[32] = {0};
        size_t sn = stok ? tkm_tokenizer_encode(stok, "Hi你 !</s>", 1, 1, sids, 32) : 0;
        char sdec[128] = "";
        if (stok && sn > 0) tkm_tokenizer_decode(stok, sids, sn, 1, sdec, sizeof(sdec));
        int has_cjk = (strstr(sdec, "你") != NULL);
        int has_hi  = (strstr(sdec, "Hi") != NULL);
        int bos_ok  = (stok && tkm_tokenizer_bos_id(stok) == 0 && tkm_tokenizer_eos_id(stok) == 1 && sn >= 5 && sids[0] == 0 && sids[sn - 1] == 1);
        if (!stok || !bos_ok || !has_hi || !has_cjk) {
            printf("  [Tokenizer GGUF SentencePiece FAIL] stok=%p sn=%zu bos_ok=%d dec='%s'\n",
                   (void*)stok, sn, bos_ok, sdec);
            fails++;
        } else if (verbose) {
            printf("  [Tokenizer GGUF SentencePiece PASS] Loaded .gguf Llama SP-BPE, merged U+2581+scores & <0xHH> CJK -> '%s'\n", sdec);
        }
        tkm_tokenizer_free(stok);
    }

    tkm_tokenizer_free(tok);
    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Tokenizer Audit Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}
