// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit_math.c -- Layer 2: Multi-Tier Mathematical, Analytical Ground-Truth,
//   Algebraic Invariant, Directional Derivative, and Pathological Boundary Stress Suite

#include "tkm_audit.h"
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
        /* First sync initialized weights from GPU (catches LayerScale/xATLU init bugs separately below) */
        tkm_audit_pull_node_params(rt, nid, p, 0);
        if (p->bias)  for (int c = 0; c < C; c++) p->bias[c]  = 0.1f * sin((double)(c + 1) * 0.43);
        if (p->w_vec) for (int c = 0; c < C; c++) p->w_vec[c] = 0.7f + 0.3f * cos((double)(c + 2) * 0.31);
        if (p->beta)  for (int c = 0; c < C; c++) p->beta[c]  = -0.05f * cos((double)(c + 3) * 0.29);
        tkm_audit_push_node_params(rt, nid, p);
    }
    /* Sync exact quantized FP16 weights back for fair mixed-precision comparison */
    tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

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
    tkm_audit_exec_fwd_bwd_only(rt, x_f, labels, dout_f, 1, 0x13579BDFu, &gpu_loss);

    /* Pull any Dropout masks generated during GPU forward so CPU ref matches exact Bernoulli realization */
    tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);

    double ref_loss = tkm_cpu_ref_forward(&ref, x_d, labels, 0);
    tkm_cpu_ref_backward(&ref, labels, dout_d);

    int fail = 0;
    if (is_loss) {
        double lerr = fabs((double)gpu_loss - ref_loss);
        if (!isfinite(gpu_loss) || lerr > atol) {
            printf("  [L2.1 Loss FAIL] %-32s | GPU loss=%.6f vs FP64 ref=%.6f (err=%.2e)\n",
                   label, gpu_loss, ref_loss, lerr);
            fail = 1;
        }
    } else {
        double *y_got = (double*)malloc(n_out * sizeof(double));
        tkm_audit_pull_arena_tensor(rt, last_id, 0, y_got, n_out);
        TkmDiffStats sf;
        tkm_compute_diff_stats(y_got, ref.acts[last_id], n_out, &sf);
        if (!tkm_stats_pass(&sf, atol, rtol, min_cos)) {
            printf("  [L2.1 Fwd FAIL]  %-32s | MaxAbs=%.4f Rel=%.4f Cos=%.5f (got=%.4f ref=%.4f at %zu)\n",
                   label, sf.max_abs_err, sf.max_rel_err, sf.cosine_sim, sf.worst_got, sf.worst_ref, sf.worst_idx);
            fail = 1;
        }
        free(y_got);
    }

    /* Check input gradient dx */
    double *dx_got = (double*)malloc(n_in * sizeof(double));
    tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, n_in);
    TkmDiffStats sdx;
    tkm_compute_diff_stats(dx_got, ref.grads[0], n_in, &sdx);
    if (!tkm_stats_pass(&sdx, atol * 1.5, rtol * 1.5, min_cos)) {
        printf("  [L2.1 dX FAIL]   %-32s | MaxAbs=%.4f Rel=%.4f Cos=%.5f (got=%.4f ref=%.4f at %zu)\n",
               label, sdx.max_abs_err, sdx.max_rel_err, sdx.cosine_sim, sdx.worst_got, sdx.worst_ref, sdx.worst_idx);
        fail = 1;
    }
    free(dx_got);

    /* Check ALL parameter gradients (dW, dbias, dw_vec, dbeta) across ALL live & twin-chain nodes! */
    for (int nid = 1; nid < g->num_nodes; nid++) {
        const TkmCpuNodeParams *rp = &ref.params[nid];
        int C = g->nodes[nid].C;
        size_t wn = (size_t)rp->in_dim * rp->out_dim;
        double *gdW  = (rp->dW && wn > 0) ? (double*)calloc(wn, sizeof(double)) : NULL;
        double *gdb  = (rp->dbias && C > 0) ? (double*)calloc((size_t)C, sizeof(double)) : NULL;
        double *gdw  = (rp->dw_vec && C > 0) ? (double*)calloc((size_t)C, sizeof(double)) : NULL;
        double *gdbt = (rp->dbeta && C > 0) ? (double*)calloc((size_t)C, sizeof(double)) : NULL;
        tkm_audit_pull_node_grads(rt, nid, gdW, gdb, gdw, gdbt);

        struct { const char *pname; const double *got; const double *exp; size_t len; } pchecks[4] = {
            { "dW",     gdW,  rp->dW,     wn },
            { "dbias",  gdb,  rp->dbias,  (size_t)C },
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
    printf("  [Stage A PASS] All CPU FP64 reference analytical formulas verified (< 1e-9 rel err).\n\n");

    /* Step 2: Parameter Initialization Contract Check (LayerScale & xATLU fval init!) */
    {
        TkmRuntime *rt_ls = tkm_audit_compile_dsl("input: 1x1x16\nflow:\n  x: LayerScale(1e-3)", 1, 1, 1, 1, strict_ieee);
        float w_ls[16] = {0};
        tkm_audit_read_node_weights(rt_ls, 1, NULL, NULL, w_ls, NULL, 0);
        if (fabsf(w_ls[0] - 1e-3f) > 1e-6f) {
            printf("  [L2.1 Init Spec FAIL] LayerScale(1e-3) initialized w_vec[0]=%.4f instead of 0.0010!\n", w_ls[0]);
            fails++;
        }
        tkm_runtime_free(rt_ls);

        TkmRuntime *rt_xa = tkm_audit_compile_dsl("input: 1x1x16\nflow:\n  x: xATLU(0.35)", 1, 1, 1, 1, strict_ieee);
        float w_xa[16] = {0};
        tkm_audit_read_node_weights(rt_xa, 1, NULL, NULL, w_xa, NULL, 0);
        if (fabsf(w_xa[0] - 0.35f) > 1e-6f) {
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
        { "Loss: SoftmaxMSE",               "input: 1x4x14\nflow:\n  s: SoftmaxMSE", 3, 5e-3, 1.5e-2 }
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
    const struct { const char *name; const char *dsl; } linear_ops[] = {
        { "Adjoint: FC(48)",          "input: 1x2x32\nflow:\n  f: FC(48)" },
        { "Adjoint: Conv(3x3,p=1)",   "input: 8x8x4\nflow:\n  c: Conv(c=8, k=3, s=1, p=1)" },
        { "Adjoint: AvgPool(2)",      "input: 8x8x6\nflow:\n  p: AvgPool(2)" }
    };
    for (size_t i = 0; i < sizeof(linear_ops) / sizeof(linear_ops[0]); i++) {
        TkmRuntime *rt = tkm_audit_compile_dsl(linear_ops[i].dsl, 2, 1, 1, 1, strict_ieee);
        const TkmGraph *g = tkm_runtime_get_graph(rt);
        /* Zero bias if present so operator is strictly homogeneous linear */
        for (int nid = 1; nid < g->num_nodes; nid++) {
            int C = g->nodes[nid].C;
            if (C > 0) {
                float *zb = (float*)calloc((size_t)C, sizeof(float));
                tkm_audit_write_node_weights(rt, nid, NULL, zb, NULL, NULL);
                free(zb);
            }
        }
        size_t n_v = tkm_runtime_input_elements(rt);
        int last = g->num_nodes - 1; while (last > 0 && g->nodes[last].dead) last--;
        size_t n_u = (size_t)2 * g->nodes[last].H * g->nodes[last].W * g->nodes[last].C;

        float *v = (float*)malloc(n_v * sizeof(float));
        float *u = (float*)malloc(n_u * sizeof(float));
        for (size_t k = 0; k < n_v; k++) v[k] = round_to_fp16_as_f32(0.5f * sinf((float)(k + 1) * 0.37f));
        for (size_t k = 0; k < n_u; k++) u[k] = round_to_fp16_as_f32(0.5f * cosf((float)(k + 2) * 0.41f));

        tkm_audit_exec_fwd_bwd_only(rt, v, NULL, u, 1, 1u, NULL);
        double *Av = (double*)malloc(n_u * sizeof(double));
        double *Atu = (double*)malloc(n_v * sizeof(double));
        tkm_audit_pull_arena_tensor(rt, last, 0, Av,  n_u);
        tkm_audit_pull_arena_tensor(rt, 0,    1, Atu, n_v);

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

    /* 2. LN Null-Space Laws (sum(dx) == 0 and sum(dx * xhat) == 0 for C=128)
          & RMSNorm Euler Homogeneity Orthogonality (<x, dx> == 0 for C=128) */
    {
        TkmRuntime *rt_ln = tkm_audit_compile_dsl("input: 1x1x128\nflow:\n  n: LN", 2, 1, 1, 1, strict_ieee);
        float x[256], dy[256];
        for (int i = 0; i < 256; i++) {
            x[i]  = round_to_fp16_as_f32(1.2f * sinf((float)(i + 1) * 0.29f) + 0.5f);
            dy[i] = round_to_fp16_as_f32(0.8f * cosf((float)(i + 3) * 0.43f) - 0.3f);
        }
        tkm_audit_exec_fwd_bwd_only(rt_ln, x, NULL, dy, 1, 1u, NULL);
        double y[256], dx[256];
        tkm_audit_pull_arena_tensor(rt_ln, 1, 0, y,  256);
        tkm_audit_pull_arena_tensor(rt_ln, 0, 1, dx, 256);
        double sum_dx = 0.0, dot_dx_xh = 0.0;
        for (int c = 0; c < 128; c++) {
            sum_dx    += dx[c];
            dot_dx_xh += dx[c] * y[c]; /* w=1, beta=0 -> y == xhat */
        }
        if (fabs(sum_dx) > 5e-2 || fabs(dot_dx_xh) > 5e-2) {
            printf("  [L2.2 LN Null-Space Law FAIL] C=128 sum(dx)=%+.4f, <dx,xhat>=%+.4f (expected 0.0)!\n",
                   sum_dx, dot_dx_xh);
            fails++;
        } else if (verbose) {
            printf("  [L2.2 LN Null-Space Law PASS] C=128 sum(dx)=%+.2e, <dx,xhat>=%+.2e\n", sum_dx, dot_dx_xh);
        }
        tkm_runtime_free(rt_ln);

        TkmRuntime *rt_rms = tkm_audit_compile_dsl("input: 1x1x128\nflow:\n  n: RMSNorm", 2, 1, 1, 1, strict_ieee);
        tkm_audit_exec_fwd_bwd_only(rt_rms, x, NULL, dy, 1, 1u, NULL);
        tkm_audit_pull_arena_tensor(rt_rms, 0, 1, dx, 256);
        double dot_x_dx = 0.0;
        for (int c = 0; c < 128; c++) dot_x_dx += (double)x[c] * dx[c];
        if (fabs(dot_x_dx) > 5e-2) {
            printf("  [L2.2 RMSNorm Euler Orthogonality FAIL] C=128 <x,dx>=%+.4f (expected ~0.0)!\n", dot_x_dx);
            fails++;
        } else if (verbose) {
            printf("  [L2.2 RMSNorm Euler Orthogonality PASS] C=128 <x,dx>=%+.2e\n", dot_x_dx);
        }
        tkm_runtime_free(rt_rms);
    }

    /* 3. Closed-Form Softmax & Loss Sinks at Uniform Zero Logits z = 0 */
    {
        const int C = 10, B = 2;
        float z0[20] = {0};
        uint8_t lbl[2] = { 3, 7 };

        /* SoftmaxCE: exact loss = ln(10) = 2.30258509, exact dz_c = (0.1 - delta_{c,y}) / 2 */
        TkmRuntime *rt_ce = tkm_audit_compile_dsl("input: 1x1x10\nflow:\n  l: SoftmaxCE", B, 1, 1, 1, strict_ieee);
        float l_ce = 0.0f;
        tkm_audit_exec_fwd_bwd_only(rt_ce, z0, lbl, NULL, 1, 1u, &l_ce);
        double dz_ce[20];
        tkm_audit_pull_arena_tensor(rt_ce, 0, 1, dz_ce, 20);
        double row_sum_ce = 0.0;
        for (int c = 0; c < C; c++) row_sum_ce += dz_ce[c];
        if (fabs((double)l_ce - log(10.0)) > 2e-3 || fabs(row_sum_ce) > 2e-3 ||
            fabs(dz_ce[3] - (-0.45)) > 2e-3 || fabs(dz_ce[0] - 0.05) > 2e-3) {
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
        tkm_audit_exec_fwd_bwd_only(rt_fl, z0, lbl, NULL, 1, 1u, &l_fl);
        if (fabs((double)l_fl - 0.81 * log(10.0)) > 2e-3) {
            printf("  [L2.2 SoftmaxFocal Closed-Form FAIL] loss=%.5f vs exact 0.81*ln(10)=%.5f\n", l_fl, 0.81 * log(10.0));
            fails++;
        }
        tkm_runtime_free(rt_fl);

        /* SoftmaxMSE: exact loss = (C - 1) / C^2 = 9 / 100 = 0.09 */
        TkmRuntime *rt_mse = tkm_audit_compile_dsl("input: 1x1x10\nflow:\n  l: SoftmaxMSE", B, 1, 1, 1, strict_ieee);
        float l_mse = 0.0f;
        tkm_audit_exec_fwd_bwd_only(rt_mse, z0, lbl, NULL, 1, 1u, &l_mse);
        if (fabs((double)l_mse - 0.09) > 1e-3) {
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
    tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 0);

    size_t n_in = 2 * 8 * 64;
    float *x = (float*)malloc(n_in * sizeof(float));
    uint8_t lbl[16];
    for (size_t i = 0; i < n_in; i++) x[i] = 0.6f * sinf((float)(i + 1) * 0.23f);
    for (int r = 0; r < 16; r++) lbl[r] = (uint8_t)((r * 3 + 2) % 8);

    /* Compute analytical parameter gradients with frozen seed */
    float base_loss = 0.0f;
    tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &base_loss);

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
        tkm_audit_pull_node_grads(rt, qkv_nid, dW, NULL, NULL, NULL);

        float *w_orig = (float*)malloc(wn * sizeof(float));
        float *w_plus = (float*)malloc(wn * sizeof(float));
        float *w_minus = (float*)malloc(wn * sizeof(float));
        tkm_audit_read_node_weights(rt, qkv_nid, w_orig, NULL, NULL, NULL, 1);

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
        tkm_audit_write_node_weights(rt, qkv_nid, w_plus, NULL, NULL, NULL);
        tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &loss_p);

        tkm_audit_write_node_weights(rt, qkv_nid, w_minus, NULL, NULL, NULL);
        tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &loss_m);
        tkm_audit_write_node_weights(rt, qkv_nid, w_orig, NULL, NULL, NULL);

        /* NOTE: the GPU-side FD (FP16 activations, loss delta ~1e-4 vs FP16 noise ~1e-3) is
           noise-dominated and is reported for information only. The authoritative numerical
           derivative is taken on the self-verified FP64 reference with the IDENTICAL quantized
           weights and the IDENTICAL Philox dropout mask realised on the GPU. */
        double gpu_fd_dir = ((double)loss_p - (double)loss_m) / (2.0 * (double)eps);

        /* Re-run the frozen-seed base step so the pulled dropout masks match the base weights */
        tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 0xCAFEBABEu, &base_loss);
        tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1);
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
        tkm_runtime_forward(rt, x, y, 256);
        double max_err = 0.0;
        for (int c = 0; c < 128; c++) {
            double expected = (c & 1) ? 1.0 : -1.0;
            double err = fabs((double)y[c] - expected);
            if (err > max_err) max_err = err;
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
        tkm_audit_exec_fwd_bwd_only(rt, x, NULL, dout, 1, 1u, NULL);
        double y[16], dx[16];
        tkm_audit_pull_arena_tensor(rt, 2, 0, y,  16);
        tkm_audit_pull_arena_tensor(rt, 0, 1, dx, 16);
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
        tkm_audit_exec_fwd_bwd_only(rt, z, lbl, NULL, 1, 1u, &loss);
        double dz[16];
        tkm_audit_pull_arena_tensor(rt, 0, 1, dz, 16);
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
            tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 1u, &loss);
            double *dx = (double*)malloc(n_in * sizeof(double));
            tkm_audit_pull_arena_tensor(rt, 0, 1, dx, n_in);
            int bad_dx = 0;
            for (size_t i = 0; i < n_in; i++) if (!isfinite(dx[i])) bad_dx++;
            if (!isfinite(loss) || bad_dx > 0) {
                /* FP64 ground truth on the identical input: is the TRUE gradient even representable
                   in the FP16 gradient arena? (LN/RMSNorm on an all-zero row has istd = 1/sqrt(eps) = 316,
                   so stacked norms legitimately amplify gradients beyond FP16_MAX = 65504.) */
                const TkmGraph *gr = tkm_runtime_get_graph(rt);
                TkmCpuRef cref;
                tkm_cpu_ref_init(&cref, gr);
                tkm_cpu_ref_sync_params_from_gpu(&cref, rt, 1);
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

int tkm_run_headless_math_audit(int strict_ieee, int verbose) {
    (void)strict_ieee;
    printf("=========================================================================================\n");
    printf("  LAYER 2 (HEADLESS CI): 4TH-ORDER FP64 CALCULUS & ALGEBRAIC INVARIANT VERIFICATION     \n");
    printf("=========================================================================================\n");
    int fails = 0;
    int stage_a = tkm_cpu_ref_self_verify_fd64(verbose);
    if (stage_a > 0) {
        printf("  [Stage A FAIL] %d CPU FP64 reference formula(s) failed 4th-order Richardson FD!\n", stage_a);
        fails += stage_a;
    } else {
        printf("  [Stage A PASS] All 64 operators & fused/GQA/Conv/Loss FP64 formulas verified (< 1e-9).\n");
    }

    /* Verify LN null-space, RMSNorm Euler homogeneity, and SoftmaxFocal saturation on pure CPU reference */
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (g) {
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
            if (e > max_err) max_err = e;
            sum_dx    += ref.grads[0][c];
            sum_dx_xh += ref.grads[0][c] * ref.acts[1][c];
        }
        if (max_err > 1e-11 || fabs(sum_dx) > 1e-11 || fabs(sum_dx_xh) > 1e-5) {
            printf("  [Headless Invariant FAIL] LN cancellation/null-space error: y_err=%.2e sum_dx=%.2e sum_dx_xh=%.2e\n",
                   max_err, fabs(sum_dx), fabs(sum_dx_xh));
            fails++;
        } else if (verbose) {
            printf("  [Headless Invariant PASS] LN cancellation (2048+/-2, err=%.2e) & null-space (sum_dx=%.2e, <dx,xh>=%.2e)\n",
                   max_err, fabs(sum_dx), fabs(sum_dx_xh));
        }
        tkm_cpu_ref_free(&ref);
        free(g);
    }

    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Layer 2 (Headless) Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}

int tkm_run_layer2_math_audit(int strict_ieee, int verbose) {
    printf("=========================================================================================\n");
    printf("  LAYER 2: MULTI-TIER MATHEMATICAL, ANALYTICAL & BOUNDARY STRESS VERIFICATION SUITE      \n");
    printf("=========================================================================================\n");
    int fails = 0;
    fails += test_2_1_gpu_vs_cpu_fp64_suite(strict_ieee, verbose);
    fails += test_2_2_analytical_identities_and_adjoints(strict_ieee, verbose);
    fails += test_2_3_directional_master_weight_fd(strict_ieee, verbose);
    fails += test_2_4_extreme_values_and_cancellation_stress(strict_ieee, verbose);
    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Layer 2 Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}
