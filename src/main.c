// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/main.c -- Tokamak CLI Driver with Numerical Finite-Difference Calculus GradCheck
 */
#include "tkm.h"
#include "tkm_studio.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include "tkm_measure.h"
#include <errno.h>
#include <limits.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double tkm_time_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double tkm_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
#endif

static TkmGraph g_shared_graph;

static int graph_has_loss_sink(const TkmGraph *g) {
    for (int i = 0; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead &&
            (g->nodes[i].op == OP_SOFTMAX_CE ||
             g->nodes[i].op == OP_SOFTMAX_FOCAL ||
             g->nodes[i].op == OP_SOFTMAX_MSE ||
             g->nodes[i].op == OP_MSE_LOSS)) {
            return 1;
        }
    }
    return 0;
}

static char *load_text_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[Error] Cannot open '%s': ", path);
        perror("");
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) {
        fprintf(stderr, "[Error] Failed to determine size of '%s'.\n", path);
        fclose(f);
        exit(1);
    }
    fseek(f, 0, SEEK_SET);
    char *buf = (char*)malloc((size_t)sz + 1);
    if (!buf) {
        fprintf(stderr, "[Error] Out of memory reading '%s'.\n", path);
        fclose(f);
        exit(1);
    }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        perror("fread");
        free(buf);
        fclose(f);
        exit(1);
    }
    buf[sz] = '\0';
    fclose(f);
    return buf;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    if (s) {
        for (; *s; s++) {
            unsigned char c = (unsigned char)*s;
            if (c == '"') fputs("\\\"", stdout);
            else if (c == '\\') fputs("\\\\", stdout);
            else if (c == '\n') fputs("\\n", stdout);
            else if (c == '\r') fputs("\\r", stdout);
            else if (c == '\t') fputs("\\t", stdout);
            else if (c < 0x20) printf("\\u%04x", c);
            else putchar(c);
        }
    }
    putchar('"');
}

static int run_doctor(int json_out) {
    TkmDoctorReport rep;
    int ok = tkm_diagnose_env(&rep);
    if (json_out) {
        printf("{\"ok\":%s,\"version\":", ok ? "true" : "false");
        print_json_escaped(tkm_version());
        printf(",\"cuda_driver_version\":%d,\"cuda_runtime_version\":%d,"
               "\"nvrtc_version\":\"%d.%d\",\"gpu_count\":%d,\"gpu_name\":",
               rep.cuda_driver_version, rep.cuda_runtime_version,
               rep.nvrtc_major, rep.nvrtc_minor, rep.gpu_count);
        print_json_escaped(rep.gpu_name);
        printf(",\"sm_major\":%d,\"sm_minor\":%d,\"sm_count\":%d,"
               "\"has_bf16\":%s,\"has_fp8\":%s,"
               "\"vram_free_mb\":%.1f,\"vram_total_mb\":%.1f,"
               "\"cache_enabled\":%s,\"cache_dir\":",
               rep.sm_major, rep.sm_minor, rep.sm_count,
               rep.has_bf16 ? "true" : "false", rep.has_fp8 ? "true" : "false",
               rep.vram_free_mb, rep.vram_total_mb,
               rep.cache_enabled ? "true" : "false");
        print_json_escaped(rep.cache_dir);
        printf(",\"cache_files\":%d,\"cache_size_mb\":%.2f,\"error\":",
               rep.cache_files, rep.cache_size_mb);
        print_json_escaped(rep.error_msg);
        printf("}\n");
        return ok ? 0 : 1;
    }

    printf("===================================================================\n");
    printf("  Tokamak Doctor  (v%s)\n", tkm_version());
    printf("===================================================================\n");
    printf("  CUDA Runtime : %d.%d\n",
           rep.cuda_runtime_version / 1000, (rep.cuda_runtime_version % 1000) / 10);
    if (rep.cuda_driver_version > 0) {
        printf("  CUDA Driver  : %d.%d\n",
               rep.cuda_driver_version / 1000, (rep.cuda_driver_version % 1000) / 10);
    } else {
        printf("  CUDA Driver  : not detected\n");
    }
    printf("  NVRTC        : %d.%d\n", rep.nvrtc_major, rep.nvrtc_minor);
    if (ok) {
        printf("  GPU [0/%d]    : %s (sm_%d%d, %d SMs)\n",
               rep.gpu_count, rep.gpu_name, rep.sm_major, rep.sm_minor, rep.sm_count);
        printf("  VRAM         : %.0f MiB free / %.0f MiB total\n",
               rep.vram_free_mb, rep.vram_total_mb);
        printf("  Precision    : FP16=yes, BF16=%s, FP8=%s\n",
               rep.has_bf16 ? "yes" : "no (requires sm_80+)",
               rep.has_fp8  ? "yes" : "no (requires sm_89+)");
    } else {
        printf("  GPU Status   : NOT READY -- %s\n",
               rep.error_msg[0] ? rep.error_msg : "Unknown CUDA error");
    }
    if (rep.cache_enabled) {
        printf("  JIT Cache    : %s (%d modules, %.2f MiB)\n",
               rep.cache_dir, rep.cache_files, rep.cache_size_mb);
    } else {
        printf("  JIT Cache    : disabled (TKM_NO_CACHE)\n");
    }
    printf("  Status       : %s\n", ok ? "OK (ready for training, inference & studio)" : "FAILED");
    printf("===================================================================\n");
    return ok ? 0 : 1;
}

static int is_numcheck_testable(TkmOpType op) {
    switch (op) {
        case OP_SILU: case OP_RELU: case OP_RELU2: case OP_LEAKY_RELU:
        case OP_ELU:  case OP_GELU: case OP_MISH:  case OP_HARDSWISH:
        case OP_HARDSIGMOID: case OP_TANH: case OP_SIGMOID: case OP_SWISH_BETA:
        case OP_SIN:  case OP_COSGATE: case OP_SOFTCAP: case OP_CLAMP:
        case OP_SCALE: case OP_LAYERSCALE: case OP_DYT: case OP_PRELU: case OP_XATLU:
            return 1;
        default:
            return 0;
    }
}

static int is_numcheck_testable_spec(const TkmOpSpec *spec) {
    if (!spec) return 0;
    if (spec->op == OP_USER_FLUID) return spec->fwd_expr && spec->bwd_expr;
    return is_numcheck_testable(spec->op);
}

static int run_fused_user_fluid_check(void) {
    static const char dsl[] =
        "input: 1x1x8\n"
        "flow:\n"
        "  trunk: FC(8) -> Softplus -> FC(8) -> Tanh\n"
        "  gate: {\n"
        "    branch: FC(8) -> Softplus -> Scale(0.7)\n"
        "    skip: FC(8) -> GELU\n"
        "  } -> Mul -> Softplus -> FC(4) -> SoftmaxCE\n";
    const int batch = 4;
    float input[32] = {
        0.4f, -0.2f, 0.8f, -0.5f, 0.3f, 0.7f, -0.1f, 0.6f,
        0.2f, 0.5f, -0.4f, 0.1f, 0.8f, -0.3f, 0.6f, -0.7f,
        -0.2f, 0.3f, 0.4f, 0.6f, -0.8f, 0.2f, 0.1f, 0.5f,
        0.7f, -0.5f, 0.2f, 0.4f, 0.3f, -0.1f, 0.8f, -0.4f
    };
    const uint8_t labels[4] = { 1, 0, 3, 2 };
    TkmGraph *g = &g_shared_graph;
    tkm_parse_dsl(g, dsl, batch);
    tkm_optimize_and_bind(g);

    int twin_fused = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (!g->nodes[i].dead && g->nodes[i].op == OP_FC_TWIN_FUSED) twin_fused = 1;
    }
    if (!twin_fused) {
        fprintf(stderr, "  [Fused-Graph-Check] Custom pointwise op blocked twin-FC fusion.\n");
        return 1;
    }

    tkm_plan_memory(g);
    char *cuda_src = tkm_codegen_cuda_string(g);
    TkmRuntime *rt = tkm_runtime_ignite(g, cuda_src);
    free(cuda_src);
    if (!rt) return 1;

    int errors = 0;
    float loss = tkm_runtime_step(rt, input, labels, 0.0f);
    const float eps = 5e-2f;
    for (int i = 0; i < 8; i++) {
        float plus[32], minus[32];
        memcpy(plus, input, sizeof(input));
        memcpy(minus, input, sizeof(input));
        plus[i] += eps;
        minus[i] -= eps;
        float loss_plus = tkm_runtime_step(rt, plus, labels, 0.0f);
        float loss_minus = tkm_runtime_step(rt, minus, labels, 0.0f);
        tkm_runtime_step(rt, input, labels, 0.0f);
        float analytical = tkm_get_grad_sample(rt, 0, i);
        float numerical = (loss_plus - loss_minus) / (2.0f * eps);
        if (!isfinite(analytical) || !isfinite(numerical) ||
            fabsf(analytical - numerical) > 1e-2f) {
            printf("  [Fused-Graph-Check] grad[%d] analytical %+0.5f numerical %+0.5f FAIL\n",
                   i, analytical, numerical);
            errors++;
        }
    }

    if (errors == 0 && isfinite(loss)) {
        printf("  [Fused-Graph-Check] Twin-FC + custom Softplus | Loss: %.5f | Input gradients: PASS\n", loss);
    } else if (!isfinite(loss)) {
        fprintf(stderr, "  [Fused-Graph-Check] Non-finite training loss.\n");
        errors++;
    }
    tkm_runtime_free(rt);
    return errors;
}

/* Fallback mathematical scalar evaluation for headless CI runners without physical GPUs */
static double eval_scalar_fwd(TkmOpType op, double x, double w, double fval) {
    switch (op) {
        case OP_SILU:        return x / (1.0 + exp(-x));
        case OP_RELU:        return fmax(x, 0.0);
        case OP_RELU2:       { double r = fmax(x, 0.0); return r * r; }
        case OP_LEAKY_RELU:  return (x > 0.0) ? x : (x * fval);
        case OP_ELU:         return (x > 0.0) ? x : (fval * (exp(x) - 1.0));
        case OP_GELU:        { double k = 0.79788456080286535588 * (x + 0.044715 * x * x * x); return 0.5 * x * (1.0 + tanh(k)); }
        case OP_MISH:        { double sp = (x > 20.0) ? x : log(1.0 + exp(x)); return x * tanh(sp); }
        case OP_HARDSWISH:   return x * fmin(fmax(x + 3.0, 0.0), 6.0) / 6.0;
        case OP_HARDSIGMOID: return fmin(fmax((x + 3.0) / 6.0, 0.0), 1.0);
        case OP_TANH:        return tanh(x);
        case OP_SIGMOID:     return 1.0 / (1.0 + exp(-x));
        case OP_SWISH_BETA:  return x / (1.0 + exp(-fval * x));
        case OP_SIN:         return sin(fval * x);
        case OP_COSGATE:     return x * cos(x);
        case OP_SOFTCAP:     return fval * tanh(x / fval);
        case OP_CLAMP:       return fmin(fmax(x, -fval), fval);
        case OP_SCALE:       return x * fval;
        case OP_LAYERSCALE:  return x * w;
        case OP_DYT:         return tanh(fval * x) * w;
        case OP_PRELU:       return (x > 0.0) ? x : (x * w * fval);
        case OP_XATLU:       { double s = 1.0 / (1.0 + exp(-x)); return x * (w * s + (1.0 - w)); }
        default:             return x;
    }
}

static double eval_scalar_bwd(TkmOpType op, double x, double w, double fval, double dy) {
    switch (op) {
        case OP_SILU:        { double s = 1.0 / (1.0 + exp(-x)); return dy * s * (1.0 + x * (1.0 - s)); }
        case OP_RELU:        return dy * (x > 0.0 ? 1.0 : 0.0);
        case OP_RELU2:       return dy * (x > 0.0 ? 2.0 * x : 0.0);
        case OP_LEAKY_RELU:  return dy * (x > 0.0 ? 1.0 : fval);
        case OP_ELU:         return dy * (x > 0.0 ? 1.0 : (fval * exp(x)));
        case OP_GELU:        { double c0 = 0.79788456080286535588;
                               double k = c0 * (x + 0.044715 * x * x * x), t = tanh(k);
                               return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c0 * (1.0 + 0.134145 * x * x)); }
        case OP_MISH:        { double sp = (x > 20.0) ? x : log(1.0 + exp(x)), t = tanh(sp), s = 1.0 / (1.0 + exp(-x));
                               return dy * (t + x * (1.0 - t * t) * s); }
        case OP_HARDSWISH:   return dy * ((x <= -3.0) ? 0.0 : ((x >= 3.0) ? 1.0 : ((2.0 * x + 3.0) / 6.0)));
        case OP_HARDSIGMOID: return dy * ((x > -3.0 && x < 3.0) ? (1.0 / 6.0) : 0.0);
        case OP_TANH:        { double t = tanh(x); return dy * (1.0 - t * t); }
        case OP_SIGMOID:     { double s = 1.0 / (1.0 + exp(-x)); return dy * s * (1.0 - s); }
        case OP_SWISH_BETA:  { double s = 1.0 / (1.0 + exp(-fval * x)); return dy * s * (1.0 + fval * x * (1.0 - s)); }
        case OP_SIN:         return dy * fval * cos(fval * x);
        case OP_COSGATE:     return dy * (cos(x) - x * sin(x));
        case OP_SOFTCAP:     { double t = tanh(x / fval); return dy * (1.0 - t * t); }
        case OP_CLAMP:       return dy * ((x > -fval && x < fval) ? 1.0 : 0.0);
        case OP_SCALE:       return dy * fval;
        case OP_LAYERSCALE:  return dy * w;
        case OP_DYT:         { double t = tanh(fval * x); return dy * w * fval * (1.0 - t * t); }
        case OP_PRELU:       return dy * ((x > 0.0) ? 1.0 : (w * fval));
        case OP_XATLU:       { double s = 1.0 / (1.0 + exp(-x)); return dy * ((1.0 - w) + w * s * (1.0 + x * (1.0 - s))); }
        default:             return dy;
    }
}

static int run_numerical_calculus_check(int force_headless) {
    printf("=========================================================================================\n");
    printf("     TOKAMAK FINITE-DIFFERENCE NUMERICAL GRADIENT VERIFICATION (FIRST PRINCIPLES)        \n");
    printf("=========================================================================================\n");

    int dev_cnt = 0;
    cudaGetDeviceCount(&dev_cnt);

    const double eps_d = 1e-5;
    const double tol_d = 5e-3;
    int failed_ops = 0;

    /* Mode A: Headless / No-GPU Fallback for GitHub Free CI Runner (FP64 Secant Audit) */
    if (force_headless || dev_cnt <= 0) {
        printf("  [Hardware Notice] %s Running Host FP64 Calculus Audit...\n",
               force_headless ? "Forced headless mode." : "No physical CUDA device detected.");
        const double test_pts[4] = { -1.6, -0.4, 0.5, 1.4 };
        for (int spec_id = 0; spec_id < tkm_get_spec_count(); spec_id++) {
            const TkmOpSpec *spec = tkm_find_spec_by_index(spec_id);
            if (!is_numcheck_testable_spec(spec)) continue;

            double fval = (spec->default_fval != 0.0f) ? (double)spec->default_fval : 1.2;
            if (spec->op == OP_SCALE) fval = 1.75;
            else if (spec->op == OP_LAYERSCALE) fval = 0.5;
            double max_err = 0.0;
            for (int p = 0; p < 4; p++) {
                double x = test_pts[p], w = 0.8, dy = 1.3;
                double ana_dx = 0.0, num_dx = 0.0;
                if (spec->op == OP_USER_FLUID) {
                    double deriv = 0.0, y_plus = 0.0, y_minus = 0.0;
                    double w_eff = (spec->res_flags & RES_PARAM_WEIGHT) ? w : 1.0;
                    if (!tkm_eval_math_expr_w_f64(spec->bwd_expr, x, w_eff, fval, &deriv) ||
                        !tkm_eval_math_expr_w_f64(spec->fwd_expr, x + eps_d, w_eff, fval, &y_plus) ||
                        !tkm_eval_math_expr_w_f64(spec->fwd_expr, x - eps_d, w_eff, fval, &y_minus)) {
                        max_err = INFINITY;
                        break;
                    }
                    ana_dx = dy * deriv;
                    num_dx = dy * (y_plus - y_minus) / (2.0 * eps_d);
                    if ((spec->res_flags & RES_PARAM_WEIGHT) && spec->bwd_w_expr) {
                        double dw_ana = 0.0, yw_plus = 0.0, yw_minus = 0.0;
                        if (!tkm_eval_math_expr_w_f64(spec->bwd_w_expr, x, w_eff, fval, &dw_ana) ||
                            !tkm_eval_math_expr_w_f64(spec->fwd_expr, x, w_eff + eps_d, fval, &yw_plus) ||
                            !tkm_eval_math_expr_w_f64(spec->fwd_expr, x, w_eff - eps_d, fval, &yw_minus)) {
                            max_err = INFINITY;
                            break;
                        }
                        double ana_dw = dy * dw_ana;
                        double num_dw = dy * (yw_plus - yw_minus) / (2.0 * eps_d);
                        double w_denom = fmax(1e-4, fmax(fabs(ana_dw), fabs(num_dw)));
                        double w_err = fabs(ana_dw - num_dw) / w_denom;
                        if (w_err > max_err) max_err = w_err;
                    }
                } else {
                    ana_dx = eval_scalar_bwd(spec->op, x, w, fval, dy);
                    num_dx = dy * (eval_scalar_fwd(spec->op, x + eps_d, w, fval) -
                                   eval_scalar_fwd(spec->op, x - eps_d, w, fval)) / (2.0 * eps_d);
                }
                double denom = fmax(1e-4, fmax(fabs(ana_dx), fabs(num_dx)));
                double err = fabs(ana_dx - num_dx) / denom;
                if (err > max_err) max_err = err;
            }
            int pass = (max_err < tol_d);
            printf("  [Host-Check] %-14s | Max RelErr: %.2e | %s\n", spec->dsl_name, max_err, pass ? "PASS" : "FAIL!");
            if (!pass) failed_ops++;
        }
        printf("=========================================================================================\n");
        return failed_ops;
    }

    /* Mode B: Full NVRTC GPU Kernel Calculus Audit */
    const int B = 2;
    const float gpu_eps = 0.015625f; /* 2^-6: exact power-of-2 step in FP16 */
    const float gpu_tol = 3e-2f;     /* True relative tolerance (no 1.0f denominator masking!) */
    float   test_x[64];
    uint8_t test_y[2] = { 3, 7 };
    for (int i = 0; i < 64; i++) {
        test_x[i] = sinf((float)i * 0.4f) * 1.5f + 0.2f;
        if (fabsf(test_x[i]) < 0.15f) test_x[i] = 0.5f;
        /* Snap to a 2^-10 grid: for |x| < 2 both x and x +/- 2^-6 are then EXACT in FP16, so the
           input perturbation itself carries zero quantization error. */
        test_x[i] = roundf(test_x[i] * 1024.0f) / 1024.0f;
    }

    for (int spec_id = 0; spec_id < tkm_get_spec_count(); spec_id++) {
        const TkmOpSpec *spec = tkm_find_spec_by_index(spec_id);
        if (!is_numcheck_testable_spec(spec)) continue;

        char mini_dsl[256];
        if (strcmp(spec->dsl_name, "Snake") == 0) {
            snprintf(mini_dsl, sizeof(mini_dsl),
                     "input: 1x1x32\ntest: Snake(1.7) -> SoftmaxCE");
        } else if (strcmp(spec->dsl_name, "Scale") == 0) {
            snprintf(mini_dsl, sizeof(mini_dsl),
                     "input: 1x1x32\ntest: Scale(1.75) -> SoftmaxCE");
        } else if (strcmp(spec->dsl_name, "LayerScale") == 0) {
            snprintf(mini_dsl, sizeof(mini_dsl),
                     "input: 1x1x32\ntest: LayerScale(0.5) -> SoftmaxCE");
        } else {
            snprintf(mini_dsl, sizeof(mini_dsl),
                     "input: 1x1x32\ntest: %s -> SoftmaxCE", spec->dsl_name);
        }

        TkmRuntime *rt = tkm_load_string(mini_dsl, B);
        if (!rt) {
            fprintf(stderr, "  [FAIL] NVRTC could not compile test harness for op '%s'\n", spec->dsl_name);
            failed_ops++;
            continue;
        }

        /* Directional derivative along d_i = sign(dL/dx_i) over ALL B*32 inputs: the loss signal adds
           coherently (~N) while FP16 activation-rounding noise adds incoherently (~sqrt(N)), so a
           single-element FD can no longer be swamped by FP16 storage quantization of the output. */
        float x_base[64], dir[64];
        memcpy(x_base, test_x, sizeof(x_base));
        tkm_runtime_step(rt, test_x, test_y, 0.0f);
        double ana_acc = 0.0;
        for (int i = 0; i < 64; i++) {
            float g = tkm_get_grad_sample(rt, 0, i);
            dir[i] = (g >= 0.0f) ? 1.0f : -1.0f;
            ana_acc += (double)g * dir[i];
        }
        float ana_dx = (float)ana_acc;

        for (int i = 0; i < 64; i++) test_x[i] = x_base[i] + gpu_eps * dir[i];
        tkm_runtime_step(rt, test_x, test_y, 0.0f);
        float loss_p = tkm_eval_current_loss(rt);

        for (int i = 0; i < 64; i++) test_x[i] = x_base[i] - gpu_eps * dir[i];
        tkm_runtime_step(rt, test_x, test_y, 0.0f);
        float loss_m = tkm_eval_current_loss(rt);

        memcpy(test_x, x_base, sizeof(x_base));

        float num_dx  = (loss_p - loss_m) / (2.0f * gpu_eps);
        float denom   = fmaxf(5e-4f, fmaxf(fabsf(ana_dx), fabsf(num_dx)));
        float rel_err = fabsf(ana_dx - num_dx) / denom;

        int pass = isfinite(ana_dx) && isfinite(num_dx) && (rel_err < gpu_tol);
        printf("  [GPU-Check]  %-14s | Analytical: %+8.5f | Numerical: %+8.5f | RelErr: %.2e | %s\n",
               spec->dsl_name, ana_dx, num_dx, rel_err, pass ? "PASS" : "FAIL!");

        if (!pass) failed_ops++;
        tkm_runtime_free(rt);
    }

    failed_ops += run_fused_user_fluid_check();

    printf("=========================================================================================\n");
    if (failed_ops == 0) {
        printf("  >>> ALL OPERATORS MATHEMATICALLY VERIFIED AGAINST FINITE-DIFFERENCE CALCULUS! <<<\n");
    } else {
        printf("  >>> DETECTED %d OPERATORS WITH MATHEMATICAL/GRADIENT FORMULA ERRORS! <<<\n", failed_ops);
    }
    return failed_ops;
}

typedef struct {
    const char *id;
    const char *name;
    int         batch;
    int         steps;
    const char *dsl;
} BenchCase;

static const BenchCase BENCH_SUITE[] = {
    {
        "resnet", "ResNet-CNN + 7-Op Aug + SwiGLU", 512, 200,
        "input: 28x28x1\n"
        "prng : philox\n"
        "flow:\n"
        "  aug: RandShift(2) -> RandRotate(10) -> RandScale(0.1) -> RandElastic(1.6, r=4) -> RandBrightness(0.1) -> RandContrast(0.1) -> RandNoise(0.03)\n"
        "  c1 : Conv(c=32, k=3, p=1) -> BN -> Mish -> MixPool(2, ratio=0.85)\n"
        "  c2 : Conv(c=64, k=3, p=1) -> BN -> HardSwish -> MixPool(2, ratio=0.85)\n"
        "  res: { b: Conv(c=64, k=3, p=1) -> BN -> SiLU, s: Identity } -> Add\n"
        "  hd : Flatten -> { g: FC(512) -> SiLU, u: FC(512) } -> Mul -> LN -> PReLU(0.2) -> Drop(0.2) -> FC(10) -> SoftmaxCE\n"
    },
    {
        "convnext", "ConvNeXt-Vision + DyT + xATLU", 256, 200,
        "input: 28x28x1\n"
        "prng : pcg32\n"
        "flow:\n"
        "  stem: Conv(c=64, k=3, p=1) -> LN -> GELU -> MixPool(2)\n"
        "  stage x 3: {\n"
        "    blk: {\n"
        "      b: Conv(c=64, k=3, p=1) -> LN -> SwishBeta(1.5) -> LayerScale(1e-3) -> DyT(0.5) -> Drop(0.1)\n"
        "      s: Identity\n"
        "    } -> Add\n"
        "  }\n"
        "  head: MixPool(2) -> Flatten -> FC(512) -> L2Norm -> xATLU(0.5) -> FC(10) -> SoftmaxCE\n"
    },
    {
        "siren", "SIREN-PINN Periodic Field Net", 1024, 300,
        "input: 1x1x128\n"
        "flow:\n"
        "  in_proj: FC(512) -> Sin(3.0)\n"
        "  harmonics x 4: {\n"
        "    res: {\n"
        "      b: FC(512) -> LN -> Sin(1.5) -> CosGate -> Clamp(6.0) -> ELU -> LeakyReLU(0.02)\n"
        "      s: Identity\n"
        "    } -> Add\n"
        "  }\n"
        "  out: FC(512) -> L2Norm -> HardSigmoid -> Tanh -> FC(10) -> SoftmaxCE\n"
    },
    {
        "exotic-llama", "Exotic-LLaMA (4L GQA+QKNorm+RoPE)", 32, 100,
        "input: 1x256x512\n"
        "prng : pcg32\n"
        "flow:\n"
        "  layer x 4: {\n"
        "    attn: {\n"
        "      b: RMSNorm -> { q: FC(512)->QKNorm->RoPE, k: FC(128)->QKNorm->RoPE, v: FC(128) } -> GQA(q=8, kv=2, d=64) -> FC(512) -> SoftCap(50) -> LayerScale -> Drop(0.1)\n"
        "      s: Identity\n"
        "    } -> Add\n"
        "    ffn: {\n"
        "      b: RMSNorm -> { gate: FC(1024)->SoftCap(30)->CosGate->Mish, up: FC(1024)->ReLU2 } -> Mul -> FC(512) -> DyT(0.5) -> Drop(0.1)\n"
        "      s: Identity\n"
        "    } -> Add\n"
        "  }\n"
        "  head: RMSNorm -> FC(10) -> SoftmaxCE\n"
    }
};

typedef struct {
    const char *id;
    const char *optimizer;
    int batch, steps, warmup, groups;
    size_t arena_bytes;
    double init_ms, elapsed_ms, save_ms, release_ms;
} TimingRow;

static int write_timings(const char *path, const TimingRow *rows, size_t count) {
    if (!path) return 1;
    /* Do not truncate another input or reuse a previous measurement. */
    FILE *f = fopen(path, "wx");
    if (!f) {
        fprintf(stderr, "[Error] Cannot create new timing file '%s'.\n", path);
        return 0;
    }
    int ok = fputs("{\"schema\":\"tokamak.timing.v1\",\"cases\":[", f) >= 0;
    for (size_t i = 0; ok && i < count; i++) {
        const TimingRow *r = &rows[i];
        /* IDs and optimizer names come exclusively from fixed literals. */
        ok = fprintf(f, "%s\n{\"id\":\"%s\",\"mode\":\"%s\",\"optimizer\":\"%s\","
            "\"batch\":%d,\"steps\":%d,\"warmup\":%d,\"groups\":%d,"
            "\"arena_bytes\":%zu,\"init_ms\":%.17g,\"elapsed_ms\":%.17g,"
            "\"ms_per_step\":%.17g,\"samples_per_second\":%.17g,"
            "\"save_ms\":%.17g,\"release_ms\":%.17g}",
            i ? "," : "", r->id, r->optimizer ? "train" : "infer",
            r->optimizer ? r->optimizer : "none", r->batch, r->steps, r->warmup,
            r->groups, r->arena_bytes, r->init_ms, r->elapsed_ms,
            r->elapsed_ms / r->steps, 1000.0 * r->batch * r->steps / r->elapsed_ms,
            r->save_ms, r->release_ms) >= 0;
    }
    if (ok) ok = fputs("\n]}\n", f) >= 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok) fprintf(stderr, "[Error] Failed to write timings to '%s'.\n", path);
    return ok;
}

static int run_benchmark_suite(const char *timing_path) {
    enum { CASES = sizeof(BENCH_SUITE) / sizeof(BENCH_SUITE[0]) };
    TimingRow rows[CASES] = {0};
    double saved_pct[CASES];

    printf("=========================================================================================\n");
    printf("                    TOKAMAK (tkm) MULTI-ARCHITECTURE BENCHMARK SUITE                     \n");
    printf("=========================================================================================\n");

    for (int i = 0; i < CASES; i++) {
        const BenchCase *bc = &BENCH_SUITE[i];
        TimingRow *r = &rows[i];
        printf("\n>>> [%d/%d] Compiling & Igniting: %s (Batch=%d, Steps=%d)\n",
               i + 1, CASES, bc->name, bc->batch, bc->steps);

        double start = tkm_time_ms();
        tkm_parse_dsl(&g_shared_graph, bc->dsl, bc->batch);
        tkm_optimize_and_bind(&g_shared_graph);
        tkm_plan_memory(&g_shared_graph);
        r->id = bc->id;
        r->batch = bc->batch;
        r->steps = bc->steps;
        r->warmup = 1;
        r->optimizer = g_shared_graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD";
        r->arena_bytes = g_shared_graph.total_arena_bytes;
        r->groups = g_shared_graph.num_groups;
        double naive = (double)g_shared_graph.naive_arena_bytes;
        saved_pct[i] = naive > 0.0 ? 100.0 * (1.0 - r->arena_bytes / naive) : 0.0;

        char *cuda_src = tkm_codegen_cuda_string(&g_shared_graph);
        TkmRuntime *rt = cuda_src ? tkm_runtime_ignite(&g_shared_graph, cuda_src) : NULL;
        r->init_ms = tkm_time_ms() - start;
        int ok = rt && tkm_measure_steps(rt, 1e-3f, NULL, NULL, 0, r->warmup,
                                         r->steps, tkm_time_ms, &r->elapsed_ms);
        double release = tkm_time_ms();
        if (rt) tkm_runtime_free(rt);
        tkm_free_string(cuda_src);
        tkm_graph_free(&g_shared_graph);
        r->release_ms = tkm_time_ms() - release;
        if (!ok) {
            fprintf(stderr, "  [Error] Benchmark failed for '%s'.\n", bc->name);
            return 1;
        }
    }

    if (!write_timings(timing_path, rows, CASES)) return 1;
    printf("\n=========================================================================================\n");
    printf(" %-34s | Batch | FusedK | Arena MB (Saved) | ms/step | Samples/s\n", "Architecture");
    printf("------------------------------------+-------+--------+------------------+---------+----------\n");
    for (int i = 0; i < CASES; i++) {
        const TimingRow *r = &rows[i];
        printf(" %-34s | %5d | %6d | %6.2f MB (%4.1f%%) | %7.3f | %9.1f\n",
               BENCH_SUITE[i].name, r->batch, r->groups * 2,
               r->arena_bytes / 1048576.0, saved_pct[i], r->elapsed_ms / r->steps,
               1000.0 * r->steps * r->batch / r->elapsed_ms);
    }
    printf("=========================================================================================\n");
    return 0;
}

static void run_working_demo(void) {
    const char *demo_dsl =
        "input: 28x28x1\n"
        "prng : pcg32\n"
        "flow:\n"
        "  aug  : RandShift(1) -> RandNoise(0.02)\n"
        "  conv1: Conv(c=32, k=3, p=1) -> LN -> Mish -> MixPool(2, ratio=0.85)\n"
        "  res2 : {\n"
        "    b: Conv(c=32, k=3, p=1) -> LN -> HardSwish -> DyT(0.5)\n"
        "    s: Identity\n"
        "  } -> Add -> MixPool(2, ratio=0.85)\n"
        "  head : Flatten -> {\n"
        "    g: FC(256) -> SiLU\n"
        "    u: FC(256) -> PReLU(0.25)\n"
        "  } -> Mul -> LN -> xATLU(0.5) -> Drop(0.1) -> FC(10) -> SoftmaxCE\n";

    const int B = 128;
    const int NUM_BATCHES = 8;
    const int TOTAL_SAMPLES = B * NUM_BATCHES;
    const int IMG_SZ = 28 * 28;

    printf("========================================================================\n");
    printf("   TOKAMAK WORKING EXAMPLE: End-to-End Pattern Classification Training  \n");
    printf("========================================================================\n");

    float   *h_x = (float*)malloc((size_t)TOTAL_SAMPLES * IMG_SZ * sizeof(float));
    uint8_t *h_y = (uint8_t*)malloc((size_t)TOTAL_SAMPLES * sizeof(uint8_t));

    srand(42);
    for (int n = 0; n < TOTAL_SAMPLES; n++) {
        int cls = n % 10;
        h_y[n] = (uint8_t)cls;
        float fx = (float)(cls % 5 + 1) * 0.35f;
        float fy = (float)(cls / 5 + 1) * 0.45f;
        float ph = (float)cls * 0.6f;
        for (int py = 0; py < 28; py++) {
            for (int px = 0; px < 28; px++) {
                float clean = 0.5f + 0.4f * sinf(px * fx + ph) * cosf(py * fy - ph);
                float noise = ((float)(rand() % 1000) / 1000.0f - 0.5f) * 0.15f;
                h_x[n * IMG_SZ + py * 28 + px] = fminf(fmaxf(clean + noise, 0.0f), 1.0f);
            }
        }
    }

    tkm_parse_dsl(&g_shared_graph, demo_dsl, B);
    tkm_optimize_and_bind(&g_shared_graph);
    tkm_plan_memory(&g_shared_graph);
    tkm_dump_summary(&g_shared_graph, stdout);

    char *cuda_src = tkm_codegen_cuda_string(&g_shared_graph);
    TkmRuntime *rt = tkm_runtime_ignite(&g_shared_graph, cuda_src);

    printf("\nEpoch |   LR    | Train Loss | Eval Accuracy (Aug & Drop Auto-Bypassed)\n");
    printf("------+---------+------------+-----------------------------------------\n");

    double t0 = tkm_time_ms();
    for (int epoch = 1; epoch <= 15; epoch++) {
        float lr = (epoch <= 3) ? (0.015f * epoch / 3.0f) : (0.015f * 0.5f * (1.0f + cosf(3.14159f * (epoch - 3) / 12.0f)));
        float epoch_loss = 0.0f;

        for (int b = 0; b < NUM_BATCHES; b++) {
            const float   *bx = h_x + (size_t)b * B * IMG_SZ;
            const uint8_t *by = h_y + (size_t)b * B;
            epoch_loss += tkm_runtime_step(rt, bx, by, lr);
        }
        epoch_loss /= (float)NUM_BATCHES;

        if (epoch == 1 || epoch % 3 == 0 || epoch == 15) {
            int corr = tkm_runtime_eval(rt, h_x, h_y, TOTAL_SAMPLES);
            printf("  %2d  | %.5f |   %.4f   | %4d / %4d (%6.2f%%)\n",
                   epoch, lr, epoch_loss, corr, TOTAL_SAMPLES, 100.0f * corr / TOTAL_SAMPLES);
        }
    }
    double ms = tkm_time_ms() - t0;
    printf("------+---------+------------+-----------------------------------------\n");
    printf("Training & Eval completed in %.2f ms!\n", ms);

    tkm_save_weights(rt, "demo_checkpoint.bin");
    tkm_load_weights(rt, "demo_checkpoint.bin");
    int final_corr = tkm_runtime_eval(rt, h_x, h_y, TOTAL_SAMPLES);
    printf("Verified Reloaded Checkpoint Eval Accuracy: %.2f%%\n", 100.0f * final_corr / TOTAL_SAMPLES);

    tkm_runtime_free(rt);
    free(cuda_src);
    free(h_x);
    free(h_y);
}

static int positive_arg(const char *s) {
    char *end;
    errno = 0;
    long value = strtol(s, &end, 10);
    if (errno || end == s || *end || value < 1 || value > INT_MAX) return 0;
    return (int)value;
}

static void print_usage(const char *prog) {
    printf("Tokamak (tkm) v%s -- Markup-to-CUDA Graph JIT Engine (Windows/Linux)\n\n", tkm_version());
    printf("Usage:\n");
    printf("  %s --version | -v | version\n", prog);
    printf("  %s --help    | -h | help\n", prog);
    printf("  %s doctor  [--json]\n", prog);
    printf("  %s verify-registry\n", prog);
    printf("  %s list-ops [--cited]\n", prog);
    printf("  %s cache-clear [dir]\n", prog);
    printf("  %s numcheck\n", prog);
    printf("  %s bench | bench-all [--timing-json new-file.json]\n", prog);
    printf("  %s demo\n", prog);
    printf("  %s studio  [--host 127.0.0.1] [--port 8080] [--token SECRET] [--open]\n", prog);
    printf("  %s inspect <model.tkm> [--batch N] [--train|--inference] [--emit out.cu] [--emit-arena map.json|-]\n", prog);
    printf("  %s run     <model.tkm> [--batch N] [--steps S] [--lr LR] [--train|--inference] [--save w.bin] [--load w.bin] [--timing-json new-file.json]\n", prog);
    printf("                 Default mode: auto (training when a loss sink exists, otherwise inference).\n\n");
}

int main(int argc, char **argv) {
    if (argc >= 2 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-v") || !strcmp(argv[1], "version"))) {
        printf("Tokamak v%s\n", tkm_version());
        return 0;
    }

    if (argc >= 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "help"))) {
        print_usage(argv[0]);
        return 0;
    }

    if (argc >= 2 && !strcmp(argv[1], "doctor")) {
        int json_out = 0;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--json")) json_out = 1;
            else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
                printf("Usage: %s doctor [--json]\n", argv[0]);
                return 0;
            } else {
                fprintf(stderr, "Error: unknown option for 'doctor': %s\n", argv[i]);
                fprintf(stderr, "Usage: %s doctor [--json]\n", argv[0]);
                return 1;
            }
        }
        return run_doctor(json_out);
    }

    if (argc >= 2 && !strcmp(argv[1], "verify-registry")) {
        int errs = tkm_verify_registry();
        if (errs) {
            printf("[Registry Check] FAILED with %d validation errors.\n", errs);
            return 1;
        }
        printf("[Registry Check] PASSED: All %d operator specifications and fusion rules are valid.\n",
               tkm_get_spec_count());
        return 0;
    }

    if (argc >= 2 && !strcmp(argv[1], "list-ops")) {
        int cited_only = (argc >= 3 && !strcmp(argv[2], "--cited"));
        int total = tkm_get_spec_count();
        int shown = 0;
        printf("%-16s | %-8s | %-5s | %-7s | %s\n", "Operator", "Mode", "Param", "DefVal", "Citation / Credit");
        printf("-----------------+----------+-------+---------+----------------------------------------------------------------\n");
        for (int i = 0; i < total; i++) {
            const TkmOpSpec *s = tkm_find_spec_by_index(i);
            if (!s || s->op == OP_NONE || s->op == OP_INPUT) continue;
            if (cited_only && !s->citation) continue;
            const char *mode = (s->op == OP_USER_FLUID) ? "Formula" :
                               (s->cat == CAT_ANCHOR)   ? "Anchor"  :
                               (s->cat == CAT_NORM)     ? "Norm"    :
                               (s->cat == CAT_SPATIAL)  ? "Spatial" :
                               (s->cat == CAT_COORD)    ? "Coord"   : "Fluid";
            const char *param = (s->res_flags & RES_PARAM_WEIGHT) ? "w" : "-";
            printf("%-16s | %-8s | %-5s | %7.3g | %s\n",
                   s->dsl_name, mode, param, (double)s->default_fval,
                   s->citation ? s->citation : "-");
            shown++;
        }
        printf("\nTotal shown: %d / %d registered operator specs.\n", shown, total);
        return 0;
    }

    if (argc >= 2 && !strcmp(argv[1], "cache-clear")) {
        const char *dir = (argc >= 3) ? argv[2] : NULL;
        int n = tkm_nvrtc_cache_clear(dir);
        printf("[JIT Cache] Removed %d cached NVRTC module(s).\n", n);
        return 0;
    }

    if (argc >= 2 && !strcmp(argv[1], "numcheck")) {
        int headless = (argc >= 3 && !strcmp(argv[2], "--headless"));
        return run_numerical_calculus_check(headless);
    }

    if (argc >= 2 && (!strcmp(argv[1], "bench") || !strcmp(argv[1], "bench-all"))) {
        if (argc == 2) return run_benchmark_suite(NULL);
        if (argc == 4 && !strcmp(argv[2], "--timing-json") && argv[3][0])
            return run_benchmark_suite(argv[3]);
        print_usage(argv[0]);
        return 1;
    }

    if (argc >= 2 && !strcmp(argv[1], "demo")) {
        run_working_demo();
        return 0;
    }

    if (argc >= 2 && !strcmp(argv[1], "studio")) {
        const char *env_tok = getenv("TKM_STUDIO_TOKEN");
        TkmStudioConfig scfg = { "127.0.0.1", 8080, 0, (env_tok && env_tok[0]) ? env_tok : NULL };
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--host") && i + 1 < argc) scfg.host = argv[++i];
            else if (!strcmp(argv[i], "--port") && i + 1 < argc) scfg.port = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--token") && i + 1 < argc) scfg.token = argv[++i];
            else if (!strcmp(argv[i], "--open")) scfg.open_browser = 1;
            else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
                printf("Usage: %s studio [--host 127.0.0.1|0.0.0.0] [--port 8080] [--token SECRET] [--open]\n", argv[0]);
                printf("  Env: TKM_STUDIO_TOKEN  Optional auth token for /api/* (overridden by --token)\n");
                return 0;
            } else {
                fprintf(stderr, "Error: unknown option for 'studio': %s\n", argv[i]);
                fprintf(stderr, "Usage: %s studio [--host 127.0.0.1|0.0.0.0] [--port 8080] [--token SECRET] [--open]\n", argv[0]);
                return 1;
            }
        }
        return tkm_studio_run(&scfg);
    }

    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    const char *mode       = argv[1];
    if (strcmp(mode, "run") && strcmp(mode, "inspect")) {
        fprintf(stderr, "Error: unknown command '%s'\n\n", mode);
        print_usage(argv[0]);
        return 1;
    }
    const char *tkm_path   = argv[2];
    const char *emit_cu    = NULL;
    const char *emit_arena = NULL;
    const char *save_bin = NULL;
    const char *load_bin = NULL;
    const char *save_st  = NULL;
    const char *load_st  = NULL;
    const char *timing_path = NULL;
    int         batch_sz = 64;
    int         steps    = 100;
    int         requested_mode = -1; /* -1=auto, 0=train, 1=inference */
    float       lr       = 1e-3f;

    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch_sz = positive_arg(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = positive_arg(argv[++i]);
        else if (!strcmp(argv[i], "--timing-json") && !strcmp(mode, "run")
                 && !timing_path && i + 1 < argc && argv[i+1][0]) timing_path = argv[++i];
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) {
            char *end;
            const char *arg = argv[++i];
            lr = strtof(arg, &end);
            if (arg == end || *end || !isfinite(lr)) {
                fprintf(stderr, "Error: invalid learning rate.\n");
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--train")) requested_mode = 0;
        else if (!strcmp(argv[i], "--inference") || !strcmp(argv[i], "--infer")) requested_mode = 1;
        else if (!strcmp(argv[i], "--emit") && i + 1 < argc) emit_cu = argv[++i];
        else if (!strcmp(argv[i], "--emit-arena") && i + 1 < argc) emit_arena = argv[++i];
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save_bin = argv[++i];
        else if (!strcmp(argv[i], "--load") && i + 1 < argc) load_bin = argv[++i];
        else if (!strcmp(argv[i], "--save-st") && i + 1 < argc) save_st = argv[++i];
        else if (!strcmp(argv[i], "--load-st") && i + 1 < argc) load_st = argv[++i];
        else {
            fprintf(stderr, "Error: unknown or incomplete option for '%s': %s\n", mode, argv[i]);
            return 1;
        }
    }

    if (batch_sz <= 0 || steps <= 0) {
        fprintf(stderr, "Error: --batch (%d) and --steps (%d) must be positive integers.\n", batch_sz, steps);
        return 1;
    }

    char *dsl_text = load_text_file(tkm_path);
    int arena_to_stdout = (emit_arena && !strcmp(emit_arena, "-"));
    FILE *log_out = arena_to_stdout ? stderr : stdout;

    double init_start = tkm_time_ms();
    fprintf(log_out, "=== [Tokamak JIT] Compiling '%s' (Batch=%d) ===\n", tkm_path, batch_sz);
    tkm_parse_dsl(&g_shared_graph, dsl_text, batch_sz);
    tkm_optimize_and_bind(&g_shared_graph);
    int train_plan = (requested_mode == 1) ? 0 : ((requested_mode == 0) ? 1 : graph_has_loss_sink(&g_shared_graph));
    tkm_plan_memory_ex(&g_shared_graph, train_plan);
    tkm_dump_summary(&g_shared_graph, log_out);

    int exit_code = 0;
    char *cuda_src = tkm_codegen_cuda_string_ex(&g_shared_graph, train_plan);
    if (!cuda_src) {
        fprintf(stderr, "  [Error] Failed to generate CUDA C++ source.\n");
        free(dsl_text);
        tkm_graph_free(&g_shared_graph);
        return 1;
    }
    if (emit_cu) {
        FILE *f = fopen(emit_cu, "w");
        if (f) {
            fputs(cuda_src, f);
            fclose(f);
            fprintf(log_out, "  [Codegen] Emitted NVRTC CUDA C++ source to '%s'\n", emit_cu);
        } else {
            fprintf(stderr, "  [Error] Failed to open '%s' for writing.\n", emit_cu);
            exit_code = 1;
        }
    }
    if (emit_arena) {
        char *arena_json = tkm_graph_export_arena_json(&g_shared_graph, train_plan);
        if (!arena_json) {
            fprintf(stderr, "  [Error] Failed to serialize Arena memory map JSON.\n");
            exit_code = 1;
        } else if (arena_to_stdout) {
            fputs(arena_json, stdout);
            fflush(stdout);
        } else {
            FILE *f = fopen(emit_arena, "w");
            if (f) {
                fputs(arena_json, f);
                fclose(f);
                fprintf(log_out, "  [Arena]   Emitted static Arena memory map JSON to '%s'\n", emit_arena);
            } else {
                fprintf(stderr, "  [Error] Failed to open '%s' for writing.\n", emit_arena);
                exit_code = 1;
            }
        }
        tkm_free_string(arena_json);
    }

    if (!strcmp(mode, "run")) {
        int inference_only = requested_mode >= 0
            ? requested_mode
            : !graph_has_loss_sink(&g_shared_graph);
        fprintf(log_out, "  [Runtime Mode] %s%s\n",
                inference_only ? "inference" : "training",
                requested_mode < 0 ? " (auto)" : " (user-selected)");
        TkmRuntime *rt = inference_only
            ? tkm_runtime_ignite_inference(&g_shared_graph, cuda_src)
            : tkm_runtime_ignite(&g_shared_graph, cuda_src);
        if (!rt) {
            fprintf(stderr, "  [Error] Failed to ignite Tokamak runtime.\n");
            tkm_free_string(cuda_src);
            free(dsl_text);
            tkm_graph_free(&g_shared_graph);
            return 1;
        }
        TimingRow row = {0};
        row.id = "run";
        row.optimizer = inference_only ? NULL :
                        (g_shared_graph.opt.type == OPT_ADAMW ? "AdamW" : "SGD");
        row.batch = batch_sz;
        row.steps = steps;
        row.groups = g_shared_graph.num_groups;
        row.arena_bytes = g_shared_graph.total_arena_bytes;
        float *input = NULL, *output = NULL;
        size_t output_n = 0;
        int ok = 1;
        if (load_bin && !tkm_load_weights(rt, load_bin)) {
            fprintf(stderr, "  [%s] Failed to load weights from '%s'\n",
                    timing_path ? "Error" : "Warning", load_bin);
            if (timing_path) ok = 0;
        }
        if (load_st && !tkm_load_safetensors(rt, load_st, NULL, 0)) {
            fprintf(stderr, "  [%s] Failed to load safetensors from '%s'\n",
                    timing_path ? "Error" : "Warning", load_st);
            if (timing_path) ok = 0;
        }
        if (ok && inference_only) {
            size_t input_n = tkm_runtime_input_elements(rt);
            output_n = tkm_runtime_output_elements(rt);
            if (input_n && output_n && input_n <= SIZE_MAX / sizeof(float)
                && output_n <= SIZE_MAX / sizeof(float)) {
                input = (float*)calloc(input_n, sizeof(float));
                output = (float*)malloc(output_n * sizeof(float));
            }
            if (!input || !output) {
                fprintf(stderr, "  [Error] Invalid inference shape or allocation failure.\n");
                ok = 0;
            }
        }
        row.init_ms = tkm_time_ms() - init_start;
        if (ok) {
            if (inference_only)
                fprintf(log_out, "  [Execution] Running %d inference forward passes (training state disabled)...\n", steps);
            else
                fprintf(log_out, "  [Execution] Running %d Fwd+Bwd+%s steps via CUDA Graph...\n",
                        steps, row.optimizer);
            /* run is stateful: do not apply an extra optimizer update for warmup. */
            ok = tkm_measure_steps(rt, lr, input, output, output_n, 0, steps,
                                   tkm_time_ms, &row.elapsed_ms);
        }
        if (ok && (save_bin || save_st)) {
            double save_start = tkm_time_ms();
            if (save_bin && !tkm_save_weights(rt, save_bin)) {
                fprintf(stderr, "  [%s] Failed to save weights to '%s'\n",
                        timing_path ? "Error" : "Warning", save_bin);
                if (timing_path) ok = 0;
            }
            if (save_st && !tkm_save_safetensors(rt, save_st)) {
                fprintf(stderr, "  [%s] Failed to save safetensors to '%s'\n",
                        timing_path ? "Error" : "Warning", save_st);
                if (timing_path) ok = 0;
            }
            row.save_ms = tkm_time_ms() - save_start;
        }
        double release_start = tkm_time_ms();
        free(input);
        free(output);
        tkm_runtime_free(rt);
        row.release_ms = tkm_time_ms() - release_start;

        if (!ok || exit_code || !write_timings(timing_path, &row, 1)) {
            fprintf(stderr, "  [Error] No valid run timing.\n");
            exit_code = 1;
        } else {
            double ms = row.elapsed_ms;
            fprintf(log_out, "  [Done] %d steps completed in %.2f ms (%.3f ms/step, %.1f samples/sec)\n",
                    steps, ms, ms / steps, 1000.0 * steps * batch_sz / ms);
        }
    }

    tkm_free_string(cuda_src);
    free(dsl_text);
    tkm_graph_free(&g_shared_graph);
    return exit_code;
}