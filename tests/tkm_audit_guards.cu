// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/tkm_audit_guards.cu -- CR Regression Guards (Layer 1.24 - 1.27)
//
//   Automated versions of defects that previously slipped past CI and were only caught in
//   manual code review (PR #74 - #81):
//     L1.24  Simulated sm_count dispatch sweep (GPU): every SM-aware dispatch threshold
//            (Grouped Conv1D dW 1D-CTA / 2D-CTA / atomic fallback) is exercised for
//            sm_count in {20, 30, 80, 132, 192} and compared against the FP64 CPU reference.
//     L1.25  Multi-arch NVRTC SASS zero-spill matrix (headless): generated PlasmaGroup kernels
//            for C in {24 .. 8192} x {FP16, BF16} are assembled to real cubins for several
//            sm_XX targets with `-Xptxas -v`; any spill store/load fails the audit.
//     L1.26  KV-Cache / Paged-KV sub-graph launch-ABI parity (headless): the decode / prefill
//            sub-graphs must expose exactly the same PlasmaGroup (grid, block, args) as a graph
//            rebuilt from scratch by the core compiler for the same (batch, seq_len).
//     L1.27  Zero-spill gate negative control (headless): a deliberately register-starved
//            kernel MUST be rejected, proving the gate is not vacuous.

#include "tkm_audit.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif
#include <cuda_runtime.h>
#include <nvrtc.h>
#include "../src/tkm_cuda_dispatch.cuh"

extern "C" int  tkm_audit_nvrtc_verify_zero_spill_ex(const char *cuda_src, int is_bf16,
                                                     int strict_ieee, int check_all_archs,
                                                     char *err_buf, size_t err_cap);
extern "C" int  tkm_audit_verify_kv_subgraph_abi_parity(const TkmGraph *base_g, int logits_nid,
                                                        int batch_sz, int seq_len,
                                                        char *err_buf, size_t err_cap);

/* Only immutable, fully generated source crosses this boundary. Each job
   owns its program and output. The caller joins before reporting or freeing. */
#include <atomic>
#include <initializer_list>

struct CompilePool {
    TkmCompileJob *jobs;
    int count;
    void (*work)(TkmCompileJob *);
    std::atomic<int> next{0};
};

static void compile_ptx(TkmCompileJob *job) {
    job->ok = tkm_audit_nvrtc_ptx_log(tkm_audit_current_round(), job->cuda_src,
                                      job->strict_ieee, &job->compile_log);
}

static void compile_spill(TkmCompileJob *job) {
    job->ok = tkm_audit_nvrtc_spill_job(tkm_audit_current_round(), job->cuda_src, job->is_bf16,
                                        job->strict_ieee, job->all_archs, job->err, sizeof(job->err),
                                        job->covered_sms, TKM_AUDIT_TARGET_LIMIT);
}

static void drain(CompilePool *pool) {
    for (;;) {
        int i = pool->next.fetch_add(1, std::memory_order_relaxed);
        if (i >= pool->count) break;
        TkmCompileJob *job = &pool->jobs[i];
        pool->work(job);
        ++job->completed;
    }
}

#ifdef _WIN32
static unsigned __stdcall compile_worker(void *arg) {
    drain((CompilePool*)arg);
    return 0;
}
#else
static void *compile_worker(void *arg) {
    drain((CompilePool*)arg);
    return NULL;
}
#endif

static int dispatch(CompilePool *pool, int limit) {
    /* Reserve one slot for the caller. A failed spawn reduces concurrency
       but cannot lose work, including when every spawn fails. */
    int started = 0;
    if (limit > pool->count) limit = pool->count;
    if (limit > 64) limit = 64;
#ifdef _WIN32
    HANDLE workers[63];
    for (int i = 1; i < limit; ++i) {
        HANDLE h = (HANDLE)_beginthreadex(NULL, 0, compile_worker, pool, 0, NULL);
        if (h) workers[started++] = h;
    }
    drain(pool);
    for (int i = 0; i < started; ++i) {
        TKM_AUDIT_REQUIRE(WaitForSingleObject(workers[i], INFINITE) == WAIT_OBJECT_0);
        TKM_AUDIT_REQUIRE(CloseHandle(workers[i]));
    }
#else
    pthread_t workers[63];
    for (int i = 1; i < limit; ++i) {
        if (!pthread_create(&workers[started], NULL, compile_worker, pool)) ++started;
    }
    drain(pool);
    for (int i = 0; i < started; ++i)
        TKM_AUDIT_REQUIRE(!pthread_join(workers[i], NULL));
#endif
    return 1 + started;
}

extern "C" int tkm_audit_compile_jobs(TkmCompileJob *jobs, int n, int spill, int verbose) {
    TKM_AUDIT_REQUIRE(jobs && n > 0);
    CompilePool pool;
    pool.jobs = jobs;
    pool.count = n;
    pool.work = spill ? compile_spill : compile_ptx;
    TkmAuditRound *round = tkm_audit_current_round();
    unsigned before[3], after[3];
    if (round) tkm_audit_round_counts(round, before);
    double start = tkm_audit_start_stage();
    int workers = dispatch(&pool, tkm_audit_compile_limit());
    tkm_audit_elapsed(STAGE_COMPILE, start);
    bool passed = true;
    for (int i = 0; i < n; ++i) {
        TKM_AUDIT_REQUIRE(jobs[i].completed == 1);
        if (!jobs[i].ok) passed = false;
    }
    if (round) {
        tkm_audit_round_counts(round, after);
        unsigned requested = after[0] - before[0], verified = after[1] - before[1];
        unsigned reused = after[2] - before[2];
        tkm_audit_record_compilations(requested, verified, reused);
        if (verbose)
            printf("  [NVRTC reuse] target=%s requested=%u verified=%u reused=%u\n",
                   spill ? "CUBIN" : "PTX", requested, verified, reused);
        if (passed) TKM_AUDIT_REQUIRE(requested >= (unsigned)n && verified + reused == requested);
    }
    if (verbose)
        printf("  [NVRTC batch] target=%s jobs=%d workers=%d limit=%d budget_mb=%d\n",
               spill ? "CUBIN" : "PTX", n, workers, tkm_audit_compile_limit(), tkm_audit_compile_mb());
    return workers;
}

// Validate the optimized node before attributing a spill result to a
// dimension. The generated entry name alone cannot distinguish two widths.
static bool matches_hook(const TkmNode &n, TkmAuditPart part, int dim) {
    if (n.dead || n.head_dim != dim) return false;
    if (part == PART_L1_25_JITWINDOW)
        return n.op == OP_GQA_ATTN && n.causal && n.sliding_window == 17;
    if (part == PART_L1_25_JITNONCAUSAL)
        return n.op == OP_GQA_ATTN && !n.causal && n.sliding_window == 0;
    if (part == PART_L1_25_JITGDNTILE)
        return n.op == OP_GATED_DELTANET && TKM_HAS_HOOK(n.ssm_state_spec_id);
    return false;
}

/* A part can reuse a dimension from another part, but every module key
   must identify one exact source. This also runs without a JSON report. */
static bool can_add_module(const TkmCompileJob *jobs, int n, TkmAuditPart part, int dim, int bf16) {
    if (n < 0 || n >= TKM_AUDIT_MODULE_LIMIT || dim <= 0 || (bf16 != 0 && bf16 != 1)) return false;
    for (int i = 0; i < n; ++i)
        if (jobs[i].part == part && jobs[i].channels == dim && jobs[i].is_bf16 == bf16) return false;
    return true;
}

static void mock_compile(TkmCompileJob *j) {
    j->ok = j->channels != 7;
}

extern "C" int tkm_audit_scheduler_checks(void) {
    TkmNode node = {};
    node.op = OP_GQA_ATTN;
    node.head_dim = 96;
    node.causal = 1;
    node.sliding_window = 17;
    if (!matches_hook(node, PART_L1_25_JITWINDOW, 96) ||
        matches_hook(node, PART_L1_25_JITWINDOW, 128)) return 0;
    node.sliding_window = 0;
    if (matches_hook(node, PART_L1_25_JITWINDOW, 96)) return 0;
    // A decay-only GDN can also emit recurrent symbols.
    node.op = OP_GATED_DELTANET;
    node.head_dim = 120;
    node.ssm_state_spec_id = TKM_HOOK_NONE;
    if (matches_hook(node, PART_L1_25_JITGDNTILE, 120)) return 0;
    node.ssm_state_spec_id = -1;
    if (!matches_hook(node, PART_L1_25_JITGDNTILE, 120) ||
        matches_hook(node, PART_L1_25_JITGDNTILE, 128)) return 0;
    TkmCompileJob matrix[TKM_AUDIT_MODULE_LIMIT] = {};
    for (int i = 0; i < TKM_AUDIT_MODULE_LIMIT; ++i) {
        if (!can_add_module(matrix, i, PART_L1_25_JITWINDOW, i + 1, 0)) return 0;
        matrix[i].part = PART_L1_25_JITWINDOW;
        matrix[i].channels = i + 1;
    }
    if (can_add_module(matrix, TKM_AUDIT_MODULE_LIMIT, PART_L1_25_JITWINDOW, 128, 0) ||
        can_add_module(matrix, 1, PART_L1_25_JITWINDOW, 1, 0) ||
        !can_add_module(matrix, 1, PART_L1_25_JITWINDOW, 1, 1) ||
        !can_add_module(matrix, 1, PART_L1_25_JITNONCAUSAL, 1, 0)) return 0;
    for (int limit : {1, 4}) {
        TkmCompileJob jobs[17] = {};
        CompilePool pool;
        pool.jobs = jobs;
        pool.count = 17;
        pool.work = mock_compile;
        for (int i = 0; i < 17; ++i) jobs[i].channels = i;
        int used = dispatch(&pool, limit);
        if (used < 1 || used > limit) return 0;
        for (int i = 0; i < 17; ++i)
            if (jobs[i].completed != 1 || jobs[i].ok != (i != 7)) return 0;
    }
    return 1;
}

/* =========================================================================
   L1.25  Multi-arch NVRTC SASS zero-spill matrix (Large-C x FP16/BF16)
   ========================================================================= */
static char *guard_codegen_from_dsl(const char *dsl, int batch, TkmAuditPart hook = PART_ROOT,
                                    int dim = 0, int bf16 = -1) {
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return NULL;
    char err[256] = {0};
    if (!tkm_parse_dsl_safe(g, dsl, batch, err, sizeof(err))) {
        printf("  [L1.25 DSL parse FAIL] %s\n", err);
        tkm_graph_free(g);
        free(g);
        return NULL;
    }
    tkm_optimize_and_bind(g);
    bool valid = bf16 < 0 || g->compute_dtype == (bf16 ? TKM_DTYPE_BF16 : TKM_DTYPE_FP16);
    int node = -1;
    if (hook != PART_ROOT) {
        for (int i = 0; i < g->num_nodes; ++i) {
            if (!matches_hook(g->nodes[i], hook, dim)) continue;
            if (node >= 0) valid = false;
            node = i;
        }
        valid = valid && node >= 0;
    }
    if (!valid) {
        tkm_graph_free(g);
        free(g);
        return NULL;
    }
    tkm_plan_memory_ex(g, 1);
    char *src = tkm_codegen_cuda_string(g);
    if (src && (hook == PART_L1_25_JITWINDOW || hook == PART_L1_25_JITNONCAUSAL)) {
        // Match all three signatures against the same node and ABI version.
        const char *passes[] = {"fwd", "bwd_dq", "bwd_dkv"};
        for (const char *pass : passes) {
            char entry[80];
            snprintf(entry, sizeof(entry), "void tkm_jit_attn_%s_n%d_v2(", pass, node);
            if (!strstr(src, entry)) {
                free(src);
                src = NULL;
                break;
            }
        }
    }
    if (src && hook == PART_L1_25_JITGDNTILE) {
        char fwd[64], bwd[64];
        snprintf(fwd, sizeof(fwd), "void tkm_jit_gdn_fwd_n%d(", node);
        snprintf(bwd, sizeof(bwd), "void tkm_jit_gdn_bwd_n%d(", node);
        if (!strstr(src, fwd) || !strstr(src, bwd)) {
            free(src);
            src = NULL;
        }
    }
    tkm_graph_free(g);
    free(g);
    return src;
}

extern "C" int test_1_25_nvrtc_multi_arch_zero_spill(int strict_ieee, int verbose) {
    static const int Cs[] = { 24, 128, 512, 514, 1024, 2048, 4096, 8192 };
    enum { NUM_C = sizeof(Cs) / sizeof(Cs[0]), NUM_TPL = 5 };
    TkmCompileJob jobs[TKM_AUDIT_MODULE_LIMIT] = {};
    char labels[TKM_AUDIT_MODULE_LIMIT][96];
    int nj = 0, fails = 0;
    int all_archs = tkm_audit_all_archs();

    auto add = [&](TkmAuditPart part, const char *name, const char *axis, int dim, int dt, const char *dsl) {
        TKM_AUDIT_REQUIRE(can_add_module(jobs, nj, part, dim, dt));
        snprintf(labels[nj], sizeof(labels[nj]), "%s %s=%d %s", name, axis, dim, dt ? "BF16" : "FP16");
        bool hook = part == PART_L1_25_JITWINDOW || part == PART_L1_25_JITNONCAUSAL || part == PART_L1_25_JITGDNTILE;
        char *src = guard_codegen_from_dsl(dsl, 2, hook ? part : PART_ROOT, dim, dt);
        if (!src) {
            tkm_audit_replay_part(part);
            tkm_audit_problem("Codegen failure: %s", labels[nj]);
            printf("  [L1.25 Codegen FAIL] %s\n", labels[nj]);
            ++fails;
            return;
        }
        auto &job = jobs[nj];
        job.label = labels[nj];
        job.cuda_src = src;
        job.part = part;
        job.channels = dim;
        job.is_bf16 = dt;
        job.strict_ieee = strict_ieee;
        job.all_archs = all_archs;
        ++nj;
    };

    for (int dt = 0; dt < 2; dt++) {
        const char *dtype = dt ? "bf16" : "fp16";
        for (int ci = 0; ci < NUM_C; ci++) {
            int C = Cs[ci];
            for (int tpl = 0; tpl < NUM_TPL; tpl++) {
                static const TkmAuditPart templates[] = {
                    PART_L1_25_STANDALONENORM, PART_L1_25_FUSEDCTANORMACT,
                    PART_L1_25_ADALN, PART_L1_25_QKNORM, PART_L1_25_TWINGLU
                };
                static_assert(sizeof(templates) / sizeof(templates[0]) == NUM_TPL, "spill templates");
                if (!tkm_audit_part(templates[tpl])) continue;
                char dsl[1024];
                const char *tname = "";
                switch (tpl) {
                case 0: /* Standalone norm (Warp-per-row vec4 / Large-C vec4 / scalar CTA) */
                    tname = "StandaloneNorm";
                    snprintf(dsl, sizeof(dsl),
                             "input: 1x6x%d\ndtype: %s\nflow:\n  x: FC(%d) -> RMSNorm(1e-6) -> FC(%d)\n",
                             C, dtype, C, C);
                    break;
                case 1: /* Fused CTA norm + pointwise epilogue chain (multi-norm replay up to C=4096) */
                    if (C > 4096) continue;
                    tname = "FusedCtaNormAct";
                    snprintf(dsl, sizeof(dsl),
                             "input: 1x5x%d\ndtype: %s\nflow:\n  x: LN -> SiLU -> Softplus -> PReLU(0.25) -> RMSNorm -> GELU\n",
                             C, dtype);
                    break;
                case 2: /* AdaLN modulation (DiT) */
                    tname = "AdaLN";
                    snprintf(dsl, sizeof(dsl),
                             "input: 1x4x%d\ndtype: %s\nflow:\n"
                             "  temb: @input -> TimeEmbed(32) -> FC(64) -> SiLU -> FC(64)\n"
                             "  a: { x: @input, mod: @temb -> SiLU -> FC(%d) } -> AdaLN(1e-6) -> GELU\n",
                             C, dtype, 2 * C);
                    break;
                case 3: /* Complete heads spanning partial or multiple warps. */
                    if (ci >= 3) continue;
                    tname = "GenericQKNorm";
                    snprintf(dsl, sizeof(dsl),
                             "input: 1x5x%d\ndtype: %s\nflow:\n  x: QKNorm(d=%d)\n",
                             C, dtype, ci == 2 ? 256 : (ci == 1 ? 2 : 24));
                    break;
                default: /* Twin-branch GLU (horizontal twin FC merge + dual-track epilogue) */
                    tname = "TwinGLU";
                    snprintf(dsl, sizeof(dsl),
                             "input: 1x4x%d\ndtype: %s\nflow:\n"
                             "  f: RMSNorm -> { g: FC(%d)->SiLU, u: FC(%d) } -> Mul -> FC(%d)\n",
                             C, dtype, C, C, C);
                    break;
                }
                add(templates[tpl], tname, "C", C, dt, dsl);
            }
        }
        // Use the real head dimension, never a proxy index from Cs.
        static const struct { TkmAuditPart part; const char *name; int dim; } hooks[] = {
            {PART_L1_25_JITWINDOW, "JitWindow", 64},
            {PART_L1_25_JITWINDOW, "JitWindow", 80},
            {PART_L1_25_JITWINDOW, "JitWindow", 96},
            {PART_L1_25_JITWINDOW, "JitWindow", 128},
            {PART_L1_25_JITNONCAUSAL, "JitNonCausal", 128},
            {PART_L1_25_JITNONCAUSAL, "JitNonCausal", 160},
            {PART_L1_25_JITNONCAUSAL, "JitNonCausal", 256},
            {PART_L1_25_JITGDNTILE, "JitGdnTile", 120},
            {PART_L1_25_JITGDNTILE, "JitGdnTile", 128}
        };
        for (const auto &hook : hooks) {
            if (!tkm_audit_part(hook.part)) continue;
            int d = hook.dim;
            char dsl[512];
            if (hook.part == PART_L1_25_JITGDNTILE) {
                snprintf(dsl, sizeof(dsl),
                         "defop StateRule(s,k,v,u,g,b) = g*s+b*k*(v-g*u)\n"
                         "input: 1x19x%d\ndtype: %s\nflow:\n"
                         "  a: GatedDeltaNet(heads=1, d=%d, state_update=StateRule)\n", d, dtype, d);
            } else {
                snprintf(dsl, sizeof(dsl),
                         "defop WindowScore(s) = s * 0.75\ninput: 1x131x%d\ndtype: %s\nflow:\n"
                         "  a: { q: FC(%d), k: FC(%d), v: FC(%d) }"
                         " -> GQA(q=1, kv=1, d=%d, %s, score=WindowScore)\n",
                         d, dtype, d, d, d, d,
                         hook.part == PART_L1_25_JITWINDOW ? "causal=true, window=17" : "causal=false");
            }
            add(hook.part, hook.name, "d", d, dt, dsl);
        }
    }

    double t0 = tkm_audit_now_ms();
    if (!nj) {
        fprintf(stderr, "[L1.25 FAIL] no generated modules\n");
        return fails + 1;
    }
    int workers = tkm_audit_compile_jobs(jobs, nj, 1, verbose);
    double t1 = tkm_audit_now_ms();

    for (int i = 0; i < nj; i++) {
        if (!jobs[i].ok) {
            tkm_audit_spill(jobs[i].part, jobs[i].channels, jobs[i].is_bf16 ? "bf16" : "fp16", jobs[i].err);
            tkm_audit_problem("%s | %s", jobs[i].label, jobs[i].err);
            printf("  [L1.25 Zero-Spill FAIL] %-28s | %s\n", jobs[i].label, jobs[i].err);
            fails++;
        }
        free(jobs[i].cuda_src);
    }
    if (!fails) {
        int major, minor;
        TKM_AUDIT_REQUIRE(nvrtcVersion(&major, &minor) == NVRTC_SUCCESS);
        tkm_audit_record_targets(jobs, nj, major, minor);
    }
    if (verbose && fails == 0) {
        printf("  [L1.25 Multi-Arch NVRTC Zero-Spill PASS] %d kernel modules x %s archs (%.0f ms, %d threads)\n",
               nj, all_archs ? "all" : "fast", t1 - t0, workers);
    }
    return fails;
}

/* =========================================================================
   L1.27  Zero-spill gate negative control
   ========================================================================= */
extern "C" int tkm_audit_parse_ptxas_log(const char *log, size_t size, int arch, int expect_entry,
                                          char *err, size_t cap);

static int test_spill_log_evidence(void) {
#define ENTRY "ptxas info : Compiling entry function 'k' for 'sm_86'\r\n"
#define PROPS "ptxas info : Function properties for k\r\n"
#define COUNTS "  32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\r\n"
#define USED "ptxas info : Used 16 registers\r\n"
#define CLEAN ENTRY PROPS COUNTS USED
    const struct { const char *log; int arch, expect, ok, spill; } cases[] = {
        {CLEAN, 86, 1, 1, 0},
        {CLEAN "ptxas info : Compiling entry function", 86, 1, 0, 0},
        {CLEAN "ptxas info : Function properties for", 86, 1, 0, 0},
        {"ptxas info : ? bytes gmem\n", 86, 0, 0, 0},
        {ENTRY PROPS " 0 bytes spill stores, 0 bytes spill loads, 8 bytes spill loads\n" USED, 86, 1, 0, 0},
        {CLEAN "Function properties for helper\n" COUNTS, 86, 1, 1, 0},
        {"ptxas info : 0 bytes gmem\n", 86, 0, 1, 0},
        {"ptxas info : 0 bytes gmem\n", 86, 1, 0, 0},
        {NULL, 86, 1, 0, 0}, {"", 86, 0, 0, 0},
        {"tkm_zero_spill_audit.cu: warning\n", 86, 1, 0, 0},
        {CLEAN, 80, 1, 0, 0},
        {ENTRY PROPS COUNTS, 86, 1, 0, 0},
        {CLEAN ENTRY PROPS USED, 86, 1, 0, 0},
        {ENTRY "Function properties for other\n" COUNTS USED, 86, 1, 0, 0},
        {ENTRY PROPS " 0 bytes spill stores\n" USED, 86, 1, 0, 0},
        {ENTRY PROPS " -0 bytes spill stores, 0 bytes spill loads\n" USED, 86, 1, 0, 0},
        {ENTRY PROPS " ? bytes spill stores, 0 bytes spill loads\n" USED, 86, 1, 0, 0},
        {ENTRY PROPS " 4 bytes spill stores, 0 bytes spill loads\n" USED, 86, 1, 0, 1},
        {CLEAN ENTRY PROPS " 0 bytes spill stores, 8 bytes spill loads\n" USED, 86, 1, 0, 1}
    };
    static const char padded[] = CLEAN "\0";
    static const char embedded[] = CLEAN "\0" ENTRY;
#undef CLEAN
#undef USED
#undef COUNTS
#undef PROPS
#undef ENTRY
    int fails = 0;
    if (!tkm_audit_parse_ptxas_log(padded, sizeof(padded), 86, 1, NULL, 0) ||
        tkm_audit_parse_ptxas_log(embedded, sizeof(embedded), 86, 1, NULL, 0) ||
        tkm_audit_parse_ptxas_log(padded, strlen(padded), 86, 1, NULL, 0)) {
        printf("  [L1.27 Spill parser FAIL] log termination\n");
        ++fails;
    }
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char err[320] = {0};
        size_t size = cases[i].log ? strlen(cases[i].log) + 1 : 0;
        int ok = tkm_audit_parse_ptxas_log(cases[i].log, size, cases[i].arch, cases[i].expect, err, sizeof(err));
        if (ok != cases[i].ok || (!ok && (cases[i].spill ? strncmp(err, "SPILL ", 6)
                                                         : strncmp(err, "INCONCLUSIVE ", 13)))) {
            printf("  [L1.27 Spill parser FAIL] fixture %zu, ok=%d err='%s'\n", i, ok, err);
            ++fails;
        }
    }
    return fails;
}

/* Exercise the same host predicates as real cases. Never launch invalid
   kernels. A successful injected run means a guard silently accepted it. */
extern "C" int tkm_audit_control_checks(void) {
    double value = 1;
    TkmDiffStats stats;
    tkm_compute_diff_stats(&value, &value, 1, &stats);
    return !test_spill_log_evidence() && tkm_stats_pass(&stats, 0, 0, 1) &&
           tkm_audit_fa2_supported(8) && tkm_audit_fa2_matches(1, TKM_FA2_MMA64) &&
           tkm_audit_fa2_matches(0, TKM_FA2_WMMA32) && !tkm_audit_fa2_matches(0, 0);
}

extern "C" int tkm_audit_inject(const char *fault) {
    if (!strcmp(fault, "nan") || !strcmp(fault, "inf") || !strcmp(fault, "empty")) {
        double got = !strcmp(fault, "nan") ? NAN : 1;
        double ref = !strcmp(fault, "inf") ? INFINITY : 1;
        TkmDiffStats st;
        tkm_compute_diff_stats(&got, &ref, strcmp(fault, "empty") ? 1 : 0, &st);
        if (tkm_stats_pass(&st, 1, 1, 0)) return 0;
        if (!st.samples) fprintf(stderr, "[ERROR] empty comparison\n");
        else if (st.has_nan_or_inf) fprintf(stderr, "[FAIL] nonfinite %s\n", fault);
        else return 0;
    } else if (!strcmp(fault, "readback")) {
        double dst = 0;
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(NULL, 0, 0, &dst, 1));
        return 0;
    } else if (!strcmp(fault, "ptxas") || !strcmp(fault, "spill")) {
        const char *log = !strcmp(fault, "ptxas") ? "" :
            "ptxas info : Compiling entry function 'k' for 'sm_86'\n"
            "ptxas info : Function properties for k\n"
            " 8 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info : Used 16 registers\n";
        char err[256] = {};
        if (tkm_audit_parse_ptxas_log(log, strlen(log) + 1, 86, 1, err, sizeof(err))) return 0;
        fprintf(stderr, "%s\n", err);
    } else if (!strcmp(fault, "sm75")) {
        if (tkm_audit_fa2_supported(7)) return 0;
        fprintf(stderr, "[SKIP] FA2 MMA64 requires sm_80 or later\n");
    } else if (!strcmp(fault, "fallback")) {
        if (tkm_audit_fa2_matches(1, TKM_FA2_WMMA32)) return 0;
        fprintf(stderr, "[FAIL] expected=MMA64 actual=WMMA32\n");
    } else {
        fprintf(stderr, "[Audit CLI] Unknown self-test injection '%s'\n", fault);
        return 2;
    }
    return 1;
}

extern "C" int test_1_27_zero_spill_negative_control(int strict_ieee, int verbose) {
    /* 1024 threads x 2 CTAs/SM => <= 32 registers/thread; 64 volatile loads must stay live. */
    const char *probe =
        "extern \"C\" __global__ void __launch_bounds__(1024, 2)\n"
        "tkm_spill_probe(const volatile float* in, float* out, int n) {\n"
        "    float v[64];\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < 64; i++) v[i] = in[threadIdx.x + i * n];\n"
        "    float acc = 0.f;\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < 64; i++) {\n"
        "        acc = fmaf(v[i], v[(i * 7 + 13) & 63] + acc, 0.25f);\n"
        "    }\n"
        "#pragma unroll\n"
        "    for (int i = 0; i < 64; i++) out[threadIdx.x + i * n] = v[i] + acc;\n"
        "}\n";
    const char *clean =
        "extern \"C\" __global__ void __launch_bounds__(256)\n"
        "tkm_clean_probe(const float* __restrict__ in, float* __restrict__ out, int n) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (i < n) out[i] = in[i] * 2.0f + 1.0f;\n"
        "}\n";
    char err_neg[320] = {0}, err_pos[320] = {0};
    double start = tkm_audit_start_stage();
    int neg_ok = tkm_audit_nvrtc_verify_zero_spill_ex(probe, 0, strict_ieee, 0, err_neg, sizeof(err_neg));
    int pos_ok = tkm_audit_nvrtc_verify_zero_spill_ex(clean, 0, strict_ieee, 0, err_pos, sizeof(err_pos));
    tkm_audit_elapsed(STAGE_COMPILE, start);
    if (!neg_ok && !strncmp(err_neg, "SPILL ", 6)) tkm_audit_spill(PART_ROOT, 0, NULL, err_neg);
    int fails = test_spill_log_evidence();
    if (neg_ok || strncmp(err_neg, "SPILL ", 6) != 0) {
        printf("  [L1.27 Spill Gate Negative Control FAIL] register-starved probe was NOT rejected (err='%s')\n", err_neg);
        fails++;
    }
    if (!pos_ok) {
        printf("  [L1.27 Spill Gate Positive Control FAIL] trivial kernel rejected: %s\n", err_pos);
        fails++;
    }
    /* A second identical compile must still have usable ptxas evidence. */
    if (pos_ok && !tkm_audit_nvrtc_verify_zero_spill_ex(clean, 0, strict_ieee, 0, err_pos, sizeof(err_pos))) {
        printf("  [L1.27 Spill Gate Repeat Control FAIL] missing repeat evidence: %s\n", err_pos);
        fails++;
    }
    if (verbose && fails == 0) {
        printf("  [L1.27 Spill Gate Controls PASS] probe rejected -> %s\n", err_neg);
    }
    return fails;
}

/* =========================================================================
   L1.26  KV-Cache / Paged-KV sub-graph launch ABI parity
   ========================================================================= */
extern "C" int test_1_26_kv_subgraph_abi_parity(int strict_ieee, int verbose) {
    (void)strict_ieee;
    static const int Cs[] = { 24, 128, 256, 512, 514, 1024, 4096 };
    static const int seqs[] = { 1, 5, 16, 33 };
    int fails = 0, checks = 0;
    for (int dt = 0; dt < 2; dt++) {
        for (size_t ci = 0; ci < sizeof(Cs) / sizeof(Cs[0]); ci++) {
            int C = Cs[ci];
            char dsl[1536];
            if (C % 128 == 0) {
                int qh = C / 64, kvh = (C / 128 > 0) ? C / 128 : 1;
                snprintf(dsl, sizeof(dsl),
                         "input: tokens 1x64\ndtype: %s\nflow:\n"
                         "  emb: Embedding(256, %d)\n"
                         "  attn: { b: RMSNorm(1e-6) -> { q: FC(%d, bias=false)->QKNorm->RoPE, k: FC(%d, bias=false)->QKNorm->RoPE, v: FC(%d, bias=false) }"
                         " -> GQA(q=%d, kv=%d, d=64, causal=true) -> FC(%d, bias=false), s: Identity } -> Add\n"
                         "  ffn: { b: RMSNorm(1e-6) -> { g: FC(%d, bias=false)->SiLU, u: FC(%d, bias=false) } -> Mul -> FC(%d, bias=false), s: Identity } -> Add\n"
                         "  out: LN -> SiLU -> RMSNorm(1e-6)\n"
                         "  head: FC(256, tie=emb, bias=false)\n",
                         dt ? "bf16" : "fp16", C, C, kvh * 64, kvh * 64, qh, kvh, C, 2 * C, 2 * C, C);
            } else {
                /* Non-128-multiple widths: pointwise / norm-only trunk (sub-warp + odd-C CTA paths) */
                snprintf(dsl, sizeof(dsl),
                         "input: tokens 1x64\ndtype: %s\nflow:\n"
                         "  emb: Embedding(256, %d)\n"
                         "  blk: { b: RMSNorm(1e-6) -> FC(%d, bias=false) -> SiLU, s: Identity } -> Add\n"
                         "  out: LN -> GELU -> RMSNorm(1e-6)\n"
                         "  head: FC(256, tie=emb, bias=false)\n",
                         dt ? "bf16" : "fp16", C, C);
            }
            TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
            char perr[256] = {0};
            if (!g || !tkm_parse_dsl_safe(g, dsl, 1, perr, sizeof(perr))) {
                printf("  [L1.26 DSL parse FAIL] C=%d %s: %s\n", C, dt ? "BF16" : "FP16", perr);
                if (g) { tkm_graph_free(g); free(g); }
                fails++;
                continue;
            }
            tkm_optimize_and_bind(g);
            tkm_plan_memory_ex(g, 0);
            for (size_t si = 0; si < sizeof(seqs) / sizeof(seqs[0]); si++) {
                for (int bsz = 1; bsz <= 3; bsz += 2) {
                    char err[384] = {0};
                    checks++;
                    if (!tkm_audit_verify_kv_subgraph_abi_parity(g, -1, bsz, seqs[si], err, sizeof(err))) {
                        printf("  [L1.26 KV Sub-Graph ABI Parity FAIL] C=%d %s B=%d seq=%d | %s\n",
                               C, dt ? "BF16" : "FP16", bsz, seqs[si], err);
                        fails++;
                    }
                }
            }
            tkm_graph_free(g);
            free(g);
        }
    }
    if (verbose && fails == 0) {
        printf("  [L1.26 KV/Paged-KV Sub-Graph ABI Parity PASS] %d (C, dtype, batch, seq) combos\n", checks);
    }
    return fails;
}

/* =========================================================================
   L1.24  Simulated sm_count dispatch sweep vs FP64 CPU reference (GPU only)
   ========================================================================= */
typedef struct {
    const char *name;
    int C, groups, k, stride, pad, causal, W, B;
} TkmConv1dSweepCase;

static int conv1d_sweep_one(const TkmConv1dSweepCase *cs, int strict_ieee, int verbose) {
    static const int sms[] = { 20, 30, 80, 132, 192 };
    char dsl[512];
    if (cs->causal) {
        snprintf(dsl, sizeof(dsl),
                 "input: 1x%dx%d\nflow:\n  c: Conv1D(c=%d, k=%d, causal=true, groups=%d, bias=false)\n",
                 cs->W, cs->C, cs->C, cs->k, cs->groups);
    } else {
        snprintf(dsl, sizeof(dsl),
                 "input: 1x%dx%d\nflow:\n  c: Conv1D(c=%d, k=%d, s=%d, p=%d, groups=%d, bias=false)\n",
                 cs->W, cs->C, cs->C, cs->k, cs->stride, cs->pad, cs->groups);
    }
    TkmRuntime *rt = tkm_audit_compile_dsl(dsl, cs->B, 1, 1, 1, strict_ieee);
    if (!rt) {
        printf("  [L1.24 sm-sweep FAIL] %s: compile failed\n", cs->name);
        return 1;
    }
    const TkmGraph *g = tkm_runtime_get_graph(rt);
    int nid = g->num_nodes - 1;
    while (nid > 0 && g->nodes[nid].dead) nid--;
    int in_dim = 0, out_dim = 0;
    TKM_AUDIT_REQUIRE(tkm_audit_get_node_dims(rt, nid, &in_dim, &out_dim));
    size_t wn = (size_t)in_dim * (size_t)out_dim;
    size_t n_in  = (size_t)cs->B * g->nodes[0].H * g->nodes[0].W * g->nodes[0].C;
    size_t n_out = (size_t)cs->B * g->nodes[nid].H * g->nodes[nid].W * g->nodes[nid].C;
    int W_out = g->nodes[nid].W;

    float  *x_f    = (float*)malloc(n_in * sizeof(float));
    float  *dout_f = (float*)malloc(n_out * sizeof(float));
    double *x_d    = (double*)malloc(n_in * sizeof(double));
    double *dout_d = (double*)malloc(n_out * sizeof(double));
    double *dW_got = (double*)calloc(wn ? wn : 1, sizeof(double));
    double *dx_got = (double*)malloc(n_in * sizeof(double));
    for (size_t i = 0; i < n_in; i++)  { x_f[i] = 0.6f * sinf((float)(i + 3) * 0.173f); x_d[i] = x_f[i]; }
    for (size_t i = 0; i < n_out; i++) { dout_f[i] = 0.4f * cosf((float)(i + 1) * 0.291f); dout_d[i] = dout_f[i]; }

    TkmCpuRef ref;
    tkm_cpu_ref_init(&ref, g);
    TKM_AUDIT_REQUIRE(tkm_cpu_ref_sync_params_from_gpu(&ref, rt, 1));
    tkm_cpu_ref_forward(&ref, x_d, NULL, 0);
    tkm_cpu_ref_backward(&ref, NULL, dout_d);

    int hw_sm = tkm_audit_get_runtime_sm_count(rt);
    int fails = 0;
    double worst_dw = 0.0, worst_dx = 0.0;
    for (size_t s = 0; s < sizeof(sms) / sizeof(sms[0]); s++) {
        tkm_audit_set_runtime_sm_count(rt, sms[s]);
        TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x_f, NULL, dout_f, 1, 7u, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_node_grads(rt, nid, dW_got, NULL, NULL, NULL));
        TKM_AUDIT_REQUIRE(tkm_audit_pull_arena_tensor(rt, 0, 1, dx_got, n_in));
        TkmDiffStats sw, sx;
        tkm_compute_diff_stats(dW_got, ref.params[nid].dW, wn, &sw);
        tkm_compute_diff_stats(dx_got, ref.grads[0], n_in, &sx);
        if (sw.max_abs_err > worst_dw) worst_dw = sw.max_abs_err;
        if (sx.max_abs_err > worst_dx) worst_dx = sx.max_abs_err;
        if (!tkm_stats_pass(&sw, 2e-2, 2e-2, 0.9995) || !tkm_stats_pass(&sx, 1e-2, 2e-2, 0.9995)) {
            printf("  [L1.24 sm-sweep FAIL] %-30s sm=%3d dw_tot=%zu BW=%d | dW abs=%.3e cos=%.6f nan=%d (idx %zu got %.4f ref %.4f) | dx abs=%.3e cos=%.6f\n",
                   cs->name, sms[s], wn, cs->B * W_out, sw.max_abs_err, sw.cosine_sim, sw.has_nan_or_inf,
                   sw.worst_idx, sw.worst_got, sw.worst_ref, sx.max_abs_err, sx.cosine_sim);
            fails++;
        }
    }
    tkm_audit_set_runtime_sm_count(rt, hw_sm);
    if (tkm_audit_get_runtime_sm_count(rt) != hw_sm) {
        printf("  [L1.24 sm-sweep FAIL] %s: failed to restore sm_count=%d\n", cs->name, hw_sm);
        fails++;
    }
    if (verbose && fails == 0) {
        printf("  [L1.24 sm-sweep PASS] %-30s dw_tot=%-6zu BW=%-4d | 5 sm_count levels | worst dW=%.2e dx=%.2e\n",
               cs->name, wn, cs->B * W_out, worst_dw, worst_dx);
    }
    tkm_cpu_ref_free(&ref);
    free(x_f); free(dout_f); free(x_d); free(dout_d); free(dW_got); free(dx_got);
    tkm_runtime_free(rt);
    return fails;
}

extern "C" int test_1_24_sm_count_dispatch_sweep(int strict_ieee, int verbose) {
    /* dw_tot = k * (C / groups) * C ; BW = B * W_out.
     * Dispatch: 1D-CTA (dw_tot<=256 && BW>=128) | 2D-CTA (dw_tot<=clamp(sm*256,4096,20480) && BW>=bw_min)
     *           | atomic fallback. Cases are chosen to straddle each threshold at different sm_count. */
    static const TkmConv1dSweepCase cases[] = {
        { "Depthwise 1D-CTA dw=192",      64, 64, 3, 1, 0, 1,  96, 2 },
        { "Depthwise 1D-CTA odd W=7",     64, 64, 3, 1, 0, 1,   7, 1 },
        { "Grouped g=6 dw=6144 (5120|..)", 96,  6, 4, 1, 0, 1,  80, 2 },
        { "Grouped s=2 dw=20480 W_out=150", 128, 4, 5, 2, 2, 0, 300, 1 },
        { "Grouped odd dw=2166 BW=40",    38,  2, 3, 1, 0, 1,  40, 1 },
        { "Grouped W_out=1 tail",         64,  8, 3, 2, 1, 0,   2, 3 },
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        fails += conv1d_sweep_one(&cases[i], strict_ieee, verbose);
    return fails;
}

/* =========================================================================
   L1.28  v13-v14 Headless Guards: Bad-DSL Fail-Fast, defop, Arena JSON
   ========================================================================= */
enum GuardStage { GUARD_ACCEPTED, GUARD_PARSE, GUARD_BIND };

static bool rejected_for(GuardStage actual, GuardStage expected,
                         const char *diagnostic, const char *reason) {
    const char *prefix = expected == GUARD_PARSE ? "[TKM Parse Error] " : "[TKM Shape Error] ";
    return actual == expected && expected != GUARD_ACCEPTED && reason && *reason &&
           diagnostic && !strncmp(diagnostic, prefix, strlen(prefix)) && strstr(diagnostic, reason);
}

extern "C" int test_1_28_headless_v13_v14_guards(int strict_ieee, int verbose) {
    int fails = 0;
    /* Match the failing stage and the violated rule. OOM and unrelated
       syntax errors must never satisfy a shape rejection. */
    static const struct {
        const char *name;
        GuardStage stage;
        const char *reason, *dsl;
    } bad_cases[] = {
        { "odd_channel", GUARD_BIND, "odd channel count",
          "input: 1x1x15\nflow:\n  x: SiLU\n" },
        { "conv_k0", GUARD_BIND, "kernel (0)",
          "input: 8x8x4\nflow:\n  c: Conv(c=8, k=0)\n" },
        { "aug_after_fc", GUARD_BIND, "must directly follow image Input",
          "input: 8x8x4\nflow:\n  a: FC(8) -> RandShift(2)\n" },
        { "tie_missing", GUARD_BIND, "target 'missing' invalid",
          "input: tokens 1x8\nflow:\n  emb: Embedding(64, 32)\n  h: FC(64, tie=missing, bias=false)\n" },
        { "pixelshuffle", GUARD_BIND, "requires divisible H/W",
          "input: 4x4x4\nflow:\n  p: PixelShuffle(3)\n" },
        { "mrope_sum", GUARD_BIND, "summing to head_dim/2",
          "input: 1x4x64\nflow:\n  r: RoPE(mrope_t=8, mrope_h=8, mrope_w=8)\n" },
        { "moe_topk", GUARD_BIND, "1<=top_k<=min(experts,16)",
          "input: tokens 1x8\nflow:\n  e: Embedding(32, 64)\n  m: MoE(experts=4, top_k=5, interm=64)\n" },
        { "qkn_grow", GUARD_BIND, "must preserve input C=",
          "input: 1x5x60\nflow:\n  x: QKNorm(c=120, d=30)\n" },
        { "qkn_shrink", GUARD_BIND, "must preserve input C=",
          "input: 1x5x120\nflow:\n  x: QKNorm(out=60, d=30)\n" },
        { "qkn_dim", GUARD_BIND, "must preserve input C=",
          "input: 1x5x60\nflow:\n  x: QKNorm(dim=30, d=30)\n" },
        { "qkn_d_zero", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x64\nflow:\n  x: QKNorm(d=0)\n" },
        { "qkn_d_frac", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x60\nflow:\n  x: QKNorm(d=6.5)\n" },
        { "qkn_d_round", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x60\nflow:\n  x: QKNorm(d=6.0000001)\n" },
        { "qkn_d_suffix", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x60\nflow:\n  x: QKNorm(d=6x)\n" },
        { "qkn_d_neg", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x60\nflow:\n  x: QKNorm(d=-6)\n" },
        { "qkn_d_nan", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x64\nflow:\n  x: QKNorm(d=nan)\n" },
        { "qkn_d_inf", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x64\nflow:\n  x: QKNorm(d=inf)\n" },
        { "qkn_d_range", GUARD_PARSE, "QKNorm d must be a positive integer within int range",
          "input: 1x5x64\nflow:\n  x: QKNorm(d=2147483648)\n" },
        { "qkn_partial", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x96\nflow:\n  x: QKNorm\n" },
        { "qkn_zero_eps", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x64\nflow:\n  x: QKNorm(eps=0)\n" },
        { "qkn_nan_eps", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x64\nflow:\n  x: QKNorm(eps=nan)\n" },
        { "qkn_inf_eps", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x64\nflow:\n  x: QKNorm(eps=1e50)\n" },
        { "qkn_eps", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x64\nflow:\n  x: QKNorm(d=64, eps=-1)\n" },
        { "qkn_odd", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x96\nflow:\n  x: QKNorm(d=3)\n" },
        { "qkn_too_wide", GUARD_BIND, "even head_dim dividing C and finite positive eps",
          "input: 1x4x64\nflow:\n  x: QKNorm(d=128)\n" },
        { "rope2d_odd", GUARD_BIND, "H>1, W>1",
          "input: 1x5x80\nflow:\n  r: RoPE(mode=2d, d=80)\n" },
        { "conv1d_groups", GUARD_BIND, "divisible groups",
          "input: 1x8x16\nflow:\n  c: Conv1D(c=16, k=3, groups=5)\n" },
        { "gdn_hd", GUARD_BIND, "0 < head_dim <= 128",
          "input: 1x8x64\nflow:\n  g: GatedDeltaNet(heads=2, d=256)\n" },
        { "crossgqa_qkv", GUARD_BIND, "divisible q/kv heads",
          "input: 1x8x64\nflow:\n  x: CrossGQA(q=3, kv=2, d=32)\n" },
        { "groupnorm_div", GUARD_BIND, "divisible by groups>0",
          "input: 8x8x30\nflow:\n  g: GroupNorm(groups=8)\n" },
        { "pixelunshuffle", GUARD_BIND, "divisible by scale^2",
          "input: 4x4x6\nflow:\n  u: PixelUnshuffle(2)\n" },
    };
    const char *sample = "[TKM Shape Error] requires even channels";
    if (!rejected_for(GUARD_BIND, GUARD_BIND, sample, "even channels") ||
        rejected_for(GUARD_ACCEPTED, GUARD_BIND, sample, "even channels") ||
        rejected_for(GUARD_PARSE, GUARD_BIND, sample, "even channels") ||
        rejected_for(GUARD_BIND, GUARD_BIND, sample, "wrong reason") ||
        rejected_for(GUARD_BIND, GUARD_BIND, "", "even channels")) {
        fprintf(stderr, "  [L1.28 FAIL] rejection matcher accepted invalid evidence\n");
        ++fails;
    }
    for (const auto &bad : bad_cases) {
        TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        TKM_AUDIT_REQUIRE(g);
        char err[512] = {0};
        GuardStage stage = GUARD_ACCEPTED;
        if (!tkm_parse_dsl_safe(g, bad.dsl, 1, err, sizeof(err))) stage = GUARD_PARSE;
        else if (!tkm_optimize_and_bind_safe(g, err, sizeof(err))) stage = GUARD_BIND;
        if (!rejected_for(stage, bad.stage, err, bad.reason)) {
            fprintf(stderr, "  [L1.28 FAIL] %s expected %s '%s', got %s: %s\n", bad.name,
                    bad.stage == GUARD_PARSE ? "parse" : "bind", bad.reason,
                    stage == GUARD_PARSE ? "parse" : stage == GUARD_BIND ? "bind" : "success", err);
            tkm_audit_problem("%s expected '%s', got %s", bad.name, bad.reason, err);
            ++fails;
        } else if (verbose) {
            printf("  [L1.28 Guard] %s %s: %s\n", bad.name, stage == GUARD_PARSE ? "parse" : "bind", bad.reason);
        }
        tkm_graph_free(g);
        free(g);
    }

    /* 2. Custom defop AST + graph-scoped isolation + Arena JSON export + NVRTC zero-spill */
    {
        const char *defop_dsl =
            "defop MySwish(u) = where(u, u * sigmoid(fval * u), 0.1 * u)\n"
            "defop MyParam(t, w) = t * tanh(log1p(exp(w * t)))\n"
            "input: 1x8x128\n"
            "flow:\n"
            "  a: RMSNorm(1e-6) -> { g: FC(256)->MySwish(1.5), u: FC(256)->MyParam(1.0) } -> Mul -> FC(128)\n";
        TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        char err[320] = {0};
        if (!tkm_parse_dsl_safe(g, defop_dsl, 2, err, sizeof(err)) ||
            !tkm_optimize_and_bind_safe(g, err, sizeof(err))) {
            printf("  [L1.28 defop Headless FAIL] %s\n", err);
            fails++;
        } else {
            tkm_plan_memory_ex(g, 1);
            char *json = tkm_graph_export_arena_json(g, 1);
            if (!json || !strstr(json, "\"arena_bytes\"") || !strstr(json, "\"groups\"")) {
                printf("  [L1.28 Arena JSON FAIL] invalid or empty JSON export\n");
                fails++;
            }
            if (json) tkm_free_string(json);

            char *src = tkm_codegen_cuda_string(g);
            if (!src || !tkm_audit_nvrtc_verify_zero_spill_ex(src, 0, strict_ieee, 0, err, sizeof(err))) {
                printf("  [L1.28 defop Zero-Spill FAIL] %s\n", err);
                fails++;
            }
            // The original x spelling must produce the same forward and
            // backward source, including both operands of the fused pair.
            const char *canonical =
                "defop MySwish(x) = where(x, x * sigmoid(fval * x), 0.1 * x)\n"
                "defop MyParam(x, w) = x * tanh(log1p(exp(w * x)))\n"
                "input: 1x8x128\n"
                "flow:\n"
                "  a: RMSNorm(1e-6) -> { g: FC(256)->MySwish(1.5), u: FC(256)->MyParam(1.0) } -> Mul -> FC(128)\n";
            TkmGraph *base = (TkmGraph*)calloc(1, sizeof(TkmGraph));
            char *expected = NULL;
            if (base && tkm_parse_dsl_safe(base, canonical, 2, err, sizeof(err)) &&
                tkm_optimize_and_bind_safe(base, err, sizeof(err))) {
                tkm_plan_memory_ex(base, 1);
                expected = tkm_codegen_cuda_string(base);
            }
            if (!expected || !src || strcmp(expected, src)) {
                printf("  [L1.28 defop input binding FAIL] generated CUDA differs\n");
                fails++;
            }
            if (expected) tkm_free_string(expected);
            if (base) tkm_graph_free(base);
            free(base);
            if (src) tkm_free_string(src);
        }
        tkm_graph_free(g);
        free(g);
    }

    if (verbose && fails == 0) {
        printf("  [L1.28 Headless v13-v14 Guards PASS] %zu bad-DSL traps + defop + Arena JSON\n",
               sizeof(bad_cases) / sizeof(bad_cases[0]));
    }
    return fails;
}

/* =========================================================================
   L1.24b  Compact High-Density GPU Boundary Suite (--sanitizer-fast)
   ========================================================================= */
extern "C" int tkm_audit_guard_arenas(TkmRuntime *, const float *, const float *,
                                       float *, float *, size_t);

static int check_guarded_residual(int strict_ieee, int verbose) {
    enum { N = 3 * 66 };
    float x[N], dy[N], y[N], dx[N];
    for (int pass = 1; pass <= 2; ++pass) {
        TkmRuntime *rt = tkm_audit_compile_dsl(
            "input: 1x3x66\nflow:\n  r: { main: Scale(2), skip: Identity } -> Add",
            1, 0, 0, 1, strict_ieee);
        TKM_AUDIT_REQUIRE(rt);
        for (int i = 0; i < N; ++i) {
            x[i] = (float)(1 + i % 31) * (pass == 1 ? 0.125f : -0.25f);
            dy[i] = (float)(1 + i % 7) * pass;
            y[i] = dx[i] = NAN;
        }
        int ok = tkm_audit_guard_arenas(rt, x, dy, y, dx, N);
        tkm_runtime_free(rt);
        if (!ok) return 1;
        for (int i = 0; i < N; ++i) {
            if (y[i] != 3 * x[i] || dx[i] != 3 * dy[i]) {
                tkm_audit_problem("Residual pass=%d index=%d y=%g dx=%g", pass, i, y[i], dx[i]);
                return 1;
            }
        }
    }
    if (verbose) printf("  [Arena] guarded residual and accumulated gradient OK\n");
    return 0;
}

extern "C" int test_1_24b_sanitizer_boundary_suite(int strict_ieee, int verbose) {
    int fails = 0;

    fails += check_guarded_residual(strict_ieee, verbose);

    /* 1. Multi-warp SoftmaxMSE / SoftmaxFocal (C=131 odd > 32) + NaN poison propagation */
    {
        static const char *losses[] = { "SoftmaxMSE", "SoftmaxFocal(2.0)" };
        for (int li = 0; li < 2; li++) {
            char dsl[256];
            snprintf(dsl, sizeof(dsl),
                     "input: 1x4x132\nflow:\n  h: FC(131) -> %s\n", losses[li]);
            TkmRuntime *rt = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
            if (!rt) { printf("  [L1.24b %s compile FAIL]\n", losses[li]); fails++; continue; }
            float x[2 * 4 * 132];
            uint8_t lbl[2 * 4];
            for (int i = 0; i < 2 * 4 * 132; i++) x[i] = 0.2f * sinf((float)(i + 1) * 0.13f);
            for (int i = 0; i < 8; i++) lbl[i] = (uint8_t)(i * 13 % 131);
            float loss = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 11u, &loss));
            if (!isfinite(loss)) {
                printf("  [L1.24b %s FAIL] non-finite loss=%.4f on clean input\n", losses[li], loss);
                fails++;
            }
            /* Inject a single NaN into input: must poison loss (must NOT be silently swallowed) */
            x[17] = NAN;
            float nan_loss = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 11u, &nan_loss));
            if (!isnan(nan_loss)) {
                printf("  [L1.24b %s NaN-Poison FAIL] NaN input produced finite loss=%.6f!\n", losses[li], nan_loss);
                fails++;
            }
            tkm_runtime_free(rt);
        }
    }

    /* 2. Activation Checkpointing + GELU_BIAS epilogue backward (memcheck/initcheck guard) */
    {
        const char *dsl =
            "input: 1x8x64\nflow:\n"
            "  blk x 2: {\n"
            "    b: RMSNorm(1e-6) -> FC(128) -> GELU -> FC(64)\n"
            "    s: Identity\n"
            "  } -> Add\n"
            "  hd: RMSNorm(1e-6) -> FC(16) -> SoftmaxCE\n";
        TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        tkm_parse_dsl(g, dsl, 2);
        tkm_graph_set_checkpointing(g, 1);
        tkm_optimize_and_bind(g);
        tkm_plan_memory_ex(g, 1);
        char *src = tkm_codegen_cuda_string(g);
        TkmRuntime *rt = tkm_audit_ignite(g, src, 1, strict_ieee);
        if (src) tkm_free_string(src);
        tkm_graph_free(g);
        free(g);
        if (!rt) {
            printf("  [L1.24b Checkpointing+GELU_BIAS FAIL] ignite failed\n");
            fails++;
        } else {
            float x[2 * 8 * 64];
            uint8_t lbl[2 * 8];
            for (int i = 0; i < 2 * 8 * 64; i++) x[i] = 0.3f * cosf((float)(i + 1) * 0.19f);
            for (int i = 0; i < 16; i++) lbl[i] = (uint8_t)(i % 16);
            float loss = 0.0f;
            TKM_AUDIT_REQUIRE(tkm_audit_exec_fwd_bwd_only(rt, x, lbl, NULL, 1, 3u, &loss));
            if (!isfinite(loss)) {
                printf("  [L1.24b Checkpointing+GELU_BIAS FAIL] non-finite loss=%.4f\n", loss);
                fails++;
            }
            tkm_runtime_free(rt);
        }
    }

    /* 3. CUDA Graph Capture + Dynamic Replay numerical equivalence across v11-v14 ops */
    {
        const char *dsl =
            "input: 1x8x64\n"
            "optimizer: adamw(wd=0.01, grad_clip=1.0, loss_scale=1.0)\n"
            "flow:\n"
            "  c: Conv1D(c=64, k=3, causal=true, groups=8, bias=false) -> SiLU\n"
            "  g: { b: RMSNorm(1e-6) -> GatedDeltaNet(heads=2, d=32), s: Identity } -> Add\n"
            "  m: { b: RMSNorm(1e-6) -> MoE(experts=4, top_k=2, interm=64), s: Identity } -> Add\n"
            "  h: FC(12) -> SoftmaxCE\n";
        TkmRuntime *rt_graph = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        TkmRuntime *rt_eager = tkm_audit_compile_dsl(dsl, 2, 1, 1, 1, strict_ieee);
        if (!rt_graph || !rt_eager) {
            printf("  [L1.24b Graph-vs-Eager FAIL] compile failed\n");
            if (rt_graph) tkm_runtime_free(rt_graph);
            if (rt_eager) tkm_runtime_free(rt_eager);
            fails++;
        } else {
            /* Sync weights so both runtimes start identical */
            const TkmGraph *gg = tkm_runtime_get_graph(rt_graph);
            TkmCpuRef tmp;
            tkm_cpu_ref_init(&tmp, gg);
            int synced = tkm_cpu_ref_sync_params_from_gpu(&tmp, rt_graph, 0);
            for (int i = 1; i < gg->num_nodes; i++) {
                if (!gg->nodes[i].dead && !tkm_audit_push_node_params(rt_eager, i, &tmp.params[i])) synced = 0;
            }
            tkm_cpu_ref_free(&tmp);

            if (!synced) {
                fprintf(stderr, "[L1.24b Graph-vs-Eager FAIL] parameter setup failed\n");
                tkm_runtime_free(rt_graph);
                tkm_runtime_free(rt_eager);
                return fails + 1;
            }
            float x1[2 * 8 * 64], x2[2 * 8 * 64];
            uint8_t l1[16], l2[16];
            for (int i = 0; i < 2 * 8 * 64; i++) {
                x1[i] = 0.25f * sinf((float)(i + 1) * 0.23f);
                x2[i] = 0.25f * cosf((float)(i + 5) * 0.17f);
            }
            for (int i = 0; i < 16; i++) { l1[i] = (uint8_t)(i % 12); l2[i] = (uint8_t)((i * 5 + 3) % 12); }

            /* Step 1 (captures graph) + Step 2 (replays graph with DIFFERENT input/labels/lr) */
            const void *first_exec = NULL;
            float lg1 = tkm_runtime_step(rt_graph, x1, l1, 1e-3f);
            float le1 = tkm_audit_step_eager(rt_eager,   x1, l1, 1e-3f);
            int state1 = tkm_audit_compare_adamw_step(rt_graph, rt_eager, 1, &first_exec);
            float lg2 = tkm_runtime_step(rt_graph, x2, l2, 2e-3f);
            float le2 = tkm_audit_step_eager(rt_eager,   x2, l2, 2e-3f);
            int state2 = tkm_audit_compare_adamw_step(rt_graph, rt_eager, 2, &first_exec);
            float lg3 = tkm_runtime_step(rt_graph, x1, l1, 0.5e-3f);
            float le3 = tkm_audit_step_eager(rt_eager, x1, l1, 0.5e-3f);
            int state3 = tkm_audit_compare_adamw_step(rt_graph, rt_eager, 3, &first_exec);
            if (!state3 || !tkm_audit_close(lg3, le3, 1e-4)) {
                printf("  [L1.24b Graph-vs-Eager Replay FAIL] state3=%d loss=(%g vs %g)\n", state3, lg3, le3);
                fails++;
            }
            if (!state1 || !state2 || !tkm_audit_close(lg1, le1, 1e-4) ||
                !tkm_audit_close(lg2, le2, 1e-4)) {
                printf("  [L1.24b Graph-vs-Eager Replay FAIL] state=%d/%d step1=(%.6f vs %.6f) step2=(%.6f vs %.6f)\n",
                       state1, state2, lg1, le1, lg2, le2);
                fails++;
            }
            tkm_runtime_free(rt_graph);
            tkm_runtime_free(rt_eager);
        }
    }

    if (verbose && fails == 0) {
        printf("  [L1.24b Sanitizer Boundary Suite PASS] Softmax NaN-poison + Ckpt+GELU + v11-14 Graph Replay\n");
    }
    return fails;
}

/* =========================================================================
   Public entry points
   ========================================================================= */
extern "C" int test_qknorm_layout(int strict_ieee, int verbose) {
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return 1;
    char err[512] = {};
    const char *dsl = "input: 1x5x60\nflow:\n  x: SiLU -> QKNorm(d=30)";
    int ok = tkm_parse_dsl_safe(g, dsl, 1, err, sizeof(err)) &&
             tkm_optimize_and_bind_safe(g, err, sizeof(err));
    int fails = 0;
    if (!ok || g->num_groups != 2 || !g->groups[1].is_qkv_prep ||
        g->groups[1].count != 1 || g->nodes[g->groups[1].node_ids[0]].op != OP_QKNORM ||
        g->groups[1].bwd_sig.block_x != 256) {
        printf("  [QKNorm FAIL] expected a dedicated eight-warp reduction after SiLU: %s\n", err);
        ++fails;
    }
    tkm_graph_free(g);
    free(g);

    // 16 rows per tile x 2^27 heads exceeds INT_MAX. Compile without allocating
    // the huge GPU arena or executing a kernel with a deliberately large shape.
    char *src = guard_codegen_from_dsl("input: 1x1x268435456\nflow:\n  x: QKNorm(d=2)", 1);
    if (!src || !strstr(src, "2147483648ULL") ||
        !tkm_audit_nvrtc_verify_zero_spill_ex(src, 0, strict_ieee, 0, err, sizeof(err))) {
        printf("  [QKNorm FAIL] wide tile code generation: %s\n", err);
        ++fails;
    }
    if (src) tkm_free_string(src);
    // Exercise 16/32-lane groups, direct and shared additions, and
    // a head count that needs a separate scan.
    const int cases[][2] = {{24, 4}, {48, 2}, {48, 3}, {48, 8}};
    for (const auto &c : cases) {
        int hd = c[0], heads = c[1];
        char shape[128];
        snprintf(shape, sizeof(shape), "input: 1x513x%d\nflow:\n  x: QKNorm(d=%d)", heads * hd, hd);
        char *code = guard_codegen_from_dsl(shape, 1);
        err[0] = 0;
        if (!code || !tkm_audit_nvrtc_verify_zero_spill_ex(code, 0, strict_ieee, 0, err, sizeof(err))) {
            printf("  [QKNorm FAIL] %d heads, D%d: %s\n", heads, hd, err);
            ++fails;
        }
        if (code) tkm_free_string(code);
    }
    if (verbose && !fails) printf("  [QKNorm] isolated reduction and wide tile verified\n");
    return fails;
}

/* Check optimizer decisions even on hosted runners without a GPU. */
extern "C" int test_fusion_contracts(int strict_ieee, int verbose) {
    (void)strict_ieee;
    const struct {
        const char *name, *dsl;
        int scales, qkv, twin, norms, rope_kernels;
    } cases[] = {
        {"exclusive scale", "input: 1x4x64\nflow:\n  a: Scale(2) -> Scale(3)", 1,0,0,0,0},
        {"shared after bypass", "input: 1x4x64\nflow:\n  a: Scale(2) -> Drop(0) -> { x: Scale(3), y: SiLU } -> Add", 2,0,0,0,0},
        {"pointwise twin", "input: 1x5x64\nflow:\n  a: { l: FC(64, bias=false)->SiLU, r: FC(64, bias=false) } -> Mul", 0,0,1,0,0},
        {"twin norm", "input: 1x5x64\nflow:\n  a: { l: FC(64, bias=false)->QKNorm, r: FC(64, bias=false) } -> Mul", 0,0,0,1,0},
        {"Q explicit bias", "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> Bias, k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,0},
        {"Q explicit bias QKNorm", "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> Bias -> QKNorm(d=64), k: FC(64, bias=false) -> QKNorm(d=64), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,2,0},
        {"Q explicit bias RoPE", "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> Bias -> RoPE(d=64), k: FC(64, bias=false) -> RoPE(d=64), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,2},
        {"K explicit bias QKNorm", "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false) -> QKNorm(d=64), k: FC(64, bias=false) -> Bias -> QKNorm(d=64), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,2,0},
        {"V explicit bias", "input: 1x5x64\nflow:\n  a: { q: FC(64, bias=false), k: FC(64, bias=false), v: FC(64, bias=false) -> Bias } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,0},
        {"K explicit bias", "input: 1x5x64\nflow:\n  a: { q: FC(64,bias=false), k: FC(64,bias=false)->Bias, v: FC(64,bias=false) } -> GQA(q=1,kv=1,d=64)", 0,0,0,0,0},
        {"all explicit bias", "input: 1x5x64\nflow:\n  a: { q: FC(64,bias=false)->Bias, k: FC(64,bias=false)->Bias, v: FC(64,bias=false)->Bias } -> GQA(q=1,kv=1,d=64)", 0,0,0,0,0},
        {"pure QKV", "input: 1x5x64\nflow:\n  a: { q: FC(64,bias=false), k: FC(64,bias=false), v: FC(64,bias=false) } -> GQA(q=1,kv=1,d=64)", 0,1,0,0,0},
        {"matching QK", "input: 1x5x64\nflow:\n  a: { q: FC(64)->QKNorm, k: FC(64)->QKNorm, v: FC(64) } -> GQA(q=1, kv=1, d=64)", 0,1,0,0,0},
        {"different eps", "input: 1x5x64\nflow:\n  a: { q: FC(64)->QKNorm, k: FC(64)->QKNorm(eps=0.5), v: FC(64) } -> GQA(q=1, kv=1, d=64)", 0,0,0,2,0},
        {"generic QK", "input: 1x5x80\nflow:\n  a: { q: FC(80)->QKNorm, k: FC(80)->QKNorm, v: FC(80) } -> GQA(q=1, kv=1, d=80)", 0,0,0,2,0},
        {"V activation", "input: 1x5x64\nflow:\n  a: { q: FC(64), k: FC(64), v: FC(64)->Tanh } -> GQA(q=1, kv=1, d=64)", 0,0,0,0,0},
        {"Q-only norm", "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->QKNorm, k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,1,0},
        {"Q-only RoPE", "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE, k: FC(64, bias=false), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,1},
        {"RoPE theta", "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE(theta=10000), k: FC(64, bias=false)->RoPE(theta=500000), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,2},
        {"RoPE scale", "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE(scale=2), k: FC(64, bias=false)->RoPE(scale=1), v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,2},
        {"RoPE mode", "input: 2x3x64\nflow:\n  a: { q: FC(64, bias=false)->RoPE(mode=2d), k: FC(64, bias=false)->RoPE, v: FC(64, bias=false) } -> GQA(q=1, kv=1, d=64, causal=true)", 0,0,0,0,2},
        {"mixed RoPE", "input: 2x3x64\nflow:\n  a: RoPE(d=64)\n  b: FC(64, bias=false) -> RoPE(d=64, mode=2d)", 0,0,0,0,2},
    };
    int fails = 0;
    for (const auto &tc : cases) {
        TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
        if (!g) return fails + 1;
        char err[320] = {};
        int ok = tkm_parse_dsl_safe(g, tc.dsl, 1, err, sizeof(err)) &&
                 tkm_optimize_and_bind_safe(g, err, sizeof(err));
        int scales = 0, qkv = 0, twin = 0, norms = 0, rope_kernels = 0;
        for (int i = 0; ok && i < g->num_nodes; ++i) {
            const TkmNode &n = g->nodes[i];
            if (n.dead) continue;
            scales += n.op == OP_SCALE;
            qkv += n.op == OP_FC_QKV_FUSED;
            twin += n.op == OP_FC_TWIN_FUSED;
            if (n.op == OP_QKNORM && !n.q_c && n.plasma_grp >= 0)
                norms += g->groups[n.plasma_grp].is_qkv_prep != 0;
            if (n.op == OP_ROPE && n.plasma_grp >= 0)
                rope_kernels += g->groups[n.plasma_grp].dup_of_group < 0;
        }
        if (!ok || scales != tc.scales || qkv != tc.qkv || twin != tc.twin ||
            norms != tc.norms || rope_kernels != tc.rope_kernels) {
            printf("  [fusion FAIL] %s scales=%d QKV=%d twin=%d norms=%d RoPE=%d %s\n",
                   tc.name, scales, qkv, twin, norms, rope_kernels, err);
            ++fails;
        } else if (verbose) printf("  [fusion PASS] %s\n", tc.name);
        tkm_graph_free(g);
        free(g);
    }
    return fails;
}

extern "C" int tkm_checked_plasma_rows(int, int, int);
extern "C" void tkm_compute_plasma_group_launch_dims(const TkmGraph *, const PlasmaGroup *,
                                                       int, int *, int *, int *);

static int audit_launch_limits(void) {
    if (tkm_checked_plasma_rows(1, INT_MAX, 1) != INT_MAX ||
        tkm_checked_plasma_rows(3, 11, 13) != 429 ||
        tkm_checked_plasma_rows(2, 32768, 32768) ||
        tkm_checked_plasma_rows(INT_MAX, INT_MAX, INT_MAX) ||
        tkm_checked_plasma_rows(1, 0, 1) ||
        tkm_checked_plasma_rows(1, 1, -1) ||
        tkm_checked_plasma_rows(0, 1, 1)) return 1;

    if (!tkm_audit_launch_fits(INT_MAX, 65535, 65535, dim3(16, 1, 64), 32, 96, 128) ||
        tkm_audit_launch_fits(0, 1, 1, dim3(1)) ||
        tkm_audit_launch_fits((size_t)INT_MAX + 1, 1, 1, dim3(1)) ||
        tkm_audit_launch_fits(1, 65536, 1, dim3(1)) ||
        tkm_audit_launch_fits(1, 1, 65536, dim3(1)) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(0)) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(1, 0, 1)) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(1, 1, 0)) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(1), 129, 0, 128) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(1, 1, 65)) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(33, 32)) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(1), 32, 97, 128) ||
        tkm_audit_launch_fits(1, 1, 1, dim3(1), 32, SIZE_MAX, 128) ||
        !tkm_audit_fa2_shape(1, 32 * 65535, 1, 1, 64) ||
        tkm_audit_fa2_shape(1, 32 * 65535 + 1, 1, 1, 64) ||
        tkm_audit_fa2_shape(INT_MAX, 2, 1, 1, 64) ||
        tkm_audit_fa2_shape(1, 1, INT_MAX, 1, 128) ||
        tkm_audit_fa2_shape(1, 1, 3, 2, 64) ||
        tkm_audit_fa2_shape(1, 1, 1, 0, 64)) return 1;

    /* Exercise the real warp-per-row ceil division without large allocations. */
    TkmGraph graph = {};
    TkmNode node = {};
    PlasmaGroup group = {};
    graph.nodes = &node;
    node.cat = CAT_NORM;
    group.C = 128;
    group.count = group.has_norm = 1;
    group.node_ids[0] = 0;
    int fwd, bwd, block;
    tkm_compute_plasma_group_launch_dims(&graph, &group, INT_MAX, &fwd, &bwd, &block);
    return fwd != 268435456 || bwd != 512 || block != 256;
}

extern "C" int test_kv_grid_limits(int, int verbose) {
    if (audit_launch_limits()) {
        tkm_audit_problem("Invalid grid, block, shared memory or row arithmetic accepted");
        return 1;
    }
    if (verbose) printf("  [Launch contract] shape and resource limits OK\n");
    const int lengths[] = {1, 65535, 65536, 65537, 131071, INT_MAX};
    for (int len : lengths) {
        dim3 grid = tkm_kv_grid(2, 3, len);
        size_t capacity = (size_t)grid.y * grid.z;
        if (grid.x != 6 || !grid.y || !grid.z || grid.y > 65535 || grid.z > 65535 ||
            capacity < (size_t)len || capacity - len >= grid.z) return 1;
    }
    return tkm_kv_write_blocks((size_t)INT_MAX * 8, 8) != INT_MAX ||
           tkm_kv_write_blocks(257, 256) != 2;
}

extern "C" int test_kv_layout_guard(int, int) {
    TkmGraph *g = (TkmGraph*)calloc(1, sizeof(TkmGraph));
    if (!g) return 1;
    const char *dsl = "input: 2x3x64\nflow:\n  a: { q: FC(64)->RoPE(d=64),"
                      " k: FC(64)->RoPE(d=64), v: FC(64) } -> GQA(q=1,kv=1,d=64,window=2)";
    char err[256] = {};
    bool ok = tkm_parse_dsl_safe(g, dsl, 1, err, sizeof(err)) &&
              tkm_optimize_and_bind_safe(g, err, sizeof(err));
    int last = g->num_nodes - 1;
    while (last > 0 && g->nodes[last].dead) --last;
    if (ok && last > 0 && g->nodes[last].op == OP_GQA_ATTN && g->nodes[last].in0 >= 0) {
        TkmNode &a = g->nodes[last];
        TkmNode &prep = g->nodes[a.in0];
        ok = prep.has_rope && tkm_kv_layout_supported(g, last);
        prep.rope_2d = 1;
        ok = ok && !tkm_kv_layout_supported(g, last);
        prep.rope_2d = 0;
        a.window_2d = 2;
        ok = ok && !tkm_kv_layout_supported(g, last);
        a.window_2d = 0;
        a.attn_mask_spec_id = 0;
        ok = ok && !tkm_kv_layout_supported(g, last);
    } else ok = false;
    if (!ok) printf("  [KV layout guard FAIL] %s\n", err);
    tkm_graph_free(g);
    free(g);
    return !ok;
}

extern "C" int test_nvrtc_target_policy(int, int) {
    // Unsorted, with holes, duplicates and a target above the device.
    const int archs[] = {90, 75, 80, 80, 120};
    return tkm_nvrtc_target(86, TKM_DTYPE_FP16, archs, 5) != 80 ||
           tkm_nvrtc_target(75, TKM_DTYPE_FP16, archs, 5) != 75 ||
           tkm_nvrtc_target(75, TKM_DTYPE_BF16, archs, 5) != 0 ||
           tkm_nvrtc_target(80, TKM_DTYPE_BF16, archs, 5) != 80 ||
           tkm_nvrtc_target(100, TKM_DTYPE_BF16, archs, 5) != 90 ||
           tkm_nvrtc_target(130, TKM_DTYPE_FP16, archs, 5) != 120 ||
           tkm_nvrtc_target(70, TKM_DTYPE_FP16, archs, 5) != 0 ||
           tkm_nvrtc_target(86, TKM_DTYPE_FP16, archs, 0) != 0 ||
           tkm_nvrtc_target(86, TKM_DTYPE_FP16, NULL, 1) != 0;
}
