// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/audit_main.c -- Unified CLI Runner for Tokamak Decoupled Two-Tier Audit Suite

#include "tkm_audit.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#include <unistd.h>
#endif

static const char *g_filter_substr = NULL;
static int         g_list_only     = 0;
static int g_gpu, g_plan;
static int g_benchmark, g_strict, g_checked_training, g_checked_inference;

int tkm_audit_benchmark(void) { return g_benchmark; }

/* The audit process runs one case at a time. Rows are provisional until
   the case and the whole command have both returned successfully. */
static int bench_rows;

void tkm_audit_bench_row(const char *id, const char *shape, const char *input,
                         int warmup, int iters, double max_error,
                         const double *ms, int count) {
    TKM_AUDIT_REQUIRE(g_benchmark && warmup >= 0 && iters > 0 &&
                      isfinite(max_error) && max_error >= 0 && count >= 1 && count <= 4);
    for (int i = 0; i < count; ++i)
        TKM_AUDIT_REQUIRE(isfinite(ms[i]) && ms[i] > 0);

    /* Only constant in-tree labels and numeric dimensions enter this record. */
    char numbers[160];
    size_t used = 0;
    for (int i = 0; i < count; ++i) {
        int n = snprintf(numbers + used, sizeof(numbers) - used, "%s%.12g", i ? "," : "", ms[i]);
        TKM_AUDIT_REQUIRE(n > 0 && (size_t)n < sizeof(numbers) - used);
        used += (size_t)n;
    }
    TKM_AUDIT_REQUIRE(printf("TKM_BENCH {\"version\":1,\"case\":\"%s\",\"shape\":\"%s\","
                             "\"input\":\"%s\",\"warmup\":%d,\"iterations\":%d,"
                             "\"max_error\":%.12g,\"verified\":true,\"event_ms\":[%s]}\n",
                             id, shape, input, warmup, iters, max_error, numbers) > 0);
    ++bench_rows;
}

TkmRuntime *tkm_audit_ignite(const TkmGraph *graph, const char *src, int training, int strict_ieee) {
    TKM_AUDIT_REQUIRE(strict_ieee == g_strict);
    TkmRuntime *rt = tkm_runtime_ignite_ex(graph, src, training, strict_ieee);
    if (rt) {
        TKM_AUDIT_REQUIRE(tkm_audit_runtime_strict(rt) == g_strict);
        if (training) ++g_checked_training;
        else ++g_checked_inference;
    }
    return rt;
}

static const char *g_exact, *g_tag;
static int         g_jobs          = 0;
static int         g_compile_mb    = 0;
static int         g_all_archs     = 0;
static int         g_cases_run     = 0;
static int         g_cases_matched = 0;
static int         g_skipped = 0, g_parts_skipped = 0, g_partial = 0;

static void record_skip(const char *part, const char *reason);

void tkm_audit_skip_part(const char *part, const char *reason) {
    ++g_parts_skipped;
    record_skip(part, reason);
    printf("  [Coverage] %s SKIP (%s)\n", part, reason);
}

double tkm_audit_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static int detect_default_jobs(void) {
    int n = 4;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors > 0) n = (int)si.dwNumberOfProcessors;
#else
    long v = sysconf(_SC_NPROCESSORS_ONLN);
    if (v > 0) n = (int)v;
#endif
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    return n;
}

/* Admission estimate for independent compiler instances, not a hard
   allocator limit. Preserve the existing automatic ceiling of eight. */
int tkm_audit_compile_mb(void) { return g_compile_mb ? g_compile_mb : 2048; }

int tkm_audit_compile_limit(void) {
    int budget = tkm_audit_compile_mb() / 256;
    int requested = tkm_audit_jobs();
    return budget < requested ? budget : requested;
}

int tkm_audit_jobs(void) {
    return g_jobs > 0 ? g_jobs : detect_default_jobs();
}

int tkm_audit_all_archs(void) {
    return g_all_archs;
}

int tkm_audit_is_list_mode(void) {
    return g_list_only;
}

static int ci_contains(const char *hay, const char *needle) {
    if (!needle || !*needle) return 1;
    if (!hay) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

/* Keep selection, listing and execution on the same descriptors. */
enum { HOST = 1, LATEST = 2, SAN = 4, QUICK = 8, BENCH = 16, GPU_ONLY = 0 };
typedef struct {
    const char *id, *parent, *name, *tags;
    unsigned flags;
    const char *requires, *phase, *cost, *resources, *fp_modes, *coverage;
    TkmAuditCaseFn fn;
} AuditCase;

#define AUDIT_CASE(id, name, tags, flags, requirements, phase, cost, resources, modes, coverage, fn) \
    {id, NULL, name, tags, flags, requirements, phase, cost, resources, modes, coverage, fn},
static const AuditCase registry[] = {
#include "audit_cases.def"
};
#undef AUDIT_CASE
#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

typedef struct {
    const char *id, *owner, *name;
    TkmAuditPart parent;
    int mode;
} Part;
enum { EITHER, GPU_PART, HOST_PART };
#define AUDIT_PART(key, id, owner, parent, name, mode) {id, owner, name, parent, mode},
static const Part parts[] = {
    {NULL, NULL, NULL, PART_ROOT, EITHER},
#include "audit_parts.def"
};
#undef AUDIT_PART
static TkmAuditPart g_part;
static int g_subcases, g_entered;

static int available(const Part *part) {
    return part->mode == EITHER || part->mode == (g_gpu ? GPU_PART : HOST_PART);
}

/* The parent keeps control of shared setup. An exact child must be reached
   by its parent, and may run its own descendants but never its siblings. */
int tkm_audit_part(TkmAuditPart key) {
    if (g_part == PART_ROOT) return 1;
    if (key == g_part) {
        ++g_entered;
        return 1;
    }
    return parts[key].parent == g_part || parts[g_part].parent == key;
}

int tkm_audit_exact_part(TkmAuditPart key) {
    return g_part == key;
}

static int check_parts(void) {
    for (size_t i = 1; i < ARRAY_LEN(parts); ++i) {
        const Part *part = &parts[i];
        if (!*part->name || !*part->id || (size_t)part->parent >= i) return 0;
        if (part->parent && (strcmp(parts[part->parent].owner, part->owner) ||
                             parts[part->parent].mode != part->mode)) return 0;
        int owners = 0;
        for (size_t j = 0; j < ARRAY_LEN(registry); ++j) {
            if (!strcmp(part->id, registry[j].id)) return 0;
            if (!strcmp(part->owner, registry[j].id)) ++owners;
        }
        if (owners != 1) return 0;
        for (size_t j = 1; j < i; ++j)
            if (!strcmp(part->id, parts[j].id)) return 0;
    }
    return 1;
}

static const char *part_parent(const Part *part) {
    return part->parent ? parts[part->parent].id : part->owner;
}

static const char *case_name(const AuditCase *test) {
    if (!g_gpu && !strcmp(test->id, "L2.math"))
        return "Stage-A sampled FP64 FD64 & math laws (math, fd64)";
    return test->name;
}

static int has_tag(const char *tags, const char *tag) {
    size_t size = strlen(tag);
    while (*tags) {
        size_t len = strcspn(tags, ",");
        if (size == len && !memcmp(tags, tag, len)) return 1;
        tags += len;
        if (*tags) ++tags;
    }
    return 0;
}

typedef struct {
    const char *name;
    const char *ids[5]; /* NULL terminated */
} SanProfile;

static const SanProfile profiles[] = {
    {"attention", {"L1.23c"}},
    {"kv", {"L1.38", "L1.38b", "L1.38c", "L1.39"}},
    {"fusion", {"L1.1b", "L1.31", "L1.33"}},
    {"quant", {"L1.23b"}},
    {"moe", {"L1.12.QuantMoE", "L1.12.MoEKV", "L1.12.GroupedMoE"}}
};

/* A profile is an ordered set of exact GPU cases, including children.
   Use the same runner for a plan, listing, execution and report. */
static const AuditCase *profile_case(const char *id, TkmAuditPart *key) {
    *key = PART_ROOT;
    for (size_t i = 1; i < ARRAY_LEN(parts); ++i) {
        if (strcmp(id, parts[i].id)) continue;
        if (parts[i].mode != GPU_PART) return NULL;
        *key = (TkmAuditPart)i;
        id = parts[i].owner;
        break;
    }
    for (size_t i = 0; i < ARRAY_LEN(registry); ++i)
        if (!strcmp(registry[i].id, id) && (*key || !(registry[i].flags & HOST))) return &registry[i];
    return NULL;
}

static int check_profiles(void) {
    for (size_t p = 0; p < ARRAY_LEN(profiles); ++p) {
        const SanProfile *s = &profiles[p];
        if (!s->ids[0] || s->ids[ARRAY_LEN(s->ids)-1]) return 0;
        for (size_t q = 0; q < p; ++q)
            if (!strcmp(s->name, profiles[q].name)) return 0;
        for (int j = 0; s->ids[j]; ++j) {
            TkmAuditPart key;
            if (!profile_case(s->ids[j], &key)) return 0;
            for (int k = 0; k < j; ++k)
                if (!strcmp(s->ids[j], s->ids[k])) return 0;
        }
    }
    return 1;
}

static int check_registry(void) {
    if (!check_profiles()) {
        fprintf(stderr, "[Audit Registry] Invalid sanitizer profile\n");
        return 0;
    }
    if (!check_parts()) {
        fprintf(stderr, "[Audit Registry] Duplicate or invalid subcase\n");
        return 0;
    }
    for (size_t i = 0; i < ARRAY_LEN(registry); ++i) {
        const AuditCase *test = &registry[i];
        if ((strncmp(test->id, "L1.", 3) && strncmp(test->id, "L2.", 3)) ||
            !test->id[3] || !test->fn || !*test->name || !*test->tags ||
            !*test->requires || !*test->phase || !*test->cost || !*test->resources ||
            !*test->fp_modes || !*test->coverage || strstr(test->tags, ",,") ||
            strpbrk(test->tags, " \t\r\n") || ((test->flags & SAN) && (test->flags & HOST))) {
            fprintf(stderr, "[Audit Registry] Invalid descriptor %s\n", test->id);
            return 0;
        }
        for (size_t j = 0; j < i; ++j) {
            if (!strcmp(test->id, registry[j].id)) {
                fprintf(stderr, "[Audit Registry] Duplicate id %s\n", test->id);
                return 0;
            }
        }
    }
    return 1;
}

static int selected(const AuditCase *test) {
    if (g_part) return !strcmp(test->id, parts[g_part].owner);
    if (g_exact) return !strcmp(test->id, g_exact);
    if (g_tag) return has_tag(test->tags, g_tag);
    return !g_filter_substr || ci_contains(test->id, g_filter_substr) ||
           ci_contains(case_name(test), g_filter_substr) ||
           /* Preserve old headless filters while printing the measured scope. */
           (!g_gpu && !strcmp(test->id, "L2.math") &&
            ci_contains("Stage-A 98-Op FP64 FD64 & math laws (math, fd64)", g_filter_substr));
}

#include "audit_workspace.h"
#include "audit_report.h"

static int run_case(const AuditCase *test, int strict_ieee, int verbose) {
    if (!selected(test)) return 0;
    if (g_subcases) {
        for (size_t i = 1; i < ARRAY_LEN(parts); ++i) {
            const Part *part = &parts[i];
            if (!strcmp(part->owner, test->id) && available(part)) {
                printf("  %-28s %s (parent=%s)\n", part->id, part->name, part_parent(part));
                ++g_cases_matched;
            }
        }
        return 0;
    }
    AuditCase child;
    if (g_part) {
        const Part *part = &parts[g_part];
        child = *test;
        child.id = part->id;
        child.parent = part_parent(part);
        child.name = part->name;
        child.requires = part->mode == GPU_PART ? "gpu" : test->requires;
        child.cost = "parent-estimate-only";
        child.coverage = part->id;
        test = &child;
    }
    const char *id = test->id, *desc = case_name(test);
    ++g_cases_matched;
    if (g_list_only) {
        printf("  %-12s %s\n", id, desc);
        if (g_plan) {
            if (test->parent) printf("    parent=%s\n", test->parent);
            printf("    tags=%s requires=%s phase=%s cost=%s resources=%s modes=%s coverage=%s\n",
                   test->tags, test->requires, test->phase, test->cost, test->resources,
                   test->fp_modes, test->coverage);
        }
        return 0;
    }
    int before = g_parts_skipped;
    begin_case(test);
    bench_rows = 0;
    int fails = test->fn(strict_ieee, verbose);
    if (g_benchmark && !fails) {
        int expected = !strcmp(id, "L1.23") ? 1 : !strcmp(id, "L1.23b") ? 5
                     : !strcmp(id, "L1.23c") ? 3 : -1;
        if (bench_rows != expected) {
            fprintf(stderr, "[Audit benchmark] %s expected %d rows, got %d\n", id, expected, bench_rows);
            fails = TKM_AUDIT_ERROR;
        }
    }
    if (g_part && !g_entered && !fails) {
        fprintf(stderr, "[Audit Registry] Selected subcase %s was not reached\n", id);
        fails = TKM_AUDIT_ERROR;
    }
    double dt = tkm_audit_now_ms() - started;
    const char *status = "PASS";
    if (fails == TKM_AUDIT_SKIP) {
        status = "SKIP";
        ++g_skipped;
    } else {
        ++g_cases_run;
        if (fails < 0) status = "ERROR";
        else if (fails > 0) status = "FAIL";
        else if (before != g_parts_skipped) { status = "PARTIAL"; ++g_partial; }
    }
    if (fails || before != g_parts_skipped || verbose || g_filter_substr || g_tag || g_exact) {
        printf("  [%s] (%7.1f ms) %-10s %s%s\n", status, dt, id, desc,
               fails > 0 ? "  <-- DEFECT" : "");
    }
    end_case(status, fails == TKM_AUDIT_SKIP ? 0 : (fails < 0 ? 1 : fails), dt);
    if (fails == TKM_AUDIT_SKIP) return 0;
    return fails < 0 ? 1 : fails;
}

int wrap_math(int strict_ieee, int verbose) {
    return g_gpu ? tkm_run_layer2_math_audit(strict_ieee, verbose)
                 : tkm_run_headless_math_audit(strict_ieee, verbose);
}
int wrap_tokenizer(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_tokenizer_audit(verbose);
}
int wrap_grammar(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_grammar_audit(verbose);
}
int wrap_image(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_image_audit(verbose);
}
int wrap_audio(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_audio_audit(verbose);
}
int wrap_security(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_security_audit(verbose);
}

static void print_help(void) {
    printf("Usage: tkm_audit [options]\n");
    printf("  --layer1              Run Layer 1 (Engine/NVRTC/Guards) only\n");
    printf("  --layer2              Run Layer 2 (Math/Tokenizer/Grammar/Image/Audio) only\n");
    printf("  --benchmark           Include event timing for benchmark cases only (GPU)\n");
    printf("  --latest              Run latest v13-v14 + Guard tests only (GPU)\n");
    printf("  --sanitizer-profile P  Complete GPU suite for attention, kv, fusion, quant or moe\n");
    printf("  --sanitizer-fast      Run compact high-density GPU kernel boundary suite (for compute-sanitizer)\n");
    printf("  --verify-round        GPU, strict Layer 1, then headless all-arch (requires GPU)\n");
    printf("  --independent         Recompile every request in --verify-round\n");
    printf("  --json PREFIX         With --verify-round, create PREFIX.{gpu,strict,headless}.json\n");
    printf("  --auto                Select hardware when available (default)\n");
    printf("  --require-gpu         Fail if no CUDA device is available\n");
    printf("  --fail-on-skip        Require all selected cases and hardware subchecks\n");
    printf("  --headless            Force headless mode (no GPU execution)\n");
    printf("  --strict-ieee         Disable --use_fast_math in NVRTC\n");
    printf("  --all-archs           Verify all supported SM architectures in NVRTC zero-spill audit\n");
    printf("  -f, --filter <substr> Run only cases whose ID or description matches <substr> (case-insensitive)\n");
    printf("  --jobs N, -j N        Upper bound on NVRTC workers (1-64, default up to 8)\n");
    printf("  --compile-memory-mb N NVRTC admission budget (256-16384 MiB, default 2048)\n");
    printf("  --case <id>           Match one exact, case-sensitive ID\n");
    printf("  --json|--jsonl|--junit <path>  Write results to one new file\n");
    printf("  --subcases            List child IDs under matching aggregates\n");
    printf("  --tag <tag>           Select an exact tag (see --plan)\n");
    printf("  --quick               Run a small smoke suite\n");
    printf("  --plan                Show selected descriptors without executing\n");
    printf("  --self-test --inject NAME  Isolated rejection probe, see tests/test_audit_controls.py\n");
    printf("  --self-test           Check registry and host controls without CUDA\n");
    printf("  --list                List matching audit cases without executing\n");
    printf("  -v, --verbose         Enable verbose diagnostics and compiler [Rule Hit] logs\n");
}

static int run_pass(const char *suite, const SanProfile *profile, int verbose, int fail_on_skip,
                    int strict_ieee, int force_headless, int require_gpu);

static TkmAuditRound *g_round;
TkmAuditRound *tkm_audit_current_round(void) { return g_round; }

static int round_case(const char *id) {
    if (!id || !strcmp(id, "L1.0") || !strcmp(id, "L1.25") || !strcmp(id, "L1.27")) return 1;
    for (size_t i = 1; i < ARRAY_LEN(parts); ++i)
        if (!strcmp(id, parts[i].id) && !strcmp(parts[i].owner, "L1.25") &&
            parts[i].mode == EITHER) return 1;
    return 0;
}

/* The process owns one proof table. Each pass has separate fixtures, reports
   and coverage. Stop at the first failed pass, including report I/O errors. */
static int run_round(int independent, int verbose, int fail_on_skip) {
    static const char *const names[] = {"gpu", "strict", "headless"};
    static char path[4096]; /* interrupted_report can run after main returns */
    const char *prefix = destination;
    destination = NULL;
    finished = 1;
    g_round = tkm_audit_round_new(independent);
    if (!g_round) return 1;
    int status = 0;
    for (int pass = 0; pass < 3; ++pass) {
        if (prefix) {
            int n = snprintf(path, sizeof(path), "%s.%s.json", prefix, names[pass]);
            if (n < 0 || (size_t)n >= sizeof(path)) {
                fprintf(stderr, "[Audit report] Round path too long\n");
                status = 1;
                break;
            }
            destination = path;
        }
        memset(outcomes, 0, sizeof(outcomes));
        recorded = 0;
        active = NULL;
        finished = primary_sm = g_gpu = 0;
        g_cases_run = g_cases_matched = g_skipped = g_parts_skipped = g_partial = 0;
        g_checked_training = g_checked_inference = g_entered = 0;
        g_part = PART_ROOT;
        g_all_archs = pass == 2;
        srand(1);
        tkm_nvrtc_cache_reset_stats();
        printf("[Audit round] %s (%s)\n", names[pass], independent ? "independent" : "reuse enabled");
        status = run_pass(pass == 1 ? "--layer1" : NULL, NULL, verbose, fail_on_skip,
                          pass == 1, pass == 2, pass != 2);
        if (status) break;
    }
    tkm_audit_round_free(g_round);
    g_round = NULL;
    return status;
}

int main(int argc, char **argv) {
    int verify_round = 0, independent = 0;
    int strict_ieee = 0;
    int verbose = 0;
    int force_headless = 0, require_gpu = 0, automatic = 0, fail_on_skip = 0;

    int help = 0, self_test = 0;
    const char *suite = NULL;
    const SanProfile *profile = NULL;
    if (argc == 4 && !strcmp(argv[1], "--self-test") && !strcmp(argv[2], "--inject"))
        return tkm_audit_inject(argv[3]);
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            help = 1;
        } else if (!strcmp(arg, "--sanitizer-profile")) {
            if (profile || i + 1 == argc) {
                fprintf(stderr, "[Audit CLI] Supply one sanitizer profile\n");
                return 2;
            }
            const char *name = argv[++i];
            for (size_t p = 0; p < ARRAY_LEN(profiles); ++p)
                if (!strcmp(name, profiles[p].name)) profile = &profiles[p];
            if (!profile) {
                fprintf(stderr, "[Audit CLI] Unknown sanitizer profile '%s'\n", name);
                return 2;
            }
        } else if (!strcmp(arg, "--layer1") || !strcmp(arg, "--layer2") ||
                   !strcmp(arg, "--benchmark") || !strcmp(arg, "--latest") || !strcmp(arg, "--quick") || !strcmp(arg, "--sanitizer-fast")) {
            if (suite && strcmp(suite, arg)) {
                fprintf(stderr, "[Audit CLI] Conflicting suites: %s and %s\n", suite, arg);
                return 2;
            }
            suite = arg;
            g_benchmark = !strcmp(arg, "--benchmark");
        } else if (!strcmp(arg, "--verify-round")) {
            verify_round = 1;
        } else if (!strcmp(arg, "--independent")) {
            independent = 1;
        } else if (!strcmp(arg, "--strict-ieee")) strict_ieee = 1;
        else if (!strcmp(arg, "--all-archs")) g_all_archs = 1;
        else if (!strcmp(arg, "--headless")) force_headless = 1;
        else if (!strcmp(arg, "--require-gpu")) require_gpu = 1;
        else if (!strcmp(arg, "--auto")) automatic = 1;
        else if (!strcmp(arg, "--fail-on-skip")) fail_on_skip = 1;
        else if (!strcmp(arg, "--list")) g_list_only = 1;
        else if (!strcmp(arg, "--subcases")) g_subcases = g_list_only = 1;
        else if (!strcmp(arg, "--plan")) g_plan = g_list_only = 1;
        else if (!strcmp(arg, "--self-test")) self_test = 1;
        else if (!strcmp(arg, "--verbose") || !strcmp(arg, "-v")) verbose = 1;
        else if (!strcmp(arg, "--json") || !strcmp(arg, "--jsonl") || !strcmp(arg, "--junit")) {
            if (format || i + 1 >= argc || !argv[i+1][0] || argv[i+1][0] == '-') {
                fprintf(stderr, "[Audit CLI] Supply one report type with a new file path\n");
                return 2;
            }
            format = arg;
            destination = argv[++i];
        } else if (!strcmp(arg, "--filter") || !strcmp(arg, "-f") ||
                 !strcmp(arg, "--case") || !strcmp(arg, "--tag")) {
            if (g_filter_substr || g_tag || g_exact || i + 1 >= argc || !argv[i+1][0] || argv[i+1][0] == '-') {
                fprintf(stderr, "[Audit CLI] Supply one nonempty --filter, --case or --tag\n");
                return 2;
            }
            const char *value = argv[++i];
            if (!strcmp(arg, "--case")) g_exact = value;
            else if (!strcmp(arg, "--tag")) g_tag = value;
            else g_filter_substr = value;
        } else if (!strcmp(arg, "--jobs") || !strcmp(arg, "-j") || !strcmp(arg, "--compile-memory-mb")) {
            int memory = !strcmp(arg, "--compile-memory-mb");
            int *dest = memory ? &g_compile_mb : &g_jobs;
            int lo = memory ? 256 : 1, hi = memory ? 16384 : 64;
            const char *value = i + 1 < argc ? argv[++i] : "";
            int number = 0;
            if (!*dest) {
                for (const char *p = value; *p; ++p) {
                    if (*p < '0' || *p > '9') { number = 0; break; }
                    number = number * 10 + (*p - '0');
                    if (number > hi) break;
                }
            }
            if (number < lo || number > hi) {
                fprintf(stderr, "[Audit CLI] Supply %s once with a decimal integer in [%d, %d]\n", arg, lo, hi);
                return 2;
            }
            *dest = number;
        } else {
            fprintf(stderr, "[Audit CLI] Unknown argument '%s'. See --help.\n", arg);
            return 2;
        }
    }
    if (profile) {
        if (suite || g_exact || g_filter_substr || g_tag || g_subcases || force_headless || automatic || g_all_archs) {
            fprintf(stderr, "[Audit CLI] A sanitizer profile selects its own complete GPU suite\n");
            return 2;
        }
        require_gpu = fail_on_skip = 1;
    }
    if (force_headless + require_gpu + automatic > 1) {
        fprintf(stderr, "[Audit CLI] Conflicting device modes\n");
        return 2;
    }
    if (force_headless && suite &&
        (g_benchmark || !strcmp(suite, "--latest") || !strcmp(suite, "--sanitizer-fast"))) {
        fprintf(stderr, "[Audit CLI] %s requires a CUDA GPU, incompatible with --headless\n", suite);
        return 2;
    }
    if (format && (g_list_only || help || self_test)) {
        fprintf(stderr, "[Audit CLI] Reports require an execution\n");
        return 2;
    }
    if (help) {
        print_help();
        return 0;
    }

    if (self_test) {
        if (argc != 2) {
            fprintf(stderr, "[Audit CLI] --self-test must run alone\n");
            return 2;
        }
        if (!check_registry() || !tkm_audit_control_checks() || !tkm_audit_scheduler_checks() ||
            !tkm_audit_round_checks()) return 1;
        printf("Audit registry OK: %zu cases\n", ARRAY_LEN(registry));
        return 0;
    }
    if ((independent && !verify_round) ||
        (verify_round && (suite || profile || g_list_only || g_filter_substr || g_tag ||
                          automatic || force_headless || require_gpu || strict_ieee || g_all_archs ||
                          (format && strcmp(format, "--json")) || !round_case(g_exact)))) {
        fprintf(stderr, "[Audit CLI] --verify-round accepts --independent, --verbose, --fail-on-skip, "
                "worker limits, --json PREFIX and --case L1.0/L1.25[.child]/L1.27 only\n");
        return 2;
    }
    if (atexit(interrupted_report) != 0) return 1;
    if (verify_round) return run_round(independent, verbose, fail_on_skip);
    return run_pass(suite, profile, verbose, fail_on_skip, strict_ieee, force_headless, require_gpu);
}

static int run_pass(const char *suite, const SanProfile *profile, int verbose, int fail_on_skip,
                    int strict_ieee, int force_headless, int require_gpu) {
    int quick = suite && !strcmp(suite, "--quick");
    int run_l1 = !suite || quick || g_benchmark || !strcmp(suite, "--layer1");
    int run_l2 = !suite || quick || !strcmp(suite, "--layer2");
    int run_latest = suite && !strcmp(suite, "--latest");
    int run_san_fast = suite && !strcmp(suite, "--sanitizer-fast");
    g_strict = strict_ieee;
    tkm_core_set_quiet_diag(!verbose);
    run_suite = suite;
    strict_mode = strict_ieee;
    run_verbose = verbose;
    require_complete = fail_on_skip;
    int count = force_headless ? 0 : tkm_audit_probe_devices();
    if (count < 0) return 1;
    int has_gpu = count > 0;
    if (!has_gpu && (g_benchmark || require_gpu || run_latest || run_san_fast)) {
        fprintf(stderr, "[Audit GPU] %s requires a CUDA GPU.\n", require_gpu ? "--require-gpu" : suite);
        return 1;
    }
    if (!force_headless && !has_gpu) {
        fprintf(stderr, "[Audit GPU] No CUDA devices. Auto mode selected headless coverage.\n");
    }
    if (has_gpu && destination) {
        primary_sm = tkm_audit_primary_sm();
        if (!primary_sm) {
            fprintf(stderr, "[Audit report] Cannot query primary GPU architecture\n");
            return 1;
        }
    }
    double t_total_0 = tkm_audit_now_ms();

    printf("#########################################################################################\n");
    printf("  TOKAMAK DECOUPLED TWO-TIER AUDIT SUITE (Mode=%s | NVRTC=%s | Jobs=%d)\n",
           has_gpu ? "Full Hardware GPU" : "Headless CI (Compiler+NVRTC+FP64)",
           strict_ieee ? "Strict IEEE-754" : "Default --use_fast_math",
           tkm_audit_jobs());
    printf("  Audit NVRTC --use_fast_math=%s (excludes public loader/Studio defaults and static kernels)\n",
           strict_ieee ? "off" : "on");
    if (g_filter_substr) {
        printf("  Active Filter: '%s'\n", g_filter_substr);
    }
    printf("#########################################################################################\n\n");

    if (!g_list_only) {
        /* Keep the header intact in combined stdout/stderr profiles. */
        if (fflush(stdout)) return 1;
        int errs = tkm_verify_registry();
        if (errs > 0) {
            printf("[Registry Check] FAILED with %d errors!\n", errs);
            return 1;
        }
    }

    int total_fails = 0;
    g_gpu = has_gpu;
    for (size_t i = 1; g_exact && i < ARRAY_LEN(parts); ++i) {
        if (strcmp(parts[i].id, g_exact)) continue;
        if (g_subcases) {
            fprintf(stderr, "[Audit CLI] --subcases requires a top-level selector\n");
            return 2;
        }
        if (!available(&parts[i])) {
            fprintf(stderr, "[Audit CLI] %s requires %s\n", g_exact,
                    parts[i].mode == HOST_PART ? "--headless" : "a GPU");
            return 2;
        }
        g_part = (TkmAuditPart)i;
    }
    if (!check_registry()) return 1;
    if (!g_list_only && !start_workspace()) {
        fprintf(stderr, "[Audit workspace] Cannot create a private fixture directory or configure cache\n");
        return 1;
    }
    if (g_plan) printf("Execution plan (%d CPU workers, %d GPU workers)\n", tkm_audit_jobs(), has_gpu);
    if (g_plan) printf("NVRTC limit: %d workers, %d MiB budget\n",
                       tkm_audit_compile_limit(), tkm_audit_compile_mb());
    if (profile) {
        printf("Sanitizer profile: %s\n", profile->name);
        for (int i = 0; profile->ids[i]; ++i) {
            g_exact = profile->ids[i];
            g_entered = 0;
            const AuditCase *test = profile_case(g_exact, &g_part);
            if (!test) return 1;
            total_fails += run_case(test, strict_ieee, verbose);
            if (g_cases_matched != i + 1 || (!g_list_only && fflush(stdout))) return 1;
        }
    }
    for (int layer = 1; !profile && layer <= 2; ++layer) {
        if (!run_latest && !run_san_fast && !(layer == 1 ? run_l1 : run_l2)) continue;
        if (run_san_fast && layer == 2) continue;
        int layer_fails = 0;
        /* Latest historically runs engine tests before the host and GPU guards. */
        for (int pass = 0; pass <= (run_latest && layer == 1); ++pass) {
            for (size_t i = 0; i < ARRAY_LEN(registry); ++i) {
                const AuditCase *test = &registry[i];
                if (test->id[1] - '0' != layer || (!has_gpu && !(test->flags & HOST))) continue;
                if ((g_benchmark && !(test->flags & BENCH)) ||
                    (run_latest && !(test->flags & LATEST)) ||
                    (run_san_fast && !(test->flags & SAN)) ||
                    (quick && !(test->flags & QUICK))) continue;
                if (run_latest && layer == 1 && pass != !!(test->flags & (HOST | SAN))) continue;
                layer_fails += run_case(test, strict_ieee, verbose);
                /* A buffered result can straddle a write boundary. Finish it
                   before the next test starts emitting diagnostics to stderr. */
                if (!g_list_only && fflush(stdout)) return 1;
            }
        }
        if (layer == 1 && !g_plan) {
            const char *label = run_san_fast ? "Sanitizer-Fast" : run_latest ? "Latest Engine" :
                                has_gpu ? "Layer 1" : "Layer 1 (Headless)";
            printf("  %s Summary: %d failure(s)\n", label, layer_fails);
        }
        total_fails += layer_fails;
    }
    if (!g_cases_matched && (g_exact || g_tag)) {
        fprintf(stderr, "[Audit CLI] No available case for %s '%s' in this mode\n",
                g_exact ? "--case" : "--tag", g_exact ? g_exact : g_tag);
        return 1;
    }

    if (g_list_only) {
        printf("\nTotal matching audit cases: %d\n", g_cases_matched);
        return 0;
    }

    if (g_skipped || g_parts_skipped) {
        printf("[Coverage] partial=%d skipped_cases=%d skipped_parts=%d\n",
               g_partial, g_skipped, g_parts_skipped);
        if (fail_on_skip || g_benchmark) {
            fprintf(stderr, "[Audit GPU] %s requires complete coverage\n", g_benchmark ? "--benchmark" : "--fail-on-skip");
            ++total_fails;
        }
    }
    if (g_filter_substr && g_cases_matched == 0) {
        printf(">>> [AUDIT RESULT: FAIL] Filter '%s' matched 0 audit cases! <<<\n", g_filter_substr);
        return 1;
    }

    if (g_cases_run == 0) {
        printf(">>> [AUDIT RESULT: FAIL] No audit cases executed! <<<\n");
        return 1;
    }

    if (verbose && (g_checked_training || g_checked_inference)) {
        printf("  [Audit runtime] strict_ieee=%d checked training=%d inference=%d (direct initializations)\n",
               g_strict, g_checked_training, g_checked_inference);
    }
    double total_ms = tkm_audit_now_ms() - t_total_0;
    if (g_benchmark && (fflush(stdout) || ferror(stdout))) ++total_fails;
    if (!finish_report(total_fails == 0)) return 1;
    if (total_fails == 0) {
        printf(">>> [AUDIT RESULT: PASS] 0 failures across %d case(s) in %.2fs! <<<\n",
               g_cases_run, total_ms / 1000.0);
        return 0;
    } else {
        printf(">>> [AUDIT RESULT: FAIL] Caught %d total defect(s) across %d case(s) in %.2fs! <<<\n",
               total_fails, g_cases_run, total_ms / 1000.0);
        return 1;
    }
}
