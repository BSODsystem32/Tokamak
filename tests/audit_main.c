// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/audit_main.c -- Unified CLI Runner for Tokamak Decoupled Two-Tier Audit Suite

#include "tkm_audit.h"
#include <ctype.h>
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
static int         g_jobs          = 0;
static int         g_all_archs     = 0;
static int         g_cases_run     = 0;
static int         g_cases_matched = 0;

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

int tkm_audit_filter_matches(const char *id, const char *desc) {
    if (!g_filter_substr || !*g_filter_substr) return 1;
    return ci_contains(id, g_filter_substr) || ci_contains(desc, g_filter_substr);
}

int tkm_audit_run_case(const char *id, const char *desc, TkmAuditCaseFn fn,
                       int strict_ieee, int verbose) {
    if (!tkm_audit_filter_matches(id, desc)) return 0;
    g_cases_matched++;
    if (g_list_only) {
        printf("  %-12s %s\n", id, desc);
        return 0;
    }
    g_cases_run++;
    double t0 = tkm_audit_now_ms();
    int fails = fn(strict_ieee, verbose);
    double dt = tkm_audit_now_ms() - t0;
    if (fails > 0 || verbose || g_filter_substr != NULL) {
        printf("  [%s] (%7.1f ms) %-10s %s%s\n",
               fails == 0 ? "PASS" : "FAIL", dt, id, desc,
               fails > 0 ? "  <-- DEFECT" : "");
    }
    return fails;
}

static int wrap_l2_headless_math(int strict_ieee, int verbose) {
    return tkm_run_headless_math_audit(strict_ieee, verbose);
}
static int wrap_l2_gpu_math(int strict_ieee, int verbose) {
    return tkm_run_layer2_math_audit(strict_ieee, verbose);
}
static int wrap_tokenizer(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_tokenizer_audit(verbose);
}
static int wrap_grammar(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_grammar_audit(verbose);
}
static int wrap_image(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_image_audit(verbose);
}
static int wrap_audio(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_audio_audit(verbose);
}
static int wrap_security(int strict_ieee, int verbose) {
    (void)strict_ieee;
    return tkm_run_security_audit(verbose);
}

static void print_help(void) {
    printf("Usage: tkm_audit [options]\n");
    printf("  --layer1              Run Layer 1 (Engine/NVRTC/Guards) only\n");
    printf("  --layer2              Run Layer 2 (Math/Tokenizer/Grammar/Image/Audio) only\n");
    printf("  --latest              Run latest v13-v14 + Guard tests only (GPU)\n");
    printf("  --sanitizer-fast      Run compact high-density GPU kernel boundary suite (for compute-sanitizer)\n");
    printf("  --headless            Force headless mode (no GPU execution)\n");
    printf("  --strict-ieee         Disable --use_fast_math in NVRTC\n");
    printf("  --all-archs           Verify all supported SM architectures in NVRTC zero-spill audit\n");
    printf("  -f, --filter <substr> Run only cases whose ID or description matches <substr> (case-insensitive)\n");
    printf("  -j, --jobs <N>        Worker thread count for parallel NVRTC verification\n");
    printf("  --list                List matching audit cases without executing\n");
    printf("  -v, --verbose         Enable verbose diagnostics and compiler [Rule Hit] logs\n");
}

int main(int argc, char **argv) {
    int run_l1 = 1, run_l2 = 1, run_latest = 0, run_san_fast = 0;
    int strict_ieee = 0;
    int verbose = 0;
    int force_headless = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_help();
            return 0;
        } else if (!strcmp(argv[i], "--layer1"))          { run_l1 = 1; run_l2 = 0; }
        else if (!strcmp(argv[i], "--layer2"))            { run_l1 = 0; run_l2 = 1; }
        else if (!strcmp(argv[i], "--latest"))            { run_latest = 1; run_l1 = 0; run_l2 = 0; }
        else if (!strcmp(argv[i], "--sanitizer-fast"))    { run_san_fast = 1; run_l1 = 0; run_l2 = 0; }
        else if (!strcmp(argv[i], "--strict-ieee"))       { strict_ieee = 1; }
        else if (!strcmp(argv[i], "--all-archs"))         { g_all_archs = 1; }
        else if (!strcmp(argv[i], "--headless"))          { force_headless = 1; }
        else if (!strcmp(argv[i], "--list"))              { g_list_only = 1; }
        else if (!strcmp(argv[i], "--verbose") || !strcmp(argv[i], "-v")) { verbose = 1; }
        else if ((!strcmp(argv[i], "--filter") || !strcmp(argv[i], "-f")) && i + 1 < argc) {
            g_filter_substr = argv[++i];
        } else if ((!strcmp(argv[i], "--jobs") || !strcmp(argv[i], "-j")) && i + 1 < argc) {
            g_jobs = atoi(argv[++i]);
        }
    }

    tkm_core_set_quiet_diag(!verbose);
    int has_gpu = force_headless ? 0 : tkm_audit_has_gpu();
    if (run_latest && !has_gpu) {
        fprintf(stderr, "[Error] --latest requires a CUDA GPU.\n");
        return 1;
    }
    double t_total_0 = tkm_audit_now_ms();

    printf("#########################################################################################\n");
    printf("  TOKAMAK DECOUPLED TWO-TIER AUDIT SUITE (Mode=%s | NVRTC=%s | Jobs=%d)\n",
           has_gpu ? "Full Hardware GPU" : "Headless CI (Compiler+NVRTC+FP64)",
           strict_ieee ? "Strict IEEE-754" : "Default --use_fast_math",
           tkm_audit_jobs());
    if (g_filter_substr) {
        printf("  Active Filter: '%s'\n", g_filter_substr);
    }
    printf("#########################################################################################\n\n");

    if (!g_list_only) {
        int errs = tkm_verify_registry();
        if (errs > 0) {
            printf("[Registry Check] FAILED with %d errors!\n", errs);
            return 1;
        }
    }

    int total_fails = 0;
    if (run_san_fast) {
        if (!has_gpu) {
            printf("[Error] --sanitizer-fast requires a CUDA GPU.\n");
            return 1;
        }
        total_fails += tkm_run_sanitizer_fast_audit(strict_ieee, verbose);
    } else if (!has_gpu) {
        if (run_l1) {
            printf("=========================================================================================\n");
            printf("  LAYER 1 (HEADLESS CI): STATIC ARENA, KERNEL ABI & NVRTC MULTI-SM 0-SPILL VERIFICATION \n");
            printf("=========================================================================================\n");
            int f1 = 0;
            f1 += tkm_audit_run_case("L1.0", "Headless static arena, ABI & 20-arch NVRTC PTX (headless, nvrtc)",
                                     tkm_run_headless_compiler_and_nvrtc_audit, strict_ieee, verbose);
            f1 += tkm_run_guard_headless_audit(strict_ieee, verbose);
            printf("-----------------------------------------------------------------------------------------\n");
            printf("  Layer 1 (Headless) Summary: %d failure(s)\n", f1);
            printf("=========================================================================================\n\n");
            total_fails += f1;
        }
        if (run_l2) {
            total_fails += tkm_audit_run_case("L2.math", "Stage-A 98-Op FP64 FD64 & math laws (math, fd64)",
                                              wrap_l2_headless_math, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.tok", "ByteLevel BPE tokenizer audit (tokenizer)",
                                              wrap_tokenizer, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.gram", "JSON/Regex grammar bitmask audit (grammar)",
                                              wrap_grammar, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.img", "Image I/O & Vision preprocessing audit (image)",
                                              wrap_image, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.aud", "Audio mel-spectrogram & WAV audit (audio)",
                                              wrap_audio, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.sec", "Malformed parser & Studio HTTP/JSON security audit (security, negative)",
                                              wrap_security, strict_ieee, verbose);
        }
    } else if (run_latest) {
        total_fails += tkm_run_latest_engine_audit(strict_ieee, verbose);
        total_fails += tkm_run_guard_headless_audit(strict_ieee, verbose);
        total_fails += tkm_run_guard_gpu_audit(strict_ieee, verbose);
        total_fails += tkm_audit_run_case("L2.img", "Image I/O & Vision preprocessing audit (image)",
                                          wrap_image, strict_ieee, verbose);
    } else {
        if (run_l1) total_fails += tkm_run_layer1_engine_audit(strict_ieee, verbose);
        if (run_l2) {
            total_fails += tkm_audit_run_case("L2.math", "Stage-A/B FP64 & GPU math/grad audit (math, fd64)",
                                              wrap_l2_gpu_math, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.tok", "ByteLevel BPE tokenizer audit (tokenizer)",
                                              wrap_tokenizer, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.gram", "JSON/Regex grammar bitmask audit (grammar)",
                                              wrap_grammar, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.img", "Image I/O & Vision preprocessing audit (image)",
                                              wrap_image, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.aud", "Audio mel-spectrogram & WAV audit (audio)",
                                              wrap_audio, strict_ieee, verbose);
            total_fails += tkm_audit_run_case("L2.sec", "Malformed parser & Studio HTTP/JSON security audit (security, negative)",
                                              wrap_security, strict_ieee, verbose);
        }
    }

    if (g_list_only) {
        printf("\nTotal matching audit cases: %d\n", g_cases_matched);
        return 0;
    }

    if (g_filter_substr && g_cases_run == 0) {
        printf(">>> [AUDIT RESULT: FAIL] Filter '%s' matched 0 audit cases! <<<\n", g_filter_substr);
        return 1;
    }

    if (g_cases_run == 0) {
        printf(">>> [AUDIT RESULT: FAIL] No audit cases executed! <<<\n");
        return 1;
    }

    double total_ms = tkm_audit_now_ms() - t_total_0;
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
