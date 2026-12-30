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
static int         g_skipped = 0, g_parts_skipped = 0, g_partial = 0;

void tkm_audit_skip_part(const char *part, const char *reason) {
    ++g_parts_skipped;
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
    int before = g_parts_skipped;
    double t0 = tkm_audit_now_ms();
    int fails = fn(strict_ieee, verbose);
    double dt = tkm_audit_now_ms() - t0;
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
    if (fails || before != g_parts_skipped || verbose || g_filter_substr != NULL) {
        printf("  [%s] (%7.1f ms) %-10s %s%s\n", status, dt, id, desc,
               fails > 0 ? "  <-- DEFECT" : "");
    }
    if (fails == TKM_AUDIT_SKIP) return 0;
    return fails < 0 ? 1 : fails;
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
    printf("  --auto                Select hardware when available (default)\n");
    printf("  --require-gpu         Fail if no CUDA device is available\n");
    printf("  --fail-on-skip        Require all selected cases and hardware subchecks\n");
    printf("  --headless            Force headless mode (no GPU execution)\n");
    printf("  --strict-ieee         Disable --use_fast_math in NVRTC\n");
    printf("  --all-archs           Verify all supported SM architectures in NVRTC zero-spill audit\n");
    printf("  -f, --filter <substr> Run only cases whose ID or description matches <substr> (case-insensitive)\n");
    printf("  -j, --jobs <N>        NVRTC spill workers (1..64)\n");
    printf("  --list                List matching audit cases without executing\n");
    printf("  -v, --verbose         Enable verbose diagnostics and compiler [Rule Hit] logs\n");
}

int main(int argc, char **argv) {
    int run_l1 = 1, run_l2 = 1, run_latest = 0, run_san_fast = 0;
    int strict_ieee = 0;
    int verbose = 0;
    int force_headless = 0, require_gpu = 0, automatic = 0, fail_on_skip = 0;

    int help = 0;
    const char *suite = NULL;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            help = 1;
        } else if (!strcmp(arg, "--layer1") || !strcmp(arg, "--layer2") ||
                   !strcmp(arg, "--latest") || !strcmp(arg, "--sanitizer-fast")) {
            if (suite && strcmp(suite, arg)) {
                fprintf(stderr, "[Audit CLI] Conflicting suites: %s and %s\n", suite, arg);
                return 2;
            }
            suite = arg;
            run_l1 = !strcmp(arg, "--layer1");
            run_l2 = !strcmp(arg, "--layer2");
            run_latest = !strcmp(arg, "--latest");
            run_san_fast = !strcmp(arg, "--sanitizer-fast");
        } else if (!strcmp(arg, "--strict-ieee")) strict_ieee = 1;
        else if (!strcmp(arg, "--all-archs")) g_all_archs = 1;
        else if (!strcmp(arg, "--headless")) force_headless = 1;
        else if (!strcmp(arg, "--require-gpu")) require_gpu = 1;
        else if (!strcmp(arg, "--auto")) automatic = 1;
        else if (!strcmp(arg, "--fail-on-skip")) fail_on_skip = 1;
        else if (!strcmp(arg, "--list")) g_list_only = 1;
        else if (!strcmp(arg, "--verbose") || !strcmp(arg, "-v")) verbose = 1;
        else if (!strcmp(arg, "--filter") || !strcmp(arg, "-f")) {
            if (g_filter_substr || i + 1 >= argc || !argv[i+1][0] || argv[i+1][0] == '-') {
                fprintf(stderr, "[Audit CLI] Supply exactly one nonempty filter value\n");
                return 2;
            }
            g_filter_substr = argv[++i];
        } else if (!strcmp(arg, "--jobs") || !strcmp(arg, "-j")) {
            const char *value = i + 1 < argc ? argv[++i] : "";
            /* Bound the accumulator before multiplying, even for arbitrarily long input. */
            int jobs = 0;
            if (!g_jobs) {
                for (const char *p = value; *p; ++p) {
                    if (*p < '0' || *p > '9') { jobs = 0; break; }
                    jobs = jobs * 10 + (*p - '0');
                    if (jobs > 64) break;
                }
            }
            if (jobs < 1 || jobs > 64) {
                fprintf(stderr, "[Audit CLI] Supply --jobs once with a decimal integer in [1, 64]\n");
                return 2;
            }
            g_jobs = jobs;
        } else {
            fprintf(stderr, "[Audit CLI] Unknown argument '%s'. See --help.\n", arg);
            return 2;
        }
    }
    if (force_headless + require_gpu + automatic > 1) {
        fprintf(stderr, "[Audit CLI] Conflicting device modes\n");
        return 2;
    }
    if (force_headless && (run_latest || run_san_fast)) {
        fprintf(stderr, "[Audit CLI] %s requires a CUDA GPU, incompatible with --headless\n", suite);
        return 2;
    }
    if (help) {
        print_help();
        return 0;
    }

    tkm_core_set_quiet_diag(!verbose);
    int count = force_headless ? 0 : tkm_audit_probe_devices();
    if (count < 0) return 1;
    int has_gpu = count > 0;
    if (!has_gpu && (require_gpu || run_latest || run_san_fast)) {
        fprintf(stderr, "[Audit GPU] %s requires a CUDA GPU.\n", require_gpu ? "--require-gpu" : suite);
        return 1;
    }
    if (!force_headless && !has_gpu) {
        fprintf(stderr, "[Audit GPU] No CUDA devices. Auto mode selected headless coverage.\n");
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

    if (g_skipped || g_parts_skipped) {
        printf("[Coverage] partial=%d skipped_cases=%d skipped_parts=%d\n",
               g_partial, g_skipped, g_parts_skipped);
        if (fail_on_skip) {
            fprintf(stderr, "[Audit GPU] --fail-on-skip requires complete coverage\n");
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
