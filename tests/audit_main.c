// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// tests/audit_main.c -- Unified CLI Runner for Tokamak Decoupled Two-Tier Audit Suite

#include "tkm_audit.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    int run_l1 = 1, run_l2 = 1, run_latest = 0;
    int strict_ieee = 0;
    int verbose = 0;
    int force_headless = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--layer1"))          { run_l1 = 1; run_l2 = 0; }
        else if (!strcmp(argv[i], "--layer2"))     { run_l1 = 0; run_l2 = 1; }
        else if (!strcmp(argv[i], "--latest"))     { run_latest = 1; run_l1 = 0; run_l2 = 0; }
        else if (!strcmp(argv[i], "--strict-ieee")){ strict_ieee = 1; }
        else if (!strcmp(argv[i], "--headless"))   { force_headless = 1; }
        else if (!strcmp(argv[i], "--verbose") || !strcmp(argv[i], "-v")) { verbose = 1; }
    }

    int has_gpu = force_headless ? 0 : tkm_audit_has_gpu();

    printf("#########################################################################################\n");
    printf("  TOKAMAK DECOUPLED TWO-TIER AUDIT SUITE (Mode=%s | NVRTC=%s)\n",
           has_gpu ? "Full Hardware GPU" : "Headless CI (Compiler+NVRTC+FP64)",
           strict_ieee ? "Strict IEEE-754" : "Default --use_fast_math");
    printf("#########################################################################################\n\n");

    int errs = tkm_verify_registry();
    if (errs > 0) {
        printf("[Registry Check] FAILED with %d errors!\n", errs);
        return 1;
    }

    int total_fails = 0;
    if (!has_gpu) {
        if (run_l1) {
            printf("=========================================================================================\n");
            printf("  LAYER 1 (HEADLESS CI): STATIC ARENA, KERNEL ABI & NVRTC PTX JIT VERIFICATION          \n");
            printf("=========================================================================================\n");
            int f1 = tkm_run_headless_compiler_and_nvrtc_audit(strict_ieee, verbose);
            printf("-----------------------------------------------------------------------------------------\n");
            printf("  Layer 1 (Headless) Summary: %d failure(s)\n", f1);
            printf("=========================================================================================\n\n");
            total_fails += f1;
        }
        if (run_l2) {
            total_fails += tkm_run_headless_math_audit(strict_ieee, verbose);
            total_fails += tkm_run_tokenizer_audit(verbose);
            total_fails += tkm_run_grammar_audit(verbose);
            total_fails += tkm_run_image_audit(verbose);
            total_fails += tkm_run_audio_audit(verbose);
        }
    } else if (run_latest) {
        total_fails += tkm_run_latest_engine_audit(strict_ieee, verbose);
        total_fails += tkm_run_image_audit(verbose);
    } else {
        if (run_l1) total_fails += tkm_run_layer1_engine_audit(strict_ieee, verbose);
        if (run_l2) {
            total_fails += tkm_run_layer2_math_audit(strict_ieee, verbose);
            total_fails += tkm_run_tokenizer_audit(verbose);
            total_fails += tkm_run_grammar_audit(verbose);
            total_fails += tkm_run_image_audit(verbose);
            total_fails += tkm_run_audio_audit(verbose);
        }
    }

    if (total_fails == 0) {
        printf(">>> [AUDIT RESULT: PASS] 0 failures across all active audit tiers! <<<\n");
        return 0;
    } else {
        printf(">>> [AUDIT RESULT: FAIL] Caught %d total defect(s) across audit tiers! <<<\n", total_fails);
        return 1;
    }
}
