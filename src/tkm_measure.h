// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
#ifndef TKM_MEASURE_H
#define TKM_MEASURE_H

/* Include after tkm.h and cuda_runtime.h in the CLI and Studio drivers.
   NULL inputs enqueue resident training steps without copying back a loss.
   Both drivers own the active device and run outside graph capture. */
#include <math.h>
#include <stdio.h>

static int tkm_measure_steps(TkmRuntime *rt, float lr, const float *input,
                             float *output, size_t count, int warmup, int steps,
                             double (*clock_ms)(void), double *elapsed_ms) {
    if (!rt || steps <= 0 || warmup < 0 || !clock_ms || !elapsed_ms) return 0;
    if (input ? (!output || !count) : (output || count)) return 0;

    double start = 0.0;
    for (int phase = 0; phase < 2; phase++) {
        int n = phase ? steps : warmup;
        if (phase) start = clock_ms();
        for (int i = 0; i < n; i++) {
            if (input) {
                if (tkm_runtime_forward(rt, input, output, count) != count) {
                    fprintf(stderr, "[Error] Incomplete inference output.\n");
                    return 0;
                }
            } else {
                tkm_runtime_step(rt, NULL, NULL, lr);
            }
        }
        /* Exclude queued setup/warmup and drain the measured batch once.
           A device error invalidates the whole sample, including its timing. */
        cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            fprintf(stderr, "[Error] %s synchronization failed: %s\n",
                    phase ? "Measurement" : "Warmup", cudaGetErrorString(status));
            return 0;
        }
    }
    double elapsed = clock_ms() - start;
    if (!isfinite(elapsed) || elapsed <= 0.0) return 0;
    *elapsed_ms = elapsed;
    return 1;
}

#endif
