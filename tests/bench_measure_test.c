// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
/* Exercise the production timing boundary without a driver or a physical GPU. */
#include <assert.h>
#include <stddef.h>
#include <string.h>

typedef int TkmRuntime;
typedef int cudaError_t;
enum { cudaSuccess = 0 };
static int steps, syncs, clocks, fail_sync, short_at;
static double times[2];
static int cudaDeviceSynchronize(void) { return ++syncs == fail_sync; }
static const char *cudaGetErrorString(int code) { (void)code; return "injected"; }
static void tkm_runtime_step(TkmRuntime *rt, void *input, void *labels, float lr) {
    (void)rt; (void)lr;
    assert(!input && !labels);
    ++steps;
}
static size_t tkm_runtime_forward(TkmRuntime *rt, const float *in, float *out, size_t n) {
    (void)rt;
    assert(in && out && n == 2);
    return ++steps == short_at ? n - 1 : n;
}
static double now(void) {
    assert(syncs == clocks + 1 && clocks < 2);
    return times[clocks++];
}

#include "../src/tkm_measure.h"

static int measure(int warmup, int n, int infer, int fail, int truncate, double end) {
    TkmRuntime rt = 0;
    float a[2] = {0};
    double result = -1;
    steps = syncs = clocks = 0;
    times[0] = 7.0;
    times[1] = end;
    fail_sync = fail;
    short_at = truncate;
    int ok = tkm_measure_steps(&rt, 0.001f, infer ? a : NULL, infer ? a : NULL,
                               infer ? 2 : 0, warmup, n, now, &result);
    if (ok) {
        assert(steps == warmup + n && syncs == 2 && clocks == 2);
        assert(result == end - times[0]);
    } else {
        assert(result == -1);
    }
    return ok;
}
int main(void) {
    assert(measure(0, 1, 0, 0, 0, 8) && steps == 1);
    assert(measure(1, 4, 0, 0, 0, 12) && steps == 5);
    assert(measure(0, 3, 1, 0, 0, 15) && steps == 3);
    assert(!measure(1, 4, 1, 0, 1, 12) && clocks == 0);
    assert(!measure(1, 4, 1, 0, 3, 12) && clocks == 1);
    assert(!measure(0, 1, 0, 1, 0, 8) && steps == 0);
    assert(!measure(0, 1, 0, 2, 0, 8) && clocks == 1);
    assert(!measure(0, 1, 0, 0, 0, 7));
    assert(!measure(0, 1, 0, 0, 0, NAN));
    assert(!measure(0, 0, 0, 0, 0, 8));
    return 0;
}
