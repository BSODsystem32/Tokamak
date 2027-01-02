// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Diagnostic executable only. The regular engine never takes these timers.
#define NOMINMAX
#include "intervals.cuh"
#include <nvrtc.h>
#include <cuda.h>

namespace {
struct Timing {
    int calls = 0;
    double total = 0;

    template<typename Fn> auto measure(Fn fn) {
        const auto start = bench::Clock::now();
        auto result = fn();
        total += bench::elapsed_ms(start);
        ++calls;
        return result;
    }
};

Timing compilation, loading;

nvrtcResult measure_compile(nvrtcProgram program, int n, const char *const *options) {
    return compilation.measure([&] { return nvrtcCompileProgram(program, n, options); });
}

CUresult measure_load(CUmodule *module, const void *image, unsigned int n,
                      CUjit_option *opts, void **values) {
    return loading.measure([&] { return cuModuleLoadDataEx(module, image, n, opts, values); });
}
} // namespace

// Compile the same engine translation unit into this probe. The linker
// does not need the corresponding member of the static archive.
#define nvrtcCompileProgram measure_compile
#define cuModuleLoadDataEx measure_load
#include "tkm_nvrtc.cu"
#undef cuModuleLoadDataEx
#undef nvrtcCompileProgram

extern "C" int tkm_audit_exec_fwd_bwd_only(TkmRuntime *, const float *, const uint8_t *,
                                           const float *, int, uint32_t, float *);
extern "C" int tkm_audit_read_arena_f32(TkmRuntime *, int, int, float *, size_t);

static void measure(int cpu, int iters, const char *path, int seq) {
    using namespace bench;
    compilation = {};
    loading = {};
    auto src = load_bytes(path, 16384);
    src.push_back(0);
    auto stamp = Clock::now();
    BENCH_CHECK(cudaFree(nullptr) == cudaSuccess);
    fence();
    double context_ms = elapsed_ms(stamp);
    int driver = 0, major = 0, minor = 0;
    BENCH_CHECK(cudaDriverGetVersion(&driver) == cudaSuccess);
    BENCH_CHECK(nvrtcVersion(&major, &minor) == NVRTC_SUCCESS);

    srand(42);
    size_t h0, m0, h1, m1;
    tkm_nvrtc_cache_get_stats(&h0, &m0);
    auto *g = (TkmGraph *)calloc(1, sizeof(TkmGraph));
    BENCH_CHECK(g);
    char error[512]{};
    auto total = Clock::now();
    BENCH_CHECK(tkm_parse_dsl_safe(g, (const char*)src.data(), 1, error, sizeof(error)));
    double parse_ms = elapsed_ms(total);
    stamp = Clock::now();
    tkm_optimize_and_bind_ex(g, 1, 1);
    tkm_plan_memory_ex(g, 1);
    double plan_ms = elapsed_ms(stamp);
    stamp = Clock::now();
    char *code = tkm_codegen_cuda_string(g);
    BENCH_CHECK(code);
    double codegen_ms = elapsed_ms(stamp);
    stamp = Clock::now();
    auto *rt = tkm_runtime_ignite_ex(g, code, 1, 0);
    BENCH_CHECK(rt && rt->training_enabled && !rt->strict_ieee);
    fence();
    double ignite_ms = elapsed_ms(stamp);
    double ready_ms = elapsed_ms(total);
    tkm_nvrtc_cache_get_stats(&h1, &m1);
    BENCH_CHECK(h1 >= h0 && m1 >= m0 && loading.calls > 0);
    free(code);
    tkm_graph_free(g);
    free(g);

    constexpr int n = 9 * 64;
    std::vector<float> x(n), dy(n), y(n), dx(n), first(n);
    for (int i = 0; i < n; ++i) {
        x[i] = sinf(.121f * i);
        dy[i] = cosf(.147f * i);
    }
    fence();
    stamp = Clock::now();
    BENCH_CHECK(tkm_runtime_forward(rt, x.data(), first.data(), n) == n);
    fence();
    double first_ms = elapsed_ms(stamp);
    constexpr int warmup = 3;
    for (int i = 0; i < warmup; ++i)
        BENCH_CHECK(tkm_runtime_forward(rt, x.data(), y.data(), n) == n);
    fence();
    stamp = Clock::now();
    for (int i = 0; i < iters; ++i)
        BENCH_CHECK(tkm_runtime_forward(rt, x.data(), y.data(), n) == n);
    fence();
    double steady_ms = elapsed_ms(stamp);
    BENCH_CHECK(y == first);
    BENCH_CHECK(tkm_audit_exec_fwd_bwd_only(rt, x.data(), nullptr, dy.data(), 1, 1, nullptr));
    BENCH_CHECK(tkm_audit_read_arena_f32(rt, 0, 1, dx.data(), dx.size()));
    fence();
    double output = norm2(y), gradient = norm2(dx);
    FILE *fp = fopen("tensors.f32", seq ? "ab" : "wb");
    BENCH_CHECK(fp && fwrite(y.data(), sizeof(float), n, fp) == n &&
                fwrite(dx.data(), sizeof(float), n, fp) == n && !fclose(fp));
    int sm = rt->sm_arch;
    tkm_runtime_free(rt);
    printf("@bench {\"cpu\":%d,\"sm\":%d,\"driver\":%d,\"nvrtc\":\"%d.%d\","
           "\"hits\":%zu,\"misses\":%zu,\"compile_calls\":%d,\"load_calls\":%d,"
           "\"context_ms\":%.12g,\"parse_ms\":%.12g,\"plan_ms\":%.12g,"
           "\"codegen_ms\":%.12g,\"ignite_ms\":%.12g,\"ready_ms\":%.12g,"
           "\"compile_ms\":%.12g,\"load_ms\":%.12g,\"first_ms\":%.12g,"
           "\"steady_ms\":%.12g,\"warmup\":%d,\"iterations\":%d,"
           "\"output_l2_sq\":%.17g,\"dx_l2_sq\":%.17g}\n",
           cpu, sm, driver, major, minor, h1-h0, m1-m0, compilation.calls, loading.calls,
           context_ms, parse_ms, plan_ms, codegen_ms, ignite_ms, ready_ms,
           compilation.total, loading.total, first_ms, steady_ms, warmup, iters, output, gradient);
    BENCH_CHECK(!fflush(stdout) && !ferror(stdout));
}

int main(int argc, char **argv) {
    BENCH_CHECK(argc >= 4 && argc <= 14);
    int cpu = bench::bind_caller(bench::number(argv[1], -1, 1023));
    int iters = bench::number(argv[2], 1, 10000);
    for (int i = 3; i < argc; ++i) measure(cpu, iters, argv[i], i-3);
    return 0;
}
