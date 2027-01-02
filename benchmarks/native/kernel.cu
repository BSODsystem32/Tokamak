// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Resident, serialized comparison worker. All controls run outside timed regions.
#define NOMINMAX
#include "intervals.cuh"
#include <sstream>

extern "C" TkmRuntime *tkm_audit_compile_dsl(const char *, int, int, int, int, int);
extern "C" int tkm_audit_exec_fwd_bwd_only(TkmRuntime *, const float *, const uint8_t *,
                                           const float *, int, uint32_t, float *);
extern "C" int tkm_audit_read_arena_f32(TkmRuntime *, int, int, float *, size_t);

#include "kernel_ops.cuh"

namespace {
using namespace bench;

const char *route(TkmRuntime *rt, int i, const std::string& requested) {
    const auto &node = rt->graph.nodes[i];
    const auto &state = rt->nstate[i];
    if (node.op == OP_QKNORM) {
        BENCH_CHECK(requested == "qknorm");
        return "qknorm";
    }
    if (node.op == OP_GATED_DELTANET) {
        BENCH_CHECK(!rt->kv.enabled && state.jit_hook_fwd && state.jit_hook_bwd);
        bool custom = TKM_HAS_HOOK(node.ssm_state_spec_id);
        bool wy = !custom && node.W >= 32 && node.head_dim > 0 &&
                  node.head_dim <= 128 && state.d_gdn_wy_ws;
        if (wy) BENCH_CHECK(state.jit_gdn_gate_fwd && state.jit_gdn_gate_bwd);
        const char *used = custom ? "state" : (wy ? "wy" : "decay");
        BENCH_CHECK(requested == used && (custom || TKM_HAS_HOOK(node.ssm_decay_spec_id)));
        return used;
    }
    if (node.op == OP_CROSS_ATTN) {
        BENCH_CHECK(requested == "cross");
        return "cross";
    }
    BENCH_CHECK(node.op == OP_GQA_ATTN && !rt->kv.enabled);
    bool jit = state.jit_hook_fwd != nullptr;
    BENCH_CHECK(jit == (state.jit_hook_bwd != nullptr) && jit == (state.jit_hook_bwd2 != nullptr));
    BENCH_CHECK(requested == (jit ? "score" : "static"));
    return jit ? "score" : "static";
}

void runtime(std::istringstream& spec) {
    std::string requested, phase, dsl;
    int warm, reps, calls, context;
    BENCH_CHECK(spec >> requested >> phase >> warm >> reps >> calls >> context);
    BENCH_CHECK(phase == "F" || phase == "B" || phase == "FB");
    BENCH_CHECK((warm == 10 || warm == 30 || warm == 6) && reps >= 1 && reps <= 10000);
    BENCH_CHECK((calls == 1 || calls == 4) && context >= 0 && context <= 65536);
    BENCH_CHECK(std::getline(std::cin, dsl) && !dsl.empty() && dsl.size() < 1024);
    std::replace(dsl.begin(), dsl.end(), '|', '\n');

    srand(42);
    size_t h0, h1, m0, m1;
    tkm_nvrtc_cache_get_stats(&h0, &m0);
    auto *r = tkm_audit_compile_dsl(dsl.c_str(), 1, 1, 1, 1, 0);
    BENCH_CHECK(r && r->training_enabled && !r->strict_ieee && r->stream);
    const TkmGraph &g = r->graph;
    int last = g.num_nodes - 1;
    while (last > 0 && g.nodes[last].dead) --last;
    BENCH_CHECK(last > 0 && g.batch_size == 1);
    const auto &node = g.nodes[last];
    const char *path = route(r, last, requested);
    auto elements = [](const TkmNode &n) {
        size_t count = (size_t)n.H * n.W * n.C;
        BENCH_CHECK(count > 0 && count <= (1u << 26));
        return (int)count;
    };
    int n = elements(g.nodes[0]), out = elements(node);
    BENCH_CHECK(n == out);
    std::vector<float> x(n), dy(out), y(out), dx(n), enc(context * 96);
    if (context) {
        for (int i = 0; i < context * 96; ++i) enc[i] = sinf(.121f * i);
        BENCH_CHECK(tkm_runtime_set_cross_context(r, enc.data(), context, 96));
    }
    for (int i = 0; i < n; ++i) {
        x[i] = sinf(.11f * i);
        dy[i] = cosf(.031f * i);
    }
    auto prime = [&] {
        BENCH_CHECK(tkm_audit_exec_fwd_bwd_only(r, x.data(), nullptr, dy.data(), 1, 1, nullptr));
        fence();
    };
    prime();
    BENCH_CHECK(tkm_audit_read_arena_f32(r, last, 0, y.data(), out));
    BENCH_CHECK(tkm_audit_read_arena_f32(r, 0, 1, dx.data(), n));
    double check_y = norm2(y), check_dx = norm2(dx);
    auto forward = [&] { tkm_gpu_execute_forward_pass(r, 0, 1); };
    auto backward = [&] { tkm_gpu_execute_backward_pass(r); };
    bool fwd = phase == "F";
    auto direction = [&] { if (fwd) forward(); else backward(); };
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    size_t nodes = 0;
    if (calls == 4) {
        BENCH_CHECK(phase != "FB");
        for (int i = 0; i < 5; ++i) direction();
        fence();
        BENCH_CHECK(cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
        for (int i = 0; i < calls; ++i) direction();
        BENCH_CHECK(cudaStreamEndCapture(r->stream, &graph) == cudaSuccess && graph);
        BENCH_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess);
        BENCH_CHECK(nodes >= 4 && nodes % 4 == 0);
        BENCH_CHECK(cudaGraphInstantiate(&replay, graph, 0) == cudaSuccess);
    }
    tkm_nvrtc_cache_get_stats(&h1, &m1);
    BENCH_CHECK(h1 >= h0 && m1 >= m0);
    printf("@bench {\"kind\":\"ready\",\"route\":\"%s\",\"nodes\":%zu,\"elements\":%d,"
           "\"bf16\":%d,\"window\":%d,\"causal\":%d,\"hits\":%zu,\"misses\":%zu,"
           "\"input_l2_sq\":%.17g,\"dy_l2_sq\":%.17g,\"output_l2_sq\":%.17g,"
           "\"dx_l2_sq\":%.17g}\n", path, nodes, n, (int)(r->compute_dtype == TKM_DTYPE_BF16),
           node.sliding_window, node.causal, h1-h0, m1-m0, norm2(x), norm2(dy), check_y, check_dx);
    BENCH_CHECK(!fflush(stdout));
    while (next_tick()) {
        prime();
        if (phase == "FB") {
            host_burst([&] { forward(); backward(); });
        } else if (replay) {
            intervals(r->stream, [&] {
                BENCH_CHECK(cudaGraphLaunch(replay, r->stream) == cudaSuccess);
            }, warm, reps, calls);
        } else {
            intervals(r->stream, direction, warm, reps, calls);
        }
    }
    if (replay) BENCH_CHECK(cudaGraphExecDestroy(replay) == cudaSuccess);
    if (graph) BENCH_CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    prime();
    BENCH_CHECK(tkm_audit_read_arena_f32(r, 0, 1, dx.data(), n));
    BENCH_CHECK(tkm_runtime_forward(r, x.data(), y.data(), n) == n);
    fence();
    tkm_runtime_free(r);
    printf("@bench {\"kind\":\"end\",\"output_l2_sq\":%.17g,\"dx_l2_sq\":%.17g}\n",
           norm2(y), norm2(dx));
}
} // namespace

int main(int argc, char **argv) {
    BENCH_CHECK(argc == 2);
    int cpu = bind_caller(number(argv[1], -1, 1023));
    int device = -1, driver = 0, version = 0;
    cudaDeviceProp prop{};
    BENCH_CHECK(cudaGetDevice(&device) == cudaSuccess);
    BENCH_CHECK(cudaGetDeviceProperties(&prop, device) == cudaSuccess);
    BENCH_CHECK(cudaDriverGetVersion(&driver) == cudaSuccess);
    BENCH_CHECK(cudaRuntimeGetVersion(&version) == cudaSuccess);
    printf("@bench {\"kind\":\"start\",\"cpu\":%d,\"sm\":%d,\"driver\":%d,"
           "\"runtime\":%d,\"device\":%d,\"bus\":%d}\n", cpu, prop.major * 10 + prop.minor,
           driver, version, device, prop.pciBusID);
    BENCH_CHECK(!fflush(stdout));
    for (;;) {
        std::string line, type;
        BENCH_CHECK(std::getline(std::cin, line));
        if (line == "quit") break;
        std::istringstream spec(line);
        BENCH_CHECK(spec >> type);
        if (type == "net") runtime(spec);
        else if (type == "tp") local_tp(spec);
        else if (type == "sample") sample_logits(spec);
        else if (type == "paged") paged(spec);
        else BENCH_CHECK(false);
        BENCH_CHECK(!fflush(stdout));
    }
    fence();
    return fflush(stdout) || ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
