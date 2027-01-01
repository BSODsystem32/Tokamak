// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Host-side benchmark. All device work comes from the selected Tokamak build.
#include "bench_utils.cuh"

using namespace bench;
using Bytes = std::vector<unsigned char>;

static uint32_t big32(const unsigned char *p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

struct Batch {
    std::string kind;
    int b;
    size_t rows, features, labels, examples = 0;
    std::vector<float> x, y;
    std::vector<int32_t> tokens, next;
    Bytes classes, data, idx;
    uint32_t rng = 0xC0FFEE11u;

    void prepare(TkmRuntime *rt, int steps, const char *file, const char *other) {
        b = rt->graph.batch_size;
        const auto &nodes = rt->graph.nodes;
        int last = rt->graph.num_nodes - 1;
        while (last > 0 && nodes[last].dead) --last;
        BENCH_CHECK(last > 0);
        const auto &output = nodes[last];
        features = tkm_runtime_input_elements(rt) / b;
        rows = size_t(nodes[0].H) * nodes[0].W;
        BENCH_CHECK(features > 0 && rows > 0 && features <= INT_MAX / b);
        if (kind == "infer") {
            BENCH_CHECK(!file && !other && !rt->training_enabled);
            const size_t n = tkm_runtime_output_elements(rt);
            BENCH_CHECK(n && n <= INT_MAX);
            y.resize(n);
        } else {
            BENCH_CHECK(rt->training_enabled && output.in0 >= 0 && output.in0 < last);
            const auto &pred = nodes[output.in0];
            labels = size_t(pred.H) * pred.W;
            BENCH_CHECK(labels && labels <= INT_MAX / b);
            if (kind == "regression") {
                BENCH_CHECK(!file && !other && output.op == OP_MSE_LOSS && pred.C > 0);
                y.resize(b * labels * pred.C);
                for (size_t i = 0; i < y.size(); ++i) y[i] = float(int(i % 73) - 36) / 128;
            } else {
                BENCH_CHECK(output.op == OP_SOFTMAX_CE);
                if (kind == "tokens") {
                    BENCH_CHECK(!other && labels == rows && (pred.C == 256 || (!file && pred.C == 4096)));
                    tokens.resize(b * rows);
                    next.resize(b * rows);
                    if (file) {
                        data = load_bytes(file, 1u << 30);
                        BENCH_CHECK(data.size() > rows + 1);
                    }
                    return;
                }
                BENCH_CHECK(pred.C == 10);
                classes.resize(b * labels);
                if (kind == "mnist") {
                    BENCH_CHECK(file && other && features == 784 && labels == 1);
                    data = load_bytes(file, 1u << 30);
                    idx = load_bytes(other, 1u << 25);
                    BENCH_CHECK(data.size() >= 16 && big32(data.data()) == 2051 &&
                                big32(data.data() + 8) == 28 && big32(data.data() + 12) == 28);
                    examples = big32(data.data() + 4);
                    BENCH_CHECK(data.size() == 16 + examples * features && idx.size() == examples + 8 &&
                                big32(idx.data()) == 2049 && big32(idx.data() + 4) == examples);
                } else if (kind == "cifar") {
                    BENCH_CHECK(file && !other && features == 3072 && labels == 1);
                    data = load_bytes(file, 1u << 30);
                    BENCH_CHECK(data.size() % 3073 == 0);
                    examples = data.size() / 3073;
                } else {
                    BENCH_CHECK(kind == "classify" && !file && !other);
                    for (size_t i = 0; i < classes.size(); ++i) classes[i] = (i * 7 + 3) % 10;
                }
                if (file) BENCH_CHECK(examples >= size_t(steps) * b);
            }
        }
        x.resize(features * b);
        if (data.empty())
            for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 23) % 127) - 63) / 256;
    }

    void fill(int step) {
        if (kind == "tokens") {
            for (int sample = 0; sample < b; ++sample) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                size_t off = data.empty() ? rng : rng % (data.size() - rows - 1);
                for (size_t j = 0; j <= rows; ++j) {
                    int32_t token = data.empty() ? int(((off + j) * 17 + 5) % 256) : data[off + j];
                    if (j < rows) tokens[sample * rows + j] = token;
                    if (j) next[sample * rows + j - 1] = token;
                }
            }
        } else if (examples) {
            for (int i = 0; i < b; ++i) {
                size_t row = size_t(step) * b + i;
                const unsigned char *p = data.data() + (idx.empty() ? 3073 * row : 16 + 784 * row);
                classes[i] = idx.empty() ? *p++ : idx[8 + row];
                BENCH_CHECK(classes[i] < 10);
                for (size_t j = 0; j < features; ++j)
                    x[i * features + j] = p[idx.empty() ? (j % 3) * 1024 + j / 3 : j] / 255.0f;
            }
        }
    }

    float step(TkmRuntime *rt, float lr) {
        if (kind == "tokens") return tkm_runtime_step_tokens(rt, tokens.data(), next.data(), lr);
        if (kind == "regression") return tkm_runtime_step_regression(rt, x.data(), y.data(), lr);
        if (kind != "infer") return tkm_runtime_step(rt, x.data(), classes.data(), lr);
        BENCH_CHECK(tkm_runtime_forward(rt, x.data(), y.data(), y.size()) == y.size());
        return 0;
    }
};

static TkmOptState opt(TkmRuntime *rt) {
    TkmOptState state{};
    read_device(&state, rt->d_opt_state, 1);
    return state;
}

static Bytes weights(TkmRuntime *rt) {
    size_t n = tkm_runtime_weight_bytes(rt), wrote = 0;
    BENCH_CHECK(n > 8 && n <= 1024ull * 1024 * 1024);
    Bytes value(n);
    BENCH_CHECK(tkm_save_weights_buffer(rt, value.data(), n, &wrote) && wrote == n);
    return value;
}

static double weight_delta(const Bytes &a, const Bytes &b, TkmRuntime *rt) {
    BENCH_CHECK(a.size() == b.size());
    double delta = 0;
    size_t pos = 8;
    for (int i = 0; i < rt->h_sgd.count; ++i) {
        pos += 4;
        for (int j = 0; j < rt->h_sgd.size[i]; ++j, pos += 4) {
            BENCH_CHECK(pos + sizeof(float) <= b.size());
            float u, v;
            memcpy(&u, a.data() + pos, 4);
            memcpy(&v, b.data() + pos, 4);
            BENCH_CHECK(std::isfinite(u) && std::isfinite(v));
            delta += std::abs(double(u) - v);
        }
    }
    BENCH_CHECK(pos == a.size() && delta > 0 && std::isfinite(delta));
    return delta;
}

int main(int argc, char **argv) {
    BENCH_CHECK(argc >= 7 && argc <= 9);
    Batch batch;
    batch.kind = argv[2];
    const bool train = batch.kind != "infer";
    const int b = number(argv[3], 1, 4096);
    const int warmup = number(argv[4], 0, 1000);
    const int steps = number(argv[5], 1, 1000000);
    const bool checkpoint = number(argv[6], 0, 1) != 0;
    BENCH_CHECK(!checkpoint || train);
    srand(42);
    const auto start = Clock::now();
    TkmRuntime *rt = train ? tkm_load_file(argv[1], b) : tkm_load_file_inference(argv[1], b);
    BENCH_CHECK(rt && rt->graph.batch_size == b);
    const bool adam = rt->graph.opt.type == OPT_ADAMW;
    const float lr = adam ? 0.0001f : 0.001f;
    batch.prepare(rt, warmup + steps, argc > 7 ? argv[7] : nullptr, argc > 8 ? argv[8] : nullptr);
    fence();
    const double init = elapsed_ms(start);
    const auto heat = Clock::now();
    for (int i = 0; i < warmup; ++i) {
        batch.fill(i);
        float loss = batch.step(rt, lr);
        BENCH_CHECK(std::isfinite(loss));
    }
    fence();
    const double warm_ms = elapsed_ms(heat);
    TkmOptState before{};
    Bytes base;
    if (train) {
        before = opt(rt);
        base = weights(rt);
    }
    std::vector<float> losses(steps);
    double compute = 0;
    fence();
    const auto begin = Clock::now();
    for (int i = 0; i < steps; ++i) {
        batch.fill(i + warmup);
        const auto call = Clock::now();
        losses[i] = batch.step(rt, lr);
        compute += elapsed_ms(call);
        BENCH_CHECK(std::isfinite(losses[i]));
    }
    fence();
    const double pipeline = elapsed_ms(begin);
    BENCH_CHECK(compute > 0 && pipeline >= compute);
    printf("TKM_WORK {\"schema\":1,\"batch\":%d,\"steps\":%d,\"warmup\":%d,"
           "\"warmup_ms\":%.12g,\"init_ms\":%.12g,\"pipeline_ms\":%.12g,\"call_ms\":%.12g,"
           "\"precision\":\"%s\",\"sm\":%d,\"strict\":%s,\"samples\":%lld,"
           "\"tokens\":%lld,\"unused_rows\":%lld,",
           b, steps, warmup, warm_ms, init, pipeline, compute,
           rt->compute_dtype == TKM_DTYPE_BF16 ? "bf16" : "fp16", rt->sm_arch,
           rt->strict_ieee ? "true" : "false", (long long)b * steps,
           batch.kind == "tokens" ? (long long)b * steps * batch.rows : 0LL,
           batch.examples ? (long long)batch.examples - (long long)b * (steps + warmup) : 0LL);
    if (train) {
        const TkmOptState after = opt(rt);
        BENCH_CHECK(!after.found_inf && std::isfinite(after.grad_sq_sum) && after.grad_sq_sum > 0);
        BENCH_CHECK(after.step == before.step + steps);
        const auto snapshot = Clock::now();
        Bytes trained = weights(rt);
        const double save_ms = elapsed_ms(snapshot);
        const double delta = weight_delta(base, trained, rt);
        double load_ms = 0;
        if (checkpoint) {
            BENCH_CHECK(tkm_load_weights_buffer(rt, base.data(), base.size()));
            fence();
            BENCH_CHECK(weights(rt) == base);
            const auto restore = Clock::now();
            BENCH_CHECK(tkm_load_weights_buffer(rt, trained.data(), trained.size()));
            fence();
            load_ms = elapsed_ms(restore);
            BENCH_CHECK(weights(rt) == trained);
        }
        printf("\"optimizer\":\"%s\",\"lr\":%.9g,\"updates\":%u,\"warmup_updates\":%u,"
               "\"weight_delta_l1\":%.15g,\"grad_sq_sum\":%.15g,\"save_ms\":%.12g,"
               "\"load_ms\":%.12g,\"reloaded\":%s,\"loss\":[",
               adam ? "AdamW" : "SGD", lr, after.step - before.step, before.step,
               delta, after.grad_sq_sum, save_ms, load_ms, checkpoint ? "true" : "false");
        for (int i = 0; i < steps; ++i) printf("%s%.9g", i ? "," : "", losses[i]);
        printf("]");
    } else {
        double norm = 0;
        for (float v : batch.y) {
            BENCH_CHECK(std::isfinite(v));
            norm += double(v) * v;
        }
        BENCH_CHECK(norm > 0 && std::isfinite(norm));
        printf("\"optimizer\":\"none\",\"outputs\":%llu,\"output_sq_sum\":%.15g,"
               "\"updates\":0,\"loss\":null", (unsigned long long)batch.y.size(), norm);
    }
    printf("}\n");
    BENCH_CHECK(fflush(stdout) == 0);
    tkm_runtime_free(rt);
    return EXIT_SUCCESS;
}
