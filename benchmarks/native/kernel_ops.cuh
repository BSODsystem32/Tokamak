// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
#pragma once

#include "intervals.cuh"
#include <sstream>

__global__ void k_sample_logits_f32(const float *__restrict__, float *__restrict__,
    const TkmSampleCfg *__restrict__, uint64_t *__restrict__, const int32_t *__restrict__,
    const int32_t *__restrict__, const uint32_t *__restrict__, const int32_t *__restrict__,
    int32_t *__restrict__, int, int, int);

namespace bench {

inline TkmRuntime *inference(const char *dsl) {
    srand(42);
    auto *r = tkm_audit_compile_dsl(dsl, 1, 1, 1, 0, 0);
    BENCH_CHECK(r && !r->training_enabled && !r->strict_ieee);
    return r;
}

inline void sample_logits(std::istringstream& spec) {
    int reps, warm, pattern, n, k, tenths;
    BENCH_CHECK(spec >> reps >> warm >> pattern >> n >> k >> tenths);
    constexpr int size = 131072;
    BENCH_CHECK((warm == 10 || warm == 30) && pattern >= 0 && pattern <= 5 &&
                n > 1 && n <= size && k >= 0 && k <= n && (tenths == 9 || tenths == 10));
    std::vector<float> logits(size);
    srand(5);
    // Preserve the archived CRT random stream, including the first full draw for pattern 3.
    if (pattern == 3) for (int j = 0; j < size; ++j) (void)rand();
    for (int j = 0; j < size; ++j) {
        switch (pattern) {
            case 0: logits[j] = float(rand()) / RAND_MAX; break;
            case 1: logits[j] = 0; break;
            case 2: logits[j] = j / 131071.f; break;
            case 3: logits[j] = float(rand()) / RAND_MAX * 16.f - 8.f; break;
            case 4: logits[j] = float(j % 7 - 3); break;
            default: logits[j] = j % 256 == 15 ? float(j % 13) : -50.f;
        }
    }
    if (!pattern) {
        logits[0] = 0;
        logits[1] = 1;
    }
    float *x = nullptr, *ws = nullptr;
    uint64_t *rng = nullptr;
    TkmSampleCfg *cfg = nullptr, c{};
    int32_t *token = nullptr;
    BENCH_CHECK(cudaMalloc(&x, size * sizeof(float)) == cudaSuccess);
    BENCH_CHECK(cudaMalloc(&ws, size * sizeof(float)) == cudaSuccess);
    BENCH_CHECK(cudaMalloc(&rng, sizeof(*rng)) == cudaSuccess);
    BENCH_CHECK(cudaMalloc(&token, sizeof(*token)) == cudaSuccess);
    BENCH_CHECK(cudaMalloc(&cfg, sizeof(c)) == cudaSuccess);
    c.temperature = 1;
    c.top_k = k;
    c.top_p = tenths / 10.f;
    c.repetition_penalty = 1;
    BENCH_CHECK(cudaMemcpy(x, logits.data(), size * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    BENCH_CHECK(cudaMemcpy(cfg, &c, sizeof(c), cudaMemcpyHostToDevice) == cudaSuccess);
    auto launch = [&] {
        k_sample_logits_f32<<<1, 256>>>(x, ws, cfg, rng, nullptr, nullptr, nullptr, nullptr,
                                        token, 1, n, 0);
    };
    printf("@bench {\"kind\":\"ready\",\"route\":\"sample\",\"vocab\":%d,\"pattern\":%d}\n", n, pattern);
    BENCH_CHECK(!fflush(stdout));
    int32_t reference = -1;
    while (next_tick()) {
        BENCH_CHECK(cudaMemset(rng, 0, sizeof(*rng)) == cudaSuccess);
        BENCH_CHECK(cudaMemset(token, 0xff, sizeof(*token)) == cudaSuccess);
        intervals(nullptr, launch, warm, reps, 1);
        BENCH_CHECK(cudaGetLastError() == cudaSuccess);
        int32_t id;
        uint64_t state;
        read_device(&id, token, 1);
        read_device(&state, rng, 1);
        BENCH_CHECK(id >= 0 && id < n && (reference == -1 || reference == id));
        BENCH_CHECK(state == (k == 1 ? 0 : (warm + reps * 9) * 0x9E3779B97F4A7C15ULL));
        if (k == 1) BENCH_CHECK(logits[id] == *std::max_element(logits.begin(), logits.begin() + n));
        reference = id;
    }
    BENCH_CHECK(reference >= 0);
    BENCH_CHECK(cudaFree(cfg) == cudaSuccess);
    BENCH_CHECK(cudaFree(token) == cudaSuccess);
    BENCH_CHECK(cudaFree(rng) == cudaSuccess);
    BENCH_CHECK(cudaFree(ws) == cudaSuccess);
    BENCH_CHECK(cudaFree(x) == cudaSuccess);
    printf("@bench {\"kind\":\"end\",\"route\":\"sample\",\"checked\":true,\"token\":%d}\n", reference);
}

inline void paged(std::istringstream& spec) {
    int reps, cap, limit, batch, sample, defaults;
    BENCH_CHECK(spec >> reps >> cap >> limit >> batch >> sample >> defaults);
    BENCH_CHECK(reps > 0 && reps <= 50 && batch > 0 && batch <= limit && limit <= 64 &&
                cap >= 5 + 5 * reps && cap <= 65536);
    auto *r = inference("input: tokens 1x256\nflow:\n  e: Embedding(64,64)\n"
                        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n");
    auto conf = tkm_paged_kv_cfg_default();
    conf.max_sequences = limit;
    conf.max_seq_len = cap;
    if (limit > 16) conf.num_blocks = 1024;
    if (!defaults) conf.enable_prefix_caching = 0;
    BENCH_CHECK(tkm_runtime_enable_paged_kv(r, &conf));
    int ids[64], tokens[64], next[64];
    TkmSampleCfg cfg[64];
    std::vector<float> logits(batch * 64);
    for (int i = 0; i < batch; ++i) {
        tokens[i] = i % 64;
        cfg[i] = tkm_sample_cfg_default();
        cfg[i].temperature = 0;
    }
    auto step = [&] {
        if (sample) BENCH_CHECK(tkm_runtime_paged_sample_batch(r, ids, tokens, cfg, nullptr, batch, next));
        else BENCH_CHECK(tkm_runtime_paged_decode_batch(r, ids, tokens, batch, logits.data(), batch * 64));
    };
    int steps = 5 + 5 * reps;
    printf("@bench {\"kind\":\"ready\",\"route\":\"paged\",\"limit\":%d,\"batch\":%d,"
           "\"capacity\":%d,\"steps\":%d,\"prefix\":%d,\"blocks\":%d}\n",
           limit, batch, cap, steps, conf.enable_prefix_caching, conf.num_blocks);
    BENCH_CHECK(!fflush(stdout));
    double reference = -1;
    while (next_tick()) {
        tkm_runtime_paged_reset_all(r);
        for (int i = 0; i < batch; ++i) {
            ids[i] = tkm_runtime_paged_alloc_seq(r);
            BENCH_CHECK(ids[i] >= 0 && !tkm_runtime_paged_seq_len(r, ids[i]));
            next[i] = -1;
        }
        fence();
        intervals(nullptr, step, 5, reps, 1, true);
        double sum = sample ? 0 : norm2(logits);
        for (int i = 0; i < batch; ++i) {
            BENCH_CHECK(tkm_runtime_paged_seq_len(r, ids[i]) == steps);
            if (sample) {
                BENCH_CHECK(next[i] >= 0 && next[i] < 64);
                sum += (i + 1) * next[i];
            }
        }
        BENCH_CHECK(reference == -1 || reference == sum);
        reference = sum;
    }
    BENCH_CHECK(reference >= 0);
    tkm_runtime_free(r);
    printf("@bench {\"kind\":\"end\",\"route\":\"paged\",\"checked\":true,\"checksum\":%.17g}\n",
           reference);
}

struct LocalShards {
    TkmRuntime *rt[5]{};
    const float *inputs[5]{};
    int widths[5]{};
    int count, rows, width = 0;
    bool concat, alias;
    std::vector<std::vector<float>> feeds;
    std::vector<float> expected, output;

    LocalShards(int count_, int rows_, bool concat_, bool mixed, int bf16, bool alias_, bool split)
        : count(count_), rows(rows_), concat(concat_), alias(alias_),
          feeds(count_, std::vector<float>(rows_ * 64)) {
        for (int s = 0; s < count; ++s) {
            int in = mixed && count == 2 && s == 1 ? 64 : 32;
            int out = mixed && concat && s % 2 ? 64 : 32;
            int bf = mixed ? s % 2 : bf16;
            widths[s] = out;
            width += out;
            char dsl[160];
            snprintf(dsl, sizeof(dsl), "dtype: %s\ninput: 1x%dx%d\nflow:\n  a: FC(%d, bias=false)\n",
                     bf ? "bf16" : "fp16", rows, in, out);
            rt[s] = alias && s ? rt[0] : inference(dsl);
            BENCH_CHECK(rt[s]->device_id == rt[0]->device_id &&
                        (rt[s]->compute_dtype == TKM_DTYPE_BF16) == !!bf);
            for (int j = 0; j < rows * 64; ++j) {
                feeds[s][j] = mixed ? .19f * cosf(j*.153f + s + rows) + s*.05f
                              : split ? .13f * sinf(.151f*j + .75f*s) + .12f*s
                              : .2f * sinf(.123f*j) + .09f;
            }
            inputs[s] = feeds[split ? s : 0].data();
        }
        expected.assign(rows * (concat ? width : 32), 0.f);
        output.assign(expected.size() + 2, -700.f);
        int col = 0;
        for (int s = 0; s < count; ++s) {
            int n = rows * widths[s];
            std::vector<float> piece(n);
            BENCH_CHECK(tkm_runtime_forward(rt[s], inputs[s], piece.data(), n) == n);
            for (int j = 0; j < n; ++j) {
                if (concat) expected[(j / widths[s]) * width + col + j % widths[s]] = piece[j];
                else expected[j] += piece[j];
            }
            col += widths[s];
        }
    }
    void invoke() {
        if (concat) {
            BENCH_CHECK(tkm_tp_gather_concat_f32(rt, count, inputs[0], output.data()+1,
                                                 rows, widths, width));
        } else {
            BENCH_CHECK(tkm_tp_allreduce_sum_f32(rt, count, inputs, output.data()+1, expected.size()));
        }
    }
    double check() const {
        BENCH_CHECK(output.front() == -700.f && output.back() == -700.f);
        BENCH_CHECK(std::equal(expected.begin(), expected.end(), output.begin() + 1));
        return norm2(expected);
    }
    ~LocalShards() {
        for (int s = 0; s < (alias ? 1 : count); ++s) tkm_runtime_free(rt[s]);
    }
};

inline void local_tp(std::istringstream& spec) {
    int reps, warm, count, rows, concat, mixed, bf16, alias, split;
    BENCH_CHECK(spec >> reps >> warm >> count >> rows >> concat >> mixed >> bf16 >> alias >> split);
    BENCH_CHECK(count > 0 && count <= 5 && rows > 0 && rows <= 8192);
    BENCH_CHECK(warm == 5 || (!warm && (reps == 3 || reps == 5)));
    BENCH_CHECK(!(concat && split) && !(alias && mixed));
    printf("@bench {\"kind\":\"ready\",\"route\":\"tp\",\"devices\":1,\"shards\":%d}\n", count);
    BENCH_CHECK(!fflush(stdout));
    double result = 0;
    if (warm) {
        LocalShards shards(count, rows, concat, mixed, bf16, alias, split);
        while (next_tick()) {
            std::fill(shards.output.begin() + 1, shards.output.end() - 1, -700.f);
            intervals(nullptr, [&] { shards.invoke(); }, warm, reps, 1, true);
            result = shards.check();
        }
    } else {
        // A first collective uses fresh shard buffers for every observation.
        // Standalone forwards and runtime creation stay outside that boundary.
        while (next_tick()) {
            double times[5];
            for (int j = 0; j < reps; ++j) {
                LocalShards shards(count, rows, concat, mixed, bf16, alias, split);
                fence();
                auto started = Clock::now();
                shards.invoke();
                fence();
                times[j] = elapsed_ms(started) * 1000;
                double check = shards.check();
                BENCH_CHECK(!result || check == result);
                result = check;
            }
            printf("@bench {\"kind\":\"tick\",\"clock\":\"first\",\"warmup\":0,"
                   "\"iterations\":%d,\"calls\":1,\"interval_us\":[", reps);
            for (int j = 0; j < reps; ++j) printf("%s%.17g", j ? "," : "", times[j]);
            printf("]}\n");
            BENCH_CHECK(!fflush(stdout));
        }
    }
    BENCH_CHECK(result > 0);
    printf("@bench {\"kind\":\"end\",\"route\":\"tp\",\"checked\":true,\"checksum\":%.17g}\n", result);
}
} // namespace bench
