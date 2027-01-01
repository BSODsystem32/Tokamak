// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Synchronous public API timing with fixed histories and nonzero token IDs.
#include "bench_utils.cuh"
#include <algorithm>
using namespace bench;

static TkmRuntime *model(int batch, int capacity, int pages, bool share, TkmKvQuantType kv) {
    auto rt = tkm_load_string_inference(
        "input: tokens 1x256\nflow:\n  e: Embedding(64,64)\n"
        "  a: { q: FC(64), k: FC(64), v: FC(64) } -> GQA(q=1, kv=1, d=64, causal=true)\n", 1);
    BENCH_CHECK(rt);
    TkmPagedKvCfg c = tkm_paged_kv_cfg_default();
    c.max_sequences = batch;
    c.num_blocks = pages;
    c.max_seq_len = capacity;
    c.enable_prefix_caching = share;
    c.kv_quant = kv;
    BENCH_CHECK(tkm_runtime_enable_paged_kv(rt, &c));
    return rt;
}

static void capacity_check() {
    auto rt = model(5, 16, 4, false, TKM_KV_FP16);
    int ids[5];
    int32_t tokens[5] = {5, 6, 7, 8, 9};
    float out[320];
    for (int &id : ids) BENCH_CHECK((id = tkm_runtime_paged_alloc_seq(rt)) >= 0);
    BENCH_CHECK(tkm_runtime_paged_alloc_seq(rt) < 0);
    BENCH_CHECK(!tkm_runtime_paged_decode_batch(rt, ids, tokens, 4, out, 255));
    for (int i = 0; i < 16; ++i)
        BENCH_CHECK(tkm_runtime_paged_decode_batch(rt, ids, tokens, 4, out, 256));
    BENCH_CHECK(!tkm_runtime_paged_decode_batch(rt, ids, tokens, 4, out, 256));
    BENCH_CHECK(!tkm_runtime_paged_decode_batch(rt, ids+4, tokens, 1, out, 64));
    for (int i = 0; i < 5; ++i)
        BENCH_CHECK(tkm_runtime_paged_seq_len(rt, ids[i]) == (i == 4 ? 0 : 16));
    tkm_runtime_paged_free_seq(rt, ids[0]);
    BENCH_CHECK(tkm_runtime_paged_decode_batch(rt, ids+4, tokens, 1, out, 64));
    fence();
    tkm_runtime_free(rt);
}

int main(int argc, char **argv) {
    BENCH_CHECK(argc == 9);
    int b = number(argv[1], 1, 8), cap = number(argv[2], 16, 65536);
    int history = number(argv[3], 0, 4096), steps = number(argv[4], 1, 1024);
    int pages = number(argv[5], 4, 4096), share = number(argv[6], 0, 1);
    int compressed = number(argv[7], 0, 1), sample = number(argv[8], 0, 1);
    constexpr int warm = 4;
    BENCH_CHECK((b == 1 || b == 4 || b == 8) && history + warm + steps <= cap);
    srand(42);
    capacity_check();
    auto rt = model(b, cap, pages, share, compressed ? TKM_KV_INT8 : TKM_KV_FP16);
    TkmSampleCfg greedy[8];
    int ids[8];
    int32_t x[8];
    for (int j = 0; j < b; ++j) {
        greedy[j] = tkm_sample_cfg_default();
        greedy[j].temperature = 0;
        greedy[j].repetition_penalty = 1;
        greedy[j].seed = 5;
        x[j] = j + 2;
    }
    std::vector<int32_t> prompt(history);
    for (int i = 0; i < history; i++) prompt[i] = 1 + i % 60;
    int count = steps + warm;
    std::vector<float> logits(count * b * 64);
    std::vector<int32_t> chosen(count * b);
    double ms = 0;
    TkmPagedKvStats stats{};
    for (int pass = 0; pass < 2; ++pass) {
        bool sample_pass = pass == 0 ? sample != 0 : sample == 0;
        tkm_runtime_paged_reset_all(rt);
        for (int j = 0; j < b; ++j) {
            ids[j] = tkm_runtime_paged_alloc_seq(rt);
            BENCH_CHECK(ids[j] >= 0);
            int cached = 0;
            if (history)
                BENCH_CHECK(tkm_runtime_paged_prefill_seq(rt, ids[j], prompt.data(), history, &cached, nullptr, 0));
            BENCH_CHECK(cached >= 0 && cached <= history && (!cached || share));
        }
        auto step = [&](int i) {
            if (sample_pass) {
                BENCH_CHECK(tkm_runtime_paged_sample_batch(rt, ids, x, greedy, nullptr, b, &chosen[i*b]));
            } else {
                BENCH_CHECK(tkm_runtime_paged_decode_batch(rt, ids, x, b, &logits[i*b*64], b*64));
            }
        };
        for (int i = 0; i < warm; ++i) step(i);
        fence();
        auto start = Clock::now();
        for (int i = warm; i < count; ++i) step(i);
        fence();
        if (pass == 0) {
            ms = elapsed_ms(start);
            BENCH_CHECK(tkm_runtime_paged_get_stats(rt, &stats) && stats.active_sequences == b);
        }
        for (int j = 0; j < b; ++j)
            BENCH_CHECK(tkm_runtime_paged_seq_len(rt, ids[j]) == history + count);
    }
    double norm = 0;
    for (float v : logits) {
        BENCH_CHECK(std::isfinite(v));
        norm += double(v) * v;
    }
    for (int i = 0; i < count * b; ++i) {
        auto row = logits.data() + i * 64;
        BENCH_CHECK(chosen[i] >= 0 && chosen[i] < 64 &&
                    row[chosen[i]] == *std::max_element(row, row + 64));
    }
    BENCH_CHECK(norm > 0 && ms > 0);
    printf("TKM_WORK {\"schema\":1,\"sm\":%d,\"batch\":%d,\"cap\":%d,\"history\":%d,"
           "\"steps\":%d,\"warmup\":%d,\"pages\":%d,\"prefix\":%d,\"int8\":%d,\"sample\":%d,"
           "\"tokens\":%d,\"cached\":%llu,\"cow\":%llu,\"used\":%d,\"free\":%d,"
           "\"norm\":%.12g,\"ms\":%.12g,\"greedy_checked\":%d,\"boundary_checked\":true}\n",
           rt->sm_arch, b, cap, history, steps, warm, pages, share, compressed, sample,
           steps * b, (unsigned long long)stats.prefix_cache_hits, (unsigned long long)stats.cow_copies,
           stats.num_blocks_used, stats.num_blocks_free, norm, ms, count * b);
    tkm_runtime_free(rt);
    return fflush(stdout) ? 1 : 0;
}
