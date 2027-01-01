// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// No terminal output or CPU text rendering in token timing windows.
#include "bench_utils.cuh"
#include "hf_common.h"
#include "tkm_grammar.h"
#include <algorithm>

using namespace bench;
using Tokens = std::vector<int32_t>;

struct Model {
    HfModelConfig cfg{};
    TkmRuntime *rt = nullptr;
    TkmTokenizer *tok = nullptr;
    int vocab = 0, weights[5] = {};

    void load(const char *source, const std::string &quant, const std::string &kv, bool synthetic, bool full = false) {
        if (synthetic) {
            rt = tkm_load_file_inference(source, 1);
            BENCH_CHECK(rt);
            cfg.kv_quant_mode = kv == "int4" ? TKM_KV_INT4 : kv == "int8" ? TKM_KV_INT8 : TKM_KV_FP16;
            if (!full) BENCH_CHECK(tkm_runtime_enable_kv_cache_ex(rt, 2048, cfg.kv_quant_mode));
        } else {
            if (hf_is_gguf_path(source)) {
                BENCH_CHECK(hf_parse_gguf_config(source, &cfg));
            } else {
                std::string path = std::string(source) + "/config.json";
                BENCH_CHECK(hf_parse_config_json(path.c_str(), &cfg));
                hf_inspect_safetensors_dir(source, &cfg);
            }
            hf_apply_quant_flags(&cfg, quant.c_str(), "fp16", kv.c_str(), 0);
            tok = hf_load_tokenizer_auto(source);
            BENCH_CHECK(tok);
            hf_register_stop_tokens(tok, &cfg);
            rt = hf_compile_and_load_runtime(source, &cfg, 64, 2048, nullptr, nullptr);
            BENCH_CHECK(rt);
        }
        if (full) {
            BENCH_CHECK(!rt->kv.enabled && tkm_runtime_input_elements(rt) == 128);
            size_t outputs = tkm_runtime_output_elements(rt);
            BENCH_CHECK(outputs > 0 && outputs % 128 == 0 && outputs / 128 <= 1000000);
            vocab = int(outputs / 128);
        } else {
            BENCH_CHECK(rt->kv.enabled && rt->kv.kv_quant == cfg.kv_quant_mode);
            vocab = rt->graph.nodes[rt->kv.logits_nid].C;
        }
        BENCH_CHECK(vocab > 256 && (!tok || vocab == cfg.vocab_size));
        for (int i = 1; i < rt->graph.num_nodes; ++i) {
            const auto &state = rt->nstate[i];
            if (rt->graph.nodes[i].dead) continue;
            if (state.d_W_q4) ++weights[1];
            else if (state.d_W_q8) ++weights[2];
            else if (state.d_W_fp8) {
                BENCH_CHECK(state.quant_type == 3 || state.quant_type == 4);
                ++weights[state.quant_type];
            } else if (state.d_W_h) ++weights[0];
        }
        if (full) return;
        TkmSampleCfg opts = tkm_sample_cfg_default();
        opts.temperature = 0;
        opts.repetition_penalty = 1;
        opts.seed = 17;
        BENCH_CHECK(tkm_runtime_set_sample_cfg(rt, &opts));
    }

    bool eos(int token) const { return tok && hf_is_stop_token(&cfg, token); }

    int decode(int token) {
        int32_t next = -1;
        BENCH_CHECK(tkm_runtime_decode_sample_token(rt, &token, &next));
        BENCH_CHECK(0 <= next && next < vocab);
        return next;
    }

    ~Model() {
        if (rt) tkm_runtime_free(rt);
        if (tok) tkm_tokenizer_free(tok);
    }
};

static Tokens encode(TkmTokenizer *tok, const char *text, bool special) {
    size_t n = tkm_tokenizer_encode(tok, text, 0, special, nullptr, 0);
    BENCH_CHECK(n > 0 && n < 2048);
    Tokens result(n);
    BENCH_CHECK(tkm_tokenizer_encode(tok, text, 0, special, result.data(), n) == n);
    return result;
}

static void ids(const char *key, const Tokens &t) {
    printf(",\"%s\":[", key);
    for (size_t i = 0; i < t.size(); ++i) printf("%s%d", i ? "," : "", t[i]);
    printf("]");
}

// Fixed continuation loss uses full logits. Exclude it from the sampling timer.
static double nll(Model &m, const Tokens &ids) {
    const bool full = !m.rt->kv.enabled;
    BENCH_CHECK(ids.size() >= 48);
    std::vector<float> all;
    if (full) {
        BENCH_CHECK(ids.size() == 128);
        all.resize(128 * m.vocab);
        BENCH_CHECK(tkm_runtime_forward_tokens(m.rt, ids.data(), all.data(), all.size()) == all.size());
    } else tkm_runtime_reset_kv_cache(m.rt);
    std::vector<float> logits(m.vocab);
    double sum = 0;
    for (int i = 32; i < 48; ++i) {
        if (full) {
            std::copy_n(all.data() + (i - 1) * m.vocab, m.vocab, logits.data());
        } else {
            size_t n = i == 32 ? tkm_runtime_prefill_tokens(m.rt, ids.data(), i, logits.data(), logits.size())
                               : tkm_runtime_decode_step_token(m.rt, &ids[i-1], logits.data(), logits.size());
            BENCH_CHECK(n == logits.size());
        }
        BENCH_CHECK(ids[i] >= 0 && ids[i] < m.vocab);
        const double peak = *std::max_element(logits.begin(), logits.end());
        double norm = 0;
        for (float x : logits) {
            BENCH_CHECK(std::isfinite(x));
            norm += std::exp(x - peak);
        }
        sum += (peak - logits[ids[i]]) + std::log(norm);
    }
    return sum / 16;
}

static void same_vocab(Model &a, Model &b) {
    int size = tkm_tokenizer_vocab_size(a.tok);
    BENCH_CHECK(a.vocab == b.vocab && size == tkm_tokenizer_vocab_size(b.tok));
    for (int i = 0; i < size; ++i) {
        size_t na = 0, nb = 0;
        auto x = tkm_tokenizer_token_bytes(a.tok, i, &na);
        auto y = tkm_tokenizer_token_bytes(b.tok, i, &nb);
        BENCH_CHECK(na == nb && (!na || (x && y && !memcmp(x, y, na))));
    }
}

static void forward(Model &m, const Tokens &x, int n) {
    const size_t count = tkm_runtime_output_elements(m.rt);
    BENCH_CHECK(x.size() == 128 && count == x.size() * m.vocab);
    std::vector<float> logits(count);
    for (int i = 0; i < 2; ++i)
        BENCH_CHECK(tkm_runtime_forward_tokens(m.rt, x.data(), logits.data(), count) == count);
    fence();
    auto t = Clock::now();
    for (int i = 0; i < n; ++i)
        BENCH_CHECK(tkm_runtime_forward_tokens(m.rt, x.data(), logits.data(), count) == count);
    fence();
    double ms = elapsed_ms(t), norm = 0;
    for (float v : logits) {
        BENCH_CHECK(std::isfinite(v));
        norm += double(v) * v;
    }
    BENCH_CHECK(norm > 0 && ms > 0);
    printf(",\"forward_ms\":%.12g,\"iterations\":%d,\"outputs\":%llu,\"logit_sq_sum\":%.12g",
           ms, n, (unsigned long long)count, norm);
}

static void generate(Model &m, Model &draft, const Tokens &prompt, const std::string &kind, int limit) {
    const bool fixed = kind == "fixed";
    const bool grammar = kind == "json";
    const bool lookup = kind == "ngram";
    TkmGrammar *gram = grammar ? tkm_grammar_json_object(m.tok) : nullptr;
    BENCH_CHECK(!grammar || gram);
    std::vector<uint32_t> mask((m.vocab + 31) / 32);
    auto apply = [&]() {
        if (gram) {
            BENCH_CHECK(tkm_grammar_compute_bitmask(gram, mask.data(), m.vocab));
            BENCH_CHECK(tkm_runtime_set_vocab_bitmask(m.rt, mask.data(), m.vocab));
        }
    };
    Tokens history = prompt, output;
    history.reserve(prompt.size() + limit);
    output.reserve(limit);
    int32_t next = -1, dummy = -1;
    int proposed = 0, verified = 0, spec_calls = 0, decisions = 0;
    bool stopped = false;
    tkm_runtime_reset_kv_cache(m.rt);
    if (draft.rt) tkm_runtime_reset_kv_cache(draft.rt);
    fence();
    const auto start = Clock::now();
    apply();
    BENCH_CHECK(tkm_runtime_prefill_sample_tokens(m.rt, prompt.data(), int(prompt.size()), &next));
    const double target_ms = elapsed_ms(start);
    if (draft.rt)
        BENCH_CHECK(tkm_runtime_prefill_sample_tokens(draft.rt, prompt.data(), int(prompt.size()), &dummy));
    const auto boundary = Clock::now();
    auto add = [&](int32_t token) {
        BENCH_CHECK(token >= 0 && token < m.vocab);
        ++decisions;
        if (!fixed && m.eos(token)) {
            stopped = true;
            return;
        }
        if (gram) {
            BENCH_CHECK((mask[token / 32] >> (token % 32)) & 1u);
            BENCH_CHECK(tkm_grammar_accept_token(gram, token));
            if (tkm_grammar_is_complete(gram)) stopped = true;
        }
        output.push_back(token);
        history.push_back(token);
    };
    add(next);
    while (!stopped && decisions < limit) {
        apply();
        int room = std::min(4, limit - decisions - 1);
        int32_t verify[5] = {output.back()}, emitted[5] = {};
        int k = 0;
        if (room > 0 && draft.rt) {
            for (; k < room; ++k) verify[k + 1] = draft.decode(verify[k]);
        } else if (room > 0 && lookup) {
            k = tkm_speculative_ngram_propose(history.data(), int(history.size()), 2, 5, room, verify + 1);
            BENCH_CHECK(0 <= k && k <= room);
        }
        if (k) {
            int count = 0;
            BENCH_CHECK(tkm_runtime_verify_speculative_tokens(m.rt, verify, k, emitted, &count));
            BENCH_CHECK(count > 0 && count <= k + 1);
            proposed += k;
            ++spec_calls;
            verified += count - 1;
            for (int i = 0; i < count && !stopped; ++i) add(emitted[i]);
            if (draft.rt && !stopped) {
                int pos = tkm_runtime_get_kv_cache_pos(m.rt);
                if (count > k) draft.decode(verify[k]);
                else BENCH_CHECK(tkm_runtime_set_kv_cache_pos(draft.rt, pos));
                BENCH_CHECK(tkm_runtime_get_kv_cache_pos(draft.rt) == pos);
            }
        } else {
            // Fixed-length speed runs replay the same input tape across precisions.
            int input = fixed ? prompt[(decisions - 1) % prompt.size()] : output.back();
            add(m.decode(input));
        }
    }
    fence();
    const double decode_ms = elapsed_ms(boundary);
    const double pref_ms = std::chrono::duration<double, std::milli>(boundary - start).count();
    BENCH_CHECK(!output.empty() && (stopped || decisions == limit));
    BENCH_CHECK(!gram || tkm_grammar_is_complete(gram));
    if (gram) {
        std::vector<char> text(65536);
        size_t n = tkm_tokenizer_decode(m.tok, output.data(), output.size(), 1, text.data(), text.size());
        BENCH_CHECK(n > 0 && n < text.size());
        FILE *fp = fopen("generated.json", "wb");
        BENCH_CHECK(fp && fwrite(text.data(), 1, n, fp) == n && fclose(fp) == 0);
        tkm_grammar_free(gram);
        BENCH_CHECK(tkm_runtime_set_vocab_bitmask(m.rt, nullptr, 0));
    }
    printf(",\"prefill_ms\":%.12g,\"target_ms\":%.12g,\"decode_ms\":%.12g,"
           "\"decisions\":%d,\"stop\":\"%s\",\"spec_calls\":%d,\"proposed\":%d,\"accepted\":%d",
           pref_ms, target_ms, decode_ms, decisions, stopped ? (grammar ? "json" : "eos") : "limit",
           spec_calls, proposed, verified);
    printf(",\"spec_graph\":%s", spec_calls > 0 && m.rt->kv.spec_exec ? "true" : "false");
    ids("output", output);
}

// MODEL QUANT KV MODE STEPS [DRAFT]. A .tkm recipe uses seeded synthetic IDs.
int main(int argc, char **argv) {
    BENCH_CHECK(argc == 6 || argc == 7);
    const std::string file = argv[1], quant = argv[2], kv = argv[3], mode = argv[4];
    bool synthetic = file.size() > 4 && file.substr(file.size()-4) == ".tkm";
    BENCH_CHECK((mode == "draft") == (argc == 7));
    BENCH_CHECK(mode == "fixed" || (synthetic ? mode == "forward" :
                (mode == "natural" || mode == "json" || mode == "ngram" || mode == "draft")));
    const int steps = number(argv[5], 2, 512);
    srand(42);
    Model model, draft;
    size_t free_before, free_after, total;
    BENCH_CHECK(cudaMemGetInfo(&free_before, &total) == cudaSuccess);
    auto init = Clock::now();
    model.load(argv[1], quant, kv, synthetic, mode == "forward");
    if (mode == "draft") {
        draft.load(argv[6], "w4a16", "fp16", false);
        same_vocab(model, draft);
    }
    fence();
    const double init_ms = elapsed_ms(init);
    BENCH_CHECK(cudaMemGetInfo(&free_after, &total) == cudaSuccess);
    Tokens prompt, corpus;
    if (synthetic) {
        for (int i = 0; i < 128; ++i) prompt.push_back((31 * i + 7) % model.vocab);
        corpus = prompt;
    } else {
        const std::string line = "The quick brown fox jumps over the lazy dog. A short story about a river, a town and a bridge.\n";
        corpus = encode(model.tok, (line + line + line + line + line + line + line + line).c_str(), false);
        if (mode != "json") {
            BENCH_CHECK(corpus.size() >= 128);
            prompt.assign(corpus.begin(), corpus.begin() + 128);
        } else {
            const char *question = "Write one JSON object with a single key fruit and value apple.";
            prompt = encode(model.tok, question, false);
        }
    }
    BENCH_CHECK(!prompt.empty() && prompt.size() + steps <= 2048);
    const double loss = nll(model, corpus);
    if (model.rt->kv.enabled) tkm_runtime_reset_kv_cache(model.rt);
    fence();
    printf("TKM_WORK {\"schema\":1,\"init_ms\":%.12g,\"vocab\":%d,\"nll\":%.12g,"
           "\"sm\":%d,\"precision\":\"%s\",\"kv\":%d,\"weights\":[%d,%d,%d,%d,%d]",
           init_ms, model.vocab, loss, model.rt->sm_arch,
           model.rt->compute_dtype == TKM_DTYPE_BF16 ? "bf16" : "fp16",
           model.rt->kv.enabled ? int(model.rt->kv.kv_quant) : -1,
           model.weights[0], model.weights[1], model.weights[2], model.weights[3], model.weights[4]);
    printf(",\"free_before\":%llu,\"free_after\":%llu,\"graph\":%s",
           (unsigned long long)free_before, (unsigned long long)free_after,
           model.rt->kv.decode_captured ? "true" : "false");
    ids("prompt", prompt);
    ids("quality_ids", Tokens(corpus.begin(), corpus.begin() + 48));
    if (mode == "forward") forward(model, prompt, steps);
    else generate(model, draft, prompt, mode, steps);
    printf("}\n");
    return fflush(stdout) ? 1 : 0;
}
