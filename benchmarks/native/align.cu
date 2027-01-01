// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// One optimizer update per measured call. No core instrumentation.
#include "bench_utils.cuh"
#include "hf_vlm_common.h"
#include <algorithm>
#include <fstream>
#include <set>

using namespace bench;
using Tokens = std::vector<int32_t>;
using Adapter = std::vector<float>;

struct Example { std::string prompt, chosen, rejected; };

static std::vector<Example> read_pairs(const char *path) {
    std::ifstream file(path);
    BENCH_CHECK(file);
    std::vector<Example> rows;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto a = line.find('\t'), b = line.rfind('\t');
        BENCH_CHECK(a > 0 && b != std::string::npos && b > a + 1 && b + 1 < line.size()
                    && line.size() < 4096 && line.find('\t', a + 1) == b);
        rows.push_back({line.substr(0, a), line.substr(a+1, b-a-1), line.substr(b+1)});
    }
    BENCH_CHECK(file.eof() && !rows.empty());
    return rows;
}

static Adapter adapter(TkmRuntime *rt, int rank, bool clear = false) {
    std::set<float*> tensors;
    for (int i = 1; i < rt->graph.num_nodes; ++i) {
        auto &n = rt->nstate[i];
        for (int j = 0; j < n.lora_slices; ++j) {
            BENCH_CHECK(n.lora_r == rank && n.d_lora_A_master[j] && n.d_lora_B_master[j]);
            tensors.insert(n.d_lora_A_master[j]);
            tensors.insert(n.d_lora_B_master[j]);
        }
    }
    Adapter buffer;
    auto &sgd = rt->h_sgd;
    for (int i = 0; i < sgd.count; ++i) {
        if (!tensors.erase(sgd.master[i])) continue;
        auto p = buffer.size();
        BENCH_CHECK(sgd.size[i] > 0);
        buffer.resize(p + sgd.size[i]);
        read_device(buffer.data() + p, sgd.master[i], sgd.size[i]);
        if (clear) {
            BENCH_CHECK(cudaMemset(sgd.master[i], 0, sizeof(float) * sgd.size[i]) == cudaSuccess);
        }
    }
    fence();
    BENCH_CHECK(tensors.empty() && !buffer.empty());
    return buffer;
}

struct ExampleModel {
    HfModelConfig cfg{};
    HfVisionConfig vis{};
    TkmTokenizer *tok = nullptr;
    TkmRuntime *rt = nullptr;
    float *image = nullptr;
    int count = 0, n, rank, batch;
    std::string image_tag;
    bool synthetic;
    double image_ms = 0;

    void init(const std::string &model, const std::string &algo, const char *picture) {
        synthetic = algo == "synthetic";
        batch = synthetic ? 2 : 1;
        n = synthetic ? 16 : picture ? 192 : algo == "qlora" ? 64 : algo == "grpo" ? 128 : 96;
        rank = algo == "qlora" ? 16 : 8;
        if (synthetic) {
            BENCH_CHECK(!picture);
            rt = tkm_load_file(model.c_str(), batch);
            BENCH_CHECK(rt && tkm_runtime_input_elements(rt) == size_t(batch * n));
            return;
        }
        const char *source = model.c_str();
        bool gguf = hf_is_gguf_path(source);
        auto config = model + "/config.json";
        if (gguf) {
            BENCH_CHECK(hf_parse_gguf_config(source, &cfg));
        } else {
            BENCH_CHECK(hf_parse_config_json(config.c_str(), &cfg));
            hf_inspect_safetensors_dir(source, &cfg);
        }
        hf_apply_quant_flags(&cfg, "w4a16", algo == "qlora" ? "fp16" : "w8a16", "int8", 0);
        cfg.lora_r = rank;
        cfg.lora_alpha = float(2 * rank);
        tok = hf_load_tokenizer_auto(source);
        BENCH_CHECK(tok);
        hf_register_stop_tokens(tok, &cfg);
        if (picture) {
            BENCH_CHECK(!gguf && (algo == "sft" || algo == "dpo"));
            BENCH_CHECK(hf_parse_vision_config(config.c_str(), &cfg, &vis) && !vis.is_qwen2vl);
            TkmImage img{};
            BENCH_CHECK(tkm_image_load_file(picture, &img));
            auto vrt = hf_compile_and_load_vision_runtime(source, &vis, nullptr);
            BENCH_CHECK(vrt);
            int h = 0, w = 0;
            fence();
            auto start = Clock::now();
            BENCH_CHECK(hf_vlm_encode_image(vrt, &vis, &img, 0, &image, &count, &h, &w));
            fence();
            image_ms = elapsed_ms(start);
            BENCH_CHECK(count == 64 && image && image_ms > 0);
            char tag[8192] = {};
            BENCH_CHECK(hf_vlm_format_image_tag(&vis, h, w, tag, sizeof(tag)));
            image_tag = tag;
            tkm_runtime_free(vrt);
            tkm_image_free(&img);
        }
        char *raw = hf_synthesize_tkm_dsl(&cfg, n);
        BENCH_CHECK(raw);
        std::string dsl = raw;
        free(raw);
        dsl.insert(dsl.find("flow:"), "optimizer: adamw(beta1=0.9, beta2=0.999, wd=0.0, grad_clip=1.0, loss_scale=1.0)\n");
        dsl += "\n  loss: SoftmaxCE(chunk=64)\n";
        rt = tkm_load_string(dsl.c_str(), 1);
        BENCH_CHECK(rt && tkm_runtime_input_elements(rt) == size_t(n));
        HfWeightMap map = gguf ? hf_build_gguf_weight_map(&cfg) : hf_build_weight_map(&cfg);
        BENCH_CHECK(gguf ? tkm_load_gguf(rt, source, map.entries, map.count)
                         : tkm_load_safetensors(rt, source, map.entries, map.count));
        hf_free_weight_map(&map);
    }

    Tokens encode(const std::string &s) {
        auto size = tkm_tokenizer_encode(tok, s.c_str(), 0, 1, nullptr, 0);
        BENCH_CHECK(size > 0 && size <= size_t(n));
        Tokens ids(size);
        BENCH_CHECK(tkm_tokenizer_encode(tok, s.c_str(), 0, 1, ids.data(), size) == size);
        for (int i : ids) BENCH_CHECK(i >= 0 && i < cfg.vocab_size);
        return ids;
    }

    Tokens prefix(const std::string &query, bool rollout) {
        char text[16384] = {};
        std::string prompt = image_tag + query;
        size_t len = tkm_chat_format_turn(tok, tkm_tokenizer_detect_chat_template(tok), nullptr,
                                         prompt.c_str(), 1, text, sizeof(text));
        BENCH_CHECK(len > 0 && len < sizeof(text));
        std::string turn = text;
        if (!strcmp(cfg.model_type, "qwen3")) turn += "<think>\n\n</think>\n\n";
        if (rollout) turn += "<answer>";
        auto ids = encode(turn);
        if (image) BENCH_CHECK(std::count(ids.begin(), ids.end(), vis.image_token_id) == count);
        return ids;
    }

    int sequence(const Tokens &prefix, const std::string &response, Tokens &x, Tokens &y) {
        auto suffix = encode(response);
        BENCH_CHECK(prefix.size() + suffix.size() <= size_t(n));
        std::copy(prefix.begin(), prefix.end(), x.begin());
        std::copy(suffix.begin(), suffix.end(), x.begin() + prefix.size());
        std::copy(suffix.begin(), suffix.end(), y.begin() + prefix.size() - 1);
        return int(suffix.size());
    }

    ~ExampleModel() {
        free(image);
        if (rt) tkm_runtime_free(rt);
        if (tok) tkm_tokenizer_free(tok);
    }
};

struct Rollouts {
    TkmTokenizer *tok;
    int eos, vocab, tokens = 0;
    std::vector<int> lengths;
    std::vector<int> stops;
    Clock::time_point begin;
    double ms = 0;
};

static float reward(void *ctx, const int32_t *, int, const int32_t *ids, int n, int index) {
    auto &r = *static_cast<Rollouts*>(ctx);
    BENCH_CHECK(index == int(r.lengths.size()) && n > 0 && n <= 24);
    for (int i = 0; i < n; ++i) BENCH_CHECK(ids[i] >= 0 && ids[i] < r.vocab);
    bool eos = ids[n-1] == r.eos;
    BENCH_CHECK((n == 24 || eos) && !(n == 1 && ids[0] == 0));
    r.lengths.push_back(n);
    r.stops.push_back(int(eos));
    r.tokens += n;
    char text[4096] = {};
    size_t size = tkm_tokenizer_decode(r.tok, ids, n, 1, text, sizeof(text));
    BENCH_CHECK(size < sizeof(text));
    float value = 0.25f + (eos ? 0.25f : 0.0f);
    if (strstr(text, "<answer>") && strstr(text, "</answer>")) value += 0.5f;
    if (strstr(text, "15")) value += 1.0f;
    if (index == 3) r.ms = elapsed_ms(r.begin);
    return value;
}

struct Observation {
    double prepare_ms = 0, call_ms = 0, rollout_ms = 0;
    int tokens = 0, labels = 0;
    float objective = 0, metric = 0;
    std::vector<int> lengths, stops;

    void print() const {
        printf("{\"prepare_ms\":%.12g,\"call_ms\":%.12g,\"rollout_ms\":%.12g,"
               "\"objective\":%.9g,\"metric\":%.9g,\"tokens\":%d,\"labels\":%d,\"rollouts\":[",
               prepare_ms, call_ms, rollout_ms, objective, metric, tokens, labels);
        for (size_t i = 0; i < lengths.size(); ++i)
            printf("%s[%d,%d]", i ? "," : "", lengths[i], stops[i]);
        printf("]}");
    }
};

static Observation update(ExampleModel &m, const std::string &algo, const Example &row, int i) {
    auto setup = Clock::now();
    Observation obs;
    bool grpo = algo == "grpo", pref = algo == "dpo" || algo == "simpo";
    int n = m.batch * m.n;
    Tokens x(n), y(n, -1), other(n), rejected(n, -1), prefix;
    if (m.synthetic) {
        for (int j = 0; j < n; ++j) {
            x[j] = (i + j) % 256;
            y[j] = (x[j] + 1) % 256;
        }
        obs.labels = n;
    } else {
        prefix = m.prefix(row.prompt, grpo);
        if (grpo) {
            BENCH_CHECK(prefix.size() + 24 <= size_t(m.n));
        } else {
            obs.labels = m.sequence(prefix, row.chosen, x, y);
            if (pref) {
                obs.labels += m.sequence(prefix, row.rejected, other, rejected);
                BENCH_CHECK(y != rejected);
            }
        }
    }
    TkmGrpoCfg g = tkm_grpo_cfg_default();
    g.group_size = 4;
    g.max_new_tokens = 24;
    g.ppo_epochs = 1;
    g.rollout_sample.seed = 42;
    if (grpo) {
        g.eos_token_id = tkm_tokenizer_token_to_id(m.tok, "<|im_end|>");
        if (g.eos_token_id < 0) g.eos_token_id = tkm_tokenizer_eos_id(m.tok);
    }
    Rollouts r{m.tok, g.eos_token_id, m.cfg.vocab_size};
    TkmDpoCfg d = tkm_dpo_cfg_default();
    d.reference_free = algo == "simpo";
    d.beta = d.reference_free ? 2.f : 0.1f;
    d.simpo_gamma = 0.5f;
    obs.prepare_ms = elapsed_ms(setup);
    auto start = Clock::now();
    auto rt = m.rt;
    constexpr float lr = 0.0002f;
    if (grpo) {
        r.begin = start;
        obs.objective = tkm_runtime_step_grpo_tokens(rt, prefix.data(), int(prefix.size()), &g,
                                                    reward, &r, lr, &obs.metric);
        BENCH_CHECK(rt->kv.enabled && rt->kv.kv_quant == TKM_KV_INT8 && r.lengths.size() == 4);
        obs.rollout_ms = r.ms;
        obs.labels = r.tokens;
        obs.lengths = r.lengths;
        obs.stops = r.stops;
    } else if (pref) {
        obs.objective = m.image
            ? tkm_runtime_step_dpo_multimodal_tokens(rt, x.data(), y.data(), other.data(), rejected.data(),
                                                     m.vis.image_token_id, m.image, m.count, &d, lr, &obs.metric)
            : tkm_runtime_step_dpo_tokens(rt, x.data(), y.data(), other.data(), rejected.data(),
                                          &d, lr, &obs.metric);
    } else {
        obs.objective = m.image
            ? tkm_runtime_step_multimodal_tokens(rt, x.data(), y.data(), m.vis.image_token_id,
                                                 m.image, m.count, lr)
            : tkm_runtime_step_tokens(rt, x.data(), y.data(), lr);
    }
    fence();
    obs.call_ms = elapsed_ms(start);
    obs.tokens = obs.labels + int(prefix.size()) * (grpo ? 4 : pref ? 2 : 1);
    BENCH_CHECK(std::isfinite(obs.objective) && std::isfinite(obs.metric) && obs.labels > 0);
    return obs;
}

static TkmOptState optimizer(TkmRuntime *rt) {
    TkmOptState state{};
    read_device(&state, rt->d_opt_state, 1);
    BENCH_CHECK(!state.found_inf && std::isfinite(state.grad_sq_sum));
    return state;
}

// MODEL ALGO STEPS TSV [IMAGE]. Synthetic explicitly takes the small bundled DSL.
int main(int argc, char **argv) {
    BENCH_CHECK(argc == 5 || argc == 6);
    const std::string algo = argv[2];
    BENCH_CHECK(algo == "synthetic" || algo == "qlora" || algo == "sft"
                || algo == "dpo" || algo == "simpo" || algo == "grpo");
    const int steps = number(argv[3], 2, 256);
    srand(42);
    ExampleModel m;
    fence();
    auto start = Clock::now();
    std::vector<Example> rows;
    if (algo == "synthetic") {
        BENCH_CHECK(!strcmp(argv[4], "-"));
        rows.resize(1);
    } else {
        rows = read_pairs(argv[4]);
    }
    m.init(argv[1], algo, argc == 6 ? argv[5] : nullptr);
    auto rt = m.rt;
    int w4 = 0, w8 = 0;
    for (int i = 1; i < rt->graph.num_nodes; ++i) {
        w4 += rt->nstate[i].d_W_q4 != nullptr;
        w8 += rt->nstate[i].d_W_q8 != nullptr;
    }
    BENCH_CHECK(w4 > 0 && rt->training_enabled);
    fence();
    const double init_ms = elapsed_ms(start);
    auto warm = update(m, algo, rows.front(), 0);
    auto before = optimizer(rt);
    BENCH_CHECK(before.step == 1);
    auto initial = adapter(rt, m.rank);
    std::vector<Observation> timed;
    timed.reserve(steps);
    fence();
    start = Clock::now();
    for (int i = 1; i <= steps; ++i)
        timed.push_back(update(m, algo, rows[size_t(i) % rows.size()], i));
    fence();
    const double pipeline = elapsed_ms(start);
    auto after = optimizer(rt);
    BENCH_CHECK(after.step == before.step + steps);
    HfWeightMap map{};
    if (!m.synthetic) map = hf_build_weight_map(&m.cfg);
    start = Clock::now();
    const char *path = "adapter_model.safetensors";
    BENCH_CHECK(tkm_save_lora_safetensors(rt, path, map.entries, map.count));
    auto final = adapter(rt, m.rank, true);
    BENCH_CHECK(initial.size() == final.size());
    double delta = 0;
    for (size_t j = 0; j < final.size(); ++j)
        delta += std::abs(double(initial[j]) - final[j]);
    BENCH_CHECK(delta > 0 && std::isfinite(delta));
    BENCH_CHECK(tkm_load_lora_safetensors(rt, path, map.entries, map.count));
    fence();
    BENCH_CHECK(adapter(rt, m.rank) == final);
    if (!m.synthetic) hf_free_weight_map(&map);
    printf("TKM_WORK {\"schema\":1,\"algo\":\"%s\",\"steps\":%d,\"updates\":%d,"
           "\"batch\":%d,\"seq\":%d,\"rank\":%d,\"sm\":%d,\"w4\":%d,\"w8\":%d,"
           "\"examples\":%d,\"params\":%llu,\"delta_l1\":%.12g,\"reloaded\":true,"
           "\"init_ms\":%.12g,\"image_ms\":%.12g,\"image_tokens\":%d,\"pipeline_ms\":%.12g,"
           "\"checkpoint_check_ms\":%.12g,\"warmup\":",
           algo.c_str(), steps, int(after.step - before.step), m.batch, m.n, m.rank, rt->sm_arch, w4, w8,
           int(rows.size()), (unsigned long long)final.size(), delta, init_ms, m.image_ms, m.count, pipeline,
           elapsed_ms(start));
    warm.print();
    printf(",\"measured\":[");
    for (int i = 0; i < steps; ++i) {
        if (i) printf(",");
        timed[i].print();
    }
    printf("]}\n");
    return fflush(stdout) ? 1 : 0;
}
