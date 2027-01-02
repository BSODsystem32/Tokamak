// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Media timing windows include host-returning public API calls and final fences.
#include "bench_utils.cuh"
#include "hf_whisper_common.h"
#include "hf_vlm_common.h"
#include "hf_diffusion_common.h"
#include <algorithm>
#include <fstream>

using namespace bench;
using Tokens = std::vector<int32_t>;

static double finish(Clock::time_point start) {
    fence();
    double ms = elapsed_ms(start);
    BENCH_CHECK(ms > 0);
    return ms;
}

static void text_result(TkmTokenizer *tok, const Tokens &ids) {
    std::vector<char> text(65536);
    size_t n = tkm_tokenizer_decode(tok, ids.data(), ids.size(), 1, text.data(), text.size());
    BENCH_CHECK(n > 0 && n < text.size());
    std::ofstream file("text.txt", std::ios::binary);
    file.write(text.data(), n);
    file.close();
    BENCH_CHECK(file.good());
    printf(",\"output\":[");
    for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? "," : "", ids[i]);
    printf("]");
}

static void storage(TkmRuntime *rt, const std::string &quant) {
    int w4 = 0, w8 = 0;
    for (int i = 1; i < rt->graph.num_nodes; ++i) {
        w4 += rt->nstate[i].d_W_q4 != nullptr;
        w8 += rt->nstate[i].d_W_q8 != nullptr;
    }
    BENCH_CHECK((w4 > 0) == (quant == "w4a16") && (w8 > 0) == (quant == "w8a16"));
    BENCH_CHECK(rt->compute_dtype == TKM_DTYPE_FP16);
    printf(",\"w4\":%d,\"w8\":%d", w4, w8);
}

static void speech(const char *model, const char *path, const char *quant, bool gpu, int warm) {
    TkmAudio wav{};
    BENCH_CHECK(tkm_audio_load_wav_file(path, &wav));
    BENCH_CHECK(wav.channels == 1 && wav.sample_rate == 16000 && wav.num_samples > 0
                && wav.num_samples <= TKM_WHISPER_N_SAMPLES);
    TkmSampleCfg sample = tkm_sample_cfg_default();
    sample.temperature = 0;
    sample.repetition_penalty = 1;
    HfWhisperContext ctx{};
    fence();
    auto start = Clock::now();
    BENCH_CHECK(hf_whisper_init(model, quant, "fp16", 0, nullptr, &ctx));
    BENCH_CHECK(tkm_runtime_set_sample_cfg(ctx.dec_rt, &sample));
    double init_ms = finish(start);
    auto &c = ctx.cfg;
    const int frames = c.max_source_positions * 2;
    BENCH_CHECK(frames == 3000 && c.num_mel_bins > 0 && c.suppress_bitmask);
    int words = (c.vocab_size + 31) / 32;
    std::vector<uint32_t> mask(c.suppress_bitmask, c.suppress_bitmask + words);
    BENCH_CHECK(c.first_timestamp_token_id > 0);
    for (int token = c.first_timestamp_token_id; token < c.vocab_size; ++token)
        if (token != c.eos_token_id) hf_whisper_clear_suppress_bit(mask.data(), c.vocab_size, token);
    hf_whisper_clear_suppress_bit(mask.data(), c.vocab_size, c.no_timestamps_token_id);
    hf_whisper_clear_suppress_bit(mask.data(), c.vocab_size, c.decoder_start_token_id);
    int32_t prompt[] = {c.decoder_start_token_id, tkm_tokenizer_token_to_id(ctx.tok, "<|en|>"),
                        c.transcribe_token_id, c.no_timestamps_token_id};
    for (int id : prompt) BENCH_CHECK(id >= 0 && id < c.vocab_size);
    Tokens previous;
    for (int pass = 0; pass <= warm; ++pass) {
        fence();
        auto begin = Clock::now();
        float *mel = nullptr;
        if (gpu) {
            mel = static_cast<float*>(malloc(sizeof(float) * frames * c.num_mel_bins));
            BENCH_CHECK(mel && tkm_gpu_whisper_log_mel(wav.samples, wav.num_samples, c.num_mel_bins, frames, mel));
        } else {
            int actual = 0;
            BENCH_CHECK(tkm_audio_whisper_log_mel(&wav, c.num_mel_bins, frames, &mel, &actual));
            BENCH_CHECK(mel && actual == frames);
        }
        double mel_ms = finish(begin);
        auto enc = Clock::now();
        BENCH_CHECK(tkm_runtime_forward(ctx.enc_rt, mel, ctx.enc_hidden_buf, ctx.enc_hidden_elems)
                    == ctx.enc_hidden_elems);
        BENCH_CHECK(tkm_runtime_set_cross_context(ctx.dec_rt, ctx.enc_hidden_buf,
                                                  c.max_source_positions, c.d_model));
        double enc_ms = finish(enc);
        auto dec = Clock::now();
        tkm_runtime_reset_kv_cache(ctx.dec_rt);
        BENCH_CHECK(tkm_runtime_set_vocab_bitmask(ctx.dec_rt, mask.data(), c.vocab_size));
        int32_t token = -1;
        BENCH_CHECK(tkm_runtime_prefill_sample_tokens(ctx.dec_rt, prompt, 4, &token));
        Tokens ids;
        while (token != c.eos_token_id) {
            BENCH_CHECK(ids.size() < 128 && token >= 0 && token < c.eos_token_id);
            ids.push_back(token);
            BENCH_CHECK(tkm_runtime_decode_sample_token(ctx.dec_rt, &ids.back(), &token));
        }
        double dec_ms = finish(dec);
        double total_ms = elapsed_ms(begin);
        for (int i = 0; i < frames * c.num_mel_bins; ++i) BENCH_CHECK(std::isfinite(mel[i]));
        free(mel);
        for (size_t i = 0; i < ctx.enc_hidden_elems; ++i) BENCH_CHECK(std::isfinite(ctx.enc_hidden_buf[i]));
        BENCH_CHECK(!ids.empty() && (!pass || ids == previous));
        previous = ids;
        if (pass == warm) {
            printf("TKM_WORK {\"schema\":1,\"mode\":\"speech\",\"gpu_mel\":%d,\"frames\":%d,"
                   "\"samples\":%llu,\"bins\":%d,\"warmup\":%d,\"init_ms\":%.12g,\"mel_ms\":%.12g,"
                   "\"encoder_ms\":%.12g,\"decoder_ms\":%.12g,\"total_ms\":%.12g,"
                   "\"decisions\":%d,\"stop\":\"eos\"",
                   int(gpu), frames, (unsigned long long)wav.num_samples, c.num_mel_bins, warm,
                   init_ms, mel_ms, enc_ms, dec_ms, total_ms, int(ids.size()+1));
            storage(ctx.dec_rt, quant);
            text_result(ctx.tok, ids);
            printf("}\n");
        }
    }
    hf_whisper_free(&ctx);
    tkm_audio_free(&wav);
}

static void vision(const char *model, const char *path, const char *quant, bool split, int warm) {
    HfModelConfig cfg{};
    HfVisionConfig v{};
    std::string json = std::string(model) + "/config.json";
    TkmImage img{};
    BENCH_CHECK(tkm_image_load_file(path, &img));
    fence();
    auto start = Clock::now();
    BENCH_CHECK(hf_parse_config_json(json.c_str(), &cfg));
    hf_inspect_safetensors_dir(model, &cfg);
    hf_apply_quant_flags(&cfg, quant, "fp16", "fp16", 0);
    BENCH_CHECK(hf_parse_vision_config(json.c_str(), &cfg, &v) && !v.is_qwen2vl);
    auto tok = hf_load_tokenizer_auto(model);
    BENCH_CHECK(tok);
    hf_register_stop_tokens(tok, &cfg);
    auto vrt = hf_compile_and_load_vision_runtime(model, &v, nullptr);
    auto rt = hf_compile_and_load_runtime(model, &cfg, 64, 2048, nullptr, nullptr);
    BENCH_CHECK(vrt && rt);
    TkmSampleCfg sample = tkm_sample_cfg_default();
    sample.temperature = 0;
    sample.repetition_penalty = 1;
    BENCH_CHECK(tkm_runtime_set_sample_cfg(rt, &sample));
    double init_ms = finish(start);
    Tokens previous;
    for (int pass = 0; pass <= warm; ++pass) {
        tkm_runtime_reset_kv_cache(rt);
        int rows = 0, cols = 0, count = 0;
        float *embeds = nullptr;
        fence();
        auto begin = Clock::now();
        BENCH_CHECK(hf_vlm_encode_image(vrt, &v, &img, split, &embeds, &count, &rows, &cols));
        double vision_ms = finish(begin);
        BENCH_CHECK(embeds && v.image_seq_len == 64 && (split ? count > 64 : count == 64));
        char tag[32768] = {}, chat[65536] = {};
        BENCH_CHECK(hf_vlm_format_image_tag(&v, rows, cols, tag, sizeof(tag)));
        std::string query = std::string(tag) + "What is the dominant color in this image? Answer in one word.";
        size_t n = tkm_chat_format_turn(tok, tkm_tokenizer_detect_chat_template(tok), nullptr,
                                        query.c_str(), 1, chat, sizeof(chat));
        BENCH_CHECK(n && n < sizeof(chat));
        size_t length = tkm_tokenizer_encode(tok, chat, 0, 1, nullptr, 0);
        BENCH_CHECK(length > size_t(count) && length <= 2048 - 32);
        Tokens prompt(length);
        BENCH_CHECK(tkm_tokenizer_encode(tok, chat, 0, 1, prompt.data(), length) == length);
        BENCH_CHECK(std::count(prompt.begin(), prompt.end(), v.image_token_id) == count);
        int32_t token;
        auto pre = Clock::now();
        BENCH_CHECK(tkm_runtime_prefill_multimodal_sample(rt, prompt.data(), int(length),
                                                         v.image_token_id, embeds, count, &token));
        double pre_ms = finish(pre);
        auto dec = Clock::now();
        Tokens ids;
        while (!hf_is_stop_token(&cfg, token)) {
            BENCH_CHECK(token >= 0 && token < cfg.vocab_size && ids.size() < 32);
            ids.push_back(token);
            BENCH_CHECK(tkm_runtime_decode_sample_token(rt, &ids.back(), &token));
        }
        double dec_ms = finish(dec);
        double total_ms = elapsed_ms(begin);
        free(embeds);
        BENCH_CHECK(!ids.empty() && (pass == 0 || ids == previous));
        previous = ids;
        if (pass == warm) {
            printf("TKM_WORK {\"schema\":1,\"mode\":\"vision\",\"split\":%d,\"warmup\":%d,"
                   "\"image_tokens\":%d,\"prompt\":%d,\"decisions\":%d,\"stop\":\"eos\","
                   "\"init_ms\":%.12g,\"vision_ms\":%.12g,\"prefill_ms\":%.12g,"
                   "\"decode_ms\":%.12g,\"total_ms\":%.12g",
                   int(split), warm, count, int(length), int(ids.size()+1), init_ms, vision_ms,
                   pre_ms, dec_ms, total_ms);
            storage(rt, quant);
            text_result(tok, ids);
            printf("}\n");
        }
    }
    tkm_runtime_free(vrt);
    tkm_runtime_free(rt);
    tkm_tokenizer_free(tok);
    tkm_image_free(&img);
}

static void image_file(TkmImage &img, int width, int i) {
    BENCH_CHECK(img.pixels && img.width == width && img.height == width && img.channels == 3);
    size_t n = size_t(width) * width * 3;
    auto bounds = std::minmax_element(img.pixels, img.pixels + n);
    BENCH_CHECK(*bounds.first < *bounds.second);
    std::string path = "image-" + std::to_string(i) + ".png";
    BENCH_CHECK(tkm_image_save_png(path.c_str(), &img));
    TkmImage decoded{};
    BENCH_CHECK(tkm_image_load_file(path.c_str(), &decoded));
    BENCH_CHECK(decoded.width == width && decoded.height == width && decoded.channels == 3 &&
                decoded.pixels && !memcmp(decoded.pixels, img.pixels, n));
    tkm_image_free(&decoded);
}

static void stable(const char *model, const char *quant, int width, bool staged, int tile,
                   int batch, int warm) {
    HfDiffusionPipeline pipeline{};
    fence();
    auto start = Clock::now();
    BENCH_CHECK(hf_diffusion_pipeline_init_ex(&pipeline, model, width, width, quant, 128,
                                              nullptr, staged, tile > 0, tile));
    double init_ms = finish(start);
    BENCH_CHECK(!pipeline.cfg.is_dit && pipeline.img_w == width && pipeline.img_h == width
                && pipeline.low_vram == int(staged) && pipeline.tiled_vae == int(tile > 0)
                && pipeline.cfg.has_text_encoder && (pipeline.clip_bpe || pipeline.tok));
    BENCH_CHECK((pipeline.cfg.quant_mode == TKM_QUANT_W4A16) == !strcmp(quant, "w4a16"));
    if (tile) BENCH_CHECK(pipeline.vae_tile_lat * hf_diff_vae_scale(&pipeline) == tile && tile < width);
    for (int pass = 0; pass <= warm; ++pass) {
        std::vector<TkmImage> images(batch);
        fence();
        start = Clock::now();
        BENCH_CHECK(hf_diffusion_generate_images_ex(&pipeline,
            "A coastal lighthouse on a cliff at dawn, calm sea, watercolour", "",
            width, width, 20, 7.5f, TKM_SCHED_DPMSOLVER_2M, 7777, nullptr, nullptr, 1.f,
            batch, images.data()));
        double ms = finish(start);
        if (pass == warm) {
            auto save = Clock::now();
            for (int i = 0; i < batch; ++i) image_file(images[i], width, i);
            printf("TKM_WORK {\"schema\":1,\"mode\":\"sd\",\"staged\":%d,\"tile\":%d,\"width\":%d,"
                   "\"quant\":\"%s\",\"steps\":20,\"warmup\":%d,\"batch\":%d,\"init_ms\":%.12g,"
                   "\"generate_ms\":%.12g,\"validate_png_ms\":%.12g}\n",
                   int(staged), tile, width, quant, warm, batch, init_ms, ms, elapsed_ms(save));
        }
        for (auto &image : images) tkm_image_free(&image);
    }
    hf_diffusion_pipeline_free(&pipeline);
}

static void tiny(const char *source, int steps) {
    constexpr int b = 8, n = 16 * 16 * 3;
    fence();
    auto start = Clock::now();
    auto rt = tkm_load_file(source, b);
    BENCH_CHECK(rt && tkm_runtime_input_elements(rt) == n * b);
    double init_ms = finish(start);
    TkmDiffusionCfg c = tkm_diffusion_cfg_default();
    c.sched_type = TKM_SCHED_RECTIFIED_FLOW;
    c.pred_type = TKM_PRED_FLOW_MATCH;
    c.seed = 20261211;
    std::vector<float> clean(n*b), cond(16*b), samples(n*b/2), loss(steps);
    auto label = [&](int i, int cls) {
        for (int j = 0; j < 16; ++j) cond[16*i+j] = (j / 4 == cls) ? 1.f : 0.f;
    };
    auto train = [&](int step) {
        for (int i = 0; i < b; ++i) {
            int cls = (step + i) % 4;
            label(i, (i * 3 + step) % 7 ? cls : -1);
            for (int k = 0; k < n; ++k) {
                int p = k / 3, x = p % 16, y = p / 16;
                int stripe = (x + y * (cls + 1) + step) % 16;
                clean[i*n+k] = stripe < 8 && (k % 3 == cls || cls == 3) ? 0.9f : -0.8f;
            }
        }
        BENCH_CHECK(tkm_runtime_set_cond_vector(rt, cond.data(), 16));
        float value = tkm_runtime_step_diffusion(rt, clean.data(), &c, 0.002f);
        BENCH_CHECK(std::isfinite(value) && value >= 0);
        return value;
    };
    train(0);
    fence();
    TkmOptState before{}, after{};
    read_device(&before, rt->d_opt_state, 1);
    start = Clock::now();
    for (int i = 0; i < steps; ++i) loss[i] = train(i+1);
    double training = finish(start);
    read_device(&after, rt->d_opt_state, 1);
    BENCH_CHECK(!after.found_inf && after.step == before.step + steps && before.step == 1
                && std::isfinite(after.grad_sq_sum) && after.grad_sq_sum > 0);
    for (int i = 0; i < b; ++i) label(i, i < b/2 ? -1 : i - b/2);
    BENCH_CHECK(tkm_runtime_set_cond_vector(rt, cond.data(), 16));
    c.seed = 7777;
    c.num_infer_steps = 25;
    c.guidance_scale = 2.5f;
    fence();
    start = Clock::now();
    BENCH_CHECK(tkm_runtime_sample_diffusion(rt, &c, nullptr, samples.data(), samples.size()));
    double ms = finish(start);
    start = Clock::now();
    for (int i = 0; i < b/2; ++i) {
        std::vector<uint8_t> buf(n);
        for (int j = 0; j < n; ++j) {
            float v = samples[n*i+j];
            BENCH_CHECK(std::isfinite(v));
            buf[j] = uint8_t(std::clamp((v + 1.f) * 127.5f, 0.f, 255.f));
        }
        TkmImage image{16, 16, 3, buf.data()};
        image_file(image, 16, i);
    }
    printf("TKM_WORK {\"schema\":1,\"mode\":\"tiny\",\"batch\":4,\"width\":16,\"steps\":25,"
           "\"init_ms\":%.12g,\"train_batch\":8,\"train_ms\":%.12g,\"updates\":%d,\"warmup\":1,"
           "\"generate_ms\":%.12g,\"validate_png_ms\":%.12g,\"loss\":[",
           init_ms, training, steps, ms, elapsed_ms(start));
    for (int i = 0; i < steps; ++i) printf("%s%.9g", i ? "," : "", loss[i]);
    printf("]}\n");
    tkm_runtime_free(rt);
}

int main(int argc, char **argv) {
    BENCH_CHECK(argc >= 4);
    srand(42);
    std::string mode = argv[1];
    if (mode == "tiny") {
        BENCH_CHECK(argc == 4);
        tiny(argv[2], number(argv[3], 2, 4096));
    } else if (mode == "sd") {
        BENCH_CHECK(argc == 9 && (!strcmp(argv[3], "fp16") || !strcmp(argv[3], "w4a16")));
        stable(argv[2], argv[3], number(argv[4], 256, 768), number(argv[5], 0, 1),
               number(argv[6], 0, 512), number(argv[7], 1, 4), number(argv[8], 0, 1));
    } else {
        BENCH_CHECK(argc == 7 && (!strcmp(argv[4], "fp16") || !strcmp(argv[4], "w8a16")
                                   || !strcmp(argv[4], "w4a16")));
        BENCH_CHECK(mode == "speech" || mode == "vision");
        auto run = mode == "speech" ? speech : vision;
        run(argv[2], argv[3], argv[4], number(argv[5], 0, 1), number(argv[6], 0, 1));
    }
    return fflush(stdout) ? 1 : 0;
}
