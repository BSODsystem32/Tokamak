// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/hf_vlm_chat.c -- Pure-C Multimodal Vision-Language CLI Runner (SmolVLM / Idefics3)
 *   Zero Python, Zero libjpeg/libpng, CUDA-Graph Accelerated ViT + Connector + Autoregressive LLM.
 */
#include "hf_vlm_common.h"
#include "tkm_grammar.h"

static void print_vlm_usage(const char *argv0) {
    printf("Tokamak Pure-C Multimodal VLM Runner (v11.0.0)\n"
           "Usage: %s --model <hf_dir_or_gguf> [--mmproj <mmproj.gguf>] --image <img_path> [options]\n\n"
           "Options:\n"
           "  --model <path>       HuggingFace VLM directory or single-file LLM .gguf\n"
           "  --mmproj <path>      Optional GGUF vision projector (mmproj-*.gguf)\n"
           "  --image <path>       Input image file (PNG, Baseline JPEG, BMP, or PPM/PGM)\n"
           "  --prompt <text>      Single-turn visual prompt (omit for interactive REPL)\n"
           "  --system <text>      Optional system prompt\n"
           "  --split              Enable dynamic high-res tile splitting (default: single global crop)\n"
           "  --no-split           Force fast 1-crop global encoding (default)\n"
           "  --quant <mode>       Weight precision: fp16 (default) | w4a16 | w8a16\n"
           "  --emb-quant <mode>   Embedding/Tied head precision: fp16 (default) | w8a16 | w4a16\n"
           "  --kv-quant <mode>    KV-Cache precision: fp16 (default) | int8 | int4\n"
           "  --group <int>        Quantization group size override\n"
           "  --lora <dir_or_st>   Optional LoRA/QLoRA adapter directory or .safetensors\n"
           "  --json               Force valid JSON object output via tkm_grammar\n"
           "  --json-schema <file> Constrain output to JSON Schema file\n"
           "  --ebnf <file>        Constrain output to EBNF grammar file\n"
           "  --max-seq <int>      KV-Cache capacity (default: 2048)\n"
           "  --max-tokens <int>   Max generated tokens per turn (default: 256)\n"
           "  --chunk-seq <int>    Prefill chunk size (default: 512)\n"
           "  --temp <float>       Sampling temperature (<= 0 for greedy, default: 0.0)\n"
           "  --top-k <int>        Top-K cutoff (default: 40)\n"
           "  --top-p <float>      Top-P nucleus cutoff (default: 0.9)\n"
           "  --seed <uint>        Sampler RNG seed (default: 42)\n"
           "  --emit-dsl <prefix>  Optional prefix to save synthesized vision & LLM .tkm DSLs\n",
           argv0);
}

static int run_vlm_turn(
    TkmRuntime *llm_rt, TkmRuntime *vision_rt,
    const HfModelConfig *mcfg, const HfVisionConfig *vcfg,
    const TkmTokenizer *tok, TkmChatTemplate tmpl,
    const char *system_prompt, const char *user_prompt,
    const TkmImage *img, int do_split, int is_first_turn,
    const TkmSampleCfg *scfg, TkmGrammar *gram,
    int max_tokens) {

    float *vis_embeds = NULL;
    int num_vis = 0, irows = 0, icols = 0;
    double vis_ms = 0.0;
    if (img && img->pixels) {
        double vt0 = hf_now_ms();
        if (!hf_vlm_encode_image(vision_rt, vcfg, img, do_split, &vis_embeds, &num_vis, &irows, &icols)) {
            fprintf(stderr, "[VLM Error] Failed to encode image.\n");
            return 0;
        }
        vis_ms = hf_now_ms() - vt0;
    }

    size_t ucap = strlen(user_prompt ? user_prompt : "") + (size_t)num_vis * 16u + 4096u;
    char *full_user = (char*)malloc(ucap);
    char *formatted = (char*)malloc(ucap + strlen(system_prompt ? system_prompt : "") + 512u);
    if (!full_user || !formatted) {
        free(full_user); free(formatted); free(vis_embeds);
        return 0;
    }
    if (num_vis > 0) {
        size_t tag_len = hf_vlm_format_image_tag(vcfg, irows, icols, full_user, ucap);
        snprintf(full_user + tag_len, ucap - tag_len, "%s", user_prompt ? user_prompt : "");
    } else {
        snprintf(full_user, ucap, "%s", user_prompt ? user_prompt : "");
    }

    size_t flen = tkm_chat_format_turn(tok, tmpl, system_prompt, full_user, is_first_turn, formatted,
                                       ucap + strlen(system_prompt ? system_prompt : "") + 512u);
    free(full_user);

    int32_t *prompt_ids = (int32_t*)malloc(32768u * sizeof(int32_t));
    if (!prompt_ids || flen == 0) {
        free(formatted); free(prompt_ids); free(vis_embeds);
        return 0;
    }
    size_t n_prompt = tkm_tokenizer_encode(tok, formatted, 0, 1, prompt_ids, 32768u);
    free(formatted);
    if (n_prompt == 0) {
        fprintf(stderr, "[VLM Error] Prompt encoded to 0 tokens.\n");
        free(prompt_ids); free(vis_embeds);
        return 0;
    }

    uint32_t *bitmask = NULL;
    if (gram) {
        tkm_grammar_reset(gram);
        int words = (mcfg->vocab_size + 31) / 32;
        bitmask = (uint32_t*)calloc((size_t)words, sizeof(uint32_t));
        if (bitmask) {
            tkm_grammar_compute_bitmask(gram, bitmask, mcfg->vocab_size);
            tkm_runtime_set_vocab_bitmask(llm_rt, bitmask, mcfg->vocab_size);
        }
    } else {
        tkm_runtime_set_vocab_bitmask(llm_rt, NULL, 0);
    }

    double pt0 = hf_now_ms();
    if (num_vis > 0 && vcfg && vcfg->is_qwen2vl) {
        int32_t *pos_thw = (int32_t*)malloc(n_prompt * 3u * sizeof(int32_t));
        if (pos_thw) {
            tkm_build_qwen2vl_mrope_positions(prompt_ids, (int)n_prompt, vcfg->image_token_id,
                                              irows > 0 ? irows : 8,
                                              icols > 0 ? icols : 8, pos_thw);
            tkm_runtime_set_mrope_positions(llm_rt, pos_thw, (int)n_prompt);
            free(pos_thw);
        }
    }
    int32_t cur_tok = 0;
    int pre_ok = (num_vis > 0)
        ? tkm_runtime_prefill_multimodal_sample(llm_rt, prompt_ids, (int)n_prompt,
                                                vcfg->image_token_id, vis_embeds, num_vis, &cur_tok)
        : tkm_runtime_prefill_sample_tokens(llm_rt, prompt_ids, (int)n_prompt, &cur_tok);
    double pre_ms = hf_now_ms() - pt0;
    free(prompt_ids);
    free(vis_embeds);
    if (!pre_ok) {
        free(bitmask);
        return 0;
    }

    int gen_cnt = 0;
    TkmUtf8Stream u8s;
    tkm_utf8_stream_init(&u8s);
    double dt0 = hf_now_ms();
    while (gen_cnt < max_tokens) {
        if (hf_is_stop_token(mcfg, cur_tok)) break;
        char u8[256];
        size_t nch = tkm_tokenizer_decode_stream(tok, &u8s, cur_tok, 1, u8, sizeof(u8));
        if (nch > 0) {
            fwrite(u8, 1, nch, stdout);
            fflush(stdout);
        }
        gen_cnt++;
        if (gram) {
            tkm_grammar_accept_token(gram, cur_tok);
            if (tkm_grammar_is_complete(gram)) break;
            if (bitmask) {
                tkm_grammar_compute_bitmask(gram, bitmask, mcfg->vocab_size);
                tkm_runtime_set_vocab_bitmask(llm_rt, bitmask, mcfg->vocab_size);
            }
        }
        if (gen_cnt >= max_tokens) break;
        if (!tkm_runtime_decode_sample_token(llm_rt, &cur_tok, &cur_tok)) break;
    }
    char tail[16];
    size_t tlen = tkm_utf8_stream_flush(&u8s, tail, sizeof(tail));
    if (tlen > 0) fwrite(tail, 1, tlen, stdout);
    double dec_ms = hf_now_ms() - dt0;
    tkm_runtime_set_vocab_bitmask(llm_rt, NULL, 0);
    free(bitmask);

    printf("\n\n[Perf] ViT+Proj: %.1f ms (%d img tokens) | Prefill: %zu tok (%.1f tok/s) | Decode: %d tok (%.1f tok/s)\n",
           vis_ms, num_vis, n_prompt,
           (pre_ms > 0.0) ? ((double)n_prompt * 1000.0 / pre_ms) : 0.0,
           gen_cnt, (dec_ms > 0.0 && gen_cnt > 0) ? ((double)gen_cnt * 1000.0 / dec_ms) : 0.0);
    return 1;
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);
    const char *model_dir = NULL, *mmproj_path = NULL, *img_path = NULL, *prompt_arg = NULL;
    const char *sys_prompt = "You are a helpful vision-language assistant.";
    const char *quant_cli = NULL, *emb_quant_cli = NULL, *kv_quant_cli = NULL;
    const char *lora_path = NULL, *emit_dsl = NULL;
    const char *schema_file = NULL, *ebnf_file = NULL;
    int force_json = 0, do_split = 0, group_ovr = 0;
    int max_seq = 2048, max_tokens = 256, chunk_seq = 512;
    TkmSampleCfg scfg = tkm_sample_cfg_default();
    scfg.temperature = 0.0f;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--model") || !strcmp(argv[i], "--model-dir")) && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj_path = argv[++i];
        else if (!strcmp(argv[i], "--image") && i + 1 < argc) img_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt_arg = argv[++i];
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) sys_prompt = argv[++i];
        else if (!strcmp(argv[i], "--split")) do_split = 1;
        else if (!strcmp(argv[i], "--no-split")) do_split = 0;
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc) quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--emb-quant") && i + 1 < argc) emb_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--kv-quant") && i + 1 < argc) kv_quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--group") && i + 1 < argc) group_ovr = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lora") && i + 1 < argc) lora_path = argv[++i];
        else if (!strcmp(argv[i], "--json")) force_json = 1;
        else if (!strcmp(argv[i], "--json-schema") && i + 1 < argc) schema_file = argv[++i];
        else if (!strcmp(argv[i], "--ebnf") && i + 1 < argc) ebnf_file = argv[++i];
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc) max_seq = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--chunk-seq") && i + 1 < argc) chunk_seq = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) scfg.temperature = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) scfg.top_k = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) scfg.top_p = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) scfg.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--emit-dsl") && i + 1 < argc) emit_dsl = argv[++i];
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_vlm_usage(argv[0]); return 0; }
    }
    if (!model_dir) { print_vlm_usage(argv[0]); return 1; }

    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);

    HfModelConfig mcfg;
    HfVisionConfig vcfg;
    int is_gguf = hf_is_gguf_path(model_dir);
    if (is_gguf) {
        if (!hf_parse_gguf_config(model_dir, &mcfg)) {
            fprintf(stderr, "[Error] Failed to parse GGUF LLM %s\n", model_dir);
            return 1;
        }
    } else {
        if (!hf_parse_config_json(cfg_path, &mcfg)) {
            fprintf(stderr, "[Error] Failed to parse %s\n", cfg_path);
            return 1;
        }
        hf_inspect_safetensors_dir(model_dir, &mcfg);
    }
    hf_apply_quant_flags(&mcfg, quant_cli, emb_quant_cli, kv_quant_cli, group_ovr);

    char lora_wf[1024] = "";
    hf_resolve_lora_paths(lora_path, &mcfg, lora_wf, sizeof(lora_wf));

    const char *vis_src_path = (mmproj_path && mmproj_path[0]) ? mmproj_path : model_dir;
    if (mmproj_path && mmproj_path[0]) {
        if (!hf_parse_mmproj_gguf_config(mmproj_path, &mcfg, &vcfg)) {
            fprintf(stderr, "[Error] Failed to parse mmproj GGUF %s\n", mmproj_path);
            return 1;
        }
    } else if (!hf_parse_vision_config(cfg_path, &mcfg, &vcfg)) {
        fprintf(stderr, "[Error] Model does not expose vision_config in %s (pass --mmproj <mmproj.gguf> for GGUF VLM)\n", cfg_path);
        return 1;
    }

    TkmTokenizer *tok = hf_load_tokenizer_auto(model_dir);
    if (!tok) { fprintf(stderr, "[Error] Failed to load tokenizer from %s\n", model_dir); return 1; }
    if (mmproj_path && mmproj_path[0]) hf_resolve_vlm_image_token_id(tok, &vcfg);
    hf_register_stop_tokens(tok, &mcfg);
    TkmChatTemplate tmpl = tkm_tokenizer_detect_chat_template(tok);

    TkmGrammar *gram = NULL;
    if (schema_file) {
        size_t slen = 0;
        char *sjson = hf_read_whole_text(schema_file, &slen);
        if (!sjson) { fprintf(stderr, "[Error] Cannot read schema %s\n", schema_file); return 1; }
        gram = tkm_grammar_from_json_schema(tok, sjson, slen);
        free(sjson);
    } else if (ebnf_file) {
        char *eb = hf_read_whole_text(ebnf_file, NULL);
        if (!eb) { fprintf(stderr, "[Error] Cannot read EBNF %s\n", ebnf_file); return 1; }
        gram = tkm_grammar_from_ebnf(tok, eb);
        free(eb);
    } else if (force_json) {
        gram = tkm_grammar_json_object(tok);
    }

    char emit_vis[1024] = "", emit_llm[1024] = "";
    if (emit_dsl && emit_dsl[0]) {
        snprintf(emit_vis, sizeof(emit_vis), "%s_vision.tkm", emit_dsl);
        snprintf(emit_llm, sizeof(emit_llm), "%s_llm.tkm", emit_dsl);
    }

    printf("[Tokamak VLM] Igniting ViT (%dx%d -> %d img_tok) + LLM (%s, %dL, H=%d, quant=%s, kv=%s)...\n",
           vcfg.image_size, vcfg.image_size, vcfg.image_seq_len,
           mcfg.model_type, mcfg.num_hidden_layers, mcfg.hidden_size,
           mcfg.quant_mode == TKM_QUANT_W4A16 ? "W4A16" : (mcfg.quant_mode == TKM_QUANT_W8A16 ? "W8A16" : "FP16"),
           mcfg.kv_quant_mode == TKM_KV_INT4 ? "INT4" : (mcfg.kv_quant_mode == TKM_KV_INT8 ? "INT8" : "FP16"));

    TkmRuntime *vision_rt = hf_compile_and_load_vision_runtime(vis_src_path, &vcfg, emit_vis);
    TkmRuntime *llm_rt    = hf_compile_and_load_runtime(model_dir, &mcfg, chunk_seq, max_seq, lora_wf, emit_llm);
    if (!vision_rt || !llm_rt) {
        fprintf(stderr, "[Error] Failed to initialize VLM runtimes.\n");
        if (vision_rt) tkm_runtime_free(vision_rt);
        if (llm_rt) tkm_runtime_free(llm_rt);
        if (gram) tkm_grammar_free(gram);
        tkm_tokenizer_free(tok);
        return 1;
    }
    tkm_runtime_set_sample_cfg(llm_rt, &scfg);

    TkmImage img;
    memset(&img, 0, sizeof(img));
    if (img_path && img_path[0]) {
        if (!tkm_image_load_file(img_path, &img)) {
            fprintf(stderr, "[Error] Failed to decode image %s\n", img_path);
            tkm_runtime_free(vision_rt); tkm_runtime_free(llm_rt);
            if (gram) tkm_grammar_free(gram);
            tkm_tokenizer_free(tok);
            return 1;
        }
        printf("[Tokamak VLM] Decoded %s (%dx%dx%d)\n", img_path, img.width, img.height, img.channels);
    }

    int rc = 0;
    if (prompt_arg) {
        printf("\nAssistant: ");
        fflush(stdout);
        if (!run_vlm_turn(llm_rt, vision_rt, &mcfg, &vcfg, tok, tmpl,
                          sys_prompt, prompt_arg, img.pixels ? &img : NULL,
                          do_split, 1, &scfg, gram, max_tokens)) {
            rc = 1;
        }
    } else {
        printf("[REPL] Commands: /image <path>, /reset, /exit\n");
        char line[4096];
        int turn = 0;
        int img_pending = (img.pixels != NULL);
        for (;;) {
            printf("\nUser> ");
            fflush(stdout);
            if (!hf_read_utf8_line(line, sizeof(line))) break;
            size_t ll = strlen(line);
            while (ll > 0 && (line[ll - 1] == '\n' || line[ll - 1] == '\r')) line[--ll] = '\0';
            if (ll == 0) continue;
            if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
            if (!strcmp(line, "/reset")) {
                tkm_runtime_reset_kv_cache(llm_rt);
                turn = 0;
                img_pending = (img.pixels != NULL);
                printf("[Reset KV-Cache]\n");
                continue;
            }
            if (!strncmp(line, "/image ", 7)) {
                const char *np = line + 7;
                while (*np == ' ') np++;
                TkmImage nimg;
                if (tkm_image_load_file(np, &nimg)) {
                    tkm_image_free(&img);
                    img = nimg;
                    img_pending = 1;
                    printf("[Loaded %s (%dx%d)]\n", np, img.width, img.height);
                } else {
                    printf("[Error loading %s]\n", np);
                }
                continue;
            }
            printf("Assistant: ");
            fflush(stdout);
            run_vlm_turn(llm_rt, vision_rt, &mcfg, &vcfg, tok, tmpl,
                         turn == 0 ? sys_prompt : NULL, line,
                         img_pending ? &img : NULL, do_split, turn == 0,
                         &scfg, gram, max_tokens);
            img_pending = 0;
            turn++;
        }
    }

    tkm_image_free(&img);
    if (gram) tkm_grammar_free(gram);
    tkm_tokenizer_free(tok);
    tkm_runtime_free(vision_rt);
    tkm_runtime_free(llm_rt);
    return rc;
}
